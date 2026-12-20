"""Bring up the open-pit mine: generate world -> Gazebo -> ROS bridge -> fleet.

ros2 launch robomining_bringup mine_sim.launch.py [gui:=false] [fleet:=...] [mission:=...]
                                                  [mine_params:=...] [run_mission:=true]
                                                  [legged:=true] [gait:=policy|model]
                                                  [payload:=light|full] [camera_view:=true]

legged  true: the Go2, A2 and G1 are the real Unitree models and walk (see legged.py);
        false: they are wheeled stand-ins wearing the Unitree meshes
gait    walking controller for legged robots: policy (trained RL policy, falls back to
        model when none is installed) or model (model-based trot / ZMP walker)
payload M350 gimbal camera + LiDAR: light (640x480 at 10 Hz, 180x16 rays to 100 m; the
        default) or full (1080p at 30 Hz, 360x32 rays to 250 m). Rendering the full spec
        stalls the sim, and the walking robots, the G1 above all, then tend to fall.
camera_view
        open a window (rqt_image_view) on each drone's gimbal camera: what the M350 is
        looking at. Defaults to the value of gui.
"""
import json
import os
import sys

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, LogInfo, OpaqueFunction,
                            RegisterEventHandler, SetEnvironmentVariable, TimerAction)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from robomining_world.generate import generate
from robomining_world.robots import MACHINE_LIDAR, ROBOT_TYPES

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from gz_env import clean_gz_env, other_gz_servers  # noqa: E402
from legged import has_policy, robot_actions  # noqa: E402
from machines import machine_actions  # noqa: E402


# Fleet nodes (agents, allocator, machine drivers, DeepSeek / Gemini) run on a 100 Hz copy of
# the sim clock (robomining_fleet clock_throttle); the walking policies keep the full /clock.
SLOW_CLOCK = [("/clock", "/clock_slow")]

def _after(spawners: list, then: list, delay: float, note: str) -> list:
    """Run ``then`` once every process in ``spawners`` (controller spawners) has exited,
    after ``delay`` s; at once if there are none.

    Used to start the mission only when all the robots are up (a walking robot that sets
    off while another robot's controllers are being switched on misses policy steps and
    can fall), plus ``READY_DELAY`` for the last ones to come off their gantries."""
    if not then:
        return []
    if not spawners:
        # nothing to wait for; the mission still gives Gazebo time to load the terrain
        return [TimerAction(period=delay, actions=then)] if delay > 0 else then
    pending = set(id(s) for s in spawners)

    def done(event, _context):
        pending.discard(id(event.action))
        if pending:
            return None
        out = [LogInfo(msg=f"[robomining] {note}")]
        return out + ([TimerAction(period=delay, actions=then)] if delay > 0 else then)

    return [RegisterEventHandler(OnProcessExit(target_action=s, on_exit=done)) for s in spawners]


READY_DELAY = 5.0


def _setup(context, *args, **kwargs):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    # Another Gazebo server on the same partition or ROS domain (often one left behind by a
    # launch closed without Ctrl-C) mixes up the two worlds: the walking robots fall over.
    clash = other_gz_servers()
    if clash and lc("allow_other_sims") != "true":
        pids = " ".join(str(p) for p, _ in clash)
        return [LogInfo(msg="[robomining] ERROR: another Gazebo server is already running:\n" + "".join(
                    f"    pid {p}: same {why}\n" for p, why in clash)
                    + f"  Stop it (Ctrl-C in its terminal, or: kill {pids}) and launch again, or run it on "
                    "another GZ_PARTITION and ROS_DOMAIN_ID (allow_other_sims:=true skips this check)."),
                EmitEvent(event=Shutdown(reason="another Gazebo server is running"))]
    out_dir = os.path.expanduser(lc("out_dir"))
    legged = lc("legged").lower() == "true"
    with open(lc("fleet")) as f:
        types = {r["type"] for r in yaml.safe_load(f)["robots"]} & {"go2", "a2", "g1"}
    # the policies' PD gains are stable at 2 ms physics steps, the model-based walker needs 1 ms
    step = 0.002 if lc("gait") == "policy" and all(has_policy(t) for t in types) else None
    res = generate(lc("mine_params"), lc("fleet"), out_dir, lc("world_name"), legged, step, lc("payload"))
    with open(res["fleet"]) as f:
        robots = yaml.safe_load(f)["robots"]
    with open(res["legged_sensors"]) as f:
        legged_sensors = yaml.safe_load(f) or {}

    env = clean_gz_env()
    server_args = ["-s", "-r", res["world"]]
    if lc("gui") != "true":
        server_args.insert(2, "--headless-rendering")
    server = ExecuteProcess(cmd=["gz", "sim", *server_args], output="screen", name="gz_server", env=env)
    actions = [
        LogInfo(msg=f"[robomining] world generated in {out_dir}"),
        server,
        # The simulation lives in the server; if it exits, stop everything.
        RegisterEventHandler(OnProcessExit(target_action=server, on_exit=[
            EmitEvent(event=Shutdown(reason="Gazebo server exited"))])),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name="gz_bridge", output="screen",
             parameters=[{"config_file": res["bridge"], "use_sim_time": True}]),
        # the fleet nodes' clock (SLOW_CLOCK): /clock comes every physics step, and taking all
        # of it costs each Python node a quarter to a whole CPU core
        Node(package="robomining_fleet", executable="clock_throttle", name="clock_throttle", output="log",
             parameters=[{"rate": 100.0}]),
    ]
    # Each ros2_control robot's controller spawner, see _after. Switching controllers on
    # stalls the sim for a moment, which a walking robot coming off its gantry (or walking)
    # may not survive; the machines don't mind. So the machines come up first, then the
    # walking robots, then (once they are all up) the mission.
    machine_spawners, spawners, walking = [], [], []
    for r in robots:
        if r.get("machine"):
            actions += machine_actions(r, lc("world_name"), MACHINE_LIDAR[lc("payload")][r["type"]],
                                       res["layout"].structures.get("muckpile", {}).get("center"),
                                       machine_spawners)
        elif r.get("legged"):
            walking += robot_actions(r, lc("world_name"), lc("gait"), legged_sensors.get(r["name"], ""),
                                     spawners)
    actions += _after(machine_spawners, walking, 0.0, "machines up; spawning the walking robots")
    spawners += machine_spawners
    agents = [
        Node(package="robomining_fleet", executable="robot_agent", namespace=r["name"],
             name="robot_agent", output="screen", remappings=SLOW_CLOCK,
             parameters=[{"use_sim_time": True, "robot_id": r["name"], "robot_type": r["type"],
                          "kind": r["kind"], "capabilities": r["capabilities"],
                          "max_linear_speed": float(r["max_linear_speed"]),
                          "max_angular_speed": float(r["max_angular_speed"]),
                          **({"goal_tolerance": float(r["goal_tolerance"])} if "goal_tolerance" in r else {})}])
        for r in robots
    ]
    allocator = Node(package="robomining_fleet", executable="task_allocator", name="task_allocator",
                     output="screen", condition=IfCondition(LaunchConfiguration("run_mission")),
                     remappings=SLOW_CLOCK,
                     parameters=[{"use_sim_time": True, "site_map": res["site_map"],
                                  "fleet": res["fleet"], "mission": lc("mission")}])
    # natural-language driving through DeepSeek (llm:=true; needs DEEPSEEK_API_KEY)
    llm = Node(package="robomining_fleet", executable="llm_commander", name="llm_commander", output="screen",
               condition=IfCondition(LaunchConfiguration("llm")), remappings=SLOW_CLOCK,
               parameters=[{"use_sim_time": True, "fleet": json.dumps([
                   {k: r[k] for k in ("name", "type", "kind", "max_linear_speed", "max_angular_speed")}
                   for r in robots])}])
    # camera understanding and task orchestration through Gemini (vlm:=true; needs a Gemini key)
    vlm = Node(package="robomining_vlm", executable="vlm", name="vlm", output="screen",
               condition=IfCondition(LaunchConfiguration("vlm")), remappings=SLOW_CLOCK,
               parameters=[{"use_sim_time": True, "site_map": res["site_map"], "fleet": res["fleet"],
                            "legged": lc("legged") == "true", "model": lc("vlm_model")}])
    # Start-up order, once every robot's controllers are on (switching controllers on stalls
    # the sim, and a robot already standing on its own feet can fall in the stall: the G1 did
    # while the A2's and Go2's came up):
    #   1. the robot agents and the DeepSeek / Gemini nodes (a burst of process start-ups,
    #      which also starves the walking policies of CPU for a moment),
    #   2. READY_DELAY later, every walking robot is released from its gantry together
    #      (policy wait_for_release),
    #   3. READY_DELAY after the release has gone out (the publisher exits once it has sent
    #      it; its own start-up takes a few seconds), the allocator: the mission starts. A
    #      biped just let go needs those quiet seconds to settle (the G1 fell when the
    #      allocator's start-up landed 2 s after its release).
    actions += _after(spawners, agents + [llm, vlm], 0.0, "all controllers up; starting the fleet nodes")
    n_walkers = sum(1 for r in robots if r.get("legged")) if lc("gait") == "policy" else 0
    walking_robots = n_walkers > 0
    if walking_robots:
        release = ExecuteProcess(
            # waits until every walker has subscribed (otherwise a walker not yet discovered
            # misses it and hangs until release_timeout), then stays up a few seconds
            cmd=["ros2", "topic", "pub", "--wait-matching-subscriptions", str(n_walkers),
                 "--times", "6", "--rate", "2", "--qos-reliability", "reliable",
                 "--qos-durability", "transient_local", "/walkers/release", "std_msgs/msg/Empty", "{}"],
            output="log", name="release_walkers")
        actions += _after(spawners, [release], READY_DELAY,
                          f"walking robots released from their gantries in {READY_DELAY:.0f} s")
        actions += _after([release], [allocator], READY_DELAY,
                          f"walking robots released; mission starts in {READY_DELAY:.0f} s")
    else:
        actions += _after(spawners, [allocator], READY_DELAY, f"all robots up; mission starts in {READY_DELAY:.0f} s")
    if lc("gui") == "true":
        # Separate GUI process: closing or crashing it leaves the simulation running.
        gui = ExecuteProcess(cmd=["gz", "sim", "-g"], output="screen", name="gz_gui", env=env)
        actions += [gui, RegisterEventHandler(OnProcessExit(target_action=gui, on_exit=[LogInfo(
            msg="[robomining] Gazebo GUI exited; simulation and mission keep running (Ctrl-C to stop). "
                "Reopen it with: gz sim -g")]))]
    if lc("camera_view") == "true":
        # one viewer per gimballed camera (the M350's): see what the drone is looking at
        # env: without the snap variables (a VS Code snap terminal made it exit with code 127)
        actions += [Node(package="rqt_image_view", executable="rqt_image_view", name=f"{r['name']}_camera_view",
                         env=env,
                         arguments=[f"/{r['name']}/camera/image"], output="log")
                    for r in robots
                    if any(k == "camera" for _, k, _ in ROBOT_TYPES[r["type"]].gimbal)]
    return actions


def generate_launch_description():
    bringup = get_package_share_directory("robomining_bringup")
    world = get_package_share_directory("robomining_world")
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true", description="start the Gazebo GUI"),
        DeclareLaunchArgument("allow_other_sims", default_value="false",
                              description="start even if another Gazebo server shares this GZ_PARTITION "
                                          "or ROS_DOMAIN_ID (its world and this one would mix)"),
        DeclareLaunchArgument("run_mission", default_value="true", description="start the task allocator"),
        DeclareLaunchArgument("vlm", default_value="false",
                              description="start the Gemini VLM node (/vlm/query: detect, point, spatial, "
                                          "orchestrate); needs GEMINI_API_KEY"),
        DeclareLaunchArgument("vlm_model", default_value="er",
                              description="er (gemini-robotics-er-2-preview), fast (gemini-3.8-flash) or a model name"),
        DeclareLaunchArgument("llm", default_value="false",
                              description="start the DeepSeek LLM commander (/llm_prompt -> cmd_vel); "
                                          "needs DEEPSEEK_API_KEY"),
        DeclareLaunchArgument("mine_params", default_value=os.path.join(world, "config", "mine_params.yaml")),
        DeclareLaunchArgument("fleet", default_value=os.path.join(bringup, "config", "fleet.yaml")),
        DeclareLaunchArgument("mission", default_value=os.path.join(bringup, "config", "mission_demo.yaml"),
                              description="mission file, or none to start with no tasks (e.g. for the VLM)"),
        DeclareLaunchArgument("world_name", default_value="open_pit_mine"),
        DeclareLaunchArgument("legged", default_value="true",
                              description="Go2/A2/G1 as walking Unitree models (false: wheeled stand-ins)"),
        DeclareLaunchArgument("gait", default_value="policy", choices=["policy", "model"],
                              description="walking controller: trained RL policy or model-based"),
        DeclareLaunchArgument("payload", default_value="light", choices=["light", "full"],
                              description="M350 gimbal sensors: light render budget or full 1080p/250 m "
                                          "spec (full can make the walking robots fall)"),
        DeclareLaunchArgument("camera_view", default_value=LaunchConfiguration("gui"),
                              description="open a viewer on each drone's gimbal camera"),
        DeclareLaunchArgument("out_dir", default_value="~/.cache/robomining/open_pit"),
        # ROS Jazzy's vendored `gz` only knows its own subcommands; point it at the
        # system Gazebo Harmonic install so `gz sim` is found.
        SetEnvironmentVariable("GZ_CONFIG_PATH", "/usr/share/gz"),
        OpaqueFunction(function=_setup),
    ])
