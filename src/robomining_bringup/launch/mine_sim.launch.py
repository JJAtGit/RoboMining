"""Bring up the open-pit mine: generate world -> Gazebo -> ROS bridge -> fleet.

ros2 launch robomining_bringup mine_sim.launch.py [gui:=false] [fleet:=...] [mission:=...]
                                                  [mine_params:=...] [run_mission:=true]
"""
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

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from gz_env import clean_gz_env  # noqa: E402


def _setup(context, *args, **kwargs):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    out_dir = os.path.expanduser(lc("out_dir"))
    res = generate(lc("mine_params"), lc("fleet"), out_dir, lc("world_name"))
    with open(res["fleet"]) as f:
        robots = yaml.safe_load(f)["robots"]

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
    ]
    agents = [
        Node(package="robomining_fleet", executable="robot_agent", namespace=r["name"],
             name="robot_agent", output="screen",
             parameters=[{"use_sim_time": True, "robot_id": r["name"], "robot_type": r["type"],
                          "kind": r["kind"], "capabilities": r["capabilities"],
                          "max_linear_speed": float(r["max_linear_speed"]),
                          "max_angular_speed": float(r["max_angular_speed"])}])
        for r in robots
    ]
    allocator = Node(package="robomining_fleet", executable="task_allocator", name="task_allocator",
                     output="screen", condition=IfCondition(LaunchConfiguration("run_mission")),
                     parameters=[{"use_sim_time": True, "site_map": res["site_map"],
                                  "fleet": res["fleet"], "mission": lc("mission")}])
    # give Gazebo time to load the terrain before agents start sending commands
    actions.append(TimerAction(period=5.0, actions=agents + [allocator]))
    if lc("gui") == "true":
        # Separate GUI process: closing or crashing it leaves the simulation running.
        gui = ExecuteProcess(cmd=["gz", "sim", "-g"], output="screen", name="gz_gui", env=env)
        actions += [gui, RegisterEventHandler(OnProcessExit(target_action=gui, on_exit=[LogInfo(
            msg="[robomining] Gazebo GUI exited; simulation and mission keep running (Ctrl-C to stop). "
                "Reopen it with: gz sim -g")]))]
    return actions


def generate_launch_description():
    bringup = get_package_share_directory("robomining_bringup")
    world = get_package_share_directory("robomining_world")
    return LaunchDescription([
        DeclareLaunchArgument("gui", default_value="true", description="start the Gazebo GUI"),
        DeclareLaunchArgument("run_mission", default_value="true", description="start the task allocator"),
        DeclareLaunchArgument("mine_params", default_value=os.path.join(world, "config", "mine_params.yaml")),
        DeclareLaunchArgument("fleet", default_value=os.path.join(bringup, "config", "fleet.yaml")),
        DeclareLaunchArgument("mission", default_value=os.path.join(bringup, "config", "mission_demo.yaml")),
        DeclareLaunchArgument("world_name", default_value="open_pit_mine"),
        DeclareLaunchArgument("out_dir", default_value="~/.cache/robomining/open_pit"),
        # ROS Jazzy's vendored `gz` only knows its own subcommands; point it at the
        # system Gazebo Harmonic install so `gz sim` is found.
        SetEnvironmentVariable("GZ_CONFIG_PATH", "/usr/share/gz"),
        OpaqueFunction(function=_setup),
    ])
