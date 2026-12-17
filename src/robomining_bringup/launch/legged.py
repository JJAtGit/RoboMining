"""Launch actions for one walking Unitree robot (Go2, A2 or G1) in a running Gazebo world.

Used by mine_sim.launch.py (legged mode). The robot gets everything under its namespace
``/<name>``: robot_state_publisher, gz_ros2_control's controller manager, the joint state
broadcaster and trajectory controller, and a walking controller that turns
``/<name>/cmd_vel`` into steps:

* gait ``policy``: the RL policy trained in Isaac Lab (unitree_locomotion/policies/<type>.npz)
  with the PD gains it was trained with (<type>_policy_controllers.yaml);
* gait ``model``: the model-based trot / ZMP walker with the stiffer default gains.

Sensors and odometry come from the URDF (``<name>/imu``, ``<name>/odom``) plus the extra
``<gazebo>`` sensor blocks the world generator writes for the robot.
"""
from __future__ import annotations

import os

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch.actions import LogInfo, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node


def root_link(urdf: str) -> str:
    """The URDF's root link (the floating base: base, base_link or pelvis)."""
    import xml.etree.ElementTree as ET
    root = ET.fromstring(urdf)
    children = {j.find("child").get("link") for j in root.findall("joint")}
    return next(l.get("name") for l in root.findall("link") if l.get("name") not in children)


def gantry_actions(world_name: str, model: str, link: str, ros_topic: str, x: float, y: float,
                   z: float, yaw: float) -> list:
    """A static anchor that holds ``model``'s ``link`` where it spawns, until the walking node
    publishes std_msgs/Empty on ``ros_topic`` (bridged to Gazebo).

    Between spawning and the controllers becoming active the joints are not driven; a
    quadruped sits down, but the G1 topples. How long that takes depends on load (seconds in
    the full mine), so instead of racing it the robot hangs on this "gantry" until its walking
    controller runs. The anchor must exist before the robot (see ``spawn_after_gantry``): the
    joint holds the robot in whatever pose it has when the anchor first finds it, so a robot
    that spawned first has already started to slump, and the G1 then topples on release.
    """
    gz_topic = f"/{model}/gantry/detach"
    sdf = f"""<sdf version="1.9"><model name="{model}_gantry"><static>true</static>
  <pose>{x:.3f} {y:.3f} {z:.3f} 0 0 {yaw:.4f}</pose><link name="anchor"/>
  <plugin filename="gz-sim-detachable-joint-system" name="gz::sim::systems::DetachableJoint">
    <parent_link>anchor</parent_link><child_model>{model}</child_model><child_link>{link}</child_link>
    <detach_topic>{gz_topic}</detach_topic><attach_topic>/{model}/gantry/attach</attach_topic>
    <output_topic>/{model}/gantry/state</output_topic><suppress_child_warning>true</suppress_child_warning>
  </plugin></model></sdf>"""
    return [
        Node(package="ros_gz_sim", executable="create", output="log", name=f"spawn_{model}_gantry",
             arguments=["-world", world_name, "-name", f"{model}_gantry", "-string", sdf]),
        Node(package="ros_gz_bridge", executable="parameter_bridge", name=f"{model}_gantry_bridge",
             output="log", arguments=[f"{gz_topic}@std_msgs/msg/Empty]gz.msgs.Empty"],
             remappings=[(gz_topic, ros_topic)]),
    ]


def spawn_after_gantry(gantry: list, spawn) -> list:
    """``gantry`` (from ``gantry_actions``, or [] for none) plus ``spawn``, the robot's
    ``create`` node, started only once the gantry's own ``create`` has finished. Launched side
    by side the two raced, and when the robot won the G1 ended up on its back."""
    if not gantry:
        return [spawn]
    create, *rest = gantry
    return [create, *rest, RegisterEventHandler(OnProcessExit(target_action=create, on_exit=[spawn]))]


def has_policy(rtype: str) -> bool:
    share = get_package_share_directory(f"{rtype}_description")
    return (os.path.exists(os.path.join(get_package_share_directory("unitree_locomotion"),
                                        "policies", f"{rtype}.npz"))
            and os.path.exists(os.path.join(share, "config", f"{rtype}_policy_controllers.yaml")))


def robot_actions(robot: dict, world_name: str, gait: str, sensors_xml: str = "",
                  spawners: list | None = None) -> list:
    name, rtype = robot["name"], robot["type"]
    share = get_package_share_directory(f"{rtype}_description")
    notes = []
    if gait == "policy" and not has_policy(rtype):
        notes.append(LogInfo(msg=f"[robomining] no trained {rtype} policy installed; {name} uses "
                                 f"the model-based walker (train: isaac/train.sh {rtype})"))
        gait = "model"
    controllers = os.path.join(share, "config", f"{rtype}_policy_controllers.yaml" if gait == "policy"
                               else f"{rtype}_controllers.yaml")
    urdf = xacro.process_file(os.path.join(share, "urdf", f"{rtype}.urdf.xacro"), mappings={
        "namespace": name, "gz_prefix": name, "controllers": controllers}).toxml()
    if sensors_xml:
        urdf = urdf.replace("</robot>", sensors_xml + "</robot>")
    with open(os.path.join(share, "config", f"{rtype}_stand_pose.yaml")) as f:
        base_height = yaml.safe_load(f)["base_height"]
    x, y, _, _, _, yaw = robot["pose"]
    z = robot["ground_z"] + base_height + 0.03

    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", namespace=name,
               output="log", parameters=[{"robot_description": urdf, "use_sim_time": True,
                                          "frame_prefix": f"{name}/"}])
    spawn = Node(package="ros_gz_sim", executable="create", output="log", name=f"spawn_{name}",
                 arguments=["-world", world_name, "-name", name, "-topic", f"/{name}/robot_description",
                            "-x", f"{x:.3f}", "-y", f"{y:.3f}", "-z", f"{z:.3f}", "-Y", f"{yaw:.4f}"])
    spawner = Node(package="controller_manager", executable="spawner", output="log",
                   arguments=["joint_state_broadcaster", "joint_trajectory_controller",
                              "-c", f"/{name}/controller_manager",
                              # the switch happens in the sim's update loop, which stalls while
                              # the other robots are being spawned
                              "--controller-manager-timeout", "120", "--switch-timeout", "60",
                              "--service-call-timeout", "60"])
    if spawners is not None:  # the caller waits for these before starting the mission
        spawners.append(spawner)
    walker = Node(package="unitree_locomotion", namespace=name, output="screen",
                  executable="policy" if gait == "policy" else "walker",
                  # on the gantry until the launch releases every walker together (see
                  # mine_sim.launch.py): a robot standing alone could fall when another robot's
                  # controllers are switched on and the sim stalls
                  parameters=[{"robot": rtype, "use_sim_time": True, "gantry": gait == "policy",
                               "wait_for_release": gait == "policy"}])
    gantry = gantry_actions(world_name, name, root_link(urdf), f"/{name}/gantry/detach",
                            x, y, z, yaw) if gait == "policy" else []
    return notes + [
        LogInfo(msg=f"[robomining] {name}: walking {rtype} ({gait})"),
        rsp, *spawn_after_gantry(gantry, spawn),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[spawner, walker])),
    ]
