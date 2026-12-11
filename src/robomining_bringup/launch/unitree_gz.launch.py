"""Spawn one official Unitree model (G1, A2 or Go2) in Gazebo Harmonic with ros2_control.

    ros2 launch robomining_bringup unitree_gz.launch.py robot:=go2 [walk:=true] [gui:=true]

robot      go2 | a2 | g1           (models from src/unitree/<robot>_description)
walk       start the walking controller (unitree_locomotion): drive the robot with
           geometry_msgs/Twist on <namespace>/cmd_vel
fixed      true bolts the base to the world 0.25 m above its standing height: a test
           rig for joint control without balance (no walking)
gui        start the Gazebo GUI
namespace  ROS namespace for the robot's nodes and controllers ("" = global)

The robot spawns in its stand pose (config/<robot>_stand_pose.yaml) and
joint_trajectory_controller holds it with PD torque control. With walk:=true the walker
streams joint set-points to that controller: a trot for the Go2 and A2, ZMP preview
walking for the G1.
"""
import os
import sys

import xacro
import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import (DeclareLaunchArgument, EmitEvent, ExecuteProcess, OpaqueFunction,
                            RegisterEventHandler)
from launch.conditions import IfCondition
from launch.event_handlers import OnProcessExit
from launch.events import Shutdown
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

sys.path.insert(0, os.path.dirname(os.path.realpath(__file__)))
from gz_env import clean_gz_env  # noqa: E402

ROBOTS = ("go2", "a2", "g1")
WORLD_NAME = "unitree_test"


def _setup(context, *args, **kwargs):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    robot, ns, fixed = lc("robot"), lc("namespace").strip("/"), lc("fixed").lower() == "true"
    if robot not in ROBOTS:
        raise RuntimeError(f"robot:={robot} - choose one of {', '.join(ROBOTS)}")
    share = get_package_share_directory(f"{robot}_description")
    description = xacro.process_file(
        os.path.join(share, "urdf", f"{robot}.urdf.xacro"),
        mappings={"namespace": ns, "fixed": str(fixed).lower()}).toxml()
    with open(os.path.join(share, "config", f"{robot}_stand_pose.yaml")) as f:
        stand = yaml.safe_load(f)
    z = 0.0 if fixed else stand["base_height"] + 0.03
    prefix = f"/{ns}" if ns else ""

    env = clean_gz_env()
    server = ExecuteProcess(cmd=["gz", "sim", "-s", "-r", lc("world")], output="screen",
                            name="gz_server", env=env)
    gui = ExecuteProcess(cmd=["gz", "sim", "-g"], output="screen", name="gz_gui", env=env,
                         condition=IfCondition(lc("gui")))
    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", namespace=ns,
               output="screen", parameters=[{"robot_description": description, "use_sim_time": True}])
    spawn = Node(package="ros_gz_sim", executable="create", output="screen", arguments=[
        "-world", WORLD_NAME, "-name", ns or robot, "-topic", f"{prefix}/robot_description",
        "-z", f"{z:.3f}"])
    bridge = Node(package="ros_gz_bridge", executable="parameter_bridge", name=f"{robot}_bridge",
                  output="screen", arguments=[
                      "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock",
                      f"/{robot}/imu@sensor_msgs/msg/Imu[gz.msgs.IMU"],
                  remappings=[(f"/{robot}/imu", f"{prefix}/imu")])

    def spawner(name, *extra):
        return Node(package="controller_manager", executable="spawner", output="screen",
                    arguments=[name, "-c", f"{prefix}/controller_manager", *extra])

    controllers = [spawner("joint_state_broadcaster"), spawner("joint_trajectory_controller"),
                   spawner("joint_effort_controller", "--inactive")]
    if lc("walk").lower() == "true" and not fixed:
        controllers.append(Node(package="unitree_locomotion", executable="walker", namespace=ns,
                                output="screen", parameters=[{"robot": robot, "use_sim_time": True}]))
    return [
        server, gui, rsp, bridge, spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=controllers)),
        RegisterEventHandler(OnProcessExit(target_action=server, on_exit=[EmitEvent(event=Shutdown())])),
    ]


def generate_launch_description():
    bringup = get_package_share_directory("robomining_bringup")
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value="go2", choices=list(ROBOTS)),
        DeclareLaunchArgument("walk", default_value="true",
                              description="start the walking controller (cmd_vel)"),
        DeclareLaunchArgument("fixed", default_value="false",
                              description="bolt the base to the world (test rig)"),
        DeclareLaunchArgument("gui", default_value="true", description="start the Gazebo GUI"),
        DeclareLaunchArgument("namespace", default_value="", description="ROS namespace"),
        DeclareLaunchArgument("world", default_value=os.path.join(bringup, "worlds", "unitree_test.sdf")),
        OpaqueFunction(function=_setup),
    ])
