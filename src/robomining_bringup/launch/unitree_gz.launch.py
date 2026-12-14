"""Spawn one official Unitree model (G1, A2 or Go2) in Gazebo Harmonic with ros2_control.

    ros2 launch robomining_bringup unitree_gz.launch.py robot:=go2 [walk:=true] [gui:=true]

robot      go2 | a2 | g1           (models from src/unitree/<robot>_description)
walk       start a walking controller (unitree_locomotion): drive the robot with
           geometry_msgs/Twist on <namespace>/cmd_vel
gait       policy = the RL policy trained in Isaac Lab (isaac/, policies/<robot>.npz),
           with the PD gains it was trained with (<robot>_policy_controllers.yaml);
           model  = the model-based walker (trot / ZMP preview) with the stiffer gains
fixed      true bolts the base to the world 0.25 m above its standing height: a test
           rig for joint control without balance (no walking)
gui        start the Gazebo GUI
namespace  ROS namespace for the robot's nodes and controllers ("" = global)

The robot spawns in its stand pose (config/<robot>_stand_pose.yaml) and
joint_trajectory_controller holds it with PD torque control. With walk:=true the walking
controller streams joint set-points to that controller.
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
from legged import gantry_actions, root_link, spawn_after_gantry  # noqa: E402

ROBOTS = ("go2", "a2", "g1")
WORLD_NAME = "unitree_test"


def _setup(context, *args, **kwargs):
    lc = lambda n: LaunchConfiguration(n).perform(context)  # noqa: E731
    robot, ns, fixed = lc("robot"), lc("namespace").strip("/"), lc("fixed").lower() == "true"
    if robot not in ROBOTS:
        raise RuntimeError(f"robot:={robot} - choose one of {', '.join(ROBOTS)}")
    walk, gait = lc("walk").lower() == "true" and not fixed, lc("gait")
    share = get_package_share_directory(f"{robot}_description")
    controllers_yaml = os.path.join(share, "config", f"{robot}_controllers.yaml")
    if walk and gait == "policy":
        policy = os.path.join(get_package_share_directory("unitree_locomotion"), "policies", f"{robot}.npz")
        controllers_yaml = os.path.join(share, "config", f"{robot}_policy_controllers.yaml")
        if not (os.path.exists(policy) and os.path.exists(controllers_yaml)):
            raise RuntimeError(f"no trained {robot} policy installed (train with isaac/train.sh and "
                               f"export with isaac/export_policy.py), or use gait:=model")
    description = xacro.process_file(
        os.path.join(share, "urdf", f"{robot}.urdf.xacro"),
        mappings={"namespace": ns, "fixed": str(fixed).lower(), "controllers": controllers_yaml}).toxml()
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
                      f"/{robot}/imu@sensor_msgs/msg/Imu[gz.msgs.IMU",
                      f"/{robot}/odom@nav_msgs/msg/Odometry[gz.msgs.Odometry"],
                  remappings=[(f"/{robot}/imu", f"{prefix}/imu"), (f"/{robot}/odom", f"{prefix}/odom")])

    def spawner(name, *extra):
        return Node(package="controller_manager", executable="spawner", output="screen",
                    arguments=[name, "-c", f"{prefix}/controller_manager", *extra])

    controllers = [spawner("joint_state_broadcaster"), spawner("joint_trajectory_controller"),
                   spawner("joint_effort_controller", "--inactive")]
    if walk:
        controllers.append(Node(package="unitree_locomotion", namespace=ns, output="screen",
                                executable="policy" if gait == "policy" else "walker",
                                parameters=[{"robot": robot, "use_sim_time": True,
                                             "gantry": gait == "policy"}]))
    gantry = gantry_actions(WORLD_NAME, ns or robot, root_link(description), f"{prefix}/gantry/detach",
                            0.0, 0.0, z, 0.0) if walk and gait == "policy" else []
    return [
        server, gui, rsp, bridge, *spawn_after_gantry(gantry, spawn),
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=controllers)),
        RegisterEventHandler(OnProcessExit(target_action=server, on_exit=[EmitEvent(event=Shutdown())])),
    ]


def generate_launch_description():
    bringup = get_package_share_directory("robomining_bringup")
    return LaunchDescription([
        DeclareLaunchArgument("robot", default_value="go2", choices=list(ROBOTS)),
        DeclareLaunchArgument("walk", default_value="true",
                              description="start the walking controller (cmd_vel)"),
        DeclareLaunchArgument("gait", default_value="policy", choices=["policy", "model"],
                              description="policy = trained RL policy, model = model-based walker"),
        DeclareLaunchArgument("fixed", default_value="false",
                              description="bolt the base to the world (test rig)"),
        DeclareLaunchArgument("gui", default_value="true", description="start the Gazebo GUI"),
        DeclareLaunchArgument("namespace", default_value="", description="ROS namespace"),
        DeclareLaunchArgument("world", default_value=os.path.join(bringup, "worlds", "unitree_test.sdf")),
        OpaqueFunction(function=_setup),
    ])
