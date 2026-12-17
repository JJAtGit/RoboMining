"""Launch actions for one mining machine (excavator or articulated hauler) in a running
Gazebo world. Used by mine_sim.launch.py.

The machine gets everything under its namespace ``/<name>``: the URDF from
mining_<type>_description (processed with ``robot_ns=<name>`` and the payload's LiDAR
size), robot_state_publisher with ``frame_prefix <name>/`` so TF frames of several
machines don't collide, gz_ros2_control's controller manager and its controllers, and the
mining_machines driver that turns the fleet agent's ``/<name>/cmd_vel`` and actions into
controller commands. Odometry and the LiDAR come from Gazebo through the main bridge.
"""
from __future__ import annotations

import os

import xacro
from ament_index_python.packages import get_package_share_directory
from launch.actions import LogInfo, RegisterEventHandler
from launch.event_handlers import OnProcessExit
from launch_ros.actions import Node

CONTROLLERS = {
    "excavator": ["joint_state_broadcaster", "track_drive_controller", "arm_trajectory_controller"],
    "hauler": ["joint_state_broadcaster", "articulation_controller", "dump_bed_controller",
               "wheel_velocity_controller"],
}


def machine_urdf(name: str, rtype: str, lidar=(512, 32, 50.0)) -> str:
    pkg = f"mining_{rtype}_description"
    share = get_package_share_directory(pkg)
    return xacro.process_file(
        os.path.join(share, "urdf", f"mining_{rtype}.urdf.xacro"),
        mappings={"robot_ns": name,
                  "controllers_yaml": os.path.join(share, "config", f"{rtype}_controllers.yaml"),
                  "lidar_h": str(lidar[0]), "lidar_v": str(lidar[1]), "lidar_range": str(lidar[2])},
    ).toxml()


def machine_actions(robot: dict, world_name: str, lidar, muckpile=None, spawners: list | None = None) -> list:
    name, rtype = robot["name"], robot["type"]
    urdf = machine_urdf(name, rtype, lidar)
    x, y, _, _, _, yaw = robot["pose"]
    z = robot["ground_z"] + 0.15  # the URDFs' wheels touch z=0 of base_link

    rsp = Node(package="robot_state_publisher", executable="robot_state_publisher", namespace=name,
               output="log", parameters=[{"robot_description": urdf, "use_sim_time": True,
                                          "frame_prefix": f"{name}/"}])
    spawn = Node(package="ros_gz_sim", executable="create", output="log", name=f"spawn_{name}",
                 arguments=["-world", world_name, "-name", name, "-topic", f"/{name}/robot_description",
                            "-x", f"{x:.3f}", "-y", f"{y:.3f}", "-z", f"{z:.3f}", "-Y", f"{yaw:.4f}"])
    spawner = Node(package="controller_manager", executable="spawner", output="log",
                   arguments=[*CONTROLLERS[rtype], "-c", f"/{name}/controller_manager",
                              # the switch happens in the sim's update loop, which stalls while
                              # the other robots are being spawned
                              "--controller-manager-timeout", "120", "--switch-timeout", "60",
                              "--service-call-timeout", "60"])
    if spawners is not None:  # the caller waits for these before starting the mission
        spawners.append(spawner)
    params = {"use_sim_time": True}
    if rtype == "excavator":
        params.update(world_name=world_name, muckpile=[float(v) for v in (muckpile or (0.0, 0.0))])
    # on the 100 Hz copy of the sim clock (see mine_sim.launch.py SLOW_CLOCK)
    driver = Node(package="mining_machines", executable=rtype, namespace=name, output="screen",
                  remappings=[("/clock", "/clock_slow")], parameters=[params])
    return [
        LogInfo(msg=f"[robomining] {name}: {rtype} (ros2_control)"),
        rsp, spawn,
        RegisterEventHandler(OnProcessExit(target_action=spawn, on_exit=[spawner, driver])),
    ]
