"""Walking controller node for the Unitree Go2, A2 and G1 in Gazebo.

Subscribes  cmd_vel (geometry_msgs/Twist, body frame), imu, joint_states
Publishes   joint_trajectory_controller/joint_trajectory: joint position targets at
            `rate` Hz, tracked by the PD torque loop of joint_trajectory_controller (1 kHz)

    ros2 run unitree_locomotion walker --ros-args -p robot:=go2 -p use_sim_time:=true
"""
from __future__ import annotations

import dataclasses
import math
import os

import numpy as np
import rclpy
import yaml
from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .kinematics import Model

ROBOTS = {  # robot: (package, upstream URDF stem, base link)
    "go2": ("go2_description", "go2", "base"),
    "a2": ("a2_description", "a2", "base_link"),
    "g1": ("g1_description", "g1_29dof", "pelvis"),
}


def quat_to_rpy(x, y, z, w):
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def load_robot(robot: str):
    pkg, stem, base = ROBOTS[robot]
    share = get_package_share_directory(pkg)
    model = Model(os.path.join(share, "urdf", f"{stem}_upstream.urdf"))
    with open(os.path.join(share, "config", f"{robot}_stand_pose.yaml")) as f:
        stand = yaml.safe_load(f)["joints"]
    return model, base, stand


def load_gains(robot: str) -> dict:
    """Proportional gains of joint_trajectory_controller from the robot's controller YAML."""
    pkg = ROBOTS[robot][0]
    with open(os.path.join(get_package_share_directory(pkg), "config", f"{robot}_controllers.yaml")) as f:
        cfg = yaml.safe_load(f)
    gains = cfg["/**/joint_trajectory_controller"]["ros__parameters"]["gains"]
    return {j: float(g["p"]) for j, g in gains.items()}


def default_params(robot: str):
    if robot == "g1":
        from .biped import BipedParams
        return BipedParams()
    from .quadruped import TrotParams
    return TrotParams() if robot == "go2" else TrotParams(period=0.44, swing_height=0.09, max_vx=1.0)


def make_gait(robot: str, model: Model, base: str, stand: dict, params):
    if robot == "g1":
        from .biped import BipedWalker
        return BipedWalker(model, base, stand, params)
    from .quadruped import TrotGait
    return TrotGait(model, base, stand, params)


class Walker(Node):
    def __init__(self):
        super().__init__("walker")
        robot = self.declare_parameter("robot", "go2").value
        self.rate = float(self.declare_parameter("rate", 200.0).value)
        self.lead = float(self.declare_parameter("lead", 0.01).value)
        self.cmd_timeout = float(self.declare_parameter("cmd_timeout", 0.5).value)
        self.startup = float(self.declare_parameter("startup", 1.5).value)
        self.blend = 0.0
        self.start_q: dict = {}
        if robot not in ROBOTS:
            raise ValueError(f"robot must be one of {', '.join(ROBOTS)}")
        model, base, stand = load_robot(robot)
        self.stand = stand
        params = default_params(robot)
        for f in dataclasses.fields(params):  # every gait parameter is a ROS parameter gait.<name>
            setattr(params, f.name, type(getattr(params, f.name))(
                self.declare_parameter(f"gait.{f.name}", getattr(params, f.name)).value))
        self.gait = make_gait(robot, model, base, stand, params)
        if hasattr(self.gait, "kp"):
            self.gait.kp = load_gains(robot)
        self.cmd = np.zeros(3)
        self.cmd_time = None
        self.rpy = (0.0, 0.0, 0.0)
        self.gyro = np.zeros(3)
        self.js_pos: dict[str, float] = {}
        self.js_vel: dict[str, float] = {}
        self.last = None
        self.prev_q: dict | None = None
        self.v_est = np.zeros(2)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)
        self.create_subscription(Imu, "imu", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(JointState, "joint_states", self.on_js, qos_profile_sensor_data)
        self.pub = self.create_publisher(JointTrajectory, "joint_trajectory_controller/joint_trajectory", 10)
        self.create_timer(1.0 / self.rate, self.tick)
        self.get_logger().info(f"{robot} walker ready: send geometry_msgs/Twist on {self.resolve_topic_name('cmd_vel')}")

    def on_cmd(self, m: Twist):
        self.cmd = np.array([m.linear.x, m.linear.y, m.angular.z])
        self.cmd_time = self.get_clock().now()

    def on_imu(self, m: Imu):
        q = m.orientation
        self.rpy = quat_to_rpy(q.x, q.y, q.z, q.w)
        self.gyro = np.array([m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z])

    def on_js(self, m: JointState):
        self.js_pos.update(zip(m.name, m.position))
        if m.velocity:
            self.js_vel.update(zip(m.name, m.velocity))

    def estimate_velocity(self) -> np.ndarray | None:
        """Body velocity from the stance legs' joint velocities (leg odometry)."""
        legs = getattr(self.gait, "legs", None)
        if legs is None or not self.js_vel:
            return None
        vs = []
        for leg, limb in legs.items():
            if self.gait.in_swing(leg):
                continue
            q = np.array([self.js_pos.get(n, 0.0) for n in limb.names])
            dq = np.array([self.js_vel.get(n, 0.0) for n in limb.names])
            _, p, jv, _ = limb.jacobian(q)
            vs.append(-(jv @ dq) - np.cross(self.gyro, p))
        if not vs:
            return None
        v = np.mean(vs, axis=0)[:2]
        self.v_est += 0.1 * (v - self.v_est)
        return self.v_est

    def tick(self):
        now = self.get_clock().now()
        if not self.js_pos:
            return
        if self.last is None:
            self.last = now
            self.start_q = dict(self.js_pos)
            return
        dt = (now - self.last).nanoseconds * 1e-9
        self.last = now
        if dt <= 0.0 or dt > 0.1:
            return
        cmd = self.cmd
        if self.cmd_time is None or (now - self.cmd_time).nanoseconds * 1e-9 > self.cmd_timeout:
            cmd = np.zeros(3)
        if hasattr(self.gait, "q_meas"):
            self.gait.q_meas = self.js_pos
        q = self.gait.update(dt, cmd, self.rpy, self.estimate_velocity())
        if self.blend < 1.0:
            # ease from the pose the robot is holding into the gait's posture over
            # `startup` seconds instead of stepping all joints at once
            self.blend = min(1.0, self.blend + dt / self.startup)
            q = {n: self.start_q.get(n, v) + (v - self.start_q.get(n, v)) * self.blend for n, v in q.items()}
        names = list(q)
        msg = JointTrajectory()
        msg.joint_names = names
        pt = JointTrajectoryPoint()
        pt.positions = [float(q[n]) for n in names]
        if self.prev_q is not None:
            pt.velocities = [float((q[n] - self.prev_q.get(n, q[n])) / dt) for n in names]
        pt.time_from_start = Duration(nanosec=int(self.lead * 1e9))
        msg.points = [pt]
        self.prev_q = q
        self.pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = Walker()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
