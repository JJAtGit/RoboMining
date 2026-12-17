"""ROS 2 node running a trained locomotion policy on a Gazebo Unitree robot.

Subscribes  cmd_vel (Twist, body frame), imu (Imu), odom (Odometry: base velocity in the
            body frame), joint_states
Publishes   joint_trajectory_controller/joint_trajectory: the policy's joint targets every
            policy step (50 Hz). The controller's PD gains must be the training gains
            (<robot>_policy_controllers.yaml); unitree_gz.launch.py selects them.

Parameters  robot (go2|a2|g1), policy (path; default: the package's policies/<robot>.npz),
            cmd_timeout (s), startup (s: blend from the spawn pose to the policy's default),
            gantry (bool): the robot hangs on a static anchor until the node is driving the
            joints; at the end of the startup blend it publishes gantry/detach (std_msgs/Empty)
            to let go (see robomining_bringup/launch/legged.py),
            wait_for_release (bool, with gantry): after the startup blend, stay on the gantry
            until a message on /walkers/release (std_msgs/Empty) arrives (or release_timeout s
            of sim time pass). The fleet launch releases every walking robot together once all
            robots' controllers are up: switching a robot's controllers on stalls the sim, and a
            robot already standing on its own feet can fall in that stall (the G1 did),
            max_accel (m/s^2), max_ang_accel (rad/s^2): the command is slew-limited, because
            the policies were trained on (mostly) gentle command changes; an instant reversal
            from 1 m/s could tip the A2
Subscribes  arm_gesture (std_msgs/String 'name:seconds', e.g. 'collect_sample:6'): play a
            scripted arm gesture over the policy (gestures.py; robots with arms only). The
            fleet's robot agent sends its waypoint actions here.
            carry_max_ang (rad/s): turn-rate cap while a gesture moves the arms (scooping,
            placing). The policy balances with its arms; with them held in front of the chest
            the G1 fell turning on the spot at 0.6 rad/s, and stayed up at 0.3.
"""
from __future__ import annotations

import os

import numpy as np
import rclpy
from ament_index_python.packages import get_package_share_directory
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import Empty, String
from sensor_msgs.msg import Imu, JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from . import gestures
from .policy import Policy

DETACH_TIME = 0.1  # s of gantry/detach messages before the policy takes over
LEAD = 0.002  # s: the set-point ramp inside the controller; Isaac Lab steps the target


class PolicyNode(Node):
    def __init__(self):
        super().__init__("locomotion_policy")
        robot = self.declare_parameter("robot", "go2").value
        path = self.declare_parameter("policy", "").value or os.path.join(
            get_package_share_directory("unitree_locomotion"), "policies", f"{robot}.npz")
        self.cmd_timeout = self.declare_parameter("cmd_timeout", 0.5).value
        self.gantry = self.declare_parameter("gantry", False).value
        # on the gantry the robot cannot fall, so take time to settle into the default pose
        self.startup = self.declare_parameter("startup", 1.0 if self.gantry else 0.2).value
        self.released = not self.gantry
        self.wait_for_release = bool(self.declare_parameter("wait_for_release", False).value) and self.gantry
        self.release_timeout = float(self.declare_parameter("release_timeout", 180.0).value)
        self.release_ok = not self.wait_for_release
        self.detach_start = None  # sim time of the first gantry/detach
        if self.wait_for_release:
            latched = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                                 durability=DurabilityPolicy.TRANSIENT_LOCAL)
            self.create_subscription(Empty, "/walkers/release", self.on_release, latched)
        self.max_accel = self.declare_parameter("max_accel", 1.0).value
        self.max_ang_accel = self.declare_parameter("max_ang_accel", 2.0).value
        self.carry_max_ang = float(self.declare_parameter("carry_max_ang", 0.3).value)
        self.cmd_smooth = np.zeros(3)
        self.policy = Policy(path)
        if self.policy.robot != robot:
            raise RuntimeError(f"{path} is a {self.policy.robot} policy, not {robot}")
        n = len(self.policy.joint_names)
        self.q = np.zeros(n)
        self.dq = np.zeros(n)
        self.have = {"js": False, "imu": False, "odom": False}
        self.quat = np.array([0.0, 0.0, 0.0, 1.0])
        self.ang_vel = np.zeros(3)
        self.lin_vel = np.zeros(3)
        self.cmd = np.zeros(3)
        self.cmd_time = None
        self.t0 = None
        self.q_start = None
        self.last_tick = None   # sim time of the previous tick, to spot missed policy steps
        self.late_ticks = 0
        self.worst_gap = 0.0

        self.gesture = None
        self.has_arms = all(j in self.policy.joint_names for j in gestures.REST)
        if self.has_arms:
            self.create_subscription(String, "arm_gesture", self.on_gesture, 10)
        self.create_subscription(Twist, "cmd_vel", self.on_cmd, 10)
        self.create_subscription(Imu, "imu", self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, "odom", self.on_odom, qos_profile_sensor_data)
        self.create_subscription(JointState, "joint_states", self.on_js, qos_profile_sensor_data)
        self.pub = self.create_publisher(JointTrajectory, "joint_trajectory_controller/joint_trajectory", 10)
        self.detach_pub = self.create_publisher(Empty, "gantry/detach", 10)
        self.timer = self.create_timer(self.policy.dt, self.tick)
        self.get_logger().info(f"{robot} policy {os.path.basename(path)} "
                               f"({len(self.policy.action_names)} actions, {1 / self.policy.dt:.0f} Hz)")

    def on_release(self, _msg: Empty):
        if not self.release_ok:
            self.get_logger().info("release signal: every robot is up")
        self.release_ok = True

    def on_cmd(self, msg: Twist):
        self.cmd = self.policy.clip_command(msg.linear.x, msg.linear.y, msg.angular.z)
        self.cmd_time = self.get_clock().now()

    def on_gesture(self, msg: String):
        now = self.get_clock().now().nanoseconds * 1e-9
        g = gestures.parse(msg.data, now, self.gesture)
        if g is not self.gesture:
            self.get_logger().info(f"arm gesture: {g.name} ({g.duration:.1f} s)" if g else "arm gesture: stop")
        self.gesture = g

    def arm_override(self, now):
        if self.gesture is None:
            return None, 0.0
        t = now.nanoseconds * 1e-9
        if self.gesture.finished(t):
            self.gesture = None
            return None, 0.0
        return self.gesture.at(t)

    def on_imu(self, msg: Imu):
        o, w = msg.orientation, msg.angular_velocity
        self.quat = np.array([o.x, o.y, o.z, o.w])
        self.ang_vel = np.array([w.x, w.y, w.z])
        self.have["imu"] = True

    def on_odom(self, msg: Odometry):
        v = msg.twist.twist.linear
        self.lin_vel = np.array([v.x, v.y, v.z])
        self.have["odom"] = True

    def on_js(self, msg: JointState):
        index = {n: i for i, n in enumerate(msg.name)}
        try:
            idx = [index[n] for n in self.policy.joint_names]
        except KeyError:
            return
        self.q = np.array(msg.position)[idx]
        self.dq = np.array(msg.velocity)[idx] if msg.velocity else np.zeros(len(idx))
        self.have["js"] = True

    def command(self) -> np.ndarray:
        """Latest command (zero when stale), slew-limited per policy step."""
        target = np.zeros(3)
        if self.cmd_time is not None:
            age = (self.get_clock().now() - self.cmd_time).nanoseconds * 1e-9
            if age < self.cmd_timeout:
                target = self.cmd.copy()
        if self.gesture is not None:   # arms held by a gesture: turn gently (see carry_max_ang)
            target[2] = float(np.clip(target[2], -self.carry_max_ang, self.carry_max_ang))
        step = np.array([self.max_accel, self.max_accel, self.max_ang_accel]) * self.policy.dt
        self.cmd_smooth += np.clip(target - self.cmd_smooth, -step, step)
        return self.cmd_smooth.copy()

    def tick(self):
        if not all(self.have.values()):
            return
        now = self.get_clock().now()
        if now.nanoseconds == 0:  # no /clock yet (use_sim_time)
            return
        if self.t0 is None:
            self.t0, self.q_start = now, self.q.copy()
            self.policy.reset()
            self.cmd_smooth[:] = 0.0
        elapsed = (now - self.t0).nanoseconds * 1e-9
        self.check_timing(now)
        if (not self.release_ok and self.wait_for_release and elapsed >= self.startup + self.release_timeout):
            self.get_logger().warn(f"no release signal after {self.release_timeout:.0f} s: letting go anyway")
            self.release_ok = True
        if elapsed >= self.startup and not self.released and self.release_ok:
            self.detach_pub.publish(Empty())
            if self.detach_start is None:
                self.detach_start = now
            # a few messages and time for the joint to let go, then start walking. Timed from
            # the first detach, not from start-up: after a long wait for the release signal
            # the policy otherwise started while the robot still hung, and the G1 then landed
            # leaning and turning
            if (now - self.detach_start).nanoseconds * 1e-9 >= DETACH_TIME:
                self.released = True
                self.policy.reset()
                self.cmd_smooth[:] = 0.0
                self.get_logger().info("released from the gantry")
        if elapsed < self.startup or not self.released:
            a = min(1.0, elapsed / self.startup)
            target = (1 - a) * self.q_start + a * self.policy.default
        else:
            override, weight = self.arm_override(now)
            target = self.policy.step(self.lin_vel, self.ang_vel, self.quat, self.command(), self.q, self.dq,
                                      override, weight)
        msg = JointTrajectory()
        msg.joint_names = self.policy.joint_names
        pt = JointTrajectoryPoint()
        pt.positions = target.tolist()
        pt.velocities = [0.0] * len(target)
        pt.time_from_start.nanosec = int(LEAD * 1e9)
        msg.points = [pt]
        self.pub.publish(msg)

    def check_timing(self, now):
        """Warn (at most every 10 s) when policy steps arrive late in sim time. The policy was
        trained at a fixed 50 Hz; a CPU-starved node that misses steps can trip the robot."""
        if self.last_tick is not None:
            gap = (now - self.last_tick).nanoseconds * 1e-9
            if gap > 1.5 * self.policy.dt:
                self.late_ticks += 1
                self.worst_gap = max(self.worst_gap, gap)
                if self.late_ticks == 1 or self.late_ticks % 100 == 0:
                    self.get_logger().warn(
                        f"{self.late_ticks} late policy steps so far (worst gap {self.worst_gap * 1e3:.0f} ms, "
                        f"expected {self.policy.dt * 1e3:.0f} ms): the node is short of CPU",
                        throttle_duration_sec=10.0)
        self.last_tick = now


def main():
    rclpy.init()
    node = PolicyNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
