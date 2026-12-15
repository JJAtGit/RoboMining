"""Articulated hauler driver: steers and drives from the fleet's cmd_vel and tips its bed.

* subscribes  cmd_vel (geometry_msgs/Twist from the fleet agent),
              arm_gesture (std_msgs/String "<action>:<seconds>": ``dump`` tips the bed)
* publishes   articulation_controller/commands, wheel_velocity_controller/commands,
              dump_bed_controller/commands (std_msgs/Float64MultiArray),
              ore/detach (std_msgs/Empty, bridged to Gazebo: lets the ore load go)

The fleet's ground controller asks for turns on the spot; an articulated frame cannot do
that, so the steering creeps forward on full lock instead (kinematics.hauler_drive).
"""
from __future__ import annotations

import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import Empty, Float64MultiArray, String

from .actions import DUMP_RELEASE, bed_angle, parse_action
from .kinematics import hauler_drive


class Hauler(Node):
    def __init__(self):
        super().__init__("hauler")
        # articulation_joint turns the rear chassis relative to the front (base_link), so the
        # front-relative-to-rear angle kinematics.hauler_drive gives is the joint angle negated
        self.declare_parameter("steer_sign", -1.0)
        self.declare_parameter("cmd_timeout", 0.5)
        self.sign = float(self.get_parameter("steer_sign").value)
        self.timeout = float(self.get_parameter("cmd_timeout").value)
        cb = ReentrantCallbackGroup()
        self.art_pub = self.create_publisher(Float64MultiArray, "articulation_controller/commands", 10)
        self.wheel_pub = self.create_publisher(Float64MultiArray, "wheel_velocity_controller/commands", 10)
        self.bed_pub = self.create_publisher(Float64MultiArray, "dump_bed_controller/commands", 10)
        self.detach_pub = self.create_publisher(Empty, "ore/detach", 10)
        self.create_subscription(Twist, "cmd_vel", self._on_cmd, 10, callback_group=cb)
        self.create_subscription(String, "arm_gesture", self._on_action, 10, callback_group=cb)
        self.create_subscription(JointState, "joint_states", self._on_joints, 10, callback_group=cb)
        self.articulation = None    # measured, front relative to rear (kinematics convention)
        self.last_cmd = 0.0
        self.dumping = threading.Lock()
        self.create_timer(0.1, self._watchdog, callback_group=cb)
        self.get_logger().info("hauler ready")

    def _publish(self, art: float, wheels):
        self.art_pub.publish(Float64MultiArray(data=[float(self.sign * art)]))
        self.wheel_pub.publish(Float64MultiArray(data=[float(w) for w in wheels]))

    def _on_joints(self, msg: JointState):
        if "articulation_joint" in msg.name:
            self.articulation = self.sign * msg.position[msg.name.index("articulation_joint")]

    def _on_cmd(self, msg: Twist):
        self.last_cmd = time.monotonic()
        art, wheels = hauler_drive(msg.linear.x, msg.angular.z, actual=self.articulation)
        self._publish(art, wheels)

    def _watchdog(self):
        # the agent stops publishing when it stops: brake rather than roll on
        if self.last_cmd and time.monotonic() - self.last_cmd > self.timeout:
            self.wheel_pub.publish(Float64MultiArray(data=[0.0] * 4))
            self.last_cmd = 0.0

    def _on_action(self, msg: String):
        action, _, seconds = parse_action(msg.data)
        if action == "dump" and seconds > 0:
            threading.Thread(target=self._dump, args=(seconds,), daemon=True).start()

    def _dump(self, seconds: float):
        if not self.dumping.acquire(blocking=False):
            return
        try:
            clock = self.get_clock()
            t0 = clock.now().nanoseconds
            released = False
            while rclpy.ok():
                f = (clock.now().nanoseconds - t0) / 1e9 / seconds
                self.bed_pub.publish(Float64MultiArray(data=[bed_angle(f)]))
                if not released and f >= DUMP_RELEASE:
                    self.detach_pub.publish(Empty())
                    released = True
                    self.get_logger().info("bed up: ore load released")
                if f >= 1.0:
                    break
                time.sleep(0.05)
        finally:
            self.dumping.release()


def main(args=None):
    rclpy.init(args=args)
    node = Hauler()
    ex = MultiThreadedExecutor(num_threads=2)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
