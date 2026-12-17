"""Republish Gazebo's clock to ROS at a low rate, for nodes that don't need every physics step.

Gazebo publishes its clock every physics step (500 Hz at 2 ms). Every ROS node with
use_sim_time receives all of it: an idle Python node then spends about a quarter of a CPU core
on the clock alone, and one with a MultiThreadedExecutor about a whole core. With a dozen fleet
nodes that starves the walking policies (the G1, a biped, then can't keep its balance).

This node subscribes to the Gazebo clock throttled inside gz-transport (so the Python callback
runs only ``rate`` times a second) and publishes it as rosgraph_msgs/Clock on ``topic``. The
fleet nodes are remapped onto it (``/clock:=/clock_slow``); the walking policies, which time
their 50 Hz steps on the clock, keep the full-rate /clock.

Parameters  world_clock (gz topic, default /clock), topic (ROS, default /clock_slow),
            rate (Hz, default 100)
"""
from __future__ import annotations

import rclpy
from builtin_interfaces.msg import Time
from gz.msgs10.clock_pb2 import Clock as GzClock
from gz.transport13 import Node as GzNode
from gz.transport13 import SubscribeOptions
from rclpy.node import Node
from rosgraph_msgs.msg import Clock


class ClockThrottle(Node):
    def __init__(self):
        super().__init__("clock_throttle")
        gz_topic = self.declare_parameter("world_clock", "/clock").value
        topic = self.declare_parameter("topic", "/clock_slow").value
        rate = float(self.declare_parameter("rate", 100.0).value)
        self.pub = self.create_publisher(Clock, topic, 10)
        opts = SubscribeOptions()
        opts.msgs_per_sec = int(rate)
        self.gz = GzNode()
        if not self.gz.subscribe(GzClock, gz_topic, self._on_clock, opts):
            raise RuntimeError(f"cannot subscribe to the Gazebo clock {gz_topic}")
        self.get_logger().info(f"Gazebo {gz_topic} -> {topic} at {rate:.0f} Hz")

    def _on_clock(self, msg: GzClock):  # gz-transport thread
        self.pub.publish(Clock(clock=Time(sec=msg.sim.sec, nanosec=msg.sim.nsec)))


def main():
    rclpy.init()
    node = ClockThrottle()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
