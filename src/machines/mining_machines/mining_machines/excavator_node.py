"""Excavator driver: drives the tracks from the fleet's cmd_vel and runs dig / load cycles.

* subscribes  cmd_vel (geometry_msgs/Twist from the fleet agent), odom, joint_states,
              arm_gesture (std_msgs/String "<action>:<seconds>": dig, load_truck=<hauler>,
              excavate=<hauler>*<passes>; see actions.py),
              /<hauler>/odom and /<hauler>/joint_states for the hauler it is loading
* publishes   track_drive_controller/cmd_vel (TwistStamped, diff_drive_controller on Jazzy),
              arm_trajectory_controller/joint_trajectory

Loading spawns the ore load model on the hauler's bed (ros_gz_sim create) when the first
bucket goes in; the hauler's detachable joint picks it up (mining_hauler_description).
"""
from __future__ import annotations

import math
import subprocess
import threading
import time

import rclpy
from builtin_interfaces.msg import Duration
from geometry_msgs.msg import Twist, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

from .actions import (DIG_SHARE, LOAD_RELEASE, dig_keyframes, load_keyframes, ore_sdf, parse_action,
                      parse_excavate)
from .kinematics import ARM_JOINTS, HAULER_BED_TOP, hauler_bed_xy, swing_to


def _yaw(q) -> float:
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


class Excavator(Node):
    def __init__(self):
        super().__init__("excavator")
        self.declare_parameter("world_name", "open_pit_mine")
        self.declare_parameter("muckpile", [0.0, 0.0])
        self.world = self.get_parameter("world_name").value
        self.pile = tuple(self.get_parameter("muckpile").value)
        cb = ReentrantCallbackGroup()
        self.lock = threading.Lock()
        self.pose = None            # ((x, y, z), yaw)
        self.joints = {}
        self.haulers = {}           # name -> {"pose": ((x, y, z), yaw), "art": float}
        self.loaded = {}            # hauler -> loads spawned this run
        self.busy = threading.Lock()

        self.track_pub = self.create_publisher(TwistStamped, "track_drive_controller/cmd_vel", 10)
        self.arm_pub = self.create_publisher(JointTrajectory, "arm_trajectory_controller/joint_trajectory", 10)
        self.create_subscription(Twist, "cmd_vel", self._on_cmd, 10, callback_group=cb)
        self.create_subscription(Odometry, "odom", self._on_odom, 10, callback_group=cb)
        self.create_subscription(JointState, "joint_states", self._on_joints, 10, callback_group=cb)
        self.create_subscription(String, "arm_gesture", self._on_action, 10, callback_group=cb)
        self.get_logger().info(f"excavator ready (muckpile at {self.pile[0]:.1f}, {self.pile[1]:.1f})")

    # ------------------------------------------------------------------ inputs
    def _on_cmd(self, msg: Twist):
        out = TwistStamped()
        out.header.stamp = self.get_clock().now().to_msg()
        out.twist = msg
        self.track_pub.publish(out)

    def _on_odom(self, msg: Odometry):
        p = msg.pose.pose
        with self.lock:
            self.pose = ((p.position.x, p.position.y, p.position.z), _yaw(p.orientation))

    def _on_joints(self, msg: JointState):
        with self.lock:
            self.joints.update(zip(msg.name, msg.position))

    def _watch_hauler(self, name: str):
        if name in self.haulers:
            return
        self.haulers[name] = {"pose": None, "art": 0.0}

        def odom(msg, n=name):
            p = msg.pose.pose
            with self.lock:
                self.haulers[n]["pose"] = ((p.position.x, p.position.y, p.position.z), _yaw(p.orientation))

        def joints(msg, n=name):
            if "articulation_joint" in msg.name:
                with self.lock:
                    self.haulers[n]["art"] = msg.position[msg.name.index("articulation_joint")]

        self.create_subscription(Odometry, f"/{name}/odom", odom, 10)
        self.create_subscription(JointState, f"/{name}/joint_states", joints, 10)

    # ----------------------------------------------------------------- actions
    def _on_action(self, msg: String):
        action, arg, seconds = parse_action(msg.data)
        if action not in ("dig", "load_truck", "excavate") or seconds <= 0:
            return
        if action in ("load_truck", "excavate") and arg:
            self._watch_hauler(parse_excavate(arg)[0])
        # the agent's dwell is the action's length; run it beside the executor
        threading.Thread(target=self._run, args=(action, arg, seconds), daemon=True).start()

    def _run(self, action, arg, seconds):
        if not self.busy.acquire(blocking=False):
            self.get_logger().warn(f"{action} ignored: still busy with the previous cycle")
            return
        try:
            if action == "dig":
                self._dig(seconds)
            elif action == "load_truck":
                self._load(arg, seconds)
            else:
                truck, passes = parse_excavate(arg)
                each = seconds / passes
                for i in range(passes):
                    self.get_logger().info(f"pass {i + 1}/{passes}: dig, then load {truck}")
                    self._dig(each * DIG_SHARE)
                    self._load(truck, each * (1.0 - DIG_SHARE))
        finally:
            self.busy.release()

    def _state(self):
        with self.lock:
            return self.pose, self.joints.get("cab_swing_joint", 0.0)

    def _dig(self, seconds):
        """One dig pass at the muckpile; returns when it is done (sim time)."""
        pose, swing_now = self._state()
        if pose is None:
            self.get_logger().warn("dig: no odometry yet")
            return
        (x, y, _), yaw = pose
        self._send(dig_keyframes(swing_to((x, y), yaw, self.pile, swing_now)), seconds)
        self._sleep_sim(seconds)

    def _load(self, hauler, seconds):
        """Swing to ``hauler``'s bed as it stands now, tip the bucket in, swing back to the
        muckpile; returns when it is done (sim time)."""
        pose, swing_now = self._state()
        hpose = art = None
        for _ in range(40):  # the hauler's odometry may take a moment to arrive
            with self.lock:
                h = self.haulers.get(hauler, {})
                hpose, art = h.get("pose"), h.get("art", 0.0)
            if hpose is not None:
                break
            time.sleep(0.05)
        if pose is None or hpose is None:
            self.get_logger().warn(f"load_truck: no odometry from {'the excavator' if pose is None else hauler}")
            self._sleep_sim(seconds)
            return
        (x, y, _), yaw = pose
        (hx, hy, hz), hyaw = hpose
        bed = hauler_bed_xy((hx, hy), hyaw, art)
        reach = math.dist((x, y), bed)
        swing_bed = swing_to((x, y), yaw, bed, swing_now)
        swing_pile = swing_to((x, y), yaw, self.pile, swing_bed)
        self.get_logger().info(f"loading {hauler}: bed {reach:.1f} m away, swing "
                               f"{math.degrees(swing_bed - swing_now):+.0f} deg")
        self._send(load_keyframes(swing_now, swing_bed, reach, swing_pile), seconds)
        # the first bucket into an empty bed brings the load model into the world, as the
        # bucket tips (sim time: the sim may run slower than real time)
        if self.loaded.get(hauler, 0) == 0:
            self.loaded[hauler] = 1
            self._sleep_sim(seconds * LOAD_RELEASE)
            # the rear body turns by the joint angle about the hinge
            self._spawn_ore(hauler, bed, hz, hyaw + art)
            self._sleep_sim(seconds * (1.0 - LOAD_RELEASE))
        else:
            self._sleep_sim(seconds)

    def _sleep_sim(self, seconds: float):
        clock = self.get_clock()
        end = clock.now().nanoseconds + int(seconds * 1e9)
        while rclpy.ok() and clock.now().nanoseconds < end:
            time.sleep(0.05)

    def _send(self, keyframes, seconds):
        traj = JointTrajectory()
        traj.joint_names = list(ARM_JOINTS)
        for frac, q in keyframes:
            pt = JointTrajectoryPoint()
            pt.positions = [float(v) for v in q]
            t = frac * seconds
            pt.time_from_start = Duration(sec=int(t), nanosec=int((t % 1) * 1e9))
            traj.points.append(pt)
        self.arm_pub.publish(traj)

    def _spawn_ore(self, hauler, bed_xy, ground_z, bed_yaw):
        name = f"{hauler}_ore"
        z = ground_z + HAULER_BED_TOP + 0.3
        cmd = ["ros2", "run", "ros_gz_sim", "create", "-world", self.world, "-name", name,
               "-string", ore_sdf(name), "-x", f"{bed_xy[0]:.3f}", "-y", f"{bed_xy[1]:.3f}",
               "-z", f"{z:.3f}", "-Y", f"{bed_yaw:.4f}"]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        if res.returncode != 0:
            self.get_logger().warn(f"ore load for {hauler} not spawned: {res.stderr.strip()[-200:]}")
        else:
            self.get_logger().info(f"ore load in {hauler}'s bed")


def main(args=None):
    rclpy.init(args=args)
    node = Excavator()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
