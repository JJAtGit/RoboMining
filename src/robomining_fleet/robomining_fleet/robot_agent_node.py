"""Per-robot agent: runs in the robot's namespace (e.g. /go2_scout).

* subscribes  odom                       (world-frame nav_msgs/Odometry)
* publishes   cmd_vel                    (geometry_msgs/Twist)
* publishes   /fleet/status              (RobotStatus heartbeat, 5 Hz)
* subscribes  /fleet/status              (the others: ground robots keep their distance)
* publishes   arm_gesture                (std_msgs/String 'action:seconds' at each waypoint action;
                                          the G1's policy node plays a matching arm gesture)
* publishes   gimbal/{yaw,pitch}/cmd_pos (std_msgs/Float64, radians: while following, the
                                          drone's gimbal camera tracks the target; nadir after)
* serves      execute_task               (ExecuteTask action: follow waypoints, perform actions)

Waypoint actions (collect_sample, inspect, load, dump, ...) are timed dwells for
now; they are the hook where manipulation / perception skills plug in later.
"""
from __future__ import annotations

import math
import signal
import threading
import time

import rclpy
from geometry_msgs.msg import Twist
from nav_msgs.msg import Odometry
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import Float64, String

from robomining_interfaces.action import ExecuteTask
from robomining_interfaces.msg import RobotStatus

from .control import (GIMBAL_NADIR, VelocityEstimate, air_cmd, face_cmd, feed_forward, follow_point,
                      following_speed, gimbal_aim, ground_cmd, yaw_from_quat)


class RobotAgent(Node):
    def __init__(self):
        super().__init__("robot_agent")
        self.robot_id = self.declare_parameter("robot_id", "robot").value
        self.robot_type = self.declare_parameter("robot_type", "generic").value
        self.kind = self.declare_parameter("kind", "ground").value
        self.caps = list(self.declare_parameter("capabilities", ["goto"]).value)
        self.max_lin = float(self.declare_parameter("max_linear_speed", 1.0).value)
        self.max_ang = float(self.declare_parameter("max_angular_speed", 1.0).value)
        self.tol = float(self.declare_parameter("goal_tolerance", 2.0 if self.kind == "ground" else 1.5).value)
        # last waypoint of a task: park precisely in the slot / touch down
        self.final_tol = float(self.declare_parameter("final_tolerance", 1.0 if self.kind == "ground" else 0.3).value)
        self.stall_timeout = float(self.declare_parameter("stall_timeout", 60.0).value)

        self._lock = threading.Lock()
        self.odom: Odometry | None = None
        self.state, self.task_id, self.battery = "IDLE", "", 100.0
        cb = ReentrantCallbackGroup()
        self.cmd_pub = self.create_publisher(Twist, "cmd_vel", 10)
        self.status_pub = self.create_publisher(RobotStatus, "/fleet/status", 10)
        self.gesture_pub = self.create_publisher(String, "arm_gesture", 10)
        self.gimbal_pubs = {a: self.create_publisher(Float64, f"gimbal/{a}/cmd_pos", 10)
                            for a in ("yaw", "pitch")}
        self.create_subscription(Odometry, "odom", self._on_odom, 10, callback_group=cb)
        self.others: dict[str, tuple] = {}  # robot_id -> (x, y, monotonic time) of moving ground robots
        self.poses: dict[str, tuple] = {}   # robot_id -> ((x, y, z), yaw, monotonic time, sim stamp) of every robot
        self.create_subscription(RobotStatus, "/fleet/status", self._on_status, 50, callback_group=cb)
        self.create_timer(0.2, self._publish_status, callback_group=cb)
        self._server = ActionServer(
            self, ExecuteTask, "execute_task", execute_callback=self._execute,
            goal_callback=self._on_goal, cancel_callback=lambda _: CancelResponse.ACCEPT,
            callback_group=cb)
        self.get_logger().info(f"{self.robot_id} ({self.robot_type}, {self.kind}) ready, caps={self.caps}")

    # ------------------------------------------------------------- callbacks
    def _on_odom(self, msg: Odometry):
        with self._lock:
            self.odom = msg

    def _on_status(self, msg: RobotStatus):
        """Track the other busy ground robots (parked, idle ones are not in the traffic)."""
        if msg.robot_id == self.robot_id:
            return
        p, q = msg.pose.position, msg.pose.orientation
        with self._lock:
            if msg.state != "OFFLINE":
                stamp = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9   # sim time
                self.poses[msg.robot_id] = ((p.x, p.y, p.z), yaw_from_quat(q.x, q.y, q.z, q.w), time.monotonic(),
                                            stamp)
            if msg.kind == "ground" and msg.state == "BUSY":
                self.others[msg.robot_id] = (msg.pose.position.x, msg.pose.position.y, time.monotonic())
            else:
                self.others.pop(msg.robot_id, None)

    def _traffic(self):
        now = time.monotonic()
        with self._lock:
            return [(x, y) for x, y, t in self.others.values() if now - t < 2.0]

    def _on_goal(self, goal):
        if self.state == "BUSY":
            self.get_logger().warn(f"rejecting {goal.task_id}: busy with {self.task_id}")
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _publish_status(self):
        m = RobotStatus()
        m.header.stamp = self.get_clock().now().to_msg()
        m.header.frame_id = "world"
        m.robot_id, m.robot_type, m.kind = self.robot_id, self.robot_type, self.kind
        m.capabilities = self.caps
        with self._lock:
            have = self.odom is not None
            if have:
                m.pose = self.odom.pose.pose
        m.state = self.state if have else "OFFLINE"
        m.current_task_id = self.task_id
        m.battery_pct = float(self.battery)
        self.status_pub.publish(m)

    # -------------------------------------------------------------- helpers
    def _pose(self):
        with self._lock:
            o = self.odom
        if o is None:
            return None
        p, q = o.pose.pose.position, o.pose.pose.orientation
        return (p.x, p.y, p.z), yaw_from_quat(q.x, q.y, q.z, q.w)

    def _stop(self):
        self.cmd_pub.publish(Twist())

    def _sleep_sim(self, seconds: float, goal_handle) -> bool:
        """Sleep in simulation time; returns False if cancelled."""
        clock = self.get_clock()
        end = clock.now().nanoseconds + int(seconds * 1e9)
        while clock.now().nanoseconds < end:
            if goal_handle.is_cancel_requested or not rclpy.ok():
                return False
            time.sleep(0.05)
        return True

    # ------------------------------------------------------------- execution
    def _execute(self, goal_handle):
        g = goal_handle.request
        self.state, self.task_id = "BUSY", g.task_id
        t0 = self.get_clock().now()
        res = ExecuteTask.Result()
        fb = ExecuteTask.Feedback()
        wps = [(p.x, p.y, p.z) for p in g.waypoints]
        loops = max(1, g.loops)
        self.get_logger().info(f"task {g.task_id} ({g.task_type}): {len(wps)} waypoints x{loops}"
                               f" via {' > '.join(n for n in g.route if n)}")
        ok, msg = True, "done"
        try:
            if g.task_type == "follow":
                for wp in wps:  # e.g. the climb off the parking slot
                    ok, msg = self._drive_to(wp, goal_handle, fb, self.tol)
                    if not ok:
                        raise _Abort(msg)
                ok, msg = self._follow(g, goal_handle, fb)
                if not ok:
                    raise _Abort(msg)
                loops = 0
            for loop in range(loops):
                for i, wp in enumerate(wps):
                    fb.waypoint_index, fb.waypoint_count, fb.loop = i, len(wps), loop
                    last = loop == loops - 1 and i == len(wps) - 1
                    ok, msg = self._drive_to(wp, goal_handle, fb, self.final_tol if last else self.tol)
                    if not ok:
                        raise _Abort(msg)
                    act = g.waypoint_actions[i] if i < len(g.waypoint_actions) else ""
                    if act:
                        dur = g.action_durations[i] if i < len(g.action_durations) else 2.0
                        fb.phase = "ACTING"
                        goal_handle.publish_feedback(fb)
                        self.get_logger().info(f"[{g.task_id}] {act} at wp {i} ({dur:.0f}s)")
                        self.gesture_pub.publish(String(data=f"{act}:{dur:.1f}"))
                        if not self._sleep_sim(dur, goal_handle):
                            raise _Abort("cancelled")
        except _Abort as e:
            ok, msg = False, str(e)
        res.success, res.message = ok, msg
        if not rclpy.ok():  # node shutting down mid-task: nothing left to publish to
            self.state, self.task_id = "IDLE", ""
            return res
        self._stop()
        res.elapsed_s = (self.get_clock().now() - t0).nanoseconds / 1e9
        if ok:
            goal_handle.succeed()
        elif goal_handle.is_cancel_requested:
            goal_handle.canceled()
        else:
            goal_handle.abort()
        self.get_logger().info(f"task {g.task_id} {'SUCCEEDED' if ok else 'FAILED'}: {msg} "
                               f"({res.elapsed_s:.0f}s sim)")
        self.state, self.task_id = "IDLE", ""
        return res

    def _drive_to(self, wp, goal_handle, fb, tol):
        clock = self.get_clock()
        best, best_t = math.inf, clock.now().nanoseconds
        fb.phase = "MOVING"
        last_fb = 0.0
        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                return False, "cancelled"
            pose = self._pose()
            if pose is None:
                time.sleep(0.1)
                continue
            (x, y, z), yaw = pose
            cmd = Twist()
            if self.kind == "air":
                vx, vy, vz, wz, dist = air_cmd((x, y, z), yaw, wp, self.max_lin, self.max_ang)
                cmd.linear.x, cmd.linear.y, cmd.linear.z, cmd.angular.z = vx, vy, vz, wz
            else:
                v, w, dist = ground_cmd((x, y, yaw), wp, self.max_lin, self.max_ang)
                # keep a gap to the robot ahead (a hauler caught up a walking G1 on the ramp)
                v = following_speed((x, y, yaw), self._traffic(), v)
                cmd.linear.x, cmd.angular.z = v, w
            if dist < tol:
                if self.kind == "air":
                    self._stop()
                return True, "reached"
            self.cmd_pub.publish(cmd)
            now = clock.now().nanoseconds
            if dist < best - 0.5:
                best, best_t = dist, now
            elif (now - best_t) / 1e9 > self.stall_timeout:
                self._stop()
                return False, f"stalled {dist:.1f} m from waypoint {fb.waypoint_index}"
            self.battery = max(0.0, self.battery - 0.0005)
            if time.monotonic() - last_fb > 1.0:
                fb.distance_to_waypoint = float(dist)
                goal_handle.publish_feedback(fb)
                last_fb = time.monotonic()
            time.sleep(0.05)
        return False, "shutdown"


    def _aim_gimbal(self, gyaw, pitch):
        for axis, v in (("yaw", gyaw), ("pitch", pitch)):
            self.gimbal_pubs[axis].publish(Float64(data=float(v)))

    def _follow(self, g, goal_handle, fb):
        try:
            return self._follow_loop(g, goal_handle, fb)
        finally:
            self._aim_gimbal(*GIMBAL_NADIR)   # back to looking straight down

    def _follow_loop(self, g, goal_handle, fb):
        """Keep station behind and above ``g.target_robot`` until the task is cancelled (the
        allocator ends it once the target has parked). Air robots only."""
        target = g.target_robot
        self.get_logger().info(f"[{g.task_id}] following {target}: {g.follow_height:.0f} m above, "
                               f"{g.follow_behind:.0f} m behind")
        fb.phase = "FOLLOWING"
        last_fb = 0.0
        tvel = VelocityEstimate()
        while rclpy.ok():
            if goal_handle.is_cancel_requested:
                return False, "cancelled"
            pose = self._pose()
            with self._lock:
                tp = self.poses.get(target)
            if pose is None or tp is None or time.monotonic() - tp[2] > 3.0:
                self._stop()  # hover until the target is heard from
                time.sleep(0.1)
                continue
            (x, y, z), yaw = pose
            txyz, tyaw, _, tstamp = tp   # the speed estimate uses sim time: the sim may run slow
            station = follow_point((x, y, z), txyz, tyaw, g.follow_height, g.follow_behind)
            vx, vy, vz, _, dist = air_cmd((x, y, z), yaw, station, self.max_lin, self.max_ang)
            # keep pace with the target rather than trailing its station
            vx, vy, vz = feed_forward((vx, vy, vz), yaw, tvel.update(txyz, tstamp), self.max_lin)
            cmd = Twist()
            cmd.linear.x, cmd.linear.y, cmd.linear.z = vx, vy, vz
            cmd.angular.z = face_cmd((x, y), yaw, txyz, self.max_ang)  # keep the target in view
            self.cmd_pub.publish(cmd)
            self._aim_gimbal(*gimbal_aim((x, y, z), yaw, txyz))       # and the camera on it
            self.battery = max(0.0, self.battery - 0.0005)
            if time.monotonic() - last_fb > 1.0:
                fb.distance_to_waypoint = float(dist)
                goal_handle.publish_feedback(fb)
                last_fb = time.monotonic()
            time.sleep(0.05)
        return False, "shutdown"


class _Abort(Exception):
    pass


def main(args=None):
    rclpy.init(args=args)
    node = RobotAgent()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    except Exception:  # RCLError from the executor once SIGINT has shut the context down
        if rclpy.ok():
            raise
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # launch may forward a 2nd SIGINT
        try:
            if rclpy.ok():
                node._stop()
            node.destroy_node()
        except (KeyboardInterrupt, Exception):  # second SIGINT / context already gone
            pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
