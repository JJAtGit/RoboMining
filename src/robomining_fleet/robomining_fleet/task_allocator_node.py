"""Central task allocator.

* reads    site_map.yaml, fleet_resolved.yaml, mission.yaml   (parameters)
* listens  /fleet/status       RobotStatus from every robot agent
* listens  /fleet/add_tasks    std_msgs/String, JSON {"tasks": [mission-format tasks]}: queued
                               at run time (the VLM orchestrator sends these); mission:=none
                               starts with no tasks and waits for them
* sends    /<robot>/execute_task goals (ExecuteTask action)
* publishes /fleet/tasks       TaskState on every task state change
"""
from __future__ import annotations

import json
import signal

import yaml
import rclpy
from geometry_msgs.msg import Point
from rclpy.action import ActionClient
from rclpy.node import Node
from std_msgs.msg import String

from robomining_interfaces.action import ExecuteTask
from robomining_interfaces.msg import RobotStatus, TaskState

from .allocator import ACTIVE, FAILED, SUCCEEDED, RobotInfo, TaskBook, allocate, finished_follows
from .missions import plan_for
from .routing import SiteGraph


def _load(path):
    with open(path) as f:
        return yaml.safe_load(f)


class TaskAllocator(Node):
    def __init__(self):
        super().__init__("task_allocator")
        site_map = self.declare_parameter("site_map", "").value
        fleet = self.declare_parameter("fleet", "").value
        mission = self.declare_parameter("mission", "").value
        self.status_timeout = float(self.declare_parameter("status_timeout", 5.0).value)

        self.graph = SiteGraph(_load(site_map))
        self.fleet = {r["name"]: r for r in _load(fleet)["robots"]}
        if mission and mission.lower() != "none":
            self.book = TaskBook.from_mission(
                _load(mission), homes={n: r["home"] for n, r in self.fleet.items() if "home" in r})
        else:   # no mission: wait for tasks on /fleet/add_tasks
            self.book = TaskBook()
        self.robots = {n: RobotInfo(n, r["kind"], r["capabilities"]) for n, r in self.fleet.items()}
        self.last_seen: dict[str, int] = {}
        self.action_clients = {n: ActionClient(self, ExecuteTask, f"/{n}/execute_task") for n in self.fleet}
        self.task_pub = self.create_publisher(TaskState, "/fleet/tasks", 10)
        self.create_subscription(RobotStatus, "/fleet/status", self._on_status, 50)
        self.create_subscription(String, "/fleet/add_tasks", self._on_add_tasks, 10)
        self.create_timer(1.0, self._tick)
        self._done_logged = False
        self.goal_handles = {}    # task_id -> goal handle (to end follow tasks)
        self.ending = set()       # follow tasks being ended: their cancel counts as success
        self.get_logger().info(f"mission loaded: {len(self.book.tasks)} tasks, {len(self.fleet)} robots")

    # ----------------------------------------------------------------- inputs
    def _on_status(self, m: RobotStatus):
        r = self.robots.get(m.robot_id)
        if r is None:
            return
        p = m.pose.position
        r.pose, r.state = (p.x, p.y, p.z), m.state
        self.last_seen[m.robot_id] = self.get_clock().now().nanoseconds

    def _on_add_tasks(self, msg: String):
        try:
            data = json.loads(msg.data)
            tasks = data["tasks"] if isinstance(data, dict) else data
            if not isinstance(tasks, list):
                raise ValueError("expected {\"tasks\": [...]}")
        except (ValueError, KeyError, TypeError) as e:
            self.get_logger().error(f"/fleet/add_tasks: {e}")
            return
        added, problems = self.book.add(tasks, set(self.fleet))
        for p in problems:
            self.get_logger().warn(f"task not added: {p}")
        if added:
            src = data.get("source", "") if isinstance(data, dict) else ""
            self.get_logger().info(f"added {len(added)} task(s){f' from {src}' if src else ''}: {', '.join(added)}")
            self._done_logged = False
            for tid in added:
                self._publish(tid)

    def _cost(self, task, robot: RobotInfo) -> float:
        return plan_for(task, self.graph, robot.kind, robot.pose,
                        self.fleet[robot.id]["cruise_altitude"]).cost

    # ------------------------------------------------------------------ loop
    def _tick(self):
        now = self.get_clock().now().nanoseconds
        for n, r in self.robots.items():
            if now - self.last_seen.get(n, -10**18) > self.status_timeout * 1e9:
                r.state = "OFFLINE"
        for task_id in finished_follows(self.book, self.robots):
            gh = self.goal_handles.get(task_id)
            if gh is not None and task_id not in self.ending:
                self.ending.add(task_id)
                self.get_logger().info(f"{task_id}: {self.book.tasks[task_id].task.params['target']} is done, "
                                       "ending the follow")
                gh.cancel_goal_async()
        for task_id, robot_id in allocate(self.book, self.robots, self._cost):
            self._dispatch(task_id, robot_id)
        if self.book.tasks and self.book.complete() and not self._done_logged:
            ok = sum(r.state == SUCCEEDED for r in self.book.tasks.values())
            self.get_logger().info(f"MISSION COMPLETE: {ok}/{len(self.book.tasks)} tasks succeeded")
            self._done_logged = True

    def _dispatch(self, task_id: str, robot_id: str):
        rec, robot = self.book.tasks[task_id], self.robots[robot_id]
        cfg = self.fleet[robot_id]
        plan = plan_for(rec.task, self.graph, robot.kind, robot.pose, cfg["cruise_altitude"],
                        cfg.get("ramp_lane_offset"))
        goal = ExecuteTask.Goal()
        goal.task_id, goal.task_type = task_id, rec.task.type
        goal.route = [str(n) for n in plan.route]
        goal.waypoints = [Point(x=float(x), y=float(y), z=float(z)) for x, y, z in plan.waypoints]
        goal.waypoint_actions = plan.actions
        goal.action_durations = [float(d) for d in plan.durations]
        goal.loops = 1  # loops already unrolled by the planner
        goal.altitude = float(cfg["cruise_altitude"])
        if rec.task.type == "follow":
            p = rec.task.params
            goal.target_robot = str(p["target"])
            goal.follow_height = float(p.get("height", 12.0))
            goal.follow_behind = float(p.get("behind", 5.0))
        client = self.action_clients[robot_id]
        if not client.server_is_ready():
            self.book.mark(task_id, FAILED, f"{robot_id} action server not ready")
            self._publish(task_id)
            return
        self.get_logger().info(f"assign {task_id} -> {robot_id} ({plan.cost:.0f} m, {len(plan.waypoints)} wps)")
        self._publish(task_id)
        robot.state = "BUSY"  # until its next heartbeat
        fut = client.send_goal_async(goal)
        fut.add_done_callback(lambda f, t=task_id: self._on_goal_response(t, f))

    def _on_goal_response(self, task_id, fut):
        gh = fut.result()
        if not gh.accepted:
            self.book.mark(task_id, FAILED, "goal rejected")
            self._publish(task_id)
            return
        self.book.tasks[task_id].state = ACTIVE
        self.goal_handles[task_id] = gh
        self._publish(task_id)
        gh.get_result_async().add_done_callback(lambda f, t=task_id: self._on_result(t, f))

    def _on_result(self, task_id, fut):
        res = fut.result().result
        self.goal_handles.pop(task_id, None)
        if task_id in self.ending:  # a follow we ended ourselves
            self.ending.discard(task_id)
            res.success, res.message = True, "target done"
        self.book.mark(task_id, SUCCEEDED if res.success else FAILED, res.message)
        self.get_logger().info(f"task {task_id}: {self.book.tasks[task_id].state} - {res.message}")
        self._publish(task_id)

    def _publish(self, task_id):
        rec = self.book.tasks[task_id]
        m = TaskState()
        m.header.stamp = self.get_clock().now().to_msg()
        m.task_id, m.task_type, m.state = task_id, rec.task.type, rec.state
        m.robot_id, m.depends_on, m.detail = rec.robot, rec.task.depends_on, rec.detail
        self.task_pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = TaskAllocator()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)  # launch may forward a 2nd SIGINT
        try:
            node.destroy_node()
        except (KeyboardInterrupt, Exception):  # second SIGINT during teardown
            pass
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
