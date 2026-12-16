"""LLM commander: drive the robots from natural-language commands, through DeepSeek.

* subscribes  /llm_prompt      (std_msgs/String: "drive the hauler forward 10 m", "all stop", ...)
* subscribes  /fleet/status    (RobotStatus: which robots exist and whether they are busy)
* publishes   /<robot>/cmd_vel (geometry_msgs/Twist, 10 Hz while a command runs, then zero)
* publishes   /llm_response    (std_msgs/String: what the LLM said and what is being sent)

Each prompt goes to DeepSeek's chat API in JSON output mode (see llm_commands); the plan is
checked against the fleet (speed limits, ground/air) before anything moves. A new prompt
replaces whatever is running. "stop" / "halt" / "all stop" stop every robot at once, without
asking the LLM. Robots busy with a mission task are left alone unless named.

The API key is DEEPSEEK_API_KEY from the environment or, failing that, from a .env file (the
``env_file`` parameter, else ./.env, else the workspace's .env); the key is never logged.

    ros2 run robomining_fleet llm_commander --ros-args -p use_sim_time:=true
    ros2 topic pub --once /llm_prompt std_msgs/String "{data: 'turn the Go2 around'}"
"""
from __future__ import annotations

import json
import threading
from collections import deque

import rclpy
from geometry_msgs.msg import Twist
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String

from robomining_interfaces.msg import RobotStatus

from .llm_commands import (API_KEY_ENV, DEEPSEEK_MODEL, DEEPSEEK_URL, RobotInfo, Segment, api_key, ask_deepseek,
                           describe, is_stop, parse_plan)

RATE = 10.0   # Hz: the walking robots and machines stop if cmd_vel goes quiet for 0.5 s


class LlmCommander(Node):
    def __init__(self):
        super().__init__("llm_commander")
        self.model = self.declare_parameter("model", DEEPSEEK_MODEL).value
        self.url = self.declare_parameter("api_url", DEEPSEEK_URL).value
        self.key_env = self.declare_parameter("api_key_env", API_KEY_ENV).value
        self.timeout = float(self.declare_parameter("timeout", 30.0).value)
        self.allow_busy = bool(self.declare_parameter("allow_busy", False).value)
        self.api_key, key_from = api_key(self.key_env, self.declare_parameter("env_file", "").value)
        # fleet as JSON: [{"name", "type", "kind", "max_linear_speed", "max_angular_speed"}, ...]
        # (the launch passes it); robots seen on /fleet/status are added with cautious limits
        fleet = json.loads(self.declare_parameter("fleet", "[]").value or "[]")
        self.robots: dict[str, RobotInfo] = {
            r["name"]: RobotInfo(r["name"], r.get("type", "generic"), r.get("kind", "ground"),
                                 float(r.get("max_linear_speed", 0.5)), float(r.get("max_angular_speed", 0.5)))
            for r in fleet}
        self._lock = threading.Lock()
        self.pubs: dict[str, object] = {}
        self.queues: dict[str, deque] = {}       # robot -> segments still to run
        self.current: dict[str, tuple] = {}      # robot -> (segment, end time in ns)
        self._busy = threading.Lock()            # one LLM request at a time

        self.response_pub = self.create_publisher(String, "/llm_response", 10)
        self.create_subscription(String, "/llm_prompt", self._on_prompt, 10)
        self.create_subscription(RobotStatus, "/fleet/status", self._on_status, 50)
        self.create_timer(1.0 / RATE, self._tick, callback_group=MutuallyExclusiveCallbackGroup())
        if self.api_key:
            self.get_logger().info(f"{self.key_env} from {key_from}")
        else:
            self.get_logger().warn(f"no {self.key_env} in the environment or a .env file: prompts will fail")
        self.get_logger().info(f"LLM commander ready ({self.model}); {len(self.robots)} robots known; "
                               "send text to /llm_prompt")

    # ------------------------------------------------------------ inputs
    def _on_status(self, msg: RobotStatus):
        with self._lock:
            r = self.robots.get(msg.robot_id)
            if r is None:
                r = self.robots[msg.robot_id] = RobotInfo(msg.robot_id, msg.robot_type, msg.kind or "ground")
                self.get_logger().info(f"found {msg.robot_id} ({msg.robot_type}) on /fleet/status")
            r.state = msg.state

    def _on_prompt(self, msg: String):
        prompt = msg.data.strip()
        if not prompt:
            return
        self.get_logger().info(f"prompt: {prompt!r}")
        if is_stop(prompt):
            self._stop_all()
            self._respond({"prompt": prompt, "reply": "Stopping every robot.", "commands": "all stop"})
            return
        if not self._busy.acquire(blocking=False):
            self._respond({"prompt": prompt, "error": "still working on the previous prompt; send it again"})
            return
        threading.Thread(target=self._handle, args=(prompt,), daemon=True).start()

    def _handle(self, prompt: str):
        try:
            with self._lock:
                robots = {n: RobotInfo(**vars(r)) for n, r in self.robots.items()}
            try:
                text = ask_deepseek(prompt, list(robots.values()), self.api_key,
                                    self.model, self.url, self.timeout)
            except RuntimeError as e:
                self.get_logger().error(str(e))
                self._respond({"prompt": prompt, "error": str(e)})
                return
            plan = parse_plan(text, robots, self.allow_busy)
            for w in plan.warnings:
                self.get_logger().warn(w)
            summary = describe(plan)
            self.get_logger().info(f"LLM: {plan.reply!r} -> {summary or 'no commands'}")
            self._run(plan.segments)
            self._respond({"prompt": prompt, "reply": plan.reply, "commands": summary,
                           "warnings": plan.warnings})
        finally:
            self._busy.release()

    def _respond(self, data: dict):
        self.response_pub.publish(String(data=json.dumps(data)))

    # ------------------------------------------------------------ outputs
    def _pub(self, name: str):
        if name not in self.pubs:
            self.pubs[name] = self.create_publisher(Twist, f"/{name}/cmd_vel", 10)
        return self.pubs[name]

    def _run(self, segments: dict[str, list[Segment]]):
        """Replace what is running: the robots in the new plan get its segments, the rest stop."""
        with self._lock:
            for name in list(self.current) + list(self.queues):
                if name not in segments:
                    self.queues[name] = deque([Segment(duration=0.0)])
            for name, segs in segments.items():
                self.queues[name] = deque(segs)
            self.current = {}

    def _stop_all(self):
        with self._lock:
            names = set(self.robots) | set(self.current) | set(self.queues)
            self.queues = {n: deque([Segment(duration=0.0)]) for n in names}
            self.current = {}

    def _tick(self):
        now = self.get_clock().now().nanoseconds
        out = []
        with self._lock:
            for name in list(set(self.current) | set(self.queues)):
                seg, end = self.current.get(name, (None, 0))
                if seg is None or now >= end:
                    q = self.queues.get(name)
                    if q:
                        seg = q.popleft()
                        end = now + int(seg.duration * 1e9)
                        self.current[name] = (seg, end)
                    else:           # done: one last zero, then quiet so the mission can drive it
                        self.current.pop(name, None)
                        self.queues.pop(name, None)
                        out.append((name, Segment(duration=0.0)))
                        continue
                out.append((name, seg))
        for name, seg in out:
            t = Twist()
            t.linear.x, t.linear.y, t.linear.z, t.angular.z = seg.linear_x, seg.linear_y, seg.linear_z, seg.angular_z
            self._pub(name).publish(t)


def main():
    rclpy.init()
    node = LlmCommander()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        try:   # leave nothing moving
            node._stop_all()
            node._tick()
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
