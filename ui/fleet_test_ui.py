#!/usr/bin/env python3
"""RoboMining fleet test UI (NiceGUI + rclpy in one process).

    source install/setup.bash
    python3 ui/fleet_test_ui.py            # then open http://127.0.0.1:8080

Tabs:
  Fleet       live camera tiles for every robot, robot and task tables, a drive pad, E-stop
  Commands    natural-language driving (/llm_prompt -> DeepSeek node) and camera queries
              (/vlm/query -> Gemini node), with their answers and the annotated frame
  Prompt lab  DeepSeek and Gemini called directly over REST (httpx, async), with editable
              system prompts and the current camera frame, to iterate on prompts quickly;
              nothing reaches the robots unless you press "Run on robots"

Notes:
* ``ui.run(reload=False)``: NiceGUI's auto-reloader would start a second process, which would
  call ``rclpy.init()`` again and create duplicate ROS nodes.
* Camera frames are converted at most ``--fps`` times a second per camera (default 6), so
  JPEG encoding doesn't take CPU from Gazebo; the camera tiles refresh at the same rate.
* API keys come from the environment or the workspace .env (DEEPSEEK_API_KEY,
  GEMINI_API_KEY / GOOGLE_API_KEY / GEMENI_API_KEY) and are never shown.
"""
from __future__ import annotations

import argparse
import base64
import json
import math
import os
import sys
import threading
import time

import cv2
import httpx
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Twist
from nicegui import app, ui
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String

from robomining_fleet.llm_commands import RobotInfo, api_key, describe, parse_plan, system_prompt
from robomining_interfaces.msg import RobotStatus, TaskState
from robomining_vlm import gemini
from robomining_vlm.images import annotate, to_jpeg
from robomining_world.robots import LEGGED_SPEED, LEGGED_TYPES, ROBOT_TYPES

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rest_clients  # noqa: E402  (next to this script)

TILE_WIDTH = 480          # px: camera tiles are scaled to this width before JPEG encoding
DRIVE_RATE = 10.0         # Hz: robots stop if cmd_vel goes quiet for 0.5 s


def limits(rtype: str) -> tuple[float, float]:
    """(m/s, rad/s) the robot type may be driven at (the walking caps for legged robots)."""
    if rtype in LEGGED_TYPES:
        return LEGGED_SPEED[rtype]
    spec = ROBOT_TYPES.get(rtype)
    return (spec.max_lin, spec.max_ang) if spec else (0.5, 0.5)


def summarize(text: str) -> str:
    """One readable line for a /llm_response or /vlm/result JSON message."""
    try:
        d = json.loads(text)
    except ValueError:
        return text
    if not isinstance(d, dict):
        return text
    if d.get("error"):
        return f"✗ {d.get('prompt') or d.get('query', '')!r}: {d['error']}"
    head = f"{d['task']} on {d['camera']}" if d.get("camera") else (d.get("task") or repr(d.get("prompt", "")))
    parts = []
    if d.get("reply"):
        parts.append(d["reply"])
    if isinstance(d.get("commands"), str) and d["commands"]:
        parts.append(f"→ {d['commands']}")
    if d.get("answer"):
        parts.append(d["answer"])

    def where(x):
        return f" @({x['world'][0]:.0f}, {x['world'][1]:.0f}) ~{x['node']}" if x.get("world") else ""
    for key in ("objects", "points"):
        if key in d and not d.get("answer"):
            parts.append(", ".join(x.get("label", "?") + where(x) for x in d[key]) or "nothing found")
    if d.get("tasks"):
        parts.append("tasks: " + ", ".join(f"{t['id']} ({t['type']}, {t['params'].get('robot', 'any')})"
                                           for t in d["tasks"]) + (" queued" if d.get("dispatched") else ""))
    if d.get("warnings"):
        parts.append("⚠ " + "; ".join(d["warnings"]))
    if d.get("seconds") is not None:
        parts.append(f"({d['seconds']} s)")
    return f"{head}: " + " ".join(parts)


# ---------------------------------------------------------------- ROS side
class FleetUiNode(Node):
    """Everything the UI shows or sends. Callbacks run in the executor thread; the UI reads
    the shared state under ``lock``."""

    def __init__(self, fps: float):
        super().__init__("fleet_test_ui")
        self.period = 1.0 / max(fps, 0.5)
        self.lock = threading.Lock()
        self.bridge = CvBridge()
        self.latest_frames: dict[str, dict] = {}    # camera -> {seq, b64, w, h, t}
        self.raw: dict[str, Image] = {}             # camera -> latest full-size message
        self._last: dict[str, float] = {}           # camera -> wall time of the last encoded frame
        self.robots: dict[str, dict] = {}           # robot -> status fields
        self.tasks: dict[str, dict] = {}            # task id -> TaskState fields
        self.events: list[str] = []                 # LLM / VLM answers, newest last
        self.annotated: dict | None = None          # the VLM's last annotated frame
        self._drive: dict[str, tuple] = {}          # robot -> (Twist, end time)
        self._cmd_pubs: dict[str, object] = {}
        self._subs: set[str] = set()

        self.llm_pub = self.create_publisher(String, "/llm_prompt", 10)
        self.vlm_pub = self.create_publisher(String, "/vlm/query", 10)
        self.create_subscription(RobotStatus, "/fleet/status", self._on_status, 50)
        self.create_subscription(TaskState, "/fleet/tasks", self._on_task, 50)
        self.create_subscription(String, "/llm_response", lambda m: self._event("DeepSeek", summarize(m.data)), 10)
        self.create_subscription(String, "/vlm/result", lambda m: self._event("Gemini", summarize(m.data)), 10)
        self.create_subscription(Image, "/vlm/annotated", self._on_annotated, 2)
        self.create_timer(2.0, self._discover)
        self.create_timer(1.0 / DRIVE_RATE, self._drive_tick)

    # cameras
    def _discover(self):
        for topic, types in self.get_topic_names_and_types():
            if (topic in self._subs or "sensor_msgs/msg/Image" not in types or not topic.endswith("/image")
                    or topic.startswith("/vlm")):
                continue
            self._subs.add(topic)
            cam = topic.strip("/").removesuffix("/image")
            self.create_subscription(Image, topic, lambda m, c=cam: self.on_image(c, m), qos_profile_sensor_data)
            self.get_logger().info(f"camera {cam}")

    def on_image(self, cam: str, msg: Image):
        """Keep the newest message; encode a tile at most every ``period`` s (CPU for Gazebo)."""
        self.raw[cam] = msg
        now = time.time()
        if now - self._last.get(cam, 0.0) < self.period:
            return
        self._last[cam] = now
        try:
            img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        except Exception as e:  # noqa: BLE001 - an odd encoding shouldn't kill the callback
            self.get_logger().warn(f"{cam}: {e}", throttle_duration_sec=10.0)
            return
        b64 = base64.b64encode(to_jpeg(img, TILE_WIDTH, 70)).decode()
        with self.lock:
            seq = self.latest_frames.get(cam, {}).get("seq", 0) + 1
            self.latest_frames[cam] = {"seq": seq, "b64": b64, "w": img.shape[1], "h": img.shape[0], "t": now}

    def frame(self, cam: str, max_size: int = 1024):
        """(BGR image, JPEG bytes) of the camera's newest frame at up to ``max_size`` px."""
        msg = self.raw.get(cam)
        if msg is None:
            return None, None
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        return img, to_jpeg(img, max_size, 85)

    def _on_annotated(self, msg: Image):
        img = self.bridge.imgmsg_to_cv2(msg, desired_encoding="bgr8")
        with self.lock:
            seq = (self.annotated or {}).get("seq", 0) + 1
            self.annotated = {"seq": seq, "b64": base64.b64encode(to_jpeg(img, 960, 80)).decode()}

    # fleet
    def _on_status(self, m: RobotStatus):
        p, q = m.pose.position, m.pose.orientation
        yaw = math.degrees(math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))
        with self.lock:
            self.robots[m.robot_id] = {"robot": m.robot_id, "type": m.robot_type, "kind": m.kind,
                                       "state": m.state, "task": m.current_task_id or "-",
                                       "battery": f"{m.battery_pct:.0f}%",
                                       "position": f"({p.x:.1f}, {p.y:.1f}, {p.z:.1f})", "yaw": f"{yaw:.0f}°",
                                       "caps": ", ".join(m.capabilities), "seen": time.time()}

    def _on_task(self, m: TaskState):
        with self.lock:
            self.tasks[m.task_id] = {"task": m.task_id, "type": m.task_type, "state": m.state,
                                     "robot": m.robot_id or "-", "detail": m.detail[:80]}

    def _event(self, who: str, text: str):
        with self.lock:
            self.events.append(f"[{time.strftime('%H:%M:%S')}] {who}: {text}")
            del self.events[:-200]

    def robot_infos(self) -> dict[str, RobotInfo]:
        """The fleet as the DeepSeek prompt describes it (type limits, current state)."""
        with self.lock:
            rows = list(self.robots.values())
        out = {}
        for r in rows:
            lin, ang = limits(r["type"])
            out[r["robot"]] = RobotInfo(r["robot"], r["type"], r["kind"] or "ground", lin, ang, r["state"])
        return out

    # driving
    def _pub(self, robot: str):
        if robot not in self._cmd_pubs:
            self._cmd_pubs[robot] = self.create_publisher(Twist, f"/{robot}/cmd_vel", 10)
        return self._cmd_pubs[robot]

    def drive(self, robot: str, vx=0.0, vy=0.0, vz=0.0, wz=0.0, seconds=1.0):
        t = Twist()
        t.linear.x, t.linear.y, t.linear.z, t.angular.z = float(vx), float(vy), float(vz), float(wz)
        with self.lock:
            self._drive[robot] = (t, time.time() + seconds)

    def run_plan(self, segments: dict):
        """Play a checked DeepSeek plan (robot -> [Segment]) from the prompt lab."""
        def play(robot, segs):
            for s in segs:
                self.drive(robot, s.linear_x, s.linear_y, s.linear_z, s.angular_z, max(s.duration, 0.05))
                time.sleep(max(s.duration, 0.05))
        for robot, segs in segments.items():
            threading.Thread(target=play, args=(robot, segs), daemon=True).start()

    def stop_all(self):
        with self.lock:
            names = set(self.robots) | set(self._drive)
            self._drive = {}
        for n in names:
            self._pub(n).publish(Twist())
        self.llm_pub.publish(String(data="all stop"))   # the DeepSeek node stops its commands too

    def _drive_tick(self):
        now = time.time()
        with self.lock:
            items = list(self._drive.items())
            for robot, (_, end) in items:
                if now >= end:
                    del self._drive[robot]
        for robot, (t, end) in items:
            self._pub(robot).publish(t if now < end else Twist())


# ---------------------------------------------------------------- page
def build_page(node: FleetUiNode, keys: dict):
    ui.page_title("RoboMining fleet")
    ui.add_css(".tile img { border-radius: 6px; } .q-table td { padding: 2px 8px !important; } "
               ".q-log, .nicegui-log { white-space: pre-wrap; word-break: break-word; }")
    with ui.header().classes("items-center justify-between bg-slate-800"):
        ui.label("RoboMining fleet test UI").classes("text-lg font-bold")
        status = ui.label("").classes("text-sm opacity-80")
        ui.button("E-STOP", color="red", on_click=lambda: (node.stop_all(), ui.notify("All robots stopped",
                                                                                     type="warning"))
                  ).props("unelevated icon=front_hand")

    with ui.tabs().classes("w-full") as tabs:
        t_fleet, t_cmd, t_lab = ui.tab("Fleet"), ui.tab("Commands"), ui.tab("Prompt lab")
    with ui.tab_panels(tabs, value=t_fleet).classes("w-full"):
        with ui.tab_panel(t_fleet):
            fleet_panel(node)
        with ui.tab_panel(t_cmd):
            commands_panel(node)
        with ui.tab_panel(t_lab):
            lab_panel(node, keys)

    def tick():
        with node.lock:
            n = len(node.robots)
            live = sum(time.time() - r["seen"] < 3 for r in node.robots.values())
        status.set_text(f"{live}/{n} robots reporting · {len(node.latest_frames)} cameras · "
                        f"DeepSeek key {'✓' if keys['deepseek'] else '✗'} · Gemini key {'✓' if keys['gemini'] else '✗'}")
    ui.timer(1.0, tick)


def fleet_panel(node: FleetUiNode):
    grid = ui.element("div").classes("grid grid-cols-1 md:grid-cols-2 xl:grid-cols-3 w-full gap-3")
    tiles: dict[str, tuple] = {}

    def refresh_tiles():
        with node.lock:
            frames = {c: dict(f) for c, f in node.latest_frames.items()}
        for cam in sorted(frames):
            f = frames[cam]
            if cam not in tiles:
                with grid, ui.card().classes("tile p-2"):
                    ui.label(cam).classes("text-sm font-medium")
                    img = ui.image().classes("w-full")
                    age = ui.label("").classes("text-xs opacity-60")
                tiles[cam] = (img, age, 0)
            img, age, seen = tiles[cam]
            if f["seq"] != seen:
                img.set_source(f"data:image/jpeg;base64,{f['b64']}")
                tiles[cam] = (img, age, f["seq"])
            age.set_text(f"{f['w']}×{f['h']} · {time.time() - f['t']:.1f} s ago")
    ui.timer(node.period, refresh_tiles)

    with ui.row().classes("w-full gap-4 mt-4 items-start"):
        with ui.column().classes("grow min-w-[480px]"):
            ui.label("Robots").classes("text-base font-bold")
            cols = [{"name": k, "label": k.title(), "field": k, "align": "left"}
                    for k in ("robot", "type", "state", "task", "position", "yaw", "battery")]
            robots = ui.table(rows=[], columns=cols, row_key="robot").classes("w-full")
            ui.label("Tasks").classes("text-base font-bold mt-2")
            tcols = [{"name": k, "label": k.title(), "field": k, "align": "left"}
                     for k in ("task", "type", "state", "robot", "detail")]
            tasks = ui.table(rows=[], columns=tcols, row_key="task", pagination=10).classes("w-full")
        with ui.card().classes("w-80"):
            drive_pad(node)

    def refresh_tables():
        with node.lock:
            robots.rows = sorted((dict(r) for r in node.robots.values()), key=lambda r: r["robot"])
            tasks.rows = list(node.tasks.values())[::-1]
        robots.update()
        tasks.update()
    ui.timer(1.0, refresh_tables)


def drive_pad(node: FleetUiNode):
    ui.label("Drive").classes("text-base font-bold")
    ui.label("Each press drives for the time below. Robots on a mission task will fight you; "
             "use the E-stop or wait.").classes("text-xs opacity-70")
    robot = ui.select([], label="Robot").classes("w-full")
    speed = ui.slider(min=0.1, max=1.0, step=0.05, value=0.5).props("label-always")
    ui.label("speed (fraction of the robot's limit)").classes("text-xs opacity-70")
    secs = ui.number("seconds", value=1.5, min=0.2, max=10, step=0.5).classes("w-full")

    def go(fx=0.0, fw=0.0, fz=0.0, fy=0.0):
        if not robot.value:
            ui.notify("Pick a robot first")
            return
        with node.lock:
            rtype = node.robots.get(robot.value, {}).get("type", "")
        lin, ang = limits(rtype)
        s = speed.value
        node.drive(robot.value, fx * lin * s, fy * lin * s, fz * lin * s, fw * ang * s, secs.value)

    with ui.grid(columns=3).classes("gap-1 mt-2"):
        ui.button(icon="rotate_left", on_click=lambda: go(fw=1)).props("flat")
        ui.button(icon="arrow_upward", on_click=lambda: go(fx=1))
        ui.button(icon="rotate_right", on_click=lambda: go(fw=-1)).props("flat")
        ui.button(icon="keyboard_double_arrow_up", on_click=lambda: go(fz=1)).props("flat").tooltip("climb (drones)")
        ui.button(icon="stop", color="red", on_click=lambda: robot.value and node.drive(robot.value, seconds=0.2))
        ui.button(icon="keyboard_double_arrow_down", on_click=lambda: go(fz=-1)).props("flat").tooltip("descend")
        ui.label("")
        ui.button(icon="arrow_downward", on_click=lambda: go(fx=-1))
        ui.label("")

    def refresh():
        with node.lock:
            names = sorted(node.robots)
        if names != list(robot.options):
            robot.set_options(names, value=robot.value if robot.value in names else None)
    ui.timer(2.0, refresh)


def commands_panel(node: FleetUiNode):
    with ui.element("div").classes("grid grid-cols-1 lg:grid-cols-2 w-full gap-4 items-start"):
        with ui.column().classes("w-full"):
            with ui.card().classes("w-full"):
                ui.label("Drive with words (DeepSeek → /llm_prompt)").classes("text-base font-bold")
                ui.label("Needs the commander: launch with llm:=true.").classes("text-xs opacity-70")
                llm = ui.input(placeholder="drive the Go2 forward 3 m, then turn it around").classes("w-full")

                def send_llm():
                    if llm.value.strip():
                        node.llm_pub.publish(String(data=llm.value.strip()))
                        ui.notify("Sent to /llm_prompt")
                llm.on("keydown.enter", send_llm)
                ui.button("Send", on_click=send_llm)
            with ui.card().classes("w-full"):
                ui.label("Ask the cameras (Gemini → /vlm/query)").classes("text-base font-bold")
                ui.label("Needs the VLM node: launch with vlm:=true.").classes("text-xs opacity-70")
                with ui.row().classes("w-full"):
                    task = ui.select(["detect", "point", "spatial", "orchestrate"], value="detect",
                                     label="Task").classes("w-36")
                    model = ui.select({"er": "Robotics-ER 2", "fast": "3.8 Flash"}, value="er",
                                      label="Model").classes("w-40")
                cam = ui.select([], label="Camera (empty: the drone's)", clearable=True).classes("w-full")
                q = ui.input(placeholder="machines and rock piles").classes("w-full")
                dispatch = ui.switch("Queue orchestrated tasks", value=True)

                def send_vlm():
                    body = {"task": task.value, "prompt": q.value.strip(), "model": model.value,
                            "dispatch": dispatch.value}
                    if cam.value:
                        body["camera"] = cam.value
                    node.vlm_pub.publish(String(data=json.dumps(body)))
                    ui.notify("Sent to /vlm/query")
                q.on("keydown.enter", send_vlm)
                ui.button("Ask", on_click=send_vlm)
        with ui.column().classes("w-full"):
            ui.label("VLM annotated frame").classes("text-base font-bold")
            annotated = ui.image().classes("w-full")
            ui.label("Answers").classes("text-base font-bold")
            log = ui.log(max_lines=200).classes("w-full h-64 text-xs")
    seen = {"events": 0, "annot": 0}

    def refresh():
        with node.lock:
            events, a = list(node.events), node.annotated
            cams = sorted(node.latest_frames)
        for e in events[seen["events"]:] if len(events) >= seen["events"] else events:
            log.push(e)
        seen["events"] = len(events)
        if a and a["seq"] != seen["annot"]:
            annotated.set_source(f"data:image/jpeg;base64,{a['b64']}")
            seen["annot"] = a["seq"]
        if cams != list(cam.options):
            cam.set_options(cams, value=cam.value if cam.value in cams else None)
    ui.timer(0.5, refresh)


def lab_panel(node: FleetUiNode, keys: dict):
    client = keys["http"]
    with ui.element("div").classes("grid grid-cols-1 lg:grid-cols-2 w-full gap-4 items-start"):
        # ---- DeepSeek
        with ui.card().classes("w-full"):
            ui.label("DeepSeek (direct REST)").classes("text-base font-bold")
            ds_model = ui.select(["deepseek-chat", "deepseek-reasoner"], value="deepseek-chat",
                                 label="Model").classes("w-full")
            ds_sys = ui.textarea("System prompt").props("autogrow outlined").classes("w-full text-xs")
            ui.button("Load the commander's prompt (current fleet)", on_click=lambda: ds_sys.set_value(
                system_prompt(list(node.robot_infos().values())))).props("flat dense")
            ds_prompt = ui.input("Prompt", placeholder="drive the Go2 forward 3 m").classes("w-full")
            ds_json = ui.switch("JSON mode", value=True)
            ds_out = ui.code("", language="json").classes("w-full text-xs")
            ds_plan = ui.label("").classes("text-sm")
            state = {"plan": None}

            async def run_ds():
                if not keys["deepseek"]:
                    ui.notify("No DEEPSEEK_API_KEY", type="negative")
                    return
                t0 = time.time()
                ds_out.set_content("…")
                try:
                    text = await rest_clients.call_deepseek(client, keys["deepseek"], ds_sys.value or "",
                                                            ds_prompt.value, model=ds_model.value,
                                                            json_mode=ds_json.value)
                except Exception as e:  # noqa: BLE001 - show any failure
                    ds_out.set_content(f"// error: {e}")
                    return
                ds_out.set_content(_pretty(text))
                plan = parse_plan(text, node.robot_infos())
                state["plan"] = plan
                ds_plan.set_text(f"{time.time() - t0:.1f} s · plan: {describe(plan) or 'no commands'}"
                                 + (f" · ⚠ {'; '.join(plan.warnings)}" if plan.warnings else ""))

            def run_on_robots():
                if state["plan"] and state["plan"].segments:
                    node.run_plan(state["plan"].segments)
                    ui.notify("Running the plan")
                else:
                    ui.notify("No plan to run")
            with ui.row():
                ui.button("Ask DeepSeek", on_click=run_ds)
                ui.button("Run on robots", on_click=run_on_robots, color="orange").props("outline")
        # ---- Gemini
        with ui.card().classes("w-full"):
            ui.label("Gemini (direct REST, current camera frame)").classes("text-base font-bold")
            with ui.row().classes("w-full"):
                gm_model = ui.select({gemini.MODELS["er"]: "Robotics-ER 2", gemini.MODELS["fast"]: "3.8 Flash"},
                                     value=gemini.MODELS["er"], label="Model").classes("grow")
                gm_cam = ui.select([], label="Camera").classes("grow")
            gm_sys = ui.textarea("System prompt (optional)").props("autogrow outlined").classes("w-full text-xs")
            gm_prompt = ui.textarea("Prompt", value=gemini.point_prompt("the robots and machines")) \
                .props("autogrow outlined").classes("w-full text-xs")
            with ui.row():
                for label, make in (("detect", lambda: gemini.detect_prompt("")),
                                    ("point", lambda: gemini.point_prompt("the robots and machines")),
                                    ("spatial", lambda: gemini.spatial_prompt("What is in front of the robot?"))):
                    ui.button(label, on_click=lambda m=make: gm_prompt.set_value(m())).props("flat dense")
            with ui.row().classes("items-center"):
                gm_think = ui.number("thinking budget (-1 default)", value=-1, min=-1, max=8192).classes("w-48")
                gm_json = ui.switch("JSON mode", value=True)
            gm_img = ui.image().classes("w-full")
            gm_out = ui.code("", language="json").classes("w-full text-xs")
            gm_info = ui.label("").classes("text-sm")

            async def run_gm():
                if not keys["gemini"]:
                    ui.notify("No Gemini key", type="negative")
                    return
                img, jpeg = node.frame(gm_cam.value) if gm_cam.value else (None, None)
                if gm_cam.value and jpeg is None:
                    ui.notify(f"No frame from {gm_cam.value} yet", type="warning")
                    return
                t0 = time.time()
                gm_out.set_content("…")
                try:
                    text = await rest_clients.call_gemini(
                        client, keys["gemini"], gm_model.value, gm_prompt.value, system=gm_sys.value or "",
                        jpeg=base64.b64encode(jpeg).decode() if jpeg else None, json_mode=gm_json.value,
                        thinking_budget=int(gm_think.value if gm_think.value is not None else -1))
                except Exception as e:  # noqa: BLE001
                    gm_out.set_content(f"// error: {e}")
                    return
                gm_out.set_content(_pretty(text))
                info = f"{time.time() - t0:.1f} s"
                if img is not None:
                    try:
                        data = gemini.parse_json(text)
                        h, w = img.shape[:2]
                        boxes, points = gemini.parse_boxes(data, w, h), gemini.parse_points(
                            data.get("points", data) if isinstance(data, dict) else data, w, h)
                        shown = annotate(img, boxes, points, gm_prompt.value.splitlines()[0][:80])
                        info += f" · {len(boxes)} boxes, {len(points)} points"
                    except ValueError:
                        shown = img
                    _, buf = cv2.imencode(".jpg", shown, [cv2.IMWRITE_JPEG_QUALITY, 85])
                    gm_img.set_source("data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode())
                gm_info.set_text(info)
            ui.button("Ask Gemini", on_click=run_gm)

    def refresh():
        with node.lock:
            cams = sorted(node.latest_frames)
        if cams != list(gm_cam.options):
            default = "m350_survey/camera" if "m350_survey/camera" in cams else (cams[0] if cams else None)
            gm_cam.set_options(cams, value=gm_cam.value if gm_cam.value in cams else default)
    ui.timer(2.0, refresh)


def _pretty(text: str) -> str:
    try:
        return json.dumps(json.loads(text), indent=2)
    except (TypeError, ValueError):
        return text


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--host", default="127.0.0.1", help="0.0.0.0 to reach it from other machines")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--fps", type=float, default=6.0, help="camera frames converted per second, per camera")
    ap.add_argument("--show", action="store_true", help="open a browser tab")
    args, ros_args = ap.parse_known_args()

    rclpy.init(args=[sys.argv[0], *ros_args])
    node = FleetUiNode(args.fps)
    executor = MultiThreadedExecutor()
    executor.add_node(node)
    threading.Thread(target=executor.spin, daemon=True).start()
    # one HTTP client for every browser tab's prompt-lab calls
    keys = {"deepseek": api_key()[0], "gemini": gemini.api_key()[0], "http": httpx.AsyncClient(timeout=90.0)}

    async def shutdown():
        await keys["http"].aclose()
        executor.shutdown(timeout_sec=1.0)
        node.destroy_node()
        rclpy.try_shutdown()
    app.on_shutdown(shutdown)

    @ui.page("/")
    def index():
        build_page(node, keys)

    # reload=False: the reloader's second process would rclpy.init() again (duplicate nodes)
    ui.run(host=args.host, port=args.port, title="RoboMining fleet", reload=False, show=args.show,
           dark=True, favicon="⛏️", show_welcome_message=True)


if __name__ == "__main__":
    main()
