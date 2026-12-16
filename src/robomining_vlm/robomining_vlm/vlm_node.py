"""Gemini VLM node: object recognition, pointing, spatial reasoning and multi-robot task
orchestration from the robots' cameras.

* subscribes  every camera's  /<robot>/<sensor>/image (+ camera_info), found automatically
* subscribes  /vlm/query        (std_msgs/String) - what to do, see gemini.parse_query:
                                  "detect: haul trucks", "@go2_scout point: the ramp",
                                  "how far is the excavator from the pit wall?",
                                  "orchestrate: send the Go2 to inspect what the drone sees", or JSON
* subscribes  /fleet/status, /fleet/tasks, /<robot>/gimbal/joint_states (camera poses, fleet state)
* publishes   /vlm/result       (std_msgs/String, JSON: the answer, objects, points, tasks, timing)
* publishes   /vlm/detections   (vision_msgs/Detection2DArray: boxes, in the image's pixels)
* publishes   /vlm/targets      (geometry_msgs/PoseArray, world frame: where pointed things are)
* publishes   /vlm/annotated    (sensor_msgs/Image: the frame with the boxes and points drawn)
* publishes   /fleet/add_tasks  (std_msgs/String, JSON: orchestrated tasks for the task allocator)

Frames go to Gemini as JPEG (cv_bridge -> OpenCV -> JPEG) through the official google-genai
SDK. The key is GEMINI_API_KEY / GOOGLE_API_KEY (or GEMENI_API_KEY) from the environment or a
.env file; it is never logged. Models: gemini-robotics-er-2-preview ("er", default) or
gemini-3.8-flash ("fast"), per query or by parameter.
"""
from __future__ import annotations

import json
import threading
import time

import rclpy
import yaml
from cv_bridge import CvBridge
from geometry_msgs.msg import Pose, PoseArray
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from robomining_interfaces.msg import RobotStatus, TaskState

from . import gemini, geometry
from .images import annotate, to_bgr, to_jpeg

DEFAULT_HFOV = {"gimbal": 1.2217, "fixed": 1.2}   # rad, as the world generator sets them


class VlmNode(Node):
    def __init__(self):
        super().__init__("vlm")
        p = self.declare_parameter
        self.er_model = p("model_er", gemini.MODELS["er"]).value
        self.fast_model = p("model_fast", gemini.MODELS["fast"]).value
        self.default_model = p("model", "er").value
        self.default_camera = p("default_camera", "m350_survey/camera").value
        self.max_size = int(p("max_image_size", 1024).value)
        self.quality = int(p("jpeg_quality", 85).value)
        self.max_items = int(p("max_items", 10).value)
        self.temperature = float(p("temperature", 0.5).value)
        self.thinking = int(p("thinking_budget", -1).value)
        self.auto_dispatch = bool(p("dispatch", True).value)
        self.legged = bool(p("legged", True).value)
        cameras = list(p("cameras", [""]).value)
        self.fixed_cameras = [c for c in cameras if c]
        site_map, fleet = p("site_map", "").value, p("fleet", "").value

        key, src = gemini.api_key(p("env_file", "").value)
        self.gemini = None
        if key:
            self.gemini = gemini.Gemini(key, p("api_version", gemini.API_VERSION).value,
                                        float(p("timeout", 60.0).value))
            self.get_logger().info(f"Gemini key from {src}")
        else:
            self.get_logger().error("no Gemini key (GEMINI_API_KEY, GOOGLE_API_KEY or GEMENI_API_KEY in the "
                                    "environment or a .env file): queries will fail")

        self.nodes = {}
        if site_map:
            with open(site_map) as f:
                self.nodes = yaml.safe_load(f).get("nodes", {})
        self.robots: dict[str, dict] = {}
        if fleet:
            with open(fleet) as f:
                for r in yaml.safe_load(f).get("robots", []):
                    self.robots[r["name"]] = {k: r.get(k) for k in ("type", "kind", "capabilities", "home")}
                    self.robots[r["name"]]["legged"] = bool(r.get("legged"))
        self.task_ids: set[str] = set()
        self.gimbal: dict[str, dict] = {}       # robot -> {"yaw": rad, "roll": rad, "pitch": rad}
        self.cams: dict[str, dict] = {}         # "robot/sensor" -> {"msg", "info", "robot", "sensor"}
        self._lock = threading.Lock()
        self._busy = threading.Lock()
        self._n = 0
        self.bridge = CvBridge()
        cb = ReentrantCallbackGroup()

        self.result_pub = self.create_publisher(String, "/vlm/result", 10)
        self.det_pub = self.create_publisher(Detection2DArray, "/vlm/detections", 10)
        self.target_pub = self.create_publisher(PoseArray, "/vlm/targets", 10)
        self.annot_pub = self.create_publisher(Image, "/vlm/annotated", 2)
        self.tasks_pub = self.create_publisher(String, "/fleet/add_tasks", 10)
        self.create_subscription(String, "/vlm/query", self._on_query, 10, callback_group=cb)
        self.create_subscription(RobotStatus, "/fleet/status", self._on_status, 50, callback_group=cb)
        self.create_subscription(TaskState, "/fleet/tasks", lambda m: self.task_ids.add(m.task_id), 50,
                                 callback_group=cb)
        self._discover()
        self.create_timer(3.0, self._discover, callback_group=cb)
        self.get_logger().info(f"VLM ready: {self._model(self.default_model)}; {len(self.robots)} robots, "
                               f"{len(self.nodes)} site nodes; send text to /vlm/query")

    # ------------------------------------------------------------ inputs
    def _discover(self):
        """Subscribe to every camera image topic (or the ``cameras`` parameter's)."""
        topics = self.fixed_cameras or [n for n, types in self.get_topic_names_and_types()
                                        if "sensor_msgs/msg/Image" in types and n.endswith("/image")
                                        and not n.startswith("/vlm")]
        for t in topics:
            key = t.strip("/").removesuffix("/image")
            if key in self.cams:
                continue
            parts = key.split("/")
            robot, sensor = (parts[0], parts[-1]) if len(parts) > 1 else (parts[0], "camera")
            self.cams[key] = {"msg": None, "info": None, "robot": robot, "sensor": sensor, "topic": t}
            self.create_subscription(Image, t, lambda m, k=key: self._on_image(k, m), qos_profile_sensor_data)
            self.create_subscription(CameraInfo, t.removesuffix("/image") + "/camera_info",
                                     lambda m, k=key: self._on_info(k, m), qos_profile_sensor_data)
            self.get_logger().info(f"camera {key} ({t})")
        # gimbal angles for the cameras on a gimbal (robots may only now be known from /fleet/status)
        for c in self.cams.values():
            robot = c["robot"]
            with self._lock:
                r = dict(self.robots.get(robot, {}))
            mount = geometry.camera_mount(r.get("type", ""), c["sensor"], self.legged and r.get("legged", True))
            if robot not in self.gimbal and mount and mount[0] == "gimbal":
                self.gimbal[robot] = {}
                self.create_subscription(JointState, f"/{robot}/gimbal/joint_states",
                                         lambda m, r=robot: self._on_gimbal(r, m), 10)

    def _on_image(self, key, msg):
        self.cams[key]["msg"] = msg

    def _on_info(self, key, msg):
        if msg.k[0] > 0:
            self.cams[key]["info"] = (msg.k[0], msg.k[4], msg.k[2], msg.k[5], msg.width, msg.height)

    def _on_gimbal(self, robot, msg):
        with self._lock:
            for n, pos in zip(msg.name, msg.position):
                for axis in ("yaw", "roll", "pitch"):
                    if axis in n:
                        self.gimbal[robot][axis] = pos

    def _on_status(self, m: RobotStatus):
        p, q = m.pose.position, m.pose.orientation
        with self._lock:
            r = self.robots.setdefault(m.robot_id, {"type": m.robot_type, "kind": m.kind,
                                                    "capabilities": list(m.capabilities), "home": None,
                                                    "legged": m.robot_type in geometry.LEGGED_TYPES})
            r.update(state=m.state, task=m.current_task_id, pose=(p.x, p.y, p.z), quat=(q.x, q.y, q.z, q.w))

    def _on_query(self, msg: String):
        q = gemini.parse_query(msg.data)
        if not q["prompt"] and q["task"] != "detect":
            return
        if q["task"] not in gemini.TASKS:
            self._publish_result({"query": msg.data, "error": f"unknown task {q['task']!r}; use one of "
                                                              f"{', '.join(gemini.TASKS)}"})
            return
        if not self._busy.acquire(blocking=False):
            self._publish_result({"query": msg.data, "error": "still working on the previous query"})
            return
        threading.Thread(target=self._handle, args=(msg.data, q), daemon=True).start()

    # ------------------------------------------------------------ helpers
    def _model(self, choice):
        return gemini.model_name(choice or self.default_model, self.er_model, self.fast_model)

    def _camera(self, name: str):
        """Camera key for a name: 'robot/sensor', or a robot's first camera; '' = the default."""
        name = (name or self.default_camera).strip("/").removesuffix("/image")
        if name in self.cams:
            return name
        for k, c in self.cams.items():
            if c["robot"] == name and c["msg"] is not None:
                return k
        return None

    def _snapshot(self, key):
        """The camera's latest frame (BGR, JPEG) and where the camera was (for projection)."""
        c = self.cams[key]
        msg = c["msg"]
        if msg is None:
            raise RuntimeError(f"no image from {key} yet")
        img = to_bgr(msg, self.bridge)
        h, w = img.shape[:2]
        snap = {"key": key, "msg": msg, "img": img, "w": w, "h": h, "jpeg": to_jpeg(img, self.max_size, self.quality),
                "pose": None, "K": None}
        with self._lock:
            r = dict(self.robots.get(c["robot"], {}))
            g = dict(self.gimbal.get(c["robot"], {}))
        mount = geometry.camera_mount(r.get("type", ""), c["sensor"], self.legged and r.get("legged", True)) \
            if r.get("pose") else None
        if mount:
            body_R = geometry.quat_matrix(*r["quat"])
            if mount[0] == "gimbal":
                if len(g) == 3:
                    snap["pose"] = geometry.gimbal_camera_pose(r["pose"], body_R, g["yaw"], g["roll"], g["pitch"],
                                                               mount[1])
            else:
                snap["pose"] = geometry.fixed_camera_pose(r["pose"], body_R, mount[1])
            if c["info"] and c["info"][4] == w:
                snap["K"] = c["info"][:4]
            else:
                f = geometry.focal(w, DEFAULT_HFOV[mount[0]])
                snap["K"] = (f, f, w / 2.0, h / 2.0)
        return snap

    def _place(self, snap, px):
        """World xyz and nearest site node of an image point, if the camera can be placed."""
        if snap["pose"] is None or not self.nodes:
            return None
        o, R = snap["pose"]
        p = geometry.image_point_to_world(px[0], px[1], o, R, *snap["K"], self.nodes)
        if p is None:
            return None
        node, d = geometry.nearest_node(p[:2], self.nodes)
        return {"world": [round(float(v), 2) for v in p], "node": node, "node_dist": round(d, 1)}

    def _publish_result(self, data: dict):
        self.result_pub.publish(String(data=json.dumps(data)))

    def _publish_visuals(self, snap, boxes, points, title):
        hdr = snap["msg"].header
        if boxes:
            arr = Detection2DArray(header=hdr)
            for b in boxes:
                d = Detection2D(header=hdr)
                u0, v0, u1, v1 = b["box_px"]
                d.bbox.center.position.x, d.bbox.center.position.y = (u0 + u1) / 2, (v0 + v1) / 2
                d.bbox.size_x, d.bbox.size_y = u1 - u0, v1 - v0
                hyp = ObjectHypothesisWithPose()
                hyp.hypothesis.class_id, hyp.hypothesis.score = b["label"], 1.0
                d.results.append(hyp)
                d.id = b["label"]
                arr.detections.append(d)
            self.det_pub.publish(arr)
        placed = [x for x in list(boxes) + list(points) if x.get("world")]
        if placed:
            pa = PoseArray()
            pa.header.stamp, pa.header.frame_id = hdr.stamp, "world"
            for x in placed:
                pose = Pose()
                pose.position.x, pose.position.y, pose.position.z = x["world"]
                pose.orientation.w = 1.0
                pa.poses.append(pose)
            self.target_pub.publish(pa)
        out = self.bridge.cv2_to_imgmsg(annotate(snap["img"], boxes, points, title), encoding="bgr8")
        out.header = hdr
        self.annot_pub.publish(out)

    # ------------------------------------------------------------ queries
    def _handle(self, text, q):
        t0 = time.monotonic()
        model = self._model(q.get("model"))
        res = {"query": text, "task": q["task"], "model": model}
        try:
            if self.gemini is None:
                raise RuntimeError("no Gemini API key")
            if q["task"] == "orchestrate":
                res.update(self._orchestrate(q, model))
            else:
                key = self._camera(q.get("camera"))
                if key is None:
                    raise RuntimeError(f"no camera {q.get('camera') or self.default_camera!r}; cameras: "
                                       f"{', '.join(sorted(self.cams)) or 'none yet'}")
                res.update(self._look(q, model, self._snapshot(key)))
        except Exception as e:   # noqa: BLE001 - report every failure on /vlm/result
            res["error"] = str(e)[:500]
            self.get_logger().error(f"{q['task']}: {res['error']}")
        finally:
            res["seconds"] = round(time.monotonic() - t0, 2)
            self._publish_result(res)
            self._busy.release()

    def _look(self, q, model, snap):
        """detect / point / spatial on one camera frame."""
        prompt = {"detect": lambda: gemini.detect_prompt(q["prompt"], self.max_items),
                  "point": lambda: gemini.point_prompt(q["prompt"], self.max_items),
                  "spatial": lambda: gemini.spatial_prompt(q["prompt"])}[q["task"]]()
        data = gemini.parse_json(self.gemini.generate(model, prompt, [(snap["key"], snap["jpeg"])],
                                                      self.temperature, self.thinking))
        out = {"camera": snap["key"], "image_size": [snap["w"], snap["h"]],
               "camera_placed": snap["pose"] is not None}
        boxes, points = [], []
        if q["task"] == "detect":
            boxes = gemini.parse_boxes(data, snap["w"], snap["h"])
            out["objects"] = boxes
        elif q["task"] == "point":
            points = gemini.parse_points(data, snap["w"], snap["h"])
            out["points"] = points
        else:
            d = data if isinstance(data, dict) else {"answer": str(data)}
            points = gemini.parse_points(d.get("points", []), snap["w"], snap["h"])
            out.update(answer=str(d.get("answer", "")), reasoning=str(d.get("reasoning", "")), points=points)
        for x in boxes + points:
            placed = self._place(snap, x["px"])
            if placed:
                x.update(placed)
        summary = out.get("answer") or ", ".join(
            x["label"] + (f" ({x['world'][0]:.0f}, {x['world'][1]:.0f}) ~{x['node']}" if x.get("world") else "")
            for x in boxes + points) or "nothing found"
        self.get_logger().info(f"{q['task']} on {snap['key']}: {summary}")
        self._publish_visuals(snap, boxes, points, f"{q['task']}: {q['prompt']}")
        return out

    def _orchestrate(self, q, model):
        names = q.get("cameras") or [q.get("camera") or self.default_camera]
        snaps = {}
        for n in names:
            key = self._camera(n)
            if key is not None and self.cams[key]["msg"] is not None:
                snaps[key] = self._snapshot(key)
        with self._lock:
            robots = [{"name": n, **{k: v for k, v in r.items() if k != "quat"}} for n, r in self.robots.items()]
        prompt = gemini.orchestrate_prompt(q["prompt"], robots, self.nodes, list(snaps))
        data = gemini.parse_json(self.gemini.generate(
            model, prompt, [(k, s["jpeg"]) for k, s in snaps.items()], self.temperature, self.thinking))

        def resolve(camera, yx):
            key = self._camera(camera) if camera else next(iter(snaps), None)
            snap = snaps.get(key)
            if snap is None:
                return None
            placed = self._place(snap, gemini.to_pixels(yx, snap["w"], snap["h"]))
            return placed["node"] if placed else None

        self._n += 1
        plan = gemini.parse_tasks(data, {r["name"]: r for r in robots}, self.nodes, f"vlm{self._n}", resolve,
                                  self.task_ids)
        dispatch = bool(q.get("dispatch", True)) and self.auto_dispatch and bool(plan.tasks)
        if dispatch:
            self.tasks_pub.publish(String(data=json.dumps({"tasks": plan.tasks, "source": "vlm",
                                                           "instruction": q["prompt"]})))
        for w in plan.warnings:
            self.get_logger().warn(w)
        self.get_logger().info(f"orchestrate: {plan.reply!r} -> "
                               + (", ".join(f"{t['id']} ({t['type']}, {t['params'].get('robot', 'any')})"
                                            for t in plan.tasks) or "no tasks")
                               + (" (queued)" if dispatch else ""))
        return {"cameras": list(snaps), "reply": plan.reply, "tasks": plan.tasks, "warnings": plan.warnings,
                "dispatched": dispatch}


def main():
    rclpy.init()
    node = VlmNode()
    ex = MultiThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
