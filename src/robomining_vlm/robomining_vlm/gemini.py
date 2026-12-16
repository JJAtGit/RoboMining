"""Gemini vision-language queries for the fleet (no ROS here).

Tasks (each asks for JSON and parses it):

  detect       object recognition: labelled 2D boxes
  point        pointing: labelled points on the things asked for
  spatial      spatial reasoning: an answer about the scene, with the points it refers to
  orchestrate  multi-robot task orchestration: mission tasks for the fleet, from the
               operator's instruction, the camera images, the robots' state and the site map

Gemini gives image coordinates normalised to 0-1000 as [y, x] (points) and
[ymin, xmin, ymax, xmax] (boxes); :func:`to_pixels` converts them.

Models: ``gemini-robotics-er-2-preview`` (Gemini Robotics-ER: embodied reasoning, pointing,
planning; served on the v1beta API) or ``gemini-3.8-flash`` (fast general multimodal).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field

from robomining_fleet.llm_commands import api_key as _api_key
from robomining_fleet.missions import TASK_CAPABILITY, Task

MODELS = {"er": "gemini-robotics-er-2-preview", "fast": "gemini-3.8-flash"}
API_VERSION = "v1beta"   # the Robotics-ER preview is only served there
# GEMENI_ is accepted too: that is how the key is spelt in this workspace's .env
API_KEY_NAMES = ("GEMINI_API_KEY", "GOOGLE_API_KEY", "GEMENI_API_KEY")
TASKS = ("detect", "point", "spatial", "orchestrate")
# task params that name site-map nodes (a node name, or a list of them)
NODE_PARAMS = {"node": False, "site": False, "handoff": False, "load": False, "dump": False,
               "via": True, "nodes": True, "load_via": True, "dump_via": True}
TASK_HELP = {
    "goto": "params {robot, node, via: [nodes passed first]}: drive / fly to a node",
    "inspect": "params {robot, nodes: [...], duration: s at each}: visit nodes and inspect",
    "patrol": "params {robot, nodes: [...], loops: n}: loop over nodes",
    "survey": "params {robot, altitude: m, spacing: m}: drone lawn-mower pass over the pit",
    "sample": "params {robot, site: sample node, handoff: node}: collect an ore sample (G1)",
    "haul": "params {robot, load: node, dump: node, load_via: [...], dump_via: [...]}: load and dump",
    "excavate": "params {robot, truck: hauler name, passes: n}: dig and load the truck at dig_face; "
                "depend on a goto that brings the truck to truck_load_point",
    "follow": "params {robot, target: robot name, height: m, behind: m}: drone follows a robot",
}


def api_key(env_file: str = "") -> tuple[str, str]:
    """The Gemini key and where it came from (environment or a .env file)."""
    return _api_key(API_KEY_NAMES, env_file)


def model_name(choice: str, er: str = MODELS["er"], fast: str = MODELS["fast"]) -> str:
    c = (choice or "er").strip()
    return {"er": er, "robotics": er, "fast": fast, "flash": fast}.get(c.lower(), c)


# ------------------------------------------------------------------ prompts
def detect_prompt(objects: str = "", max_items: int = 10) -> str:
    what = objects.strip() or ("the objects of interest: vehicles, robots, people, machines, equipment, "
                               "structures, rock piles and hazards")
    return (f"Detect {what} in the image, at most {max_items}. Answer in JSON only: a list "
            '[{"box_2d": [ymin, xmin, ymax, xmax], "label": "<short name>"}] with coordinates normalized '
            "to 0-1000. Give each object its own label (number them if there are several of a kind). "
            "Return [] if there is nothing to report.")


def point_prompt(target: str, max_items: int = 10) -> str:
    return (f"Point to {target.strip() or 'the objects of interest'} in the image, at most {max_items} points. "
            'Answer in JSON only: a list [{"point": [y, x], "label": "<short name>"}] with points '
            "normalized to 0-1000. Return [] if you cannot see it.")


def spatial_prompt(question: str) -> str:
    return (f"Question about the scene: {question.strip()}\n"
            "Reason about where things are, their sizes, distances, what is in the way and what could move "
            "where. Answer in JSON only: "
            '{"answer": "<short answer>", "reasoning": "<one or two sentences>", '
            '"points": [{"point": [y, x], "label": "<what>"}]} '
            "with points normalized to 0-1000 on the things the answer refers to ([] if none).")


def orchestrate_prompt(instruction: str, robots: list[dict], nodes: dict, cameras: list[str]) -> str:
    rows = []
    for r in robots:
        pos = r.get("pose")
        where = f" at ({pos[0]:.0f}, {pos[1]:.0f}, {pos[2]:.0f})" if pos else ""
        task = f", on task {r['task']}" if r.get("task") else ""
        rows.append(f"- {r['name']}: {r.get('type', '?')} ({r.get('kind', 'ground')}), can "
                    f"{', '.join(r.get('capabilities', [])) or 'goto'}; {r.get('state', 'UNKNOWN')}{task}{where}; "
                    f"home {r.get('home', '?')}")
    node_rows = [f"{n} ({v.get('zone', '')}: {v['xyz'][0]:.0f}, {v['xyz'][1]:.0f}, {v['xyz'][2]:.0f})"
                 for n, v in nodes.items() if not n.startswith("ramp_") or n in ("ramp_top", "ramp_bottom")]
    cams = ", ".join(cameras) if cameras else "none"
    types = "\n".join(f"- {t}: {h} (capability {TASK_CAPABILITY[t] or 'none needed'})"
                      for t, h in TASK_HELP.items())
    return f"""You orchestrate a fleet of robots in a simulated open-pit mine (world frame: x east, y north,
z up, metres). Turn the operator's instruction into mission tasks for the fleet's task allocator,
which routes each robot along the haul road and ramp between named site nodes.

Instruction: {instruction.strip()}

Robots:
{chr(10).join(rows)}

Site nodes (zone: x, y, z):
{"; ".join(node_rows)}

Camera images attached, in order: {cams}.

Task types:
{types}

Rules:
- Give each task a short unique id, a type, params with the robot that should do it (it must have the
  capability), and depends_on (ids of tasks in this answer that must finish first) and priority if needed.
- Use only the site node names above. When the instruction refers to something you see in an image,
  you may give {{"point": [y, x], "camera": "<camera>"}} (0-1000) instead of a node name; it is mapped to
  the nearest site node.
- Don't give tasks to robots that are BUSY unless the instruction names them. Keep it short: only what was
  asked for. Robots stay where the last task leaves them unless you send them home (goto their home node).
- If the instruction cannot be done with these robots and tasks, return no tasks and say why.

Answer in JSON only:
{{"reply": "<one or two sentences for the operator>", "tasks": [{{"id": "...", "type": "...",
"params": {{...}}, "depends_on": [], "priority": 0}}]}}"""


# ------------------------------------------------------------------ parsing
def parse_json(text: str):
    """JSON from the model's answer (tolerates ```json fences and text around it)."""
    t = (text or "").strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    for open_, close in (("[", "]"), ("{", "}")):
        i, j = t.find(open_), t.rfind(close)
        if 0 <= i < j:
            try:
                return json.loads(t[i:j + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"no JSON in the model's answer: {t[:200]!r}")


def _items(data, key: str) -> list:
    if isinstance(data, dict):
        for k in (key, "items", "objects", "points", "detections"):
            if isinstance(data.get(k), list):
                return data[k]
        return [data] if key in data else []
    return data if isinstance(data, list) else []


def to_pixels(yx, width: int, height: int) -> tuple[float, float]:
    """Gemini's normalised [y, x] (0-1000) -> pixel (u, v)."""
    y, x = float(yx[0]), float(yx[1])
    return (max(0.0, min(1000.0, x)) / 1000.0 * width, max(0.0, min(1000.0, y)) / 1000.0 * height)


def parse_points(data, width: int, height: int) -> list[dict]:
    out = []
    for it in _items(data, "point"):
        try:
            p = it["point"]
            if len(p) != 2:
                continue
            u, v = to_pixels(p, width, height)
        except (KeyError, TypeError, ValueError):
            continue
        out.append({"label": str(it.get("label", "")), "px": [round(u, 1), round(v, 1)]})
    return out


def parse_boxes(data, width: int, height: int) -> list[dict]:
    out = []
    for it in _items(data, "box_2d"):
        try:
            b = it["box_2d"]
            if len(b) != 4:
                continue
            u0, v0 = to_pixels(b[:2], width, height)
            u1, v1 = to_pixels(b[2:], width, height)
        except (KeyError, TypeError, ValueError):
            continue
        u0, u1 = sorted((u0, u1))
        v0, v1 = sorted((v0, v1))
        if u1 - u0 < 1 or v1 - v0 < 1:
            continue
        out.append({"label": str(it.get("label", "")), "box_px": [round(u0, 1), round(v0, 1), round(u1, 1),
                                                                   round(v1, 1)],
                    "px": [round((u0 + u1) / 2, 1), round((v0 + v1) / 2, 1)]})
    return out


@dataclass
class TaskPlan:
    reply: str = ""
    tasks: list[dict] = field(default_factory=list)      # mission-format task dicts, ready to queue
    warnings: list[str] = field(default_factory=list)


def parse_tasks(data, robots: dict, nodes: dict, prefix: str = "vlm", resolve_point=None,
                existing: set | None = None) -> TaskPlan:
    """Check the model's tasks against the fleet and site map.

    ``robots``: name -> {"capabilities": [...], ...}; ``nodes``: site node names (a dict or set).
    ``resolve_point(camera, [y, x]) -> node name | None`` maps an image point to a site node.
    Task ids get ``prefix`` so they can't clash with the mission's; ``depends_on`` may name
    tasks in the answer or ``existing`` ones."""
    plan = TaskPlan(reply=str(data.get("reply", "")) if isinstance(data, dict) else "")
    raw = data.get("tasks", []) if isinstance(data, dict) else data
    if not isinstance(raw, list):
        plan.warnings.append("'tasks' is not a list")
        return plan
    existing = set(existing or ())
    ids = {}
    for i, t in enumerate(raw):
        if isinstance(t, dict):
            ids[str(t.get("id") or f"task{i + 1}")] = f"{prefix}_{t.get('id') or f'task{i + 1}'}"
    for i, t in enumerate(raw):
        if not isinstance(t, dict):
            continue
        tid = str(t.get("id") or f"task{i + 1}")
        params = dict(t.get("params") or {})
        robot = params.get("robot")
        problem = None
        if t.get("type") not in TASK_CAPABILITY:
            problem = f"unknown task type {t.get('type')!r}"
        elif robot is not None and robot not in robots:
            problem = f"unknown robot {robot!r}"
        for key, many in NODE_PARAMS.items():
            if problem or key not in params:
                continue
            vals = params[key] if many else [params[key]]
            if many and not isinstance(vals, list):
                vals = [vals]
            fixed = []
            for v in vals:
                if isinstance(v, dict) and "point" in v:
                    n = resolve_point(v.get("camera", ""), v["point"]) if resolve_point else None
                    if n is None:
                        problem = f"{key}: could not place the image point {v['point']} on the site map"
                        break
                    plan.warnings.append(f"{tid}: image point {v['point']} -> {n}")
                    v = n
                if str(v) not in nodes:
                    problem = f"{key}: unknown site node {v!r}"
                    break
                fixed.append(str(v))
            if not problem:
                params[key] = fixed if many else fixed[0]
        cap = TASK_CAPABILITY.get(t.get("type"))
        if not problem and robot is not None and cap and cap not in robots[robot].get("capabilities", []):
            problem = f"{robot} can't {t['type']} (needs {cap})"
        for key in ("target", "truck"):
            if not problem and key in params and params[key] not in robots:
                problem = f"{key}: unknown robot {params[key]!r}"
        deps = []
        for dep in t.get("depends_on") or []:
            if str(dep) in ids:
                deps.append(ids[str(dep)])
            elif str(dep) in existing:
                deps.append(str(dep))
            elif not problem:
                problem = f"depends on unknown task {dep!r}"
        if not problem:
            d = {"id": ids[tid], "type": t["type"], "params": params, "depends_on": deps,
                 "priority": int(t.get("priority", 0) or 0)}
            try:
                Task.from_dict(d)
            except (ValueError, KeyError, TypeError) as e:
                problem = str(e)
        if problem:
            plan.warnings.append(f"task {tid} dropped: {problem}")
            continue
        plan.tasks.append(d)
    # a dropped task takes the tasks that depend on it with it
    kept = {d["id"] for d in plan.tasks}
    changed = True
    while changed:
        changed = False
        for d in list(plan.tasks):
            missing = [x for x in d["depends_on"] if x not in kept and x not in existing]
            if missing:
                plan.tasks.remove(d)
                kept.discard(d["id"])
                plan.warnings.append(f"task {d['id']} dropped: depends on dropped {missing[0]}")
                changed = True
    return plan


# ------------------------------------------------------------------ client
class Gemini:
    """Thin wrapper over the official google-genai SDK."""

    def __init__(self, key: str, api_version: str = API_VERSION, timeout: float = 60.0, client=None):
        if client is None:
            from google import genai
            from google.genai import types
            client = genai.Client(api_key=key, http_options=types.HttpOptions(
                api_version=api_version, timeout=int(timeout * 1000)))
        self.client = client

    def generate(self, model: str, prompt: str, images: list[tuple[str, bytes]] = (),
                 temperature: float = 0.5, thinking_budget: int = -1) -> str:
        """``images``: (label, JPEG bytes); each is introduced by its label. Returns the text."""
        from google.genai import types
        contents = []
        for label, jpeg in images:
            contents += [f"Image from camera {label}:", types.Part.from_bytes(data=jpeg, mime_type="image/jpeg")]
        contents.append(prompt)
        cfg = dict(temperature=temperature, response_mime_type="application/json")
        if thinking_budget >= 0:   # -1: the model's default
            cfg["thinking_config"] = types.ThinkingConfig(thinking_budget=thinking_budget)
        r = self.client.models.generate_content(model=model, contents=contents,
                                                config=types.GenerateContentConfig(**cfg))
        if not r.text:
            raise RuntimeError("Gemini returned an empty answer")
        return r.text


# ------------------------------------------------------------------ queries
ALIASES = {"detect": "detect", "find": "detect", "recognize": "detect", "recognise": "detect",
           "objects": "detect", "point": "point", "locate": "point", "spatial": "spatial",
           "ask": "spatial", "where": "spatial", "question": "spatial", "orchestrate": "orchestrate",
           "plan": "orchestrate", "task": "orchestrate", "tasks": "orchestrate", "do": "orchestrate"}


def parse_query(text: str) -> dict:
    """A /vlm/query message -> {task, prompt, camera, model, dispatch}.

    Accepts JSON ({"task": "point", "prompt": "the haul truck", "camera": "m350_survey",
    "model": "fast", "dispatch": false}), "<task>: <prompt>" with an optional "@<camera>" word
    ("@go2_scout detect: rocks"), or plain text, which is a spatial question (nothing moves)."""
    text = (text or "").strip()
    q = {"task": "spatial", "prompt": text, "camera": "", "model": "", "dispatch": True, "cameras": []}
    if text.startswith("{"):
        try:
            d = json.loads(text)
        except json.JSONDecodeError:
            d = None
        if isinstance(d, dict):
            q.update({k: d[k] for k in ("prompt", "camera", "model", "dispatch", "cameras") if k in d})
            q["task"] = ALIASES.get(str(d.get("task", "spatial")).lower(), str(d.get("task", "spatial")).lower())
            if isinstance(q["cameras"], str):
                q["cameras"] = [q["cameras"]]
            return q
    m = re.search(r"(?:^|\s)@([\w/]+)", text)
    if m:
        q["camera"] = m.group(1).strip("/")
        text = (text[:m.start()] + text[m.end():]).strip()
    m = re.match(r"^([A-Za-z]+)\s*:\s*(.*)$", text, re.S)
    if m and m.group(1).lower() in ALIASES:
        q["task"], text = ALIASES[m.group(1).lower()], m.group(2).strip()
    q["prompt"] = text
    return q
