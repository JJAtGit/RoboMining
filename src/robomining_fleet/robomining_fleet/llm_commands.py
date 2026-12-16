"""Turn natural-language commands into velocity commands with DeepSeek (no ROS here).

The LLM is asked for a JSON plan (DeepSeek's JSON output mode)::

    {"reply": "Driving the hauler forward for 5 s.",
     "commands": [{"robot": "hauler_01", "linear_x": 1.0, "linear_y": 0.0, "linear_z": 0.0,
                   "angular_z": 0.0, "duration": 5.0}, ...]}

``robot`` is a robot name, ``all``, ``ground`` or ``air``. Commands for the same robot run one
after the other; different robots move at the same time. :func:`parse_plan` checks the plan
against the fleet: unknown robots are dropped, speeds clamped to each robot's limits, ground
robots only get forward speed and yaw rate, and durations are capped.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

DEEPSEEK_URL = "https://api.deepseek.com/chat/completions"
DEEPSEEK_MODEL = "deepseek-chat"
API_KEY_ENV = "DEEPSEEK_API_KEY"
MAX_DURATION = 30.0      # s, per command
DEFAULT_DURATION = 3.0   # s, when the LLM leaves it out
GROUPS = ("all", "ground", "air")
STOP_WORDS = {"stop", "halt", "stop all", "stop everything", "all stop", "emergency stop", "estop", "e-stop",
              "freeze"}


@dataclass
class RobotInfo:
    name: str
    type: str = "generic"
    kind: str = "ground"           # ground | air
    max_lin: float = 0.5           # m/s
    max_ang: float = 0.5           # rad/s
    state: str = "UNKNOWN"         # from /fleet/status: IDLE | BUSY | OFFLINE ...


@dataclass
class Segment:
    """One velocity held for ``duration`` s."""
    linear_x: float = 0.0
    linear_y: float = 0.0
    linear_z: float = 0.0
    angular_z: float = 0.0
    duration: float = DEFAULT_DURATION

    def is_zero(self) -> bool:
        return not any((self.linear_x, self.linear_y, self.linear_z, self.angular_z))


@dataclass
class Plan:
    reply: str = ""
    segments: dict[str, list[Segment]] = field(default_factory=dict)   # robot -> segments in order
    warnings: list[str] = field(default_factory=list)


def env_file_candidates(start: str | None = None) -> list[str]:
    """Where to look for a ``.env``: the current directory, then the folders above ``start``
    (this module's installed path, which lies inside the colcon workspace)."""
    out = [os.path.join(os.getcwd(), ".env")]
    d = os.path.dirname(os.path.abspath(start or __file__))
    while True:
        out.append(os.path.join(d, ".env"))
        parent = os.path.dirname(d)
        if parent == d:
            return list(dict.fromkeys(out))
        d = parent


def api_key(var: str | tuple = API_KEY_ENV, env_file: str = "") -> tuple[str, str]:
    """The API key and where it came from: the environment, else the first ``.env`` that sets it.
    ``var`` may be several names, tried in order. Only those lines are read; nothing else in
    the file is loaded."""
    names = (var,) if isinstance(var, str) else tuple(var)
    for n in names:
        if os.environ.get(n):
            return os.environ[n], "environment"
    for path in ([env_file] if env_file else env_file_candidates()):
        try:
            with open(path) as f:
                found = {}
                for line in f:
                    k, sep, v = line.strip().removeprefix("export ").partition("=")
                    if sep and k.strip() in names and v.strip():
                        found.setdefault(k.strip(), v.strip().strip("'\""))
        except OSError:
            continue
        for n in names:
            if n in found:
                return found[n], path
    return "", ""


def is_stop(prompt: str) -> bool:
    """A plain stop command: handled at once, without asking the LLM."""
    return re.sub(r"[^a-z\- ]", "", prompt.lower()).strip() in STOP_WORDS


def system_prompt(robots: list[RobotInfo]) -> str:
    lines = [f"- {r.name}: {r.type}, {r.kind}, max {r.max_lin:g} m/s and {r.max_ang:g} rad/s, {r.state}"
             for r in robots]
    return f"""You command a fleet of robots in a simulated open-pit mine through velocity commands.
Translate the operator's instruction into velocity commands and answer in json only.

Robots (name: type, kind, speed limits, state):
{chr(10).join(lines) or "- (none known yet)"}

Output a json object exactly like:
{{"reply": "<one short sentence for the operator>",
  "commands": [{{"robot": "<robot name, or all, ground or air>", "linear_x": 0.0, "linear_y": 0.0,
                 "linear_z": 0.0, "angular_z": 0.0, "duration": 3.0}}]}}

Rules:
- Body frame: linear_x forward (+) / back (-) in m/s, linear_y left (+) in m/s, linear_z up (+) in
  m/s, angular_z turn left / counter-clockwise (+) in rad/s. duration in seconds (max {MAX_DURATION:g}).
- Ground robots only use linear_x and angular_z. Only air robots (drones) use linear_y and linear_z.
- To turn by an angle, use angular_z * duration = angle in radians (90 degrees = 1.571 rad).
- To go a distance, use linear_x * duration = distance. Stay within each robot's limits.
- Commands for the same robot run one after another; different robots move at the same time.
- "stop" means a command with all velocities 0 and duration 0.
- Robots that are BUSY are running a mission task; command them only if the operator names them.
- If the instruction is unclear or not about moving robots, return no commands and say why in reply."""


def request_body(prompt: str, robots: list[RobotInfo], model: str = DEEPSEEK_MODEL) -> dict:
    return {
        "model": model,
        "messages": [{"role": "system", "content": system_prompt(robots)},
                     {"role": "user", "content": prompt}],
        "response_format": {"type": "json_object"},
        "temperature": 0.0,
        "max_tokens": 1024,
        "stream": False,
    }


def ask_deepseek(prompt: str, robots: list[RobotInfo], api_key: str = "", model: str = DEEPSEEK_MODEL,
                 url: str = DEEPSEEK_URL, timeout: float = 30.0, opener=urllib.request.urlopen) -> str:
    """Send the prompt to DeepSeek and return the JSON text it answers with."""
    if not api_key:
        raise RuntimeError(f"no DeepSeek API key: set {API_KEY_ENV} or put it in a .env file")
    req = urllib.request.Request(
        url, data=json.dumps(request_body(prompt, robots, model)).encode(), method="POST",
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"})
    try:
        with opener(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode())
    except urllib.error.HTTPError as e:   # the body says why (bad key, no balance, ...)
        detail = e.read().decode(errors="replace")[:300]
        raise RuntimeError(f"DeepSeek HTTP {e.code}: {detail}") from None
    except urllib.error.URLError as e:
        raise RuntimeError(f"DeepSeek unreachable: {e.reason}") from None
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError):
        raise RuntimeError(f"unexpected DeepSeek answer: {str(data)[:300]}") from None
    if not content:   # JSON mode can return empty content now and then
        raise RuntimeError("DeepSeek returned an empty answer; try rephrasing")
    return content


def _num(v, default=0.0) -> float:
    try:
        f = float(v)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _clamp(v: float, limit: float) -> float:
    return max(-limit, min(limit, v))


def targets(name: str, robots: dict[str, RobotInfo]) -> list[str]:
    name = str(name or "").strip()
    if name.lower() == "all":
        return list(robots)
    if name.lower() in ("ground", "air"):
        return [n for n, r in robots.items() if r.kind == name.lower()]
    if name in robots:
        return [name]
    by_lower = {n.lower(): n for n in robots}
    return [by_lower[name.lower()]] if name.lower() in by_lower else []


def parse_plan(text: str, robots: dict[str, RobotInfo], allow_busy: bool = False) -> Plan:
    """Check the LLM's JSON against the fleet and turn it into per-robot segments."""
    try:
        data = json.loads(text)
    except json.JSONDecodeError as e:
        return Plan(warnings=[f"the LLM did not return valid JSON ({e.msg})"])
    if not isinstance(data, dict):
        return Plan(warnings=["the LLM's JSON is not an object"])
    plan = Plan(reply=str(data.get("reply", "")))
    cmds = data.get("commands", [])
    if isinstance(cmds, dict):
        cmds = [cmds]
    if not isinstance(cmds, list):
        plan.warnings.append("'commands' is not a list")
        return plan
    # robots the operator named on their own (not through all / ground / air)
    explicit = {n for c in cmds if isinstance(c, dict) and str(c.get("robot", "")).strip().lower() not in GROUPS
                for n in targets(c.get("robot"), robots)}
    for c in cmds:
        if not isinstance(c, dict):
            continue
        names = targets(c.get("robot"), robots)
        if not names:
            plan.warnings.append(f"unknown robot {c.get('robot')!r}")
            continue
        for n in names:
            r = robots[n]
            if r.state == "BUSY" and not allow_busy and n not in explicit:
                plan.warnings.append(f"{n} is busy with a mission task; left alone")
                continue
            dur = _num(c.get("duration"), DEFAULT_DURATION)
            seg = Segment(linear_x=_clamp(_num(c.get("linear_x")), r.max_lin),
                          angular_z=_clamp(_num(c.get("angular_z")), r.max_ang),
                          duration=max(0.0, min(MAX_DURATION, dur)))
            if dur > MAX_DURATION:
                plan.warnings.append(f"{n}: duration {dur:g} s capped at {MAX_DURATION:g} s")
            if r.kind == "air":
                seg.linear_y = _clamp(_num(c.get("linear_y")), r.max_lin)
                seg.linear_z = _clamp(_num(c.get("linear_z")), r.max_lin)
            elif _num(c.get("linear_y")) or _num(c.get("linear_z")):
                plan.warnings.append(f"{n} is a ground robot: sideways/vertical speed ignored")
            plan.segments.setdefault(n, []).append(seg)
    return plan


def describe(plan: Plan) -> str:
    """One line per robot, for the log and /llm_response."""
    out = []
    for n, segs in plan.segments.items():
        parts = [("stop" if s.is_zero() else
                  f"vx={s.linear_x:+.2f}" + (f" vy={s.linear_y:+.2f}" if s.linear_y else "")
                  + (f" vz={s.linear_z:+.2f}" if s.linear_z else "") + f" wz={s.angular_z:+.2f}")
                 + (f" for {s.duration:g} s" if not s.is_zero() else "") for s in segs]
        out.append(f"{n}: " + ", then ".join(parts))
    return "; ".join(out)
