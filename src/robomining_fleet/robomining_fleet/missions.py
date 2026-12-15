"""Mission tasks -> concrete waypoint plans (no ROS imports).

Task types (RoboMining.pdf Phase 3 Steps 2-3):
  survey   drone lawn-mower pass over the pit at altitude
  patrol   loop over named nodes (e.g. ROM pad corners)
  inspect  visit nodes and dwell at each (crusher, conveyor, leach pad)
  sample   G1: walk to a sample site, collect, carry to the drop zone, place
  haul     UGV / hauler: drive to the load point, load, drive to the dump point, dump
           (params.load_via / dump_via: nodes to pass on the way to the load / dump point,
           e.g. a straight run-in and run-out for the articulated hauler)
  goto     move to a node (params.via: nodes to pass first)
  excavate excavator: at the dig face, ``passes`` x (dig the muckpile, swing round and
           tip the bucket into ``truck``'s bed), as one action "excavate=<truck>*<passes>"
           lasting passes x (dig + load) s; the truck must already be there, so make the
           task depend on the truck's goto
  follow   drone: keep station behind and above another robot until it has parked
           (params: target, height, behind); the allocator ends the task
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .routing import SiteGraph

# capability required by default for each task type
TASK_CAPABILITY = {"survey": "survey", "patrol": "patrol", "inspect": "inspect",
                   "sample": "sample", "haul": "haul", "goto": None, "follow": "follow",
                   "excavate": "excavate"}


@dataclass
class Stop:
    """A place the robot must reach, optionally performing an action there."""
    target: str | tuple          # site node name, or explicit world xyz (air robots)
    action: str = ""
    duration: float = 0.0
    land: bool = False           # air robots: descend onto the node instead of hovering above it


@dataclass
class Task:
    id: str
    type: str
    params: dict = field(default_factory=dict)
    depends_on: list = field(default_factory=list)
    priority: int = 0
    capability: str | None = None
    loops: int = 1
    return_home: bool = False    # generated end-of-mission task: go back to the parking slot


    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        if d["type"] not in TASK_CAPABILITY:
            raise ValueError(f"task {d['id']}: unknown type {d['type']}")
        if d["type"] == "follow" and "target" not in d.get("params", {}):
            raise ValueError(f"task {d['id']}: follow needs params.target (a robot name)")
        if d["type"] == "excavate" and "truck" not in d.get("params", {}):
            raise ValueError(f"task {d['id']}: excavate needs params.truck (the hauler to load)")
        return cls(id=d["id"], type=d["type"], params=d.get("params", {}),
                   depends_on=list(d.get("depends_on", [])), priority=int(d.get("priority", 0)),
                   capability=d.get("capability", TASK_CAPABILITY[d["type"]]),
                   loops=int(d.get("params", {}).get("loops", 1)))


def task_stops(task: Task, graph: SiteGraph) -> list[Stop]:
    p = task.params
    if task.type == "survey":
        return [Stop(xyz) for xyz in survey_pattern(graph, p.get("spacing", 25.0),
                                                    p.get("altitude", 35.0), p.get("margin", 10.0))]
    if task.type == "patrol":
        return [Stop(n) for n in p["nodes"]]
    if task.type == "inspect":
        return [Stop(n, "inspect", float(p.get("duration", 3.0))) for n in p["nodes"]]
    if task.type == "sample":
        d = float(p.get("duration", 5.0))
        return [Stop(p["site"], "collect_sample", d),
                Stop(p.get("handoff", "handoff_point"), "place_sample", d / 2)]
    if task.type == "haul":
        d = float(p.get("duration", 4.0))
        return ([Stop(n) for n in p.get("load_via", [])]
                + [Stop(p.get("load", "haul_load_point"), "load", d)]
                + [Stop(n) for n in p.get("dump_via", [])]
                + [Stop(p.get("dump", "rom_dump"), "dump", float(p.get("dump_duration", d)))])
    if task.type == "goto":
        return [Stop(n) for n in p.get("via", [])] + [Stop(p["node"], land=bool(p.get("land", False)))]
    if task.type == "excavate":
        # one stop and one action for the whole job: the excavator stays put while it
        # works (re-approaching the same spot between passes would mean small, slow turns
        # of a 17 t machine); its driver splits the time into dig and load passes
        passes = int(p.get("passes", 2))
        each = float(p.get("dig", 10.0)) + float(p.get("load", 12.0))
        return [Stop(p.get("site", "dig_face"), f"excavate={p['truck']}*{passes}", passes * each)]
    if task.type == "follow":
        return []  # no fixed route: the agent tracks the target live
    raise ValueError(task.type)


def survey_pattern(graph: SiteGraph, spacing: float, altitude: float, margin: float) -> list[tuple]:
    """Boustrophedon (lawn-mower) lines covering the pit's bounding square."""
    r = graph.site_map["pit"]["rim_radius"] + margin
    pts, k = [], 0
    y = -r
    while y <= r + 1e-6:
        xs = (-r, r) if k % 2 == 0 else (r, -r)
        pts += [(xs[0], y, altitude), (xs[1], y, altitude)]
        y += spacing
        k += 1
    return pts


@dataclass
class Plan:
    route: list            # node names (for logging / visualisation)
    waypoints: list        # [(x, y, z)]
    actions: list          # per-waypoint action name ('' = pass through)
    durations: list        # per-waypoint action duration
    cost: float            # path length, metres


def plan_for(task: Task, graph: SiteGraph, robot_kind: str, start_pos, cruise_altitude: float = 35.0,
             lane_offset: float | None = None) -> Plan:
    """Expand a task into a waypoint plan for a robot currently at ``start_pos``."""
    stops = task_stops(task, graph)
    route, wps, acts, durs = [], [], [], []
    pos, cost = tuple(start_pos), 0.0

    def add(name, xyz, action="", duration=0.0):
        nonlocal pos, cost
        route.append(name), wps.append(xyz), acts.append(action), durs.append(duration)
        cost += math.dist(pos, xyz)
        pos = xyz

    if robot_kind == "air" and pos[2] < 5.0:
        # parked on the ground: climb straight up before flying anywhere, so the
        # drone never sweeps low over the robots parked next to it
        add("", (pos[0], pos[1], cruise_altitude))
    for loop in range(max(1, task.loops)):
        for s in stops:
            if robot_kind == "air":
                if isinstance(s.target, tuple):
                    add("", s.target, s.action, s.duration)
                    continue
                node = graph.xyz(s.target)
                if s.land:  # fly over at altitude, then descend vertically
                    add(s.target, _above(node, cruise_altitude))
                    add(s.target, (node[0], node[1], node[2] + LAND_HEIGHT), s.action, s.duration)
                else:
                    add(s.target, _above(node, cruise_altitude), s.action, s.duration)
                continue
            path, d = graph.route_from(pos, s.target)
            cost += d
            # skip a leading node we are already standing on
            if len(path) > 1 and math.dist(pos, graph.xyz(path[0])) < 2.0:
                path = path[1:]
            pts = keep_right(graph, path, pos, lane_offset)
            for i, n in enumerate(path):
                last = i == len(path) - 1
                route.append(n)
                wps.append(pts[i])
                acts.append(s.action if last else "")
                durs.append(s.duration if last else 0.0)
            pos = graph.xyz(s.target)
    return Plan(route, wps, acts, durs, cost)


def keep_right(graph: SiteGraph, path: list[str], start, offset: float | None = None) -> list[tuple]:
    """Waypoints for a ground route, shifted to the right-hand lane on the haul ramp.

    Robots going up and down the ramp would otherwise meet head-on on its centreline (a hauler
    at 3 m/s knocked a walking G1 over). Ramp nodes move ``graph.ramp_lane_offset`` to the right
    of the direction of travel; the final node of a route stays exact. ``offset`` overrides
    it for one robot: the wide, slow-turning mining machines keep nearer the centreline, or
    they swing out onto the ramp's cut shoulder on the bends.
    """
    xyz = [graph.xyz(n) for n in path]
    off = graph.ramp_lane_offset if offset is None else offset
    out = []
    for i, (n, p) in enumerate(zip(path, xyz)):
        if off <= 0 or graph.zones.get(n) != "ramp" or i == len(path) - 1:
            out.append(p)
            continue
        a = xyz[i - 1] if i > 0 else start
        b = xyz[i + 1]
        dx, dy = b[0] - a[0], b[1] - a[1]
        norm = math.hypot(dx, dy)
        if norm < 1e-6:
            out.append(p)
            continue
        out.append((p[0] + off * dy / norm, p[1] - off * dx / norm, p[2]))
    return out


LAND_HEIGHT = 0.35  # drone base height above the ground when "landed"


def _above(xyz, alt):
    return (xyz[0], xyz[1], max(xyz[2], 0.0) + alt)
