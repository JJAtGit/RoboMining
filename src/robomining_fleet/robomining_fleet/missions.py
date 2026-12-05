"""Mission tasks -> concrete waypoint plans (no ROS imports).

Task types (RoboMining.pdf Phase 3 Steps 2-3):
  survey   drone lawn-mower pass over the pit at altitude
  patrol   loop over named nodes (e.g. ROM pad corners)
  inspect  visit nodes and dwell at each (crusher, conveyor, leach pad)
  sample   G1: walk to a sample site, collect, carry to the drop zone, place
  haul     UGV: drive to the load point, load, drive to the dump point, dump
  goto     move to a node
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .routing import SiteGraph

# capability required by default for each task type
TASK_CAPABILITY = {"survey": "survey", "patrol": "patrol", "inspect": "inspect",
                   "sample": "sample", "haul": "haul", "goto": None}


@dataclass
class Stop:
    """A place the robot must reach, optionally performing an action there."""
    target: str | tuple          # site node name, or explicit world xyz (air robots)
    action: str = ""
    duration: float = 0.0


@dataclass
class Task:
    id: str
    type: str
    params: dict = field(default_factory=dict)
    depends_on: list = field(default_factory=list)
    priority: int = 0
    capability: str | None = None
    loops: int = 1

    @classmethod
    def from_dict(cls, d: dict) -> "Task":
        if d["type"] not in TASK_CAPABILITY:
            raise ValueError(f"task {d['id']}: unknown type {d['type']}")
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
        return [Stop(p.get("load", "haul_load_point"), "load", d),
                Stop(p.get("dump", "rom_dump"), "dump", d)]
    if task.type == "goto":
        return [Stop(p["node"])]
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


def plan_for(task: Task, graph: SiteGraph, robot_kind: str, start_pos, cruise_altitude: float = 35.0) -> Plan:
    """Expand a task into a waypoint plan for a robot currently at ``start_pos``."""
    stops = task_stops(task, graph)
    route, wps, acts, durs = [], [], [], []
    pos, cost = tuple(start_pos), 0.0
    for loop in range(max(1, task.loops)):
        for s in stops:
            if robot_kind == "air":
                tgt = s.target if isinstance(s.target, tuple) else _above(graph.xyz(s.target), cruise_altitude)
                route.append(s.target if isinstance(s.target, str) else "")
                wps.append(tgt), acts.append(s.action), durs.append(s.duration)
                cost += math.dist(pos, tgt)
                pos = tgt
                continue
            path, d = graph.route_from(pos, s.target)
            cost += d
            # skip a leading node we are already standing on
            if len(path) > 1 and math.dist(pos, graph.xyz(path[0])) < 2.0:
                path = path[1:]
            for i, n in enumerate(path):
                last = i == len(path) - 1
                route.append(n)
                wps.append(graph.xyz(n))
                acts.append(s.action if last else "")
                durs.append(s.duration if last else 0.0)
            pos = graph.xyz(s.target)
    return Plan(route, wps, acts, durs, cost)


def _above(xyz, alt):
    return (xyz[0], xyz[1], max(xyz[2], 0.0) + alt)
