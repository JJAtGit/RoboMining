"""Greedy, dependency-aware task allocation (no ROS imports).

Each tick: every task whose dependencies have SUCCEEDED is offered, highest
priority first, to the IDLE robot that has the required capability and the
lowest route cost to the task. This is the "simple task allocator" from
RoboMining.pdf; swap it for auctions / MILP later behind the same interface.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

from .missions import Task

PENDING, BLOCKED, ASSIGNED, ACTIVE, SUCCEEDED, FAILED = (
    "PENDING", "BLOCKED", "ASSIGNED", "ACTIVE", "SUCCEEDED", "FAILED")
DONE = {SUCCEEDED, FAILED}


@dataclass
class RobotInfo:
    id: str
    kind: str
    capabilities: list
    pose: tuple = (0.0, 0.0, 0.0)
    state: str = "OFFLINE"   # IDLE | BUSY | ERROR | OFFLINE


@dataclass
class TaskRecord:
    task: Task
    state: str = PENDING
    robot: str = ""
    detail: str = ""
    attempts: int = 0


@dataclass
class TaskBook:
    tasks: dict = field(default_factory=dict)   # id -> TaskRecord
    max_attempts: int = 2

    @classmethod
    def from_mission(cls, mission: dict, homes: dict | None = None) -> "TaskBook":
        """Build the task book. With ``finish: {return_home: true}`` in the mission and
        ``homes`` ({robot_id: parking node}), add one return-home task per robot."""
        book = cls()
        for d in mission["tasks"]:
            t = Task.from_dict(d)
            if t.id in book.tasks:
                raise ValueError(f"duplicate task id {t.id}")
            book.tasks[t.id] = TaskRecord(t)
        for rec in book.tasks.values():
            for dep in rec.task.depends_on:
                if dep not in book.tasks:
                    raise ValueError(f"task {rec.task.id} depends on unknown task {dep}")
        if mission.get("finish", {}).get("return_home", False):
            if not homes:
                raise ValueError("mission asks robots to return home but no homes were given")
            for robot, node in homes.items():
                tid = f"return_home_{robot}"
                if tid in book.tasks:
                    raise ValueError(f"task id {tid} is reserved")
                book.tasks[tid] = TaskRecord(Task(
                    id=tid, type="goto", params={"node": node, "robot": robot, "land": True},
                    priority=-1000, capability=None, return_home=True))
        return book

    def add(self, tasks: list[dict], robots=None) -> tuple[list[str], list[str]]:
        """Add tasks at run time (e.g. from the VLM orchestrator). Each must be valid, have a new
        id, depend only on known tasks (or ones in this batch) and, if it names a robot, name
        one of ``robots``. Returns (ids added, problems); invalid tasks are skipped."""
        added, problems = [], []
        batch = {str(d.get("id")) for d in tasks if isinstance(d, dict)}
        for d in tasks:
            try:
                t = Task.from_dict(d)
            except (ValueError, KeyError, TypeError) as e:
                problems.append(f"{d.get('id', '?') if isinstance(d, dict) else d}: {e}")
                continue
            robot = t.params.get("robot")
            if t.id in self.tasks:
                problems.append(f"{t.id}: duplicate task id")
            elif robots is not None and robot is not None and robot not in robots:
                problems.append(f"{t.id}: unknown robot {robot}")
            elif any(dep not in self.tasks and dep not in batch for dep in t.depends_on):
                problems.append(f"{t.id}: depends on an unknown task")
            else:
                self.tasks[t.id] = TaskRecord(t)
                added.append(t.id)
        # drop tasks whose in-batch dependency was rejected
        changed = True
        while changed:
            changed = False
            for tid in list(added):
                if any(dep not in self.tasks for dep in self.tasks[tid].task.depends_on):
                    del self.tasks[tid]
                    added.remove(tid)
                    problems.append(f"{tid}: depends on a rejected task")
                    changed = True
        return added, problems

    def has_work_for(self, robot: "RobotInfo") -> bool:
        """True while some unfinished, unassigned work task could still go to ``robot``."""
        for rec in self.tasks.values():
            t = rec.task
            if t.return_home or rec.state not in (PENDING, BLOCKED):
                continue
            if t.params.get("robot", robot.id) != robot.id:
                continue
            if t.capability is None or t.capability in robot.capabilities:
                return True
        return False

    def ready(self) -> list[TaskRecord]:
        out = []
        for rec in self.tasks.values():
            if rec.state not in (PENDING, BLOCKED):
                continue
            deps = [self.tasks[d].state for d in rec.task.depends_on]
            if any(s == FAILED for s in deps):
                rec.state, rec.detail = FAILED, "dependency failed"
            elif all(s == SUCCEEDED for s in deps):
                rec.state = PENDING
                out.append(rec)
            else:
                rec.state = BLOCKED
        return sorted(out, key=lambda r: -r.task.priority)

    def complete(self) -> bool:
        return all(r.state in DONE for r in self.tasks.values())

    def mark(self, task_id: str, state: str, detail: str = "") -> None:
        rec = self.tasks[task_id]
        if state == FAILED and rec.attempts < self.max_attempts:
            rec.state, rec.robot, rec.detail = PENDING, "", f"retrying: {detail}"
            return
        rec.state, rec.detail = state, detail


def finished_follows(book: TaskBook, robots: dict[str, RobotInfo]) -> list[str]:
    """Active follow tasks whose target is done: parked by its return-home task, or (without
    one) idle with no work left. A follow has no end of its own, so the allocator ends it."""
    out = []
    for tid, rec in book.tasks.items():
        if rec.task.type != "follow" or rec.state != ACTIVE:
            continue
        target = rec.task.params["target"]
        robot = robots.get(target)
        home = book.tasks.get(f"return_home_{target}")
        if robot is None or robot.state == "OFFLINE":
            done = True
        elif home is not None:
            done = home.state == SUCCEEDED
        else:
            working = any(r.robot == target and r.state in (ASSIGNED, ACTIVE) for r in book.tasks.values())
            done = robot.state == "IDLE" and not working and not book.has_work_for(robot)
        if done:
            out.append(tid)
    return out


def allocate(book: TaskBook, robots: dict[str, RobotInfo],
             cost_fn: Callable[[Task, RobotInfo], float]) -> list[tuple[str, str]]:
    """Return [(task_id, robot_id)] for this tick and mark them ASSIGNED."""
    busy = {r.robot for r in book.tasks.values() if r.state in (ASSIGNED, ACTIVE)}
    free = [r for r in robots.values() if r.state == "IDLE" and r.id not in busy]
    out = []
    for rec in book.ready():
        if rec.task.return_home:
            # go home only once nothing left in the mission could still need this robot
            robot = robots.get(rec.task.params["robot"])
            if robot is None or book.has_work_for(robot):
                continue
        cands = [r for r in free if rec.task.capability is None or rec.task.capability in r.capabilities]
        if "robot" in rec.task.params:  # explicit pinning
            cands = [r for r in cands if r.id == rec.task.params["robot"]]
        if not cands:
            continue
        costs = []
        for r in cands:
            try:
                costs.append((cost_fn(rec.task, r), r))
            except ValueError:  # unreachable
                continue
        if not costs:
            continue
        _, best = min(costs, key=lambda c: c[0])
        rec.state, rec.robot = ASSIGNED, best.id
        rec.attempts += 1
        free.remove(best)
        out.append((rec.task.id, best.id))
        home = book.tasks.get(f"return_home_{best.id}")
        if not rec.task.return_home and home and home.state in DONE:
            # a retried task pulled the robot back out: send it home again afterwards
            home.state, home.robot, home.detail, home.attempts = PENDING, "", "re-armed", 0
    return out
