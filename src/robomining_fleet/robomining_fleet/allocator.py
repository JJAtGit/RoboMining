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
    def from_mission(cls, mission: dict) -> "TaskBook":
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
        return book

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


def allocate(book: TaskBook, robots: dict[str, RobotInfo],
             cost_fn: Callable[[Task, RobotInfo], float]) -> list[tuple[str, str]]:
    """Return [(task_id, robot_id)] for this tick and mark them ASSIGNED."""
    busy = {r.robot for r in book.tasks.values() if r.state in (ASSIGNED, ACTIVE)}
    free = [r for r in robots.values() if r.state == "IDLE" and r.id not in busy]
    out = []
    for rec in book.ready():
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
    return out
