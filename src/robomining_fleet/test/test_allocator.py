import math

from robomining_fleet.allocator import (ACTIVE, BLOCKED, FAILED, PENDING, SUCCEEDED, RobotInfo,
                                        TaskBook, allocate)
from robomining_fleet.missions import plan_for
from robomining_fleet.routing import SiteGraph


def fleet():
    return {
        "m350": RobotInfo("m350", "air", ["survey", "map"], (80, -20, 0.3), "IDLE"),
        "a2": RobotInfo("a2", "ground", ["patrol", "inspect"], (90, -30, 0.2), "IDLE"),
        "go2": RobotInfo("go2", "ground", ["inspect", "patrol", "map"], (95, -30, 0.2), "IDLE"),
        "ugv": RobotInfo("ugv", "ground", ["haul"], (100, -20, 0.6), "IDLE"),
        "g1": RobotInfo("g1", "ground", ["sample"], (4, 4, -19.8), "IDLE"),
    }


def cost_fn(graph):
    return lambda task, r: plan_for(task, graph, r.kind, r.pose).cost


def test_demo_mission_first_round(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission)
    out = dict(allocate(book, fleet(), cost_fn(g)))
    assert out["survey_pit"] == "m350"
    assert out["sample_1"] == "g1"
    assert {out["patrol_rom_pad"], out["inspect_plant"]} == {"a2", "go2"}
    assert "haul_1" not in out and book.tasks["haul_1"].state == BLOCKED
    assert "sample_2" not in out  # g1 already busy


def test_dependency_unblocks_after_success(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission)
    robots = fleet()
    allocate(book, robots, cost_fn(g))
    book.mark("sample_1", SUCCEEDED)
    robots["g1"].state = "IDLE"
    out = dict(allocate(book, robots, cost_fn(g)))
    assert out.get("haul_1") == "ugv"
    assert out.get("sample_2") == "g1"


def test_failure_retries_then_propagates(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission)
    robots = fleet()
    allocate(book, robots, cost_fn(g))
    book.mark("sample_1", FAILED, "stalled")
    assert book.tasks["sample_1"].state == PENDING  # first failure -> retry
    allocate(book, robots, cost_fn(g))
    book.mark("sample_1", FAILED, "stalled")
    assert book.tasks["sample_1"].state == FAILED
    book.ready()
    assert book.tasks["haul_1"].state == FAILED


def test_offline_robots_get_nothing(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission)
    robots = {k: RobotInfo(v.id, v.kind, v.capabilities, v.pose, "OFFLINE") for k, v in fleet().items()}
    assert allocate(book, robots, cost_fn(g)) == []
