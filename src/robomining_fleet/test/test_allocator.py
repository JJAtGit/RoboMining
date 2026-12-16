import math

import pytest

from robomining_fleet.allocator import (ACTIVE, BLOCKED, FAILED, PENDING, SUCCEEDED, RobotInfo,
                                        TaskBook, allocate)
from robomining_fleet.missions import plan_for
from robomining_fleet.routing import SiteGraph


HOMES = {"m350": "park_1", "a2": "park_2", "go2": "park_3", "ugv": "park_6", "g1": "park_5"}


def fleet(site_map=None):
    pos = {}
    for rid, node in HOMES.items():
        pos[rid] = tuple(site_map["nodes"][node]["xyz"]) if site_map else (90.0, -25.0, 0.0)
    return {
        "m350": RobotInfo("m350", "air", ["survey", "map"], pos["m350"], "IDLE"),
        "a2": RobotInfo("a2", "ground", ["patrol", "inspect"], pos["a2"], "IDLE"),
        "go2": RobotInfo("go2", "ground", ["inspect", "patrol", "map"], pos["go2"], "IDLE"),
        "ugv": RobotInfo("ugv", "ground", ["haul"], pos["ugv"], "IDLE"),
        "g1": RobotInfo("g1", "ground", ["sample"], pos["g1"], "IDLE"),
    }


@pytest.fixture
def mission(mission):
    """The demo mission with its pinned robots renamed to this test fleet's short ids."""
    short = {"go2_scout": "go2", "a2_patrol": "a2", "g1_01": "g1", "ugv_hauler_01": "ugv", "m350_survey": "m350"}
    for t in mission["tasks"]:
        p = t.get("params", {})
        for k in ("robot", "target"):
            if k in p:
                p[k] = short.get(p[k], p[k])
    return mission


def cost_fn(graph):
    return lambda task, r: plan_for(task, graph, r.kind, r.pose).cost


def test_demo_mission_first_round(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission, homes=HOMES)
    out = dict(allocate(book, fleet(site_map), cost_fn(g)))
    assert out["survey_pit"] == "m350"
    assert out["sample_1"] == "g1"
    assert out["patrol_rom_pad"] == "go2" and out["inspect_plant"] == "a2"   # pinned
    assert "haul_1" not in out and book.tasks["haul_1"].state == BLOCKED


def test_dependency_unblocks_after_success(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission, homes=HOMES)
    robots = fleet(site_map)
    allocate(book, robots, cost_fn(g))
    book.mark("sample_1", SUCCEEDED)
    robots["g1"].state = "IDLE"
    out = dict(allocate(book, robots, cost_fn(g)))
    assert out.get("haul_1") == "ugv"


def test_failure_retries_then_propagates(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission, homes=HOMES)
    robots = fleet(site_map)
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
    book = TaskBook.from_mission(mission, homes=HOMES)
    robots = {k: RobotInfo(v.id, v.kind, v.capabilities, v.pose, "OFFLINE") for k, v in fleet(site_map).items()}
    assert allocate(book, robots, cost_fn(g)) == []


def finish_all_work(book):
    for rec in book.tasks.values():
        if not rec.task.return_home:
            rec.state = SUCCEEDED


def test_return_home_tasks_generated(mission):
    book = TaskBook.from_mission(mission, homes=HOMES)
    homes = {r.task.params["robot"]: r.task.params["node"]
             for r in book.tasks.values() if r.task.return_home}
    assert homes == HOMES
    assert all(r.task.params["land"] for r in book.tasks.values() if r.task.return_home)


def test_no_one_goes_home_while_work_remains(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission, homes=HOMES)
    out = dict(allocate(book, fleet(site_map), cost_fn(g)))
    assert not any(t.startswith("return_home") for t in out)


def test_robot_goes_home_when_nothing_left_for_it(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission, homes=HOMES)
    robots = fleet(site_map)
    book.tasks["survey_pit"].state = SUCCEEDED   # the only survey task: drone is done
    out = dict(allocate(book, robots, cost_fn(g)))
    assert out.get("return_home_m350") == "m350"
    assert "return_home_ugv" not in out            # hauls still blocked -> ugv must wait


def test_whole_fleet_heads_home_after_last_task(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission, homes=HOMES)
    finish_all_work(book)
    out = dict(allocate(book, fleet(site_map), cost_fn(g)))
    assert {t for t in out if t.startswith("return_home")} == {f"return_home_{r}" for r in HOMES}
    assert all(out[f"return_home_{r}"] == r for r in HOMES)


def test_home_trip_rearmed_when_retry_needs_robot_again(site_map, mission):
    g = SiteGraph(site_map)
    book = TaskBook.from_mission(mission, homes=HOMES)
    robots = fleet(site_map)
    finish_all_work(book)
    book.tasks["return_home_g1"].state = SUCCEEDED
    book.tasks["sample_1"].state = PENDING          # e.g. a retry came back
    out = dict(allocate(book, robots, cost_fn(g)))
    assert out.get("sample_1") == "g1"
    assert book.tasks["return_home_g1"].state == PENDING


def test_mission_not_complete_until_fleet_is_home(mission):
    book = TaskBook.from_mission(mission, homes=HOMES)
    finish_all_work(book)
    assert not book.complete()
    for rec in book.tasks.values():
        rec.state = SUCCEEDED
    assert book.complete()


def test_follow_ends_when_target_has_parked():
    from robomining_fleet.allocator import finished_follows
    mission = {"finish": {"return_home": True},
               "tasks": [{"id": "s", "type": "sample", "params": {"site": "sample_site_1"}},
                         {"id": "f", "type": "follow", "params": {"target": "g1"}}]}
    book = TaskBook.from_mission(mission, homes=HOMES)
    robots = fleet()
    robots["m350"].capabilities = ["survey", "map", "follow"]
    out = dict(allocate(book, robots, lambda t, r: 1.0))
    assert out["f"] == "m350" and out["s"] == "g1"
    book.tasks["f"].state = ACTIVE
    assert finished_follows(book, robots) == []
    book.mark("s", SUCCEEDED)
    assert finished_follows(book, robots) == []          # g1 still has to walk home
    book.tasks["return_home_g1"].state = SUCCEEDED
    assert finished_follows(book, robots) == ["f"]
    # the drone itself only goes home after the follow
    assert book.has_work_for(robots["m350"]) is False


def test_follow_needs_a_target():
    import pytest
    from robomining_fleet.missions import Task
    with pytest.raises(ValueError):
        Task.from_dict({"id": "f", "type": "follow", "params": {}})


def test_tasks_added_at_run_time():
    from robomining_fleet.allocator import TaskBook
    book = TaskBook.from_mission({"tasks": [{"id": "survey", "type": "survey"}]})
    added, problems = book.add([
        {"id": "vlm1_look", "type": "inspect", "params": {"robot": "go2_scout", "nodes": ["crusher_feed"]}},
        {"id": "vlm1_home", "type": "goto", "params": {"robot": "go2_scout", "node": "park_3"},
         "depends_on": ["vlm1_look", "survey"]},
        {"id": "survey", "type": "goto", "params": {"node": "park_1"}},                 # id taken
        {"id": "vlm1_x", "type": "goto", "params": {"robot": "nobody", "node": "park_1"}},
        {"id": "vlm1_y", "type": "teleport", "params": {}},
        {"id": "vlm1_z", "type": "goto", "params": {"node": "park_1"}, "depends_on": ["vlm1_x"]},
        {"id": "vlm1_w", "type": "goto", "params": {"node": "park_1"}, "depends_on": ["ghost"]},
    ], robots={"go2_scout", "m350_survey"})
    assert added == ["vlm1_look", "vlm1_home"]
    assert len(problems) == 5 and book.tasks["vlm1_home"].task.depends_on == ["vlm1_look", "survey"]
    assert {r.task.id for r in book.ready()} == {"survey", "vlm1_look"}
    assert TaskBook().complete()   # an empty book (mission:=none) has nothing to wait for
