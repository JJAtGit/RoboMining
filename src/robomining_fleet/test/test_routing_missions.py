import math

import pytest

from robomining_fleet.missions import Task, plan_for
from robomining_fleet.routing import SiteGraph


def test_pit_floor_to_rom_goes_up_the_ramp(site_map):
    g = SiteGraph(site_map)
    path, d = g.shortest_path("sample_site_1", "rom_dump")
    assert "ramp_bottom" in path and "ramp_top" in path
    i, j = path.index("ramp_bottom"), path.index("ramp_top")
    assert i < j
    ramp_z = [g.xyz(n)[2] for n in path[i:j + 1]]
    assert ramp_z == sorted(ramp_z)  # monotonic climb
    assert d > 200


def test_every_node_reachable(site_map):
    g = SiteGraph(site_map)
    for n in g.nodes:
        g.shortest_path("park_1", n)


def test_surface_robot_does_not_snap_to_floor(site_map):
    g = SiteGraph(site_map)
    rim = site_map["pit"]["rim_radius"]
    assert g.zones[g.nearest_node((rim + 3, 5.0, 0.0))] != "floor"


def test_sample_plan_actions(site_map):
    g = SiteGraph(site_map)
    t = Task.from_dict({"id": "s", "type": "sample", "params": {"site": "sample_site_1"}})
    plan = plan_for(t, g, "ground", g.xyz("pit_floor_center"))
    acts = [a for a in plan.actions if a]
    assert acts == ["collect_sample", "place_sample"]
    assert plan.waypoints[-1] == g.xyz("handoff_point")


def test_patrol_loops_unrolled(site_map):
    g = SiteGraph(site_map)
    t = Task.from_dict({"id": "p", "type": "patrol",
                        "params": {"nodes": ["rom_sw", "rom_se", "rom_ne", "rom_nw"], "loops": 2}})
    plan = plan_for(t, g, "ground", g.xyz("rom_sw"))
    assert plan.route.count("rom_ne") == 2


def test_survey_covers_pit_at_altitude(site_map):
    g = SiteGraph(site_map)
    t = Task.from_dict({"id": "v", "type": "survey", "params": {"spacing": 25, "altitude": 35}})
    plan = plan_for(t, g, "air", (90, -20, 0.3))
    assert all(z == 35 for _, _, z in plan.waypoints)
    ys = sorted({y for _, y, _ in plan.waypoints})
    assert ys[0] < -site_map["pit"]["rim_radius"] and ys[-1] > site_map["pit"]["rim_radius"] - 25


def test_drone_takes_off_vertically_and_lands_on_its_slot(site_map):
    g = SiteGraph(site_map)
    home = g.xyz("park_1")
    t = Task.from_dict({"id": "h", "type": "goto", "params": {"node": "park_1", "land": True}})
    plan = plan_for(t, g, "air", (150.0, 10.0, 0.3), cruise_altitude=35.0)
    assert plan.waypoints[0] == (150.0, 10.0, 35.0)               # straight up first
    assert plan.waypoints[-2][:2] == home[:2] and plan.waypoints[-2][2] == 35.0
    assert plan.waypoints[-1][:2] == home[:2] and plan.waypoints[-1][2] < 1.0  # touch down


def test_ground_robot_parks_through_its_approach_lane(site_map):
    g = SiteGraph(site_map)
    t = Task.from_dict({"id": "h", "type": "goto", "params": {"node": "park_3"}})
    plan = plan_for(t, g, "ground", g.xyz("rom_dump"))
    assert plan.route[-2:] == ["park_3_approach", "park_3"]


def test_ramp_traffic_keeps_right(site_map):
    """Going down and coming up the ramp use opposite lanes, half the ramp width apart."""
    g = SiteGraph(site_map)
    down = plan_for(Task.from_dict({"id": "d", "type": "goto", "params": {"node": "ramp_bottom"}}),
                    g, "ground", g.xyz("ramp_top"))
    up = plan_for(Task.from_dict({"id": "u", "type": "goto", "params": {"node": "ramp_top"}}),
                  g, "ground", g.xyz("ramp_bottom"))
    down_at = dict(zip(down.route, down.waypoints))
    up_at = dict(zip(up.route, up.waypoints))
    width = site_map["pit"]["ramp_width"]
    shared = [n for n in down_at if n in up_at and g.zones[n] == "ramp" and n != "ramp_top"]
    assert len(shared) > 10
    for n in shared:
        centre = g.xyz(n)
        assert math.dist(down_at[n][:2], centre[:2]) == pytest.approx(width / 4, abs=1e-6)
        assert math.dist(down_at[n][:2], up_at[n][:2]) > 0.45 * width
    # the end of a route is exact
    assert down.waypoints[-1] == g.xyz("ramp_bottom")
