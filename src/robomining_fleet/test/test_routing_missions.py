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
    assert d > 100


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


def test_excavate_is_one_stop_and_one_action(site_map):
    g = SiteGraph(site_map)
    t = Task.from_dict({"id": "x", "type": "excavate",
                        "params": {"truck": "hauler_01", "passes": 3, "dig": 10.0, "load": 12.0}})
    assert t.capability == "excavate"
    plan = plan_for(t, g, "ground", g.xyz("dig_face"))
    assert plan.route == ["dig_face"]
    assert plan.actions == ["excavate=hauler_01*3"] and plan.durations == [66.0]
    with pytest.raises(ValueError, match="truck"):
        Task.from_dict({"id": "x", "type": "excavate", "params": {}})


def test_truck_runs_in_and_out_straight(site_map):
    g = SiteGraph(site_map)
    spot = plan_for(Task.from_dict({"id": "s", "type": "goto", "params": {
        "node": "truck_load_point", "via": ["truck_load_entry"]}}), g, "ground", g.xyz("park_8"))
    assert spot.route[-2:] == ["truck_load_entry", "truck_load_point"]
    haul = plan_for(Task.from_dict({"id": "h", "type": "haul", "params": {
        "load": "truck_load_point", "dump_via": ["truck_load_exit"], "dump": "rom_truck_dump"}}),
        g, "ground", g.xyz("truck_load_point"))
    i = haul.route.index("truck_load_exit")
    assert haul.route[i - 1] == "truck_load_point" and haul.actions[i - 1] == "load"
    assert haul.route[-1] == "rom_truck_dump" and haul.actions[-1] == "dump"


def test_machines_keep_nearer_the_ramp_centreline(site_map):
    g = SiteGraph(site_map)
    t = Task.from_dict({"id": "d", "type": "goto", "params": {"node": "ramp_bottom"}})
    small = plan_for(t, g, "ground", g.xyz("ramp_top"))
    big = plan_for(t, g, "ground", g.xyz("ramp_top"), lane_offset=1.0)
    ramp = [i for i, n in enumerate(small.route) if g.zones.get(n) == "ramp" and n != small.route[-1]]
    assert ramp
    for i in ramp:
        n = g.xyz(small.route[i])
        assert math.dist(small.waypoints[i][:2], n[:2]) == pytest.approx(g.ramp_lane_offset, abs=1e-6)
        assert math.dist(big.waypoints[i][:2], n[:2]) == pytest.approx(1.0, abs=1e-6)
