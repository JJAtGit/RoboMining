import math
import os
import xml.etree.ElementTree as ET

import yaml

from robomining_world.generate import generate
from robomining_world.robots import MACHINE_TYPES

HERE = os.path.dirname(__file__)
PARAMS = os.path.join(HERE, "..", "config", "mine_params.yaml")
FLEET = os.path.join(HERE, "..", "..", "robomining_bringup", "config", "fleet.yaml")


def test_generate_outputs(tmp_path):
    r = generate(PARAMS, FLEET, str(tmp_path))
    root = ET.parse(r["world"]).getroot()
    models = {m.get("name") for m in root.iter("model")}
    with open(FLEET) as f:
        fleet = yaml.safe_load(f)["robots"]
    for robot in fleet:
        # the excavator and hauler are spawned at launch from their URDFs
        assert (robot["name"] in models) != (robot["type"] in MACHINE_TYPES)
    assert {"open_pit_terrain", "primary_crusher", "heap_leach_pad", "conveyor"} <= models
    assert os.path.getsize(r["mesh"]) > 0

    site = yaml.safe_load(open(r["site_map"]))
    for n in ["ramp_top", "ramp_bottom", "handoff_point", "haul_load_point", "rom_dump", "crusher_feed"]:
        assert n in site["nodes"]
    bridges = yaml.safe_load(open(r["bridge"]))
    topics = {b["ros_topic_name"] for b in bridges}
    for robot in fleet:
        assert f"/{robot['name']}/odom" in topics
        if robot["type"] in MACHINE_TYPES:
            # driven through ros2_control (mining_machines), not a Gazebo velocity plugin
            assert f"/{robot['name']}/cmd_vel" not in topics
            assert f"/{robot['name']}/lidar/points" in topics
        else:
            assert f"/{robot['name']}/cmd_vel" in topics
    assert "/hauler_01/ore/detach" in topics
    assert "/clock" in topics


def test_fleet_starts_parked_together(tmp_path):
    r = generate(PARAMS, FLEET, str(tmp_path))
    robots = yaml.safe_load(open(r["fleet"]))["robots"]
    site = yaml.safe_load(open(r["site_map"]))
    homes = [x["home"] for x in robots]
    assert len(set(homes)) == len(homes)                 # one slot each
    # the excavator lives at its dig face in the pit; everyone else parks up top
    assert [x["home"] for x in robots if x["type"] == "excavator"] == ["dig_face"]
    robots = [x for x in robots if x["type"] != "excavator"]
    assert all(x["home"] in site["parking"] for x in robots)
    xy = [x["pose"][:2] for x in robots]
    assert max(math.dist(a, b) for a in xy for b in xy) < 20.0
    assert all(x["pose"][2] > 0.0 for x in robots)       # all on the surface


def test_parking_slot_has_single_approach_lane(tmp_path):
    r = generate(PARAMS, FLEET, str(tmp_path))
    site = yaml.safe_load(open(r["site_map"]))
    for slot in site["parking"]:
        edges = [e for e in site["edges"] if slot in e[:2]]
        assert len(edges) == 1 and f"{slot}_approach" in edges[0][:2]


def test_too_many_robots_for_parking_is_rejected(tmp_path):
    import pytest
    from robomining_world.geometry import PitParams
    from robomining_world.site import SiteLayout, SiteParams
    from robomining_world.world_builder import resolve_fleet
    layout = SiteLayout(PitParams(), SiteParams(parking_slots=2)).build()
    fleet = {"robots": [{"name": f"r{i}", "type": "go2"} for i in range(3)]}
    with pytest.raises(ValueError, match="parking"):
        resolve_fleet(fleet, layout)
    with pytest.raises(ValueError, match="share"):
        resolve_fleet({"robots": [{"name": "a", "type": "go2", "spawn": {"node": "park_1"}},
                                  {"name": "b", "type": "go2", "spawn": {"node": "park_1"}}]}, layout)


def test_pit_floor_legs_have_flat_corridor(tmp_path):
    """Every straight leg between pit-floor nodes must stay on flat floor for the full
    width of the UGV plus margin, clear of the ramp's fill shoulder."""
    import numpy as np
    from robomining_world.geometry import PitParams, heightfield

    r = generate(PARAMS, FLEET, str(tmp_path))
    site = yaml.safe_load(open(r["site_map"]))
    xs, ys, Z = heightfield(r["pit"])
    floor_z = site["nodes"]["pit_floor_center"]["xyz"][2]

    def z_at(x, y):
        i = int(np.clip(np.searchsorted(xs, x) - 1, 0, len(xs) - 2))
        j = int(np.clip(np.searchsorted(ys, y) - 1, 0, len(ys) - 2))
        return Z[j:j + 2, i:i + 2].max()

    nodes = site["nodes"]
    floor = {n for n, v in nodes.items() if v["zone"] == "floor"}
    toe = np.array(nodes["ramp_bottom"]["xyz"][:2])
    half = 2.0  # UGV half-width (1.1 m) + margin
    for a, b, _ in site["edges"]:
        if a not in floor or b not in floor:
            continue
        pa, pb = np.array(nodes[a]["xyz"][:2]), np.array(nodes[b]["xyz"][:2])
        d = pb - pa
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        for t in np.linspace(0, 1, 40):
            for off in np.linspace(-half, half, 9):
                x, y = pa + t * d + off * n
                if np.linalg.norm((x, y) - toe) < 4.0:  # where the ramp meets the floor
                    continue
                assert z_at(x, y) <= floor_z + 0.05, f"leg {a}->{b} crosses raised ground at ({x:.1f},{y:.1f})"


def test_unitree_robots_wear_official_meshes(tmp_path):
    """Go2/A2/G1 stand-ins show the imported Unitree meshes at real standing height."""
    import pytest
    from robomining_world.robots import spawn_height
    from robomining_world.unitree_skin import SKINS, find_share

    if any(find_share(pkg) is None for pkg, _, _ in SKINS.values()):
        pytest.skip("Unitree models not imported (src/unitree/import_unitree_assets.py)")
    r = generate(PARAMS, FLEET, str(tmp_path))
    root = ET.parse(r["world"]).getroot()
    fleet = yaml.safe_load(open(FLEET))["robots"]
    seen = set()
    for robot in fleet:
        if robot["type"] not in SKINS:
            continue
        model = next(m for m in root.iter("model") if m.get("name") == robot["name"])
        base = next(l for l in model.iter("link") if l.get("name") == "base_link")
        vis = [v for v in base.findall("visual") if v.get("name").startswith("unitree_")]
        assert len(vis) >= 15, robot["name"]
        assert not [v for v in base.findall("visual") if v.get("name") in ("vis", "torso_vis", "accent")]
        for v in vis:
            uri = v.find("geometry/mesh/uri").text
            assert uri.startswith("file://") and os.path.isfile(uri[7:])
        top = max(float(v.find("pose").text.split()[2]) for v in vis) + spawn_height(robot["type"]) - 0.05
        if robot["type"] == "g1":
            assert 1.0 < top < 1.4  # G1 is 1.32 m tall; the head mesh origin sits just below
        seen.add(robot["type"])
    assert seen == set(SKINS)


def test_legged_mode_leaves_unitree_robots_to_launch(tmp_path):
    res = generate(PARAMS, FLEET, str(tmp_path), legged=True)
    root = ET.parse(res["world"]).getroot()
    models = {m.get("name") for m in root.iter("model")}
    with open(res["fleet"]) as f:
        robots = yaml.safe_load(f)["robots"]
    with open(res["legged_sensors"]) as f:
        sensors = yaml.safe_load(f)
    walking = [r for r in robots if r["type"] in ("go2", "a2", "g1")]
    assert walking and all(r["legged"] for r in walking)
    for r in walking:
        assert r["name"] not in models          # spawned at launch from the URDF
        assert r["name"] in sensors and "<gazebo reference=" in sensors[r["name"]]
        assert r["max_linear_speed"] <= 1.0
    for r in robots:
        if r["type"] not in ("go2", "a2", "g1", *MACHINE_TYPES):
            assert r["name"] in models and not r.get("legged")
    assert float(root.find("world/physics/max_step_size").text) == 0.001
    with open(res["bridge"]) as f:
        bridged = {b["ros_topic_name"] for b in yaml.safe_load(f)}
    for r in walking:
        assert {f"/{r['name']}/odom", f"/{r['name']}/imu"} <= bridged
        assert f"/{r['name']}/cmd_vel" not in bridged  # the walking controller reads cmd_vel in ROS


def test_m350_gimbal_payload():
    """The M350 carries its camera and LiDAR on a yaw -> roll -> pitch gimbal whose axes
    are commanded from ROS 2, starting at nadir for surveying."""
    from robomining_world.robots import GIMBAL, robot_sdf
    xml, bridges = robot_sdf("m350_x", "m350", (0, 0, 1, 0, 0, 0))
    model = ET.fromstring(xml)
    links = {l.get("name"): l for l in model.iter("link")}
    joints = {j.get("name"): j for j in model.iter("joint")}
    chain = [(j.find("parent").text, j.find("child").text) for j in joints.values()]
    assert chain == [("base_link", "gimbal_yaw_link"), ("gimbal_yaw_link", "gimbal_roll_link"),
                     ("gimbal_roll_link", "gimbal_pitch_link")]
    head = {s.get("name"): s.get("type") for s in links["gimbal_pitch_link"].iter("sensor")}
    assert head == {"camera": "camera", "lidar": "gpu_lidar"}
    assert [s.get("name") for s in links["base_link"].iter("sensor")] == ["imu"]
    assert all(links[n].find("gravity").text == "0" for n in links)   # flies like the body

    ctrls = {p.find("joint_name").text: p for p in model.iter("plugin")
             if p.get("name") == "gz::sim::systems::JointPositionController"}
    assert set(ctrls) == set(joints)
    assert float(ctrls["gimbal_pitch_joint"].find("initial_position").text) == GIMBAL["start"]["pitch"]
    assert all(float(c.find("i_max").text) > 0 for c in ctrls.values())

    topics = {b["ros_topic_name"]: b for b in bridges}
    for axis in ("yaw", "roll", "pitch"):
        b = topics[f"/m350_x/gimbal/{axis}/cmd_pos"]
        assert b["direction"] == "ROS_TO_GZ" and b["ros_type_name"] == "std_msgs/msg/Float64"
    for t in ("/m350_x/camera/image", "/m350_x/camera/camera_info", "/m350_x/lidar/points",
              "/m350_x/gimbal/joint_states", "/m350_x/imu", "/m350_x/odom"):
        assert topics[t]["direction"] == "GZ_TO_ROS"


def test_m350_payload_profiles():
    """The gimbal sensors render light by default (the walking robots fall when the full
    1080p / 250 m spec stalls the sim); ``payload="full"`` gives the full spec."""
    import pytest
    from robomining_world.robots import PAYLOADS, robot_sdf

    def head_sensors(payload=None):
        xml, _ = robot_sdf("m", "m350", (0, 0, 1, 0, 0, 0), *([payload] if payload else []))
        head = next(l for l in ET.fromstring(xml).iter("link") if l.get("name") == "gimbal_pitch_link")
        cam, lidar = head.find("sensor[@type='camera']"), head.find("sensor[@type='gpu_lidar']")
        return ((int(cam.find("update_rate").text), int(cam.find("camera/image/width").text),
                 int(cam.find("camera/image/height").text)),
                (int(lidar.find("lidar/scan/horizontal/samples").text),
                 int(lidar.find("lidar/scan/vertical/samples").text),
                 float(lidar.find("lidar/range/max").text)))

    assert head_sensors() == (PAYLOADS["light"]["camera"], PAYLOADS["light"]["lidar"])
    assert head_sensors("full") == ((30, 1920, 1080), (360, 32, 250.0))
    with pytest.raises(ValueError, match="payload"):
        robot_sdf("m", "m350", (0, 0, 1, 0, 0, 0), "huge")


def test_dig_area_for_the_excavator_and_hauler(tmp_path):
    """The excavator's dig face, the truck's straight lane past it and the muckpile: the bed
    of a truck at the load point is in the arm's dumping reach, and the ore samples (and
    the G1 collecting them) stay clear of the swinging arm and the truck's turn."""
    import numpy as np
    from robomining_world.site import SiteLayout

    r = generate(PARAMS, FLEET, str(tmp_path))
    site = yaml.safe_load(open(r["site_map"]))
    xy = {n: np.array(v["xyz"][:2]) for n, v in site["nodes"].items()}
    floor_r = r["pit"].floor_radius
    for n in ("dig_face", "truck_load_entry", "truck_load_point", "truck_load_exit"):
        assert site["nodes"][n]["zone"] == "floor" and np.linalg.norm(xy[n]) < floor_r - 3.0
    # entry -> load -> exit is one straight line
    t1 = xy["truck_load_point"] - xy["truck_load_entry"]
    t2 = xy["truck_load_exit"] - xy["truck_load_point"]
    assert abs(t1[0] * t2[1] - t1[1] * t2[0]) / (np.linalg.norm(t1) * np.linalg.norm(t2)) < 1e-3
    t = t1 / np.linalg.norm(t1)
    bed = xy["truck_load_point"] - t * SiteLayout.BED_BEHIND
    assert np.linalg.norm(bed - xy["dig_face"]) == pytest_approx(SiteLayout.BED_REACH, rel=1e-3)
    # the muckpile lies on the far side of the excavator from the truck
    pile = np.array(site["structures"]["muckpile"]["center"])
    assert np.dot(pile - xy["dig_face"], bed - xy["dig_face"]) < 0
    for s in site["ore_samples"]:
        x, y = s["xyz"][:2]
        for n in ("dig_face", "truck_load_point", "truck_load_entry", "truck_load_exit"):
            assert np.linalg.norm(np.array([x, y]) - xy[n]) > 5.0
    world = open(r["world"]).read()
    assert '<model name="muckpile">' in world


def test_ore_samples_clear_of_other_sampling_paths(tmp_path):
    """A loose sample rock where a robot stands or walks for another sample trips it."""
    from robomining_world.site import SiteLayout, _seg_dist
    site = yaml.safe_load(open(generate(PARAMS, FLEET, str(tmp_path))["site_map"]))
    nodes = site["nodes"]
    rocks = [s["xyz"][:2] for s in site["ore_samples"]]
    ends = [nodes[n]["xyz"][:2] for n in ("ramp_exit", "handoff_point")]
    for i, rock in enumerate(rocks, 1):
        for k in range(1, len(rocks) + 1):
            if k == i:
                continue
            stand = nodes[f"sample_site_{k}"]["xyz"][:2]
            for end in ends:
                assert _seg_dist(rock, stand, end) >= SiteLayout.SAMPLE_CLEAR - 0.01


def pytest_approx(v, rel=1e-6):
    import pytest
    return pytest.approx(v, rel=rel)
