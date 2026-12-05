import os
import xml.etree.ElementTree as ET

import yaml

from robomining_world.generate import generate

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
        assert robot["name"] in models
    assert {"open_pit_terrain", "primary_crusher", "heap_leach_pad", "conveyor"} <= models
    assert os.path.getsize(r["mesh"]) > 0

    site = yaml.safe_load(open(r["site_map"]))
    for n in ["ramp_top", "ramp_bottom", "handoff_point", "haul_load_point", "rom_dump", "crusher_feed"]:
        assert n in site["nodes"]
    bridges = yaml.safe_load(open(r["bridge"]))
    topics = {b["ros_topic_name"] for b in bridges}
    for robot in fleet:
        assert f"/{robot['name']}/cmd_vel" in topics and f"/{robot['name']}/odom" in topics
    assert "/clock" in topics


def test_spawn_poses_on_named_nodes(tmp_path):
    r = generate(PARAMS, FLEET, str(tmp_path))
    robots = {x["name"]: x for x in yaml.safe_load(open(r["fleet"]))["robots"]}
    assert robots["g1_01"]["pose"][2] < -19.0      # spawned on the pit floor
    assert robots["a2_patrol"]["pose"][2] > 0.0    # spawned on the surface
