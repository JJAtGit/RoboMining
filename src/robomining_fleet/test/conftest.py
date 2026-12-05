import os
import sys

import pytest
import yaml

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "robomining_world"))
sys.path.insert(0, os.path.join(ROOT, "robomining_fleet"))


@pytest.fixture(scope="session")
def site_map(tmp_path_factory):
    from robomining_world.generate import generate
    out = tmp_path_factory.mktemp("world")
    r = generate(os.path.join(ROOT, "robomining_world", "config", "mine_params.yaml"),
                 os.path.join(ROOT, "robomining_bringup", "config", "fleet.yaml"), str(out))
    with open(r["site_map"]) as f:
        return yaml.safe_load(f)


@pytest.fixture(scope="session")
def mission():
    with open(os.path.join(ROOT, "robomining_bringup", "config", "mission_demo.yaml")) as f:
        return yaml.safe_load(f)
