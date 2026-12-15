"""The URDFs and controller configs that come from the user's artifacts, as adapted for the
mine: they parse, and every controller joint exists with the interfaces it needs."""
import os
import xml.etree.ElementTree as ET

import pytest
import xacro
import yaml

MACHINES = os.path.join(os.path.dirname(__file__), "..", "..")


def _paths(rtype):
    pkg = os.path.join(MACHINES, f"mining_{rtype}_description")
    return (os.path.join(pkg, "urdf", f"mining_{rtype}.urdf.xacro"),
            os.path.join(pkg, "config", f"{rtype}_controllers.yaml"))


def _urdf(rtype, ns="m_01", **extra):
    urdf, ctrl = _paths(rtype)
    return ET.fromstring(xacro.process_file(urdf, mappings={
        "robot_ns": ns, "controllers_yaml": ctrl, **extra}).toxml())


def _controllers(rtype):
    with open(_paths(rtype)[1]) as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("rtype", ["excavator", "hauler"])
def test_controller_config_is_one_map_per_node(rtype):
    """The artifacts repeated the top-level '/**' key, and YAML keeps only the last of
    repeated keys: every node needs its own key."""
    with open(_paths(rtype)[1]) as f:
        keys = [ln.split(":")[0] for ln in f if ln and not ln[0].isspace() and not ln.startswith("#")
                and ln.strip()]
    assert len(keys) == len(set(keys))
    cfg = _controllers(rtype)
    cm = cfg["/**/controller_manager"]["ros__parameters"]
    assert cm["use_sim_time"] is True
    for name, spec in cm.items():
        if isinstance(spec, dict) and "type" in spec and name != "joint_state_broadcaster":
            assert f"/**/{name}" in cfg, name


@pytest.mark.parametrize("rtype", ["excavator", "hauler"])
def test_controller_joints_exist_with_their_interfaces(rtype):
    root = _urdf(rtype)
    rc = {j.get("name"): j for j in root.find("ros2_control").findall("joint")}
    assert root.find("ros2_control/hardware/plugin").text == "gz_ros2_control/GazeboSimSystem"
    cfg = _controllers(rtype)
    for key, node in cfg.items():
        p = node["ros__parameters"]
        joints = p.get("joints", []) + p.get("left_wheel_names", []) + p.get("right_wheel_names", [])
        for j in joints:
            assert j in rc, (key, j)
            cmds = {c.get("name") for c in rc[j].findall("command_interface")}
            if "Velocity" in str(cfg["/**/controller_manager"]["ros__parameters"].get(key.split("/")[-1], {})) \
                    or "left_wheel_names" in p:
                assert "velocity" in cmds, j
            elif p.get("command_interfaces", ["position"]) == ["position"] and "wheel" not in key:
                assert "position" in cmds, j


@pytest.mark.parametrize("rtype", ["excavator", "hauler"])
def test_namespaced_topics_and_payload_args(rtype):
    root = _urdf(rtype, ns="m_07", lidar_h="256", lidar_v="16", lidar_range="60.0")
    sensor = root.find(".//sensor[@type='gpu_lidar']")
    assert sensor.find("topic").text == "/m_07/lidar"
    assert sensor.find("lidar/scan/horizontal/samples").text == "256"
    assert sensor.find("lidar/scan/vertical/samples").text == "16"
    assert sensor.find("lidar/range/max").text == "60.0"
    plugins = {p.get("name"): p for p in root.iter("plugin")}
    odom = plugins["gz::sim::systems::OdometryPublisher"]
    assert odom.find("odom_topic").text == "/m_07/odom"
    assert odom.find("odom_frame").text == "world"
    assert plugins["gz_ros2_control::GazeboSimROS2ControlPlugin"].find("ros/namespace").text == "m_07"


def test_wheel_friction_is_given_to_gazebo():
    """URDF collisions ignore <surface>; friction has to go through <gazebo reference>.
    The excavator's tracks grip along their length (mu2) and skid sideways (mu1, along the
    axle via fdir1) so it can turn on the spot."""
    root = _urdf("excavator")
    refs = {g.get("reference"): g for g in root.findall("gazebo") if g.get("reference")}
    for w in ("front_left", "front_right", "rear_left", "rear_right"):
        g = refs[f"{w}_wheel"]
        assert float(g.find("mu1").text) < float(g.find("mu2").text)
        assert g.find("fdir1").text.split() == ["0", "0", "1"]
    assert not list(root.iter("surface"))
    root = _urdf("hauler")
    refs = {g.get("reference") for g in root.findall("gazebo") if g.get("reference")}
    assert {"front_left_wheel", "rear_right_wheel"} <= refs


def test_hauler_holds_its_ore_load_until_told():
    root = _urdf("hauler", ns="hauler_03")
    dj = next(p for p in root.iter("plugin") if p.get("name") == "gz::sim::systems::DetachableJoint")
    assert dj.find("parent_link").text == "dump_bed"
    assert dj.find("child_model").text == "hauler_03_ore"
    assert dj.find("child_link").text == "ore"
    assert dj.find("detach_topic").text == "/hauler_03/ore/detach"


def test_excavator_arm_starts_raised():
    """All-zero arm angles bury the bucket in the ground; the arm starts in its carry pose."""
    from mining_machines.kinematics import arm_fk
    root = _urdf("excavator")
    init = {j.get("name"): float(j.find("state_interface[@name='position']/param").text)
            for j in root.find("ros2_control").findall("joint")
            if j.find("state_interface[@name='position']/param") is not None}
    pivot, centre = arm_fk(init["boom_joint"], init["stick_joint"], init["bucket_joint"])
    assert pivot[1] > 2.0 and centre[1] > 1.5
