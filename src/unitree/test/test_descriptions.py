"""Consistency of the ROS 2 wrappers with the imported upstream Unitree models.

Runs without ROS. Skips a robot whose upstream model has not been imported yet
(python3 src/unitree/import_unitree_assets.py).
"""
import os
import re
import sys
import xml.etree.ElementTree as ET

import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from joint_inertia import joint_inertias, max_stable_kd  # noqa: E402

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROBOTS = [("go2_description", "go2", "go2"), ("a2_description", "a2", "a2"),
          ("g1_description", "g1", "g1_29dof")]


def load(pkg, robot, stem):
    d = os.path.join(HERE, pkg)
    upstream = os.path.join(d, "urdf", f"{stem}_upstream.urdf")
    if not os.path.isfile(upstream):
        pytest.skip(f"{pkg}: upstream model not imported")
    root = ET.parse(upstream).getroot()
    joints = {j.get("name"): j.find("limit") for j in root.findall("joint") if j.get("type") == "revolute"}
    control = ET.parse(os.path.join(d, "urdf", f"{robot}.ros2_control.xacro")).getroot()
    with open(os.path.join(d, "config", f"{robot}_controllers.yaml")) as f:
        ctrl = yaml.safe_load(f)
    with open(os.path.join(d, "config", f"{robot}_stand_pose.yaml")) as f:
        stand = yaml.safe_load(f)
    return d, root, joints, control, ctrl, stand


@pytest.mark.parametrize("pkg,robot,stem", ROBOTS)
def test_ros2_control_covers_every_joint_with_upstream_limits(pkg, robot, stem):
    _, _, joints, control, _, _ = load(pkg, robot, stem)
    hw = {j.get("name"): j for j in control.iter("joint")}
    assert set(hw) == set(joints)
    for name, j in hw.items():
        (cmd,) = j.findall("command_interface")
        assert cmd.get("name") == "effort"
        params = {p.get("name"): float(p.text) for p in cmd.findall("param")}
        effort = float(joints[name].get("effort"))
        assert params == {"min": -effort, "max": effort}
        assert {s.get("name") for s in j.findall("state_interface")} == {"position", "velocity", "effort"}


@pytest.mark.parametrize("pkg,robot,stem", ROBOTS)
def test_controllers_and_stand_pose_match_joints(pkg, robot, stem):
    _, _, joints, _, ctrl, stand = load(pkg, robot, stem)
    jtc = ctrl["/**/joint_trajectory_controller"]["ros__parameters"]
    eff = ctrl["/**/joint_effort_controller"]["ros__parameters"]
    assert set(jtc["joints"]) == set(joints) == set(eff["joints"]) == set(jtc["gains"])
    assert jtc["command_interfaces"] == ["effort"]
    assert set(stand["joints"]) == set(joints)
    for name, q in stand["joints"].items():
        lim = joints[name]
        assert float(lim.get("lower")) <= q <= float(lim.get("upper")), name
    assert 0.2 < stand["base_height"] < 1.0


@pytest.mark.parametrize("pkg,robot,stem", ROBOTS)
def test_imported_meshes_use_package_uris_and_exist(pkg, robot, stem):
    d, root, _, _, _, _ = load(pkg, robot, stem)
    assert not root.findall("gazebo") and not root.findall("transmission")
    for mesh in root.iter("mesh"):
        m = re.fullmatch(rf"package://{pkg}/meshes/([^/]+)", mesh.get("filename"))
        assert m, mesh.get("filename")
        assert os.path.isfile(os.path.join(d, "meshes", m.group(1)))


@pytest.mark.parametrize("pkg,robot,stem", ROBOTS)
def test_pd_gains_are_stable_at_the_control_rate(pkg, robot, stem):
    """Discrete PD in torque at the controller_manager rate goes unstable when
    kd*dt/I >= 2 (I = everything beyond the joint, about its axis). The G1 ankle-roll
    joints oscillated against their limits at kd=2 (I is only ~4e-4 kg m^2)."""
    d, _, _, _, ctrl, stand = load(pkg, robot, stem)
    inertia = joint_inertias(os.path.join(d, "urdf", f"{stem}_upstream.urdf"), stand["joints"])
    files = [(ctrl, None)]
    policy_yaml = os.path.join(d, "config", f"{robot}_policy_controllers.yaml")
    if os.path.isfile(policy_yaml):
        # gains an RL policy was trained with (isaac/export_policy.py); the mine runs them
        # with 2 ms physics steps, so the PD loop runs at 500 Hz
        with open(policy_yaml) as f:
            files.append((yaml.safe_load(f), 0.002))
    for c, step in files:
        dt = step or 1.0 / c["/**/controller_manager"]["ros__parameters"]["update_rate"]
        gains = c["/**/joint_trajectory_controller"]["ros__parameters"]["gains"]
        for j, g in gains.items():
            assert isinstance(g["p"], float) and isinstance(g["d"], float), f"{j}: gains must be floats"
            assert g["d"] <= max_stable_kd(inertia[j], dt), \
                f"{j}: kd {g['d']} > {max_stable_kd(inertia[j], dt):.3f}"
            assert g["p"] * dt ** 2 / inertia[j] < 1.0, f"{j}: kp {g['p']} too stiff for I={inertia[j]:.2e}"
