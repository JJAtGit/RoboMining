"""Offline tests of the walking controllers (no ROS, no simulator).

Skips a robot whose upstream model has not been imported
(python3 src/unitree/import_unitree_assets.py).
"""
import math
import os
import sys

import numpy as np
import pytest
import yaml

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from unitree_locomotion.biped import LEFT, RIGHT, BipedWalker, ZmpPreview  # noqa: E402
from unitree_locomotion.kinematics import Limb, Model  # noqa: E402
from unitree_locomotion.quadruped import LEGS, TROT_OFFSET, TrotGait, TrotParams  # noqa: E402

UNITREE = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ROBOTS = {"go2": ("go2", "base"), "a2": ("a2", "base_link"), "g1": ("g1_29dof", "pelvis")}
DT = 0.005


def load(robot):
    stem, base = ROBOTS[robot]
    d = os.path.join(UNITREE, f"{robot}_description")
    urdf = os.path.join(d, "urdf", f"{stem}_upstream.urdf")
    if not os.path.isfile(urdf):
        pytest.skip(f"{robot}: upstream model not imported")
    with open(os.path.join(d, "config", f"{robot}_stand_pose.yaml")) as f:
        stand = yaml.safe_load(f)["joints"]
    return Model(urdf), base, stand


def kp_of(robot):
    with open(os.path.join(UNITREE, f"{robot}_description", "config", f"{robot}_controllers.yaml")) as f:
        cfg = yaml.safe_load(f)
    return {j: g["p"] for j, g in cfg["/**/joint_trajectory_controller"]["ros__parameters"]["gains"].items()}


@pytest.mark.parametrize("robot,tip", [("go2", "FL_foot"), ("a2", "RR_foot"), ("g1", "left_ankle_roll_link")])
def test_ik_recovers_a_reachable_pose(robot, tip):
    model, base, stand = load(robot)
    leg = Limb(model, base, tip)
    q_true = np.array([stand.get(n, 0.0) for n in leg.names]) + 0.1
    r, p, _, _ = leg.fk(q_true)
    q0 = np.array([stand.get(n, 0.0) for n in leg.names])
    q, err = leg.ik(q0, p, r if len(leg.names) == 6 else None, iters=50)
    assert err < 1e-4
    r2, p2, _, _ = leg.fk(q)
    assert np.linalg.norm(p2 - p) < 1e-4


@pytest.mark.parametrize("robot", ["go2", "a2"])
def test_trot_moves_feet_against_the_command_and_stops_home(robot):
    model, base, stand = load(robot)
    gait = TrotGait(model, base, stand, TrotParams())
    names = None
    prev, worst = None, 0.0
    swing_seen = {leg: False for leg in LEGS}
    for i in range(1200):  # 6 s: 4 s at 0.4 m/s, then stop
        cmd = (0.4, 0.0, 0.0) if i < 800 else (0.0, 0.0, 0.0)
        q = gait.update(DT, cmd)
        names = names or list(q)
        a = np.array([q[n] for n in names])
        if prev is not None:
            worst = max(worst, float(np.abs(a - prev).max()))
        prev = a
        if i < 800:
            for leg in LEGS:
                swing_seen[leg] |= gait.in_swing(leg)
            # diagonal pairs share a phase
            assert gait.in_swing("FL") == gait.in_swing("RR")
            assert gait.in_swing("FR") == gait.in_swing("RL")
            for leg in LEGS:
                if not gait.in_swing(leg) and i > 200:
                    assert gait.foot_velocity(gait.foot[leg], gait.cmd)[0] > 0.3
    assert all(swing_seen.values())
    assert worst < 0.06, f"joint set-point jumped {worst:.3f} rad in one {DT} s tick"
    assert not gait.trotting
    for leg in LEGS:
        assert np.linalg.norm(gait.foot[leg] - gait.nominal[leg]) < 0.01


def test_zmp_preview_tracks_a_step():
    dt, n = 0.005, 240
    pc = ZmpPreview(dt, 0.65, n)
    ref = np.array([0.0 if k * dt < 1.0 else 0.1 for k in range(1000 + n + 2)])
    x, e = np.zeros(3), 0.0
    for k in range(1000):
        x, e = pc.step(x, e, ref[k:k + n + 1])
        if 0.2 < k * dt < 0.8:
            assert x[0] > -0.03                    # anticipates, but stays near
    assert abs(x[0] - 0.1) < 1e-3 and abs(pc.c @ x - 0.1) < 1e-3


def test_biped_walks_forward_on_its_zmp_plan_and_squares_up():
    model, base, stand = load("g1")
    w = BipedWalker(model, base, stand)
    w.kp = kp_of("g1")
    worst = 0.0
    for i in range(2400):  # 12 s: 8 s at 0.2 m/s, then stop
        q = w.update(DT, (0.2, 0.0, 0.0) if i < 1600 else (0.0, 0.0, 0.0))
        zmp = np.array([w.preview.c @ w.state[0], w.preview.c @ w.state[1]])
        worst = max(worst, float(np.abs(zmp - w.zmp_refs(w.t, 1)[0]).max()))
        assert all(math.isfinite(v) for v in q.values())
    assert worst < 0.01, f"cart-table ZMP left its reference by {worst:.3f} m"
    # about 0.2 m/s once the first steps are out of the preview window
    mid = (w.feet[LEFT][0] + w.feet[RIGHT][0]) / 2
    assert 0.9 < mid < 1.6
    assert w.plan[0].kind == "stand"
    assert w.squared(w.feet)
    # the feet never cross
    assert w.feet[LEFT][1] - w.feet[RIGHT][1] > w.p.min_width - 1e-6


def test_biped_turns_in_place():
    model, base, stand = load("g1")
    w = BipedWalker(model, base, stand)
    for i in range(1600):
        w.update(DT, (0.0, 0.0, 0.4))
    yaw = (w.feet[LEFT][2] + w.feet[RIGHT][2]) / 2
    assert 0.8 < yaw < 2.6
    mid = (w.feet[LEFT][:2] + w.feet[RIGHT][:2]) / 2
    assert np.linalg.norm(mid) < 0.15


def test_trot_offsets_are_a_trot():
    assert TROT_OFFSET["FL"] == TROT_OFFSET["RR"] != TROT_OFFSET["FR"] == TROT_OFFSET["RL"]
