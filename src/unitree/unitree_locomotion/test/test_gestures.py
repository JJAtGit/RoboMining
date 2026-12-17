"""Tests for the scripted arm gestures and the policy's arm override."""
import os

import numpy as np
import pytest

from unitree_locomotion import gestures
from unitree_locomotion.gestures import BLEND, GESTURES, POSES, REST, parse
from unitree_locomotion.policy import Policy

G1 = os.path.join(os.path.dirname(__file__), "..", "policies", "g1.npz")


def test_rest_is_the_policy_default_arm_pose():
    pol = Policy(G1)
    for j, v in REST.items():
        assert pol.default[pol.joint_names.index(j)] == pytest.approx(v, abs=1e-6)


def test_poses_cover_both_arms_and_stay_in_joint_limits():
    limits = {"shoulder_pitch": (-3.08, 2.67), "shoulder_roll": (-1.58, 2.25), "shoulder_yaw": (-2.6, 2.6),
              "elbow": (-1.04, 2.09), "wrist_roll": (-1.97, 1.97), "wrist_pitch": (-1.61, 1.61),
              "wrist_yaw": (-1.61, 1.61)}
    for name, pose in POSES.items():
        assert set(pose) == set(REST), name
        for j, v in pose.items():
            part = j.split("_", 1)[1].rsplit("_joint", 1)[0]
            lo, hi = limits[part]
            if j.startswith("right") and part == "shoulder_roll":
                lo, hi = -hi, -lo  # mirrored limits
            assert lo < v < hi, (name, j, v)


def test_collect_reaches_then_hands_back():
    g = parse("collect_sample:6", 10.0, None)
    assert g.name == "collect_sample" and g.duration == 6.0
    pose, w = g.at(10.0)
    assert w == 0.0  # fades in from the policy
    pose, w = g.at(10.0 + 0.2 * 6)
    assert w == 1.0
    assert pose["left_shoulder_pitch_joint"] == pytest.approx(POSES["reach"]["left_shoulder_pitch_joint"])
    # the policy balances with its arms: they go back to it, nothing is carried in front
    assert g.at(16.0 + BLEND / 2)[1] == pytest.approx(0.5)
    assert g.finished(16.0 + BLEND)


def test_place_lifts_through_carry_and_hands_back():
    collect = parse("collect_sample:6", 0.0, None)
    place = parse("place_sample:3", 20.0, collect)
    assert place.held_from is None  # the collect gesture holds nothing
    assert place.at(20.0)[1] == 0.0  # fades in from the policy
    pose, w = place.at(20.0 + 0.25 * 3)
    assert w == 1.0 and pose == pytest.approx(POSES["carry"])
    assert place.at(23.0 + BLEND / 2)[1] == pytest.approx(0.5)
    assert place.finished(23.0 + BLEND)


def test_parse_ignores_other_actions_and_clears():
    cur = parse("collect_sample:6", 0.0, None)
    assert parse("inspect:3", 1.0, cur) is cur
    assert parse("stop", 1.0, cur) is None
    assert parse("collect_sample:oops", 1.0, None).duration == 4.0


def test_override_sets_arm_targets_and_hides_them_from_the_policy():
    args = ((0, 0, 0), (0, 0, 0), (0, 0, 0, 1), np.zeros(3))
    warm = Policy(G1)
    q = warm.default.copy()
    dq = np.zeros(len(q))
    warm.step(*args, q, dq)  # some history: last action and last targets
    arms = [warm.joint_names.index(j) for j in POSES["reach"]]

    # without a gesture, arms reading exactly where the policy put them
    free = Policy(G1)
    free.last_action, free.last_target = warm.last_action.copy(), warm.last_target.copy()
    q_free = q.copy()
    q_free[arms] = warm.last_target[arms]
    t_free = free.step(*args, q_free, dq)

    # with the gesture at full weight the arms really are in the reach pose
    gest = Policy(G1)
    gest.last_action, gest.last_target = warm.last_action.copy(), warm.last_target.copy()
    q_gest = q.copy()
    q_gest[arms] = list(POSES["reach"].values())
    t = gest.step(*args, q_gest, dq, POSES["reach"], 1.0)

    for j, v in POSES["reach"].items():
        assert t[gest.joint_names.index(j)] == pytest.approx(v)
    others = [i for i in range(len(q)) if i not in arms]
    assert np.allclose(t[others], t_free[others])  # legs and waist: as if no gesture
