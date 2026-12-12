"""Tests for the numpy policy runner (unitree_locomotion.policy)."""
import glob
import json
import math
import os

import numpy as np
import pytest

from unitree_locomotion.policy import OBS_TERMS, Policy, quat_rotate_inverse

POLICIES = os.path.join(os.path.dirname(__file__), "..", "policies")


def make_policy(tmp_path, joints, action_joints, hidden=(8, 4), seed=0):
    rng = np.random.default_rng(seed)
    n, a = len(joints), len(action_joints)
    sizes = [12 + 2 * n + a, *hidden, a]
    io = {"robot": "go2", "joint_names": joints, "action_joint_names": action_joints,
          "action_scale": 0.25, "default_joint_pos": list(np.linspace(-1, 1, n)),
          "stiffness": [25.0] * n, "damping": [0.5] * n, "obs_terms": OBS_TERMS,
          "obs_dims": [[3], [3], [3], [3], [n], [n], [a]], "policy_dt": 0.02}
    arrays = {}
    for i in range(len(sizes) - 1):
        arrays[f"w{i}"] = rng.normal(size=(sizes[i + 1], sizes[i])).astype(np.float32)
        arrays[f"b{i}"] = rng.normal(size=sizes[i + 1]).astype(np.float32)
    path = tmp_path / "p.npz"
    np.savez(path, io=json.dumps(io), **arrays)
    return Policy(str(path)), arrays


def reference_mlp(arrays, x):
    n = len(arrays) // 2
    for i in range(n):
        x = arrays[f"w{i}"].astype(np.float64) @ x + arrays[f"b{i}"]
        if i < n - 1:
            x = np.where(x > 0, x, np.exp(x) - 1)
    return x


def test_quat_rotate_inverse():
    yaw90 = (0.0, 0.0, math.sin(math.pi / 4), math.cos(math.pi / 4))
    np.testing.assert_allclose(quat_rotate_inverse(yaw90, (1, 0, 0)), (0, -1, 0), atol=1e-12)
    roll = 0.3
    q = (math.sin(roll / 2), 0.0, 0.0, math.cos(roll / 2))
    np.testing.assert_allclose(quat_rotate_inverse(q, (0, 0, -1)), (0, -math.sin(roll), -math.cos(roll)),
                               atol=1e-12)


def test_observation_layout_and_targets(tmp_path):
    joints = ["a", "b", "c", "d"]
    pol, arrays = make_policy(tmp_path, joints, ["b", "d"])
    q, dq = np.array([0.1, 0.2, 0.3, 0.4]), np.array([1.0, 2.0, 3.0, 4.0])
    obs = pol.observation((1, 2, 3), (4, 5, 6), (0, 0, 0, 1), (7, 8, 9), q, dq)
    np.testing.assert_allclose(obs[:12], [1, 2, 3, 4, 5, 6, 0, 0, -1, 7, 8, 9])
    np.testing.assert_allclose(obs[12:16], q - pol.default)
    np.testing.assert_allclose(obs[16:20], dq)
    np.testing.assert_allclose(obs[20:], 0.0)  # no previous action yet
    target = pol.step((1, 2, 3), (4, 5, 6), (0, 0, 0, 1), (7, 8, 9), q, dq)
    action = reference_mlp(arrays, obs)
    np.testing.assert_allclose(pol.last_action, action)
    expected = pol.default.copy()
    expected[[1, 3]] += 0.25 * action
    np.testing.assert_allclose(target, expected)
    # the next observation carries the action just taken
    obs2 = pol.observation((0, 0, 0), (0, 0, 0), (0, 0, 0, 1), (0, 0, 0), q, dq)
    np.testing.assert_allclose(obs2[20:], action)


def test_command_clipping(tmp_path):
    pol, _ = make_policy(tmp_path, ["a"], ["a"])
    np.testing.assert_allclose(pol.clip_command(3.0, -2.0, 0.5), (1.0, -0.6, 0.5))


@pytest.mark.parametrize("path", sorted(glob.glob(os.path.join(POLICIES, "*.npz"))))
def test_trained_policies_stand(path):
    """An exported policy at rest in its default pose asks for moderate joint torques.

    Checked as torque (kp x target offset), not angle: the G1's ankles are soft (kp 30), so its
    policy uses offsets of ~1 rad as torque. Feeding a frozen state for many steps is not a
    closed loop (the joints never respond), so only the first step is bounded; standing and
    walking themselves are checked in Isaac (isaac/eval_policy.py) and Gazebo.
    """
    pol = Policy(path)
    n = len(pol.joint_names)
    kp = np.array(pol.io["stiffness"])
    target = pol.step(np.zeros(3), np.zeros(3), (0, 0, 0, 1), np.zeros(3), pol.default, np.zeros(n))
    assert np.max(kp * np.abs(target - pol.default)) < 60.0
    for _ in range(50):
        target = pol.step(np.zeros(3), np.zeros(3), (0, 0, 0, 1), np.zeros(3), pol.default, np.zeros(n))
    assert np.all(np.isfinite(target))
