"""Run an Isaac Lab locomotion policy (exported by isaac/export_policy.py) with numpy.

The observation is rebuilt exactly as Isaac Lab's ``core/velocity`` task builds it
(policy group, no scaling, no height scan):

    base_lin_vel (3, body frame)   base_ang_vel (3, body frame)   projected_gravity (3)
    velocity_commands (vx, vy, wz) joint_pos - default (N)        joint_vel (N)
    last action (A)

and the action becomes joint position targets ``default + scale * action`` for the
policy's joints; every other joint is held at its default.
"""
from __future__ import annotations

import json

import numpy as np

# command ranges the policies were trained on (isaac/robomining_rl/env_cfg.py)
COMMAND_LIMITS = {
    "go2": ((-1.0, 1.0), (-0.6, 0.6), (-1.0, 1.0)),
    "a2": ((-1.0, 1.0), (-0.6, 0.6), (-1.0, 1.0)),
    "g1": ((-0.5, 1.0), (-0.3, 0.3), (-1.0, 1.0)),
}
OBS_TERMS = ["base_lin_vel", "base_ang_vel", "projected_gravity", "velocity_commands",
             "joint_pos", "joint_vel", "actions"]


def quat_rotate_inverse(q_xyzw, v):
    """Rotate world vector ``v`` into the body frame of orientation ``q`` (x, y, z, w)."""
    x, y, z, w = q_xyzw
    qv = np.array([x, y, z])
    v = np.asarray(v, dtype=float)
    return v * (2 * w * w - 1) - np.cross(qv, v) * 2 * w + qv * (2 * qv @ v)


class Policy:
    def __init__(self, path: str):
        data = np.load(path)
        self.io = json.loads(str(data["io"]))
        if self.io["obs_terms"] != OBS_TERMS:
            raise ValueError(f"unexpected observation terms {self.io['obs_terms']}")
        n = sum(1 for k in data.files if k.startswith("w"))
        self.layers = [(data[f"w{i}"].astype(np.float64), data[f"b{i}"].astype(np.float64)) for i in range(n)]
        self.robot = self.io["robot"]
        self.joint_names: list[str] = self.io["joint_names"]
        self.action_names: list[str] = self.io["action_joint_names"]
        self.default = np.array(self.io["default_joint_pos"])
        self.scale = self.io["action_scale"]
        self.dt = self.io["policy_dt"]
        self.action_idx = np.array([self.joint_names.index(j) for j in self.action_names])
        self.limits = np.array(COMMAND_LIMITS[self.robot])
        self.last_action = np.zeros(len(self.action_names))
        self.last_target = self.default.copy()   # policy's own targets (before any override)

    def reset(self):
        self.last_action[:] = 0.0
        self.last_target = self.default.copy()

    def clip_command(self, vx, vy, wz):
        c = np.array([vx, vy, wz], dtype=float)
        return np.clip(c, self.limits[:, 0], self.limits[:, 1])

    def observation(self, lin_vel_b, ang_vel_b, quat_xyzw, command, q, dq):
        gravity_b = quat_rotate_inverse(quat_xyzw, (0.0, 0.0, -1.0))
        return np.concatenate([lin_vel_b, ang_vel_b, gravity_b, command,
                               np.asarray(q) - self.default, dq, self.last_action])

    def forward(self, obs):
        x = obs
        for i, (w, b) in enumerate(self.layers):
            x = w @ x + b
            if i < len(self.layers) - 1:
                x = np.where(x > 0, x, np.expm1(x))  # ELU
        return x

    def step(self, lin_vel_b, ang_vel_b, quat_xyzw, command, q, dq, override=None, weight=0.0):
        """One policy step; returns joint position targets in ``joint_names`` order.

        ``override`` ({joint: target}) with ``weight`` 0..1 blends those joints' targets
        towards scripted values (arm gestures). The policy keeps seeing those joints where
        its own targets would have put them, so the scripted arms do not push its
        observation outside what it was trained on; it balances against their effect on the
        body like any other disturbance.
        """
        q = np.array(q, dtype=float)
        dq = np.array(dq, dtype=float)
        idx = None
        if override and weight > 0.0:
            idx = np.array([self.joint_names.index(j) for j in override])
            vals = np.array(list(override.values()), dtype=float)
            q[idx] += weight * (self.last_target[idx] - q[idx])
            dq[idx] *= 1.0 - weight
        action = self.forward(self.observation(lin_vel_b, ang_vel_b, quat_xyzw, command, q, dq))
        self.last_action = action
        target = self.default.copy()
        target[self.action_idx] += self.scale * action
        self.last_target = target.copy()
        if idx is not None:
            target[idx] += weight * (vals - target[idx])
        return target
