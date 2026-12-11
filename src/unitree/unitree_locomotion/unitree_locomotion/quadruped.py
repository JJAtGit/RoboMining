"""Trot gait for the Unitree Go2 and A2: diagonal leg pairs swing together, stance feet
push the body at the commanded velocity, swing feet land at a Raibert foot placement, and
the IMU levels the body. Outputs joint position targets for a PD joint controller."""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .kinematics import Limb, Model

LEGS = ("FL", "FR", "RL", "RR")
TROT_OFFSET = {"FL": 0.0, "RR": 0.0, "FR": 0.5, "RL": 0.5}


@dataclass
class TrotParams:
    period: float = 0.36           # s, one full gait cycle
    duty: float = 0.6              # stance fraction (> 0.5: brief four-foot support)
    swing_height: float = 0.07     # m
    raibert_gain: float = 0.15     # s, touchdown shift per (v_est - v_cmd)
    speed_gain: float = 1.5        # 1/s, integral on (v_cmd - v_est): makes up for foot slip
    level_gain: float = 1.0        # integral leveling gain
    level_rate: float = 2.0        # 1/s
    max_vx: float = 0.8
    max_vy: float = 0.4
    max_wz: float = 1.2
    accel: float = 1.0             # m/s^2 command slew limit
    stop_delay: float = 0.5        # s at zero command before the trot stops


class TrotGait:
    def __init__(self, model: Model, base: str, stand: dict, params: TrotParams | None = None):
        self.p = params or TrotParams()
        self.legs = {leg: Limb(model, base, f"{leg}_foot") for leg in LEGS}
        self.q = {leg: np.array([stand.get(n, 0.0) for n in limb.names]) for leg, limb in self.legs.items()}
        self.nominal = {leg: limb.fk(self.q[leg])[1] for leg, limb in self.legs.items()}
        self.height = -float(np.mean([p[2] for p in self.nominal.values()]))
        # centre the footprint under the centre of mass: diagonal support lines then pass
        # through it, so the trot does not pitch the body
        com = model.com(stand, base)
        shift = com[0] - float(np.mean([p[0] for p in self.nominal.values()]))
        for leg in LEGS:  # level stance: every foot at the mean height
            self.nominal[leg][0] += shift
            self.nominal[leg][2] = -self.height
        self.foot = {leg: self.nominal[leg].copy() for leg in LEGS}
        self.liftoff = {leg: self.nominal[leg].copy() for leg in LEGS}
        self.t = 0.0                 # gait clock (s), advances only while trotting
        self.trotting = False
        self.idle = 0.0
        self.cmd = np.zeros(3)       # slewed (vx, vy, wz)
        self.tilt = np.zeros(2)      # integrated (roll, pitch) correction
        self.boost = np.zeros(2)     # integrated speed correction (vx, vy)

    # --- gait phase -----------------------------------------------------------------
    def phase(self, leg: str) -> float:
        return (self.t / self.p.period + TROT_OFFSET[leg]) % 1.0

    def in_swing(self, leg: str) -> bool:
        return self.trotting and self.phase(leg) >= self.p.duty

    def foot_velocity(self, pos: np.ndarray, cmd: np.ndarray) -> np.ndarray:
        """Velocity of the ground under a body-frame point when the body moves at cmd."""
        return np.array([cmd[0] - cmd[2] * pos[1], cmd[1] + cmd[2] * pos[0], 0.0])

    # --- main update -------------------------------------------------------------------
    def update(self, dt: float, cmd, rpy=(0.0, 0.0, 0.0), v_est=None) -> dict:
        """Advance dt seconds. cmd = (vx, vy, wz) in the body frame; rpy from the IMU;
        v_est = estimated body (vx, vy) or None. Returns {joint: target angle}."""
        p = self.p
        target = np.clip(np.asarray(cmd, float), [-p.max_vx, -p.max_vy, -p.max_wz],
                         [p.max_vx, p.max_vy, p.max_wz])
        step = np.array([p.accel, p.accel, 3 * p.accel]) * dt
        self.cmd += np.clip(target - self.cmd, -step, step)
        moving = np.linalg.norm(target) > 1e-3 or np.linalg.norm(self.cmd) > 1e-3

        if moving:
            self.idle = 0.0
            self.trotting = True
        else:
            self.idle += dt
        prev = {leg: self.in_swing(leg) for leg in LEGS}
        if self.trotting:
            self.t += dt
        # stop at the end of a half cycle once every foot is home
        if self.trotting and self.idle > p.stop_delay:
            landed = any(prev[leg] and not self.in_swing(leg) for leg in LEGS)
            home = all(np.linalg.norm(self.foot[l][:2] - self.nominal[l][:2]) < 0.01 for l in LEGS)
            if landed and home:
                self.trotting = False

        if self.trotting and v_est is not None:
            self.boost += p.speed_gain * dt * (self.cmd[:2] - np.asarray(v_est[:2]))
            self.boost = np.clip(self.boost, -0.3, 0.3)
        elif not self.trotting:
            self.boost[:] = 0.0
        stride = self.cmd.copy()
        stride[:2] += self.boost

        t_stance = p.period * p.duty
        t_swing = p.period - t_stance
        for leg in LEGS:
            swing = self.in_swing(leg)
            if swing and not prev[leg]:
                self.liftoff[leg] = self.foot[leg].copy()
            if not swing:
                self.foot[leg][:2] -= self.foot_velocity(self.foot[leg], stride)[:2] * dt
                self.foot[leg][2] = -self.height
            else:
                s = min(1.0, (self.phase(leg) - p.duty) / (1 - p.duty))
                nom = self.nominal[leg]
                td = nom + self.foot_velocity(nom, stride) * (t_stance / 2 + t_swing * (1 - s))
                if v_est is not None:
                    td[:2] += p.raibert_gain * (np.asarray(v_est[:2]) - self.cmd[:2])
                lo = self.liftoff[leg]
                blend = s * s * (3 - 2 * s)
                self.foot[leg][:2] = lo[:2] + (td[:2] - lo[:2]) * blend
                self.foot[leg][2] = -self.height + p.swing_height * 0.5 * (1 - math.cos(2 * math.pi * s))

        # body leveling: integrate tilt, lengthen the low side
        self.tilt += p.level_rate * p.level_gain * dt * np.asarray(rpy[:2], float)
        self.tilt = np.clip(self.tilt, -0.3, 0.3)
        out = {}
        for leg, limb in self.legs.items():
            f = self.foot[leg].copy()
            f[2] += self.tilt[0] * f[1] - self.tilt[1] * f[0]
            q, _ = limb.ik(self.q[leg], f, iters=8)
            self.q[leg] = q
            out.update(zip(limb.names, q))
        return out
