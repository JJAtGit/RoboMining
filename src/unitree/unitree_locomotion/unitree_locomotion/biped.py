"""Walking for the Unitree G1 humanoid: ZMP preview control (Kajita et al., 2003) on a
linear inverted pendulum, an online footstep planner driven by the velocity command, and
6-DoF leg IK. Outputs joint position targets for a PD joint controller.

Frames: the gait frame is fixed to the ground where the robot started (x forward, z up).
Foot poses are (x, y, yaw) of the ankle-roll link; the sole is `sole_depth` below it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve_discrete_are

from .kinematics import Limb, Model, rpy_matrix

G = 9.81
LEFT, RIGHT = 1, -1
SIDE_NAME = {LEFT: "left", RIGHT: "right"}


@dataclass
class BipedParams:
    step_time: float = 0.45        # s, single support
    double_support: float = 0.15   # s
    step_height: float = 0.06      # m, swing foot clearance
    crouch: float = 0.05           # m, pelvis lowered from the stand pose (keeps knees bent)
    foot_width: float = 0.0        # m, stance width; 0 = the stand pose's
    min_width: float = 0.17        # m, feet never closer than this sideways
    max_stride: float = 0.3        # m, foot travel per step relative to the support foot
    max_vx: float = 0.2            # faster strides trip this open-loop walker
    max_vy: float = 0.0            # side-stepping is not stable yet: disabled
    max_wz: float = 0.4
    accel: float = 0.5             # m/s^2 command slew limit
    zmp_offset_x: float = 0.02     # m, ZMP target ahead of the ankle (sole centre)
    preview_time: float = 1.2      # s
    dt: float = 0.005              # s, internal control step
    balance_gain: float = 0.3      # ankle correction per rad of torso tilt
    balance_damping: float = 0.05  # ankle correction per rad/s of torso tilt rate
    step_gain: float = 0.0         # swing foot shift per m of capture-point error (0 = off)
    heading_gain: float = 0.4      # 1/s, turn-rate correction per rad of heading error
    com_feedback: float = 4.0      # 1/s, pull of the measured CoM on the preview state
    max_step_shift: float = 0.08   # m
    arm_swing: float = 0.25        # rad of shoulder pitch per m of foot travel


class ZmpPreview:
    """Cart-table preview controller for one horizontal axis."""

    def __init__(self, dt: float, zc: float, horizon: int, q_err: float = 1.0, r: float = 1e-6):
        a = np.array([[1, dt, dt * dt / 2], [0, 1, dt], [0, 0, 1]])
        b = np.array([[dt ** 3 / 6], [dt * dt / 2], [dt]])
        c = np.array([[1, 0, -zc / G]])
        at = np.block([[np.eye(1), c @ a], [np.zeros((3, 1)), a]])
        bt = np.vstack([c @ b, b])
        qt = np.zeros((4, 4))
        qt[0, 0] = q_err
        p = solve_discrete_are(at, bt, qt, np.array([[r]]))
        s = (r + bt.T @ p @ bt)[0, 0]
        k = (bt.T @ p @ at) / s
        self.gi, self.gx = k[0, 0], k[0, 1:]
        ac = at - bt @ k
        x = -ac.T @ p @ np.array([[1.0], [0], [0], [0]])
        self.gd = np.zeros(horizon)       # gd[j] weighs the reference j+1 steps ahead
        self.gd[0] = -self.gi
        for j in range(1, horizon):
            self.gd[j] = (bt.T @ x)[0, 0] / s
            x = ac.T @ x
        self.a, self.b, self.c = a, b.ravel(), c.ravel()
        self.horizon = horizon

    def step(self, state: np.ndarray, err_sum: float, zmp_ref: np.ndarray) -> tuple[np.ndarray, float]:
        """One step. state = [pos, vel, acc]; zmp_ref = the next `horizon` references.
        Returns (new state, new integrated ZMP error)."""
        zmp = self.c @ state
        err_sum += zmp - zmp_ref[0]
        u = -self.gi * err_sum - self.gx @ state - self.gd @ zmp_ref[1:self.horizon + 1]
        return self.a @ state + self.b * u, err_sum


@dataclass
class Segment:
    t0: float
    t1: float                      # inf for a standing segment
    kind: str                      # "ds" (double support), "ss" (single support), "stand"
    zmp_a: np.ndarray
    zmp_b: np.ndarray
    swing: int = 0                 # side swinging during "ss"
    swing_from: np.ndarray | None = None
    swing_to: np.ndarray | None = None
    swing_nominal: np.ndarray | None = None   # planned landing before capture-point shifts


def _wrap(a: float) -> float:
    return (a + math.pi) % (2 * math.pi) - math.pi


def _rot2(yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s], [s, c]])


class BipedWalker:
    def __init__(self, model: Model, base: str, stand: dict, params: BipedParams | None = None):
        self.p = p = params or BipedParams()
        self.model, self.base = model, base
        self.stand = dict(stand)
        self.legs = {s: Limb(model, base, f"{SIDE_NAME[s]}_ankle_roll_link") for s in (LEFT, RIGHT)}
        self.q = dict(stand)
        self.qleg = {s: np.array([stand.get(n, 0.0) for n in leg.names]) for s, leg in self.legs.items()}
        # stand pose geometry: ankles relative to the pelvis, sole depth from the foot collisions
        ankle = {s: leg.fk(self.qleg[s])[1] for s, leg in self.legs.items()}
        self.sole_depth = 0.035
        self.pelvis_height = -float(np.mean([a[2] for a in ankle.values()])) + self.sole_depth - p.crouch
        width = p.foot_width or float(ankle[LEFT][1] - ankle[RIGHT][1])
        self.width = max(width, p.min_width)
        com = model.com(stand, base)
        self.com_offset = com.copy()           # CoM relative to the pelvis (updated from IK)
        self.zc = self.pelvis_height + com[2]
        x0 = float(np.mean([a[0] for a in ankle.values()]))
        self.feet = {s: np.array([x0, s * self.width / 2, 0.0]) for s in (LEFT, RIGHT)}
        mid = self.zmp_point(self.feet[LEFT]) / 2 + self.zmp_point(self.feet[RIGHT]) / 2
        self.n = int(round(p.preview_time / p.dt))
        self.preview = ZmpPreview(p.dt, self.zc, self.n)
        self.state = [np.array([mid[0], 0.0, 0.0]), np.array([mid[1], 0.0, 0.0])]
        self.err = [0.0, 0.0]
        self.t = 0.0
        self.acc = 0.0                          # time not yet integrated
        self.cmd = np.zeros(3)
        self.target = np.zeros(3)
        self.plan = [Segment(0.0, math.inf, "stand", mid, mid)]
        self.tail_feet = {s: f.copy() for s, f in self.feet.items()}
        self.next_swing = LEFT
        self.walking = False
        self.landed = LEFT
        self.settle = 0.0
        self.omega = math.sqrt(G / self.zc)
        self.heading: float | None = None
        self.heading_fix = 0.0
        self.q_meas: dict | None = None   # measured joint angles, set by the caller
        self.pelvis_yaw = 0.0
        self.kp: dict = {}               # PD gains of the joint controller (load compensation)
        self.tilt = np.zeros(2)
        self.tilt_rate = np.zeros(2)

    # --- footsteps -------------------------------------------------------------------
    def zmp_point(self, foot: np.ndarray) -> np.ndarray:
        return foot[:2] + _rot2(foot[2]) @ np.array([self.p.zmp_offset_x, 0.0])

    def squared(self, feet: dict) -> bool:
        """Feet side by side at the stance width."""
        yaw = feet[RIGHT][2]
        d = _rot2(-yaw) @ (feet[LEFT][:2] - feet[RIGHT][:2])
        return abs(d[0]) < 0.02 and abs(d[1] - self.width) < 0.02 and abs(_wrap(feet[LEFT][2] - yaw)) < 0.05

    def next_foothold(self, swing: int, cmd: np.ndarray) -> np.ndarray:
        p = self.p
        period = p.step_time + p.double_support
        sup = self.tail_feet[-swing]
        yaw = sup[2] + cmd[2] * period
        # the body moves v * period per step, so each foot lands v * period ahead of the
        # other (support) foot, one stance width to the side
        target = sup[:2] + _rot2(sup[2]) @ (cmd[:2] * period) + _rot2(yaw) @ np.array([0.0, swing * self.width])
        # keep the step reachable and the feet apart, in the support foot's frame
        rel = _rot2(-sup[2]) @ (target - sup[:2])
        rel[0] = np.clip(rel[0], -p.max_stride, p.max_stride)
        lateral = swing * rel[1]
        rel[1] = swing * np.clip(lateral, p.min_width, self.width + p.max_stride * 0.6)
        target = sup[:2] + _rot2(sup[2]) @ rel
        dyaw = np.clip(_wrap(yaw - sup[2]), -0.35, 0.35)
        return np.array([target[0], target[1], sup[2] + dyaw])

    def extend_plan(self):
        p = self.p
        horizon_end = self.t + (self.n + 2) * p.dt
        while True:
            last = self.plan[-1]
            if last.kind == "stand":
                if not self.wants_to_walk():
                    return
                # end the stand where the preview window ends, so the new plan enters the
                # preview gradually instead of as a jerk
                last.t1 = max(self.t + p.preview_time, last.t0)
                if self.target[1] != 0:  # step first with the foot on the side we move to
                    self.next_swing = LEFT if self.target[1] > 0 else RIGHT
            if last.t1 >= horizon_end:
                return
            if not self.wants_to_walk() and self.squared(self.tail_feet):
                mid = (self.zmp_point(self.tail_feet[LEFT]) + self.zmp_point(self.tail_feet[RIGHT])) / 2
                t0 = self.plan[-1].t1
                self.plan.append(Segment(t0, t0 + p.double_support * 2, "ds", self.plan[-1].zmp_b, mid))
                self.plan.append(Segment(t0 + p.double_support * 2, math.inf, "stand", mid, mid))
                return
            swing = self.next_swing
            if self.wants_to_walk():
                to = self.next_foothold(swing, self.cmd + np.array([0.0, 0.0, self.heading_fix]))
            else:  # square up beside the support foot
                sup = self.tail_feet[-swing]
                to = np.concatenate([sup[:2] + _rot2(sup[2]) @ np.array([0.0, swing * self.width]), sup[2:]])
            sup_zmp = self.zmp_point(self.tail_feet[-swing])
            t0 = self.plan[-1].t1
            self.plan.append(Segment(t0, t0 + p.double_support, "ds", self.plan[-1].zmp_b, sup_zmp))
            self.plan.append(Segment(t0 + p.double_support, t0 + p.double_support + p.step_time, "ss",
                                     sup_zmp, sup_zmp, swing, self.tail_feet[swing].copy(), to, to.copy()))
            self.tail_feet[swing] = to
            self.next_swing = -swing

    def replan(self):
        """At touchdown: keep the next step, drop the rest so they are planned again
        from the latest command (lower latency than waiting out the preview window)."""
        keep_until = self.t + self.p.double_support + self.p.step_time + 1e-6
        kept = [seg for seg in self.plan if seg.t0 < keep_until]
        if len(kept) == len(self.plan) or kept[-1].kind == "stand":
            return
        self.plan = kept
        # the foot that just landed may have been shifted to catch the body: aim the
        # coming weight transfer at where it actually is
        landed = self.zmp_point(self.feet[self.landed])
        for seg in kept:
            if seg.kind == "ds":
                seg.zmp_b = landed
            elif seg.kind == "ss":
                seg.zmp_a = seg.zmp_b = landed
                seg.swing_from = self.feet[seg.swing].copy()
                break
        self.tail_feet = {s: f.copy() for s, f in self.feet.items()}
        for seg in kept:
            if seg.kind == "ss":
                self.tail_feet[seg.swing] = seg.swing_to.copy()
                self.next_swing = -seg.swing

    def wants_to_walk(self) -> bool:
        return bool(np.linalg.norm(self.target) > 1e-3)

    def zmp_refs(self, t: float, count: int) -> np.ndarray:
        """ZMP reference at t, t+dt, ... (count samples), shape (count, 2)."""
        ts = t + np.arange(count) * self.p.dt
        out = np.repeat(self.plan[-1].zmp_b[None, :], count, axis=0)
        for seg in self.plan:
            m = (ts >= seg.t0) & (ts < seg.t1)
            if not m.any():
                continue
            if seg.kind == "ds":
                s = ((ts[m] - seg.t0) / (seg.t1 - seg.t0))[:, None]
                out[m] = seg.zmp_a + (seg.zmp_b - seg.zmp_a) * s
            else:
                out[m] = seg.zmp_a
        return out

    def in_swing(self, side: int) -> bool:
        seg = self.plan[0]
        return seg.kind == "ss" and seg.swing == side

    # --- main update -------------------------------------------------------------------
    def update(self, dt: float, cmd, rpy=(0.0, 0.0, 0.0), v_est=None) -> dict:
        p = self.p
        self.target = np.clip(np.asarray(cmd, float), [-p.max_vx, -p.max_vy, -p.max_wz],
                              [p.max_vx, p.max_vy, p.max_wz])
        self.observe_com(dt, rpy)
        self.acc += dt
        while self.acc >= p.dt:
            self.acc -= p.dt
            step = np.array([p.accel, p.accel, 2 * p.accel]) * p.dt
            self.cmd += np.clip(self.target - self.cmd, -step, step)
            self.extend_plan()
            refs = self.zmp_refs(self.t, self.n + 1)
            for axis in (0, 1):
                self.state[axis], self.err[axis] = self.preview.step(self.state[axis], self.err[axis], refs[:, axis])
            self.t += p.dt
            while self.plan[0].t1 <= self.t:
                seg = self.plan.pop(0)
                if seg.kind == "ss":
                    self.feet[seg.swing] = seg.swing_to.copy()
                    self.landed = seg.swing
                    self.replan()
        self.walking = self.plan[0].kind != "stand"
        # heading hold: integrate the commanded turn rate and steer the footsteps toward
        # it with the IMU yaw, so foot slip does not curve a straight walk
        if self.heading is None or not self.walking:
            self.heading = rpy[2]
        else:
            self.heading = _wrap(self.heading + self.cmd[2] * dt)
            # anti-windup: never chase more than 0.3 rad of lag
            self.heading = rpy[2] + float(np.clip(_wrap(self.heading - rpy[2]), -0.3, 0.3))
        self.heading_fix = float(np.clip(p.heading_gain * _wrap(self.heading - rpy[2]), -0.2, 0.2))
        return self.joint_targets(rpy, dt)

    def foot_pose(self, side: int) -> tuple[np.ndarray, float]:
        """Current ankle position (gait frame) and yaw of one foot."""
        seg = self.plan[0]
        f = self.feet[side]
        if seg.kind == "ss" and seg.swing == side:
            s = min(1.0, max(0.0, (self.t - seg.t0) / (seg.t1 - seg.t0)))
            # lift, travel, set down: the foot moves sideways/forward only while it is
            # well clear of the ground
            h = min(1.0, max(0.0, (s - 0.15) / 0.7))
            b = h * h * (3 - 2 * h)
            a, c = seg.swing_from, seg.swing_to
            xy = a[:2] + (c[:2] - a[:2]) * b
            yaw = a[2] + _wrap(c[2] - a[2]) * b
            z = self.sole_depth + self.p.step_height * min(1.0, 1.6 * math.sin(math.pi * s))
            return np.array([xy[0], xy[1], z]), yaw
        return np.array([f[0], f[1], self.sole_depth]), f[2]

    def observe_com(self, dt: float, rpy):
        """Pull the preview's CoM state toward the CoM measured relative to the stance
        foot (measured joint angles + IMU attitude). The preview then plans its way back
        to the footsteps, which closes the loop the open-loop plan lacks."""
        p = self.p
        if self.q_meas is None or p.com_feedback <= 0 or self.settle < 1.0:
            return
        seg = self.plan[0]
        share = self.load_share()
        side = -seg.swing if seg.kind == "ss" else max(share, key=share.get)
        leg = self.legs[side]
        try:
            q = np.array([self.q_meas[n] for n in leg.names])
        except KeyError:
            return
        pos, fyaw = self.foot_pose(side)
        yaw = self.pelvis_yaw
        r = rpy_matrix(0.0, 0.0, yaw) @ rpy_matrix(rpy[0], rpy[1], 0.0)
        measured = r @ (self.com_offset - leg.fk(q)[1])           # stance ankle -> CoM
        planned = np.array([self.state[0][0], self.state[1][0], self.zc]) - pos
        err = np.clip((measured - planned)[:2], -0.05, 0.05)
        k = min(1.0, p.com_feedback * dt)
        for axis in (0, 1):
            self.state[axis][0] += k * err[axis]

    def capture_step(self, tilt: np.ndarray, yaw: float):
        """Shift the swing foot's landing by the capture-point (DCM) error. The torso tilt
        stands in for the CoM error: the body pivots on its stance foot, so a tilt of
        theta moves the CoM by about zc * theta."""
        p = self.p
        seg = self.plan[0]
        if seg.kind != "ss" or p.step_gain <= 0:
            return
        s = (self.t - seg.t0) / (seg.t1 - seg.t0)
        if s > 0.7:          # too late to move the foot much: keep the target
            return
        err = self.zc * np.array([math.sin(tilt[1]), -math.sin(tilt[0])])
        err += self.zc * np.array([self.tilt_rate[1], -self.tilt_rate[0]]) / self.omega
        shift = np.clip(p.step_gain * (_rot2(yaw) @ err), -p.max_step_shift, p.max_step_shift)
        to = seg.swing_nominal.copy()
        to[:2] += shift
        # never cross toward the support foot
        sup = self.feet[-seg.swing]
        rel = _rot2(-sup[2]) @ (to[:2] - sup[:2])
        rel[1] = seg.swing * max(seg.swing * rel[1], p.min_width)
        to[:2] = sup[:2] + _rot2(sup[2]) @ rel
        seg.swing_to = to

    def load_share(self) -> dict:
        """Fraction of the body weight on each foot, from the ZMP reference."""
        seg = self.plan[0]
        if seg.kind == "ss":
            return {seg.swing: 0.0, -seg.swing: 1.0}
        zl, zr = self.zmp_point(self.feet[LEFT]), self.zmp_point(self.feet[RIGHT])
        d = zl - zr
        w = float(np.clip((self.zmp_refs(self.t, 1)[0] - zr) @ d / max(d @ d, 1e-9), 0.0, 1.0))
        return {LEFT: w, RIGHT: 1.0 - w}

    def joint_targets(self, rpy, dt: float = 0.0) -> dict:
        p = self.p
        feet = {s: self.foot_pose(s) for s in (LEFT, RIGHT)}
        yaw = feet[LEFT][1] + _wrap(feet[RIGHT][1] - feet[LEFT][1]) / 2
        self.pelvis_yaw = yaw
        rp = rpy_matrix(0.0, 0.0, yaw)
        com = np.array([self.state[0][0], self.state[1][0], self.zc])
        pelvis = com - rp @ self.com_offset
        self.settle = min(1.0, self.settle + 1e-3)   # lower into the walking crouch gently
        pelvis[2] += p.crouch * (1 - self.settle)
        # balance: PD on the measured torso tilt, applied at the stance ankles
        tilt = np.clip(np.asarray(rpy[:2], float), -0.3, 0.3)
        if dt > 0:
            self.tilt_rate += 0.3 * ((tilt - self.tilt) / dt - self.tilt_rate)
        self.tilt = tilt
        ankle_fb = p.balance_gain * tilt + p.balance_damping * self.tilt_rate
        self.capture_step(tilt, yaw)
        feet = {s: self.foot_pose(s) for s in (LEFT, RIGHT)}
        share = self.load_share()
        zmp = self.zmp_refs(self.t, 1)[0]
        for s, leg in self.legs.items():
            pos, fyaw = feet[s]
            if self.in_swing(s):
                # place the swing foot in the actually tilted pelvis frame, so body roll
                # and pitch do not drive it into the ground
                rt = rp @ rpy_matrix(tilt[0], tilt[1], 0.0)
                rel_p = rt.T @ (pos - pelvis)
                rel_r = rt.T @ rpy_matrix(0.0, 0.0, fyaw)
            else:
                rel_p = rp.T @ (pos - pelvis)
                rel_r = rpy_matrix(0.0, 0.0, _wrap(fyaw - yaw))
            q, _ = leg.ik(self.qleg[s], rel_p, rel_r, iters=10)
            self.qleg[s] = q
            out = q.copy()
            if share[s] > 0 and self.kp:
                # load compensation: pre-bend each joint by tau/kp so that the PD loop
                # carries this leg's share of the weight without sagging
                _, _, jv, jw = leg.jacobian(q)
                force = rp.T @ np.array([0.0, 0.0, -share[s] * self.model.mass * G])
                lever = rp.T @ np.array([zmp[0] - pos[0], zmp[1] - pos[1], -self.sole_depth])
                tau = jv.T @ force + jw.T @ np.cross(lever, force)
                kp = np.array([self.kp.get(n, np.inf) for n in leg.names])
                out += np.clip(tau / kp, -0.25, 0.25)
            if not self.in_swing(s):
                out[4] += ankle_fb[1]
                out[5] += ankle_fb[0]
            self.q.update(zip(leg.names, (float(v) for v in out)))
        # arms swing opposite to the legs
        for s in (LEFT, RIGHT):
            fwd = (_rot2(-yaw) @ (feet[s][0][:2] - pelvis[:2]))[0]
            self.q[f"{SIDE_NAME[-s]}_shoulder_pitch_joint"] = self.stand.get(
                f"{SIDE_NAME[-s]}_shoulder_pitch_joint", 0.0) - p.arm_swing * fwd
        self.com_offset = self.model.com(self.q, self.base)
        return dict(self.q)
