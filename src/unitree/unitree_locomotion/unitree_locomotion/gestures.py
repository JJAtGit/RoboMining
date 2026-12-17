"""Scripted arm gestures layered over a locomotion policy (no ROS imports).

The G1's walking policy drives its shoulders and elbows to keep balance. A gesture takes
over the arm joints for a while: the targets come from keyframes, while the legs and waist
stay on the policy. ``Gesture.at(t)`` gives the arm targets and how strongly they apply.

Keyframes are (fraction of the gesture's duration, pose name); poses are joint -> angle.
A gesture can end in a held pose (``hold``); the sampling gestures don't (see GESTURES): the
G1 walks back with its arms free for balance.

Joint signs (G1 URDF): shoulder pitch < 0 swings the arm forward; elbow > 0 lowers the
forearm (0 = forearm level); shoulder yaw < 0 turns the left forearm inwards (> 0 for the
right); wrist pitch > 0 tips the hand down.
"""
from __future__ import annotations

import math
from dataclasses import dataclass


def _both(**joints) -> dict:
    """Mirror a left-arm pose onto the right arm (roll and yaw change sign)."""
    out = {}
    for name, v in joints.items():
        out[f"left_{name}_joint"] = v
        mirrored = -v if name.endswith(("roll", "yaw")) else v
        out[f"right_{name}_joint"] = mirrored
    return out


# the policy's own default arm pose (isaac/robomining_rl/robots.py)
REST = _both(shoulder_pitch=0.2, shoulder_roll=0.2, shoulder_yaw=0.0, elbow=0.9,
             wrist_roll=0.0, wrist_pitch=0.0, wrist_yaw=0.0)

POSES = {
    "rest": REST,
    # both hands forward and down towards the ground in front of the feet
    "reach": _both(shoulder_pitch=-0.6, shoulder_roll=0.15, shoulder_yaw=-0.15, elbow=0.75,
                   wrist_roll=0.0, wrist_pitch=0.6, wrist_yaw=0.0),
    # scoop: hands close and tip up
    "scoop": _both(shoulder_pitch=-0.5, shoulder_roll=0.05, shoulder_yaw=-0.3, elbow=0.6,
                   wrist_roll=0.0, wrist_pitch=-0.3, wrist_yaw=0.0),
    # carry the sample in front of the chest
    "carry": _both(shoulder_pitch=-0.25, shoulder_roll=0.1, shoulder_yaw=-0.35, elbow=0.25,
                   wrist_roll=0.0, wrist_pitch=0.0, wrist_yaw=0.0),
    # hold it out in front, then tip it out
    "offer": _both(shoulder_pitch=-0.7, shoulder_roll=0.1, shoulder_yaw=-0.3, elbow=0.2,
                   wrist_roll=0.0, wrist_pitch=0.0, wrist_yaw=0.0),
    "tip": _both(shoulder_pitch=-0.7, shoulder_roll=0.15, shoulder_yaw=-0.2, elbow=0.35,
                 wrist_roll=0.0, wrist_pitch=0.8, wrist_yaw=0.0),
}


@dataclass(frozen=True)
class GestureDef:
    keys: tuple          # ((fraction, pose name), ...), fractions 0 .. 1 in order
    hold: str | None     # pose kept after the gesture, or None: hand the arms back to the policy


GESTURES = {
    # crouching is the policy's job, so the hands only get as low as the arms reach
    # Both hand the arms back to the policy at the end. The collect gesture used to end holding
    # the sample in front of the chest (hold="carry") until the place gesture, but the policy
    # balances with its arms: carrying like that the G1 fell turning on the spot in the mine.
    "collect_sample": GestureDef(
        keys=((0.0, "rest"), (0.2, "reach"), (0.4, "scoop"), (0.55, "reach"), (0.7, "scoop"),
              (0.85, "carry"), (1.0, "rest")),
        hold=None),
    "place_sample": GestureDef(
        keys=((0.0, "rest"), (0.25, "carry"), (0.5, "offer"), (0.7, "tip"), (0.85, "offer"),
              (1.0, "rest")),
        hold=None),
}

BLEND = 0.5  # s: fade between the policy's arms and a gesture


def _ease(u: float) -> float:
    return 0.5 - 0.5 * math.cos(math.pi * min(1.0, max(0.0, u)))


def _lerp_pose(a: dict, b: dict, u: float) -> dict:
    return {j: a[j] + (b[j] - a[j]) * u for j in a}


@dataclass
class Gesture:
    """One running gesture: ``name`` for ``duration`` seconds, started at ``start`` (s)."""
    name: str
    start: float
    duration: float
    held_from: str | None = None   # pose held before this gesture (fade from it, not the policy)

    @property
    def spec(self) -> GestureDef:
        return GESTURES[self.name]

    def at(self, t: float) -> tuple[dict, float]:
        """(arm joint targets, weight 0..1 of the targets over the policy's) at time ``t``."""
        el = t - self.start
        spec = self.spec
        if el >= self.duration:
            if spec.hold is not None:
                return dict(POSES[spec.hold]), 1.0
            # hand back to the policy
            return dict(POSES[spec.keys[-1][1]]), max(0.0, 1.0 - (el - self.duration) / BLEND)
        u = max(0.0, el) / self.duration
        keys = spec.keys
        for (f0, p0), (f1, p1) in zip(keys, keys[1:]):
            if u <= f1:
                pose = _lerp_pose(POSES[p0], POSES[p1], _ease((u - f0) / (f1 - f0)))
                break
        else:
            pose = dict(POSES[keys[-1][1]])
        weight = 1.0 if self.held_from else min(1.0, max(0.0, el) / BLEND)
        return pose, weight

    def finished(self, t: float) -> bool:
        """True once nothing is left to do: the arms are back with the policy."""
        return self.spec.hold is None and t - self.start >= self.duration + BLEND


def parse(msg: str, now: float, current: "Gesture | None") -> "Gesture | None":
    """Gesture request 'name' or 'name:seconds' (e.g. 'collect_sample:6'); '' or 'stop' clears.

    Unknown names return ``current`` unchanged, so other robots' actions (inspect, haul) are
    ignored."""
    name, _, dur = msg.partition(":")
    name = name.strip()
    if name in ("", "stop"):
        return None
    if name not in GESTURES:
        return current
    try:
        duration = max(1.0, float(dur)) if dur else 4.0
    except ValueError:
        duration = 4.0
    held = current.spec.hold if current is not None and current.at(now)[1] >= 1.0 else None
    return Gesture(name, now, duration, held_from=held)
