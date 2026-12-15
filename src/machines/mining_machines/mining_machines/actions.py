"""Excavator dig / load cycles and the hauler's dump, as timed keyframes (no ROS imports).

The fleet agent runs a waypoint action as a timed dwell and announces it on
``/<robot>/arm_gesture`` as ``"<action>:<seconds>"`` (the G1's arm gestures use the same
topic). The machine nodes turn those into joint trajectories built here:

* ``dig``: swing to the muckpile, reach out, dig in, curl the bucket, lift it to carry;
* ``load_truck=<hauler>``: swing to the hauler's bed, tip the bucket over it, swing back;
* ``excavate=<hauler>*<passes>``: ``passes`` x (dig, load_truck), the time split in the
  ratio ``DIG_SHARE``;
* ``dump`` (hauler): tip the bed, let the ore load go at the top, lower the bed.

Arm poses are bucket-pivot targets (reach from the swing axis, height above the ground)
plus an absolute bucket pitch, solved with ``kinematics.arm_ik``.
"""
from __future__ import annotations

import math
import random

from .kinematics import HAULER_BED_TOP, arm_ik, bucket_for_pitch

# (reach m, height m, bucket pitch rad): negative pitch holds the load curled in. The
# muckpile is visual only (2.2 m high): the bucket works inside the mound but stays above
# the pit floor, which it would otherwise dig into and shove the excavator off its spot.
CARRY = (4.2, 3.0, -1.0)
REACH = (6.0, 2.6, 0.5)
DIG = (5.6, 1.6, 0.2)
CURL = (5.0, 2.0, -1.2)
DUMP_CLEARANCE = 2.2     # bucket pivot above the bed top while dumping (clears the load)
DUMP_PITCH = 1.1         # bucket tipped out


def parse_action(msg: str):
    """``"load_truck=hauler_01:12.0"`` -> ("load_truck", "hauler_01", 12.0)."""
    name, _, dur = msg.rpartition(":")
    if not name:
        name, dur = msg, "0"
    action, _, arg = name.partition("=")
    try:
        seconds = float(dur)
    except ValueError:
        seconds = 0.0
    return action, arg, seconds


def arm_pose(reach: float, height: float, pitch: float):
    """(boom, stick, bucket) for a bucket-pivot target and an absolute bucket pitch."""
    boom, stick, _ = arm_ik(reach, height)
    return boom, stick, bucket_for_pitch(boom, stick, pitch)


DIG_SHARE = 10.0 / 22.0   # of each excavate pass: the dig, the rest loads the truck


def parse_excavate(arg: str):
    """``"hauler_01*2"`` -> ("hauler_01", 2)."""
    truck, _, n = arg.partition("*")
    try:
        return truck, max(1, int(n))
    except ValueError:
        return truck, 1


def dig_keyframes(swing_pile: float):
    """[(fraction of the action's time, (swing, boom, stick, bucket))] for one dig pass."""
    return [(0.30, (swing_pile, *arm_pose(*CARRY))),
            (0.48, (swing_pile, *arm_pose(*REACH))),
            (0.64, (swing_pile, *arm_pose(*DIG))),
            (0.80, (swing_pile, *arm_pose(*CURL))),
            (1.00, (swing_pile, *arm_pose(*CARRY)))]


def load_keyframes(swing_from: float, swing_bed: float, bed_reach: float, swing_back: float):
    """One pass tipping a bucket into a hauler bed ``bed_reach`` from the swing axis. The
    bucket is lifted clear before the cab swings either way (a full bucket swung low drags
    through the truck and the load), and the swings are unhurried: the cab and arm weigh
    more than the undercarriage that has to resist their reaction. The load leaves the
    bucket at fraction ``LOAD_RELEASE``."""
    over = (bed_reach, HAULER_BED_TOP + DUMP_CLEARANCE)
    return [(0.12, (swing_from, *arm_pose(*over, CARRY[2]))),
            (0.45, (swing_bed, *arm_pose(*over, CARRY[2]))),
            (0.58, (swing_bed, *arm_pose(*over, DUMP_PITCH))),
            (0.68, (swing_bed, *arm_pose(*over, DUMP_PITCH))),
            (0.74, (swing_bed, *arm_pose(*over, CARRY[2]))),
            (1.00, (swing_back, *arm_pose(*over, CARRY[2])))]


LOAD_RELEASE = 0.58

# hauler dump bed: (fraction, bed angle); the load is let go at DUMP_RELEASE
BED_UP = 1.0
DUMP_RELEASE = 0.45
BED_KEYFRAMES = [(0.0, 0.0), (0.40, BED_UP), (0.75, BED_UP), (1.0, 0.0)]


def bed_angle(fraction: float) -> float:
    """Dump-bed angle at ``fraction`` of the dump (linear between keyframes)."""
    f = max(0.0, min(1.0, fraction))
    for (f0, a0), (f1, a1) in zip(BED_KEYFRAMES, BED_KEYFRAMES[1:]):
        if f <= f1:
            return a0 + (a1 - a0) * (f - f0) / (f1 - f0) if f1 > f0 else a1
    return BED_KEYFRAMES[-1][1]


def ore_sdf(model: str, mass: float = 1500.0, seed: int = 3) -> str:
    """A load of broken ore for a hauler bed: one rigid link (a slab plus boulders), the
    rigid-body stand-in for loose rock. Its link is ``ore``, which the hauler's detachable
    joint grabs (mining_hauler_description)."""
    sx, sy, sz = 2.3, 1.6, 0.45
    ixx, iyy, izz = (mass * (sy * sy + sz * sz) / 12, mass * (sx * sx + sz * sz) / 12,
                     mass * (sx * sx + sy * sy) / 12)
    mat = ("<material><ambient>{0} {1} {2} 1</ambient><diffuse>{0} {1} {2} 1</diffuse></material>")
    rng = random.Random(seed)
    rocks = []
    for i in range(10):
        x, y = rng.uniform(-sx / 2 + 0.3, sx / 2 - 0.3), rng.uniform(-sy / 2 + 0.3, sy / 2 - 0.3)
        r = rng.uniform(0.22, 0.4)
        col = (0.80, 0.62, 0.18) if i % 3 == 0 else (0.50, 0.40, 0.24)
        rocks.append(f'<visual name="rock_{i}"><pose>{x:.2f} {y:.2f} {sz / 2:.2f} {rng.uniform(0, 3):.2f} '
                     f'{rng.uniform(0, 3):.2f} 0</pose><geometry><ellipsoid><radii>{r:.2f} {r * 0.8:.2f} '
                     f"{r * 0.6:.2f}</radii></ellipsoid></geometry>{mat.format(*col)}</visual>")
    return (f'<sdf version="1.9"><model name="{model}"><link name="ore">'
            f"<inertial><mass>{mass}</mass><inertia><ixx>{ixx:.1f}</ixx><iyy>{iyy:.1f}</iyy><izz>{izz:.1f}</izz>"
            f"<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
            f'<collision name="c"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>'
            f"<surface><friction><ode><mu>0.4</mu><mu2>0.4</mu2></ode></friction></surface></collision>"
            f'<visual name="slab"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry>'
            f"{mat.format(0.52, 0.41, 0.25)}</visual>{''.join(rocks)}</link></model></sdf>")


def lerp_pose(a, b, t: float):
    return tuple(x + (y - x) * t for x, y in zip(a, b))


def unwrap_near(angle: float, ref: float) -> float:
    """``angle`` moved by whole turns to within half a turn of ``ref``."""
    return ref + math.atan2(math.sin(angle - ref), math.cos(angle - ref))
