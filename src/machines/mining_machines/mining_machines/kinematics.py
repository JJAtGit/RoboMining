"""Kinematics of the mining excavator and the articulated hauler (no ROS imports).

Geometry comes from the URDFs in mining_excavator_description and mining_hauler_description;
keep the constants here in step with them (test_kinematics.py checks the main ones).

Excavator: the arm moves in the vertical plane of the cab. Joint angles turn about +y, so a
positive angle tips the link's +x down; the boom goes up with a negative angle.
"""
from __future__ import annotations

import math

# --- excavator (mining_excavator.urdf.xacro), lengths in metres, (x, z) in the cab plane
SWING_HEIGHT = 0.85                 # cab_swing_joint above base_link (base_link is at the ground)
BOOM_PIVOT = (0.9, 0.8)             # boom_joint in the cab frame
BOOM = (4.3, 0.6)                   # boom_joint -> stick_joint in the boom frame
STICK = (0.0, -2.6)                 # stick_joint -> bucket_joint in the stick frame
BUCKET_CENTRE = (0.45, -0.25)       # bucket body centre in the bucket frame
LIMITS = {"boom_joint": (-1.1, 0.6), "stick_joint": (-0.4, 2.1), "bucket_joint": (-0.8, 2.2)}
ARM_JOINTS = ("cab_swing_joint", "boom_joint", "stick_joint", "bucket_joint")

# --- articulated hauler (mining_hauler.urdf.xacro); base_link is the articulation hinge
HAULER_FRONT_AXLE = 1.6             # hinge -> front axle (front chassis 1.3 + wheel 0.3)
HAULER_REAR_AXLE = 1.8              # hinge -> rear axle
HAULER_WHEEL_RADIUS = 0.65
HAULER_TRACK = 2.1
HAULER_MAX_ARTICULATION = 0.70
HAULER_BED_CENTRE = -1.5            # dump bed centre behind the hinge (rear chassis frame)
HAULER_BED_TOP = 2.3                # top of the (lowered) bed above the ground


def _rot(v, q):
    """``v`` (x, z) turned by ``q`` about +y (positive tips +x down)."""
    c, s = math.cos(q), math.sin(q)
    return v[0] * c + v[1] * s, -v[0] * s + v[1] * c


def _add(a, b):
    return a[0] + b[0], a[1] + b[1]


def arm_fk(boom: float, stick: float, bucket: float = 0.0):
    """(bucket pivot, bucket centre): (r, z) in the cab plane, r from the swing axis and z
    above the ground."""
    p0 = (BOOM_PIVOT[0], BOOM_PIVOT[1] + SWING_HEIGHT)
    p1 = _add(p0, _rot(BOOM, boom))
    p2 = _add(p1, _rot(STICK, boom + stick))
    return p2, _add(p2, _rot(BUCKET_CENTRE, boom + stick + bucket))


def arm_ik(r: float, z: float, step: float = 0.01):
    """(boom, stick) putting the bucket pivot nearest (r, z), within the joint limits, and
    the remaining error in metres. A coarse grid then a fine one: cheap, robust, and always
    in limits (the arm is only ever asked for a handful of poses)."""
    best = (math.inf, 0.0, 0.0)

    def search(b_lo, b_hi, s_lo, s_hi, st):
        nonlocal best
        nb, ns = int((b_hi - b_lo) / st) + 1, int((s_hi - s_lo) / st) + 1
        for i in range(nb):
            b = b_lo + i * st
            for j in range(ns):
                s = s_lo + j * st
                (pr, pz), _ = arm_fk(b, s)
                e = math.hypot(pr - r, pz - z)
                if e < best[0]:
                    best = (e, b, s)

    (blo, bhi), (slo, shi) = LIMITS["boom_joint"], LIMITS["stick_joint"]
    search(blo, bhi, slo, shi, 0.05)
    _, b0, s0 = best
    search(max(blo, b0 - 0.05), min(bhi, b0 + 0.05), max(slo, s0 - 0.05), min(shi, s0 + 0.05), step)
    err, b, s = best
    return b, s, err


def bucket_for_pitch(boom: float, stick: float, pitch: float) -> float:
    """Bucket joint angle giving the bucket an absolute pitch (``pitch`` = boom + stick +
    bucket), clamped to its limits: about -1 holds a load curled in, about +1 tips it out."""
    lo, hi = LIMITS["bucket_joint"]
    return max(lo, min(hi, pitch - boom - stick))


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def swing_to(base_xy, base_yaw: float, target_xy, current: float = 0.0) -> float:
    """Swing angle pointing the arm at ``target_xy``, unwrapped to the turn nearest
    ``current`` (the swing joint is continuous)."""
    want = math.atan2(target_xy[1] - base_xy[1], target_xy[0] - base_xy[0]) - base_yaw
    return current + wrap(want - current)


def hauler_bed_xy(hinge_xy, front_yaw: float, articulation: float):
    """World (x, y) of the hauler's bed centre: the rear chassis turns by ``articulation``
    about the hinge (base_link)."""
    rear_yaw = front_yaw + articulation
    return (hinge_xy[0] + HAULER_BED_CENTRE * math.cos(rear_yaw),
            hinge_xy[1] + HAULER_BED_CENTRE * math.sin(rear_yaw))


# ------------------------------------------------------------------ hauler steering

def articulation_for(v: float, w: float, front: float = HAULER_FRONT_AXLE,
                     rear: float = HAULER_REAR_AXLE, limit: float = HAULER_MAX_ARTICULATION) -> float:
    """Articulation angle giving the front body yaw rate ``w`` at speed ``v``, steady state.

    For an articulated frame the front body turns at w = v sin(g) / (front cos(g) + rear), g
    the angle of the front body relative to the rear. Solved as R sin(g - phi) = k rear with
    k = w / v, R = sqrt(1 + (k front)^2), phi = atan(k front). Positive g turns left."""
    if abs(v) < 1e-6 or abs(w) < 1e-9:
        return 0.0
    k = w / v
    big_r = math.hypot(1.0, k * front)
    phi = math.atan(k * front)
    g = phi + math.asin(max(-1.0, min(1.0, k * rear / big_r)))
    return max(-limit, min(limit, g))


def hauler_drive(v: float, w: float, creep: float = 0.6, max_speed: float = 4.0,
                 radius: float = HAULER_WHEEL_RADIUS, track: float = HAULER_TRACK,
                 actual: float | None = None, front: float = HAULER_FRONT_AXLE,
                 rear: float = HAULER_REAR_AXLE):
    """(articulation, wheel speeds rad/s as (fl, fr, rl, rr)) for a body twist (v, w).

    The articulation is the front body's angle relative to the rear (positive turns left).
    An articulated hauler cannot turn on the spot, which the fleet's ground controller asks
    for when the heading is far off: then it creeps forward at ``creep`` m/s on full lock in
    the direction asked, and lines up in an arc.

    Wheel speeds follow the geometry of the angle the frame actually has (``actual``, the
    measured articulation; the command if not given), not the yaw rate asked for: both
    bodies turn at w = v sin(g) / (front cos(g) + rear) about the point where the axle lines
    cross, and each wheel rolls at its own distance from it. Speeds that disagree with the
    frame make the wheels fight each other and the truck stalls."""
    if abs(v) < 0.05 and abs(w) > 0.02:
        v = creep
        g = math.copysign(HAULER_MAX_ARTICULATION, w)
    else:
        v = max(-max_speed, min(max_speed, v))
        g = articulation_for(v, w)
    a = g if actual is None else actual
    den = front * math.cos(a) + rear
    w_body = v * math.sin(a) / den                   # yaw rate of both bodies
    v_rear = v * (rear * math.cos(a) + front) / den  # rear axle centre speed
    dw = w_body * track / 2.0
    return g, ((v - dw) / radius, (v + dw) / radius, (v_rear - dw) / radius, (v_rear + dw) / radius)
