"""Waypoint-tracking control laws (no ROS imports)."""
from __future__ import annotations

import math


def wrap(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def yaw_from_quat(x, y, z, w) -> float:
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


def ground_cmd(pose, target, max_lin, max_ang, slow_radius=4.0):
    """Unicycle go-to-goal for a skid-steer/diff-drive base. pose = (x, y, yaw).
    Returns (v, w, planar_distance)."""
    dx, dy = target[0] - pose[0], target[1] - pose[1]
    dist = math.hypot(dx, dy)
    err = wrap(math.atan2(dy, dx) - pose[2])
    w = max(-max_ang, min(max_ang, 2.0 * err))
    if abs(err) > 0.8:          # turn on the spot first
        v = 0.0
    else:
        v = max_lin * min(1.0, dist / slow_radius) * math.cos(err)
        v = max(v, 0.2 * max_lin if dist > 0.5 else 0.0)
    return v, w, dist


def air_cmd(pose3, yaw, target, max_lin, max_ang, slow_radius=6.0):
    """Holonomic 3D go-to for a velocity-controlled drone.
    Returns body-frame (vx, vy, vz, wz, 3d_distance)."""
    d = [target[i] - pose3[i] for i in range(3)]
    dist = math.sqrt(sum(c * c for c in d))
    if dist < 1e-6:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    speed = max_lin * min(1.0, dist / slow_radius)
    vw = [c / dist * speed for c in d]
    c, s = math.cos(yaw), math.sin(yaw)
    vx, vy = c * vw[0] + s * vw[1], -s * vw[0] + c * vw[1]
    # face the direction of horizontal travel (keeps the camera looking ahead)
    horiz = math.hypot(d[0], d[1])
    wz = max(-max_ang, min(max_ang, 1.5 * wrap(math.atan2(d[1], d[0]) - yaw))) if horiz > 3.0 else 0.0
    return vx, vy, vw[2], wz, dist
