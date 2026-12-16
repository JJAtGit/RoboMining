"""Image points -> world positions (no ROS here).

A pointed pixel is a ray from the camera; where it meets the ground is the world position.
The camera pose comes from the robot's pose (its /fleet/status heartbeat) and where the camera
sits on it: on the M350, the 3-axis gimbal (robomining_world.robots.GIMBAL, joint angles from
/<robot>/gimbal/joint_states); on wheeled robots, the fixed sensor mount (RobotSpec.sensors).
The walking robots' cameras ride on a moving torso, so they are not placed.

The ground height under a point is that of the nearest site-map node, refined a few times:
good on the pit floor, benches and pads, rougher on the pit walls.

Frames follow Gazebo: a camera looks along its +x, with +y left and +z up.
"""
from __future__ import annotations

import math

import numpy as np

from robomining_world.robots import GIMBAL, LEGGED_TYPES, ROBOT_TYPES


def rot_x(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def rot_y(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def rot_z(a):
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def rpy(r, p, y):
    """SDF roll-pitch-yaw (fixed axes) -> rotation matrix."""
    return rot_z(y) @ rot_y(p) @ rot_x(r)


def quat_matrix(x, y, z, w):
    n = math.sqrt(x * x + y * y + z * z + w * w) or 1.0
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def focal(width: int, hfov: float) -> float:
    return (width / 2.0) / math.tan(hfov / 2.0)


def pixel_ray(u, v, fx, fy, cx, cy):
    """Unit ray through pixel (u, v), in the camera frame (x forward, y left, z up)."""
    d = np.array([1.0, -(u - cx) / fx, -(v - cy) / fy])
    return d / np.linalg.norm(d)


def gimbal_camera_pose(body_xyz, body_R, yaw, roll, pitch, sensor=(0.07, 0.02, 0.0)):
    """World pose (origin, R) of a gimbal sensor: body -> yaw -> roll -> pitch -> sensor."""
    o = np.asarray(body_xyz, float) + body_R @ np.asarray(GIMBAL["mount"], float)
    R = body_R @ rot_z(yaw)
    o = o + R @ np.asarray(GIMBAL["roll"][1], float)
    R = R @ rot_x(roll)
    o = o + R @ np.asarray(GIMBAL["pitch"][1], float)
    R = R @ rot_y(pitch)
    return o + R @ np.asarray(sensor[:3], float), R @ rpy(*(tuple(sensor[3:6]) or (0, 0, 0)))


def fixed_camera_pose(body_xyz, body_R, mount):
    """World pose of a sensor fixed to the body at ``mount`` (x, y, z, roll, pitch, yaw)."""
    return (np.asarray(body_xyz, float) + body_R @ np.asarray(mount[:3], float),
            body_R @ rpy(*mount[3:6]))


def camera_mount(rtype: str, sensor: str, legged: bool = True):
    """('gimbal', sensor pose) | ('fixed', mount pose) | None for a robot type's camera."""
    spec = ROBOT_TYPES.get(rtype)
    if spec is None or (legged and rtype in LEGGED_TYPES):
        return None
    for kind, name, pose in spec.gimbal:
        if name == sensor and kind.startswith("camera"):
            return "gimbal", tuple(pose)
    for kind, name, pose in spec.sensors:
        if name == sensor and kind.startswith("camera") and pose is not None:
            return "fixed", tuple(pose)
    return None


def nearest_node(xy, nodes: dict, max_dist: float = math.inf):
    """(name, distance) of the site node nearest to ``xy`` (horizontally)."""
    best, bd = None, math.inf
    for n, v in nodes.items():
        x, y = v["xyz"][:2]
        d = math.hypot(x - xy[0], y - xy[1])
        if d < bd:
            best, bd = n, d
    return (best, bd) if best is not None and bd <= max_dist else (None, bd)


def ground_hit(origin, direction, nodes: dict, iters: int = 4):
    """Where a world ray meets the ground (heights from the nearest site node), or None if it
    points at or above the horizon."""
    o, d = np.asarray(origin, float), np.asarray(direction, float)
    if d[2] > -1e-3:
        return None
    n, _ = nearest_node(o[:2], nodes)
    z = nodes[n]["xyz"][2] if n else 0.0
    p = None
    for _ in range(iters):
        t = (z - o[2]) / d[2]
        if t <= 0:
            return None
        p = o + t * d
        n, _ = nearest_node(p[:2], nodes)
        nz = nodes[n]["xyz"][2] if n else 0.0
        if abs(nz - z) < 0.05:
            break
        z = nz
    return p


def image_point_to_world(u, v, cam_origin, cam_R, fx, fy, cx, cy, nodes: dict):
    return ground_hit(cam_origin, cam_R @ pixel_ray(u, v, fx, fy, cx, cy), nodes)
