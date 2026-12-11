"""Effective inertia of each joint: the whole subtree beyond the joint, about its axis,
in a given pose. Used to keep discrete PD gains stable (see check_gains)."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET

import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(origin) -> np.ndarray:
    m = np.eye(4)
    if origin is not None:
        m[:3, :3] = _rpy(*[float(v) for v in origin.get("rpy", "0 0 0").split()])
        m[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return m


def _axis_rot(axis, q) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + math.sin(q) * k + (1 - math.cos(q)) * k @ k
    return m


def joint_inertias(urdf: str, pose: dict | None = None) -> dict:
    """{joint: effective inertia (kg m^2) of everything beyond it about its axis}."""
    pose = pose or {}
    root = ET.parse(urdf).getroot()
    joints = root.findall("joint")
    links = {l.get("name"): l for l in root.findall("link")}
    by_child = {j.find("child").get("link"): j for j in joints}
    children = {}
    for j in joints:
        children.setdefault(j.find("parent").get("link"), []).append(j.find("child").get("link"))
    world = {}

    def frame(link):
        if link not in world:
            j = by_child.get(link)
            if j is None:
                world[link] = np.eye(4)
            else:
                m = frame(j.find("parent").get("link")) @ _tf(j.find("origin"))
                if j.get("type") in ("revolute", "continuous"):
                    m = m @ _axis_rot([float(v) for v in j.find("axis").get("xyz").split()],
                                      pose.get(j.get("name"), 0.0))
                world[link] = m
        return world[link]

    def subtree(link):
        out = [link]
        for c in children.get(link, []):
            out += subtree(c)
        return out

    result = {}
    for j in joints:
        if j.get("type") not in ("revolute", "continuous"):
            continue
        child = j.find("child").get("link")
        jf = frame(child)  # joint frame = child link frame
        axis = jf[:3, :3] @ np.asarray([float(v) for v in j.find("axis").get("xyz").split()])
        axis /= np.linalg.norm(axis)
        p0 = jf[:3, 3]
        total = 0.0
        for name in subtree(child):
            inert = links[name].find("inertial")
            if inert is None:
                continue
            m = float(inert.find("mass").get("value"))
            c = frame(name) @ _tf(inert.find("origin"))
            a = inert.find("inertia").attrib
            i_local = np.array([[float(a["ixx"]), float(a["ixy"]), float(a["ixz"])],
                                [float(a["ixy"]), float(a["iyy"]), float(a["iyz"])],
                                [float(a["ixz"]), float(a["iyz"]), float(a["izz"])]])
            i_world = c[:3, :3] @ i_local @ c[:3, :3].T
            r = c[:3, 3] - p0
            d = r - np.dot(r, axis) * axis  # distance from the axis
            total += axis @ i_world @ axis + m * np.dot(d, d)
        result[j.get("name")] = total
    return result


def max_stable_kd(inertia: float, dt: float, margin: float = 0.5) -> float:
    """Explicit discrete damping is stable for kd*dt/I < 2; keep `margin` of that."""
    return margin * 2.0 * inertia / dt
