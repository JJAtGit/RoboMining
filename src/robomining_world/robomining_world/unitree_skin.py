"""Dress the Go2 / A2 / G1 locomotion stand-ins in the official Unitree meshes.

The mine fleet drives on hidden wheeled bases (see robots.py) because the real models
cannot walk without a locomotion controller. This module poses every visual mesh of the
official URDF (src/unitree/<robot>_description, imported from unitreerobotics/unitree_ros)
by forward kinematics in the robot's standing pose and returns them as SDF ``<visual>``
elements for the stand-in's base link. The result looks like the real robot standing
at its true height. The legs do not animate; collisions and physics are unchanged.

If the Unitree packages have not been imported, ``skin_visuals`` returns None and the
stand-in keeps its box visuals.
"""
from __future__ import annotations

import math
import os
import xml.etree.ElementTree as ET

import numpy as np
import yaml

# robot type -> (package, file prefix of config/urdf, upstream URDF stem)
SKINS = {
    "go2": ("go2_description", "go2", "go2"),
    "a2": ("a2_description", "a2", "a2"),
    "g1": ("g1_description", "g1", "g1_29dof"),
}
_REPO_UNITREE = os.path.normpath(os.path.join(
    os.path.dirname(os.path.realpath(__file__)), "..", "..", "unitree"))


def find_share(pkg: str) -> str | None:
    """Directory holding the package's urdf/, config/ and meshes/: the installed share
    directory if ROS knows the package, else the source tree next to this one."""
    try:
        from ament_index_python.packages import get_package_share_directory
        candidates = [get_package_share_directory(pkg)]
    except Exception:  # not sourced / not built
        candidates = []
    candidates.append(os.path.join(_REPO_UNITREE, pkg))
    for d in candidates:
        if os.path.isdir(os.path.join(d, "meshes")) and os.path.isdir(os.path.join(d, "urdf")):
            return d
    return None


def _rpy_matrix(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _tf(origin) -> np.ndarray:
    m = np.eye(4)
    if origin is not None:
        m[:3, :3] = _rpy_matrix(*[float(v) for v in origin.get("rpy", "0 0 0").split()])
        m[:3, 3] = [float(v) for v in origin.get("xyz", "0 0 0").split()]
    return m


def _axis_rotation(axis, q) -> np.ndarray:
    a = np.asarray(axis, float) / np.linalg.norm(axis)
    k = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + math.sin(q) * k + (1 - math.cos(q)) * k @ k
    return m


def _to_rpy(rot) -> tuple:
    pitch = -math.asin(max(-1.0, min(1.0, rot[2, 0])))
    if abs(math.cos(pitch)) > 1e-6:
        roll = math.atan2(rot[2, 1], rot[2, 2])
        yaw = math.atan2(rot[1, 0], rot[0, 0])
    else:  # gimbal lock
        roll, yaw = math.atan2(-rot[1, 2], rot[1, 1]), 0.0
    return roll, pitch, yaw


def link_frames(root: ET.Element, pose: dict) -> dict:
    """World transform of every link, with the root link at the origin."""
    joints = root.findall("joint")
    by_child = {j.find("child").get("link"): j for j in joints}
    frames = {}

    def frame(link):
        if link not in frames:
            j = by_child.get(link)
            if j is None:
                frames[link] = np.eye(4)
            else:
                m = frame(j.find("parent").get("link")) @ _tf(j.find("origin"))
                if j.get("type") in ("revolute", "continuous"):
                    m = m @ _axis_rotation([float(v) for v in j.find("axis").get("xyz").split()],
                                           pose.get(j.get("name"), 0.0))
                frames[link] = m
        return frames[link]

    for link in root.findall("link"):
        frame(link.get("name"))
    return frames


def skin_visuals(rtype: str, base_center_height: float, share: str | None = None) -> str | None:
    """SDF ``<visual>`` elements of the Unitree model standing on the ground, expressed in
    a base link whose centre is ``base_center_height`` above the ground. None if the
    robot type has no Unitree model or its package has not been imported."""
    if rtype not in SKINS:
        return None
    pkg, prefix, stem = SKINS[rtype]
    share = share or find_share(pkg)
    if share is None:
        return None
    urdf = os.path.join(share, "urdf", f"{stem}_upstream.urdf")
    stand_file = os.path.join(share, "config", f"{prefix}_stand_pose.yaml")
    if not (os.path.isfile(urdf) and os.path.isfile(stand_file)):
        return None
    with open(stand_file) as f:
        stand = yaml.safe_load(f)
    root = ET.parse(urdf).getroot()
    frames = link_frames(root, stand["joints"])
    colors = {m.get("name"): m.find("color").get("rgba") for m in root.findall("material")
              if m.find("color") is not None}
    # root link of the real robot stands base_height above the ground
    lift = np.eye(4)
    lift[2, 3] = stand["base_height"] - base_center_height

    out = []
    for link in root.findall("link"):
        for i, vis in enumerate(link.findall("visual")):
            mesh = vis.find("geometry/mesh")
            if mesh is None:
                continue
            fname = mesh.get("filename")
            path = os.path.join(share, "meshes", os.path.basename(fname))
            if not os.path.isfile(path):
                continue
            m = lift @ frames[link.get("name")] @ _tf(vis.find("origin"))
            r, p, y = _to_rpy(m[:3, :3])
            mat = vis.find("material")
            rgba = None
            if mat is not None:
                c = mat.find("color")
                rgba = c.get("rgba") if c is not None else colors.get(mat.get("name"))
            rgba = [float(v) for v in (rgba or "0.7 0.7 0.7 1").split()][:3]
            col = " ".join(f"{v:.2f}" for v in rgba)
            scale = mesh.get("scale")
            out.append(
                f'<visual name="unitree_{link.get("name")}_{i}">'
                f"<pose>{m[0, 3]:.4f} {m[1, 3]:.4f} {m[2, 3]:.4f} {r:.4f} {p:.4f} {y:.4f}</pose>"
                f"<geometry><mesh><uri>file://{path}</uri>"
                + (f"<scale>{scale}</scale>" if scale else "")
                + f"</mesh></geometry><material><ambient>{col} 1</ambient>"
                f"<diffuse>{col} 1</diffuse></material></visual>")
    return "".join(out) or None
