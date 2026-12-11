"""URDF kinematics in numpy: forward kinematics, Jacobians, damped least-squares IK and the
whole-body centre of mass. Enough for leg IK on the Unitree models; no Pinocchio needed."""
from __future__ import annotations

import math
import xml.etree.ElementTree as ET
from dataclasses import dataclass

import numpy as np


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def axis_angle(axis: np.ndarray, q: float) -> np.ndarray:
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    return np.eye(3) + math.sin(q) * k + (1 - math.cos(q)) * k @ k


def rot_log(r: np.ndarray) -> np.ndarray:
    """Rotation vector (axis * angle) of a rotation matrix."""
    c = max(-1.0, min(1.0, (np.trace(r) - 1) / 2))
    a = math.acos(c)
    w = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
    if a < 1e-6:
        return 0.5 * w
    if a > math.pi - 1e-4:  # near pi: axis from the symmetric part
        ax = np.sqrt(np.maximum((np.diag(r) + 1) / 2, 0))
        ax[1] = math.copysign(ax[1], r[0, 1] + r[1, 0]) if ax[0] > 0 else ax[1]
        ax[2] = math.copysign(ax[2], r[0, 2] + r[2, 0]) if ax[0] > 0 else ax[2]
        return a * ax / np.linalg.norm(ax)
    return a / (2 * math.sin(a)) * w


@dataclass
class Joint:
    name: str
    type: str
    parent: str
    child: str
    rot: np.ndarray      # origin rotation (parent -> joint frame)
    pos: np.ndarray      # origin translation
    axis: np.ndarray
    lower: float = -math.inf
    upper: float = math.inf


class Model:
    """Kinematic tree of a URDF."""

    def __init__(self, urdf_file: str):
        root = ET.parse(urdf_file).getroot()
        self.joints: dict[str, Joint] = {}
        self.by_child: dict[str, Joint] = {}
        for j in root.findall("joint"):
            o = j.find("origin")
            rpy = [float(v) for v in (o.get("rpy", "0 0 0") if o is not None else "0 0 0").split()]
            xyz = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
            ax = j.find("axis")
            axis = np.array([float(v) for v in ax.get("xyz").split()]) if ax is not None else np.zeros(3)
            if np.linalg.norm(axis) > 0:
                axis = axis / np.linalg.norm(axis)
            lim = j.find("limit")
            jt = Joint(j.get("name"), j.get("type"), j.find("parent").get("link"),
                       j.find("child").get("link"), rpy_matrix(*rpy), np.array(xyz), axis)
            if lim is not None and jt.type == "revolute":
                jt.lower, jt.upper = float(lim.get("lower")), float(lim.get("upper"))
            self.joints[jt.name] = jt
            self.by_child[jt.child] = jt
        self.inertial: dict[str, tuple[float, np.ndarray]] = {}
        for link in root.findall("link"):
            i = link.find("inertial")
            if i is not None:
                o = i.find("origin")
                c = [float(v) for v in (o.get("xyz", "0 0 0") if o is not None else "0 0 0").split()]
                self.inertial[link.get("name")] = (float(i.find("mass").get("value")), np.array(c))
        self.mass = sum(m for m, _ in self.inertial.values())
        self.movable = [j.name for j in self.joints.values() if j.type in ("revolute", "continuous")]

    def chain(self, base: str, tip: str) -> list[Joint]:
        """Joints from base link to tip link (tip must descend from base)."""
        out, link = [], tip
        while link != base:
            j = self.by_child.get(link)
            if j is None:
                raise ValueError(f"{tip} does not descend from {base}")
            out.append(j)
            link = j.parent
        return out[::-1]

    def link_poses(self, q: dict, base: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """{link: (R, p)} for every link below base, in the base frame."""
        poses = {base: (np.eye(3), np.zeros(3))}
        children: dict[str, list[Joint]] = {}
        for j in self.joints.values():
            children.setdefault(j.parent, []).append(j)
        stack = [base]
        while stack:
            link = stack.pop()
            r, p = poses[link]
            for j in children.get(link, []):
                rj = r @ j.rot
                pj = p + r @ j.pos
                if j.type in ("revolute", "continuous"):
                    rj = rj @ axis_angle(j.axis, q.get(j.name, 0.0))
                poses[j.child] = (rj, pj)
                stack.append(j.child)
        return poses

    def com(self, q: dict, base: str) -> np.ndarray:
        """Whole-body centre of mass in the base frame (base must be the root)."""
        poses = self.link_poses(q, base)
        total, acc = 0.0, np.zeros(3)
        for link, (m, c) in self.inertial.items():
            if link in poses:
                r, p = poses[link]
                acc += m * (p + r @ c)
                total += m
        return acc / total


class Limb:
    """A serial chain base -> tip with FK, Jacobian and IK over its movable joints.
    `tip_offset` is a point in the tip frame (e.g. the sole under the ankle)."""

    def __init__(self, model: Model, base: str, tip: str, tip_offset=(0.0, 0.0, 0.0)):
        self.chain = model.chain(base, tip)
        self.names = [j.name for j in self.chain if j.type in ("revolute", "continuous")]
        self.lower = np.array([j.lower for j in self.chain if j.name in self.names])
        self.upper = np.array([j.upper for j in self.chain if j.name in self.names])
        self.offset = np.asarray(tip_offset, float)

    def fk(self, q: np.ndarray):
        """(R, p, axes, origins): tip pose plus each movable joint's world axis and origin."""
        r, p = np.eye(3), np.zeros(3)
        axes, origins, k = [], [], 0
        for j in self.chain:
            p = p + r @ j.pos
            r = r @ j.rot
            if j.name in self.names:
                axes.append(r @ j.axis)
                origins.append(p.copy())
                r = r @ axis_angle(j.axis, q[k])
                k += 1
        return r, p + r @ self.offset, axes, origins

    def jacobian(self, q: np.ndarray):
        r, p, axes, origins = self.fk(q)
        axes = np.array(axes)
        jv = np.cross(axes, p - np.array(origins)).T
        jw = axes.T
        return r, p, jv, jw

    def ik(self, q0: np.ndarray, p_target: np.ndarray, r_target: np.ndarray | None = None,
           iters: int = 30, tol: float = 1e-5, damping: float = 1e-4) -> tuple[np.ndarray, float]:
        """Damped least-squares IK from q0. Position only when r_target is None.
        Returns (q, residual norm); q is clamped to the joint limits."""
        q = np.array(q0, float)
        err_n = math.inf
        for _ in range(iters):
            r, p, jv, jw = self.jacobian(q)
            e = p_target - p
            jac = jv
            if r_target is not None:
                e = np.concatenate([e, 0.5 * rot_log(r_target @ r.T)])
                jac = np.vstack([jv, jw])
            err_n = float(np.linalg.norm(e))
            if err_n < tol:
                break
            dq = jac.T @ np.linalg.solve(jac @ jac.T + damping * np.eye(len(e)), e)
            q = np.clip(q + dq, self.lower, self.upper)
        return q, err_n
