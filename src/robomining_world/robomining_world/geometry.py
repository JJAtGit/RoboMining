"""Open-pit geometry: benched pit + spiral haul ramp as a heightfield.

Pure numpy, no ROS imports, so it can be unit-tested and reused by an Isaac Sim
exporter later. Coordinates: origin at pit centre, z = 0 at the rim/surface.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class PitParams:
    bench_height: float = 5.0
    num_benches: int = 4
    floor_radius: float = 30.0
    bench_face_angle: float = 70.0
    overall_slope: float = 40.0
    ramp_width: float = 10.0
    ramp_grade: float = 0.10
    ramp_exit_bearing: float = 0.0
    ramp_shoulder_angle: float = 30.0
    ramp_waypoint_spacing: float = 6.0
    terrain_margin: float = 15.0
    grid_resolution: float = 1.0

    @classmethod
    def from_dict(cls, d: dict) -> "PitParams":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})

    # ---- derived quantities -------------------------------------------------
    @property
    def depth(self) -> float:
        return self.bench_height * self.num_benches

    @property
    def face_run(self) -> float:
        """Horizontal run of one bench face."""
        return self.bench_height / math.tan(math.radians(self.bench_face_angle))

    @property
    def bench_step(self) -> float:
        """Horizontal run of one bench (face + berm), set by the overall slope."""
        return self.bench_height / math.tan(math.radians(self.overall_slope))

    @property
    def berm_width(self) -> float:
        return self.bench_step - self.face_run

    @property
    def rim_radius(self) -> float:
        return self.floor_radius + self.num_benches * self.bench_step

    @property
    def half_extent(self) -> float:
        return self.rim_radius + self.terrain_margin

    def validate(self) -> None:
        if not 30.0 <= self.overall_slope <= 45.0:
            raise ValueError("overall_slope must be within the 30-45 deg design range")
        if self.berm_width <= 0:
            raise ValueError("bench_face_angle too shallow for the requested overall_slope")


def bench_surface(r: np.ndarray, p: PitParams) -> np.ndarray:
    """Height of the benched pit wall as a function of radius (no ramp)."""
    r = np.asarray(r, dtype=float)
    z = np.zeros_like(r)
    d = r - p.floor_radius  # distance outward from the floor edge
    z = np.where(d <= 0, -p.depth, z)
    for k in range(p.num_benches):
        # bench k: toe at d0, crest at d0 + face_run, then a berm until the next toe
        d0 = k * p.bench_step
        z_toe = -p.depth + k * p.bench_height
        on_face = (d > d0) & (d <= d0 + p.face_run)
        on_berm = (d > d0 + p.face_run) & (d <= d0 + p.bench_step)
        z = np.where(on_face, z_toe + (d - d0) / p.face_run * p.bench_height, z)
        z = np.where(on_berm, z_toe + p.bench_height, z)
    z = np.where(d > p.num_benches * p.bench_step, 0.0, z)
    return z


def ramp_centerline(p: PitParams, step: float = 0.5) -> np.ndarray:
    """Spiral ramp centreline from rim (z=0) to floor, as an (N, 3) array.

    The ramp hugs the wall along the overall-slope line and descends
    counter-clockwise at ``ramp_grade``.
    """
    tan_a = math.tan(math.radians(p.overall_slope))
    theta = math.radians(p.ramp_exit_bearing)
    theta0 = theta
    z = 0.0
    pts = []
    while True:
        r = p.floor_radius + (p.depth + z) / tan_a
        pts.append((r * math.cos(theta), r * math.sin(theta), z))
        if z <= -p.depth:
            break
        theta += step / r
        z = max(z - p.ramp_grade * step, -p.depth)
        if theta - theta0 > 2 * math.pi:
            raise ValueError(
                "ramp spirals more than one revolution; increase floor_radius, "
                "ramp_grade or reduce num_benches")
    return np.array(pts)


def heightfield(p: PitParams):
    """Return (xs, ys, Z) for the pit terrain grid including the ramp cut/fill."""
    p.validate()
    n = int(round(2 * p.half_extent / p.grid_resolution)) + 1
    xs = np.linspace(-p.half_extent, p.half_extent, n)
    ys = xs.copy()
    X, Y = np.meshgrid(xs, ys)
    Z = bench_surface(np.hypot(X, Y), p)

    ramp = ramp_centerline(p)
    pts = np.stack([X.ravel(), Y.ravel()], axis=1)
    zr = Z.ravel().copy()
    best = np.full(len(pts), np.inf)
    best_z = np.zeros(len(pts))
    for i in range(0, len(ramp), 200):  # chunk to bound memory
        seg = ramp[i:i + 200]
        d = np.hypot(pts[:, None, 0] - seg[None, :, 0], pts[:, None, 1] - seg[None, :, 1])
        j = d.argmin(axis=1)
        dmin = d[np.arange(len(pts)), j]
        better = dmin < best
        best[better] = dmin[better]
        best_z[better] = seg[j[better], 2]
    half = p.ramp_width / 2
    on_ramp = best <= half
    zr[on_ramp] = best_z[on_ramp]
    # Where the ramp is built up above the wall below it (inner side), give it
    # a sloped fill shoulder instead of a sheer drop a vehicle can wedge against.
    shoulder = (best > half) & (best < half + p.ramp_width)
    fill = best_z - (best - half) * math.tan(math.radians(p.ramp_shoulder_angle))
    zr[shoulder] = np.maximum(zr[shoulder], fill[shoulder])
    return xs, ys, zr.reshape(Z.shape)


def write_obj(path: str, xs, ys, Z) -> int:
    """Write the heightfield as a triangulated OBJ mesh. Returns triangle count."""
    ny, nx = Z.shape
    # per-vertex normals from the height gradient (DART's ODE mesh loader
    # segfaults on OBJ files without normals)
    dzdy, dzdx = np.gradient(Z, ys, xs)
    nrm = np.stack([-dzdx, -dzdy, np.ones_like(Z)], axis=-1)
    nrm /= np.linalg.norm(nrm, axis=-1, keepdims=True)
    with open(path, "w") as f:
        f.write("# RoboMining open-pit terrain (generated)\n")
        for iy in range(ny):
            for ix in range(nx):
                f.write(f"v {xs[ix]:.3f} {ys[iy]:.3f} {Z[iy, ix]:.3f}\n")
        for iy in range(ny):
            for ix in range(nx):
                n = nrm[iy, ix]
                f.write(f"vn {n[0]:.4f} {n[1]:.4f} {n[2]:.4f}\n")
        tris = 0
        for iy in range(ny - 1):
            for ix in range(nx - 1):
                a = iy * nx + ix + 1          # OBJ is 1-indexed
                b, c, d = a + 1, a + nx, a + nx + 1
                f.write(f"f {a}//{a} {b}//{b} {d}//{d}\n"
                        f"f {a}//{a} {d}//{d} {c}//{c}\n")  # CCW seen from +z
                tris += 2
    return tris
