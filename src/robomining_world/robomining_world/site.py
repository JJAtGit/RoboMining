"""Mine site layout (pit, haul road, ROM pad, crusher, conveyor, leach pad)
and the named-waypoint route graph that the fleet uses for navigation.

Pure Python + numpy; the output ``site_map`` dict is written to YAML and is the
only contract between the world generator and the fleet packages.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, field

import numpy as np

from .geometry import PitParams, ramp_centerline


@dataclass
class SiteParams:
    rom_pad_distance: float = 200.0
    rom_pad_size: tuple = (60.0, 40.0)
    crusher_offset: float = 45.0
    conveyor_length: float = 80.0
    conveyor_rise: float = 8.0
    leach_pad_size: tuple = (80.0, 80.0)
    leach_pad_height: float = 5.0
    staging_area_offset: float = 40.0
    parking_slots: int = 8        # two rows of four in the staging area
    parking_spacing: float = 6.0  # metres between neighbouring slots
    num_ore_samples: int = 4
    random_seed: int = 7

    @classmethod
    def from_dict(cls, d: dict) -> "SiteParams":
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


@dataclass
class Rect:
    """Axis-aligned footprint used for structures and path-blocking checks."""
    name: str
    cx: float
    cy: float
    sx: float
    sy: float

    def inflated(self, m: float) -> "Rect":
        return Rect(self.name, self.cx, self.cy, self.sx + 2 * m, self.sy + 2 * m)

    def segment_intersects(self, a, b, samples: int = 50) -> bool:
        for t in np.linspace(0.0, 1.0, samples):
            x = a[0] + t * (b[0] - a[0])
            y = a[1] + t * (b[1] - a[1])
            if abs(x - self.cx) <= self.sx / 2 and abs(y - self.cy) <= self.sy / 2:
                return True
        return False


@dataclass
class SiteLayout:
    pit: PitParams
    site: SiteParams
    nodes: dict = field(default_factory=dict)      # name -> (x, y, z)
    zones: dict = field(default_factory=dict)      # name -> 'floor' | 'ramp' | 'surface'
    edges: list = field(default_factory=list)      # (a, b, length)
    obstacles: list = field(default_factory=list)  # Rect
    structures: dict = field(default_factory=dict) # name -> geometry info for SDF
    samples: list = field(default_factory=list)    # ore sample rock positions
    parking: list = field(default_factory=list)    # parking-slot node names
    ramp: np.ndarray | None = None

    # -------------------------------------------------------------- helpers
    def _add(self, name, xyz, zone):
        self.nodes[name] = tuple(float(v) for v in xyz)
        self.zones[name] = zone

    def _connect(self, a, b):
        pa, pb = self.nodes[a], self.nodes[b]
        self.edges.append((a, b, float(math.dist(pa, pb))))

    def _surface_clear(self, a, b) -> bool:
        pa, pb = self.nodes[a][:2], self.nodes[b][:2]
        # must not cut across the pit
        if _segment_point_distance(pa, pb, (0.0, 0.0)) < self.pit.rim_radius - 1.0:
            return False
        return not any(o.inflated(2.0).segment_intersects(pa, pb) for o in self.obstacles)

    # --------------------------------------------------------------- build
    def build(self) -> "SiteLayout":
        p, s = self.pit, self.site
        rim, floor_z = p.rim_radius, -p.depth
        self.ramp = ramp_centerline(p)

        # --- pit floor ------------------------------------------------------
        self._add("pit_floor_center", (0, 0, floor_z), "floor")
        bottom = self.ramp[-1]
        inward = -bottom[:2] / np.linalg.norm(bottom[:2])
        self._add("ramp_bottom", bottom, "floor")
        # floor traffic joins the ramp via ramp_exit, out past the toe in the ramp's
        # direction of travel; a leg straight from ramp_bottom towards the centre runs
        # alongside the ramp's raised fill shoulder and can catch a wide vehicle on it
        out = bottom[:2] - self.ramp[-2][:2]
        out /= np.linalg.norm(out)
        exit_dir = (out + inward) / np.linalg.norm(out + inward)
        self._add("ramp_exit", (*(bottom[:2] + 8.0 * exit_dir), floor_z), "floor")
        # sample drop zone (G1 places bagged samples here) and the UGV loading spot beside it
        handoff = bottom[:2] + 12.0 * inward
        side = np.array([-inward[1], inward[0]])
        # the load point goes on the side away from the ramp: on the ramp side, the leg
        # from ramp_bottom clips the ramp's fill shoulder and wedges the wide UGV
        if np.dot(side, self.ramp[-2][:2] - bottom[:2]) > 0:
            side = -side
        self._add("handoff_point", (*handoff, floor_z), "floor")
        self._add("haul_load_point", (*(handoff + 7.0 * side), floor_z), "floor")
        rng = random.Random(s.random_seed)
        while len(self.samples) < s.num_ore_samples:
            r = rng.uniform(8.0, p.floor_radius - 6.0)
            a = rng.uniform(0, 2 * math.pi)
            xy = np.array([r * math.cos(a), r * math.sin(a)])
            if np.linalg.norm(xy - bottom[:2]) < 18.0:  # keep the ramp toe clear
                continue
            i = len(self.samples) + 1
            self.samples.append((float(xy[0]), float(xy[1]), floor_z))
            # robots stop 1.5 m short of the rock, on the side facing the centre
            stand = xy * (1 - 1.5 / np.linalg.norm(xy))
            self._add(f"sample_site_{i}", (*stand, floor_z), "floor")

        # --- ramp waypoints (dense, so straight chords stay near the centreline)
        seg = np.hypot(*np.diff(self.ramp[:, :2], axis=0).T)
        arclen = np.concatenate([[0.0], np.cumsum(seg)])
        sp = p.ramp_waypoint_spacing
        marks = np.arange(sp, arclen[-1] - sp / 2, sp)
        ramp_names = ["ramp_top"]
        self._add("ramp_top", self.ramp[0], "ramp")
        for k, m in enumerate(marks, 1):
            i = int(np.searchsorted(arclen, m))
            self._add(f"ramp_{k:02d}", self.ramp[i], "ramp")
            ramp_names.append(f"ramp_{k:02d}")
        ramp_names.append("ramp_bottom")
        for a, b in zip(ramp_names, ramp_names[1:]):
            self._connect(a, b)

        # --- surface infrastructure ------------------------------------------
        rom_x = rim + s.rom_pad_distance
        rsx, rsy = s.rom_pad_size
        crusher_x = rom_x + s.crusher_offset
        conv_x0 = crusher_x + 6.0
        conv_x1 = conv_x0 + s.conveyor_length
        lsx, lsy = s.leach_pad_size
        stage_x, stage_y = rim + s.staging_area_offset, -25.0
        cols = math.ceil(s.parking_slots / 2)
        stage_sx, stage_sy = max(30.0, (cols + 1) * s.parking_spacing), 20.0
        leach_x = conv_x1 + lsx / 2 - 10.0  # stacker discharges 10 m inside the pad

        self.structures = {
            "rom_pad": {"center": (rom_x, 0.0), "size": (rsx, rsy)},
            "rom_stockpile": {"center": (rom_x, rsy / 2 - 8.0), "radius": 7.0, "height": 5.0},
            "crusher": {"center": (crusher_x, 0.0), "size": (10.0, 10.0, 7.0)},
            "conveyor": {"start": (conv_x0, 0.0, 3.0),
                         "end": (conv_x1, 0.0, 3.0 + s.conveyor_rise), "width": 1.5},
            "leach_pad": {"center": (leach_x, 0.0), "size": (lsx, lsy),
                          "height": s.leach_pad_height},
            "haul_road": {"start": (rim, 0.0), "end": (rom_x - rsx / 2, 0.0), "width": p.ramp_width},
            "staging_area": {"center": (stage_x, stage_y), "size": (stage_sx, stage_sy)},
        }
        self.obstacles = [
            Rect("crusher", crusher_x, 0.0, 10.0, 10.0),
            Rect("conveyor", (conv_x0 + conv_x1) / 2, 0.0, conv_x1 - conv_x0, 2.0),
            Rect("leach_pad", leach_x, 0.0, lsx, lsy),
            Rect("rom_stockpile", rom_x, rsy / 2 - 8.0, 14.0, 14.0),
            # through-traffic goes around the parking lot, never between parked robots
            Rect("staging_area", stage_x, stage_y, stage_sx, stage_sy),
        ]

        surf = {
            "haul_road_mid": (rim + s.rom_pad_distance / 2, 0.0),
            # corners just outside the parking lot so routes can go around it
            "staging_ne": (stage_x + stage_sx / 2 + 4, stage_y + stage_sy / 2 + 4),
            "staging_nw": (stage_x - stage_sx / 2 - 4, stage_y + stage_sy / 2 + 4),
            "staging_sw": (stage_x - stage_sx / 2 - 4, stage_y - stage_sy / 2 - 4),
            "staging_se": (stage_x + stage_sx / 2 + 4, stage_y - stage_sy / 2 - 4),
            "rom_dump": (rom_x, -rsy / 4),
            "rom_ne": (rom_x + rsx / 2 - 3, rsy / 2 - 3),
            "rom_nw": (rom_x - rsx / 2 + 3, rsy / 2 - 3),
            "rom_sw": (rom_x - rsx / 2 + 3, -rsy / 2 + 3),
            "rom_se": (rom_x + rsx / 2 - 3, -rsy / 2 + 3),
            "crusher_feed": (crusher_x - 9.0, 0.0),
            "conveyor_inspect_1": (conv_x0 + 10.0, -5.0),
            "conveyor_inspect_2": (conv_x0 + s.conveyor_length / 2, -5.0),
            "conveyor_inspect_3": (conv_x1 - 22.0, -5.0),  # last 10 m of belt is over the pad
            "leach_sw": (leach_x - lsx / 2 - 6, -lsy / 2 - 6),
            "leach_se": (leach_x + lsx / 2 + 6, -lsy / 2 - 6),
            "leach_ne": (leach_x + lsx / 2 + 6, lsy / 2 + 6),
            "leach_nw": (leach_x - lsx / 2 - 6, lsy / 2 + 6),
        }
        # parking slots: row 0 (south) is entered from the south, row 1 from the north,
        # each slot by its own approach lane, so robots never drive past parked ones
        self.parking = []
        for i in range(s.parking_slots):
            row, col = divmod(i, cols)
            x = stage_x + (col - (cols - 1) / 2) * s.parking_spacing
            y = stage_y + (row - 0.5) * s.parking_spacing
            ay = stage_y + (1 if row else -1) * (stage_sy / 2 + 3.0)
            surf[f"park_{i + 1}_approach"] = (x, ay)
            self.parking.append(f"park_{i + 1}")
        for name, (x, y) in surf.items():
            self._add(name, (x, y, 0.0), "surface")
        for i, slot in enumerate(self.parking):
            row, col = divmod(i, cols)
            x = stage_x + (col - (cols - 1) / 2) * s.parking_spacing
            self._add(slot, (x, stage_y + (row - 0.5) * s.parking_spacing, 0.0), "parking")
            self._connect(slot, f"{slot}_approach")

        # --- automatic edges inside each zone --------------------------------
        floor = [n for n, z in self.zones.items() if z == "floor"]
        for i, a in enumerate(floor):
            for b in floor[i + 1:]:
                if "ramp_bottom" in (a, b) and "ramp_exit" not in (a, b):
                    continue  # the ramp toe is reached only through ramp_exit
                self._connect(a, b)  # pit floor is a flat convex disc
        surface = ["ramp_top"] + list(surf)
        for i, a in enumerate(surface):
            for b in surface[i + 1:]:
                if self._surface_clear(a, b):
                    self._connect(a, b)
        return self

    def to_site_map(self) -> dict:
        return {
            "frame_id": "world",
            "pit": {"rim_radius": self.pit.rim_radius, "floor_radius": self.pit.floor_radius,
                    "depth": self.pit.depth, "bench_height": self.pit.bench_height,
                    "berm_width": round(self.pit.berm_width, 3),
                    "ramp_width": self.pit.ramp_width, "ramp_grade": self.pit.ramp_grade},
            "nodes": {n: {"xyz": [round(v, 3) for v in xyz], "zone": self.zones[n]}
                      for n, xyz in self.nodes.items()},
            "edges": [[a, b, round(d, 3)] for a, b, d in self.edges],
            "ore_samples": [{"name": f"ore_sample_{i + 1}", "xyz": [round(v, 3) for v in xyz]}
                            for i, xyz in enumerate(self.samples)],
            "structures": {k: _jsonable(v) for k, v in self.structures.items()},
            "parking": list(self.parking),
        }


def _segment_point_distance(a, b, p) -> float:
    a, b, p = map(np.asarray, (a, b, p))
    ab = b - a
    t = 0.0 if not ab.any() else float(np.clip(np.dot(p - a, ab) / np.dot(ab, ab), 0, 1))
    return float(np.linalg.norm(a + t * ab - p))


def _jsonable(v):
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (float, np.floating)):
        return round(float(v), 3)
    return v
