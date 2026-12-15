"""Assemble the Gazebo (SDF 1.9) world: terrain mesh, plant, ore samples, fleet."""
from __future__ import annotations

import math
import os
import random

from .geometry import PitParams, heightfield, write_obj
from .robots import (LEGGED_SPEED, LEGGED_TYPES, MACHINE_GOAL_TOLERANCE, MACHINE_LANE_OFFSET, MACHINE_TYPES, ROBOT_TYPES, legged_sensors,
                     machine_bridges, robot_sdf, spawn_height)
from .site import SiteLayout

TERRAIN_COLOR = (0.55, 0.42, 0.30)
SITE_EXTENT = {"x_min": -200.0, "y_half": 200.0, "x_pad": 60.0}


def _mat(rgb, a=1.0):
    c = " ".join(f"{v:.2f}" for v in rgb)
    return f"<material><ambient>{c} {a}</ambient><diffuse>{c} {a}</diffuse></material>"


def _static_box(name, center, size, rgb, collide=True):
    cx, cy, cz = center
    sx, sy, sz = size
    col = (f'<collision name="c"><geometry><box><size>{sx} {sy} {sz}</size></box></geometry></collision>'
           if collide else "")
    return (f'<model name="{name}"><static>true</static><pose>{cx:.3f} {cy:.3f} {cz:.3f} 0 0 0</pose>'
            f'<link name="link">{col}<visual name="v"><geometry><box><size>{sx} {sy} {sz}</size>'
            f"</box></geometry>{_mat(rgb)}</visual></link></model>")


def _ground_slabs(half, x_max):
    """Flat ground (top at z=0) around the pit-terrain mesh tile."""
    y_half, x_min = SITE_EXTENT["y_half"], SITE_EXTENT["x_min"]
    t = 1.0
    slabs = {
        "ground_north": ((x_min + x_max) / 2, (half + y_half) / 2, x_max - x_min, y_half - half),
        "ground_south": ((x_min + x_max) / 2, -(half + y_half) / 2, x_max - x_min, y_half - half),
        "ground_west": ((x_min - half) / 2, 0.0, -half - x_min, 2 * half),
        "ground_east": ((half + x_max) / 2, 0.0, x_max - half, 2 * half),
    }
    return "".join(_static_box(n, (cx, cy, -t / 2), (sx, sy, t), TERRAIN_COLOR)
                   for n, (cx, cy, sx, sy) in slabs.items())


def _plant(layout: SiteLayout) -> str:
    st = layout.structures
    out = []
    rx, ry = st["rom_pad"]["center"]
    sx, sy = st["rom_pad"]["size"]
    out.append(_static_box("rom_pad", (rx, ry, 0.01), (sx, sy, 0.02), (0.45, 0.45, 0.42), collide=False))
    hs = st["haul_road"]
    (x0, _), (x1, _) = hs["start"], hs["end"]
    out.append(_static_box("haul_road", ((x0 + x1) / 2, 0, 0.01), (x1 - x0, hs["width"], 0.02),
                           (0.38, 0.36, 0.33), collide=False))
    sa = st["staging_area"]
    out.append(_static_box("staging_area", (*sa["center"], 0.01), (*sa["size"], 0.02),
                           (0.30, 0.45, 0.30), collide=False))
    sp = st["rom_stockpile"]
    out.append(
        f'<model name="rom_stockpile"><static>true</static><pose>{sp["center"][0]} {sp["center"][1]} '
        f'{sp["height"] / 2} 0 0 0</pose><link name="link"><collision name="c"><geometry><cylinder>'
        f'<radius>{sp["radius"]}</radius><length>{sp["height"]}</length></cylinder></geometry></collision>'
        f'<visual name="v"><geometry><cylinder><radius>{sp["radius"]}</radius><length>{sp["height"]}'
        f"</length></cylinder></geometry>{_mat((0.48, 0.38, 0.25))}</visual></link></model>")
    cx, cy = st["crusher"]["center"]
    csx, csy, csz = st["crusher"]["size"]
    out.append(_static_box("primary_crusher", (cx, cy, csz / 2), (csx, csy, csz), (0.75, 0.55, 0.10)))
    out.append(_static_box("crusher_hopper", (cx - csx / 2 - 1.5, cy, csz - 1.0), (3.0, csy * 0.8, 2.0),
                           (0.6, 0.45, 0.1)))
    cv = st["conveyor"]
    (ax, ay, az), (bx, by, bz) = cv["start"], cv["end"]
    length = math.hypot(bx - ax, bz - az)
    pitch = -math.atan2(bz - az, bx - ax)
    out.append(
        f'<model name="conveyor"><static>true</static><pose>{(ax + bx) / 2:.3f} {(ay + by) / 2:.3f} '
        f'{(az + bz) / 2:.3f} 0 {pitch:.4f} 0</pose><link name="belt"><collision name="c"><geometry>'
        f'<box><size>{length:.2f} {cv["width"]} 0.4</size></box></geometry></collision>'
        f'<visual name="v"><geometry><box><size>{length:.2f} {cv["width"]} 0.4</size></box></geometry>'
        f"{_mat((0.2, 0.2, 0.22))}</visual></link></model>")
    for i in range(5):  # support legs
        t = i / 4
        lx, lz = ax + t * (bx - ax), az + t * (bz - az)
        out.append(_static_box(f"conveyor_leg_{i}", (lx, 0, (lz - 0.2) / 2), (0.3, 0.3, lz - 0.2),
                               (0.5, 0.5, 0.5)))
    lp = st["leach_pad"]
    lx, ly = lp["center"]
    lsx, lsy = lp["size"]
    h = lp["height"]
    out.append(_static_box("heap_leach_pad", (lx, ly, h / 2), (lsx, lsy, h), (0.62, 0.52, 0.38)))
    for i in range(5):  # irrigation laterals on top of the heap
        y = ly - lsy / 2 + (i + 0.5) * lsy / 5
        out.append(
            f'<model name="irrigation_line_{i}"><static>true</static><pose>{lx} {y:.2f} {h + 0.1} 0 1.5708 0'
            f'</pose><link name="l"><visual name="v"><geometry><cylinder><radius>0.08</radius>'
            f"<length>{lsx - 4}</length></cylinder></geometry>{_mat((0.1, 0.3, 0.8))}</visual></link></model>")
    return "".join(out)


def _muckpile(layout: SiteLayout) -> str:
    """The blasted-ore muckpile the excavator digs: a low mound of boulders, visual only
    (the bucket passes through it rather than catching on it, and contacts would cost
    physics time for nothing)."""
    mp = layout.structures.get("muckpile")
    if not mp:
        return ""
    (cx, cy), z, r, h = mp["center"], mp["z"], mp["radius"], mp["height"]
    ore = _mat((0.55, 0.42, 0.22))
    rock = _mat((0.42, 0.36, 0.30))
    vis = [f'<visual name="mound"><pose>0 0 0 0 0 0</pose><geometry><ellipsoid><radii>{r} {r * 0.85} {h}'
           f"</radii></ellipsoid></geometry>{ore}</visual>"]
    rng = random.Random(11)
    for i in range(14):  # boulders scattered over and around the mound
        a, d = rng.uniform(0, 2 * math.pi), rng.uniform(0.2, 1.05) * r
        bz = max(0.15, h * math.sqrt(max(0.0, 1 - (d / r) ** 2)) - 0.1)
        s = rng.uniform(0.25, 0.55)
        vis.append(f'<visual name="boulder_{i}"><pose>{d * math.cos(a):.2f} {d * math.sin(a):.2f} {bz:.2f} '
                   f'{rng.uniform(0, 3):.2f} {rng.uniform(0, 3):.2f} 0</pose><geometry><ellipsoid><radii>'
                   f"{s:.2f} {s * 0.8:.2f} {s * 0.6:.2f}</radii></ellipsoid></geometry>"
                   f"{ore if i % 3 else rock}</visual>")
    return (f'<model name="muckpile"><static>true</static><pose>{cx:.3f} {cy:.3f} {z:.3f} 0 0 0</pose>'
            f'<link name="link">{"".join(vis)}</link></model>')


def _ore_samples(layout: SiteLayout) -> str:
    out = []
    for i, (x, y, z) in enumerate(layout.samples, 1):
        s = 0.18
        out.append(
            f'<model name="ore_sample_{i}"><pose>{x:.3f} {y:.3f} {z + s / 2 + 0.01:.3f} 0 0 {i * 0.7:.2f}'
            f'</pose><link name="link"><inertial><mass>2.0</mass><inertia><ixx>0.005</ixx><iyy>0.005</iyy>'
            f"<izz>0.005</izz><ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>"
            f'<collision name="c"><geometry><box><size>{s} {s * 0.8} {s * 0.7}</size></box></geometry>'
            f'</collision><visual name="v"><geometry><box><size>{s} {s * 0.8} {s * 0.7}</size></box>'
            f"</geometry><material><ambient>0.85 0.65 0.13 1</ambient><diffuse>0.85 0.65 0.13 1</diffuse>"
            f"<specular>0.9 0.8 0.4 1</specular></material></visual></link></model>")
        # bright marker pole so the samples are visible from the drone / GUI
        out.append(
            f'<model name="ore_sample_{i}_marker"><static>true</static><pose>{x:.3f} {y + 0.6:.3f} '
            f'{z + 0.75:.3f} 0 0 0</pose><link name="l"><visual name="v"><geometry><cylinder>'
            f"<radius>0.03</radius><length>1.5</length></cylinder></geometry>"
            f"{_mat((1.0, 0.3, 0.0))}</visual></link></model>")
    return "".join(out)


def resolve_fleet(fleet_cfg: dict, layout: SiteLayout, legged: bool = False) -> list[dict]:
    """Turn fleet.yaml entries into concrete spawn poses + specs.

    With ``legged`` the Go2/A2/G1 entries get ``legged: true``, ``ground_z`` (terrain height
    under the spawn point) and the walking speed caps (unless fleet.yaml sets them). The
    excavator and hauler always get ``machine: true`` and ``ground_z``: they are spawned
    from their URDFs at launch.

    Every robot starts in a parking slot of the staging area (its ``home``),
    which is also where it returns at the end of a mission. Slots named in
    ``spawn.node`` are honoured; the rest are filled in order.
    """
    entries = fleet_cfg["robots"]
    taken = [r.get("spawn", {}).get("node") for r in entries if r.get("spawn", {}).get("node")]
    dup = {n for n in taken if taken.count(n) > 1}
    if dup:
        raise ValueError(f"two robots share spawn node(s) {sorted(dup)}")
    free = [n for n in layout.parking if n not in taken]
    if len(entries) - len(taken) > len(free):
        raise ValueError(f"{len(entries)} robots but only {len(layout.parking)} parking slots; "
                         "raise site.parking_slots in mine_params.yaml")
    robots = []
    for r in entries:
        rtype = r["type"]
        if rtype not in ROBOT_TYPES:
            raise ValueError(f"robot {r['name']}: unknown type {rtype}")
        spec = ROBOT_TYPES[rtype]
        spawn = r.get("spawn", {})
        home = spawn.get("node") or free.pop(0)
        if home not in layout.nodes:
            raise ValueError(f"robot {r['name']}: unknown spawn node {home}")
        nx, ny, nz = layout.nodes[home]
        ox, oy = spawn.get("offset", [0.0, 0.0])[:2]
        alt = spawn.get("altitude", 0.0)
        pose = (nx + ox, ny + oy, nz + spawn_height(rtype) + alt, 0.0, 0.0,
                math.radians(spawn.get("yaw_deg", 0.0)))
        walks = legged and rtype in LEGGED_TYPES
        max_lin, max_ang = LEGGED_SPEED[rtype] if walks else (spec.max_lin, spec.max_ang)
        entry = {
            "name": r["name"], "type": rtype, "kind": spec.kind, "home": home,
            "pose": [round(v, 3) for v in pose],
            "capabilities": r.get("capabilities", spec.capabilities),
            "max_linear_speed": r.get("max_linear_speed", max_lin),
            "max_angular_speed": r.get("max_angular_speed", max_ang),
            "cruise_altitude": r.get("cruise_altitude", 35.0 if spec.kind == "air" else 0.0),
        }
        if walks:
            entry["legged"] = True
            entry["ground_z"] = round(nz, 3)
        if rtype in MACHINE_TYPES:
            entry["machine"] = True
            entry["ground_z"] = round(nz, 3)
            # wide and slow to turn: keep near the ramp centreline (see missions.keep_right)
            entry.setdefault("ramp_lane_offset", float(r.get("ramp_lane_offset", MACHINE_LANE_OFFSET)))
            entry.setdefault("goal_tolerance", float(r.get("goal_tolerance", MACHINE_GOAL_TOLERANCE[rtype])))
        robots.append(entry)
    return robots


def build_world(pit: PitParams, layout: SiteLayout, robots: list[dict], out_dir: str,
                world_name: str = "open_pit_mine", step: float | None = None,
                payload: str = "light") -> dict:
    """``step``: physics step (s). Default 4 ms, or 1 ms when there are walking robots: their
    joint PD runs once per step and the model-based walker's G1 ankle gains need 1 ms. The
    RL policy gains are stable at 2 ms (mine_sim.launch.py passes that with gait:=policy)."""
    os.makedirs(os.path.join(out_dir, "meshes"), exist_ok=True)
    xs, ys, Z = heightfield(pit)
    mesh_path = os.path.abspath(os.path.join(out_dir, "meshes", "open_pit_terrain.obj"))
    tris = write_obj(mesh_path, xs, ys, Z)

    lp = layout.structures["leach_pad"]
    x_max = lp["center"][0] + lp["size"][0] / 2 + SITE_EXTENT["x_pad"]
    half = pit.half_extent

    robot_xml, bridges = [], [{
        "ros_topic_name": "/clock", "gz_topic_name": "/clock",
        "ros_type_name": "rosgraph_msgs/msg/Clock", "gz_type_name": "gz.msgs.Clock",
        "direction": "GZ_TO_ROS"}]
    legged = {}
    for r in robots:
        if r.get("legged"):
            # spawned at launch from the Unitree URDF; see robots.legged_sensors
            sensors, b = legged_sensors(r["name"], r["type"])
            legged[r["name"]] = sensors
        elif r.get("machine"):
            # spawned at launch from its URDF, which carries its own sensors
            b = machine_bridges(r["name"], r["type"])
        else:
            xml, b = robot_sdf(r["name"], r["type"], tuple(r["pose"]), payload)
            robot_xml.append(xml)
        bridges += b
    if step is None:
        step = 0.001 if legged else 0.004

    sdf = f"""<?xml version="1.0"?>
<!-- Generated by robomining_world.generate - do not edit by hand. -->
<sdf version="1.9">
<world name="{world_name}">
  <physics name="default" type="ignored">
    <max_step_size>{step}</max_step_size>
    <real_time_factor>1.0</real_time_factor>
  </physics>
  <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
  <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
  <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
  <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
    <render_engine>ogre2</render_engine>
  </plugin>
  <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
  <gravity>0 0 -9.81</gravity>
  <scene>
    <ambient>0.6 0.6 0.6 1</ambient>
    <background>0.7 0.8 0.95 1</background>
    <shadows>true</shadows>
  </scene>
  <light type="directional" name="sun">
    <cast_shadows>true</cast_shadows>
    <pose>0 0 200 0 0 0</pose>
    <diffuse>0.9 0.9 0.85 1</diffuse>
    <specular>0.2 0.2 0.2 1</specular>
    <direction>-0.4 0.3 -0.85</direction>
  </light>
  <model name="open_pit_terrain">
    <static>true</static>
    <link name="link">
      <collision name="collision"><geometry><mesh><uri>{mesh_path}</uri></mesh></geometry></collision>
      <visual name="visual"><geometry><mesh><uri>{mesh_path}</uri></mesh></geometry>{_mat(TERRAIN_COLOR)}</visual>
    </link>
  </model>
  {_ground_slabs(half, x_max)}
  {_plant(layout)}
  {_ore_samples(layout)}{_muckpile(layout)}
  {"".join(robot_xml)}
</world>
</sdf>
"""
    world_path = os.path.join(out_dir, f"{world_name}.sdf")
    with open(world_path, "w") as f:
        f.write(sdf)
    return {"world": world_path, "mesh": mesh_path, "triangles": tris, "bridges": bridges,
            "legged_sensors": legged}
