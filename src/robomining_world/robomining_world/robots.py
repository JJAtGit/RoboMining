"""SDF templates for the RoboMining fleet.

These are *locomotion proxies*: each model has the real robot's footprint, mass
and sensor suite (RoboMining.pdf Phase 2 table) but moves with a simple
Gazebo controller instead of a full legged/flight controller:

* ground robots (Go2, A2, G1, UGV) - hidden differential-drive base (two driven
  wheels + two frictionless casters) driven by ``gz-sim-diff-drive-system`` so
  they follow real terrain (benches, ramp) and pivot cleanly on the spot;
* drones (M350, FlyCart 30) - gravity-free body driven by
  ``gz-sim-velocity-control-system``.

Every robot publishes world-frame odometry and uses the ROS namespace == model
name convention: all Gazebo topics are ``/<name>/...`` and bridged 1:1.

In *legged* mode (the default of mine_sim.launch.py) the Go2, A2 and G1 are not proxies:
they are left out of the world and spawned at launch from their Unitree URDFs
(src/unitree/<type>_description), with ros2_control and a walking controller that turns
the same ``cmd_vel`` into steps. ``legged_sensors`` gives them the proxy's sensor suite.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

from .unitree_skin import skin_visuals

# ------------------------------------------------------------------ specs

@dataclass
class RobotSpec:
    kind: str               # 'ground' | 'air'
    body: tuple             # collision box (x, y, z) of the mobility base
    mass: float
    color: tuple
    max_lin: float          # m/s
    max_ang: float          # rad/s
    wheel_radius: float = 0.12
    torso: tuple | None = None   # extra visual/collision volume above the base
    sensors: list = field(default_factory=list)
    capabilities: list = field(default_factory=list)


ROBOT_TYPES: dict[str, RobotSpec] = {
    # Unitree Go2: ~15 kg, 4D LiDAR, ~5 m/s max (we cap lower for safety)
    "go2": RobotSpec("ground", (0.70, 0.31, 0.25), 15.0, (0.85, 0.85, 0.85), 2.5, 2.0,
                     wheel_radius=0.10,
                     sensors=[("lidar3d", "lidar", (0.28, 0, 0.12, 0, 0, 0)), ("imu", "imu", None)],
                     capabilities=["inspect", "patrol", "map"]),
    # Unitree A2: 42 kg, dual LiDAR, 25 kg payload, IP56
    "a2": RobotSpec("ground", (0.95, 0.45, 0.30), 42.0, (0.25, 0.25, 0.28), 1.5, 1.5,
                    wheel_radius=0.14,
                    sensors=[("lidar3d", "lidar_front", (0.45, 0, 0.18, 0, 0, 0)),
                             ("lidar3d", "lidar_rear", (-0.45, 0, 0.18, 0, 0, math.pi)),
                             ("camera", "camera", (0.48, 0, 0.10, 0, 0, 0)),
                             ("imu", "imu", None)],
                    capabilities=["patrol", "inspect", "carry_light"]),
    # Unitree G1 EDU: 1.27 m, 35 kg, ~3 kg per hand
    "g1": RobotSpec("ground", (0.45, 0.40, 0.25), 35.0, (0.15, 0.15, 0.18), 1.0, 1.2,
                    wheel_radius=0.10, torso=(0.30, 0.45, 1.00),
                    sensors=[("camera", "head_camera", (0.12, 0, 1.15, 0, 0.35, 0)),
                             ("imu", "imu", None)],
                    capabilities=["sample", "manipulate"]),
    # Custom mining UGV with payload bed (diff-drive proxy base)
    "ugv": RobotSpec("ground", (3.2, 1.8, 0.8), 900.0, (0.95, 0.70, 0.05), 3.0, 0.8,
                     wheel_radius=0.45,
                     sensors=[("lidar2d", "lidar", (1.65, 0, 0.55, 0, 0, 0)),
                              ("camera", "camera", (1.62, 0, 0.75, 0, 0.1, 0)),
                              ("imu", "imu", None)],
                     capabilities=["haul"]),
    # DJI Matrice 350 RTK + Zenmuse L1-style LiDAR
    "m350": RobotSpec("air", (0.81, 0.67, 0.43), 6.5, (0.10, 0.10, 0.10), 8.0, 1.0,
                      sensors=[("lidar_down", "lidar", (0, 0, -0.25, 0, math.pi / 2, 0)),
                               ("camera_down", "camera", (0.1, 0, -0.25, 0, math.pi / 2, 0)),
                               ("imu", "imu", None)],
                      capabilities=["survey", "map", "follow"]),
    # DJI FlyCart 30: heavy-lift (30 kg) aerial transport
    "flycart30": RobotSpec("air", (2.8, 3.1, 0.9), 65.0, (0.9, 0.9, 0.9), 10.0, 0.8,
                           sensors=[("camera_down", "camera", (0.3, 0, -0.5, 0, math.pi / 2, 0)),
                                    ("imu", "imu", None)],
                           capabilities=["air_transport"]),
}

# legged robots: real Unitree models, walking (see module docstring)
LEGGED_TYPES = ("go2", "a2", "g1")
# speed caps when walking (m/s, rad/s): the policies were trained up to 1 m/s and 1 rad/s
LEGGED_SPEED = {"go2": (1.0, 1.0), "a2": (0.8, 0.8), "g1": (0.6, 0.6)}
# link the proxy's sensors attach to; poses are kept except where listed below
LEGGED_SENSOR_LINK = {"go2": "base", "a2": "base_link", "g1": "torso_link"}
LEGGED_SENSOR_POSES = {
    # G1: head camera ~1.2 m above the ground, i.e. 0.4 m above the torso_link origin
    ("g1", "head_camera"): (0.08, 0.0, 0.40, 0.0, 0.35, 0.0),
}


def legged_sensors(name: str, rtype: str) -> tuple[str, list]:
    """URDF ``<gazebo reference>`` blocks with the proxy's sensors (minus the IMU, which
    the Unitree xacro provides) and their bridges, plus the odometry and IMU bridges."""
    link = LEGGED_SENSOR_LINK[rtype]
    xml, bridges = [], [_bridge(f"/{name}/odom", "odom"), _bridge(f"/{name}/imu", "imu")]
    for kind, sname, spose in ROBOT_TYPES[rtype].sensors:
        if kind == "imu":
            continue
        spose = LEGGED_SENSOR_POSES.get((rtype, sname), spose or (0, 0, 0, 0, 0, 0))
        x, b = _sensor(name, name, kind, sname, spose)
        xml.append(x)
        bridges += b
    return f'<gazebo reference="{link}">{"".join(xml)}</gazebo>', bridges


# --------------------------------------------------------------- bridging
ROS = {
    "twist": "geometry_msgs/msg/Twist", "odom": "nav_msgs/msg/Odometry",
    "imu": "sensor_msgs/msg/Imu", "scan": "sensor_msgs/msg/LaserScan",
    "points": "sensor_msgs/msg/PointCloud2", "image": "sensor_msgs/msg/Image",
    "caminfo": "sensor_msgs/msg/CameraInfo",
}
GZ = {
    "twist": "gz.msgs.Twist", "odom": "gz.msgs.Odometry", "imu": "gz.msgs.IMU",
    "scan": "gz.msgs.LaserScan", "points": "gz.msgs.PointCloudPacked",
    "image": "gz.msgs.Image", "caminfo": "gz.msgs.CameraInfo",
}


def _bridge(topic, kind, direction="GZ_TO_ROS"):
    return {"ros_topic_name": topic, "gz_topic_name": topic,
            "ros_type_name": ROS[kind], "gz_type_name": GZ[kind], "direction": direction}


# ------------------------------------------------------------- SDF helpers

def _box_inertia(m, x, y, z):
    return (m * (y * y + z * z) / 12, m * (x * x + z * z) / 12, m * (x * x + y * y) / 12)


def _inertial(m, dims, pose="0 0 0 0 0 0"):
    ixx, iyy, izz = _box_inertia(m, *dims)
    return (f"<inertial><pose>{pose}</pose><mass>{m}</mass><inertia>"
            f"<ixx>{ixx:.4f}</ixx><iyy>{iyy:.4f}</iyy><izz>{izz:.4f}</izz>"
            f"<ixy>0</ixy><ixz>0</ixz><iyz>0</iyz></inertia></inertial>")


def _material(rgb):
    c = " ".join(f"{v:.2f}" for v in rgb)
    return f"<material><ambient>{c} 1</ambient><diffuse>{c} 1</diffuse></material>"


def _pose(p):
    return " ".join(f"{v:.4f}" for v in p)


def _sensor(name, robot, kind, sname, pose):
    t = f"/{robot}/{sname}"
    frame = f"<gz_frame_id>{robot}/{sname}</gz_frame_id>"
    if kind == "imu":
        return (f'<sensor name="{sname}" type="imu"><always_on>1</always_on>'
                f"<update_rate>100</update_rate><topic>/{robot}/imu</topic>{frame}</sensor>",
                [_bridge(f"/{robot}/imu", "imu")])
    if kind in ("lidar3d", "lidar2d", "lidar_down"):
        if kind == "lidar3d":
            h, v = (360, -math.pi, math.pi), (16, -0.26, 0.26)
        elif kind == "lidar2d":
            h, v = (540, -2.36, 2.36), (1, 0.0, 0.0)
        else:  # downward survey scanner (L1-style, 70 deg swath)
            h, v = (200, -0.61, 0.61), (16, -0.06, 0.06)
        rng_max = 100.0 if kind == "lidar_down" else 30.0
        xml = (f'<sensor name="{sname}" type="gpu_lidar"><pose>{_pose(pose)}</pose>'
               f"<always_on>1</always_on><update_rate>10</update_rate><visualize>0</visualize>"
               f"<topic>{t}</topic>{frame}<lidar><scan>"
               f"<horizontal><samples>{h[0]}</samples><min_angle>{h[1]}</min_angle>"
               f"<max_angle>{h[2]}</max_angle></horizontal>"
               f"<vertical><samples>{v[0]}</samples><min_angle>{v[1]}</min_angle>"
               f"<max_angle>{v[2]}</max_angle></vertical></scan>"
               f"<range><min>0.2</min><max>{rng_max}</max><resolution>0.01</resolution></range>"
               f"</lidar></sensor>")
        bridges = [_bridge(t, "scan")]
        if v[0] > 1:
            bridges.append(_bridge(f"{t}/points", "points"))
        return xml, bridges
    if kind in ("camera", "camera_down"):
        xml = (f'<sensor name="{sname}" type="camera"><pose>{_pose(pose)}</pose>'
               f"<always_on>1</always_on><update_rate>10</update_rate>"
               f"<topic>{t}/image</topic>{frame}<camera>"
               f"<camera_info_topic>{t}/camera_info</camera_info_topic>"
               f"<horizontal_fov>1.2</horizontal_fov><image><width>640</width>"
               f"<height>480</height><format>R8G8B8</format></image>"
               f"<clip><near>0.1</near><far>300</far></clip></camera></sensor>")
        return xml, [_bridge(f"{t}/image", "image"), _bridge(f"{t}/camera_info", "caminfo")]
    raise ValueError(f"unknown sensor kind {kind}")


# --------------------------------------------------------------- builders

def robot_sdf(name: str, rtype: str, pose: tuple) -> tuple[str, list]:
    """Return (``<model>`` SDF snippet, list of ros_gz_bridge entries)."""
    spec = ROBOT_TYPES[rtype]
    bx, by, bz = spec.body
    sensors_xml, bridges = [], []
    for kind, sname, spose in spec.sensors:
        x, b = _sensor(name, name, kind, sname, spose or (0, 0, 0, 0, 0, 0))
        sensors_xml.append(x)
        bridges += b
    bridges += [_bridge(f"/{name}/cmd_vel", "twist", "ROS_TO_GZ"), _bridge(f"/{name}/odom", "odom")]

    # Go2/A2/G1 wear the official Unitree meshes when those packages are imported
    skin = skin_visuals(rtype, spawn_height(rtype) - 0.05) if spec.kind == "ground" else None
    torso = ""
    if spec.torso:
        tx, ty, tz = spec.torso
        tp = f"0 0 {bz / 2 + tz / 2:.3f} 0 0 0"
        torso = (f'<collision name="torso_col"><pose>{tp}</pose><geometry><box><size>{tx} {ty} {tz}'
                 f"</size></box></geometry></collision>")
        if not skin:
            torso += (f'<visual name="torso_vis"><pose>{tp}</pose><geometry><box><size>{tx} {ty} {tz}'
                      f"</size></box></geometry>{_material(spec.color)}</visual>"
                      f'<visual name="head_vis"><pose>0 0 {bz / 2 + tz + 0.1:.3f} 0 0 0</pose>'
                      f"<geometry><sphere><radius>0.11</radius></sphere></geometry>"
                      f"{_material((0.6, 0.6, 0.65))}</visual>")
    # marker so the robot type is visible in the GUI
    accent = "" if skin else (f'<visual name="accent"><pose>{bx / 2 - 0.05:.3f} 0 {bz / 2:.3f} 0 0 0</pose>'
              f"<geometry><box><size>0.1 {by * 0.8:.3f} 0.02</size></box></geometry>"
              f"{_material((0.9, 0.1, 0.1))}</visual>")

    odom = (f'<plugin filename="gz-sim-odometry-publisher-system" '
            f'name="gz::sim::systems::OdometryPublisher">'
            f"<odom_frame>world</odom_frame><robot_base_frame>{name}/base_link</robot_base_frame>"
            f"<odom_topic>/{name}/odom</odom_topic><dimensions>3</dimensions>"
            f"<odom_publish_frequency>20</odom_publish_frequency></plugin>")

    if spec.kind == "air":
        base = (f'<link name="base_link"><gravity>0</gravity>{_inertial(spec.mass, spec.body)}'
                f'<collision name="col"><geometry><box><size>{bx} {by} {bz}</size></box>'
                f"</geometry></collision>"
                f'<visual name="vis"><geometry><box><size>{bx} {by} {bz * 0.4:.3f}</size></box>'
                f"</geometry>{_material(spec.color)}</visual>"
                + "".join(
                    f'<visual name="rotor_{i}"><pose>{sx * bx / 2:.3f} {sy * by / 2:.3f} '
                    f"{bz * 0.3:.3f} 0 0 0</pose><geometry><cylinder><radius>{min(bx, by) * 0.3:.3f}"
                    f"</radius><length>0.02</length></cylinder></geometry>"
                    f"{_material((0.3, 0.3, 0.3))}</visual>"
                    for i, (sx, sy) in enumerate([(1, 1), (1, -1), (-1, 1), (-1, -1)]))
                + accent + "".join(sensors_xml) + "</link>")
        ctrl = (f'<plugin filename="gz-sim-velocity-control-system" '
                f'name="gz::sim::systems::VelocityControl">'
                f"<topic>/{name}/cmd_vel</topic></plugin>")
        return (f'<model name="{name}"><pose>{_pose(pose)}</pose>{base}{ctrl}{odom}</model>',
                bridges)

    # ground robot: differential drive - two driven wheels mid-body plus two
    # frictionless caster balls front and back, so it pivots cleanly on the spot.
    # (A 4-wheel skid-steer slid sideways instead of turning in place.)
    r = spec.wheel_radius
    wz = -bz / 2 + r * 0.6  # wheel centre height relative to base centre
    wx, wy = bx * 0.38, by / 2 + 0.06
    wmass = max(0.5, spec.mass * 0.03)
    wheels, joints = [], []
    for side, sy in (("left", 1), ("right", -1)):
        link = f"wheel_{side}"
        wheels.append(
            f'<link name="{link}"><pose>0 {sy * wy:.3f} {wz:.3f} -1.5708 0 0</pose>'
            f"{_inertial(wmass, (2 * r, 2 * r, 0.08))}"
            f'<collision name="col"><geometry><cylinder><radius>{r}</radius><length>0.08</length>'
            f"</cylinder></geometry><surface><friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode>"
            f"</friction></surface></collision>"
            + ("" if skin else
               f'<visual name="vis"><geometry><cylinder><radius>{r}</radius><length>0.08</length>'
               f"</cylinder></geometry>{_material((0.05, 0.05, 0.05))}"
               f"<transparency>{0.0 if rtype == 'ugv' else 0.8}</transparency></visual>")
            + "</link>")
        joints.append(
            f'<joint name="{link}_joint" type="revolute"><parent>base_link</parent>'
            f"<child>{link}</child><axis><xyz expressed_in=\"__model__\">0 1 0</xyz></axis></joint>")
    # Casters sit slightly above the wheel line (8 deg of pitch before they touch). The
    # centre of mass is over the axle, so the drive wheels carry the weight and keep
    # traction where the meshed ramp bends; rigid casters level with the wheels
    # propped the body up on bends and lifted the wheels off the ground.
    rc = r * 0.5
    gap = wx * math.tan(math.radians(8.0))
    casters = "".join(
        f'<collision name="caster_{n}"><pose>{sx * wx:.3f} 0 {wz - r + rc + gap:.3f} 0 0 0</pose>'
        f"<geometry><sphere><radius>{rc:.3f}</radius></sphere></geometry><surface><friction>"
        f"<ode><mu>0.0</mu><mu2>0.0</mu2></ode></friction></surface></collision>"
        for n, sx in (("front", 1), ("rear", -1)))
    if rtype == "ugv":  # keep the look of a 4-wheel truck (visual only)
        casters += "".join(
            f'<visual name="wheel_vis_{n}"><pose>{sx * wx:.3f} {sy * wy:.3f} {wz:.3f} -1.5708 0 0</pose>'
            f"<geometry><cylinder><radius>{r}</radius><length>0.08</length></cylinder></geometry>"
            f"{_material((0.05, 0.05, 0.05))}</visual>"
            for n, sx, sy in (("fl", 1, 1), ("fr", 1, -1), ("rl", -1, 1), ("rr", -1, -1)))
    ctrl = (f'<plugin filename="gz-sim-diff-drive-system" name="gz::sim::systems::DiffDrive">'
            f"<left_joint>wheel_left_joint</left_joint><right_joint>wheel_right_joint</right_joint>"
            f"<wheel_separation>{2 * wy:.3f}</wheel_separation>"
            f"<wheel_radius>{r}</wheel_radius><topic>/{name}/cmd_vel</topic>"
            f"<odom_topic>/{name}/wheel_odom</odom_topic>"
            f"<frame_id>{name}/wheel_odom</frame_id><child_frame_id>{name}/base_link</child_frame_id>"
            f"<max_linear_velocity>{spec.max_lin}</max_linear_velocity>"
            f"<max_angular_velocity>{spec.max_ang}</max_angular_velocity>"
            f"<max_linear_acceleration>2.0</max_linear_acceleration></plugin>")
    bed = ""
    if rtype == "ugv":  # open payload bed for ore samples
        for nm, p, s in [("bed_floor", (-0.4, 0, bz / 2 + 0.05), (2.0, 1.7, 0.1)),
                         ("bed_l", (-0.4, 0.85, bz / 2 + 0.35), (2.0, 0.08, 0.6)),
                         ("bed_r", (-0.4, -0.85, bz / 2 + 0.35), (2.0, 0.08, 0.6)),
                         ("bed_b", (-1.4, 0, bz / 2 + 0.35), (0.08, 1.7, 0.6))]:
            ps, ss = " ".join(map(str, p)), " ".join(map(str, s))
            bed += (f'<collision name="{nm}_c"><pose>{ps} 0 0 0</pose><geometry><box><size>{ss}'
                    f'</size></box></geometry></collision><visual name="{nm}_v"><pose>{ps} 0 0 0'
                    f"</pose><geometry><box><size>{ss}</size></box></geometry>"
                    f"{_material((0.4, 0.4, 0.4))}</visual>")
    base = (f'<link name="base_link">{_inertial(spec.mass * 0.88, spec.body, f"0 0 {-bz / 4:.3f} 0 0 0")}'
            f'<collision name="col"><geometry><box><size>{bx} {by} {bz}</size></box></geometry>'
            f"</collision>"
            + (skin or f'<visual name="vis"><geometry><box><size>{bx} {by} {bz}</size></box>'
                       f"</geometry>{_material(spec.color)}</visual>")
            + f"{casters}{torso}{bed}{accent}"
            + "".join(sensors_xml) + "</link>")
    return (f'<model name="{name}"><pose>{_pose(pose)}</pose>{base}{"".join(wheels)}'
            f'{"".join(joints)}{ctrl}{odom}</model>', bridges)


def spawn_height(rtype: str) -> float:
    spec = ROBOT_TYPES[rtype]
    if spec.kind == "air":
        return spec.body[2] / 2 + 0.05
    bz, r = spec.body[2], spec.wheel_radius
    return -(-bz / 2 + r * 0.6) + r + 0.05  # wheel bottom just above ground
