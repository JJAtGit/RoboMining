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
        # fade the speed in as the heading lines up (none at 0.8 rad, full by 0.4 rad):
        # stepping from turning on the spot straight to a fast arc tipped a walking Go2 over
        v *= min(1.0, (0.8 - abs(err)) / 0.4)
    return v, w, dist


def following_speed(pose, others, v: float, stop_gap: float = 4.0, slow_gap: float = 10.0,
                    half_lane: float = 2.5) -> float:
    """Cap forward speed ``v`` so a ground robot never runs into another one in its lane.

    pose = (x, y, yaw); others = [(x, y), ...] of the other moving ground robots. A robot
    counts when it is ahead and within ``half_lane`` to either side; the speed falls
    linearly from ``v`` at ``slow_gap`` to 0 at ``stop_gap``. Keep-right ramp lanes are
    2 x 2.5 m apart, so oncoming traffic in the other lane is ignored.
    """
    x, y, yaw = pose
    c, s = math.cos(yaw), math.sin(yaw)
    scale = 1.0
    for ox, oy in others:
        dx, dy = ox - x, oy - y
        ahead, side = c * dx + s * dy, -s * dx + c * dy
        if ahead <= 0.0 or abs(side) >= half_lane:
            continue
        scale = min(scale, max(0.0, (ahead - stop_gap) / (slow_gap - stop_gap)))
    return v * scale if v > 0 else v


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


def follow_point(drone, target, target_yaw, height, behind, far=10.0, swing=math.pi / 4):
    """Station for a drone following ``target`` (x, y, z): ``behind`` metres back along the
    target's heading and ``height`` metres above it. While the drone is more than ``far``
    metres from that station it keeps its altitude (never lower than the station), so it
    crosses the pit rim high and only descends once it is over the target.

    Within ``far`` of the target the drone never cuts across it to get behind (a close
    follow would fly through the robot when it turns): if the drone's bearing from the
    target is more than ``swing`` off the station's, the station moves at most ``swing``
    round the target at the drone's current range (at least ``behind``), so the drone
    circles round and only closes in once it is behind."""
    want = target_yaw + math.pi
    dx, dy = drone[0] - target[0], drone[1] - target[1]
    rng = math.hypot(dx, dy)
    radius, bearing = behind, want
    if 0.1 < rng < far:
        off = wrap(want - math.atan2(dy, dx))
        if abs(off) > swing:
            bearing = math.atan2(dy, dx) + math.copysign(swing, off)
            radius = max(behind, rng)
    gx = target[0] + radius * math.cos(bearing)
    gy = target[1] + radius * math.sin(bearing)
    gz = target[2] + height
    if math.hypot(gx - drone[0], gy - drone[1]) > far:
        gz = max(gz, drone[2])
    return gx, gy, gz


def feed_forward(cmd, yaw, vel, max_lin):
    """Add a moving target's world-frame velocity ``vel`` (vx, vy, vz) to a body-frame
    drone command ``cmd`` (vx, vy, vz) so the drone keeps pace instead of trailing its
    station by speed / gain; the sum is capped at ``max_lin``."""
    c, s = math.cos(yaw), math.sin(yaw)
    out = [cmd[0] + c * vel[0] + s * vel[1], cmd[1] - s * vel[0] + c * vel[1], cmd[2] + vel[2]]
    n = math.sqrt(sum(v * v for v in out))
    return tuple(v * max_lin / n for v in out) if n > max_lin else tuple(out)


class VelocityEstimate:
    """Smoothed velocity of a robot from its (position, time) reports. Reports can arrive
    in bursts milliseconds apart, so the velocity is measured over at least ``baseline``
    seconds and capped at ``max_speed``; a gap longer than ``max_gap`` resets it."""

    def __init__(self, baseline=0.5, alpha=0.5, max_speed=2.0, max_gap=2.0):
        self.baseline, self.alpha, self.max_speed, self.max_gap = baseline, alpha, max_speed, max_gap
        self.last, self.vel = None, (0.0, 0.0, 0.0)

    def update(self, pos, t):
        if self.last is None or t - self.last[1] > self.max_gap:
            self.last, self.vel = (tuple(pos), t), (0.0, 0.0, 0.0)
        elif t - self.last[1] >= self.baseline:
            dt = t - self.last[1]
            raw = [(pos[i] - self.last[0][i]) / dt for i in range(3)]
            n = math.sqrt(sum(r * r for r in raw))
            if n > self.max_speed:
                raw = [r * self.max_speed / n for r in raw]
            self.vel = tuple(v + self.alpha * (r - v) for v, r in zip(self.vel, raw))
            self.last = (tuple(pos), t)
        return self.vel


# the M350's gimbal limits (robomining_world.robots.GIMBAL): pitch is positive nose-down
GIMBAL_PITCH = (-0.5236, math.pi / 2)
GIMBAL_NADIR = (0.0, math.pi / 2)


def gimbal_aim(pose, yaw, target, min_dist=0.5):
    """(yaw, pitch) gimbal angles, relative to a level drone body at ``pose`` with heading
    ``yaw``, that point the camera at ``target`` (x, y, z). Yaw is 0 when the target is
    straight below (within ``min_dist``), where any yaw sees it."""
    dx, dy = target[0] - pose[0], target[1] - pose[1]
    horiz = math.hypot(dx, dy)
    gyaw = wrap(math.atan2(dy, dx) - yaw) if horiz >= min_dist else 0.0
    pitch = math.atan2(pose[2] - target[2], horiz)
    return gyaw, max(GIMBAL_PITCH[0], min(GIMBAL_PITCH[1], pitch))


def face_cmd(pose, yaw, target, max_ang, min_dist=0.5):
    """Yaw rate turning a drone at ``pose`` to look at ``target`` (planar)."""
    dx, dy = target[0] - pose[0], target[1] - pose[1]
    if math.hypot(dx, dy) < min_dist:
        return 0.0
    return max(-max_ang, min(max_ang, 1.5 * wrap(math.atan2(dy, dx) - yaw)))
