import math
import pytest

from robomining_fleet.control import air_cmd, following_speed, ground_cmd, wrap, yaw_from_quat


def test_ground_turns_in_place_when_facing_away():
    v, w, d = ground_cmd((0, 0, 0), (-10, 0), 2.0, 1.0)
    assert v == 0 and abs(w) == 1.0 and d == 10


def test_ground_drives_forward_when_aligned():
    v, w, _ = ground_cmd((0, 0, 0), (10, 0), 2.0, 1.0)
    assert v == 2.0 and w == 0


def test_air_body_frame_conversion():
    # drone yawed +90 deg, target due +x in world -> body -y
    vx, vy, vz, wz, d = air_cmd((0, 0, 10), math.pi / 2, (20, 0, 10), 5.0, 1.0)
    assert abs(vx) < 1e-9 and vy < 0 and vz == 0


def test_yaw_and_wrap():
    assert yaw_from_quat(0, 0, math.sin(0.5), math.cos(0.5)) == __import__("pytest").approx(1.0)
    assert wrap(3 * math.pi) == __import__("pytest").approx(math.pi)


def test_following_speed_keeps_a_gap():
    pose = (0.0, 0.0, 0.0)  # facing +x
    assert following_speed(pose, [], 3.0) == 3.0
    assert following_speed(pose, [(20.0, 0.0)], 3.0) == 3.0           # far ahead
    assert following_speed(pose, [(7.0, 0.5)], 3.0) == pytest.approx(1.5)  # half way into the gap
    assert following_speed(pose, [(3.0, 0.0)], 3.0) == 0.0            # too close: stop
    assert following_speed(pose, [(-3.0, 0.0)], 3.0) == 3.0           # behind
    assert following_speed(pose, [(5.0, 5.0)], 3.0) == 3.0            # the other ramp lane
    assert following_speed(pose, [(5.0, 0.0)], -0.5) == -0.5          # reversing is not capped


def test_follow_point_behind_and_above():
    from robomining_fleet.control import face_cmd, follow_point
    # target at the origin heading +x: station 5 m behind (-x) and 12 m up
    assert follow_point((-5.0, 0.0, 12.0), (0.0, 0.0, 0.0), 0.0, 12.0, 5.0) == pytest.approx((-5.0, 0.0, 12.0))
    # target in the pit (z -20), drone far away at 35 m: stay high until over it
    gx, gy, gz = follow_point((100.0, 0.0, 35.0), (0.0, 0.0, -20.0), math.pi / 2, 12.0, 5.0)
    assert (gx, gy) == pytest.approx((0.0, -5.0)) and gz == 35.0
    # close: descend to the station
    assert follow_point((1.0, -5.0, 35.0), (0.0, 0.0, -20.0), math.pi / 2, 12.0, 5.0)[2] == pytest.approx(-8.0)
    assert face_cmd((0.0, 0.0), 0.0, (0.0, 10.0), 1.0) == 1.0     # target to the left: turn left
    assert face_cmd((0.0, 0.0), 0.0, (0.2, 0.0), 1.0) == 0.0      # right underneath: hold yaw


def test_ground_speed_fades_in_as_heading_lines_up():
    # heading errors just inside the turn-on-the-spot limit: no jump to a fast arc
    speeds = [ground_cmd((0, 0, 0), (10 * math.cos(e), 10 * math.sin(e)), 1.0, 1.0)[0]
              for e in (0.79, 0.7, 0.6, 0.5, 0.4, 0.2)]
    assert speeds[0] < 0.05
    assert speeds == sorted(speeds)
    assert speeds[-2] == pytest.approx(math.cos(0.4))


def test_gimbal_aim_points_camera_at_target():
    import math
    from robomining_fleet.control import GIMBAL_PITCH, gimbal_aim
    # 5 m behind and 12 m above a target dead ahead: yaw 0, pitched down atan(12/5)
    gy, gp = gimbal_aim((0, 0, 12), 0.0, (5, 0, 0))
    assert abs(gy) < 1e-9 and abs(gp - math.atan2(12, 5)) < 1e-9
    # target to the left of a drone heading +x: gimbal yaws +90 deg
    gy, _ = gimbal_aim((0, 0, 10), 0.0, (0, 5, 0))
    assert abs(gy - math.pi / 2) < 1e-9
    # heading is taken off: drone already facing the target
    gy, _ = gimbal_aim((0, 0, 10), math.pi / 2, (0, 5, 0))
    assert abs(gy) < 1e-9
    # (almost) straight below: yaw 0, pitched (almost) to nadir
    gy, gp = gimbal_aim((1, 1, 10), 2.0, (1.1, 1, 0))
    assert gy == 0.0 and abs(gp - math.pi / 2) < 0.02
    # target above the drone: clamped to the gimbal's 30 deg up-tilt
    assert gimbal_aim((0, 0, 0), 0.0, (1, 0, 10))[1] == GIMBAL_PITCH[0]
