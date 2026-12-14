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



def test_close_follow_circles_round_instead_of_cutting_through():
    from robomining_fleet.control import follow_point
    # 1 m behind and 1 m above a target at the origin heading +x
    assert follow_point((-1.0, 0.0, 1.0), (0.0, 0.0, 0.0), 0.0, 1.0, 1.0) == pytest.approx((-1.0, 0.0, 1.0))
    # the target turns round, so the station is on its far side: the drone steps 45 degrees
    # round at its range instead of flying straight through it
    gx, gy, gz = follow_point((-1.0, 0.0, 1.0), (0.0, 0.0, 0.0), math.pi, 1.0, 1.0)
    assert math.hypot(gx, gy) == pytest.approx(1.0) and abs(math.atan2(gy, gx)) == pytest.approx(3 * math.pi / 4)
    # walking the drone round that way always keeps it 1 m from the target and ends behind it
    x, y = -1.0, 0.0
    for _ in range(20):
        gx, gy, _ = follow_point((x, y, 1.0), (0.0, 0.0, 0.0), math.pi, 1.0, 1.0)
        assert math.hypot(gx, gy) >= 1.0 - 1e-9
        x, y = x + 0.5 * (gx - x), y + 0.5 * (gy - y)
    assert (x, y) == pytest.approx((1.0, 0.0), abs=0.05)
    # in front of the target at 6 m: circle at 6 m rather than come straight in
    gx, gy, _ = follow_point((6.0, 0.0, 1.0), (0.0, 0.0, 0.0), 0.0, 1.0, 1.0)
    assert math.hypot(gx, gy) == pytest.approx(6.0)


def test_follow_keeps_pace_with_a_moving_target():
    from robomining_fleet.control import VelocityEstimate, feed_forward
    est = VelocityEstimate(alpha=1.0)
    est.update((0.0, 0.0, 0.0), 10.0)
    assert est.update((0.1, 0.0, 0.0), 10.005) == (0.0, 0.0, 0.0)               # burst: too soon to tell
    assert est.update((0.3, 0.0, 0.0), 10.5) == pytest.approx((0.6, 0.0, 0.0))
    assert est.update((0.3, 0.0, 0.0), 10.6) == pytest.approx((0.6, 0.0, 0.0))  # held between updates
    assert est.update((5.0, 0.0, 0.0), 11.0) == pytest.approx((2.0, 0.0, 0.0))  # capped (a jump)
    assert est.update((9.0, 0.0, 0.0), 15.0) == (0.0, 0.0, 0.0)                  # stale gap: reset
    # target walking +x at 0.6 m/s, drone facing +y: that is -x in the drone's body frame
    assert feed_forward((0.0, 0.0, 0.0), math.pi / 2, (0.6, 0.0, 0.0), 8.0) == pytest.approx((0.0, -0.6, 0.0))
    vx, vy, vz = feed_forward((8.0, 0.0, 0.0), 0.0, (0.0, 8.0, 0.0), 8.0)          # capped
    assert math.hypot(vx, vy) == pytest.approx(8.0)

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
