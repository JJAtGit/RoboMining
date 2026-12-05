import math

from robomining_fleet.control import air_cmd, ground_cmd, wrap, yaw_from_quat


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
