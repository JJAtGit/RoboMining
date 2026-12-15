import math
import os
import xml.etree.ElementTree as ET

import pytest
import xacro

from mining_machines import kinematics as k

MACHINES = os.path.join(os.path.dirname(__file__), "..", "..")


def _urdf(rtype):
    pkg = os.path.join(MACHINES, f"mining_{rtype}_description")
    return ET.fromstring(xacro.process_file(
        os.path.join(pkg, "urdf", f"mining_{rtype}.urdf.xacro"),
        mappings={"robot_ns": "m", "controllers_yaml": "x.yaml"}).toxml())


def _origin(root, joint):
    j = root.find(f"joint[@name='{joint}']")
    return [float(v) for v in j.find("origin").get("xyz").split()]


def test_constants_match_the_urdfs():
    exc = _urdf("excavator")
    assert _origin(exc, "cab_swing_joint")[2] == pytest.approx(k.SWING_HEIGHT)
    bx, _, bz = _origin(exc, "boom_joint")
    assert (bx, bz) == pytest.approx(k.BOOM_PIVOT)
    sx, _, sz = _origin(exc, "stick_joint")
    assert (sx, sz) == pytest.approx(k.BOOM)
    kx, _, kz = _origin(exc, "bucket_joint")
    assert (kx, kz) == pytest.approx(k.STICK)
    for j, (lo, hi) in k.LIMITS.items():
        lim = exc.find(f"joint[@name='{j}']/limit")
        assert (float(lim.get("lower")), float(lim.get("upper"))) == pytest.approx((lo, hi))

    hau = _urdf("hauler")
    wheels = {j.get("name"): _origin(hau, j.get("name")) for j in hau.findall("joint")
              if "wheel" in j.get("name")}
    assert wheels["rear_left_wheel_joint"][0] == pytest.approx(-k.HAULER_REAR_AXLE)
    assert abs(wheels["front_left_wheel_joint"][1] - wheels["front_right_wheel_joint"][1]) == \
        pytest.approx(k.HAULER_TRACK)
    lim = hau.find("joint[@name='articulation_joint']/limit")
    assert float(lim.get("upper")) == pytest.approx(k.HAULER_MAX_ARTICULATION)


@pytest.mark.parametrize("r,z", [(4.2, 3.0), (6.0, 2.6), (5.6, 1.6), (5.0, 2.0), (5.3, 4.5)])
def test_arm_ik_reaches_the_working_poses(r, z):
    boom, stick, err = k.arm_ik(r, z)
    assert err < 0.05
    lo, hi = k.LIMITS["boom_joint"]
    assert lo <= boom <= hi
    lo, hi = k.LIMITS["stick_joint"]
    assert lo <= stick <= hi
    pivot, _ = k.arm_fk(boom, stick)
    assert math.dist(pivot, (r, z)) == pytest.approx(err, abs=1e-6)


def test_arm_ik_reports_out_of_reach():
    assert k.arm_ik(9.0, 0.5)[2] > 1.0


def test_bucket_for_pitch_holds_the_absolute_angle():
    lo, hi = k.LIMITS["bucket_joint"]
    for boom, stick in [(-0.9, 0.5), (-0.2, 0.0), (0.3, 1.5)]:
        b = k.bucket_for_pitch(boom, stick, -1.0)
        if lo < b < hi:
            assert boom + stick + b == pytest.approx(-1.0)
        else:  # clamped at a joint limit
            assert b in (lo, hi)


def test_swing_to_takes_the_short_way_round():
    # excavator at the origin facing +x: a target on +y is a quarter turn left
    assert k.swing_to((0, 0), 0.0, (0, 5)) == pytest.approx(math.pi / 2)
    # facing +y, target on +x: a quarter turn right
    assert k.swing_to((0, 0), math.pi / 2, (5, 0)) == pytest.approx(-math.pi / 2)
    # the continuous swing joint stays near where it is rather than unwinding
    assert k.swing_to((0, 0), 0.0, (0, 5), current=2 * math.pi) == pytest.approx(2.5 * math.pi)


def test_hauler_bed_follows_the_rear_body():
    assert k.hauler_bed_xy((0, 0), 0.0, 0.0) == pytest.approx((k.HAULER_BED_CENTRE, 0.0))
    x, y = k.hauler_bed_xy((10, 0), 0.0, 0.5)   # rear body turned left: bed swings right
    assert x < 10 and y < 0
    assert math.dist((x, y), (10, 0)) == pytest.approx(abs(k.HAULER_BED_CENTRE))


def test_articulation_gives_the_asked_yaw_rate():
    for v, w in [(3.0, 0.2), (2.0, -0.3), (1.0, 0.1)]:
        g = k.articulation_for(v, w)
        yaw = v * math.sin(g) / (k.HAULER_FRONT_AXLE * math.cos(g) + k.HAULER_REAR_AXLE)
        assert yaw == pytest.approx(w, rel=1e-6)
        assert math.copysign(1, g) == math.copysign(1, w)
    assert abs(k.articulation_for(1.0, 5.0)) <= k.HAULER_MAX_ARTICULATION + 1e-9


def test_hauler_wheels_agree_with_the_frame():
    """Each wheel rolls at its own distance from the turn centre: wheels speeds that
    disagree with the frame's geometry fight each other and the truck stalls."""
    r, t = k.HAULER_WHEEL_RADIUS, k.HAULER_TRACK
    g, (fl, fr, rl, rr) = k.hauler_drive(2.0, 0.2)
    w = (fr - fl) * r / t                              # front body yaw rate from its wheels
    assert w == pytest.approx(0.2, rel=1e-6)
    assert (rr - rl) * r / t == pytest.approx(w)       # both bodies turn together
    assert (fl + fr) / 2 * r == pytest.approx(2.0)
    # the rear axle runs on a different radius: (b cos g + a) / (a cos g + b)
    a, b = k.HAULER_FRONT_AXLE, k.HAULER_REAR_AXLE
    assert (rl + rr) / 2 * r == pytest.approx(2.0 * (b * math.cos(g) + a) / (a * math.cos(g) + b))


def test_hauler_creeps_round_on_full_lock_instead_of_spinning():
    g, wheels = k.hauler_drive(0.0, 0.5)
    assert g == pytest.approx(k.HAULER_MAX_ARTICULATION)
    assert all(wh > 0 for wh in wheels)                # forward, never in opposite directions
    g, wheels = k.hauler_drive(0.0, -0.5)
    assert g == pytest.approx(-k.HAULER_MAX_ARTICULATION)
    # wheel speeds follow the angle the frame really has while it is still steering
    _, still = k.hauler_drive(0.0, 0.5, actual=0.0)
    assert len(set(round(x, 9) for x in still)) == 1
    assert k.hauler_drive(0.0, 0.0) == (0.0, (0.0, 0.0, 0.0, 0.0))
