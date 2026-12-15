import xml.etree.ElementTree as ET

import pytest

from mining_machines import actions as a
from mining_machines.kinematics import LIMITS


def test_parse_action():
    assert a.parse_action("dig:10.0") == ("dig", "", 10.0)
    assert a.parse_action("load_truck=hauler_01:12.0") == ("load_truck", "hauler_01", 12.0)
    assert a.parse_action("excavate=hauler_01*2:44.0") == ("excavate", "hauler_01*2", 44.0)
    assert a.parse_action("wave") == ("wave", "", 0.0)
    assert a.parse_excavate("hauler_01*3") == ("hauler_01", 3)
    assert a.parse_excavate("hauler_01") == ("hauler_01", 1)


def _check(frames):
    times = [f for f, _ in frames]
    assert times == sorted(times) and times[-1] == 1.0 and times[0] > 0.0
    for _, (_, boom, stick, bucket) in frames:
        for j, v in (("boom_joint", boom), ("stick_joint", stick), ("bucket_joint", bucket)):
            lo, hi = LIMITS[j]
            assert lo - 1e-9 <= v <= hi + 1e-9, (j, v)


def test_dig_stays_at_the_muckpile():
    frames = a.dig_keyframes(1.2)
    _check(frames)
    assert {q[0] for _, q in frames} == {1.2}


def test_load_lifts_before_swinging_and_comes_back():
    frames = a.load_keyframes(0.3, -2.5, 5.3, 0.3)
    _check(frames)
    (f0, first), (_, at_bed) = frames[0], frames[1]
    assert first[0] == 0.3 and at_bed[0] == -2.5          # lifts in place, then swings
    assert first[1:] == at_bed[1:]                       # already at the carry height
    assert frames[-1][1][0] == 0.3
    # the bucket tips out over the bed (positive pitch) around LOAD_RELEASE
    tipped = [f for f, q in frames if q[3] > at_bed[3] + 0.5]
    assert min(tipped) == pytest.approx(a.LOAD_RELEASE)


def test_bed_tips_and_comes_down():
    assert a.bed_angle(0.0) == 0.0 and a.bed_angle(1.0) == 0.0
    assert a.bed_angle(a.DUMP_RELEASE) > 0.9 * a.BED_UP
    assert a.bed_angle(0.6) == a.BED_UP
    assert a.bed_angle(-1) == 0.0 and a.bed_angle(2) == 0.0


def test_ore_model_matches_the_hauler_detachable_joint():
    root = ET.fromstring(a.ore_sdf("hauler_01_ore"))
    model = root.find("model")
    assert model.get("name") == "hauler_01_ore"
    link = model.find("link")
    assert link.get("name") == "ore"
    assert float(link.find("inertial/mass").text) > 0
    assert link.find("collision") is not None
