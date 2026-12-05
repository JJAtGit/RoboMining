import math

import numpy as np
import pytest

from robomining_world.geometry import PitParams, bench_surface, heightfield, ramp_centerline


@pytest.fixture
def p():
    return PitParams()


def test_derived_berm_gives_design_overall_slope(p):
    assert p.berm_width > 0
    assert math.degrees(math.atan(p.bench_height / p.bench_step)) == pytest.approx(p.overall_slope)
    assert p.rim_radius == pytest.approx(p.floor_radius + p.num_benches * p.bench_step)


def test_bench_surface_steps_by_bench_height(p):
    assert bench_surface(np.array([0.0]), p)[0] == -p.depth
    assert bench_surface(np.array([p.rim_radius + 1]), p)[0] == 0.0
    # middle of each berm sits exactly one bench height above the previous berm
    for k in range(p.num_benches):
        r = p.floor_radius + k * p.bench_step + p.face_run + p.berm_width / 2
        assert bench_surface(np.array([r]), p)[0] == pytest.approx(-p.depth + (k + 1) * p.bench_height)


def test_ramp_goes_rim_to_floor_at_design_grade(p):
    ramp = ramp_centerline(p)
    assert ramp[0, 2] == 0.0 and ramp[-1, 2] == -p.depth
    assert np.hypot(*ramp[0, :2]) == pytest.approx(p.rim_radius)
    assert np.hypot(*ramp[-1, :2]) == pytest.approx(p.floor_radius)
    horiz = np.hypot(*np.diff(ramp[:, :2], axis=0).T)
    grade = -np.diff(ramp[:, 2]) / horiz
    assert grade.max() <= p.ramp_grade + 1e-6


def test_ramp_longer_than_one_turn_is_rejected():
    with pytest.raises(ValueError):
        ramp_centerline(PitParams(num_benches=12, floor_radius=10.0))


def test_out_of_range_slope_rejected():
    with pytest.raises(ValueError):
        PitParams(overall_slope=60).validate()


def test_heightfield_ramp_is_flat_across_its_width(p):
    xs, ys, Z = heightfield(p)
    ramp = ramp_centerline(p)
    mid = ramp[len(ramp) // 2]
    ix = np.argmin(abs(xs - mid[0]))
    iy = np.argmin(abs(ys - mid[1]))
    assert Z[iy, ix] == pytest.approx(mid[2], abs=0.2)
    assert Z.min() == -p.depth and Z.max() == 0.0


def test_ramp_inner_side_has_no_sheer_drop(p):
    """Driving off the inner (downhill) ramp edge meets a sloped shoulder, not a wall."""
    xs, ys, Z = heightfield(p)
    ramp = ramp_centerline(p)
    for k in (len(ramp) // 3, len(ramp) // 2, 2 * len(ramp) // 3):
        cx, cy, cz = ramp[k]
        u = -np.array([cx, cy]) / np.hypot(cx, cy)  # towards pit centre
        prof = []
        for s in np.arange(0.0, p.ramp_width * 1.5, 0.5):
            x, y = cx + s * u[0], cy + s * u[1]
            prof.append(Z[np.argmin(abs(ys - y)), np.argmin(abs(xs - x))])
        drops = -np.diff(prof)
        assert drops.max() < 1.0, f"step of {drops.max():.2f} m at ramp sample {k}"
