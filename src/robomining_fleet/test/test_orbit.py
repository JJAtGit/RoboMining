"""Kinematic check of the ground controller: it must converge, not orbit, a nearby goal.

Reproduces the e2e stall where the 3 m/s, 0.8 rad/s UGV circled a goal 3.9 m away.
"""
import math

import pytest

from robomining_fleet.control import ground_cmd


def drive(start, goal, max_lin, max_ang, seconds=60.0, dt=0.05, tol=1.0, turn_slip=0.5):
    """Integrate a unicycle that only achieves ``turn_slip`` of the commanded yaw rate,
    like a heavy skid-steer base whose wheels slide when turning."""
    x, y, yaw = start
    for _ in range(int(seconds / dt)):
        v, w, d = ground_cmd((x, y, yaw), goal, max_lin, max_ang)
        if d < tol:
            return True
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += turn_slip * w * dt
    return False


@pytest.mark.parametrize("heading", [math.radians(a) for a in range(-180, 180, 15)])
@pytest.mark.parametrize("dist", [2.0, 3.9, 6.0, 15.0])
def test_ugv_reaches_close_goal_from_any_heading(heading, dist):
    assert drive((0.0, 0.0, heading), (dist, 0.0), max_lin=3.0, max_ang=0.8)


@pytest.mark.parametrize("max_lin,max_ang", [(2.5, 2.0), (1.5, 1.5), (1.0, 1.2)])
def test_other_robots_reach_goal(max_lin, max_ang):
    for a in range(0, 360, 30):
        assert drive((0.0, 0.0, math.radians(a)), (3.0, 1.0), max_lin, max_ang)
