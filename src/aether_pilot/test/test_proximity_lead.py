# SPDX-License-Identifier: Apache-2.0
"""The proximity cap slows the vehicle, not only the setpoint."""
import functools
import hashlib
import json
import math
import os

from aether_pilot.geometry import enu_to_ned_position
from aether_pilot.safety import VOXEL_RESOLUTION, proximity_speed_limit
import test_p1b_pillar_replay as p1b
from test_governor import _Px4TrackingStub
from test_r5c6_refusal import _Harness, _wall, pilot_node  # noqa: F401 (fixture)

_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "p1c_s43b_pillar.json")
START, TARGET = (-3.9, 0.1, 2.05), (9.1, 0.1, 2.05)
PASS_S = 10.0
# A_SHED: deceleration (m/s^2) allowed once the cap is in force; TOL: speed tolerance (m/s).
A_SHED, TOL = 1.0, 0.15


@functools.lru_cache(maxsize=1)
def _load_s43b():
    with open(_FIXTURE, "r", encoding="utf-8") as fh:
        fx = json.load(fh)
    canon = json.dumps({"cases": fx["cases"]}, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canon.encode()).hexdigest() == fx["content_sha256"], "fixture checksum"
    assert fx["schema"] == "aether-pilot-p1b-pillar/1" and fx["resolution"] == VOXEL_RESOLUTION
    return fx["cases"]


def _fly(module, cells):
    h = _Harness(module)
    try:
        setpoints = []
        h.node.pub_setpoint.publish = setpoints.append
        veh = _Px4TrackingStub(START)
        h.grid(cells)
        h.node.ascent_released = True
        out = []
        for _ in range(int(PASS_S / 0.05)):
            h.odom(tuple(veh.pos), vel_enu=tuple(veh.vel))
            h.target(TARGET)
            h.tick()
            sp = tuple(float(c) for c in setpoints[-1].position)
            lead = math.dist(enu_to_ned_position(*sp), veh.pos)
            veh.track(enu_to_ned_position(*sp), 0.05)
            cap = proximity_speed_limit(tuple(veh.pos), 2.0, VOXEL_RESOLUTION, cells, True, 0.0)
            out.append((sp, lead, cap, math.sqrt(sum(v * v for v in veh.vel))))
        return out
    finally:
        h.node.destroy_node()


def _worst_excess(trace):
    env, worst = None, -math.inf
    for _, _, cap, v in trace:
        if cap is None:
            env = None
            continue
        env = max(cap, v) if env is None else max(cap, env - A_SHED * 0.05)
        worst = max(worst, v - env)
    return worst


def test_s43b_pillar_pass_replay_slows_at_the_pillar(pilot_node, monkeypatch):
    lead_time = pilot_node.LEAD_TIME_S
    monkeypatch.setattr(p1b, "_load", _load_s43b)
    closest = {}
    for name, lt in (("fixed", lead_time), ("parent", math.inf)):
        monkeypatch.setattr(pilot_node, "LEAD_TIME_S", lt)
        closest[name] = min(p1b._replay(pilot_node, _load_s43b()["t_end"]), key=lambda r: r[1])
    _, d_fix, v_fix = closest["fixed"]
    _, d_parent, v_parent = closest["parent"]
    assert v_parent > 1.0, closest
    assert v_fix <= 0.5, closest
    assert d_fix >= d_parent and d_fix > p1b.ROTOR_REACH_M, closest


def test_vehicle_speed_follows_the_proximity_cap_past_a_mapped_pillar(pilot_node, monkeypatch):
    pillar = _wall(range(20, 24), range(3, 7), range(0, 21))
    fixed = _fly(pilot_node, pillar)
    assert sum(cap is not None for _, _, cap, _ in fixed) > 20, "premise: the cap is in force"
    assert _worst_excess(fixed) <= TOL, _worst_excess(fixed)
    monkeypatch.setattr(pilot_node, "LEAD_TIME_S", math.inf)
    assert _worst_excess(_fly(pilot_node, pillar)) > 0.4


def _coast_setpoint(module):
    h = _Harness(module)
    try:
        setpoints = []
        h.node.pub_setpoint.publish = setpoints.append
        h.grid(_wall(range(20, 24), range(3, 7), range(0, 21)))
        h.node.ascent_released = True
        h.odom((3.6, 0.1, 2.05))
        h.tick()
        h.odom((4.4, 0.1, 2.05), vel_enu=(1.0, 0.0, 0.0))
        h.tick()
        return enu_to_ned_position(*(float(c) for c in setpoints[-1].position))
    finally:
        h.node.destroy_node()


def test_setpoints_away_from_obstacles_are_the_parents(pilot_node, monkeypatch):
    pillar = _wall(range(20, 24), range(8, 12), range(0, 21))
    fixed = _fly(pilot_node, pillar)
    fixed_coast = _coast_setpoint(pilot_node)
    assert all(cap is None for _, _, cap, _ in fixed), "premise: no cap anywhere"
    assert max(lead for _, lead, _, _ in fixed) > 1.0, "premise: a lead to pull in"
    assert math.dist(fixed_coast, (4.4, 0.1, 2.05)) > 0.5, fixed_coast
    monkeypatch.setattr(pilot_node, "LEAD_TIME_S", math.inf)
    parent = _fly(pilot_node, pillar)
    assert [sp for sp, _, _, _ in fixed] == [sp for sp, _, _, _ in parent]
    assert fixed_coast == _coast_setpoint(pilot_node)
