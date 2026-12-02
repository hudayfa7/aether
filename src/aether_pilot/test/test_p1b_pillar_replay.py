# SPDX-License-Identifier: Apache-2.0
"""Replays a recorded pillar strike through AetherPilot.tick; tests the hover-hold stop."""
import functools
import hashlib
import json
import math
import os

import pytest

from aether_pilot.geometry import enu_to_ned_position
from aether_pilot.safety import BRAKE_SHED_TIMEOUT_S, VOXEL_RESOLUTION, world_to_voxel_cell
from test_governor import _Px4TrackingStub
from test_r5c6_refusal import _Harness, _wall, pilot_node  # noqa: F401 (fixture)

_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "p1b_pillar.json")
ROTOR_REACH_M = 0.386  # x500 centre to rotor tip
# Stay over 0.5 m from the surface above 0.3 m/s, plus 0.05 m model margin.
NEAR_M, SLOW_M_S = 0.55, 0.3
HORIZON_S = 16.0
REEMIT_S = 0.333


@functools.lru_cache(maxsize=1)
def _load():
    with open(_FIXTURE, "r", encoding="utf-8") as fh:
        fx = json.load(fh)
    canon = json.dumps({"cases": fx["cases"]}, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canon.encode()).hexdigest() == fx["content_sha256"], "fixture checksum"
    assert fx["schema"] == "aether-pilot-p1b-pillar/1" and fx["resolution"] == VOXEL_RESOLUTION
    return fx["cases"]


def _replay(module, keep_until):
    c = _load()
    w = c["W"]
    h = _Harness(module)
    try:
        setpoints = []
        h.node.pub_setpoint.publish = setpoints.append
        veh = _Px4TrackingStub(c["vehicle_enu"])
        veh.vel = list(c["vehicle_vel_enu"])
        h.clock.ns = int(round(w * 1e9))

        def odom():
            h.odom(tuple(veh.pos), vel_enu=tuple(veh.vel))

        def send(row):
            h.target(tuple(row[1:4]))
            # Harness sends yaw 0; the heading gate needs the flown yaw.
            ned = h.node.target_ned
            h.node.target_ned = (ned[0], ned[1], ned[2], math.remainder(math.pi / 2 - row[4], 2 * math.pi))

        rows = [r for r in c["targets"] if r[0] <= min(keep_until, c["t_end"])]
        held = [r for r in rows if r[0] <= w][-1]
        pending = [r for r in rows if r[0] > w]
        cells = {tuple(x) for x in c["grid_base"]["cells"]}
        deltas = list(c["grid_deltas"])
        h.grid(cells)
        odom()
        h.node.ascent_released = True
        send(held)
        hold = enu_to_ned_position(*held[1:4])
        h.node.last_safe_target_pos = hold
        h.node.last_safe_target_yaw = h.node.target_ned[3]
        h.node.held_planner_target = (tuple(held[1:4]), hold)
        h.node.smoothed_pos = hold
        h.node.last_published_pos = tuple(c["setpoint_ned"])
        h.node.last_velocity = tuple(c["setpoint_vel_ned"])
        h.node.smoothed_yaw = c["setpoint_yaw_ned"]
        h.node.prev_tick_sec = w - 0.05
        last, out = held, []
        while h.clock.ns * 1e-9 < w + HORIZON_S:
            t = h.clock.ns * 1e-9 + 0.05
            while deltas and deltas[0]["t"] <= t:
                d = deltas.pop(0)
                cells = (cells - {tuple(x) for x in d["remove"]}) | {tuple(x) for x in d["add"]}
                h.grid(cells)
            if pending and pending[0][0] <= t:
                last = pending.pop(0)
                send(last)
            elif not pending and t - last[0] >= REEMIT_S:
                last = [t] + list(last[1:])
                send(last)
            odom()
            h.tick()
            sp = setpoints[-1].position
            veh.track(enu_to_ned_position(float(sp[0]), float(sp[1]), float(sp[2])), 0.05)
            px, py, r = c["pillar_map"]
            out.append((t, math.hypot(veh.pos[0] - px, veh.pos[1] - py) - r, math.sqrt(sum(v * v for v in veh.vel))))
        return out
    finally:
        h.node.destroy_node()


def _fast_near(trace):
    return [(round(t - 1796051969.414, 2), round(d, 3), round(v, 2)) for t, d, v in trace if d < NEAR_M and v > SLOW_M_S]


def test_p1b_pillar_replay_parent_strikes_child_clears(pilot_node, monkeypatch):
    flown_end, goal_kept = 1796052185.10, 1796052184.80
    for keep in (flown_end, goal_kept):
        trace = _replay(pilot_node, keep)
        assert min(d for _, d, _ in trace) > ROTOR_REACH_M + 0.1, keep
        assert _fast_near(trace) == [], (keep, _fast_near(trace))

    def parent_hover_hold(self, now_sec):
        self.held_planner_target = None
        self.last_safe_target_pos = self.current_ned
        self.last_safe_target_yaw = self.smoothed_yaw

    monkeypatch.setattr(pilot_node.AetherPilot, "_hover_hold", parent_hover_hold)
    monkeypatch.setattr(pilot_node.AetherPilot, "_release_replaced_target", lambda self, now_sec: None)
    monkeypatch.setattr(pilot_node, "proximity_speed_limit", lambda *a, **k: None)
    trace = _replay(pilot_node, flown_end)
    strike = next((t, d, v) for t, d, v in trace if d < ROTOR_REACH_M)
    assert strike[2] > 1.0 and abs(strike[0] - 1796051969.414 - 215.5) < 0.3, strike


def test_safety_refusal_while_moving_stops_and_sheds_momentum(pilot_node):
    start, target = (0.1, 0.1, 2.05), (0.1, 4.1, 2.05)
    pose = enu_to_ned_position(*start)
    wall = _wall([world_to_voxel_cell((1.3, 0.0, 0.0), VOXEL_RESOLUTION)[0]], range(-6, 7), range(6, 15))
    for settle in ("slow", "timeout"):
        h = _Harness(pilot_node)
        try:
            setpoints = []
            h.node.pub_setpoint.publish = setpoints.append
            h.odom(start)
            h.node.ascent_released = True
            h.grid(set())
            h.target(target)
            h.tick()
            assert h.node.held_planner_target is not None, "premise: accepted"
            h.node.last_published_pos = enu_to_ned_position(0.1, 1.6, 2.05)
            h.node.last_velocity = enu_to_ned_position(0.0, 2.0, 0.0)
            h.grid(wall)
            h.odom(start, vel_enu=(1.0, 0.0, 0.0))
            h.tick()
            sp = tuple(float(x) for x in setpoints[-1].position)
            assert sp == pytest.approx(pose, abs=1e-5), "the setpoint stops at the pose"
            held_pose = h.node.last_safe_target_pos
            assert held_pose == pytest.approx(pose, abs=1e-5)
            n_shed = int(round(BRAKE_SHED_TIMEOUT_S / 0.05))
            for k in range(n_shed + 2):
                h.odom(start, vel_enu=(0.0, 0.1 if (settle == "slow" and k == 5) else 0.5, 0.0))
                h.target(target)
                h.tick()
                accepted = h.node.held_planner_target is not None
                if settle == "slow":
                    assert accepted == (k >= 5), k
                elif k + 1 != n_shed:  # the shed began k + 1 ticks ago
                    assert accepted == (k + 1 > n_shed), k
                if not accepted:
                    assert h.node.last_safe_target_pos == held_pose
                    sp = tuple(float(x) for x in setpoints[-1].position)
                    assert sp == pytest.approx(pose, abs=1e-5), k
        finally:
            h.node.destroy_node()


def test_refused_replacement_target_is_not_flown(pilot_node):
    start, a, b, c = (0.1, 0.1, 2.05), (4.1, 0.1, 2.05), (0.1, 4.1, 2.05), (-3.9, 0.1, 2.05)
    pose = enu_to_ned_position(*start)
    h = _Harness(pilot_node)
    try:
        setpoints = []
        h.node.pub_setpoint.publish = setpoints.append
        h.odom(start)
        h.node.ascent_released = True
        h.grid(set())
        h.target(a)
        h.tick()
        assert h.node.held_planner_target is not None, "premise: A accepted"
        h.grid(_wall(range(-6, 7), [world_to_voxel_cell((0.0, 2.1, 0.0), VOXEL_RESOLUTION)[1]], range(6, 15)))
        for _ in range(10):
            h.target(b)
            h.odom(start)
            h.tick()
            assert h.node.last_safe_target_pos == pytest.approx(pose, abs=1e-5)
            sp = tuple(float(x) for x in setpoints[-1].position)
            assert sp == pytest.approx(pose, abs=1e-3), "never toward A"
        assert [(r.pose.position.x, r.pose.position.y) for r in h.refusals][0] == pytest.approx(b[:2])
        h.target(c)
        h.odom(start)
        h.tick()
        assert h.node.last_safe_target_pos == pytest.approx(enu_to_ned_position(*c), abs=1e-6)
    finally:
        h.node.destroy_node()
