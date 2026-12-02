# SPDX-License-Identifier: Apache-2.0
"""Generates and pins the reversal-pivot golden replayed by the Rust stall-clock test."""
import json
import math
import os

from aether_pilot.safety import (
    HEADING_GATE_MAX_DEG,
    HEADING_GATE_MIN_XY_M,
    STALE_GRID_TIMEOUT_SEC,
    braking_arms_ok,
    governed_speed_limit,
    heading_gate_cap,
    is_held_target_valid,
    is_path_safe,
    is_target_safe,
    travel_heading_error,
)
from aether_pilot.smoothing import (
    cap_speed,
    clamp_acceleration,
    clamp_velocity,
    clamp_yaw_rate,
    low_pass,
)
from test_governor import (
    A_MAX,
    FLOOR_RAD,
    FULL_RAD,
    GOV_A_DT,
    GOV_A_TAU,
    GOV_A_VMAX,
    PLAN_EVERY,
    RES,
    VMAX,
    _HeadingStub,
    _node_reading,
)

GOLDEN_PATH = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        os.pardir,
        os.pardir,
        "aether_core",
        "testdata",
        "r5c6_pivot_golden.json",
    )
)

START = (0.1, 0.1, 2.05)
AHEAD = (40.1, 0.1, 2.05)
BEHIND_M = 4.0
SPEEDS = (1.0, 1.5, 2.0)
N_TICKS = 200
FLOOR_DEG = math.degrees(FLOOR_RAD)
_EMPTY = frozenset()


def _q(v):
    return round(float(v), 6)


def _reversal_fold(v0):
    veh = _HeadingStub(START, 0.0)
    pub = tuple(START)
    smoothed = tuple(START)
    last_vel = (0.0, 0.0, 0.0)
    held = tuple(START)
    pub_yaw = 0.0
    held_yaw = 0.0
    target = AHEAD
    planner_yaw = 0.0
    switched = None
    ticks = []
    for k in range(4000):
        pos = tuple(veh.pos)
        act = tuple(veh.vel)
        if switched is None and math.hypot(act[0], act[1]) >= v0:
            switched = k
            target = (pos[0] - BEHIND_M, pos[1], pos[2])
        if switched is not None:
            if len(ticks) == N_TICKS:
                break
            ticks.append([_q(pos[0]), _q(pos[1]), _q(pos[2]), _q(veh.yaw)])
        if k % PLAN_EVERY == 0 or k == switched:
            planner_yaw = math.atan2(target[1] - pos[1], target[0] - pos[0])
        cmd_ok, act_ok = braking_arms_ok(
            pos, last_vel, act, A_MAX, RES, _EMPTY, True, 0.0,
            STALE_GRID_TIMEOUT_SEC,
        )
        assert cmd_ok and act_ok
        assert is_held_target_valid(
            held, pos, RES, _EMPTY, True, 0.0, STALE_GRID_TIMEOUT_SEC,
        )
        raw, raw_yaw = target, planner_yaw
        assert is_target_safe(raw, RES, _EMPTY, True, 0.0)
        assert is_path_safe(pos, raw, RES, _EMPTY, True, 0.0, STALE_GRID_TIMEOUT_SEC)
        held, held_yaw = raw, raw_yaw
        smoothed = low_pass(smoothed, raw, GOV_A_TAU, GOV_A_DT)
        bounded = clamp_velocity(pub, smoothed, GOV_A_VMAX, GOV_A_DT)
        req = tuple((bounded[i] - pub[i]) / GOV_A_DT for i in range(3))
        speed = math.sqrt(sum(c * c for c in req))
        reading = _node_reading(pos, pub, req, _EMPTY) if speed > 0.0 else None
        v_clear = None if reading is None else governed_speed_limit(reading, A_MAX)
        v_head = heading_gate_cap(pos, raw, pub_yaw, VMAX, FULL_RAD, FLOOR_RAD)
        caps = [c for c in (v_clear, v_head) if c is not None]
        capped = cap_speed(req, min(caps)) if caps else req
        last_vel = clamp_acceleration(last_vel, capped, A_MAX, GOV_A_DT)
        pub = tuple(pub[i] + last_vel[i] * GOV_A_DT for i in range(3))
        pub_yaw = clamp_yaw_rate(pub_yaw, raw_yaw, 1.0, GOV_A_DT)
        veh.track(pub, GOV_A_DT)
        veh.track_yaw(pub_yaw, GOV_A_DT)
    assert switched is not None, f"the vehicle never reached {v0} m/s"
    assert len(ticks) == N_TICKS
    return [_q(c) for c in target], ticks


def _generate():
    cases = []
    for v0 in SPEEDS:
        target, ticks = _reversal_fold(v0)
        cases.append({"v0": v0, "target": target, "ticks": ticks})
    return {
        "about": (
            "R5C6 reversal-pivot golden: vehicle pose + yaw (ENU) per 20 Hz "
            "tick after a new commitment appears 4 m directly behind a "
            "vehicle moving at v0, under the pilot's P5 closed loop and the "
            "fitted PX4 tracking stubs. Regenerate with python3 "
            "src/aether_pilot/test/test_r5c6_pivot_golden.py"
        ),
        "generator": "src/aether_pilot/test/test_r5c6_pivot_golden.py",
        "dt": GOV_A_DT,
        "plan_every": PLAN_EVERY,
        "behind_m": BEHIND_M,
        "heading_gate_floor_deg": _q(FLOOR_DEG),
        # The Rust replay asserts the planner's copies of these two constants equal.
        "heading_gate_min_xy_m": _q(HEADING_GATE_MIN_XY_M),
        "heading_gate_max_deg": _q(HEADING_GATE_MAX_DEG),
        "cases": cases,
    }


def _dump(data):
    return json.dumps(data, indent=1, sort_keys=True) + "\n"


def test_r5c6_pivot_golden_is_the_live_fold():
    with open(GOLDEN_PATH, encoding="utf-8") as fh:
        committed = fh.read()
    assert committed == _dump(_generate()), (
        "r5c6_pivot_golden.json is stale: regenerate with "
        "python3 src/aether_pilot/test/test_r5c6_pivot_golden.py"
    )


def test_r5c6_pivot_golden_cases_are_genuine_reversals():
    data = _generate()
    dt = data["dt"]
    for case in data["cases"]:
        target = case["target"]
        ticks = case["ticks"]
        x0, y0, z0, yaw0 = ticks[0]
        dpsi0 = travel_heading_error((x0, y0, z0), target, yaw0)
        assert abs(abs(dpsi0) - math.pi) < 1e-3, dpsi0
        d = [math.dist(t[:3], target) for t in ticks]
        assert max(d) > d[0] + 1.0, "no overshoot: not the reversal case"
        errs = [travel_heading_error(t[:3], target, t[3]) for t in ticks]
        pivot = [e for e in errs if e is not None and abs(e) >= FLOOR_RAD]
        assert len(pivot) * dt >= 1.5
        assert min(d) < 1.0, "the vehicle must reach the arrival radius"


if __name__ == "__main__":
    with open(GOLDEN_PATH, "w", encoding="utf-8") as fh:
        fh.write(_dump(_generate()))
    print(f"wrote {GOLDEN_PATH}")
