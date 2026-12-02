# SPDX-License-Identifier: Apache-2.0
"""Closed-loop replay of two recorded wall contacts under the planner's recenter margin."""
import functools
import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field

import pytest

from aether_pilot.cli import build_arg_parser
from aether_pilot.safety import (
    GOV_LOOKAHEAD_M,
    STALE_GRID_TIMEOUT_SEC,
    braking_arms_ok,
    governed_speed_limit,
    governor_horizon,
    heading_gate_cap,
    is_held_target_valid,
    is_path_safe,
    is_target_safe,
)
from aether_pilot.smoothing import (
    cap_speed,
    clamp_acceleration,
    clamp_velocity,
    clamp_yaw_rate,
    low_pass,
)
from test_governor import A_MAX, FLOOR_RAD, FULL_RAD, VMAX, _HeadingStub

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_FIXTURE = os.path.join(_TEST_DIR, "fixtures", "h1bp_view_margin.json")
_SRC = os.path.normpath(os.path.join(_TEST_DIR, os.pardir, os.pardir))
_PLANNER_RS = os.path.join(_SRC, "aether_core", "src", "planner.rs")
_LAUNCH_DIR = os.path.join(_SRC, "aether_ros_bridge", "launch")

# The recenter margin the fixture was flown under; the validity tests replay it.
FLOWN_RECENTER_MARGIN = 0.2
DT = 0.05
TAU = 0.2
YAW_RATE = 1.0
HORIZON_S = 6.0
# The planner pose lags the vehicle by this long (cloud lag).
POSE_LAG_S = 0.3
# Delay from the recenter instant to the first post-recenter grid at the pilot.
GRID_LAG_S = 0.07
FLOWN_CLEARANCE_FLOOR_M = 0.84
# A goal-kept row's floor is its goal's own clearance minus this.
GOAL_KEPT_ALLOWANCE_M = 0.1
# The judge's uncorroborated contact distance.
CONTACT_M = 0.25
VIEW_MARGIN_DERIVATION_V_MAX = 2.0


@functools.lru_cache(maxsize=1)
def load_fixture():
    with open(_FIXTURE, "r", encoding="utf-8") as fh:
        fx = json.load(fh)
    canon = json.dumps({"cases": fx["cases"], "solids": fx["solids"]}, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canon.encode()).hexdigest() == fx["content_sha256"], "fixture content checksum"
    assert fx["schema"] == "aether-pilot-h1bp-view-margin/2"
    assert fx["resolution"] == 0.2 and fx["window_dims_m"] == [20.0, 20.0, 10.0]
    return fx


def _cells(flat):
    return [tuple(flat[i:i + 3]) for i in range(0, len(flat), 3)]


@functools.lru_cache(maxsize=4)
def _grids(tag):
    g = load_fixture()["cases"][tag]["grids"]
    cur = set(_cells(g["base"]))
    out = [(g["t"][0], frozenset(cur))]
    for t, d in zip(g["t"][1:], g["deltas"]):
        cur -= set(_cells(d["rem"]))
        cur |= set(_cells(d["add"]))
        out.append((t, frozenset(cur)))
    return tuple(out)


def planner_recenter_margin():
    if not os.path.exists(_PLANNER_RS):
        pytest.skip("the aether_core source tree is not beside this package")
    src = open(_PLANNER_RS, "r", encoding="utf-8").read()

    def const(name):
        m = re.search(r"\nconst " + name + r": f32 = ([0-9.]+);", src)
        return None if m is None else float(m.group(1))

    xy, z, uniform = const("RECENTER_MARGIN_XY"), const("RECENTER_MARGIN_Z"), const("RECENTER_MARGIN")
    if xy is None and z is None:
        assert uniform is not None, "planner.rs declares no recenter margin"
        return uniform, uniform
    assert xy is not None and z is not None and uniform is None, "a half-split recenter margin"
    return xy, z


def needs_recenter(pose, origin, dims, xy_frac, z_frac):
    fr = (xy_frac, xy_frac, z_frac)
    return any(
        (pose[i] - origin[i]) < dims[i] * fr[i] or (origin[i] + dims[i] - pose[i]) < dims[i] * fr[i]
        for i in range(3)
    )


def edge_distance_xy(pose, origin, dims):
    return min(min(pose[i] - origin[i], origin[i] + dims[i] - pose[i]) for i in range(2))


def recenter_cycle(case, dims, xy_frac, z_frac):
    o = case["window_old_origin"]
    inside = [needs_recenter(p, o, dims, xy_frac, z_frac) for p in case["plan_poses"]]
    assert any(inside), "the margin never fires on the stored cycles"
    k = inside.index(True)
    assert case["schedule"][k][0] >= case["W"], (
        f"the margin fires at a stored cycle before the replay start "
        f"(t_sw{case['schedule'][k][0] - case['T_SW']:+.2f}): outside the fixture's range (xy <= 0.30)"
    )
    return k


def _round_away(v):
    """Rust's f32::round: half away from zero (Python's round is half-even)."""
    return math.copysign(math.floor(abs(v) + 0.5), v)


def recentred_origin(origin, pose, dims, res):
    return [origin[i] + _round_away((pose[i] - dims[i] / 2.0 - origin[i]) / res) * res for i in range(3)]


def epoch_recenters(case, dims, res, xy_frac, z_frac):
    pre = case["epoch_poses"][1:]
    origin = list(case["window_old_origin"])
    fired, windows = [], []
    for i, p in enumerate(pre + case["plan_poses"]):
        if needs_recenter(p, origin, dims, xy_frac, z_frac):
            origin = recentred_origin(origin, p, dims, res)
            fired.append(i - len(pre))
        if i >= len(pre):
            windows.append(tuple(origin))
    return fired, windows


def contact_face(fx, tag):
    c = fx["cases"][tag]
    s = next(s for s in fx["solids"] if s[0] == c["contact_solid"])
    assert s[1] == "box", s
    woff = c["world_offset"]
    g = [c["goal"][q] + woff[q] for q in range(3)]
    w = [min(max(g[q], s[2 + q] - s[5 + q]), s[2 + q] + s[5 + q]) for q in range(3)]
    return [w[q] - woff[q] for q in range(3)]


def window_holds(origin, point, dims, slack):
    return all(origin[i] + slack <= point[i] <= origin[i] + dims[i] - slack for i in range(3))


@dataclass
class EpochCheck:
    kind: str
    k_replay: int
    fired: list
    k_held: int  # the epoch's windows hold the contact face from this stored cycle on


def replay_vs_epoch(fx, tag, xy_frac, z_frac):
    c = fx["cases"][tag]
    dims, res = fx["window_dims_m"], fx["resolution"]
    k = recenter_cycle(c, dims, xy_frac, z_frac)
    fired, windows = epoch_recenters(c, dims, res, xy_frac, z_frac)
    assert fired, f"{tag}: the rule never fires in the epoch"
    assert fired[0] == k or fired[0] < 0, (tag, fired, k)
    face = contact_face(fx, tag)
    held = [window_holds(w, face, dims, res) for w in windows]
    k_held = len(held)
    while k_held > 0 and held[k_held - 1]:
        k_held -= 1
    kind = "history" if fired[0] == k else "stand-in"
    assert k_held <= k, (
        f"{tag} at xy {xy_frac}: a {kind} replay that is not conservative -- the epoch's windows hold "
        f"{c['contact_solid']} only from stored cycle {k_held}, the replay recentres at {k} "
        f"(epoch recentres {fired})"
    )
    return EpochCheck(kind, k, fired, k_held)


def _triple(p):
    return tuple(round(float(x), 2) for x in p)


def _mag(v):
    return math.sqrt(sum(x * x for x in v))


def _distance_to_solid(s, x, y, z):
    _, kind, cx, cy, cz, hx, hy, hz = s
    dz = max(abs(z - cz) - hz, 0.0)
    if kind == "box":
        dx = max(abs(x - cx) - hx, 0.0)
        dy = max(abs(y - cy) - hy, 0.0)
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    dr = max(math.hypot(x - cx, y - cy) - hx, 0.0)
    return math.hypot(dr, dz)


def goal_clearance(fx, tag):
    c = fx["cases"][tag]
    woff = c["world_offset"]
    g = [c["goal"][q] + woff[q] for q in range(3)]
    return min((_distance_to_solid(s, *g), s[0]) for s in fx["solids"])


def row_floor(fx, tag, keep_goal):
    if not keep_goal:
        return FLOWN_CLEARANCE_FLOOR_M
    return goal_clearance(fx, tag)[0] - GOAL_KEPT_ALLOWANCE_M


@dataclass
class Replay:
    dmin: float
    dmin_solid: str
    dmin_t_sw: float
    shift_s: float
    recenter_k: int
    events: list = field(default_factory=list)


def replay(fx, tag, xy_frac, z_frac, keep_goal=False):
    c = fx["cases"][tag]
    dims = fx["window_dims_m"]
    res = fx["resolution"]
    sched = c["schedule"]
    W, T_SW, T_GRID = c["W"], c["T_SW"], c["T_GRID"]
    goal = tuple(c["goal"])
    woff = c["world_offset"]
    solids = fx["solids"]

    k_flown = next(i for i, r in enumerate(sched) if r[0] >= T_SW)
    k = recenter_cycle(c, dims, xy_frac, z_frac)
    shift = sched[k][0] - sched[k_flown][0]
    t_rc_nominal = T_GRID - GRID_LAG_S + shift
    t_switch = T_SW + shift

    grids = _grids(tag)
    pre_grids = [g for g in grids if g[0] < T_GRID]
    post_grids = [g for g in grids if g[0] >= T_GRID]
    t_flown = sched[k_flown][0]
    pre_rows = [(r[0], tuple(r[1:4]), r[4]) for r in sched if r[0] < t_flown]
    post_rows = [(r[0] + shift, tuple(r[1:4]), r[4]) for r in sched if r[0] >= t_flown]

    state = {"recentered": False, "t_rc": None}

    def grid_at(t):
        if not state["recentered"]:
            cur = pre_grids[0][1]
            for tg, cells in pre_grids:
                if tg <= t:
                    cur = cells
            return cur
        cur = pre_grids[-1][1]
        for tg, cells in post_grids:
            if (tg - T_GRID) <= (t - state["t_rc"]) - GRID_LAG_S + 1e-9:
                cur = cells
        return cur

    init = c["init"]
    veh = _HeadingStub(tuple(init["pos"]), init["yaw"])
    veh.vel = list(init["vel"])
    pub = tuple(init["setpoint"])
    last_vel = tuple(init["setpoint_vel"])
    pub_yaw = init["setpoint_yaw"]
    cur = [r for r in pre_rows if r[0] <= W][-1]
    smoothed = cur[1]
    held, held_yaw, held_planner = cur[1], cur[2], cur[1]
    latched = set()
    events = []
    best = (float("inf"), None, None)
    hist = []
    for n in range(int(HORIZON_S / DT)):
        t = W + n * DT
        pos = tuple(veh.pos)
        act = tuple(veh.vel)
        hist.append((t, pos))
        pp = min(hist, key=lambda h: abs(h[0] - (t - POSE_LAG_S)))[1]
        if not state["recentered"] and t >= t_rc_nominal:
            state["recentered"] = True
            state["t_rc"] = t
            events.append((round(t - T_SW, 2), "recenter", round(shift, 3)))
        occ = grid_at(t)
        rows = [r for r in pre_rows if r[0] <= t + 1e-9 and r[0] < t_switch]
        rows += [r for r in post_rows if r[0] <= t + 1e-9]
        e_p, e_y = rows[-1][1], rows[-1][2]
        if keep_goal and t >= t_switch:
            e_p = goal
            e_y = math.atan2(goal[1] - pp[1], goal[0] - pp[0])
        cmd_ok, act_ok = braking_arms_ok(pos, last_vel, act, A_MAX, res, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC)
        brake_ok = cmd_ok and act_ok
        valid = is_held_target_valid(held, pos, res, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC)
        if not (valid and brake_ok):
            if held_planner is not None:
                cause = "geometry" if not valid else ("braking cmd" if not cmd_ok else "braking actual")
                events.append((round(t - T_SW, 2), "invalidated " + cause, _triple(held), _triple(pos)))
                if not valid:
                    latched.add(_triple(held))
            held, held_yaw, held_planner = pos, pub_yaw, None
        raw, raw_yaw = e_p, e_y
        if not is_target_safe(raw, res, occ, True, 0.0):
            raw, raw_yaw = held, held_yaw
        elif not is_path_safe(pos, raw, res, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC):
            raw, raw_yaw = held, held_yaw
        elif not brake_ok:
            raw, raw_yaw = held, held_yaw
        elif _triple(raw) in latched:
            raw, raw_yaw = held, held_yaw
        else:
            if _triple(raw) != _triple(held):
                events.append((round(t - T_SW, 2), "accepted", _triple(raw), _triple(pos)))
            held, held_yaw, held_planner = raw, raw_yaw, raw
        smoothed = low_pass(smoothed, raw, TAU, DT)
        bounded = clamp_velocity(pub, smoothed, VMAX, DT)
        req = tuple((bounded[q] - pub[q]) / DT for q in range(3))
        hz = None
        if _mag(req) > 0:
            hz = governor_horizon(pos, pub, req, GOV_LOOKAHEAD_M, res, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC)
        v_clear = None if hz is None else governed_speed_limit(hz, A_MAX)
        v_head = heading_gate_cap(pos, raw, pub_yaw, VMAX, FULL_RAD, FLOOR_RAD)
        caps = [v for v in (v_clear, v_head) if v is not None]
        capped = cap_speed(req, min(caps)) if caps else req
        last_vel = clamp_acceleration(last_vel, capped, A_MAX, DT)
        pub = tuple(pub[q] + last_vel[q] * DT for q in range(3))
        pub_yaw = clamp_yaw_rate(pub_yaw, raw_yaw, YAW_RATE, DT)
        veh.track(pub, DT)
        veh.track_yaw(pub_yaw, DT)
        w = [veh.pos[q] + woff[q] for q in range(3)]
        d, name = min((_distance_to_solid(s, *w), s[0]) for s in solids)
        if d < best[0]:
            best = (d, name, round(t + DT - T_SW, 2))
    return Replay(best[0], best[1], best[2], shift, k, events)


def test_flown_margin_picks_the_flown_recenter_cycle():
    fx = load_fixture()
    dims = fx["window_dims_m"]
    want = {"r1": (3.54, 4.32), "r2": (3.31, 4.04)}
    for tag, c in fx["cases"].items():
        k = recenter_cycle(c, dims, FLOWN_RECENTER_MARGIN, FLOWN_RECENTER_MARGIN)
        k_flown = next(i for i, r in enumerate(c["schedule"]) if r[0] >= c["T_SW"])
        assert k == k_flown, f"{tag}: the flown rule picks cycle {k}, the flight recentred at {k_flown}"
        o = c["window_old_origin"]
        at, before = (edge_distance_xy(c["plan_poses"][i], o, dims) for i in (k, k - 1))
        assert (round(at, 2), round(before, 2)) == want[tag], (tag, at, before)
        assert _triple(c["plan_poses"][k]) == _triple(c["c_new"]), "the recentring cycle's pose is the new centre"
        fired, windows = epoch_recenters(c, dims, fx["resolution"], FLOWN_RECENTER_MARGIN, FLOWN_RECENTER_MARGIN)
        assert fired[0] == k_flown, (tag, fired, k_flown)
        assert len(c["epoch_poses"]) > 1, f"{tag}: the epoch holds cycles before the stored schedule"
        assert all(w == windows[0] for w in windows[:k]), "the flown old window until the recenter"
        c_new_origin = recentred_origin(c["window_old_origin"], c["c_new"], dims, fx["resolution"])
        assert all(abs(a - b) < 1e-9 for a, b in zip(windows[k], c_new_origin))


def test_flown_margin_replay_reproduces_both_h1bp_contacts():
    fx = load_fixture()
    dims = fx["window_dims_m"]
    want_face = {"r1": (1, -17.83, 0.73, 0.03), "r2": (0, 20.67, 0.77, 0.67)}
    for tag, c in fx["cases"].items():
        axis, coord, beyond_goal, beyond_edge = want_face[tag]
        face, o = contact_face(fx, tag), c["window_old_origin"]
        assert round(face[axis], 2) == coord, (tag, face)
        assert round(abs(face[axis] - c["goal"][axis]), 2) == beyond_goal, (tag, face)
        assert not window_holds(o, face, dims, 0.0), f"{tag}: the flown old window holds the contact face"
        edge = o[axis] if face[axis] < o[axis] + dims[axis] / 2.0 else o[axis] + dims[axis]
        assert round(abs(face[axis] - edge), 2) == beyond_edge, (tag, face, edge)
        for keep, key in ((False, "P"), (True, "K")):
            r = replay(fx, tag, FLOWN_RECENTER_MARGIN, FLOWN_RECENTER_MARGIN, keep_goal=keep)
            assert r.shift_s == 0.0
            assert abs(r.dmin - c["read_table"][key]) < 0.001, (tag, key, r.dmin, r.events[:6])
            assert r.dmin < CONTACT_M, (tag, key, r.dmin)
            assert r.dmin_solid == c["contact_solid"], (tag, key, r.dmin_solid)


def vm3_rows(fx, xy, z):
    rows = {}
    for tag in fx["cases"]:
        epoch = replay_vs_epoch(fx, tag, xy, z)
        for keep in (False, True):
            r = replay(fx, tag, xy, z, keep_goal=keep)
            assert r.recenter_k == epoch.k_replay
            label = f"{tag} {'goal kept' if keep else 'flown emissions'} ({epoch.kind})"
            rows[(tag, keep)] = (label, r, row_floor(fx, tag, keep))
    return rows


def vm3_under(rows):
    return sorted(key for key, (_, r, floor) in rows.items() if r.dmin < floor)


def vm3_table(rows):
    return "; ".join(
        f"{label}: dmin {r.dmin:.3f} m ({r.dmin_solid}) vs floor {floor:.3f} m, shift {r.shift_s:+.3f} s"
        for label, r, floor in rows.values()
    )


def vm3_verdict(rows, xy, z):
    under = vm3_under(rows)
    fails = []
    for key in under:
        label, r, floor = rows[key]
        fails.append(
            f"{label} at margin xy {xy} / z {z}: dmin {r.dmin:.3f} m to {r.dmin_solid} at "
            f"t_sw{r.dmin_t_sw:+}, floor {floor:.3f} m -- events {r.events[:6]}"
        )
    assert under == [], " || ".join(fails) + f" | all: {vm3_table(rows)}"


def test_view_margin_replay_clears_both_h1bp_contacts():
    fx = load_fixture()
    xy, z = planner_recenter_margin()
    rows = vm3_rows(fx, xy, z)
    table = vm3_table(rows)
    print(f"VM-3 at margin xy {xy} / z {z}: {table}")
    vm3_verdict(rows, xy, z)
    for label, r, floor in rows.values():
        assert r.shift_s < 0.0, f"{label}: the recenter did not move earlier than flown | all: {table}"


def test_view_margin_gate_rejects_5m_on_run_1s_flown_row_alone():
    fx = load_fixture()
    rows = vm3_rows(fx, 0.25, 0.20)
    under = vm3_under(rows)
    assert under == [("r1", False)], f"rows under their floor at xy 0.25: {under} | {vm3_table(rows)}"


def test_goal_kept_floor_is_the_goals_own_clearance_and_fails_both_contacts():
    fx = load_fixture()
    want = {"r1": ("wall_south", 0.73, 0.63), "r2": ("wall_east", 0.77, 0.67)}
    for tag, c in fx["cases"].items():
        solid, d_goal, floor_kept = want[tag]
        d, name = goal_clearance(fx, tag)
        assert name == c["contact_solid"] == solid, (tag, name)
        assert round(d, 2) == d_goal, (tag, d)
        face = contact_face(fx, tag)
        assert abs(d - math.dist(face, c["goal"])) < 1e-9, f"{tag}: the goal's clearance is not to the contact face"
        assert round(row_floor(fx, tag, True), 2) == floor_kept, (tag, row_floor(fx, tag, True))
        assert row_floor(fx, tag, False) == FLOWN_CLEARANCE_FLOOR_M == 0.84
    rows = vm3_rows(fx, FLOWN_RECENTER_MARGIN, FLOWN_RECENTER_MARGIN)
    assert sorted(rows) == [("r1", False), ("r1", True), ("r2", False), ("r2", True)]
    for (tag, keep), (_, _, floor) in rows.items():
        assert floor == row_floor(fx, tag, keep), (tag, keep, floor)
    assert vm3_under(rows) == sorted(rows), f"the gate is vacuous at the flown margin | {vm3_table(rows)}"
    with pytest.raises(AssertionError) as red:
        vm3_verdict(rows, FLOWN_RECENTER_MARGIN, FLOWN_RECENTER_MARGIN)
    named = str(red.value).split(" | all: ")[0]
    for label, r, floor in rows.values():
        assert f"{label} at margin" in named and f"floor {floor:.3f} m" in named, (label, named)


def test_goal_kept_row_gates_on_its_own_floor_not_the_flown_one():
    fx = load_fixture()
    rows = vm3_rows(fx, 0.22, 0.20)
    _, r, floor = rows[("r2", True)]
    assert floor <= r.dmin < FLOWN_CLEARANCE_FLOOR_M, (
        f"r2 goal kept at xy 0.22 no longer discriminates its own floor from the flown one | {vm3_table(rows)}"
    )
    under = vm3_under(rows)
    assert under == [("r1", False)], f"rows under their floor at xy 0.22: {under} | {vm3_table(rows)}"


def test_view_margin_epoch_r1_is_a_conservative_stand_in_r2_its_history():
    fx = load_fixture()
    r1 = replay_vs_epoch(fx, "r1", 0.30, 0.20)
    assert (r1.kind, r1.k_replay, r1.fired, r1.k_held) == ("stand-in", 25, [-32, -19, -1, 10, 24, 30], 24), r1
    c = fx["cases"]["r1"]
    first = c["epoch_poses"][len(c["epoch_poses"]) + r1.fired[0]]
    assert round(c["window_old_origin"][0] + fx["window_dims_m"][0] - first[0], 2) == 5.96
    r2 = replay_vs_epoch(fx, "r2", 0.30, 0.20)
    assert (r2.kind, r2.k_replay, r2.fired[0]) == ("history", 15, 15), r2
    with pytest.raises(AssertionError, match="outside the fixture's range"):
        recenter_cycle(c, fx["window_dims_m"], 0.31, 0.20)


def test_pilot_max_velocity_stays_within_the_view_margin_derivation():
    args = build_arg_parser().parse_args([])
    assert args.max_velocity <= VIEW_MARGIN_DERIVATION_V_MAX
    if not os.path.isdir(_LAUNCH_DIR):
        pytest.skip("the bridge source tree is not beside this package")
    spawns = []
    for name in sorted(os.listdir(_LAUNCH_DIR)):
        if not name.endswith(".py"):
            continue
        src = open(os.path.join(_LAUNCH_DIR, name), "r", encoding="utf-8").read()
        if 'executable="pilot_node"' in src:
            spawns.append(name)
        assert "--max-velocity" not in src, f"{name} overrides the pilot's max_velocity"
    assert spawns == ["aether_n_drones_full.launch.py"], spawns
