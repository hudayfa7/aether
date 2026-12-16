# SPDX-License-Identifier: Apache-2.0
"""Closed-loop replays of the planner's stop-point brake rule on two recorded flight events."""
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
    first_blocking_cell,
    governed_speed_limit,
    governor_horizon,
    heading_gate_cap,
    is_held_target_valid,
    is_path_safe,
    is_target_safe,
)
from aether_pilot.smoothing import (
    MAX_ACCEL_MPS2,
    cap_speed,
    clamp_acceleration,
    clamp_velocity,
    clamp_yaw_rate,
    low_pass,
)
from test_governor import A_MAX, FLOOR_RAD, FULL_RAD, VMAX, _HeadingStub

_TEST_DIR = os.path.dirname(os.path.abspath(__file__))
_FIXTURE = os.path.join(_TEST_DIR, "fixtures", "h1b_turnstop.json")
_SRC = os.path.normpath(os.path.join(_TEST_DIR, os.pardir, os.pardir))
_PLANNER_RS = os.path.join(_SRC, "aether_core", "src", "planner.rs")
_PLANNER_TESTS_RS = os.path.join(_SRC, "aether_core", "src", "planner", "tests.rs")
_LAUNCH_DIR = os.path.join(_SRC, "aether_ros_bridge", "launch")

DT = 0.05
TAU = 0.2
YAW_RATE = 1.0
R_CELLS = 2
K_CELLS = 2.0
HORIZON_S = 12.0
NODE8 = (-8.22, 14.38, 2.02)
SWEEP_LAGS = (0.35, 0.37, 0.39, 0.41, 0.43, 0.45)
SWEEP_PHASES = tuple(round(-0.17 + 0.034 * k, 3) for k in range(11))


@functools.lru_cache(maxsize=1)
def load_fixture():
    with open(_FIXTURE, "r", encoding="utf-8") as fh:
        fx = json.load(fh)
    canon = json.dumps({"cases": fx["cases"]}, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canon.encode()).hexdigest() == fx["content_sha256"], "fixture content checksum"
    assert fx["schema"] == "aether-pilot-h1b-turnstop/1" and fx["resolution"] == 0.2
    return fx


@dataclass(frozen=True)
class Rule:
    decel: float
    latency: float
    trail: float
    max_gap: float
    release: float
    brake_max: float
    turn_speed: float
    turn_deg: float
    reversal_deg: float
    stall_progress: float
    stall_window: float
    pivot_cap: float
    margin_wait: float
    no_bearing_xy: float
    arrival: float


def _planner_prod():
    if not os.path.exists(_PLANNER_RS):
        pytest.skip("the aether_core source tree is not beside this package")
    src = open(_PLANNER_RS, "r", encoding="utf-8").read()
    return src[: src.index("#[cfg(test)]\nmod tests")]


@functools.lru_cache(maxsize=1)
def planner_rule():
    prod = _planner_prod()

    def const(name, ty):
        m = re.search(r"\nconst " + name + r": " + ty + r" = ([0-9_.]+|[A-Z_]+);", prod)
        assert m, f"planner.rs declares no {name}"
        v = m.group(1)
        return v if v[0].isalpha() else float(v.replace("_", ""))

    def secs(name):
        v = const(name, "Timestamp")
        return secs(v) if isinstance(v, str) else v * 1e-9

    assert "self.stop_point = stop_point(pos, velocity, self.config.pilot_max_accel_mps2);" in prod
    default = prod[prod.index("impl Default for PlannerConfig"):]
    arrival = re.search(r"\n\s+arrival_radius: ([0-9.]+),", default)
    decel = re.search(r"\n\s+pilot_max_accel_mps2: ([0-9.]+),", default)
    return Rule(
        decel=float(decel.group(1)),
        latency=const("TURNSTOP_LATENCY_S", "f32"),
        trail=const("TURNSTOP_TRAIL_S", "f32"),
        max_gap=secs("TURNSTOP_VELOCITY_MAX_GAP_NS"),
        release=const("BRAKE_RELEASE_MPS", "f32"),
        brake_max=secs("BRAKE_MAX_NS"),
        turn_speed=const("BRAKE_TURN_MPS", "f32"),
        turn_deg=const("BRAKE_TURN_DEG", "f64"),
        reversal_deg=const("START_REVERSAL_DEG", "f64"),
        stall_progress=const("STALL_PROGRESS_M", "f32"),
        stall_window=secs("STALL_WINDOW_NS"),
        pivot_cap=secs("PIVOT_PAUSE_CAP_NS"),
        margin_wait=secs("MARGIN_WAIT_NS"),
        no_bearing_xy=const("HEADING_MIN_XY_M", "f32"),
        arrival=float(arrival.group(1)),
    )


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


def grid_at(tag, t):
    cur = _grids(tag)[0][1]
    for tg, cells in _grids(tag):
        if tg <= t + 1e-9:
            cur = cells
    return cur


def planner_grid(tag, tc):
    """The planner judges on its own grid, published just after the target at tc."""
    for tg, cells in _grids(tag):
        if tg >= tc - 1e-3:
            return cells
    return _grids(tag)[-1][1]


def refused(a, b, occ, r=R_CELLS):
    return first_blocking_cell(tuple(a), tuple(b), 0.2, occ, r_cells=r, k_cells=K_CELLS)


def stop_point(rule, pos, vel):
    if vel is None:
        return None
    s = math.sqrt(sum(v * v for v in vel))
    if s <= rule.release:
        return None
    off = s * (rule.latency + rule.trail) + s * s / (2.0 * rule.decel)
    return tuple(pos[k] + vel[k] / s * off for k in range(3)), s, off


def motion_turn(vel, frm, to, rule):
    if vel is None:
        return None
    speed = math.hypot(vel[0], vel[1])
    dx, dy = to[0] - frm[0], to[1] - frm[1]
    if math.hypot(dx, dy) < rule.no_bearing_xy or speed <= 0.0:
        return None
    turn = abs(math.remainder(math.atan2(dy, dx) - math.atan2(vel[1], vel[0]), 2.0 * math.pi))
    return speed, math.degrees(turn)


def brake_why(rule, pos, vel, stop, head, occ):
    if stop is not None:
        cell = refused(stop[0], head, occ)
        if cell is not None:
            return ("refused", cell)
    mt = motion_turn(vel, pos, head, rule)
    if mt is not None and mt[0] > rule.turn_speed and mt[1] >= rule.turn_deg:
        return ("turn", round(mt[1], 1))
    return None


def reversal_why(rule, pos, vel, start):
    mt = motion_turn(vel, pos, start, rule)
    if mt is not None and mt[0] > rule.turn_speed and mt[1] >= rule.reversal_deg:
        return ("reversal", round(mt[1], 1))
    return None


def _triple(p):
    return tuple(round(float(x), 2) for x in p)


def _mag(v):
    return math.sqrt(sum(x * x for x in v))


def _wrap(a):
    return math.remainder(a, 2.0 * math.pi)


@dataclass
class Planner:
    rule: Rule
    route: list
    turnstop: bool
    # Brake target: 'pose', or 'stop' for the stop point clamped to the clear motion ray.
    target: str = "pose"
    head: int = 0
    hold: bool = False
    wait_since: float = None
    wait_head: int = None
    wait_lapsed: bool = False
    prev: tuple = None  # (planner pose, cycle time)
    emission: tuple = None
    yaw: float = 0.0
    tracker: dict = None
    brake: dict = None
    # (braked emission, its stall tracker), carried across a pop brake.
    brake_stall: tuple = None
    select_at: float = None
    seed: tuple = None
    log: list = field(default_factory=list)
    stalls: list = field(default_factory=list)
    inputs: list = field(default_factory=list)
    trace: list = field(default_factory=list)
    invalidated: bool = False

    def cycle(self, tc, pp, veh_yaw, occ):
        rule = self.rule
        self.inputs.append((round(tc, 4), _triple(pp), round(veh_yaw, 4)))
        vel = None
        if self.prev is not None and 0 < tc - self.prev[1] <= rule.max_gap:
            vel = tuple((pp[k] - self.prev[0][k]) / (tc - self.prev[1]) for k in range(3))
        self.prev = (pp, tc)
        if not self.turnstop:
            vel = None
        stop = stop_point(rule, pp, vel)
        if self.select_at is not None and tc >= self.select_at - 1e-6:
            self.select_at = None
            why = brake_why(rule, pp, vel, stop, self.route[0], occ) or reversal_why(rule, pp, vel, self.route[0])
            if why is not None:
                return self._start_brake(tc, pp, vel, stop, 0, why, occ)
        if self.brake is not None:
            # A missing velocity reading never releases the brake early.
            s = None if vel is None else _mag(vel)
            waited = tc - self.brake["since"]
            if (s is None or s > rule.release) and waited < rule.brake_max - 1e-9:
                return self._emit_brake(tc, pp, vel, stop, occ)
            why = "no velocity" if s is None else ("slowed" if s <= rule.release else "bound")
            self.log.append((round(tc, 3), "RELEASE", self.brake["cycles"], round(waited, 2), why,
                             None if s is None else round(s, 2)))
            self.brake = None
            # Modelled re-selection: first flyable vertex left, braked head included.
            for i in range(self.head, len(self.route)):
                if refused(pp, self.route[i], occ) is None:
                    rev = reversal_why(rule, pp, vel, self.route[i])
                    if rev is not None:
                        return self._start_brake(tc, pp, vel, stop, i, rev, occ)
                    self.head = i
                    break
            self.log.append((round(tc, 3), "RESELECT", self.head))
            stash = self.brake_stall
            self.brake_stall = None
            self.emission, self.tracker = None, None
            if stash is not None:
                e_old, tr = stash
                tr = dict(tr)
                if tr["prog"] is not None:
                    tr["prog"] = (tr["prog"][0], tr["prog"][1] + (tc - tr["last"]))
                tr["last"] = tc
                self.emission, self.tracker = e_old, tr
            self.hold = False
            if self.wait_head is not None and self.wait_head != self.head:
                self.wait_head = None
        else:
            self._s36(tc, pp, veh_yaw)
        # Production re-ranks a refused route; the model stops planning here instead.
        cell = refused(pp, self.route[self.head], occ)
        if cell is not None:
            self.log.append((round(tc, 3), "ROUTE INVALIDATED", self.head, cell))
            self.invalidated = True
            return self.route[self.head], self.yaw
        held_now = False
        while self.head < len(self.route) - 1 and math.dist(self.route[self.head], pp) < rule.arrival:
            nxt = self.route[self.head + 1]
            cell = refused(pp, nxt, occ)
            if cell is not None:
                if not self.hold:
                    self.log.append((round(tc, 3), "HOLD", self.head, cell))
                self.hold, held_now = True, True
                break
            # The margin wait is decided before the brake rule: a waited head is never judged.
            lapsed_now = False
            if refused(pp, nxt, occ, R_CELLS + 1) is not None:
                if self.wait_head != self.head:
                    self.wait_head, self.wait_since, self.wait_lapsed = self.head, tc, False
                    self.log.append((round(tc, 3), "WAIT", self.head))
                if not self.wait_lapsed and tc - self.wait_since < rule.margin_wait:
                    if self.hold:
                        self.log.append((round(tc, 3), "RELEASE HOLD", self.head))
                    self.hold = False
                    held_now = True
                    break
                lapsed_now = True
            why = brake_why(rule, pp, vel, stop, nxt, occ)
            if why is not None:
                return self._start_brake(tc, pp, vel, stop, self.head, why, occ, popped_to=self.head + 1)
            if self.hold:
                self.log.append((round(tc, 3), "RELEASE HOLD", self.head))
            self.hold = False
            if lapsed_now:
                self.log.append((round(tc, 3), "WAIT LAPSED", self.head))
            self.log.append((round(tc, 3), "POP", self.head))
            self.head += 1
            self.wait_head = None
        if not held_now:
            self.hold = False
        e = self.route[self.head]
        target = e
        on = math.hypot(e[0] - pp[0], e[1] - pp[1]) < rule.no_bearing_xy
        waited = self.wait_head == self.head
        if (self.hold or waited) and on and self.head < len(self.route) - 1:
            target = self.route[self.head + 1]
        if math.hypot(target[0] - pp[0], target[1] - pp[1]) >= rule.no_bearing_xy or target is e:
            self.yaw = math.atan2(target[1] - pp[1], target[0] - pp[0])
        if e != self.emission:
            self.emission = e
            self.tracker = None
            self._s36(tc, pp, veh_yaw)
        self.trace.append((round(tc, 4), "route", self.head))
        return e, self.yaw

    def _start_brake(self, tc, pp, vel, stop, head, why, occ, popped_to=None):
        self.head = head
        self.brake = {"since": tc, "cycles": 0, "last": None}
        self.brake_stall = None
        if popped_to is not None and self.tracker is not None and self.emission is not None:
            self.brake_stall = (self.emission, dict(self.tracker))
        self.hold, self.tracker, self.emission = False, None, None
        self.log.append((round(tc, 3), "BRAKE", popped_to if popped_to is not None else head, why,
                         None if vel is None else round(_mag(vel), 2),
                         None if stop is None else _triple(stop[0])))
        return self._emit_brake(tc, pp, vel, stop, occ)

    def _emit_brake(self, tc, pp, vel, stop, occ):
        t = tuple(pp)
        if self.target == "stop" and stop is not None:
            d = tuple(stop[0][k] - pp[k] for k in range(3))
            off = _mag(d)
            s = off
            while s > 0.0:
                p = tuple(pp[k] + d[k] / off * s for k in range(3))
                if refused(pp, p, occ) is None:
                    t = p
                    break
                s -= 0.1
        if self.brake["last"] == t:
            t = (t[0] + 0.01, t[1], t[2])
        self.brake["last"] = t
        self.brake["cycles"] += 1
        if vel is not None and math.hypot(vel[0], vel[1]) > 0.0:
            self.yaw = math.atan2(vel[1], vel[0])
        self.trace.append((round(tc, 4), "brake", self.head))
        return t, self.yaw

    def _s36(self, tc, pp, veh_yaw):
        """Sample the no-progress stall tracker on the current emission; pivoting pauses it."""
        e = self.emission
        if e is None:
            return
        rule = self.rule
        d = math.dist(pp, e)
        dx, dy = e[0] - pp[0], e[1] - pp[1]
        piv = math.hypot(dx, dy) >= rule.no_bearing_xy and abs(_wrap(math.atan2(dy, dx) - veh_yaw)) >= FLOOR_RAD
        if self.tracker is None:
            self.tracker = {"prog": None, "pivot": 0.0, "last": tc}
        tr = self.tracker
        interval = tc - tr["last"]
        tr["last"] = tc
        paused = False
        if piv:
            tr["pivot"] += interval
            paused = tr["pivot"] <= rule.pivot_cap + 1e-9
        if paused:
            tr["prog"] = None
        elif tr["prog"] is None or not (tc >= tr["prog"][1] and d > tr["prog"][0] - rule.stall_progress):
            tr["prog"] = (d, tc)
        if tr["prog"] is not None and tc - tr["prog"][1] >= rule.stall_window - 1e-9:
            if self.wait_head == self.head and not self.wait_lapsed:
                self.wait_lapsed = True
                self.tracker = None
                self.log.append((round(tc, 3), "WAIT LAPSED BY S3-6", self.head))
            else:
                self.stalls.append((round(tc, 3), self.head, round(d, 3)))
                self.log.append((round(tc, 3), "S3-6 STALL", self.head, round(d, 3)))
                self.tracker = None


@dataclass
class Run:
    events: list
    planner: Planner
    reached8: float = None
    geometry_invalidations: list = field(default_factory=list)
    track: list = field(default_factory=list)


def _smoothed_at(c, w):
    hist = c["accepts_before_W"]
    s = tuple(hist[0][1])
    t = hist[0][0]
    while t < w - 1e-9:
        raw = [tuple(a[1]) for a in hist if a[0] <= t][-1]
        s = low_pass(s, raw, TAU, DT)
        t += DT
    return s


def closed_loop(tag, turnstop, planner_model=True, horizon_s=HORIZON_S, lag=None, phase=0.0, target="pose"):
    """Replay `tag` from W; planner_model=False flies the recorded target schedule."""
    fx = load_fixture()
    c = fx["cases"][tag]
    rule = planner_rule()
    W = c["W"]
    lags = [x["lag"] for x in c["cycles"] if x["lag"] is not None]
    lag = sorted(lags)[len(lags) // 2] if lag is None else lag
    seed, flown = c["cycles"][0], c["cycles"][1:]
    times = [x["t"] + phase for x in flown]
    period = (times[-1] - times[0]) / (len(times) - 1)
    while times[-1] < W + horizon_s:
        times.append(times[-1] + period)
    route = [tuple(p) for p in c["route"]["pos"]] + [tuple(c["route"]["goal"])]
    planner = Planner(rule, route, turnstop, target=target)
    planner.emission = route[0]
    if tag == "node6":
        planner.emission = tuple(c["held_at_W"])
        planner.select_at = times[0]
    # Seed pose: the logged vehicle one lag back, so a swept lag reads a consistent velocity.
    ulog = c["init"]["ulog_vehicle"]
    seed_pose = min(ulog, key=lambda r: abs(r[0] - (seed["t"] - lag)))
    planner.prev = (tuple(seed_pose[1:4]), seed["t"])
    planner.seed = (round(seed["t"], 4), _triple(seed_pose[1:4]), round(seed_pose[4], 4))
    init = c["init"]
    veh = _HeadingStub(tuple(init["pos"]), init["yaw"])
    veh.vel = list(init["vel"])
    pub = tuple(init["setpoint"])
    last_vel = tuple(init["setpoint_vel"])
    pub_yaw = init["setpoint_yaw"]
    smoothed = _smoothed_at(c, W)
    held, held_yaw, held_planner = tuple(c["held_at_W"]), c["held_yaw_at_W"], tuple(c["held_at_W"])
    emission, emission_yaw = held, held_yaw
    sched = [(r[0], tuple(r[1:4]), r[4]) for r in c["schedule"]]
    latched = set()
    hist = [(r[0], tuple(r[1:4]), r[4]) for r in c["init"]["ulog_vehicle"] if r[0] < W]
    run = Run([], planner)
    ci = 0
    for n in range(int(horizon_s / DT)):
        t = W + n * DT
        pos = tuple(veh.pos)
        act = tuple(veh.vel)
        hist.append((t, pos, veh.yaw))
        run.track.append((t, pos, _mag(act[:2])))
        while ci < len(times) and times[ci] <= t + 1e-9:
            tc = times[ci]
            ci += 1
            if not planner_model or planner.invalidated:
                continue
            pp, py = min(hist, key=lambda h: abs(h[0] - (tc - lag)))[1:]
            emission, emission_yaw = planner.cycle(tc, pp, py, planner_grid(tag, tc))
        if not planner_model:
            rows = [r for r in sched if r[0] <= t + 1e-9]
            emission, emission_yaw = rows[-1][1], rows[-1][2]
        occ = grid_at(tag, t)
        cmd_ok, act_ok = braking_arms_ok(pos, last_vel, act, A_MAX, 0.2, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC)
        brake_ok = cmd_ok and act_ok
        valid = is_held_target_valid(held, pos, 0.2, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC)
        if not (valid and brake_ok):
            if held_planner is not None:
                cause = "geometry" if not valid else ("braking cmd" if not cmd_ok else "braking actual")
                cell = refused(pos, held, occ) if not valid else None
                run.events.append((round(t, 3), "invalidated " + cause, _triple(held), cell, _triple(pos)))
                if not valid:
                    latched.add(_triple(held))
                    run.geometry_invalidations.append((round(t, 3), _triple(held), cell))
            held, held_yaw, held_planner = pos, pub_yaw, None
        raw, raw_yaw = emission, emission_yaw
        if not is_target_safe(raw, 0.2, occ, True, 0.0):
            raw, raw_yaw = held, held_yaw
        elif not is_path_safe(pos, raw, 0.2, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC):
            raw, raw_yaw = held, held_yaw
        elif not brake_ok:
            raw, raw_yaw = held, held_yaw
        elif _triple(raw) in latched:
            raw, raw_yaw = held, held_yaw
        else:
            if _triple(raw) != _triple(held):
                run.events.append((round(t, 3), "accepted", _triple(raw), _triple(pos), round(_mag(act[:2]), 2)))
            held, held_yaw, held_planner = raw, raw_yaw, raw
        smoothed = low_pass(smoothed, raw, TAU, DT)
        bounded = clamp_velocity(pub, smoothed, VMAX, DT)
        req = tuple((bounded[q] - pub[q]) / DT for q in range(3))
        hz = None
        if _mag(req) > 0:
            hz = governor_horizon(pos, pub, req, GOV_LOOKAHEAD_M, 0.2, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC)
        v_clear = None if hz is None else governed_speed_limit(hz, A_MAX)
        v_head = heading_gate_cap(pos, raw, pub_yaw, VMAX, FULL_RAD, FLOOR_RAD)
        caps = [v for v in (v_clear, v_head) if v is not None]
        capped = cap_speed(req, min(caps)) if caps else req
        last_vel = clamp_acceleration(last_vel, capped, A_MAX, DT)
        pub = tuple(pub[q] + last_vel[q] * DT for q in range(3))
        pub_yaw = clamp_yaw_rate(pub_yaw, raw_yaw, YAW_RATE, DT)
        veh.track(pub, DT)
        veh.track_yaw(pub_yaw, DT)
        if run.reached8 is None and _triple(held) == _triple(NODE8) and math.dist(veh.pos, NODE8) < planner_rule().arrival:
            run.reached8 = round(t + DT - W, 2)
    return run


def _brakes(run):
    return [e for e in run.planner.log if e[1] == "BRAKE"]


def _releases(run):
    return [e for e in run.planner.log if e[1] == "RELEASE"]


def _fails_parent(run):
    banned = [g for g in run.geometry_invalidations if g[1] == _triple(NODE8)]
    return bool(banned) or run.planner.invalidated


def test_closed_loop_starts_on_the_flight():
    fx = load_fixture()
    for tag in ("node8", "node6"):
        c = fx["cases"][tag]
        lags = sorted(x["lag"] for x in c["cycles"] if x["lag"] is not None)
        lag = lags[len(lags) // 2]
        assert 0.3 < lag < 0.45, (tag, lags)
        ulog = c["init"]["ulog_vehicle"]
        for x in c["cycles"][:3]:
            u = min(ulog, key=lambda r: abs(r[0] - (x["t"] - lag)))
            assert math.dist(u[1:4], x["pose"]) < 0.1, (tag, x["line"], u, x["pose"])
        run = closed_loop(tag, turnstop=False, planner_model=(tag == "node8"), horizon_s=1.6)
        t_end = c["invalidation"]["t"]
        worst = 0.0
        for t, p, _ in run.track:
            if t > t_end:
                break
            u = min(ulog, key=lambda r: abs(r[0] - t))
            worst = max(worst, math.dist(u[1:4], p))
        assert worst < 0.25, (tag, worst)


def test_node8_sweep_parent_hands_node8_over_at_speed_v2p_brakes_and_flies_it():
    fx = load_fixture()
    c = fx["cases"]["node8"]
    W = c["W"]
    rule = planner_rule()
    parent_banned_at_flight_phase = []
    for lag in SWEEP_LAGS:
        for phase in SWEEP_PHASES:
            parent = closed_loop("node8", turnstop=False, lag=lag, phase=phase)
            pops = [e for e in parent.planner.log if e[1] == "POP" and e[2] == 0]
            assert pops, (lag, phase, parent.planner.log)
            assert _fails_parent(parent), (lag, phase, parent.planner.log, parent.events[:6])
            if phase == 0.0:
                ban = [g for g in parent.geometry_invalidations if g[1] == _triple(NODE8)]
                parent_banned_at_flight_phase.append(lag)
                assert ban, (lag, parent.events[:6])
                assert max(abs(a - b) for a, b in zip(ban[0][2], c["invalidation"]["cell"])) <= 1, ban
            child = closed_loop("node8", turnstop=True, lag=lag, phase=phase, horizon_s=14.0)
            brakes, releases = _brakes(child), _releases(child)
            assert brakes and brakes[0][3][0] == "refused", (lag, phase, child.planner.log[:4])
            assert abs(brakes[0][0] - pops[0][0]) < 1e-6, "the brake replaces the parent's pop, same cycle"
            assert [(b[2], b[3][0]) for b in brakes] == [(1, "refused"), (1, "turn")], (lag, phase, brakes)
            assert brakes[1][4] > rule.turn_speed, ("the second brake is a turn at speed", brakes[1])
            assert len(releases) == 2, (lag, phase, child.planner.log)
            assert not child.geometry_invalidations, (lag, phase, child.geometry_invalidations)
            assert not child.planner.invalidated and child.planner.stalls == [], (lag, phase, child.planner.log)
            assert len(releases) == len(brakes) or len(releases) == len(brakes) - 1, child.planner.log
            for r in releases:
                assert r[4] == "slowed" and r[3] < rule.brake_max, (lag, phase, r)
            assert child.reached8 is not None and child.reached8 < 14.0, (lag, phase, child.reached8, child.planner.log)
    assert parent_banned_at_flight_phase == list(SWEEP_LAGS)


def test_node8_nominal_brake_comes_to_rest_inside_the_stop_distance():
    run = closed_loop("node8", turnstop=True)
    pl = run.planner
    brake = _brakes(run)[0]
    pose = next(p for t, p, _ in pl.inputs if abs(t - round(brake[0], 4)) < 1e-3)
    rule = planner_rule()
    speed = brake[4]
    offset = speed * (rule.latency + rule.trail) + speed * speed / (2.0 * rule.decel)
    release = _releases(run)[0]
    assert release[4] == "slowed" and release[3] < 2.5, release
    during = [(t, p) for t, p, _ in run.track if brake[0] <= t <= release[0]]
    rest = during[-1][1]
    assert math.dist(rest, pose) < offset + 0.5, (rest, pose, offset)
    for t, p in during:
        occ = grid_at("node8", t)
        near = min((math.dist(p, tuple(q * 0.2 + 0.1 for q in cell)) for cell in occ
                    if max(abs(cell[k] * 0.2 + 0.1 - p[k]) for k in range(3)) < 1.5), default=math.inf)
        assert near >= 1.0, (t, p, near)
    held = [e[2] for e in run.events if e[1] == "accepted" and brake[0] <= e[0] <= release[0]]
    assert len(held) >= 3 and len(held) == len(set(held)), held


def test_node6_moved_start_is_refused_from_the_stop_point_and_the_drone_brakes():
    fx = load_fixture()
    c = fx["cases"]["node6"]
    n6 = tuple(c["route"]["pos"][0])
    parent = closed_loop("node6", turnstop=True, planner_model=False, horizon_s=1.6)
    inv = [g for g in parent.geometry_invalidations if g[1] == _triple(n6)]
    assert inv, parent.events
    assert abs(inv[0][0] - c["invalidation"]["t"]) < 0.15, (inv, c["invalidation"])
    assert list(inv[0][2]) == c["invalidation"]["cell"], (inv, c["invalidation"])
    child = closed_loop("node6", turnstop=True, horizon_s=8.0)
    brake = _brakes(child)[0]
    sel = c["cycles"][1]
    assert sel["line"] == 1269 and abs(brake[0] - sel["t"]) < 1e-3, brake
    assert brake[3][0] == "refused" and brake[4] > 1.8, brake
    release = _releases(child)[0]
    assert release[4] == "slowed" and release[3] < 3.5, release
    accepted_n6 = [e for e in child.events if e[1] == "accepted" and e[2] == _triple(n6)]
    assert accepted_n6 and accepted_n6[0][0] >= release[0], "node 6 only after the brake"
    assert accepted_n6[0][4] < 0.5, ("handed over near-stationary", accepted_n6[0])
    assert not child.geometry_invalidations, child.events


def test_pilot_max_accel_is_the_stop_models_deceleration_single_sourced():
    rule = planner_rule()
    args = build_arg_parser().parse_args([])
    assert args.max_accel == MAX_ACCEL_MPS2 == rule.decel == A_MAX == 2.0
    assert (rule.latency, rule.trail, rule.max_gap) == (0.41, 0.95, 1.0)
    assert (rule.release, rule.brake_max, rule.turn_speed, rule.turn_deg, rule.reversal_deg) == (0.3, 4.0, 1.0, 90.0, 120.0)
    if not os.path.isdir(_LAUNCH_DIR):
        pytest.skip("the bridge source tree is not beside this package")
    spawns = []
    for name in sorted(os.listdir(_LAUNCH_DIR)):
        if not name.endswith(".py"):
            continue
        src = open(os.path.join(_LAUNCH_DIR, name), "r", encoding="utf-8").read()
        if 'executable="pilot_node"' in src:
            spawns.append(name)
            assert src.count('"--max-accel", str(max_accel)') == 1, name
            assert '"pilot_max_accel": max_accel' in src, name
            assert 'default_value=str(MAX_ACCEL_MPS2)' in src, name
    assert spawns == ["aether_n_drones_full.launch.py"], spawns


def test_the_rust_trace_is_the_closed_loops():
    src = open(_PLANNER_TESTS_RS, "r", encoding="utf-8").read() if os.path.exists(_PLANNER_TESTS_RS) else None
    if src is None:
        pytest.skip("the aether_core source tree is not beside this package")
    body = src[src.index("const TS_NODE8_TRACE"):]
    body = body[: body.index("];")]
    rows = re.findall(r"\(([-\d.]+), \[([-\d.]+), ([-\d.]+), ([-\d.]+)\], ([-\d.]+)\)", body)
    decisions = re.search(r'const TS_NODE8_DECISIONS: &str = "([b0-9]+)";', src).group(1)
    c = load_fixture()["cases"]["node8"]
    run = closed_loop("node8", turnstop=True)
    pl = run.planner
    inputs = [pl.seed] + pl.inputs
    assert len(rows) == len(decisions) + 2 == 27, (len(rows), decisions)
    for (t, x, y, z, yaw), m in zip(rows, inputs):
        assert abs(float(t) - (m[0] - c["W"])) < 1e-3, (t, m)
        assert math.dist((float(x), float(y), float(z)), m[1]) < 0.01, ((x, y, z), m)
        assert abs(float(yaw) - m[2]) < 1e-3, (yaw, m)
    # pl.trace[i] is inputs[i + 1]'s decision (the seed decides nothing).
    model = "".join("b" if k == "brake" else str(h) for _, k, h in pl.trace[: len(decisions)])
    assert model == decisions, (model, decisions)
    releases = _releases(run)
    assert len(releases) == 2, releases
    for release, entry in zip(releases, (8, len(rows) - 1)):
        assert abs(release[0] - inputs[entry][0]) < 1e-3, (release, entry)
    assert [(b[2], b[3][0]) for b in _brakes(run)] == [(1, "refused"), (1, "turn")]


def _open_space_brake(rule, target, lag=0.41, period=0.35, v0_after=3.0, horizon=8.0):
    """Brake on an empty grid; returns (first stop point, (secs, |v|) at release, rest)."""
    occ = frozenset()
    veh = _HeadingStub((0.0, 0.0, 2.0), math.pi / 2)
    pub = (0.0, 0.0, 2.0)
    smoothed = pub
    last_vel = (0.0, 0.0, 0.0)
    pub_yaw = math.pi / 2
    raw, raw_yaw = (0.0, 100.0, 2.0), math.pi / 2
    hist, prev, t_plan = [], None, 0.0
    t_brake = first_stop = released = None
    for n in range(int(horizon / DT)):
        t = n * DT
        hist.append((t, tuple(veh.pos)))
        if t >= t_plan - 1e-9:
            t_plan += period
            pp = min(hist, key=lambda h: abs(h[0] - (t - lag)))[1]
            vel = None if prev is None else tuple((pp[k] - prev[1][k]) / (t - prev[0]) for k in range(3))
            prev = (t, pp)
            if t >= v0_after and released is None:
                t_brake = t if t_brake is None else t_brake
                sp = stop_point(rule, pp, vel)
                if sp is None or t - t_brake >= rule.brake_max - 1e-9:
                    released = (round(t - t_brake, 2), 0.0 if vel is None else round(_mag(vel), 2))
                    raw = pp
                else:
                    first_stop = sp[0] if first_stop is None else first_stop
                    raw = pp if target == "pose" else sp[0]
                    raw_yaw = math.atan2(vel[1], vel[0])
        smoothed = low_pass(smoothed, raw, TAU, DT)
        bounded = clamp_velocity(pub, smoothed, VMAX, DT)
        req = tuple((bounded[q] - pub[q]) / DT for q in range(3))
        v_head = heading_gate_cap(tuple(veh.pos), raw, pub_yaw, VMAX, FULL_RAD, FLOOR_RAD)
        capped = cap_speed(req, v_head) if v_head is not None else req
        last_vel = clamp_acceleration(last_vel, capped, A_MAX, DT)
        pub = tuple(pub[q] + last_vel[q] * DT for q in range(3))
        pub_yaw = clamp_yaw_rate(pub_yaw, raw_yaw, YAW_RATE, DT)
        veh.track(pub, DT)
        veh.track_yaw(pub_yaw, DT)
        assert not occ
    return first_stop, released, tuple(veh.pos)


def test_the_brake_target_is_the_pose_the_stop_point_would_not_brake_this_pilot():
    rule = planner_rule()
    for lag in (0.35, 0.41, 0.45):
        stop, released, rest = _open_space_brake(rule, "pose", lag=lag)
        assert released[0] < 3.0 and released[1] <= rule.release, released
        assert math.dist(rest[:2], stop[:2]) < 0.5, (rest, stop)
        _, released, _ = _open_space_brake(rule, "stop", lag=lag)
        assert released[0] >= rule.brake_max - 0.4 and released[1] > 1.5, released
    pose = closed_loop("node8", turnstop=True)
    literal = closed_loop("node8", turnstop=True, target="stop")
    r_pose, r_lit = _releases(pose)[0], _releases(literal)[0]
    assert r_lit[3] > r_pose[3] + 0.3, (r_pose, r_lit)
    y_rest = lambda run, r: [p for t, p, _ in run.track if t <= r[0]][-1][1]
    assert y_rest(literal, r_lit) > y_rest(pose, r_pose) + 0.4, "the literal arm runs on toward the north wall"
