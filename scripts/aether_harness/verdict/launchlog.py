# SPDX-License-Identifier: Apache-2.0
"""Launch-log parser: per-drone events; unstamped [AETHER] lines take the last seen stamp."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

_TS_RE = re.compile(r"\[(\d{10})\.(\d+)\]")
_PREFIX_RE = re.compile(r"^\[([A-Za-z0-9_]+-\d+)\]")
_NUM = r"([-\d.]+)"
_ARROW = r"(?:→|->|-\>|\S)"

# Anchored to [AETHER] so a pilot or shim line quoting planner text never counts.
_AETHER = r"\[AETHER\] "
PLAN_RE = re.compile(
    _AETHER + r"Plan\[(Local|Global|Done)\]: pos=\(" + _NUM + r", " + _NUM + r", " + _NUM
    + r"\) \S+ target=\(" + _NUM + r", " + _NUM + r", " + _NUM
    + r"\) yaw=" + _NUM + r" gain=(\d+) streak=(\d+)"
)
DONE_ENTRY_RE = re.compile(_AETHER + r"(LOCAL|GLOBAL) \S+ DONE: .*?\(live=(\d+) retired=(\d+)\)")
WAKE_RE = re.compile(_AETHER + r"DONE \S+ LOCAL: woken by (.*?) \(live=(\d+) retired=(\d+) best_gain=(\d+)\)")
RELOG_RE = re.compile(r"\[AETHER\] DONE: live=(\d+) retired=(\d+)\s*$")
L2G_RE = re.compile(_AETHER + r"LOCAL \S+ GLOBAL: streak (\d+)")
ARRIVED_RE = re.compile(_AETHER + r"GLOBAL: arrived at cluster (\d+)")
GLOBAL_REROUTE_UNROUTABLE_RE = re.compile(_AETHER + r"WARN: GLOBAL re-route unroutable")
STREAK_UNROUTABLE_RE = re.compile(_AETHER + r"WARN: low-gain streak \d+ \S+ \d+ but routing unroutable")
PROC_DIED_RE = re.compile(r"\[ERROR\] \[([A-Za-z0-9_]+-\d+)\]: process has died \[pid (\d+), exit code (-?\d+)")
ROUTE_INVAL_RE = re.compile(r"GLOBAL: route invalidated")
BACKSTOP_RE = re.compile(r"WARN: backstop")
ALL_BLOCKED_RE = re.compile(r"WARN: all candidates blocked")
SAMPLER_NONE_RE = re.compile(r"WARN: sampler found no valid candidates")
RECENTER_RE = re.compile(r"Grid recentered")
CUDA_FAIL_RE = re.compile(r"ERROR: CUDA raycast failed")
BAND_WARN_RE = re.compile(r"WARN: gain band")
ALT_BAND_PILOT_RE = re.compile(r"ALT BAND \[" + _NUM + r", " + _NUM + r"\]m ENU, takeoff_alt " + _NUM + r"m ENU")
ALT_BAND_PLANNER_RE = re.compile(
    r"ALT BAND ENU flight=\[" + _NUM + r"," + _NUM + r"\] gain=\[" + _NUM + r"," + _NUM + r"\] \(margin " + _NUM + r"\)"
)
GAIN_DISABLED_RE = re.compile(r"gain band DISABLED")
NODE_INIT_RE = re.compile(
    r"gain_band_mode = (\d+), flight_band_min_z = " + _NUM + r", flight_band_max_z = " + _NUM + r", gain_band_margin_z = " + _NUM
)
PILOT_UP_RE = re.compile(r"aether_pilot up \(namespace=(\w+), drone_id=(\d+), target_sys_id=(\d+)\)")
MAP_FRAME_RE = re.compile(r"MAP FRAME: .*expected spawn gz=\(" + _NUM + r"," + _NUM + r"," + _NUM + r"\)")
SHIM_UP_RE = re.compile(r"px4_odom_shim up:")
SWARM_RE = re.compile(r"Swarm session opened \(drone_id=(\d+)\)")
READY_RE = re.compile(r"AETHER ready\. Waiting for /odom and /cloud")
FIRST_TARGET_RE = re.compile(r"first /aether/target: ENU=\(" + _NUM + r"," + _NUM + r"," + _NUM + r"\)")
ACCEPT_RE = re.compile(r"target accepted: ENU=\(" + _NUM + r"," + _NUM + r"," + _NUM + r"\) yaw_ned=" + _NUM)
INVAL_RE = re.compile(r"held target invalidated: ENU=\(" + _NUM + r"," + _NUM + r"," + _NUM + r"\)(.*)$")
_INVAL_TAIL_RE = re.compile(
    r"^ blocking OCCUPIED cell=\((-?\d+), (-?\d+), (-?\d+)\)(| \(braking margin\)| \(braking margin, actual\))(?:\. .*|\.)?\s*$"
)
_INVAL_CELL_RE = re.compile(r"^ blocking OCCUPIED cell=\((-?\d+), (-?\d+), (-?\d+)\)")
INVAL_CLASS_GEOMETRY = "geometry"
INVAL_CLASS_BRAKING = "braking"
BLOCK_RE = re.compile(
    r"path blocked: start ENU=\(" + _NUM + r"," + _NUM + r"," + _NUM + r"\) -> target ENU=\("
    + _NUM + r"," + _NUM + r"," + _NUM + r"\) first OCCUPIED cell=\((-?\d+), (-?\d+), (-?\d+)\)"
)
REJECT_RE = re.compile(r"target rejected:")
STALE_RE = re.compile(r"target stale \(")
TICK_SLOW_RE = re.compile(r"tick slow:")
GRID_REJECT_RE = re.compile(r"voxel grid rejected:")
GOVERNED_RE = re.compile(r"speed governed:")
DO_SET_MODE_RE = re.compile(r"sent VehicleCommand: DO_SET_MODE")
CRASH_GUARD_RE = re.compile(r"CRASH GUARD: (.*?) -- ")
ODOM_LINE_RE = re.compile(r"odom #(\d+): pos=\(" + _NUM + r"," + _NUM + r"," + _NUM + r"\)")
STAMP_ANCHOR_RE = re.compile(r"stamp anchor: (\d+) ns")
PAIRING_STALE_RE = re.compile(r"odom pairing stale")
NO_TARGET_RE = re.compile(r"Planner returned no target")
TF_JUMP_RE = re.compile(r"Detected jump back in time")
STAMP_SKEW_RE = re.compile(r"stamp skew: latency p50=")
STAMP_SKEW_VALUES_RE = re.compile(r"stamp skew: latency p50=(n/a|[\d.]+)(?:ms)? p95=(n/a|[\d.]+)(?:ms)? fallback=(\d+)/(\d+)")
CLOUD_STALE_DROPPED_RE = re.compile(r"cloud stale dropped: age=")
TF_TRANSFORM_FAILED_RE = re.compile(r"TF transform '.*?' -> '.*?' failed")


@dataclass
class Plan:
    t: float
    line: int
    mode: str
    pos: Tuple[float, float, float]
    target: Tuple[float, float, float]
    yaw: float
    gain: int
    streak: int


@dataclass
class Event:
    t: float
    line: int
    kind: str
    data: Dict = field(default_factory=dict)


@dataclass
class LaunchLogAnalysis:
    path: str
    n_lines: int = 0
    t_first_stamp: Optional[float] = None
    t_last_stamp: Optional[float] = None
    t0: Optional[float] = None  # pilot banner
    pilot: Dict = field(default_factory=dict)
    map_frame_spawn: Optional[Tuple[float, float, float]] = None
    node_init: Optional[Dict] = None
    alt_band_pilot: Optional[Tuple[float, float, float]] = None
    alt_band_planner: Optional[Tuple[float, float, float, float, float]] = None
    counts: Dict[str, int] = field(default_factory=dict)
    plans: List[Plan] = field(default_factory=list)
    transitions: List[Event] = field(default_factory=list)
    done_entries: List[Event] = field(default_factory=list)
    wakes: List[Event] = field(default_factory=list)
    relogs: List[Event] = field(default_factory=list)
    accepts: List[Event] = field(default_factory=list)
    invalidations: List[Event] = field(default_factory=list)
    blocks: List[Event] = field(default_factory=list)
    crash_guards: List[Event] = field(default_factory=list)
    odom_lines: List[Event] = field(default_factory=list)
    proc_deaths: List[Event] = field(default_factory=list)
    first_target: Optional[Event] = None
    do_set_mode_times: List[float] = field(default_factory=list)
    node_prefix: Optional[str] = None
    stamp_skew_last: Optional[Dict] = None

    def count(self, key: str) -> int:
        return self.counts.get(key, 0)


_COUNTED = [
    ("plan_local", None),
    ("plan_global", None),
    ("plan_done", None),
    ("l2g", L2G_RE),
    ("arrived", ARRIVED_RE),
    ("global_reroute_unroutable", GLOBAL_REROUTE_UNROUTABLE_RE),
    ("streak_unroutable_staying_local", STREAK_UNROUTABLE_RE),
    ("unroutable", None),  # sum of the two (kept for older readers)
    ("proc_died", PROC_DIED_RE),
    ("route_invalidated", ROUTE_INVAL_RE),
    ("backstop", BACKSTOP_RE),
    ("all_candidates_blocked", ALL_BLOCKED_RE),
    ("sampler_none", SAMPLER_NONE_RE),
    ("grid_recentered", RECENTER_RE),
    ("cuda_failed", CUDA_FAIL_RE),
    ("gain_band_warn", BAND_WARN_RE),
    ("gain_band_disabled", GAIN_DISABLED_RE),
    ("alt_band", None),
    ("map_frame", MAP_FRAME_RE),
    ("pilot_up", PILOT_UP_RE),
    ("shim_up", SHIM_UP_RE),
    ("swarm_opened", SWARM_RE),
    ("aether_ready", READY_RE),
    ("target_accepted", ACCEPT_RE),
    ("held_invalidated", INVAL_RE),
    ("held_invalidated_braking", None),
    ("path_blocked", BLOCK_RE),
    ("target_rejected", REJECT_RE),
    ("target_stale", STALE_RE),
    ("tick_slow", TICK_SLOW_RE),
    ("voxel_grid_rejected", GRID_REJECT_RE),
    ("speed_governed", GOVERNED_RE),
    ("do_set_mode", DO_SET_MODE_RE),
    ("crash_guard", CRASH_GUARD_RE),
    ("stamp_anchor", STAMP_ANCHOR_RE),
    ("odom_pairing_stale", PAIRING_STALE_RE),
    ("planner_no_target", NO_TARGET_RE),
    ("tf_jump_back", TF_JUMP_RE),
    ("stamp_skew", STAMP_SKEW_RE),
    ("cloud_stale_dropped", CLOUD_STALE_DROPPED_RE),
    ("tf_transform_failed", TF_TRANSFORM_FAILED_RE),
    ("done_entry", DONE_ENTRY_RE),
    ("done_wake", WAKE_RE),
    ("done_relog", RELOG_RE),
]


def classify_invalidation_tail(tail: str) -> Tuple[str, str, Optional[Tuple[int, int, int]]]:
    """(class, cause, cell) from the text after the ENU tuple; unknown tails count as geometry."""
    m = _INVAL_TAIL_RE.match(tail)
    if m is None:
        cm = _INVAL_CELL_RE.match(tail)
        return INVAL_CLASS_GEOMETRY, "unparsed", (int(cm.group(1)), int(cm.group(2)), int(cm.group(3))) if cm else None
    cell = (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    if m.group(4) == " (braking margin)":
        return INVAL_CLASS_BRAKING, "commanded", cell
    if m.group(4) == " (braking margin, actual)":
        return INVAL_CLASS_BRAKING, "actual", cell
    return INVAL_CLASS_GEOMETRY, "guard", cell


def _stamp(line: str) -> Optional[float]:
    m = _TS_RE.search(line)
    if not m:
        return None
    return float(m.group(1)) + float("0." + m.group(2))


def analyze_launch_lines(lines: List[str], drone_ns: str = "drone_1", path: str = "<lines>") -> LaunchLogAnalysis:
    a = LaunchLogAnalysis(path=path, n_lines=len(lines))
    for k, _ in _COUNTED:
        a.counts[k] = 0

    stamps: List[Optional[float]] = [None] * len(lines)
    last: Optional[float] = None
    node_tag = f"[{drone_ns}.aether_exploration]"
    pilot_tag = f"[aether_pilot_{drone_ns}]"
    shim_tag = f"[px4_odom_shim_{drone_ns}]"
    for i, ln in enumerate(lines):
        s = _stamp(ln)
        if s is not None:
            last = s
            if a.t_first_stamp is None:
                a.t_first_stamp = s
            a.t_last_stamp = s
        stamps[i] = last
        if a.node_prefix is None and node_tag in ln:
            pm = _PREFIX_RE.match(ln)
            if pm:
                a.node_prefix = pm.group(1)
    if a.t_first_stamp is not None:
        stamps = [s if s is not None else a.t_first_stamp for s in stamps]
    else:
        stamps = [0.0] * len(lines)

    def mine(ln: str) -> bool:
        if pilot_tag in ln or shim_tag in ln or node_tag in ln:
            return True
        if "[AETHER]" in ln:
            if a.node_prefix is None:
                return True
            pm = _PREFIX_RE.match(ln)
            return pm is not None and pm.group(1) == a.node_prefix
        return not any(tag in ln for tag in ("[aether_pilot_", "[px4_odom_shim_", ".aether_exploration]"))

    for i, ln in enumerate(lines):
        t = stamps[i]
        lineno = i + 1
        if not mine(ln):
            continue
        m = PLAN_RE.search(ln)
        if m:
            mode = m.group(1)
            a.plans.append(
                Plan(
                    t=t,
                    line=lineno,
                    mode=mode,
                    pos=(float(m.group(2)), float(m.group(3)), float(m.group(4))),
                    target=(float(m.group(5)), float(m.group(6)), float(m.group(7))),
                    yaw=float(m.group(8)),
                    gain=int(m.group(9)),
                    streak=int(m.group(10)),
                )
            )
            a.counts["plan_" + mode.lower()] += 1
            continue
        m = DONE_ENTRY_RE.search(ln)
        if m:
            ev = Event(t, lineno, "done_entry", {"from": m.group(1), "live": int(m.group(2)), "retired": int(m.group(3)), "note": "NOT completion evidence" in ln})
            a.done_entries.append(ev)
            a.transitions.append(ev)
            a.counts["done_entry"] += 1
            continue
        m = WAKE_RE.search(ln)
        if m:
            ev = Event(t, lineno, "done_wake", {"reason": m.group(1), "live": int(m.group(2)), "retired": int(m.group(3)), "best_gain": int(m.group(4))})
            a.wakes.append(ev)
            a.transitions.append(ev)
            a.counts["done_wake"] += 1
            continue
        m = RELOG_RE.search(ln)
        if m:
            a.relogs.append(Event(t, lineno, "done_relog", {"live": int(m.group(1)), "retired": int(m.group(2))}))
            a.counts["done_relog"] += 1
            continue
        m = L2G_RE.search(ln)
        if m:
            a.transitions.append(Event(t, lineno, "l2g", {"streak": int(m.group(1))}))
            a.counts["l2g"] += 1
            continue
        m = ARRIVED_RE.search(ln)
        if m:
            a.transitions.append(Event(t, lineno, "arrived", {"cluster": int(m.group(1))}))
            a.counts["arrived"] += 1
            continue
        if GLOBAL_REROUTE_UNROUTABLE_RE.search(ln):
            a.transitions.append(Event(t, lineno, "unroutable"))
            a.counts["global_reroute_unroutable"] += 1
            a.counts["unroutable"] += 1
            continue
        if STREAK_UNROUTABLE_RE.search(ln):
            a.counts["streak_unroutable_staying_local"] += 1
            a.counts["unroutable"] += 1
            continue
        m = PROC_DIED_RE.search(ln)
        if m:
            a.proc_deaths.append(Event(t, lineno, "proc_died", {"proc": m.group(1), "pid": int(m.group(2)), "exit_code": int(m.group(3))}))
            a.counts["proc_died"] += 1
            continue
        m = ACCEPT_RE.search(ln)
        if m:
            a.accepts.append(Event(t, lineno, "accept", {"enu": (float(m.group(1)), float(m.group(2)), float(m.group(3))), "yaw": float(m.group(4))}))
            a.counts["target_accepted"] += 1
            continue
        m = INVAL_RE.search(ln)
        if m:
            cls, cause, cell = classify_invalidation_tail(m.group(4))
            braking = cls == INVAL_CLASS_BRAKING
            data = {"enu": (float(m.group(1)), float(m.group(2)), float(m.group(3))), "cell": cell, "braking": braking, "actual": cause == "actual", "class": cls, "cause": cause}
            if cause == "unparsed":
                data["tail"] = m.group(4)
            a.invalidations.append(Event(t, lineno, "invalidated", data))
            a.counts["held_invalidated"] += 1
            if braking:
                a.counts["held_invalidated_braking"] += 1
            continue
        m = BLOCK_RE.search(ln)
        if m:
            a.blocks.append(Event(t, lineno, "blocked", {"start": (float(m.group(1)), float(m.group(2)), float(m.group(3))), "target": (float(m.group(4)), float(m.group(5)), float(m.group(6))), "cell": (int(m.group(7)), int(m.group(8)), int(m.group(9)))}))
            a.counts["path_blocked"] += 1
            continue
        m = CRASH_GUARD_RE.search(ln)
        if m:
            a.crash_guards.append(Event(t, lineno, "crash_guard", {"cause": m.group(1)}))
            a.counts["crash_guard"] += 1
            continue
        m = DO_SET_MODE_RE.search(ln)
        if m:
            a.do_set_mode_times.append(t)
            a.counts["do_set_mode"] += 1
            continue
        m = PILOT_UP_RE.search(ln)
        if m:
            a.counts["pilot_up"] += 1
            if a.t0 is None:
                a.t0 = t
                a.pilot = {"namespace": m.group(1), "drone_id": int(m.group(2)), "target_sys_id": int(m.group(3))}
            bm = ALT_BAND_PILOT_RE.search(ln)
            if bm:
                a.alt_band_pilot = (float(bm.group(1)), float(bm.group(2)), float(bm.group(3)))
                a.counts["alt_band"] += 1
            continue
        m = ALT_BAND_PLANNER_RE.search(ln)
        if m:
            a.alt_band_planner = tuple(float(m.group(k)) for k in range(1, 6))  # type: ignore[assignment]
            a.counts["alt_band"] += 1
            continue
        m = MAP_FRAME_RE.search(ln)
        if m:
            a.map_frame_spawn = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
            a.counts["map_frame"] += 1
            continue
        m = NODE_INIT_RE.search(ln)
        if m:
            a.node_init = {"gain_band_mode": int(m.group(1)), "flight_band_min_z": float(m.group(2)), "flight_band_max_z": float(m.group(3)), "gain_band_margin_z": float(m.group(4))}
            continue
        m = FIRST_TARGET_RE.search(ln)
        if m and a.first_target is None:
            a.first_target = Event(t, lineno, "first_target", {"enu": (float(m.group(1)), float(m.group(2)), float(m.group(3)))})
            continue
        m = ODOM_LINE_RE.search(ln)
        if m:
            a.odom_lines.append(Event(t, lineno, "odom", {"n": int(m.group(1)), "pos": (float(m.group(2)), float(m.group(3)), float(m.group(4)))}))
            continue
        if STAMP_SKEW_RE.search(ln):
            a.counts["stamp_skew"] += 1
            vm = STAMP_SKEW_VALUES_RE.search(ln)
            if vm:
                a.stamp_skew_last = {"t": t, "line": lineno, "p50_ms": None if vm.group(1) == "n/a" else float(vm.group(1)), "p95_ms": None if vm.group(2) == "n/a" else float(vm.group(2)),
                                     "fallback": int(vm.group(3)), "total": int(vm.group(4))}
            continue
        for key, rx in _COUNTED:
            if rx is not None and key not in ("l2g", "arrived", "global_reroute_unroutable", "streak_unroutable_staying_local", "proc_died", "target_accepted", "held_invalidated", "path_blocked", "crash_guard", "do_set_mode", "map_frame", "pilot_up", "done_entry", "done_wake", "done_relog", "stamp_skew") and rx.search(ln):
                a.counts[key] += 1
    return a


def proc_deaths_in_window(a: LaunchLogAnalysis, t_from: Optional[float], t_to: Optional[float]) -> List[Event]:
    return [e for e in a.proc_deaths if (t_from is None or e.t >= t_from) and (t_to is None or e.t <= t_to)]


def analyze_launch_log(path: str, drone_ns: str = "drone_1") -> LaunchLogAnalysis:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    return analyze_launch_lines(lines, drone_ns=drone_ns, path=path)


DONE_HOLD_S = 60.0
HOVER_TOL_M = 0.05
AIRBORNE_Z_RANGE = (0.7, 3.8)
AIRBORNE_TILT_MAX_DEG = 25.0


@dataclass
class CriterionA:
    passed: bool
    entries: int
    last_entry_t: Optional[float]
    last_entry_live: Optional[int]
    last_entry_retired: Optional[int]
    wakes_after_last_entry: int
    relogs_after_last_entry_bad: int
    final_mode: Optional[str]
    last_transition: Optional[str]
    done_span_s: float
    hover_max_dev_m: Optional[float]
    airborne_at_entry: Optional[bool]
    truth_z_at_entry: Optional[float]
    truth_tilt_at_entry: Optional[float]
    reasons: List[str]

    def as_dict(self) -> Dict:
        return asdict(self)


def criterion_a(
    a: LaunchLogAnalysis,
    truth_state_at: Optional[Callable[[float], Optional[Tuple[float, float]]]] = None,
    hold_s: float = DONE_HOLD_S,
) -> CriterionA:
    reasons: List[str] = []
    entries = a.done_entries
    final_mode = a.plans[-1].mode if a.plans else None
    last_tr = a.transitions[-1].kind if a.transitions else None
    if not entries:
        return CriterionA(False, 0, None, None, None, 0, 0, final_mode, last_tr, 0.0, None, None, None, None, ["no DONE entry"])
    last = entries[-1]
    live, retired = last.data["live"], last.data["retired"]
    wakes_after = sum(1 for w in a.wakes if w.line > last.line)
    relogs_bad = sum(1 for r in a.relogs if r.line > last.line and r.data["retired"] != 0)
    done_plans = [p for p in a.plans if p.line > last.line and p.mode == "Done"]
    span = (done_plans[-1].t - done_plans[0].t) if len(done_plans) >= 2 else 0.0
    hover_dev = None
    if done_plans:
        hover_dev = max(max(abs(p.target[k] - p.pos[k]) for k in range(3)) for p in done_plans)
    # retired is a subset of live; give-ups are reported, never a failure.
    if live != retired:
        reasons.append(f"last DONE entry has live={live} retired={retired} (a live unretired cluster remains; DONE requires live == retired)")
    if wakes_after:
        reasons.append(f"{wakes_after} DONE -> LOCAL wake(s) after last entry")
    if final_mode != "Done":
        reasons.append(f"final Plan mode is {final_mode}, not Done")
    if last_tr != "done_entry":
        reasons.append(f"last transition token is {last_tr}, not a DONE entry")
    if span < hold_s:
        reasons.append(f"Plan[Done] span {span:.1f} s < {hold_s:.0f} s")
    if hover_dev is not None and hover_dev > HOVER_TOL_M:
        reasons.append(f"Plan[Done] hover target deviates {hover_dev:.2f} m from pos (> {HOVER_TOL_M})")
    airborne = None
    tz = ttilt = None
    if truth_state_at is not None:
        st = truth_state_at(last.t)
        if st is not None:
            tz, ttilt = st
            airborne = AIRBORNE_Z_RANGE[0] <= tz <= AIRBORNE_Z_RANGE[1] and ttilt < AIRBORNE_TILT_MAX_DEG
            if not airborne:
                reasons.append(f"not airborne/level at DONE entry (z={tz:.2f}, tilt={ttilt:.1f} deg)")
        else:
            reasons.append("no truth sample at DONE entry epoch")
    return CriterionA(
        passed=not reasons,
        entries=len(entries),
        last_entry_t=last.t,
        last_entry_live=live,
        last_entry_retired=retired,
        wakes_after_last_entry=wakes_after,
        relogs_after_last_entry_bad=relogs_bad,
        final_mode=final_mode,
        last_transition=last_tr,
        done_span_s=span,
        hover_max_dev_m=hover_dev,
        airborne_at_entry=airborne,
        truth_z_at_entry=tz,
        truth_tilt_at_entry=ttilt,
        reasons=reasons,
    )


TRIGGER2_RULE = ("p3c (user decision U1): an exact 2-dp re-accept after an in-flight invalidation counts toward D only when a "
                 "GEOMETRY-class invalidation of that tuple precedes it (no qualifier = corridor/shell/target-cell guard; an "
                 "unparsed qualifier counts as geometry, fail-closed); re-accepts preceded only by braking-momentum invalidations "
                 "(' (braking margin)' / ' (braking margin, actual)') are a WATCH row, never FAIL; pre-liftoff invalidations are "
                 "reported, never counted")


def trigger2_classified(a: LaunchLogAnalysis, tol_m: float = 0.005, liftoff_t: Optional[float] = None) -> Dict[str, List[Dict]]:
    """Invalidations later re-accepted at the same tuple: hits, watch, governed, pre-liftoff."""

    def same(p, q) -> bool:
        return all(abs(p[k] - q[k]) < tol_m for k in range(3))

    def in_flight(ev: Event) -> bool:
        return liftoff_t is None or ev.t >= liftoff_t

    out: Dict[str, List[Dict]] = {"hits": [], "watch": [], "governed": [], "pre": []}
    for inv in a.invalidations:
        e = inv.data["enu"]
        later = [acc for acc in a.accepts if acc.line > inv.line and same(acc.data["enu"], e)]
        if not later:
            continue
        cls = inv.data.get("class", INVAL_CLASS_GEOMETRY)
        rec = {"invalidated_t": inv.t, "line": inv.line, "enu": list(e), "class": cls, "cause": inv.data.get("cause"), "reaccepts": len(later), "first_reaccept_dt": later[0].t - inv.t,
               "braking": inv.data.get("braking"), "actual": inv.data.get("actual"), "reaccepts_after_liftoff": sum(1 for acc in later if liftoff_t is None or acc.t >= liftoff_t)}
        if "tail" in inv.data:
            rec["tail"] = inv.data["tail"]
        if not in_flight(inv):
            out["pre"].append(rec)
            continue
        if cls != INVAL_CLASS_BRAKING:
            out["hits"].append(rec)
            continue
        geo_lines = [g.line for g in a.invalidations
                     if g.data.get("class", INVAL_CLASS_GEOMETRY) != INVAL_CLASS_BRAKING and in_flight(g) and same(g.data["enu"], e)]
        first_geo = min(geo_lines) if geo_lines else None
        own = [acc for acc in later if first_geo is None or acc.line < first_geo]
        rec["reaccepts_braking_only"] = len(own)
        rec["reaccepts_after_geometry"] = len(later) - len(own)
        if own:
            rec["first_braking_only_reaccept_dt"] = own[0].t - inv.t
            out["watch"].append(rec)
        else:
            rec["governing_geometry_line"] = first_geo
            out["governed"].append(rec)
    return out


def trigger2_reaccepts(a: LaunchLogAnalysis, tol_m: float = 0.005, liftoff_t: Optional[float] = None) -> Tuple[List[Dict], List[Dict]]:
    c = trigger2_classified(a, tol_m=tol_m, liftoff_t=liftoff_t)
    return c["hits"], c["pre"]


def invalidation_storm(a: LaunchLogAnalysis, t_air0: Optional[float], t_air1: Optional[float], window_s: float = 60.0) -> float:
    """Max sliding-window rate (per s) of held-target invalidations airborne."""
    ts = sorted(e.t for e in a.invalidations if (t_air0 is None or e.t >= t_air0) and (t_air1 is None or e.t <= t_air1))
    best = 0
    j = 0
    for i in range(len(ts)):
        while ts[i] - ts[j] > window_s:
            j += 1
        best = max(best, i - j + 1)
    return best / window_s


def longest_block_train(a: LaunchLogAnalysis) -> int:
    evs = sorted([(e.line, "b") for e in a.blocks] + [(e.line, "a") for e in a.accepts])
    best = cur = 0
    for _, k in evs:
        if k == "b":
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def accept_rate_inflight(a: LaunchLogAnalysis, t_air0: Optional[float], t_air1: Optional[float]) -> Tuple[float, int]:
    if t_air0 is None or t_air1 is None or t_air1 <= t_air0:
        return 0.0, 0
    inflight = [e for e in a.accepts if t_air0 <= e.t <= t_air1]
    distinct = len({e.data["enu"] for e in inflight})
    return len(inflight) / (t_air1 - t_air0), distinct
