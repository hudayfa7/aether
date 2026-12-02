# SPDX-License-Identifier: Apache-2.0
"""Flight verdict: each criterion's value vs threshold; exit 0 PASS, 1 FAIL, 2 VOID."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import tempfile
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from . import JUDGE_VERSION, judge_record
from . import contacts as contacts_mod
from . import coverage as coverage_mod
from . import launchlog as ll
from . import lifecycle as lc_mod
from . import offset as offset_mod
from . import pxhlog
from . import quadrants as quad_mod
from . import timing as timing_mod
from . import truth as truth_mod
from . import world as world_mod
from .world import EXPECTED_SOLIDS

TRUTH_MIN_HZ = 40.0
SPAWN_AGREE_M = 0.05
INVAL_STORM_MAX_PER_S = 0.5
FLIGHT_BAND = (1.0, 3.5)
BAND_ALIGN_DZ_MAX_M = 0.3
BAND_ALIGN_TIGHT_DZ_M = 0.15
BAND_ALIGN_TOL_M = 0.2
BAND_ALIGN_MIN_FRACTION = 0.9
BAG_STATUS_MAX_GAP_S = 2.0
BAG_STATUS_EDGE_SLACK_S = 1.0


@dataclass
class Row:
    id: str
    name: str
    value: Any
    threshold: str
    status: str  # PASS | FAIL | VOID | WARN | INFO
    detail: str = ""

    def as_dict(self) -> Dict:
        return {"id": self.id, "name": self.name, "value": self.value, "threshold": self.threshold, "status": self.status, "detail": self.detail}


@dataclass
class VerdictInputs:
    launch_log: str
    gz_truth: str
    world: str
    out_dir: str
    bag: Optional[str] = None
    pxh_log: Optional[str] = None
    ns: str = "drone_1"
    model: str = "x500_depth_1"
    # None: derived from the flown world SDF.
    seed: Optional[int] = None
    layout: Optional[str] = None
    coverage_json: Optional[str] = None
    snapshot: Optional[str] = None
    skip_coverage: bool = False
    frame_offset: Optional[Tuple[float, float, float]] = None
    end_t: Optional[float] = None
    arm_t: Optional[float] = None
    expected_spawn: Optional[Tuple[float, float, float]] = None
    check_regenerate: bool = True
    pxh_log_end_offset: Optional[int] = None  # bytes of the PX4 log at flight end (harness-recorded)
    end_reason: Optional[str] = None
    end_detail: Optional[str] = None
    rendering: Optional[str] = None
    manifest: Optional[str] = None
    cloud_count: Optional[int] = None
    spawn_angle_deg: Optional[float] = None


def _fmt3(v) -> str:
    if v is None:
        return "None"
    return "(" + ", ".join(f"{float(x):.2f}" for x in v) + ")"


def _rel(t: Optional[float], t0: Optional[float]) -> Optional[float]:
    if t is None or t0 is None:
        return None
    return round(t - t0, 1)


def _cause_counts(recs: Sequence[Dict]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for r in recs:
        out[str(r.get("cause"))] = out.get(str(r.get("cause")), 0) + 1
    return dict(sorted(out.items()))


def _t2_digest(recs: Sequence[Dict], t0: Optional[float]) -> str:
    return "; ".join(f"{r['enu']} {r.get('cause')} at t+{_rel(r['invalidated_t'], t0)} x{r.get('reaccepts_braking_only', r['reaccepts'])}" for r in recs)


def regenerate_matches(world_path: str, seed: int, layout: str) -> Optional[bool]:
    """Regenerate the world and compare sha256; None if the generator is unavailable."""
    ws = os.environ.get("AETHER_WS", os.path.expanduser("~/aether_ws"))
    exe = os.path.join(ws, "install", "aether_scenario_gen", "lib", "aether_scenario_gen", "generate")
    if not os.path.exists(exe):
        return None
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "regen.sdf")
        try:
            res = subprocess.run([exe, "--seed", str(seed), "--layout", layout, "--output", out], capture_output=True, text=True, timeout=120)
        except Exception:  # noqa: BLE001
            return None
        if res.returncode != 0 or not os.path.exists(out):
            return None
        return sha256_file(out) == sha256_file(world_path)


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def bag_status_spans(status_t: Optional[np.ndarray], arm_t: Optional[float], end_t: Optional[float],
                     max_gap_s: float = BAG_STATUS_MAX_GAP_S, slack_s: float = BAG_STATUS_EDGE_SLACK_S) -> Tuple[bool, str]:
    if status_t is None or len(status_t) < 2:
        return False, "no/too few status samples"
    t = np.asarray(status_t, dtype=float)
    if arm_t is not None and t[0] > arm_t - slack_s + max_gap_s:
        return False, f"status starts {t[0] - arm_t:.1f} s after arm"
    if end_t is not None and t[-1] < end_t + slack_s - max_gap_s:
        return False, f"status ends {end_t - t[-1]:.1f} s before end"
    lo = arm_t - slack_s if arm_t is not None else t[0]
    hi = end_t + slack_s if end_t is not None else t[-1]
    m = (t >= lo) & (t <= hi)
    if m.sum() < 2:
        return False, "no status samples in the flight window"
    g = float(np.max(np.diff(t[m])))
    if g > max_gap_s:
        return False, f"status gap {g:.1f} s > {max_gap_s:.0f} s in flight"
    return True, f"spans flight, max gap {g:.2f} s"


def failsafe_decision(pxh_count_truncated: Optional[int], pxh_count_full: Optional[int], bag_inflight_events: Optional[int],
                      bag_spans: bool, mark_present: bool) -> Tuple[int, str, Optional[str], Optional[str]]:
    """Failsafe count: max of the flight-bounded sources, else the whole PX4 log."""
    candidates: List[Tuple[int, str]] = []
    if bag_spans and bag_inflight_events is not None:
        candidates.append((bag_inflight_events, "bag vehicle_status.failsafe (in-flight)"))
    if mark_present and pxh_count_truncated is not None:
        candidates.append((pxh_count_truncated, "PX4 log truncated at the flight-end mark"))
    warning = None
    contradiction = None
    if not candidates:
        v = int(pxh_count_full or 0)
        return v, "PX4 log (untruncated; no bag status span and no byte mark)", None, None
    value, source = max(candidates, key=lambda c: c[0])
    if len(candidates) == 2:
        bag_v, px_v = candidates[0][0], candidates[1][0]
        if px_v > bag_v:
            contradiction = (f"PX4 log shows 'Failsafe activated' x{px_v} BEFORE the flight-end byte mark but the bag's vehicle_status "
                             f"shows {bag_v} in-flight failsafe edge(s): data-integrity contradiction (not teardown)")
        source = "max(bag in-flight edges, PX4 log before the byte mark)"
    elif bag_spans and pxh_count_full and pxh_count_full > value and not mark_present:
        warning = (f"PX4 log has 'Failsafe activated' x{pxh_count_full} (untruncated) but the bag shows {value} in-flight "
                   f"failsafe event(s): the extra line(s) are post-flight (teardown offboard-loss), not flight events")
    return int(value), source, warning, contradiction


def trigger1_gt_diagnostic(
    rep: contacts_mod.ContactReport,
    accepts: Sequence[ll.Event],
    odom_pos_at: Callable[[float], Optional[Tuple[float, float, float]]],
    offset: Optional[Tuple[float, float, float]],
    walls: Sequence[world_mod.Solid],
) -> List[Dict]:
    hits: List[Dict] = []
    if offset is None:
        return hits
    for e in rep.contacts:
        prior = [a for a in accepts if a.t <= e.t_start]
        if not prior:
            continue
        acc = prior[-1]
        p = odom_pos_at(acc.t)
        if p is None:
            continue
        p0 = tuple(p[k] + offset[k] for k in range(3))
        p1 = tuple(acc.data["enu"][k] + offset[k] for k in range(3))
        for w in walls:
            if world_mod.segment_intersects_box(p0, p1, w):
                hits.append({"episode": e.idx, "accept_t": acc.t, "target_world": [round(v, 2) for v in p1], "wall": w.name})
                break
    return hits


def _finish(out: Dict[str, Any], rows: List[Row], void: List[str], fail: List[str], warn: List[str]) -> Dict:
    if void:
        verdict, code = "VOID", 2
    elif fail:
        verdict, code = "FAIL", 1
    else:
        verdict, code = "PASS", 0
    out["rows"] = [r.as_dict() for r in rows]
    out["void_reasons"] = void
    out["fail_reasons"] = fail
    out["warnings"] = warn
    out["verdict"] = verdict
    out["exit_code"] = code

    def _st(cid: str) -> str:
        return next((r.status for r in rows if r.id == cid), "VOID")

    out["criteria_summary"] = {"A": _st("A"), "B": _st("B"), "C": _st("C"), "D": _st("D"),
                               "passed_count": sum(1 for r in rows if r.id in ("A", "B", "C", "D") and r.status == "PASS")}
    return out


def compute_verdict(inp: VerdictInputs) -> Dict:
    rows: List[Row] = []
    void: List[str] = []
    fail: List[str] = []
    warn: List[str] = []
    out: Dict[str, Any] = {"inputs": {k: (list(v) if isinstance(v, tuple) else v) for k, v in inp.__dict__.items()}}
    out["rendering"] = inp.rendering
    out["judge"] = judge_record()
    out["judge_version"] = JUDGE_VERSION

    # Derive the layout first so a non-rooms world is named before the regions refuse it.
    layout: Optional[str] = inp.layout
    try:
        solids = world_mod.parse_sdf_solids(inp.world)
        layout = layout or world_mod.layout_from_solids(solids)
        regions = world_mod.regions_from_solids(solids)
        with open(inp.world, "r", encoding="utf-8") as fh:
            world_name = world_mod.world_name_from_sdf_text(fh.read())
    except (ValueError, OSError) as exc:
        void.append(f"world SDF unusable: {exc}")
        out["world"] = {"path": inp.world, "error": str(exc), "layout": layout, "layout_source": "caller" if inp.layout is not None else "world solids"}
        out.update({"t0": None, "lifecycle": {}, "offset": {}, "contacts": {"episodes": [], "standoff_m": None, "proximity_samples": 0, "proximity_samples_at_0p35": 0, "tilt_excursions": []},
                    "quadrants": {"entered_count": 0, "entered": [], "entered_strict": [], "dwell_s": {}, "census_pct": {}}, "inventory": {}, "m2": {}, "gain_stats": {}, "coverage": None})
        for cid, name in (("A", "Stops on its own"), ("B", "Flight-band coverage"), ("C", "Quadrant rooms entered"), ("D", "Wall contacts")):
            rows.append(Row(cid, name, None, "", "VOID", "world unusable"))
        return _finish(out, rows, void, fail, warn)
    seed = inp.seed if inp.seed is not None else world_mod.seed_from_world_name(world_name)
    out["world"] = {"path": inp.world, "sha256": sha256_file(inp.world), "solids": len(solids), "regions": regions.__dict__, "name": world_name, "seed": seed, "layout": layout,
                    "seed_source": "caller" if inp.seed is not None else "world name", "layout_source": "caller" if inp.layout is not None else "world solids"}
    exp_solids = EXPECTED_SOLIDS.get((seed, layout)) if seed is not None else None
    if seed is None:
        void.append(f"world name {world_name!r} carries no generator seed and none was given: world not bound")
    elif exp_solids is None:
        void.append(f"no EXPECTED_SOLIDS binding for seed {seed}/{layout}: world not bound (add the entry + its hermetic test)")
    elif len(solids) != exp_solids:
        void.append(f"world has {len(solids)} solids, expected {exp_solids} for seed {seed}/{layout}")
    if inp.check_regenerate and seed is not None:
        rm = regenerate_matches(inp.world, seed, layout)
        out["world"]["regenerate_matches"] = rm
        if rm is False:
            void.append("world SDF != regenerated world for seed/layout")
        elif rm is None:
            void.append("world regenerate check could not run (generator entry point unavailable): world not bound")
    rows.append(Row("M3.world", "World binding", f"solids={len(solids)} regenerate={out['world'].get('regenerate_matches', 'skipped')} name={world_name}",
                    f"solids=={exp_solids} for seed {seed}/{layout}, regenerate identical", "VOID" if any(r.startswith(("world", "no EXPECTED_SOLIDS")) for r in void) else ("PASS" if inp.check_regenerate else "WARN"),
                    "" if inp.check_regenerate else "regenerate check skipped by caller"))

    tracks = truth_mod.parse_truth_file(inp.gz_truth)
    track = tracks.get(inp.model)
    if track is None or len(track) == 0:
        void.append(f"gz truth has no samples for model {inp.model} (models: {list(tracks)})")
        track = truth_mod.make_track(inp.model, [], np.zeros((0, 3)))
    la = ll.analyze_launch_log(inp.launch_log, drone_ns=inp.ns)
    t0 = la.t0
    px = pxhlog.analyze_pxh_log(inp.pxh_log, end_offset=inp.pxh_log_end_offset) if inp.pxh_log and os.path.exists(inp.pxh_log) else None
    px_full = pxhlog.analyze_pxh_log(inp.pxh_log) if (px is not None and inp.pxh_log_end_offset is not None) else px
    end_t = inp.end_t if inp.end_t is not None else (float(track.t[-1]) if len(track) else None)
    life = lc_mod.lifecycle(track, end_t=end_t)
    out["t0"] = t0
    out["end_t"] = end_t
    out["end_reason"] = {"reason": inp.end_reason, "detail": inp.end_detail}
    out["inventory"] = dict(la.counts)
    out["launch"] = {
        "t_first_stamp": la.t_first_stamp, "t_last_stamp": la.t_last_stamp, "pilot": la.pilot, "map_frame_spawn": la.map_frame_spawn,
        "node_init": la.node_init, "alt_band_pilot": la.alt_band_pilot, "alt_band_planner": la.alt_band_planner,
        "first_target_t": la.first_target.t if la.first_target else None, "crash_guards": [e.data for e in la.crash_guards],
        "transitions": [{"t": e.t, "t_rel": _rel(e.t, t0), "kind": e.kind, **{k: v for k, v in e.data.items() if k != "note"}} for e in la.transitions],
        "do_set_mode_times": la.do_set_mode_times,
        "proc_deaths": [{"t": e.t, "t_rel": _rel(e.t, t0), **e.data} for e in la.proc_deaths],
    }
    out["lifecycle"] = {**life.as_dict(), "liftoff_rel": _rel(life.liftoff_t, t0), "last_airborne_rel": _rel(life.last_airborne_t, t0), "mission_loss_rel": _rel(life.mission_loss_t, t0)}
    out["pxh"] = px.as_dict() if px else None
    out["pxh_full_log_counts"] = px_full.counts if px_full else None

    integ = lc_mod.truth_integrity(track, inp.arm_t, inp.end_t, life.liftoff_t)
    out["truth_integrity"] = integ
    for r in integ["reasons"]:
        void.append("truth: " + r)
    rows.append(Row("M3.truth_span", "gz truth covers the flight",
                    f"first={_rel(integ['t_first'], t0)} last={_rel(integ['t_last'], t0)} covers_arm={integ['covers_arm']} covers_end={integ['covers_end']} max_gap_after_liftoff={integ['max_gap_after_liftoff_s'] and round(integ['max_gap_after_liftoff_s'], 3)}s@t+{_rel(integ['max_gap_at'], t0)} ({integ['gap_basis']})",
                    f"starts <= arm, ends >= end-{lc_mod.TRUTH_END_SLACK_S:.0f}s, gap <= {lc_mod.TRUTH_MAX_GAP_S} s", "VOID" if integ["reasons"] else "PASS", "; ".join(integ["reasons"])))

    bag = None
    if inp.bag and os.path.isdir(inp.bag):
        try:
            from . import bagio
            bag = bagio.read_bag(inp.bag, ns=inp.ns)
            out["bag"] = bag.as_dict()
        except Exception as exc:  # noqa: BLE001
            warn.append(f"bag unreadable: {exc}")
            out["bag"] = {"error": str(exc)}
    else:
        out["bag"] = None

    flight_end = end_t
    if life.mission_loss_t is not None:
        flight_end = life.mission_loss_t + lc_mod.GROUNDED_LOSS_S if end_t is None else min(end_t, life.mission_loss_t + lc_mod.GROUNDED_LOSS_S)
    crep = contacts_mod.find_contacts(track, solids, liftoff_t=life.liftoff_t, flight_end_t=flight_end)
    qrep = quad_mod.quadrant_census(track, regions)
    out["contacts"] = crep.as_dict()
    out["quadrants"] = qrep.as_dict()
    for e in out["contacts"]["episodes"]:
        e["t_start_rel"] = _rel(e["t_start"], t0)
        e["t_end_rel"] = _rel(e["t_end"], t0)
    out["quadrants"]["transits_rel"] = [[_rel(t, t0), a, b] for (t, a, b) in qrep.transits]

    odom_pos_at: Callable[[float], Optional[Tuple[float, float, float]]]
    if inp.frame_offset is not None:
        est = offset_mod.OffsetEstimate(tuple(inp.frame_offset), 0, None, 0, None, None, "override")
    elif bag is not None and bag.odom is not None:
        est = offset_mod.estimate_offset(bag.odom.t, bag.odom.xyz, track, exclude_windows=contacts_mod.contact_windows(crep), liftoff_t=life.liftoff_t)
    else:
        est = offset_mod.offset_from_plan_lines([(p.t, p.pos) for p in la.plans], track, exclude_windows=contacts_mod.contact_windows(crep), liftoff_t=life.liftoff_t)
        if est.offset is not None:
            warn.append("frame offset from Plan lines (no bag odom): coarse")
    out["offset"] = est.as_dict()
    out["offset_prearm"] = {"offset": est.prearm, "n_pairs": est.n_pairs_prearm, "xy_consistency_m": est.xy_consistency_m}
    if est.consistent is False:
        warn.append(f"offset airborne-vs-prearm xy disagreement {est.xy_consistency_m:.2f} m > 0.15 m")

    if bag is not None and bag.odom is not None and len(bag.odom):
        ot, oxyz = bag.odom.t, bag.odom.xyz

        def odom_pos_at(t: float) -> Optional[Tuple[float, float, float]]:
            j = int(np.searchsorted(ot, t))
            j = min(max(j, 0), len(ot) - 1)
            if abs(ot[j] - t) > 0.5:
                return None
            return tuple(float(v) for v in oxyz[j])
    else:
        plan_t = np.array([p.t for p in la.plans]) if la.plans else np.zeros(0)

        def odom_pos_at(t: float) -> Optional[Tuple[float, float, float]]:
            if plan_t.size == 0:
                return None
            j = int(np.argmin(np.abs(plan_t - t)))
            if abs(plan_t[j] - t) > 1.5:
                return None
            return la.plans[j].pos

    zst = lc_mod.airborne_z_stats(track, life, FLIGHT_BAND, BAND_ALIGN_TOL_M)
    out["band_alignment"] = {"offset_dz": None if est.offset is None else est.offset[2], "z_stats": zst}
    ba_reasons: List[str] = []
    if est.offset is not None and abs(est.offset[2]) > BAND_ALIGN_DZ_MAX_M:
        ba_reasons.append(f"odom->gz dz {est.offset[2]:+.2f} m exceeds {BAND_ALIGN_DZ_MAX_M} m: the odom-frame flight band [1.0,3.5] maps to gz [{FLIGHT_BAND[0] + est.offset[2]:.2f},{FLIGHT_BAND[1] + est.offset[2]:.2f}]")
    if zst["in_band_fraction"] is not None and zst["in_band_fraction"] < BAND_ALIGN_MIN_FRACTION:
        ba_reasons.append(f"only {100 * zst['in_band_fraction']:.0f} % of cruise truth z inside [{zst['band_tol'][0]:.1f},{zst['band_tol'][1]:.1f}] (need >= {100 * BAND_ALIGN_MIN_FRACTION:.0f} %)")
    for r in ba_reasons:
        void.append("band alignment: " + r)
    rows.append(Row("M3.band_align", "Band alignment (truth frame)",
                    f"dz={None if est.offset is None else round(est.offset[2], 2)} cruise z p5/p50/p95={zst['p5'] and round(zst['p5'], 2)}/{zst['p50'] and round(zst['p50'], 2)}/{zst['p95'] and round(zst['p95'], 2)} in-band={zst['in_band_fraction'] and round(100 * zst['in_band_fraction'], 1)}%",
                    f"|dz| <= {BAND_ALIGN_DZ_MAX_M} m, >= {100 * BAND_ALIGN_MIN_FRACTION:.0f}% of cruise z in band +-{BAND_ALIGN_TOL_M}", "VOID" if ba_reasons else "PASS", "; ".join(ba_reasons)))
    dz = None if est.offset is None else float(est.offset[2])
    tight_ok = dz is not None and abs(dz) <= BAND_ALIGN_TIGHT_DZ_M
    tight_detail = "" if tight_ok else ("no offset estimate" if dz is None else f"|dz| {abs(dz):.2f} m > {BAND_ALIGN_TIGHT_DZ_M} m: EKF height reference not baro-clean (P0: EKF2_HGT_REF=0 / EKF2_GPS_CTRL=5 + ekf2 restart); verdict unaffected")
    if dz is not None and not tight_ok:
        warn.append("band_align_tight: " + tight_detail)
    rows.append(Row("M3.band_align_tight", "Band alignment, tight (P0 info)", f"dz={None if dz is None else round(dz, 2)}",
                    f"|dz| <= {BAND_ALIGN_TIGHT_DZ_M} m (informational; VOID gate stays {BAND_ALIGN_DZ_MAX_M})", "INFO" if tight_ok else "WARN", tight_detail))

    ca = ll.criterion_a(la, lambda t: lc_mod.truth_state_at(track, t))
    out["criterion_a"] = ca.as_dict()
    rows.append(Row("A", "Stops on its own: DONE held >= 60 s airborne",
                    f"entries={ca.entries} last(live={ca.last_entry_live},retired={ca.last_entry_retired}) final={ca.final_mode} span={ca.done_span_s:.0f}s",
                    "entries>=1, live==retired, no wake after, final Done, span>=60 s, airborne", "PASS" if ca.passed else "FAIL", "; ".join(ca.reasons)))
    if not ca.passed:
        fail.append("A: " + "; ".join(ca.reasons))
    rows.append(Row("A.give_ups", "Give-ups at DONE (clusters retired at the last DONE entry)", ca.last_entry_retired,
                    "reported, never FAIL (owner decision 2026-11-30)", "INFO"))

    cov: Optional[coverage_mod.CoverageRead] = None
    cov_seed = seed if seed is not None else -1
    if inp.coverage_json and os.path.exists(inp.coverage_json):
        with open(inp.coverage_json) as fh:
            cov = coverage_mod.read_from_json(json.load(fh), cov_seed, layout, json_path=inp.coverage_json, snapshot_path=inp.snapshot)
    elif not inp.skip_coverage and inp.bag and os.path.isdir(inp.bag) and est.offset is not None and seed is not None:
        cov = coverage_mod.compute_coverage(inp.bag, inp.out_dir, est.offset, ns=inp.ns, seed=seed, layout=layout, snapshot_path=inp.snapshot)
    out["coverage"] = cov.as_dict() if cov else None
    if cov is None:
        void.append("coverage not computed (no bag / skipped)")
        rows.append(Row("B", "Flight-band coverage", None, ">= 90.00 %", "VOID", "not computed"))
    else:
        for r in cov.void_reasons:
            void.append("B: " + r)
        for r in cov.warn_reasons:
            warn.append("B: " + r)
        status = "VOID" if cov.void_reasons else ("PASS" if cov.passed else "FAIL")
        rows.append(Row("B", "Flight-band coverage", None if cov.pct is None else f"{cov.pct:.4f} % ({cov.covered}/{cov.denominator})", ">= 90.00 % (covered*100 >= 90*denominator)", status,
                        f"secondary FREE-only {cov.secondary_pct:.2f} %, sanity {100*(cov.sanity_fraction or 0):.1f} %, offset {_fmt3(cov.offset)}" if cov.pct is not None else (cov.error or "")))
        if status == "FAIL":
            fail.append(f"B: coverage {cov.pct:.4f} % < 90.00 %")
    mi_frac = cov.sanity_fraction if cov is not None else None
    mi_status, mi_detail = timing_mod.map_integrity_read(mi_frac)
    if mi_status == "WARN":
        warn.append("M1.map_integrity: " + mi_detail)
    rows.append(Row("M1.map_integrity", "Map integrity (observed FREE inside a true solid)",
                    None if mi_frac is None else f"{100.0 * mi_frac:.2f} % ({cov.observed_free_in_solid}/{cov.observed_cells})",
                    f"<= {100.0 * timing_mod.MAP_INTEGRITY_WARN_FRACTION:.0f} % (WARN above; VOID stays {100 * coverage_mod.SANITY_MAX_FRACTION:.0f} %)", mi_status, mi_detail))

    snap_path = (cov.snapshot_path if cov and cov.snapshot_path else inp.snapshot)
    room_cells: Optional[Dict[str, int]] = None
    if snap_path and os.path.exists(snap_path) and est.offset is not None:
        try:
            room_cells = quad_mod.room_observed_census(snap_path, est.offset, regions, FLIGHT_BAND)
        except Exception as exc:  # noqa: BLE001
            warn.append(f"room observed-cell census failed: {exc}")
    qrep.observed_free_cells = room_cells
    out["quadrants"]["observed_free_cells"] = room_cells
    c_reasons: List[str] = []
    missing = [r for r in world_mod.ROOMS if r not in qrep.entered]
    if missing:
        c_reasons.append(f"not entered: {missing} (by dwell {qrep.entered_by_dwell}, by door {qrep.entered_by_door})")
    unsensed: List[str] = []
    if room_cells is not None:
        unsensed = [r for r in world_mod.ROOMS if room_cells.get(r, 0) <= 0]
        if unsensed:
            c_reasons.append(f"no observed FREE cell in the flight band for {unsensed}")
    c_ok = not c_reasons
    rows.append(Row("C", "Quadrant rooms entered", f"{qrep.count}/4 {qrep.entered} (loose {qrep.entered_loose}); sensed cells {room_cells}",
                    "4/4: contiguous dwell >= 5 s, 2 m inside, level, doorway crossing; > 0 observed FREE cells per room when a snapshot exists",
                    "PASS" if c_ok else "FAIL", f"dwell {json.dumps({k: round(v, 1) for k, v in qrep.dwell_s.items()})}; census {json.dumps({k: round(v, 1) for k, v in qrep.census_pct.items()})}; " + "; ".join(c_reasons)))
    if not c_ok:
        fail.append(f"C: {qrep.count}/4 quadrants entered" + (f"; unsensed {unsensed}" if unsensed else ""))

    walls = world_mod.wall_like(solids)
    t1 = trigger1_gt_diagnostic(crep, la.accepts, odom_pos_at, est.offset, walls)
    t2c = ll.trigger2_classified(la, liftoff_t=life.liftoff_t)
    t2, t2_pre, t2_watch, t2_gov = t2c["hits"], t2c["pre"], t2c["watch"], t2c["governed"]
    out["m4"] = {"trigger1_gt_diag_accept_crosses_true_wall": t1, "trigger1_imaged_wall": None,
                 "trigger1_note": "GT diagnostic: the accept segment crosses a TRUE wall box; the spec's IMAGED-wall check needs the bag grid at the accept epoch and is not evaluated (run-5 imaged count = 0 per RUN5_FORENSICS M4(a))",
                 "trigger2_rule": ll.TRIGGER2_RULE, "trigger2_exact_reaccept": t2, "trigger2_braking_watch": t2_watch, "trigger2_braking_after_geometry": t2_gov,
                 "trigger2_preliftoff_reaccepts": t2_pre}
    n_contacts = len(crep.contacts)
    d_ok = n_contacts == 0 and not t1 and not t2
    first_contact = crep.contacts[0] if crep.contacts else None
    rows.append(Row("D", "Wall contacts (corroborated) + M4 triggers",
                    f"contacts={n_contacts} near-miss={len(crep.near_misses)} trig1(GT-diag)={len(t1)} trig2={len(t2)} (geometry-class; braking watch {len(t2_watch)}; pre-liftoff {len(t2_pre)})",
                    f"0 contacts (proximity < {crep.standoff_m} m corroborated, or < {contacts_mod.BODY_CERTAIN_M} m, or |dv/dt| > 4 near a solid), 0 triggers "
                    "(trigger #2: re-accepts after GEOMETRY-class invalidations, user decision U1)", "PASS" if d_ok else "FAIL",
                    (f"first contact t+{_rel(first_contact.t_start, t0)} {first_contact.model} dmin={first_contact.dmin:.3f} m tilt_pk={first_contact.tilt_pk:.1f} accel_pk={first_contact.accel_pk:.1f} [{first_contact.reason}]" if first_contact else "") +
                    (f"; max tilt {crep.max_tilt_deg:.1f} deg" if crep.max_tilt_deg else "") + f"; derivatives on {crep.derivative_basis} time"))
    if not d_ok:
        fail.append(f"D: contacts={n_contacts} trig1={len(t1)} trig2={len(t2)}")
    rows.append(Row("D.watch", "M4 trigger #2 braking-momentum re-commits (watch, user decision U1)",
                    f"watch={len(t2_watch)} tuples={len({tuple(h['enu']) for h in t2_watch})} causes={_cause_counts(t2_watch)}; braking-after-geometry={len(t2_gov)} (counted in D through the geometry record)",
                    "reported, never FAIL: an exact re-accept preceded only by ' (braking margin)' / ' (braking margin, actual)' invalidations",
                    "WARN" if t2_watch else "INFO", _t2_digest(t2_watch, t0)))
    if t2_watch:
        warn.append(f"D.watch: {len(t2_watch)} braking-momentum re-commit(s) on {len({tuple(h['enu']) for h in t2_watch})} tuple(s) {_cause_counts(t2_watch)} "
                    "(re-accepted after a braking-arm invalidation only; user decision U1: watched, never FAIL)")
    if crep.near_misses:
        warn.append(f"D: {len(crep.near_misses)} uncorroborated proximity episode(s) < {crep.standoff_m} m (near-miss): " + "; ".join(f"t+{_rel(e.t_start, t0)} {e.model} dmin={e.dmin:.3f}" for e in crep.near_misses))
    if t2_pre:
        warn.append(f"D: {len(t2_pre)} exact re-accept(s) after invalidation BEFORE liftoff (takeoff-tuple re-logs; not counted as trigger #2): " + "; ".join(f"{h['enu']} at t+{_rel(h['invalidated_t'], t0)}" for h in t2_pre))
    if crep.derivative_basis == "wall":
        warn.append("D: truth capture carries no sim-time header; velocity/acceleration derived from wall stamps (burst-guarded)")

    crash_reasons: List[str] = []
    if la.count("crash_guard") > 0:
        crash_reasons.append(f"CRASH GUARD x{la.count('crash_guard')} ({'; '.join(e.data['cause'] for e in la.crash_guards)})")
    if life.tilt_crash is not None:
        crash_reasons.append(f"truth tilt >= 90 deg sustained {life.tilt_crash[1]:.1f} s at t+{_rel(life.tilt_crash[0], t0)}")
    if life.grounded_stretches:
        crash_reasons.append(f"mission loss: grounded {life.grounded_max_s:.1f} s below 0.3 m after liftoff (> {lc_mod.GROUNDED_LOSS_S:.0f} s) at t+{_rel(life.mission_loss_t, t0)}")
    if inp.end_reason in ("crash", "never_lifted_off"):
        crash_reasons.append(f"harness ended the flight on '{inp.end_reason}': {inp.end_detail or ''}".rstrip(": "))
    bag_fs_events: Optional[int] = None
    bag_fs_first_t: Optional[float] = None
    bag_spans = False
    bag_span_detail = "no bag status"
    if bag is not None and bag.status is not None and len(bag.status):
        fs = bag.status.failsafe.astype(int)
        win = np.ones(len(fs), dtype=bool)
        if inp.arm_t is not None:
            win &= bag.status.t >= inp.arm_t - BAG_STATUS_EDGE_SLACK_S
        if end_t is not None:
            win &= bag.status.t <= end_t + BAG_STATUS_EDGE_SLACK_S
        fsw = fs[win]
        edges = np.nonzero(np.diff(np.concatenate([[0], fsw])) == 1)[0] if fsw.size else np.zeros(0, dtype=int)
        bag_fs_events = int(edges.size)
        if edges.size:
            bag_fs_first_t = float(bag.status.t[win][edges[0]])
        bag_spans, bag_span_detail = bag_status_spans(bag.status.t, inp.arm_t, end_t)
    if bag_fs_events:
        crash_reasons.append(f"bag vehicle_status.failsafe rose in flight at t+{_rel(bag_fs_first_t, t0)} (x{bag_fs_events})")
    rows.append(Row("X", "Crash / mission loss", "; ".join(crash_reasons) or "none", "none", "FAIL" if crash_reasons else "PASS"))
    fail.extend("crash: " + r for r in crash_reasons)

    m3: Dict[str, Any] = {}
    band_ok = (la.count("alt_band") == 2 and la.alt_band_pilot is not None and la.alt_band_planner is not None
               and abs(la.alt_band_pilot[0] - la.alt_band_planner[0]) < 1e-6 and abs(la.alt_band_pilot[1] - la.alt_band_planner[1]) < 1e-6
               and abs(la.alt_band_planner[2] - la.alt_band_planner[0]) < 1e-6 and abs(la.alt_band_planner[3] - la.alt_band_planner[1]) < 1e-6
               and la.count("gain_band_disabled") == 0)
    stale_build = la.alt_band_planner is not None and abs(la.alt_band_planner[2]) < 1e-6 and abs(la.alt_band_planner[3] - 4.5) < 1e-6
    m3["alt_band_count"] = la.count("alt_band")
    m3["alt_band_ok"] = band_ok
    m3["stale_build"] = stale_build
    if not band_ok or stale_build:
        void.append(f"ALT BAND check failed (count={la.count('alt_band')}, pilot={la.alt_band_pilot}, planner={la.alt_band_planner}, stale={stale_build})")
    rows.append(Row("M3.band", "ALT BAND agreement", f"count={la.count('alt_band')} pilot={la.alt_band_pilot} planner={la.alt_band_planner}", "2 lines, [1.0,3.5] both, margin 0", "PASS" if band_ok and not stale_build else "VOID"))

    spawn_banner = la.map_frame_spawn
    spawn_pxh = px.spawn_pose if px else None
    spawn_truth = tuple(float(v) for v in track.xyz[0]) if len(track) else None
    triple_ok = None
    if spawn_banner is not None and spawn_truth is not None:
        triple_ok = abs(spawn_banner[0] - spawn_truth[0]) <= SPAWN_AGREE_M and abs(spawn_banner[1] - spawn_truth[1]) <= SPAWN_AGREE_M
        if spawn_pxh is not None:
            triple_ok = triple_ok and abs(spawn_pxh[0] - spawn_banner[0]) <= SPAWN_AGREE_M and abs(spawn_pxh[1] - spawn_banner[1]) <= SPAWN_AGREE_M
        if inp.expected_spawn is not None:
            triple_ok = triple_ok and abs(inp.expected_spawn[0] - spawn_banner[0]) <= SPAWN_AGREE_M and abs(inp.expected_spawn[1] - spawn_banner[1]) <= SPAWN_AGREE_M
    m3["map_frame_count"] = la.count("map_frame")
    m3["spawn_banner"] = spawn_banner
    m3["spawn_pxh"] = spawn_pxh
    m3["spawn_truth_first"] = spawn_truth
    m3["triple_ok"] = triple_ok
    if la.count("map_frame") != 1 or triple_ok is not True:
        void.append(f"MAP FRAME triple agreement failed (count={la.count('map_frame')}, banner={spawn_banner}, pxh={spawn_pxh}, truth={_fmt3(spawn_truth)})")
    rows.append(Row("M3.spawn", "MAP FRAME triple agreement", f"banner={_fmt3(spawn_banner)} pxh={_fmt3(spawn_pxh)} truth={_fmt3(spawn_truth)}", "count 1, xy agree +-0.05 m", "PASS" if (la.count("map_frame") == 1 and triple_ok) else "VOID"))

    m3["truth_rate_hz"] = life.truth_rate_hz
    if life.truth_rate_hz < TRUTH_MIN_HZ:
        void.append(f"gz truth rate {life.truth_rate_hz:.1f} Hz < {TRUTH_MIN_HZ:.0f} Hz")
    rows.append(Row("M3.truth", "gz truth rate", f"{life.truth_rate_hz:.1f} Hz ({len(track)} samples, derivatives on {track.derivative_basis()} time)", ">= 40 Hz", "PASS" if life.truth_rate_hz >= TRUTH_MIN_HZ else "VOID"))
    armed_ok = (px.count("armed") >= 1) if px else None
    if px is not None and px.count("armed") < 1:
        void.append("no 'Armed by internal command' in the PX4 log")
    if life.liftoff_t is None:
        void.append("vehicle never airborne (no truth sample above 0.3 m)")
    rows.append(Row("M3.armed", "Armed + airborne", f"armed_lines={px.count('armed') if px else 'n/a'} liftoff={'t+%s' % _rel(life.liftoff_t, t0) if life.liftoff_t else None} airborne={life.airborne_s:.0f}s",
                    "Armed x1, liftoff present", "PASS" if (armed_ok is not False and life.liftoff_t is not None) else "VOID"))

    death_from = inp.arm_t if inp.arm_t is not None else life.liftoff_t
    deaths = ll.proc_deaths_in_window(la, death_from, end_t) if death_from is not None else []
    m3["proc_deaths_inflight"] = [{"t_rel": _rel(e.t, t0), **e.data} for e in deaths]
    if deaths:
        void.append("in-flight process death(s): " + "; ".join(f"{e.data['proc']} rc={e.data['exit_code']} at t+{_rel(e.t, t0)}" for e in deaths))
    if inp.end_reason == "launch_died":
        void.append(f"harness ended on launch_died: {inp.end_detail or ''}")
    rows.append(Row("M3.proc_deaths", "In-flight process deaths", f"{len(deaths)} in [arm,end] (total in log {la.count('proc_died')})", "== 0", "VOID" if (deaths or inp.end_reason == "launch_died") else "PASS"))

    if bag is not None:
        gv = bag.voxel_grid_msgs
        has_odom = bag.odom is not None and len(bag.odom) > 0
        b_ok = gv > 0 and has_odom
        started_before = True
        ref_t = inp.arm_t if inp.arm_t is not None else life.liftoff_t
        if bag.start_t is not None and ref_t is not None and bag.start_t > ref_t:
            started_before = False
        if not b_ok:
            void.append(f"bag lacks voxel_grid ({gv}) or odom ({has_odom})")
        if not started_before:
            void.append("bag started after arming/liftoff")
        odom_hz = bag.odom.rate_hz() if has_odom else 0.0
        rows.append(Row("M3.bag", "Bag content", f"voxel_grid={gv} odom={len(bag.odom) if has_odom else 0}@{odom_hz:.0f}Hz nan={bag.odom.nan_count() if has_odom else '-'} gap={bag.odom.max_gap_s() if has_odom else '-'} start_before_arm={started_before} status:{bag_span_detail}",
                        "voxel_grid>0, odom>=100 Hz, 0 NaN, gap<1 s, started before arm", "PASS" if (b_ok and started_before) else "VOID"))
        if has_odom and (odom_hz < 100 or bag.odom.nan_count() or bag.odom.max_gap_s() >= 1.0):
            warn.append(f"bag odom quality: {odom_hz:.0f} Hz, nan={bag.odom.nan_count()}, max gap {bag.odom.max_gap_s():.2f} s")
        if bag.status is not None and len(bag.status) and not bag_spans:
            warn.append(f"bag vehicle_status does not span the flight ({bag_span_detail}): it is not the failsafe authority")
        if bag.frontier_counts:
            m3["frontier_last_count"] = bag.frontier_counts[-1][1]
            if ca.passed and bag.frontier_counts[-1][1] != ca.last_entry_live:
                warn.append(f"DONE claimed with live={ca.last_entry_live} but last frontier MarkerArray has {bag.frontier_counts[-1][1]} markers")
    elif inp.coverage_json and os.path.exists(inp.coverage_json):
        rows.append(Row("M3.bag", "Bag content", "no bag (coverage from precomputed JSON)", "bag with voxel_grid + odom", "WARN"))
        warn.append("no bag: bag checks skipped (coverage read from a precomputed JSON)")
    else:
        rows.append(Row("M3.bag", "Bag content", "no bag", "bag with voxel_grid + odom", "VOID"))
        void.append("no bag")

    tm: Dict[str, Any] = {}
    shim = la.stamp_skew_last
    tm["shim_latency_ms"] = shim
    if shim is not None:
        shim_txt = (f"shim latency (last 'stamp skew:' window) p50 {shim['p50_ms']} ms p95 {shim['p95_ms']} ms, fallback {shim['fallback']}/{shim['total']}: "
                    "a bias residual ~= this p50 is agent->shim transport, not a clock-domain error")
    else:
        shim_txt = "no 'stamp skew:' telemetry in the launch log: a bias residual cannot be attributed to transport vs clock domain"
    if bag is not None:
        sb = timing_mod.stamp_bias(bag.odom.t, bag.odom.stamp, bag.target.t, bag.target.stamp) if (bag.odom is not None and bag.target is not None) else None
        tm["stamp_bias_s"] = sb.as_dict() if sb else None
        sb_status, sb_reasons = timing_mod.stamp_bias_read(sb)
        for r in sb_reasons:
            void.append("M3.stamp_bias: " + r)
        rows.append(Row("M3.stamp_bias", "Odom stamps on the planning clock (vs /aether/target now())",
                        "unmeasured" if sb is None else f"p5/p50/p95={sb.p5:+.3f}/{sb.p50:+.3f}/{sb.p95:+.3f} s (n={sb.n}; targets {len(bag.target) if bag.target else 0})",
                        f"|p50| <= {timing_mod.STAMP_BIAS_P50_MAX_S} s, |p5|,|p95| <= {timing_mod.STAMP_BIAS_TAIL_MAX_S} s", sb_status, "; ".join([*sb_reasons, shim_txt])))
        diag = bag.diag
        def _pct(key: str) -> Optional[timing_mod.Percentiles]:
            col = diag.column(key) if diag is not None else None
            return timing_mod.percentiles(col) if col is not None else None
        pair = _pct("odom_pair_dt_ms")
        age = _pct("cloud_age_ms")
        cyc = _pct("cycle_time_ms")
        ring = _pct("ring_count")
        span = _pct("ring_span_ms")
        pts = _pct("cloud_points_in")
        stale_col = diag.column("clouds_dropped_stale") if diag is not None else None
        tfd_col = diag.column("tf_drops") if diag is not None else None
        stale_n = int(np.nanmax(stale_col)) if stale_col is not None else None
        tf_n = int(np.nanmax(tfd_col)) if tfd_col is not None else None
        w_from, w_to, w_basis = timing_mod.flight_window(inp.arm_t, life.liftoff_t, end_t)
        pair_f = timing_mod.percentiles_in_window(diag.t, diag.column("odom_pair_dt_ms"), w_from, w_to) if (diag is not None and diag.has("odom_pair_dt_ms")) else None
        stale_f = timing_mod.counter_increment_in_window(diag.t, stale_col, w_from, w_to) if stale_col is not None else None
        tf_f = timing_mod.counter_increment_in_window(diag.t, tfd_col, w_from, w_to) if tfd_col is not None else None
        w_txt = f"window {w_basis} [t+{_rel(w_from, t0)}, t+{_rel(w_to, t0)}]"
        tm.update({"diagnostics_msgs": len(diag) if diag is not None else 0, "odom_pair_dt_ms": pair.as_dict() if pair else None, "cloud_age_ms": age.as_dict() if age else None,
                   "cycle_time_ms": cyc.as_dict() if cyc else None, "ring_count": ring.as_dict() if ring else None, "ring_span_ms": span.as_dict() if span else None,
                   "cloud_points_in": pts.as_dict() if pts else None, "clouds_dropped_stale": stale_n, "tf_drops": tf_n, "cloud_count": inp.cloud_count,
                   "flight_window": {"from": w_from, "to": w_to, "basis": w_basis},
                   "odom_pair_dt_ms_flight": pair_f.as_dict() if pair_f else None, "clouds_dropped_stale_flight": stale_f, "tf_drops_flight": tf_f})
        pr_status, pr_detail = timing_mod.pairing_read(pair_f.p95 if pair_f else None)
        pr_info = f"{w_txt}; whole run p50/p95/max={pair.p50:.1f}/{pair.p95:.1f}/{pair.max:.1f} ms (n={pair.n}, info)" if pair else f"{w_txt}; whole run unmeasured"
        pr_detail = "; ".join(x for x in (pr_detail, pr_info) if x)
        if pr_status == "VOID":
            void.append("M3.pairing: " + pr_detail)
        elif pr_status == "WARN":
            warn.append("M3.pairing: " + pr_detail)
        rows.append(Row("M3.pairing", "Cloud/odom pairing in flight (diagnostics odom_pair_dt_ms)", "unmeasured in flight" if pair_f is None else f"p50/p95/max={pair_f.p50:.1f}/{pair_f.p95:.1f}/{pair_f.max:.1f} ms (n={pair_f.n}, in flight)",
                        f"flight-window p95 <= {timing_mod.PAIRING_PASS_MS:.0f} ms PASS, <= {timing_mod.PAIRING_WARN_MS:.0f} ms WARN, else VOID", pr_status, pr_detail))
        ca_status, ca_detail = timing_mod.cloud_age_read(age.p95 if age else None)
        if ca_status == "WARN":
            warn.append("M3.cloud_age: " + ca_detail)
        rows.append(Row("M3.cloud_age", "Cloud age at plan entry (diagnostics cloud_age_ms)", "unmeasured" if age is None else f"p50/p95/max={age.p50:.0f}/{age.p95:.0f}/{age.max:.0f} ms (n={age.n})",
                        f"p95 <= {timing_mod.CLOUD_AGE_PASS_MS:.0f} ms", ca_status, ca_detail))
        ct_status, ct_detail = timing_mod.cycle_time_read(cyc.p95 if cyc else None)
        if ct_status == "WARN":
            warn.append("M3.cycle_time: " + ct_detail)
        rows.append(Row("M3.cycle_time", "Planning cycle time (diagnostics cycle_time_ms)", "unmeasured" if cyc is None else f"p50/p95/max={cyc.p50:.1f}/{cyc.p95:.1f}/{cyc.max:.1f} ms (n={cyc.n})",
                        f"p95 <= {timing_mod.CYCLE_DEV_BUDGET_MS:.0f} ms (dev GPU); {timing_mod.CYCLE_JETSON_BUDGET_MS:.0f} ms Jetson/spec budget", ct_status, ct_detail))
        cd_status, cd_detail = timing_mod.cloud_drops_read(stale_f, tf_f, inp.cloud_count)
        cd_info = f"{w_txt}; whole run end values stale={stale_n} tf={tf_n} (info)"
        cd_detail = "; ".join(x for x in (cd_detail, cd_info) if x)
        if cd_status == "WARN":
            warn.append("M3.cloud_drops: " + cd_detail)
        rows.append(Row("M3.cloud_drops", "Clouds dropped in flight (stale / TF)", "unmeasured in flight" if (stale_f is None and tf_f is None) else f"stale={stale_f} tf={tf_f} in flight (whole run stale={stale_n} tf={tf_n}; clouds seen {inp.cloud_count})",
                        "in-flight increments: stale == 0 and tf == 0 (WARN above)", cd_status, cd_detail))
        rf_status, rf_detail = timing_mod.ring_feed_read(ring.p50 if ring else None)
        if rf_status == "WARN":
            warn.append("M3.ring_feed: " + rf_detail)
        rows.append(Row("M3.ring_feed", "Odom ring feed per plan cycle (diagnostics ring_count)", "unmeasured" if ring is None else f"p5/p50/p95={ring.p5:.0f}/{ring.p50:.0f}/{ring.p95:.0f} (span p50 {span.p50:.0f} ms)" if span else f"p50={ring.p50:.0f}",
                        f"p50 >= {timing_mod.RING_FEED_STARVED_P50:.0f} (WARN below: executor starvation)", rf_status, rf_detail))
    else:
        unmeasured_status = "WARN" if (inp.coverage_json and os.path.exists(inp.coverage_json)) else "VOID"
        for rid, name in (("M3.stamp_bias", "Odom stamps on the planning clock (vs /aether/target now())"), ("M3.pairing", "Cloud/odom pairing (diagnostics odom_pair_dt_ms)"),
                          ("M3.cloud_age", "Cloud age at plan entry (diagnostics cloud_age_ms)"), ("M3.cycle_time", "Planning cycle time (diagnostics cycle_time_ms)"),
                          ("M3.cloud_drops", "Clouds dropped (stale / TF)"), ("M3.ring_feed", "Odom ring feed per plan cycle (diagnostics ring_count)")):
            rows.append(Row(rid, name, "no bag", "bag-derived", unmeasured_status, "unmeasured: no bag"))
    out["timing"] = tm

    m3["bag_failsafe_events_inflight"] = bag_fs_events
    m3["bag_status_spans_flight"] = bag_spans
    if bag is not None and bag.status is not None and len(bag.status):
        m3["bag_nav_states"] = sorted(int(v) for v in set(bag.status.nav_state.tolist()))
    mark_present = inp.pxh_log_end_offset is not None
    fs_value, fs_source, fs_warn, fs_contra = failsafe_decision(px.count("failsafe_activated") if px else None, px_full.count("failsafe_activated") if px_full else None,
                                                                bag_fs_events, bag_spans, mark_present)
    if fs_warn:
        warn.append("M3: " + fs_warn)
    if fs_contra:
        fail.append("M3: " + fs_contra)
    if px is not None and px.post_mark_counts:
        post = {k: v for k, v in px.post_mark_counts.items() if v}
        if post:
            warn.append(f"M3: PX4 log tokens between the flight-end byte mark and teardown's 'Landing detected': {post} (not counted; the mark is taken after the bag stop, so these are teardown-window events)")
    m3["pxh_post_mark_counts"] = px.post_mark_counts if px else None
    hard = {
        "crash_guard": (la.count("crash_guard"), 0, "== 0", ""),
        "do_set_mode": (la.count("do_set_mode"), 1, "<= 1", ""),
        "tick_slow": (la.count("tick_slow"), 0, "== 0", ""),
        "voxel_grid_rejected": (la.count("voxel_grid_rejected"), 0, "== 0", ""),
        "failsafe_activated": (fs_value, 0, "== 0", f"source: {fs_source}; PX4-log count {px.count('failsafe_activated') if px else 'n/a'}" + (f" (full log {px_full.count('failsafe_activated')})" if px_full is not None and px_full is not px else "") + (f"; {fs_contra}" if fs_contra else "")),
        "attitude_failure": (px.count("attitude_failure") if px else 0, 0, "== 0", "PX4 log" + (" (truncated at flight end)" if mark_present else " (untruncated: no byte mark)")),
    }
    for k, (v, lim, txt, detail) in hard.items():
        ok = v <= lim
        rows.append(Row(f"M3.{k}", k, v, txt, "PASS" if ok else "FAIL", detail))
        if not ok:
            fail.append(f"M3: {k}={v} (must be {txt})")
    m3["hard"] = {k: v[0] for k, v in hard.items()}
    m3["failsafe_source"] = fs_source
    soft = {
        "sampler_none": la.count("sampler_none"), "odom_pairing_stale": la.count("odom_pairing_stale"), "planner_no_target": la.count("planner_no_target"),
        "swarm_opened": la.count("swarm_opened"), "tf_jump_back": la.count("tf_jump_back"), "cuda_failed": la.count("cuda_failed"), "gain_band_warn": la.count("gain_band_warn"),
        "stamp_skew": la.count("stamp_skew"), "cloud_stale_dropped": la.count("cloud_stale_dropped"), "tf_transform_failed": la.count("tf_transform_failed"),
        "pxh_takeoff": px.count("takeoff_detected") if px else None, "pxh_landing": px.count("landing_detected") if px else None, "pxh_disarmed": px.count("disarmed") if px else None,
        "pxh_ready": px.count("ready_for_takeoff") if px else None,
    }
    m3["soft"] = soft
    if la.count("cloud_stale_dropped"):
        warn.append(f"'cloud stale dropped' x{la.count('cloud_stale_dropped')} in the launch log (throttled 1/5 s; the diagnostics counter is the count)")
    if la.count("swarm_opened") != 1:
        warn.append(f"Swarm session opened count {la.count('swarm_opened')} != 1")
    if la.count("tf_jump_back"):
        warn.append(f"'Detected jump back in time' x{la.count('tf_jump_back')} (leftover /clock publisher?)")
    if la.count("sampler_none") or la.count("planner_no_target") or la.count("odom_pairing_stale") or la.count("cuda_failed"):
        warn.append(f"planner soft anomalies: sampler_none={la.count('sampler_none')} no_target={la.count('planner_no_target')} pairing_stale={la.count('odom_pairing_stale')} cuda={la.count('cuda_failed')}")
    if px is not None and px.count("takeoff_detected") != 1:
        warn.append(f"pxh 'Takeoff detected' count {px.count('takeoff_detected')} != 1")
    if px is not None and mark_present and (px.count("landing_detected") or px.count("disarmed")):
        warn.append(f"pxh 'Landing detected' x{px.count('landing_detected')} / 'Disarmed' x{px.count('disarmed')} BEFORE the flight-end mark (the pilot never lands intentionally)")
    out["m3"] = m3

    rate, distinct = ll.accept_rate_inflight(la, life.liftoff_t, life.last_airborne_t)
    storm = ll.invalidation_storm(la, life.liftoff_t, life.last_airborne_t)
    train = ll.longest_block_train(la)
    m1 = {"accept_rate_inflight_per_s": rate, "distinct_accepts_inflight": distinct, "invalidation_storm_per_s": storm, "longest_block_train": train,
          "held_invalidated": la.count("held_invalidated"), "held_invalidated_braking": la.count("held_invalidated_braking"), "path_blocked": la.count("path_blocked"), "target_rejected": la.count("target_rejected"), "target_stale": la.count("target_stale")}
    out["m1"] = m1
    if storm >= INVAL_STORM_MAX_PER_S:
        warn.append(f"M1: invalidation storm {storm:.2f}/s >= {INVAL_STORM_MAX_PER_S}")
    if la.count("target_stale") and life.liftoff_t is not None:
        warn.append(f"M2: target stale x{la.count('target_stale')} (planner starvation?)")
    first_l2g = next((e.t for e in la.transitions if e.kind == "l2g"), None)
    m2 = {"net_displacement_60s_m": life.net_displacement_60s_m, "doorway_transits": len(qrep.transits), "first_global_arm_t": first_l2g, "first_global_arm_rel": _rel(first_l2g, t0),
          "l2g": la.count("l2g"), "arrived": la.count("arrived"), "route_invalidated": la.count("route_invalidated"),
          "unroutable": la.count("unroutable"), "global_reroute_unroutable": la.count("global_reroute_unroutable"), "streak_unroutable_staying_local": la.count("streak_unroutable_staying_local"),
          "backstop": la.count("backstop"), "all_candidates_blocked": la.count("all_candidates_blocked"), "grid_recentered": la.count("grid_recentered")}
    out["m2"] = m2
    if life.net_displacement_60s_m is not None and life.net_displacement_60s_m <= 5.0:
        warn.append(f"M2: net displacement {life.net_displacement_60s_m:.1f} m within 60 s of liftoff <= 5 m")
    if life.liftoff_t is not None and not qrep.transits:
        warn.append("M2: no doorway transit")
    if train >= 5:
        warn.append(f"M2: path-blocked train of {train}")
    ttd = timing_mod.time_to_done(ca.last_entry_t, life.liftoff_t, inp.arm_t)
    out["time_to_done"] = ttd
    rows.append(Row("M2.time_to_done", "Time to the last DONE entry", "never" if ttd["from_liftoff_s"] is None and ttd["done_entry_t"] is None else f"{ttd['from_liftoff_s']} s after liftoff ({ttd['from_arm_s']} s after arm)",
                    "reported (informational; criterion A decides)", "INFO"))

    gains = [p.gain for p in la.plans]
    out["gain_stats"] = {"n": len(gains), "min": min(gains) if gains else None, "p5": float(np.percentile(gains, 5)) if gains else None, "median": float(np.median(gains)) if gains else None, "max": max(gains) if gains else None,
                         "plan_rate_hz": (len(la.plans) / (la.plans[-1].t - la.plans[0].t)) if len(la.plans) > 1 and la.plans[-1].t > la.plans[0].t else None}

    return _finish(out, rows, void, fail, warn)


def _json_default(o):
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, tuple):
        return list(o)
    return str(o)


def render_summary(v: Dict) -> str:
    t0 = v.get("t0")
    lines: List[str] = []
    lines.append(f"# Verdict: {v['verdict']}  (criteria passed {v['criteria_summary']['passed_count']}/4; exit {v['exit_code']})")
    j = v.get("judge") or {}
    lines.append(f"_Judge: {j.get('version', v.get('judge_version'))} (verdict/ fingerprint {str(j.get('fingerprint', ''))[:12]})_")
    ttd = v.get("time_to_done") or {}
    lines.append("_Time-to-DONE: " + ("never (no DONE entry)" if ttd.get("done_entry_t") is None else f"{ttd.get('from_liftoff_s')} s after liftoff, {ttd.get('from_arm_s')} s after arm") + "_")
    if v.get("rendering"):
        lines.append(f"_Rendering: {v['rendering']}_")
    er = v.get("end_reason") or {}
    if er.get("reason"):
        lines.append(f"_Harness end reason: {er['reason']} ({er.get('detail')})_")
    lines.append("")
    lines.append("| id | criterion | value | threshold | status | detail |")
    lines.append("|---|---|---|---|---|---|")
    for r in v["rows"]:
        val = str(r["value"]).replace("|", "\\|")
        det = str(r["detail"]).replace("|", "\\|")
        lines.append(f"| {r['id']} | {r['name']} | {val} | {r['threshold']} | **{r['status']}** | {det} |")
    lines.append("")
    if v["void_reasons"]:
        lines.append("## VOID reasons")
        lines += [f"- {x}" for x in v["void_reasons"]]
        lines.append("")
    if v["fail_reasons"]:
        lines.append("## FAIL reasons")
        lines += [f"- {x}" for x in v["fail_reasons"]]
        lines.append("")
    if v["warnings"]:
        lines.append("## Warnings (M1/M2/diagnostic, never change the verdict)")
        lines += [f"- {x}" for x in v["warnings"]]
        lines.append("")
    if v["verdict"] == "VOID" and not v.get("lifecycle"):
        return "\n".join(lines) + "\n"
    lc = v["lifecycle"]
    lines.append("## Lifecycle")
    lines.append(f"- t0 (pilot banner) = {t0}; liftoff t+{lc.get('liftoff_rel')}; last airborne t+{lc.get('last_airborne_rel')}; airborne {lc.get('airborne_s', 0):.0f} s; max tilt {lc.get('max_tilt_deg', 0):.1f} deg; truth {lc.get('truth_rate_hz', 0):.1f} Hz; mission loss t+{lc.get('mission_loss_rel')}")
    ti = v.get("truth_integrity", {})
    lines.append(f"- truth capture: first t+{_rel(ti.get('t_first'), t0)} last t+{_rel(ti.get('t_last'), t0)}; max gap after liftoff {ti.get('max_gap_after_liftoff_s') and round(ti['max_gap_after_liftoff_s'], 3)} s at t+{_rel(ti.get('max_gap_at'), t0)} ({ti.get('gap_basis')} time)")
    ba = v.get("band_alignment", {})
    zs = ba.get("z_stats", {})
    lines.append(f"- band alignment: odom->gz dz {ba.get('offset_dz')}; cruise truth z p5/p50/p95 = {zs.get('p5') and round(zs['p5'], 2)}/{zs.get('p50') and round(zs['p50'], 2)}/{zs.get('p95') and round(zs['p95'], 2)} m; in-band fraction {zs.get('in_band_fraction') and round(zs['in_band_fraction'], 3)} (n={zs.get('n')})")
    m2 = v.get("m2", {})
    lines.append(f"- first LOCAL->GLOBAL arm: t+{m2.get('first_global_arm_rel')}; L->G {m2.get('l2g')}, arrived {m2.get('arrived')}, route invalidated {m2.get('route_invalidated')}, GLOBAL re-route unroutable (transition) {m2.get('global_reroute_unroutable')}, streak unroutable staying LOCAL {m2.get('streak_unroutable_staying_local')}, backstop {m2.get('backstop')}")
    inv = v["inventory"]
    lines.append(f"- Plan[Local] {inv.get('plan_local')} / Plan[Global] {inv.get('plan_global')} / Plan[Done] {inv.get('plan_done')}; DONE entries {inv.get('done_entry')} wakes {inv.get('done_wake')}")
    gs = v.get("gain_stats", {})
    lines.append(f"- gain min/p5/median/max = {gs.get('min')}/{gs.get('p5')}/{gs.get('median')}/{gs.get('max')}; plan rate {gs.get('plan_rate_hz') and round(gs['plan_rate_hz'], 2)} Hz")
    tmg = v.get("timing") or {}

    def _p(d, key="p95", nd=1):
        return None if not d else round(d.get(key), nd)

    shim = tmg.get("shim_latency_ms") or {}
    fw = tmg.get("flight_window") or {}
    lines.append(f"- timing (P3): stamp bias p50/p95 {_p(tmg.get('stamp_bias_s'), 'p50', 3)}/{_p(tmg.get('stamp_bias_s'), 'p95', 3)} s (shim latency p50/p95 {shim.get('p50_ms')}/{shim.get('p95_ms')} ms, "
                 f"fallback {shim.get('fallback')}/{shim.get('total')}); odom_pair_dt p95 {_p(tmg.get('odom_pair_dt_ms_flight'))} ms in flight ({fw.get('basis')}; whole run {_p(tmg.get('odom_pair_dt_ms'))} ms); "
                 f"cloud_age p95 {_p(tmg.get('cloud_age_ms'), nd=0)} ms; cycle_time p95 {_p(tmg.get('cycle_time_ms'))} ms; ring_count p50 {_p(tmg.get('ring_count'), 'p50', 0)}; "
                 f"stale dropped {tmg.get('clouds_dropped_stale_flight')} in flight (whole run {tmg.get('clouds_dropped_stale')}); tf_drops {tmg.get('tf_drops_flight')} in flight (whole run {tmg.get('tf_drops')}) of {tmg.get('cloud_count')} clouds")
    lines.append("")
    lines.append("## Frame offset (world = odom + offset)")
    off = v["offset"]
    lines.append(f"- {off.get('offset')} via {off.get('method')} (n={off.get('n_pairs_airborne')}); pre-arm {off.get('prearm')} (n={off.get('n_pairs_prearm')}); xy consistency {off.get('xy_consistency_m')}")
    lines.append("")
    cov = v.get("coverage")
    lines.append("## Coverage")
    if cov and cov.get("pct") is not None:
        lines.append(f"- {cov['pct']:.4f} % ({cov['covered']}/{cov['denominator']}), secondary FREE-only {cov['secondary_pct']:.2f} %, observed {cov['observed_cells']}, free-in-solid {cov['observed_free_in_solid']} ({100*(cov['sanity_fraction'] or 0):.1f} %), misclassified {cov['covered_but_occupied']}, band_source {cov['band_source']}")
    else:
        lines.append(f"- not computed: {cov.get('error') if cov else 'no bag'}")
    lines.append("")
    q = v["quadrants"]
    lines.append("## Quadrants")
    lines.append(f"- entered {q['entered_count']}/4 {q['entered']} (by dwell {q.get('entered_by_dwell')}, by door {q.get('entered_by_door')}, loose 0.5 m/1 s {q.get('entered_loose')}); contiguous dwell 2 m inside {json.dumps({k: round(x, 1) for k, x in q['dwell_s'].items()})}; loose dwell {json.dumps({k: round(x, 1) for k, x in (q.get('dwell_loose_s') or {}).items()})}; census {json.dumps({k: round(x, 1) for k, x in q['census_pct'].items()})}")
    lines.append(f"- observed FREE cells in band per region: {q.get('observed_free_cells')}")
    lines.append(f"- transits: {q.get('transits_rel')}")
    lines.append("")
    c = v["contacts"]
    lines.append(f"## Contacts (proximity {c['standoff_m']} m, certain < {c.get('body_certain_m')} m, accel excursion < {c.get('accel_excursion_dmin_m')} m; proximity samples {c['proximity_samples']}, at the calibrated 0.35 m {c['proximity_samples_at_0p35']}, accel-excursion samples {c.get('accel_excursion_samples')}; derivatives on {c.get('derivative_basis')} time)")
    lines.append(f"_Conventions: {c.get('conventions')}_")
    if c["episodes"]:
        lines.append("| # | t+start | t+end | model | touched | dmin m | z | v_in m/s | v_in_max | tilt pk | accel pk | corroborated |")
        lines.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
        for e in c["episodes"]:
            lines.append(f"| E{e['idx']:02d} | {e['t_start_rel']} | {e['t_end_rel']} | {e['model']} | {','.join(e.get('models_touched') or [])} | {e['dmin']:.3f} | [{e['z_min']:.2f},{e['z_max']:.2f}] | {e['v_in']:.2f} | {e.get('v_in_max', 0):.2f} | {e['tilt_pk']:.1f} | {e['accel_pk']:.1f} | {e['corroborated']} {e['reason']} |")
    else:
        lines.append("- none")
    m4 = v.get("m4", {})
    lines.append(f"- M4 trigger #1 (GT diagnostic: accept segment crosses a TRUE wall; imaged-wall check not evaluated): {len(m4.get('trigger1_gt_diag_accept_crosses_true_wall', []))}; trigger #2 (exact re-accept after a GEOMETRY-class invalidation, in flight): {len(m4.get('trigger2_exact_reaccept', []))} "
                 f"(braking-momentum watch, never FAIL: {len(m4.get('trigger2_braking_watch', []))}; braking after a geometry invalidation, counted via it: {len(m4.get('trigger2_braking_after_geometry', []))}; pre-liftoff, not counted: {len(m4.get('trigger2_preliftoff_reaccepts', []))})")
    if m4.get("trigger2_exact_reaccept"):
        lines.append(f"  - trigger #2 geometry: {_t2_digest(m4['trigger2_exact_reaccept'], t0)}")
    if m4.get("trigger2_braking_watch"):
        lines.append(f"  - trigger #2 braking watch: {_t2_digest(m4['trigger2_braking_watch'], t0)}")
    if c.get("tilt_excursions"):
        lines.append(f"- tilt excursions >= 25 deg airborne (independent check): {len(c['tilt_excursions'])}")
        for x in c["tilt_excursions"]:
            lines.append(f"  - t+[{_rel(x['t_start'], t0)}, {_rel(x['t_end'], t0)}] tilt_max {x['tilt_max']:.1f} deg, dmin at peak {x['dmin_at']:.2f} m ({x['model_at']}), z [{x['z_min']:.2f}, {x['z_max']:.2f}]")
    if c.get("accel_excursions"):
        lines.append(f"- accel excursions > 4 m/s^2 within 0.6 m of a solid (independent check, each is a contact): {len(c['accel_excursions'])}")
        for x in c["accel_excursions"]:
            lines.append(f"  - t+[{_rel(x['t_start'], t0)}, {_rel(x['t_end'], t0)}] accel_max {x['accel_max']:.1f} m/s^2, dmin at peak {x['dmin_at']:.2f} m ({x['model_at']}), z [{x['z_min']:.2f}, {x['z_max']:.2f}]")
    lines.append("")
    lines.append("## Token inventory")
    lines.append("`" + json.dumps({k: x for k, x in inv.items() if x}, sort_keys=True) + "`")
    px = v.get("pxh")
    if px:
        lines.append("")
        lines.append("## PX4 log tokens")
        lines.append("`" + json.dumps({k: x for k, x in px["counts"].items() if x}, sort_keys=True) + "`" + f" spawn {px.get('spawn_pose')} world {px.get('world_attached')} ulg {px.get('ulg_path')} post-mark {px.get('post_mark_counts')}")
    return "\n".join(lines) + "\n"


def write_verdict(v: Dict, out_dir: str) -> Tuple[str, str]:
    os.makedirs(out_dir, exist_ok=True)
    jp = os.path.join(out_dir, "verdict.json")
    mp = os.path.join(out_dir, "summary.md")
    with open(jp, "w") as fh:
        json.dump(v, fh, indent=2, sort_keys=True, default=_json_default)
    with open(mp, "w") as fh:
        fh.write(render_summary(v))
    return jp, mp
