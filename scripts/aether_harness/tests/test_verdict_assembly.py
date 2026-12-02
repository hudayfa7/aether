# SPDX-License-Identifier: Apache-2.0
"""Verdict assembly tests on a synthetic artifact set (no bag, no ROS)."""
import json
import os

import pytest

from aether_harness.verdict.verdict import VerdictInputs, compute_verdict, render_summary, write_verdict
from aether_harness.verdict import world

from synth import PXH_CLEAN, T0, WORLD_SDF, TrackBuilder, coverage_json, done_flight_lines, flight_log, solids, tour, write_truth_log


def _pass_shaped_run(tmp_path, pct=95.0, rooms=("WEST", "NORTH", "EAST", "SOUTH"), pxh=PXH_CLEAN, alt_band_lines=True, done=True, truth=None, give_ups=0):
    tk = truth or tour(rooms).build()
    if truth is None:
        b = tour(rooms)
        b.hold(70.0)
        tk = b.build()
    truth_path = tmp_path / "gz_truth.log"
    write_truth_log(str(truth_path), tk)
    t0 = T0 + 1.0
    t_done = float(tk.t[-1]) - 68.0
    lines = done_flight_lines(t0, t_done=t_done, hold_s=65.0, pos=(2.5, 0.0, 2.0), retired=give_ups) if done else flight_log(
        t0, [(t0 + 10 + 0.4 * i, "Local", (2.5, 0.0, 2.0), (4.0, 1.0, 2.0)) for i in range(int((tk.t[-1] - t0 - 10) / 0.4))])
    if not alt_band_lines:
        lines = [ln for ln in lines if "ALT BAND ENU" not in ln]
    (tmp_path / "launch.log").write_text("\n".join(lines) + "\n")
    (tmp_path / "px4_1.log").write_text(pxh)
    cov = tmp_path / "coverage.json"
    cov.write_text(json.dumps(coverage_json(pct)))
    return VerdictInputs(
        launch_log=str(tmp_path / "launch.log"), gz_truth=str(truth_path), world=WORLD_SDF, out_dir=str(tmp_path),
        pxh_log=str(tmp_path / "px4_1.log"), coverage_json=str(cov), check_regenerate=False, expected_spawn=(-2.5, 0.0, 0.1),
    )


def test_V1_all_criteria_pass(tmp_path):
    v = compute_verdict(_pass_shaped_run(tmp_path))
    assert v["void_reasons"] == [], v["void_reasons"]
    assert v["fail_reasons"] == [], v["fail_reasons"]
    assert v["verdict"] == "PASS" and v["exit_code"] == 0
    assert v["criteria_summary"] == {"A": "PASS", "B": "PASS", "C": "PASS", "D": "PASS", "passed_count": 4}
    jp, mp = write_verdict(v, str(tmp_path))
    assert os.path.exists(jp) and "Verdict: PASS" in open(mp).read()


def test_V1b_done_with_give_ups_passes_and_reports_the_count(tmp_path):
    v = compute_verdict(_pass_shaped_run(tmp_path, give_ups=3))
    assert v["void_reasons"] == [] and v["fail_reasons"] == [], (v["void_reasons"], v["fail_reasons"])
    assert v["verdict"] == "PASS" and v["exit_code"] == 0
    assert v["criteria_summary"] == {"A": "PASS", "B": "PASS", "C": "PASS", "D": "PASS", "passed_count": 4}
    gu = next(r for r in v["rows"] if r["id"] == "A.give_ups")
    assert gu["value"] == 3 and gu["status"] == "INFO"
    _, mp = write_verdict(v, str(tmp_path))
    md = open(mp).read()
    assert "Verdict: PASS" in md and "| A.give_ups | Give-ups at DONE (clusters retired at the last DONE entry) | 3 |" in md


def test_V2_single_criterion_fail_is_fail_with_full_table(tmp_path):
    v = compute_verdict(_pass_shaped_run(tmp_path, rooms=("WEST", "NORTH", "EAST")))
    assert v["verdict"] == "FAIL" and v["exit_code"] == 1
    assert v["criteria_summary"]["C"] == "FAIL" and v["criteria_summary"]["passed_count"] == 3
    ids = [r["id"] for r in v["rows"]]
    for cid in ("A", "B", "C", "D", "X", "M3.band", "M3.spawn", "M3.truth", "M3.armed", "M3.bag", "M3.crash_guard", "M3.do_set_mode", "M3.failsafe_activated", "M3.attitude_failure"):
        assert cid in ids
    row_c = next(r for r in v["rows"] if r["id"] == "C")
    assert row_c["value"].startswith("3/4") and "4/4" in row_c["threshold"]
    b = tour()
    b.move_to(-2.5, -8.0).move_to(-4.80, -8.0, speed=1.0).hold(0.5, tilt_deg=40.0).move_to(-2.5, -8.0).hold(70.0)
    v2 = compute_verdict(_pass_shaped_run(tmp_path, truth=b.build()))
    assert v2["verdict"] == "FAIL" and v2["criteria_summary"]["D"] == "FAIL"


def test_V3_void_conditions_never_pass_or_fail(tmp_path):
    v = compute_verdict(_pass_shaped_run(tmp_path, alt_band_lines=False))
    assert v["verdict"] == "VOID" and v["exit_code"] == 2
    inp = _pass_shaped_run(tmp_path)
    (tmp_path / "coverage.json").write_text(json.dumps(coverage_json(95.0, denominator=410000)))
    v = compute_verdict(inp)
    assert v["verdict"] == "VOID" and any("denominator" in r for r in v["void_reasons"])
    b = TrackBuilder()
    b.hold(120.0)
    inp = _pass_shaped_run(tmp_path, truth=b.build(), pxh="INFO  [init] PX4_GZ_MODEL_POSE set, spawning at: -2.5,0,0.1\nINFO  [commander] Ready for takeoff!\n")
    v = compute_verdict(inp)
    assert v["verdict"] == "VOID" and v["exit_code"] == 2
    assert any("never airborne" in r for r in v["void_reasons"]) and any("Armed" in r for r in v["void_reasons"])


def test_V4_coverage_threshold_is_inclusive_at_90_on_the_integers(tmp_path):
    den = 410185
    exact = 90 * den // 100 + (1 if (90 * den) % 100 else 0)  # smallest passing count
    inp = _pass_shaped_run(tmp_path, pct=90.0)
    (tmp_path / "coverage.json").write_text(json.dumps(coverage_json(90.0, covered=exact - 1)))
    v_lo = compute_verdict(inp)
    assert json.loads((tmp_path / "coverage.json").read_text())["aggregate"]["pct"] == "90.00"
    assert v_lo["criteria_summary"]["B"] == "FAIL" and v_lo["verdict"] == "FAIL"
    (tmp_path / "coverage.json").write_text(json.dumps(coverage_json(90.0, covered=exact)))
    v_hi = compute_verdict(inp)
    assert v_hi["criteria_summary"]["B"] == "PASS"
    bad = coverage_json(95.0)
    bad["band"]["band_max"] = 4.5
    (tmp_path / "coverage.json").write_text(json.dumps(bad))
    v_band = compute_verdict(inp)
    assert v_band["verdict"] == "VOID" and any("band" in r for r in v_band["void_reasons"])


def test_V2b_pxh_failsafe_is_a_hard_m3_fail(tmp_path):
    v = compute_verdict(_pass_shaped_run(tmp_path, pxh=PXH_CLEAN + "WARN  [failsafe] Failsafe activated\n"))
    assert v["verdict"] == "FAIL" and any("failsafe_activated" in r for r in v["fail_reasons"])


def test_V2c_failsafe_authority_is_time_bounded():
    """Teardown's failsafe is logged after the bag stops; only time-bounded channels decide."""
    from aether_harness.verdict.verdict import bag_status_spans, failsafe_decision
    import numpy as np
    v, src, w, c = failsafe_decision(pxh_count_truncated=1, pxh_count_full=1, bag_inflight_events=0, bag_spans=True, mark_present=False)
    assert v == 0 and "bag" in src and w and "post-flight" in w and c is None
    v, _, _, _ = failsafe_decision(0, 0, 1, True, False)
    assert v == 1
    v, src, w, c = failsafe_decision(None, 4, 0, False, False)
    assert v == 4 and "untruncated" in src
    v, src, w, c = failsafe_decision(1, 3, 0, True, True)
    assert v == 1 and c and "contradiction" in c
    v, src, w, c = failsafe_decision(2, 5, 0, False, True)
    assert v == 2 and "truncated" in src
    ok, _ = bag_status_spans(np.arange(0.0, 100.0, 0.5), arm_t=1.0, end_t=99.0)
    assert ok
    ok, why = bag_status_spans(np.arange(0.0, 30.0, 0.5), arm_t=1.0, end_t=99.0)
    assert not ok and "ends" in why
    ok, why = bag_status_spans(np.concatenate([np.arange(0.0, 40.0, 0.5), np.arange(50.0, 100.0, 0.5)]), arm_t=1.0, end_t=99.0)
    assert not ok and "gap" in why


def test_V2d_pxh_log_truncates_at_flight_end(tmp_path):
    from aether_harness.verdict import pxhlog
    text = PXH_CLEAN + "WARN  [failsafe] Failsafe activated\nINFO  [commander] Landing detected\n"
    p = tmp_path / "px4_1.log"
    p.write_text(text)
    full = pxhlog.analyze_pxh_log(str(p))
    cut = pxhlog.analyze_pxh_log(str(p), end_offset=len(PXH_CLEAN.encode()))
    assert full.count("failsafe_activated") == 1 and full.count("landing_detected") == 1
    assert cut.count("failsafe_activated") == 0 and cut.count("landing_detected") == 0 and cut.count("armed") == 1
