# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pytest

from aether_harness import campaign
from aether_harness.verdict import JUDGE_VERSION, bagio, coverage, timing
from aether_harness.verdict.verdict import compute_verdict, render_summary

from synth import T0, TrackBuilder, coverage_json, diag_track, odom_stamps, target_track, tour
from test_campaign import SHA_A, _write_run
from test_redteam_vectors import build_inputs
from test_verdict_assembly import _pass_shaped_run


def _row(v, rid):
    return next(r for r in v["rows"] if r["id"] == rid)


def test_K1_small_well_formed_snapshot_is_a_fail_not_a_void(tmp_path, monkeypatch):
    rep = coverage_json(8.71, observed=87945, free_in_solid=368)
    cr = coverage.read_from_json(rep, 42, "rooms", snapshot_cells=87945, snapshot_messages=675)
    assert cr.void_reasons == [] and cr.passed is False and cr.pct == pytest.approx(8.71, abs=0.01)
    assert len(cr.warn_reasons) == 1 and "87945 observed bins" in cr.warn_reasons[0] and "never a VOID" in cr.warn_reasons[0]
    assert not hasattr(coverage, "MIN_SNAPSHOT_CELLS") and coverage.SMALL_SNAPSHOT_BINS_WARN == 100_000
    monkeypatch.setattr(coverage, "run_bag2snapshot", lambda *a, **k: (87945, 675, "wrote x (87945 cells from 675 messages)"))
    monkeypatch.setattr(coverage, "run_evaluate", lambda *a, **k: rep)
    cc = coverage.compute_coverage(str(tmp_path / "bag"), str(tmp_path), (-2.74, 0.1, 0.0))
    assert cc.void_reasons == [] and cc.passed is False and cc.snapshot_cells == 87945 and cc.warn_reasons
    inp = _pass_shaped_run(tmp_path, pct=8.71)
    (tmp_path / "coverage.json").write_text(json.dumps(rep))
    v = compute_verdict(inp)
    assert _row(v, "B")["status"] == "FAIL" and v["verdict"] == "FAIL" and v["exit_code"] == 1
    assert any(w.startswith("B: snapshot union has only 87945 observed bins") for w in v["warnings"])
    assert not any("snapshot has only" in r for r in v["void_reasons"])
    assert coverage.read_from_json(coverage_json(95.0), 42, "rooms", snapshot_cells=500000, snapshot_messages=800).warn_reasons == []
    z = coverage.read_from_json(coverage_json(0.0, observed=0, free_in_solid=0, covered=0), 42, "rooms", snapshot_cells=0, snapshot_messages=675)
    assert z.passed is None and any("zero observed bins" in r for r in z.void_reasons)
    nf = coverage.read_from_json(rep, 42, "rooms", snapshot_cells=87945, snapshot_messages=0)
    assert nf.passed is None and any("no voxel-grid frames" in r for r in nf.void_reasons)
    monkeypatch.setattr(coverage, "run_bag2snapshot", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("bag2snapshot failed rc=2: twins")))
    err = coverage.compute_coverage(str(tmp_path / "bag"), str(tmp_path), (0.0, 0.0, 0.0))
    assert err.passed is None and err.error and err.void_reasons and "coverage tool error" in err.void_reasons[0]
    assert coverage.SANITY_MAX_FRACTION == 0.03


def _idle_then_tour(idle_s: float = 60.0):
    b = TrackBuilder()
    b.hold(idle_s)
    tour(b=b)
    b.hold(70.0)
    return b.build()


def _bag_run_idle(tmp_path, monkeypatch, tk, arm_t, diag, cloud_count=6000):
    bag_dir = tmp_path / "bag"
    bag_dir.mkdir(exist_ok=True)
    t0, t1 = float(tk.t[0]), float(tk.t[-1])
    off = np.array([-2.5, 0.0, 0.11])
    t_od = np.arange(t0, t1, 1.0 / 125.0)
    xyz_od = np.stack([np.interp(t_od, tk.t, tk.xyz[:, k]) for k in range(3)], axis=1) - off
    odom = bagio.OdomTrack(t_od, xyz_od, np.tile([0, 0, 0, 1.0], (len(t_od), 1)), odom_stamps(t_od, t0, mode="corrected", latency_s=0.02))
    st_t = np.arange(arm_t - 1.0, t1 + 1.5, 0.5)
    summary = bagio.BagSummary(path=str(bag_dir), start_t=arm_t - 2.0, duration_s=t1 - arm_t + 2.0, topics={"/drone_1/aether/viz/voxel_grid": 500, "/drone_1/odom": len(t_od)},
                               odom=odom, status=bagio.StatusTrack(st_t, np.full(len(st_t), 2), np.full(len(st_t), 14), np.zeros(len(st_t), dtype=bool)),
                               frontier_counts=[(t1, 0)], voxel_grid_msgs=500, target=target_track(t0, t1, latency_s=0.002), diag=diag)
    monkeypatch.setattr(bagio, "read_bag", lambda *a, **k: summary)
    inp = build_inputs(tmp_path, tk, bag=str(bag_dir), end_t=t1, arm_t=arm_t)
    inp.cloud_count = cloud_count
    return inp


def test_K2_pairing_and_drops_are_scored_over_the_flight_window(tmp_path, monkeypatch):
    tk = _idle_then_tour(60.0)
    t0, t1 = float(tk.t[0]), float(tk.t[-1])
    arm_t = t0 + 62.0
    diag = diag_track(t0, t1, t_split=arm_t, pair_ms_before=90.0, pair_ms=4.0, tf_drops_before=20, tf_drops=20)
    inp = _bag_run_idle(tmp_path, monkeypatch, tk, arm_t, diag)
    v = compute_verdict(inp)
    assert v["verdict"] == "PASS", (v["void_reasons"], v["fail_reasons"])
    pr = _row(v, "M3.pairing")
    assert pr["status"] == "PASS" and "in flight" in pr["value"] and "p50/p95/max=4.0/4.0/4.0" in pr["value"]
    assert "whole run p50/p95/max=4.0/90.0/90.0" in pr["detail"] and "window arm..end" in pr["detail"]
    tm = v["timing"]
    assert tm["odom_pair_dt_ms"]["p95"] == pytest.approx(90.0) and tm["odom_pair_dt_ms_flight"]["p95"] == pytest.approx(4.0)
    assert tm["flight_window"] == {"from": arm_t, "to": t1, "basis": "arm..end"}
    assert tm["odom_pair_dt_ms_flight"]["n"] < tm["odom_pair_dt_ms"]["n"]
    cd = _row(v, "M3.cloud_drops")
    assert cd["status"] == "PASS" and "tf=0 in flight" in cd["value"] and "whole run stale=0 tf=20" in cd["value"]
    assert tm["tf_drops"] == 20 and tm["tf_drops_flight"] == 0 and tm["clouds_dropped_stale_flight"] == 0
    assert not any(w.startswith(("M3.pairing", "M3.cloud_drops")) for w in v["warnings"])
    md = render_summary(v)
    assert "odom_pair_dt p95 4.0 ms in flight (arm..end; whole run 90.0 ms)" in md and "tf_drops 0 in flight (whole run 20)" in md
    diag2 = diag_track(t0, t1, t_split=arm_t + 20.0, pair_ms_before=90.0, pair_ms=4.0)
    v2 = compute_verdict(_bag_run_idle(tmp_path, monkeypatch, tk, arm_t, diag2))
    assert _row(v2, "M3.pairing")["status"] == "VOID" and v2["verdict"] == "VOID"
    diag3 = diag_track(t0, t1, t_split=arm_t + 30.0, tf_drops_before=20, tf_drops=23, stale_before=0, stale=1)
    v3 = compute_verdict(_bag_run_idle(tmp_path, monkeypatch, tk, arm_t, diag3))
    cd3 = _row(v3, "M3.cloud_drops")
    assert cd3["status"] == "WARN" and "tf_drops=3" in cd3["detail"] and "0.05 % of 6000 clouds" in cd3["detail"] and "clouds_dropped_stale=1" in cd3["detail"]
    assert v3["timing"]["tf_drops_flight"] == 3 and v3["timing"]["tf_drops"] == 23 and v3["verdict"] == "PASS"
    inp4 = _bag_run_idle(tmp_path, monkeypatch, tk, arm_t, diag)
    inp4.arm_t = None
    v4 = compute_verdict(inp4)
    assert v4["timing"]["flight_window"]["basis"] == "liftoff..end" and v4["timing"]["flight_window"]["from"] == v4["lifecycle"]["liftoff_t"]
    assert _row(v4, "M3.pairing")["status"] == "PASS" and _row(v4, "M3.cloud_drops")["status"] == "PASS"


def test_K2b_window_helpers_are_pure_and_conservative():
    t = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    col = np.array([0.0, 2.0, 2.0, 2.0, 5.0, 5.0])
    assert timing.counter_increment_in_window(t, col, 2.5, 5.0) == 3
    assert timing.counter_increment_in_window(t, col, None, None) == 5
    assert timing.counter_increment_in_window(t, col, 0.5, 1.5) == 2
    assert timing.counter_increment_in_window(t, col, 3.5, None) == 3
    assert timing.counter_increment_in_window(t, col, 10.0, None) is None
    nan = col.copy()
    nan[4] = np.nan
    assert timing.counter_increment_in_window(t, nan, 2.5, 5.0) == 3
    assert timing.counter_increment_in_window(t, np.full(6, np.nan), 0.0, 5.0) is None
    p = timing.percentiles_in_window(t, np.array([9.0, 9.0, 9.0, 1.0, 1.0, 1.0]), 2.5, 5.0)
    assert p is not None and p.n == 3 and p.max == 1.0
    assert timing.percentiles_in_window(t, col, 6.0, 7.0) is None
    assert timing.flight_window(10.0, 12.0, 20.0) == (10.0, 20.0, "arm..end")
    assert timing.flight_window(None, 12.0, 20.0) == (12.0, 20.0, "liftoff..end")
    assert timing.flight_window(10.0, None, None) == (10.0, None, "arm..open")
    assert timing.flight_window(None, None, None)[0] is None and "whole run" in timing.flight_window(None, None, None)[2]
    assert timing.pairing_read(None)[0] == "VOID" and "flight window" in timing.pairing_read(None)[1]
    assert timing.cloud_drops_read(0, 0, 100) == ("PASS", "") and timing.cloud_drops_read(None, None, 100)[0] == "WARN"
    assert timing.cloud_drops_read(0, 2, 100)[1].startswith("in flight: clouds_dropped_stale=0 tf_drops=2 = 2.00 %")


def test_K3_infra_before_arming_is_listed_but_not_an_attempt(tmp_path):
    runs = tmp_path / "runs"
    runs.mkdir()
    seq = [("p1", "PASS", {}), ("p2", "PASS", {}), ("i1", None, {"infra": "PX4 1: 'ERROR [param]' in px4_1.log"}), ("p3", "PASS", {}),
           ("i2", None, {"infra": "gz truth capture died in flight (rc=1) at t_arm+88s", "armed": True}), ("p4", "PASS", {}), ("p5", "PASS", {}),
           ("v1", "VOID", {"reasons": ["M3.stamp_bias: odom stamps not on the planning clock"]}), ("p6", "PASS", {})]
    for i, (rid, st, kw) in enumerate(seq):
        _write_run(runs, rid, SHA_A, st, f"2026-09-30T{10 + i:02d}:00:00Z", **kw)
    _write_run(runs, "v_spawn", SHA_A, "PASS", "2026-09-30T20:00:00Z", angle=90.0)
    _write_run(runs, "v_world", SHA_A, "PASS", "2026-09-30T21:00:00Z", world="seed_43_rooms.sdf")
    recs = campaign.collect_runs(str(runs))
    by = {r.run_id: r for r in recs}
    assert by["i1"].status == "INFRA" and by["i1"].reason.startswith("infra, no flight flown (never armed): PX4 1")
    assert by["i2"].status == "VOID" and by["i2"].reason.startswith("infra after arming")
    assert by["v1"].status == "VOID" and "stamp_bias" in by["v1"].reason
    c = campaign.evaluate_claim(recs, SHA_A)
    assert c.default_statuses == ["PASS", "PASS", "INFRA", "PASS", "VOID", "PASS", "PASS", "VOID", "PASS"]
    assert c.default_streak == 3 and c.satisfied and c.reasons == []
    assert "i1" in c.default_attempts and c.counts == {"PASS": 8, "FAIL": 0, "VOID": 2, "INCOMPLETE": 0, "INFRA": 1}
    md = campaign.render_markdown(recs, c)
    assert "| i1 |" in md and "**INFRA**" in md and "INFRA = harness error before arming, no flight flown (listed, not an attempt)" in md
    import shutil
    shutil.rmtree(runs / "p3")
    c2 = campaign.evaluate_claim(campaign.collect_runs(str(runs)), SHA_A)
    assert c2.default_streak == 2 and not c2.satisfied
    assert "over 7 attempt(s) (+1 INFRA listed, no flight flown, not attempts)" in c2.reasons[0]
    assert campaign.longest_pass_streak(["PASS", "INFRA", "PASS", "PASS", "FAIL", "PASS"]) == 3
    assert campaign.longest_pass_streak(["PASS", "VOID", "PASS"]) == 1 and campaign.longest_pass_streak(["PASS", "INCOMPLETE", "PASS"]) == 1
    assert campaign.longest_pass_streak(["INFRA", "INFRA"]) == 0 and campaign.longest_pass_streak(["PASS", "INFRA", "INFRA", "PASS", "PASS"]) == 3
    assert campaign.ATTEMPT_STATUSES == ("PASS", "FAIL", "VOID", "INCOMPLETE") and "INFRA" in campaign.STATUS_ORDER


def test_K3b_status_of_draws_the_infra_boundary_at_the_recorded_arm_time():
    base = {"status": "infra_error", "infra_error": "EKF did not converge", "exit_code": 2}
    assert campaign.status_of(dict(base), None) == ("INFRA", "infra, no flight flown (never armed): EKF did not converge")
    assert campaign.status_of({**base, "arm": {"drone_1": {"ekf_gate": {"ok": False}}}}, None)[0] == "INFRA"
    assert not campaign.was_armed({"arm": {"drone_1": {"ekf_gate": {"ok": False}}}}) and campaign.was_armed({"arm": {"drone_1": {"t": 5.0}}})
    armed = {**base, "infra_error": "launch died in flight", "arm": {"drone_1": {"t": 5.0}}}
    st, why = campaign.status_of(armed, None)
    assert st == "VOID" and why.startswith("infra after arming") and "launch died" in why
    assert campaign.status_of({**base, "verdict": {"verdict": "VOID", "exit_code": 2}}, None)[0] == "VOID"
    assert campaign.status_of({**base, "exit_code": 0, "verdict": {"verdict": "PASS", "exit_code": 0}}, None)[0] == "VOID"
    assert campaign.status_of({"status": "complete", "exit_code": 1}, {"verdict": "FAIL", "fail_reasons": ["A: no DONE entry"]}) == ("FAIL", "A: no DONE entry")
    assert campaign.status_of({"status": "complete", "exit_code": 0, "verdict": {"verdict": "PASS", "exit_code": 0}}, None) == ("PASS", "")


def test_K4_judge_version_is_p3b(tmp_path):
    assert JUDGE_VERSION not in ("p3-2026-09-29",) and campaign.JUDGE_VERSION == JUDGE_VERSION
    v = compute_verdict(_pass_shaped_run(tmp_path))
    assert v["judge_version"] == JUDGE_VERSION and v["judge"]["version"] == JUDGE_VERSION
