# SPDX-License-Identifier: Apache-2.0
"""Hermetic tests of the verdict judge's timing rows, world binding and version pin."""
import hashlib
import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

from aether_harness import campaign, manifest as mf, orchestrator
from aether_harness.__main__ import DEFAULT_MAX_FLIGHT_S, build_parser, config_from_argv
from aether_harness.orchestrator import HarnessConfig, launch_args, ring_poses
from aether_harness.verdict import JUDGE_VERSION, bagio, coverage, judge_fingerprint, judge_record, launchlog, timing, world
from aether_harness.verdict.verdict import EXPECTED_SOLIDS, VerdictInputs, compute_verdict, render_summary, write_verdict

from synth import PXH_CLEAN, WORLD_SDF, WS, coverage_json, diag_track, odom_stamps, target_track, tour
from test_redteam_vectors import build_inputs
from test_verdict_assembly import _pass_shaped_run

HERE = os.path.dirname(os.path.abspath(__file__))
WORLD_SDF_43 = os.path.join(WS, "worlds", "demo", "seed_43_rooms.sdf")
LAUNCH_DIR = os.path.join(WS, "src", "aether_ros_bridge", "launch")
SCEN_GEN = os.path.join(WS, "src", "aether_scenario_gen")

PINNED_JUDGE_VERSION = "p3e-2026-12-02"
PINNED_JUDGE_FINGERPRINT = "ff2c3597fc5ec46a17656f4a487a264948cab4108f780eb40278edf2d43279cc"


def _flight():
    b = tour()
    b.hold(70.0)
    return b.build()


def _bag_run(tmp_path, monkeypatch, odom_mode="corrected", with_target=True, diag=None, latency_s=0.02, cloud_count=6000):
    bag_dir = tmp_path / "bag"
    bag_dir.mkdir(exist_ok=True)
    tk = _flight()
    t0, t1 = float(tk.t[0]), float(tk.t[-1])
    arm_t = t0 + 4.0
    off = np.array([-2.5, 0.0, 0.11])
    t_od = np.arange(t0, t1, 1.0 / 125.0)
    xyz_od = np.stack([np.interp(t_od, tk.t, tk.xyz[:, k]) for k in range(3)], axis=1) - off
    odom = bagio.OdomTrack(t_od, xyz_od, np.tile([0, 0, 0, 1.0], (len(t_od), 1)), odom_stamps(t_od, t0, mode=odom_mode, latency_s=latency_s))
    st_t = np.arange(arm_t - 1.0, t1 + 1.5, 0.5)
    summary = bagio.BagSummary(path=str(bag_dir), start_t=arm_t - 2.0, duration_s=t1 - arm_t + 2.0, topics={"/drone_1/aether/viz/voxel_grid": 500, "/drone_1/odom": len(t_od)},
                               odom=odom, status=bagio.StatusTrack(st_t, np.full(len(st_t), 2), np.full(len(st_t), 14), np.zeros(len(st_t), dtype=bool)),
                               frontier_counts=[(t1, 0)], voxel_grid_msgs=500,
                               target=target_track(t0, t1, latency_s=0.002) if with_target else None,
                               diag=(diag_track(t0, t1) if diag is None else (diag if diag is not False else None)))
    monkeypatch.setattr(bagio, "read_bag", lambda *a, **k: summary)
    inp = build_inputs(tmp_path, tk, bag=str(bag_dir), end_t=t1, arm_t=arm_t)
    inp.cloud_count = cloud_count
    return inp, tk


def _row(v, rid):
    return next(r for r in v["rows"] if r["id"] == rid)


def test_J1_stamp_bias_pure_read_drift_voids_and_jitter_passes():
    t0 = 1.8e9
    t_od = np.arange(t0, t0 + 500.0, 1.0 / 124.0)
    tgt = target_track(t0, t0 + 500.0)
    good = timing.stamp_bias(t_od, odom_stamps(t_od, t0, "corrected", latency_s=0.02), tgt.t, tgt.stamp)
    assert good is not None and good.n > 60000
    assert abs(good.p50) < 0.03 and max(abs(good.p5), abs(good.p95)) < 0.05
    assert timing.stamp_bias_read(good) == ("PASS", [])
    bad = timing.stamp_bias(t_od, odom_stamps(t_od, t0, "anchored"), tgt.t, tgt.stamp)
    assert bad.p50 < -0.5 and bad.p5 < -1.0
    status, reasons = timing.stamp_bias_read(bad)
    assert status == "VOID" and reasons and timing.STAMP_BIAS_VOID_TEXT in reasons[0] and "|p50|" in reasons[0]
    assert timing.STAMP_BIAS_P50_MAX_S == 0.05 and timing.STAMP_BIAS_TAIL_MAX_S == 0.10
    edge = timing.Percentiles(10, -0.101, 0.0, 0.01, 0.01)
    assert timing.stamp_bias_read(edge)[0] == "VOID"  # a negative tail counts too
    assert timing.stamp_bias_read(timing.Percentiles(10, -0.09, 0.049, 0.099, 0.099))[0] == "PASS"
    assert timing.stamp_bias_read(None)[0] == "VOID"
    # Only odom inside the target span is used (no clamped extrapolation).
    inside = timing.stamp_bias(np.array([t0 - 50.0, t0 + 250.0]), np.array([0.0, 0.0]), tgt.t, tgt.stamp)
    assert inside.n == 1


def test_J2_stamp_bias_row_voids_a_drifted_bag_and_passes_a_corrected_one(tmp_path, monkeypatch):
    inp, _ = _bag_run(tmp_path, monkeypatch, odom_mode="corrected")
    v = compute_verdict(inp)
    assert v["verdict"] == "PASS", (v["void_reasons"], v["fail_reasons"])
    row = _row(v, "M3.stamp_bias")
    assert row["status"] == "PASS" and "p50" in row["value"]
    assert v["timing"]["stamp_bias_s"]["n"] > 1000
    inp2, _ = _bag_run(tmp_path, monkeypatch, odom_mode="anchored")
    v2 = compute_verdict(inp2)
    assert v2["verdict"] == "VOID" and v2["exit_code"] == 2
    assert _row(v2, "M3.stamp_bias")["status"] == "VOID"
    assert any("M3.stamp_bias" in r and "registration invalid" in r for r in v2["void_reasons"])
    assert v2["criteria_summary"]["A"] == "PASS"
    inp3, _ = _bag_run(tmp_path, monkeypatch, with_target=False)
    v3 = compute_verdict(inp3)
    assert _row(v3, "M3.stamp_bias")["status"] == "VOID" and "unmeasured" in _row(v3, "M3.stamp_bias")["value"]
    assert v3["verdict"] == "VOID"


@pytest.mark.parametrize("p95,status,verdict", [(4.0, "PASS", "PASS"), (12.0, "PASS", "PASS"), (12.001, "WARN", "PASS"), (50.0, "WARN", "PASS"), (50.001, "VOID", "VOID"), (80.0, "VOID", "VOID")])
def test_J3_pairing_row_thresholds(tmp_path, monkeypatch, p95, status, verdict):
    tk = _flight()  # deterministic: the same track _bag_run builds
    inp, _ = _bag_run(tmp_path, monkeypatch, diag=diag_track(float(tk.t[0]), float(tk.t[-1]), pair_ms=p95))
    v = compute_verdict(inp)
    row = _row(v, "M3.pairing")
    assert row["status"] == status, row
    assert v["verdict"] == verdict
    if status == "WARN":
        assert any(w.startswith("M3.pairing") for w in v["warnings"])
    if status == "VOID":
        assert any(r.startswith("M3.pairing") for r in v["void_reasons"])
    assert timing.PAIRING_PASS_MS == 12.0 and timing.PAIRING_WARN_MS == 50.0


def test_J4_cloud_age_and_cycle_time_rows_warn_never_change_the_verdict(tmp_path, monkeypatch):
    tk = _flight()
    t0, t1 = float(tk.t[0]), float(tk.t[-1])
    inp, _ = _bag_run(tmp_path, monkeypatch, diag=diag_track(t0, t1, age_ms=200.0, cycle_ms=40.0))
    v = compute_verdict(inp)
    assert _row(v, "M3.cloud_age")["status"] == "PASS" and _row(v, "M3.cycle_time")["status"] == "PASS" and v["verdict"] == "PASS"
    inp, _ = _bag_run(tmp_path, monkeypatch, diag=diag_track(t0, t1, age_ms=300.0, cycle_ms=60.0))
    v = compute_verdict(inp)
    assert _row(v, "M3.cloud_age")["status"] == "WARN" and v["verdict"] == "PASS"
    ct = _row(v, "M3.cycle_time")
    assert ct["status"] == "WARN" and "50 ms dev-GPU budget" in ct["detail"] and "within the 100 ms" in ct["detail"]
    inp, _ = _bag_run(tmp_path, monkeypatch, diag=diag_track(t0, t1, cycle_ms=120.0))
    v = compute_verdict(inp)
    ct = _row(v, "M3.cycle_time")
    assert ct["status"] == "WARN" and "100 ms Jetson/spec budget" in ct["detail"] and v["verdict"] == "PASS"
    assert timing.CLOUD_AGE_PASS_MS == 250.0 and timing.CYCLE_DEV_BUDGET_MS == 50.0 and timing.CYCLE_JETSON_BUDGET_MS == 100.0


def test_J5_cloud_drops_and_ring_feed_rows(tmp_path, monkeypatch):
    tk = _flight()
    t0, t1 = float(tk.t[0]), float(tk.t[-1])
    arm_t = t0 + 4.0  # _bag_run's arm time
    inp, _ = _bag_run(tmp_path, monkeypatch, diag=diag_track(t0, t1))
    v = compute_verdict(inp)
    assert _row(v, "M3.cloud_drops")["status"] == "PASS" and _row(v, "M3.ring_feed")["status"] == "PASS"
    inp, _ = _bag_run(tmp_path, monkeypatch, diag=diag_track(t0, t1, tf_drops=3, t_split=arm_t + 30.0, tf_drops_before=0), cloud_count=6000)
    v = compute_verdict(inp)
    cd = _row(v, "M3.cloud_drops")
    assert cd["status"] == "WARN" and "tf_drops=3" in cd["detail"] and "0.05 % of 6000 clouds" in cd["detail"] and v["verdict"] == "PASS"
    inp, _ = _bag_run(tmp_path, monkeypatch, diag=diag_track(t0, t1, stale=1, t_split=arm_t + 30.0, stale_before=0))
    v = compute_verdict(inp)
    assert _row(v, "M3.cloud_drops")["status"] == "WARN" and "clouds_dropped_stale=1" in _row(v, "M3.cloud_drops")["detail"]
    inp, _ = _bag_run(tmp_path, monkeypatch, diag=diag_track(t0, t1, ring_count=1.0))
    v = compute_verdict(inp)
    rf = _row(v, "M3.ring_feed")
    assert rf["status"] == "WARN" and "executor starvation" in rf["detail"] and v["verdict"] == "PASS"
    assert v["timing"]["ring_count"]["p50"] == 1.0


def test_J6_absent_or_pre_p2_diagnostics_void_the_pairing_row(tmp_path, monkeypatch):
    inp, _ = _bag_run(tmp_path, monkeypatch, diag=False)
    v = compute_verdict(inp)
    assert _row(v, "M3.pairing")["status"] == "VOID" and v["verdict"] == "VOID"
    assert any("M3.pairing" in r and "unmeasured" in r for r in v["void_reasons"])
    tk = _flight()
    c12_only = diag_track(float(tk.t[0]), float(tk.t[-1]), keys=("cycle_time_ms",))
    inp, _ = _bag_run(tmp_path, monkeypatch, diag=c12_only)
    v = compute_verdict(inp)
    assert _row(v, "M3.pairing")["status"] == "VOID" and _row(v, "M3.cycle_time")["status"] == "PASS"
    assert v["bag"]["diagnostics"]["keys_present"] == ["cycle_time_ms"]


def test_J7_diag_row_parser_is_nan_tolerant():
    row = bagio.diag_row({"cycle_time_ms": "12.500", "ring_count": "44", "tf_drops": "x"})
    assert row[0] == 12.5 and row[4] == 44.0 and np.isnan(row[7]) and np.isnan(row[1])
    assert len(row) == len(bagio.DIAG_KEYS)


@pytest.mark.parametrize("fis,status,verdict", [(5000, "PASS", "PASS"), (5001, "WARN", "PASS"), (15001, "WARN", "VOID")])
def test_J8_map_integrity_warns_above_1pct_and_the_3pct_void_stays(tmp_path, fis, status, verdict):
    inp = _pass_shaped_run(tmp_path)
    (tmp_path / "coverage.json").write_text(json.dumps(coverage_json(95.0, free_in_solid=fis)))
    v = compute_verdict(inp)
    assert _row(v, "M1.map_integrity")["status"] == status and v["verdict"] == verdict
    if status == "WARN":
        assert any(w.startswith("M1.map_integrity") for w in v["warnings"])
    assert timing.MAP_INTEGRITY_WARN_FRACTION == 0.01 and coverage.SANITY_MAX_FRACTION == 0.03


def test_J9_token_inventory_counts_the_p1_p2_tokens_once_each():
    lines = [
        "[python3-3] [INFO] [1790671482.5] [px4_odom_shim_drone_1]: stamp skew: latency p50=41.3ms p95=60.0ms fallback=0/3720",
        "[exploration_node-5] [WARN] [1790671483.5] [drone_1.aether_exploration]: cloud stale dropped: age=1207 ms behind the newest odom stamp (> 1000 ms) — not planned on (dropped=1)",
        "[exploration_node-5] [WARN] [1790671484.5] [drone_1.aether_exploration]: TF transform 'x500_depth_1/OakD-Lite/base_link/StereoOV7251' -> 'map' failed: Lookup would require extrapolation — dropping cloud (tf_drops=2)",
        "[python3-9] [INFO] [1790671485.5] [px4_odom_shim_drone_2]: stamp skew: latency p50=41.3ms p95=60.0ms fallback=0/3720",  # another drone: not mine
        "[pilot_node-4] [INFO] [1790671486.5] [aether_pilot_drone_1]: nothing here",
    ]
    a = launchlog.analyze_launch_lines(lines, drone_ns="drone_1")
    assert a.count("stamp_skew") == 1 and a.count("cloud_stale_dropped") == 1 and a.count("tf_transform_failed") == 1
    assert a.stamp_skew_last == {"t": 1790671482.5, "line": 1, "p50_ms": 41.3, "p95_ms": 60.0, "fallback": 0, "total": 3720}
    more = lines + ["[python3-3] [INFO] [1790671512.5] [px4_odom_shim_drone_1]: stamp skew: latency p50=38.0ms p95=71.4ms fallback=2/3719",
                    "[python3-3] [INFO] [1790671542.5] [px4_odom_shim_drone_1]: stamp skew: latency p50=n/a p95=n/a fallback=12/12"]
    b = launchlog.analyze_launch_lines(more, drone_ns="drone_1")
    assert b.count("stamp_skew") == 3
    assert b.stamp_skew_last["p50_ms"] is None and b.stamp_skew_last["p95_ms"] is None and b.stamp_skew_last["fallback"] == 12 and b.stamp_skew_last["line"] == 7
    assert launchlog.analyze_launch_lines(more[:-1], drone_ns="drone_1").stamp_skew_last["p50_ms"] == 38.0
    assert launchlog.analyze_launch_lines(lines, drone_ns="drone_2").stamp_skew_last["line"] == 4


def test_J10_accept_rate_warn_is_retired(tmp_path):
    v = compute_verdict(_pass_shaped_run(tmp_path))
    assert v["m1"]["accept_rate_inflight_per_s"] == 0.0
    assert not any("accept rate" in w for w in v["warnings"])
    assert not hasattr(sys.modules["aether_harness.verdict.verdict"], "ACCEPT_RATE_RANGE")


def test_J11_flight_cap_default_is_1200_everywhere():
    assert HarnessConfig(world="w").max_flight_s == 1200.0 and DEFAULT_MAX_FLIGHT_S == 1200.0
    assert build_parser("/ws").parse_args([]).max_flight_s == 1200.0
    assert config_from_argv([], "/ws").max_flight_s == 1200.0
    usage = open(os.path.join(WS, "scripts", "sim_headless.sh")).read()
    assert "--max-flight-s 1200" in usage and "720" not in usage and "--spawn-angle" in usage


def test_J12_judge_version_and_fingerprint_are_recorded_in_verdict_and_manifest(tmp_path):
    rec = judge_record()
    assert rec["version"] == JUDGE_VERSION and re.fullmatch(r"[0-9a-f]{64}", rec["fingerprint"])
    assert mf.judge_record() == rec
    v = compute_verdict(_pass_shaped_run(tmp_path))
    assert v["judge"] == rec and v["judge_version"] == JUDGE_VERSION
    jp, mp = write_verdict(v, str(tmp_path))
    assert json.load(open(jp))["judge"]["version"] == JUDGE_VERSION
    assert f"_Judge: {JUDGE_VERSION}" in open(mp).read()
    import inspect
    src = inspect.getsource(orchestrator.Harness.s0_preflight)
    assert '"judge": mf.judge_record()' in src and '"judge_version": mf.judge_record()["version"]' in src


def test_J13_seed_and_layout_are_derived_from_the_flown_sdf_never_a_stale_default(tmp_path):
    assert world.seed_from_world_name("aether_gen_seed_43") == 43 and world.seed_from_world_name("default") is None
    assert world.seed_from_world_name("aether_gen_seed_42x") is None
    inp = _pass_shaped_run(tmp_path)
    inp.world = WORLD_SDF_43
    (tmp_path / "coverage.json").write_text(json.dumps(coverage_json(95.0, denominator=coverage.EXPECTED_DENOMINATOR[(43, "rooms")])))
    assert inp.layout is None
    v = compute_verdict(inp)
    assert v["world"]["seed"] == 43 and v["world"]["layout"] == "rooms" and v["world"]["seed_source"] == "world name" and v["world"]["layout_source"] == "world solids"
    assert not any("denominator" in r for r in v["void_reasons"]), v["void_reasons"]
    sdir = tmp_path / "single_run"  # its own artifact set (never the seed-43 coverage.json above)
    sdir.mkdir()
    single = sdir / "single.sdf"
    single.write_text(re.sub(r"<model name='part_[a-z_]+'>.*?</model>\s*", "", open(WORLD_SDF).read(), flags=re.S))
    single_solids = world.parse_sdf_solids(str(single))
    assert len(single_solids) == 24 and world.layout_from_solids(single_solids) == "single"
    inp_s = _pass_shaped_run(sdir)
    inp_s.world = str(single)
    vs = compute_verdict(inp_s)
    assert vs["verdict"] == "VOID" and vs["world"]["layout"] == "single" and vs["world"]["layout_source"] == "world solids"
    assert any("world SDF unusable" in r and "not a rooms-layout world" in r for r in vs["void_reasons"]), vs["void_reasons"]
    inp_s.layout = "rooms"
    assert compute_verdict(inp_s)["world"]["layout_source"] == "caller"
    assert "seed 43/rooms" in _row(v, "M3.world")["threshold"]
    inp.seed = 42
    v42 = compute_verdict(inp)
    assert v42["world"]["seed_source"] == "caller" and any("denominator 280721 != 410185" in r for r in v42["void_reasons"])
    nameless = tmp_path / "nameless.sdf"
    nameless.write_text(open(WORLD_SDF).read().replace("<world name='aether_gen_seed_42'>", "<world name='default'>"))
    inp.seed = None
    inp.world = str(nameless)
    vn = compute_verdict(inp)
    assert vn["verdict"] == "VOID" and any("carries no generator seed" in r for r in vn["void_reasons"])


def test_J14_seed_43_world_is_bound_to_the_generator_and_the_judge():
    if SCEN_GEN not in sys.path:
        sys.path.insert(0, SCEN_GEN)
    from aether_scenario_gen.cli import main as gen_main
    from aether_scenario_gen.coverage_eval.cli import main as cov_main
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        out = os.path.join(td, "regen.sdf")
        assert gen_main(["--seed", "43", "--layout", "rooms", "--output", out]) == 0
        assert hashlib.sha256(open(out, "rb").read()).hexdigest() == hashlib.sha256(open(WORLD_SDF_43, "rb").read()).hexdigest()
        snap = os.path.join(td, "one.txt")
        open(snap, "w").write("# aether-coverage-snapshot v1\n# resolution: 0.2\n0.1,0.1,2.1,FREE\n")
        js = os.path.join(td, "cov.json")
        assert cov_main(["evaluate", "--seed", "43", "--layout", "rooms", "--snapshot", snap, "--frame-offset=0,0,0", "--json", js]) == 0
        rep = json.load(open(js))
    assert rep["aggregate"]["denominator"] == coverage.EXPECTED_DENOMINATOR[(43, "rooms")] == 280721
    assert rep["seed_cell"] == coverage.EXPECTED_SEED_CELL
    sol = world.parse_sdf_solids(WORLD_SDF_43)
    assert len(sol) == EXPECTED_SOLIDS[(43, "rooms")] == 28 and world.layout_from_solids(sol) == "rooms"
    reg = world.regions_from_solids(sol)
    assert reg.c == pytest.approx(5.1) and reg.D == pytest.approx(3.0, abs=1e-3)
    assert world.EXPECTED_SOLIDS is EXPECTED_SOLIDS


def test_J15_time_to_done_is_reported_on_every_run(tmp_path):
    v = compute_verdict(_pass_shaped_run(tmp_path))
    ttd = v["time_to_done"]
    assert ttd["done_entry_t"] == v["criterion_a"]["last_entry_t"]
    assert ttd["from_liftoff_s"] == pytest.approx(v["criterion_a"]["last_entry_t"] - v["lifecycle"]["liftoff_t"], abs=0.06)
    assert _row(v, "M2.time_to_done")["status"] == "INFO" and "after liftoff" in _row(v, "M2.time_to_done")["value"]
    assert "_Time-to-DONE: " in render_summary(v) and "never" not in render_summary(v).split("\n")[2]
    v2 = compute_verdict(_pass_shaped_run(tmp_path, done=False))
    assert v2["time_to_done"]["done_entry_t"] is None and _row(v2, "M2.time_to_done")["value"] == "never"
    assert "Time-to-DONE: never" in render_summary(v2)


def test_J16_spawn_angle_flows_from_the_cli_to_poses_launch_args_and_the_verdict_label():
    if LAUNCH_DIR not in sys.path:
        sys.path.insert(0, LAUNCH_DIR)
    import n_drone_layout
    cfg = config_from_argv(["--spawn-angle", "90", "--no-build"], "/ws")
    assert cfg.spawn_angle_deg == 90.0
    poses = ring_poses(cfg, n_drone_layout)
    assert poses == n_drone_layout.compute_ring_poses(1, 2.5, 0.1, 90.0)
    assert abs(poses[0][0]) < 1e-9 and poses[0][1] == pytest.approx(-2.5) and poses[0][2] == 0.1
    assert n_drone_layout.format_spawn_pose(poses[0]).endswith(",-2.500000,0.100000")  # x renders 0.000000 / -0.000000 (fp noise)
    args = launch_args(cfg, "/w.sdf")
    assert "spawn_angle:=90.0" in args and "radius:=2.5" in args and "px4_owned:=false" in args
    default = config_from_argv([], "/ws")
    assert default.spawn_angle_deg == 0.0 and "spawn_angle:=0.0" in launch_args(default, "/w.sdf")
    assert ring_poses(default, n_drone_layout) == n_drone_layout.compute_ring_poses(1, 2.5, 0.1)
    assert VerdictInputs(launch_log="l", gz_truth="t", world="w", out_dir="o", spawn_angle_deg=90.0).spawn_angle_deg == 90.0


def test_J17_no_bag_rows_follow_m3_bag(tmp_path):
    v = compute_verdict(_pass_shaped_run(tmp_path))
    for rid in ("M3.stamp_bias", "M3.pairing", "M3.cloud_age", "M3.cycle_time", "M3.cloud_drops", "M3.ring_feed"):
        assert _row(v, rid)["status"] == "WARN" and "no bag" in _row(v, rid)["detail"]
    assert v["verdict"] == "PASS"
    inp = _pass_shaped_run(tmp_path)
    inp.coverage_json = None
    inp.skip_coverage = True
    vv = compute_verdict(inp)
    assert vv["verdict"] == "VOID" and _row(vv, "M3.stamp_bias")["status"] == "VOID"


def test_J18_summary_carries_the_timing_line_and_the_shim_skew_inventory(tmp_path, monkeypatch):
    inp, _ = _bag_run(tmp_path, monkeypatch)
    v = compute_verdict(inp)
    md = render_summary(v)
    assert "timing (P3): stamp bias p50/p95" in md and "odom_pair_dt p95 4.0 ms" in md
    assert v["m3"]["soft"]["stamp_skew"] == 0


def test_J21_stamp_bias_row_carries_the_shim_latency_so_a_residual_is_attributable(tmp_path, monkeypatch):
    inp, _ = _bag_run(tmp_path, monkeypatch)
    v0 = compute_verdict(inp)
    row0 = _row(v0, "M3.stamp_bias")
    assert row0["status"] == "PASS" and "no 'stamp skew:' telemetry" in row0["detail"] and v0["timing"]["shim_latency_ms"] is None
    with open(inp.launch_log, "a") as fh:
        fh.write("[python3-3] [INFO] [1800000030.5] [px4_odom_shim_drone_1]: stamp skew: latency p50=41.3ms p95=60.0ms fallback=0/3720\n")
        fh.write("[python3-3] [INFO] [1800000060.5] [px4_odom_shim_drone_1]: stamp skew: latency p50=44.0ms p95=63.1ms fallback=1/3721\n")
    v = compute_verdict(inp)
    row = _row(v, "M3.stamp_bias")
    assert row["status"] == "PASS" and v["verdict"] == "PASS"
    assert "shim latency (last 'stamp skew:' window) p50 44.0 ms p95 63.1 ms, fallback 1/3721" in row["detail"] and "transport" in row["detail"]
    shim = dict(v["timing"]["shim_latency_ms"])
    assert shim.pop("line") == len(open(inp.launch_log).read().splitlines())
    assert shim == {"t": 1800000060.5, "p50_ms": 44.0, "p95_ms": 63.1, "fallback": 1, "total": 3721}
    assert v["m3"]["soft"]["stamp_skew"] == 2
    assert "shim latency p50/p95 44.0/63.1 ms, fallback 1/3721" in render_summary(v)
    inp2, _ = _bag_run(tmp_path, monkeypatch, odom_mode="anchored")
    with open(inp2.launch_log, "a") as fh:
        fh.write("[python3-3] [INFO] [1800000030.5] [px4_odom_shim_drone_1]: stamp skew: latency p50=41.3ms p95=60.0ms fallback=0/3720\n")
    v2 = compute_verdict(inp2)
    row2 = _row(v2, "M3.stamp_bias")
    assert row2["status"] == "VOID" and timing.STAMP_BIAS_VOID_TEXT in row2["detail"] and "shim latency (last 'stamp skew:' window) p50 41.3 ms" in row2["detail"]
    assert any("M3.stamp_bias" in r and "registration invalid" in r and "shim latency" not in r for r in v2["void_reasons"])


def test_J19_judge_freeze_pin():
    assert JUDGE_VERSION == PINNED_JUDGE_VERSION
    fp = judge_fingerprint()
    assert fp == PINNED_JUDGE_FINGERPRINT, (
        f"verdict/ sources changed (fingerprint {fp}); bump JUDGE_VERSION in scripts/aether_harness/verdict/__init__.py and re-pin here"
    )
    assert campaign.JUDGE_VERSION == JUDGE_VERSION


def test_J20_cli_verdict_accepts_the_p3_manifest_fields(tmp_path):
    from aether_harness.verdict.__main__ import main as cli_main
    inp = _pass_shaped_run(tmp_path)
    m = {"end": {"t": None, "cloud_count": {"drone_1": 4321}}, "arm": {}, "config": {"spawn_angle_deg": 90.0}}
    (tmp_path / "manifest.json").write_text(json.dumps(m))
    rc = cli_main(["--launch-log", inp.launch_log, "--gz-truth", inp.gz_truth, "--world", inp.world, "--pxh-log", inp.pxh_log, "--coverage-json", inp.coverage_json,
                   "--out-dir", str(tmp_path / "out"), "--no-regenerate-check", "--manifest", str(tmp_path / "manifest.json")])
    v = json.load(open(tmp_path / "out" / "verdict.json"))
    assert rc == 0 and v["inputs"]["cloud_count"] == 4321 and v["inputs"]["spawn_angle_deg"] == 90.0 and v["inputs"]["seed"] is None and v["world"]["seed"] == 42
    assert v["inputs"]["layout"] is None and v["world"]["layout"] == "rooms" and v["world"]["layout_source"] == "world solids"
