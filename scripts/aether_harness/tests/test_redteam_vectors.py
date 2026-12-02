# SPDX-License-Identifier: Apache-2.0
"""False-pass vectors: PASS-shaped runs with one fault that must read FAIL or VOID."""
import json
import math
import os
import re

import numpy as np
import pytest

from aether_harness.verdict import bagio, contacts, launchlog, lifecycle, quadrants, truth, world
from aether_harness.verdict.verdict import VerdictInputs, compute_verdict

from synth import (DOORWAY_POKE, PXH_CLEAN, T0, WORLD_SDF, TrackBuilder, burst_wall_stamps, coverage_json, diag_track, done_flight_lines, odom_stamps, solids,
                   takeoff, target_track, tour, write_truth_log)


def build_inputs(d, track, pct=95.0, pxh=PXH_CLEAN, cov_override=None, hold_s=65.0, end_t=None, arm_t=None, pxh_end_offset=None, bag=None,
                 t_done=None, sim_time=False, wall_t=None, frame_offset=None, end_reason=None, end_detail=None):
    d = str(d)
    truth_path = os.path.join(d, "gz_truth.log")
    write_truth_log(truth_path, track, wall_t=wall_t, sim_time=sim_time)
    t0 = T0 + 1.0
    t_done = t_done if t_done is not None else float(track.t[-1]) - 68.0
    lines = done_flight_lines(t0, t_done=t_done, hold_s=hold_s, pos=(2.5, 0.0, 2.0))
    with open(os.path.join(d, "launch.log"), "w") as fh:
        fh.write("\n".join(lines) + "\n")
    with open(os.path.join(d, "px4_1.log"), "w") as fh:
        fh.write(pxh)
    cov = cov_override or coverage_json(pct)
    with open(os.path.join(d, "coverage.json"), "w") as fh:
        json.dump(cov, fh)
    return VerdictInputs(
        launch_log=os.path.join(d, "launch.log"), gz_truth=truth_path, world=WORLD_SDF, out_dir=d,
        pxh_log=os.path.join(d, "px4_1.log"), coverage_json=os.path.join(d, "coverage.json"), check_regenerate=False,
        expected_spawn=(-2.5, 0.0, 0.1), end_t=end_t, arm_t=arm_t, pxh_log_end_offset=pxh_end_offset, bag=bag,
        frame_offset=frame_offset, end_reason=end_reason, end_detail=end_detail,
    )


def wall_face_x(name="part_v_n"):
    return {x.name: x for x in solids()}[name].xmax


def test_R0_control_passes(tmp_path):
    b = tour()
    b.hold(70.0)
    v = compute_verdict(build_inputs(tmp_path, b.build(), sim_time=True))
    assert v["verdict"] == "PASS", (v["void_reasons"], v["fail_reasons"])
    assert v["criteria_summary"]["passed_count"] == 4
    assert v["contacts"]["derivative_basis"] == "sim"
    ba = next(r for r in v["rows"] if r["id"] == "M3.band_align")
    assert ba["status"] == "PASS"


@pytest.mark.parametrize("dist", [0.370, 0.352, 0.401])
def test_R1_prop_strike_between_0p35_and_0p45_is_a_contact(tmp_path, dist):
    face = wall_face_x()
    b = tour()
    b.move_to(-2.5, -2.0).move_to(face + dist, -2.0, speed=1.0)
    b.hold(0.4, tilt_deg=40.0)
    b.jump_to(-2.5, -2.0, speed=3.0, tilt_deg=30.0)
    b.move_to(0.0, 0.0).hold(70.0)
    tk = b.build()
    dmin, _ = world.min_distance_array(solids(), tk.xyz)
    assert dmin[tk.z > 0.3].min() == pytest.approx(dist, abs=0.005)
    v = compute_verdict(build_inputs(tmp_path, tk))
    assert v["criteria_summary"]["D"] == "FAIL" and v["verdict"] == "FAIL"
    assert v["contacts"]["contacts"] >= 1
    first = v["contacts"]["episodes"][0]
    assert first["model"] == "part_v_n" and first["corroborated"]


def test_R1d_flight1_class_velocity_drop_without_tilt_is_a_contact(tmp_path):
    face = wall_face_x()
    b = tour()
    b.move_to(-2.5, -2.0).move_to(face + 0.55, -2.0, speed=1.0)
    b.jump_to(face + 0.40, -2.0, speed=1.0)
    b.jump_to(face + 0.42, -2.0, speed=0.25)
    b.hold(0.3)
    b.move_to(-2.5, -2.0, speed=0.5).move_to(0.0, 0.0).hold(70.0)
    rep = contacts.find_contacts(b.build(), solids())
    assert len(rep.contacts) == 1 and "accel" in rep.contacts[0].reason and rep.contacts[0].tilt_pk < 25


def test_R12_slow_body_press_is_a_certain_contact(tmp_path):
    face = wall_face_x()
    b = tour()
    b.move_to(-2.5, -2.0).move_to(face + 0.20, -2.0, speed=0.3, tilt_deg=10.0).hold(3.0, tilt_deg=10.0).move_to(-2.5, -2.0, speed=0.3).move_to(0.0, 0.0).hold(70.0)
    v = compute_verdict(build_inputs(tmp_path, b.build()))
    assert v["criteria_summary"]["D"] == "FAIL"
    e = v["contacts"]["episodes"][0]
    assert e["certain"] and e["corroborated"] and e["tilt_pk"] < 25 and e["accel_pk"] < 4


def test_E01_doorway_pass_at_0p31_stays_a_near_miss(tmp_path):
    face = wall_face_x()
    b = tour()
    b.move_to(-2.5, -2.0).move_to(face + 0.31, -2.0, speed=1.0, tilt_deg=12.0).hold(0.2, tilt_deg=12.0).move_to(-2.5, -2.0, speed=1.0).move_to(0.0, 0.0).hold(70.0)
    v = compute_verdict(build_inputs(tmp_path, b.build()))
    assert v["contacts"]["contacts"] == 0 and v["contacts"]["near_misses"] == 1
    assert v["verdict"] == "PASS" and any("near-miss" in w for w in v["warnings"])


def test_burst_wall_stamps_do_not_corroborate_a_near_miss(tmp_path):
    face = wall_face_x()
    b = tour()
    b.move_to(-2.5, -2.0).move_to(face + 0.40, -2.0, speed=1.0).hold(0.3).move_to(-2.5, -2.0, speed=1.0).move_to(0.0, 0.0).hold(70.0)
    tk = b.build()
    wall = burst_wall_stamps(tk.t, every_s=2.0, stall_s=0.25)
    assert int((np.diff(wall) < 0.002).sum()) > 100
    naive_v = np.linalg.norm(np.diff(tk.xyz, axis=0), axis=1) / np.maximum(np.diff(wall), 1e-9)
    assert naive_v.max() > 10.0
    inp = build_inputs(tmp_path, tk, sim_time=True, wall_t=wall)
    v = compute_verdict(inp)
    assert v["contacts"]["derivative_basis"] == "sim"
    assert v["contacts"]["contacts"] == 0 and v["contacts"]["near_misses"] == 1
    assert v["contacts"]["accel_excursions"] == []
    # Fixture cruise is 1.5 m/s; the bound allows 10 %.
    parsed = truth.parse_truth_file(inp.gz_truth)["x500_depth_1"]
    assert parsed.speed().max() < 1.65 and parsed.accel_mag().max() < 4.0
    assert parsed.t[-1] == pytest.approx(wall[-1], abs=1e-5)


def test_truth_parser_defaults_missing_zero_fields():
    lines = [
        "1.0|header {", "1.0|  stamp {", "1.0|    sec: 5", "1.0|    nsec: 0", "1.0|  }", "1.0|}", "1.0|pose {",
        '1.0|  name: "x500_depth_1"', "1.0|  id: 1", "1.0|  position {", "1.0|    z: 0.24", "1.0|  }", "1.0|  orientation {", "1.0|    w: 1", "1.0|  }", "1.0|}",
    ]
    tr = truth.parse_truth_lines(lines)["x500_depth_1"]
    assert len(tr) == 1 and tr.xyz[0].tolist() == [0.0, 0.0, 0.24] and tr.quat[0].tolist() == [0.0, 0.0, 0.0, 1.0]
    assert tr.sim_t is not None and tr.sim_t[0] == pytest.approx(5.0)


def test_R2b_contact_hidden_in_a_truth_hole_is_VOID(tmp_path):
    b = tour()
    b.move_to(-2.5, -2.0).move_to(-4.80, -2.0, speed=1.0).hold(0.5, tilt_deg=40.0).move_to(-2.5, -2.0).move_to(0.0, 0.0).hold(110.0)
    tk = b.build()
    dmin, _ = world.min_distance_array(solids(), tk.xyz)
    j = int(np.argmin(np.where(tk.z > 0.3, dmin, np.inf)))
    tc = float(tk.t[j])
    os.makedirs(tmp_path / "a")
    os.makedirs(tmp_path / "b")
    v_a = compute_verdict(build_inputs(tmp_path / "a", tk))
    assert v_a["verdict"] == "FAIL" and v_a["criteria_summary"]["D"] == "FAIL"
    keep = ~((tk.t >= tc - 10.0) & (tk.t <= tc + 10.0))
    tk2 = truth.Track(tk.name, tk.t[keep], tk.xyz[keep], tk.quat[keep])
    v_b = compute_verdict(build_inputs(tmp_path / "b", tk2))
    assert v_b["verdict"] == "VOID"
    assert any("gap" in r for r in v_b["void_reasons"])
    assert v_b["truth_integrity"]["max_gap_after_liftoff_s"] > 19.0


def test_R3_truth_capture_dying_before_the_end_mark_is_VOID(tmp_path):
    b = tour()
    b.hold(10.0)
    t_done = b.now
    b.hold(5.0)
    t_cut = b.now
    b.move_to(-2.5, -2.0).move_to(-4.80, -2.0, speed=1.0).hold(0.5, tilt_deg=40.0).move_to(0.0, 0.0).hold(50.0)
    tk = b.build()
    keep = tk.t <= t_cut
    tk2 = truth.Track(tk.name, tk.t[keep], tk.xyz[keep], tk.quat[keep])
    v = compute_verdict(build_inputs(tmp_path, tk2, end_t=float(tk.t[-1]), t_done=t_done, arm_t=float(tk.t[0]) + 3.0))
    assert v["verdict"] == "VOID"
    assert v["truth_integrity"]["covers_end"] is False and v["truth_integrity"]["covers_arm"] is True
    v2 = compute_verdict(build_inputs(tmp_path, tk, arm_t=float(tk.t[0]) - 5.0, end_t=float(tk.t[-1])))
    assert v2["verdict"] == "VOID" and v2["truth_integrity"]["covers_arm"] is False


def test_R5a_doorway_pokes_held_1p2s_do_not_enter(tmp_path):
    b = TrackBuilder()
    takeoff(b)
    b.move_to(0.0, 0.0)
    for r, (a, p) in DOORWAY_POKE.items():
        b.move_to(*a).move_to(*p).hold(1.2).move_to(*a).move_to(0.0, 0.0)
    b.hold(70.0)
    v = compute_verdict(build_inputs(tmp_path, b.build()))
    assert v["criteria_summary"]["C"] == "FAIL" and v["verdict"] == "FAIL"
    assert v["quadrants"]["entered"] == [] and set(v["quadrants"]["entered_loose"]) == set(world.ROOMS)


def test_R5b_six_0p2s_pokes_per_room_do_not_enter(tmp_path):
    b = TrackBuilder()
    takeoff(b)
    b.move_to(0.0, 0.0)
    for r, (a, p) in DOORWAY_POKE.items():
        b.move_to(*a)
        for _ in range(6):
            b.move_to(*p, speed=2.0).hold(0.2).move_to(*a, speed=2.0)
        b.move_to(0.0, 0.0)
    b.hold(70.0)
    v = compute_verdict(build_inputs(tmp_path, b.build()))
    assert v["criteria_summary"]["C"] == "FAIL" and v["quadrants"]["entered"] == []


def test_R5c_deep_dwell_without_a_doorway_crossing_does_not_enter():
    reg = world.regions_from_solids(solids())
    b = TrackBuilder(start=(-8.0, -1.0, 2.0))
    b.hold(8.0)
    q = quadrants.quadrant_census(b.build(), reg)
    assert q.dwell_s["WEST"] >= 5.0 and q.entered_by_dwell == ["WEST"] and q.entered == []


def test_room_observed_census_requires_sensed_rooms(tmp_path):
    reg = world.regions_from_solids(solids())
    snap = tmp_path / "snapshot.txt"
    rows = ["# aether-coverage-snapshot v1", "# resolution: 0.2"]
    off = (-2.4, 0.5, 0.6)
    for (x, y) in [(-9.0, -3.0), (9.0, 3.0), (3.0, -9.0), (0.0, 0.0)]:  # WEST, EAST, SOUTH, HUB (world) -> odom = world - off
        rows.append(f"{x - off[0]!r},{y - off[1]!r},{2.1 - off[2]!r},FREE")
    rows.append(f"{1.0 - off[0]!r},{9.0 - off[1]!r},{2.1 - off[2]!r},OCCUPIED")
    snap.write_text("\n".join(rows) + "\n")
    census = quadrants.room_observed_census(str(snap), off, reg)
    assert census["WEST"] == 1 and census["EAST"] == 1 and census["SOUTH"] == 1 and census["NORTH"] == 0
    b = tour()
    b.hold(70.0)
    inp = build_inputs(tmp_path, b.build(), frame_offset=off)
    inp.snapshot = str(snap)
    v = compute_verdict(inp)
    assert v["criteria_summary"]["C"] == "FAIL" and any("NORTH" in r for r in v["fail_reasons"])


def test_R6_floor_skid_is_a_mission_loss(tmp_path):
    b = tour()
    b.move_to(-2.5, -2.0).move_to(-2.5, -2.0, 0.2, speed=1.0)
    b.move_to(-4.85, -2.0, 0.2, speed=1.0).hold(1.0, tilt_deg=40.0).move_to(-2.5, -2.0, 0.2, speed=1.0)
    b.move_to(-2.5, -2.0, 2.0, speed=1.0).move_to(0.0, 0.0).hold(70.0)
    v = compute_verdict(build_inputs(tmp_path, b.build()))
    assert v["verdict"] == "FAIL"
    assert next(r for r in v["rows"] if r["id"] == "X")["status"] == "FAIL"
    assert v["lifecycle"]["mission_loss_t"] is not None and v["lifecycle"]["grounded_max_s"] > 2.0


def test_R7_pxh_tokens_after_the_mark_are_never_silent(tmp_path):
    b = tour()
    b.hold(70.0)
    pxh = PXH_CLEAN + "WARN  [health_and_arming_checks] Preflight Fail: Attitude failure (roll)\nWARN  [failsafe] Failsafe activated\nINFO  [commander] Landing detected\nWARN  [failsafe] Failsafe activated\n"
    v = compute_verdict(build_inputs(tmp_path, b.build(), pxh=pxh, pxh_end_offset=len(PXH_CLEAN.encode())))
    assert v["m3"]["pxh_post_mark_counts"] == {"failsafe_activated": 1, "attitude_failure": 1, "disarmed": 0}
    assert any("between the flight-end byte mark" in w for w in v["warnings"])


def test_R8_bag_status_ending_early_does_not_silence_px4_failsafes(tmp_path, monkeypatch):
    bag_dir = tmp_path / "bag"
    bag_dir.mkdir()
    b = tour()
    b.hold(70.0)
    tk = b.build()
    arm_t = float(tk.t[0]) + 4.0
    end_t = float(tk.t[-1])
    t_status = np.arange(arm_t - 1.0, arm_t + 30.0, 0.5)
    off = np.array([-2.5, 0.0, 0.11])
    t_od = np.arange(float(tk.t[0]), float(tk.t[-1]), 1.0 / 125.0)
    xyz_od = np.stack([np.interp(t_od, tk.t, tk.xyz[:, k]) for k in range(3)], axis=1) - off
    # Without odom stamps, target and diag, the bag-derived rows read VOID.
    odom = bagio.OdomTrack(t_od, xyz_od, np.tile([0, 0, 0, 1.0], (len(t_od), 1)), odom_stamps(t_od, float(tk.t[0]), mode="corrected"))

    def fake_bag(status_t):
        return bagio.BagSummary(path=str(bag_dir), start_t=arm_t - 2.0, duration_s=end_t - arm_t + 2.0,
                                topics={"/drone_1/aether/viz/voxel_grid": 500, "/drone_1/odom": len(t_od)}, odom=odom,
                                status=bagio.StatusTrack(status_t, np.full(len(status_t), 2), np.full(len(status_t), 14), np.zeros(len(status_t), dtype=bool)),
                                frontier_counts=[(end_t, 0)], voxel_grid_msgs=500,
                                target=target_track(float(tk.t[0]), float(tk.t[-1])), diag=diag_track(float(tk.t[0]), float(tk.t[-1])))

    monkeypatch.setattr(bagio, "read_bag", lambda *a, **k: fake_bag(t_status))
    pxh = PXH_CLEAN + "WARN  [failsafe] Failsafe activated\n" * 4
    inp = build_inputs(tmp_path, tk, pxh=pxh, bag=str(bag_dir), end_t=end_t, arm_t=arm_t)
    v = compute_verdict(inp)
    assert v["m3"]["bag_status_spans_flight"] is False
    assert v["m3"]["hard"]["failsafe_activated"] == 4 and v["verdict"] == "FAIL"
    monkeypatch.setattr(bagio, "read_bag", lambda *a, **k: fake_bag(np.arange(arm_t - 1.0, end_t + 1.5, 0.5)))
    inp2 = build_inputs(tmp_path, tk, pxh=PXH_CLEAN + "WARN  [failsafe] Failsafe activated\n", bag=str(bag_dir), end_t=end_t, arm_t=arm_t)
    v2 = compute_verdict(inp2)
    assert v2["m3"]["bag_status_spans_flight"] is True and v2["m3"]["hard"]["failsafe_activated"] == 0 and v2["verdict"] == "PASS"
    inp3 = build_inputs(tmp_path, tk, pxh=PXH_CLEAN + "WARN  [failsafe] Failsafe activated\n", bag=str(bag_dir), end_t=end_t, arm_t=arm_t,
                        pxh_end_offset=len(PXH_CLEAN.encode()) + 60)
    v3 = compute_verdict(inp3)
    assert v3["verdict"] == "FAIL" and any("contradiction" in r for r in v3["fail_reasons"])


def test_R9_reordered_cylinder_tags_parse_all_28_solids(tmp_path):
    txt = open(WORLD_SDF).read()
    txt2 = re.sub(r"<cylinder><radius>([^<]+)</radius><length>([^<]+)</length></cylinder>", r"<cylinder><length>\2</length><radius>\1</radius></cylinder>", txt)
    assert txt2 != txt
    p = tmp_path / "world_reordered.sdf"
    p.write_text(txt2)
    assert len(world.parse_sdf_solids(str(p))) == 28
    m13 = re.search(r"<model name='obstacle_13'>.*?</model>", txt, flags=re.S)
    assert m13 is not None
    stripped = re.sub(r"<geometry>.*?</geometry>", "<geometry><mesh><uri>x.dae</uri></mesh></geometry>", m13.group(0), flags=re.S)
    txt3 = txt.replace(m13.group(0), stripped, 1)
    assert txt3 != txt
    p3 = tmp_path / "world_nogeom.sdf"
    p3.write_text(txt3)
    with pytest.raises(ValueError):
        world.parse_sdf_solids(str(p3))
    b = tour()
    b.hold(70.0)
    inp = build_inputs(tmp_path, b.build())
    inp.world = str(p3)
    v = compute_verdict(inp)
    assert v["verdict"] == "VOID" and any("unusable" in r for r in v["void_reasons"])
    txt4 = re.sub(r"<model name='obstacle_20'>.*?</model>", "", txt, count=1, flags=re.S)
    p4 = tmp_path / "world_27.sdf"
    p4.write_text(txt4)
    inp.world = str(p4)
    v4 = compute_verdict(inp)
    assert v4["verdict"] == "VOID" and any("27 solids" in r for r in v4["void_reasons"])


def test_R10_pilot_line_quoting_planner_text_is_not_a_done_entry():
    lines = [
        "[pilot_node-4] [INFO] [1800000001.000000000] [aether_pilot_drone_1]: note: planner said LOCAL → DONE: streak 3 ≥ 3 and no live unretired clusters (live=0 retired=0) — hovering",
        "[pilot_node-4] [INFO] [1800000001.000000000] [aether_pilot_drone_1]: Plan[Done]: pos=(0.00, 0.00, 2.00) → target=(0.00, 0.00, 2.00) yaw=0.10 gain=0 streak=3 (of 500 candidates)",
        "[exploration_node-5] [AETHER] LOCAL → DONE: streak 3 ≥ 3 and no live unretired clusters (live=0 retired=0) — hovering at current pose",
    ]
    a = launchlog.analyze_launch_lines(lines)
    assert a.count("done_entry") == 1 and a.count("plan_done") == 0 and a.done_entries[0].line == 3


def test_unroutable_tokens_are_split_and_only_the_transition_is_a_transition():
    lines = [
        "[exploration_node-5] [AETHER] WARN: GLOBAL re-route unroutable (clusters live, no route) — falling back to LOCAL",
        "[exploration_node-5] [AETHER] WARN: low-gain streak 4 ≥ 3 but routing unroutable (clusters live, no route) — staying LOCAL",
        "[exploration_node-5] [AETHER] WARN: low-gain streak 5 ≥ 3 but routing unroutable (clusters live, no route) — staying LOCAL",
    ]
    a = launchlog.analyze_launch_lines(lines)
    assert a.count("global_reroute_unroutable") == 1 and a.count("streak_unroutable_staying_local") == 2 and a.count("unroutable") == 3
    assert [e.kind for e in a.transitions] == ["unroutable"]


def test_process_deaths_in_flight_are_VOID_and_teardown_deaths_are_not(tmp_path):
    b = tour()
    b.hold(70.0)
    tk = b.build()
    inp = build_inputs(tmp_path, tk, arm_t=float(tk.t[0]) + 3.0, end_t=float(tk.t[-1]))
    lines = open(inp.launch_log).read().splitlines()
    lines.append(f"[python3-3] [INFO] [{float(tk.t[-1]) + 5.0:.9f}] [px4_odom_shim_drone_1]: odom")
    lines.append("[ERROR] [python3-3]: process has died [pid 1475533, exit code 1, cmd 'python3 px4_odom_shim.py'].")
    open(inp.launch_log, "w").write("\n".join(lines) + "\n")
    v = compute_verdict(inp)
    assert v["m3"]["proc_deaths_inflight"] == [] and v["verdict"] == "PASS"
    mid = float(tk.t[0]) + 40.0
    lines.insert(len(lines) // 2, f"[python3-3] [INFO] [{mid:.9f}] [px4_odom_shim_drone_1]: odom")
    lines.insert(len(lines) // 2 + 1, "[ERROR] [pilot_node-4]: process has died [pid 1475535, exit code -11, cmd 'pilot_node'].")
    open(inp.launch_log, "w").write("\n".join(lines) + "\n")
    v2 = compute_verdict(inp)
    assert v2["verdict"] == "VOID" and any("process death" in r for r in v2["void_reasons"])
    v3 = compute_verdict(build_inputs(tmp_path, tk, end_reason="launch_died", end_detail="rc=1"))
    assert v3["verdict"] == "VOID"


def test_band_alignment_dz_beyond_0p3_is_VOID_not_FAIL(tmp_path):
    b = tour()
    b.hold(70.0)
    v = compute_verdict(build_inputs(tmp_path, b.build(), frame_offset=(-2.58, -0.27, -0.95)))
    assert v["verdict"] == "VOID"
    assert any("dz" in r for r in v["void_reasons"])
    assert v["offset_prearm"] is not None and "offset" in v["offset_prearm"]


def test_band_alignment_low_cruise_altitude_is_VOID(tmp_path):
    import synth
    old = synth.CRUISE_Z
    synth.CRUISE_Z = 0.5
    try:
        b = tour()
        b.hold(70.0)
        tk = b.build()
    finally:
        synth.CRUISE_Z = old
    v = compute_verdict(build_inputs(tmp_path, tk, frame_offset=(-2.5, 0.0, 0.0)))
    assert v["verdict"] == "VOID"
    assert v["band_alignment"]["z_stats"]["in_band_fraction"] < 0.9
    assert any("cruise truth z" in r for r in v["void_reasons"])


def test_band_alignment_excludes_tumbles_so_a_crash_is_FAIL_not_VOID(tmp_path):
    b = tour()
    b.hold(30.0)
    x, y, _ = b.pos
    b.hold(3.0, tilt_deg=95.0)
    b.move_to(x, y, 0.05, speed=2.0, tilt_deg=95.0).hold(40.0, tilt_deg=95.0)
    v = compute_verdict(build_inputs(tmp_path, b.build()))
    assert v["verdict"] == "FAIL"
    assert next(r for r in v["rows"] if r["id"] == "M3.band_align")["status"] == "PASS"
    assert next(r for r in v["rows"] if r["id"] == "X")["status"] == "FAIL"


def test_X_row_reads_the_harness_crash_end_reason(tmp_path):
    b = tour()
    b.hold(70.0)
    v = compute_verdict(build_inputs(tmp_path, b.build(), end_reason="crash", end_detail="Preflight Fail: Attitude failure"))
    x = next(r for r in v["rows"] if r["id"] == "X")
    assert x["status"] == "FAIL" and "crash" in x["value"] and v["verdict"] == "FAIL"


def test_mission_loss_cutoff_keeps_the_run5_roster_shape():
    b = TrackBuilder(start=(-2.5, -8.0, 2.0))
    b.hold(1.0).move_to(-4.6, -8.0, 0.2, speed=1.0).hold(30.0)
    tk = b.build()
    life = lifecycle.lifecycle(tk)
    assert life.mission_loss_t is not None
    rep = contacts.find_contacts(tk, solids(), liftoff_t=life.liftoff_t, flight_end_t=life.mission_loss_t + lifecycle.GROUNDED_LOSS_S)
    assert all(e.t_end <= life.mission_loss_t + lifecycle.GROUNDED_LOSS_S + 1e-6 for e in rep.episodes)
