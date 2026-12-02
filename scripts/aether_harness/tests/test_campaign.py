# SPDX-License-Identifier: Apache-2.0
"""Campaign aggregator tests on synthetic run directories; no ROS or git needed."""
import json
import os

import pytest

from aether_harness import campaign
from aether_harness.verdict import JUDGE_VERSION, judge_fingerprint

SHA_A = "a" * 40
SHA_B = "b" * 40
FP_CURRENT = judge_fingerprint()
FP_OTHER = "f" * 64


def _write_run(root, run_id, sha, status, utc, world="seed_42_rooms.sdf", angle=0.0, dirty=False, judge=JUDGE_VERSION, ttd=None, reasons=(), infra=None,
               incomplete=False, fingerprint=FP_CURRENT, cov=91.5, contacts=0, dz=0.03, armed=None):
    d = root / run_id
    d.mkdir()
    exit_code = {"PASS": 0, "FAIL": 1, "VOID": 2}.get(status)
    m = {"run_id": run_id, "utc_start": utc, "aether_git": {"sha": sha, "short": sha[:7], "dirty": dirty},
         "config": {"world": f"/ws/worlds/demo/{world}", "num_drones": 1, "max_flight_s": 1200.0, "spawn_angle_deg": angle},
         "world": {"path": f"/ws/worlds/demo/{world}", "sha256": "w" * 64}, "spawn_poses": {"drone_1": "-2.500000,0.000000,0.100000" if angle == 0.0 else "0.000000,-2.500000,0.100000"},
         "launch_args": {"spawn_angle": angle}, "judge": {"version": judge, "fingerprint": fingerprint}, "judge_version": judge,
         "end": {"reason": "done_held" if status == "PASS" else "settled", "flight_s_after_arm": 400.0}}
    if (armed if armed is not None else (status is not None and not infra)):
        m["arm"] = {"drone_1": {"t": 1.0, "frame_offset_at_arm": [-2.5, 0.0, 0.0]}}
    if incomplete:
        m["status"] = "running"
    else:
        m["status"] = "infra_error" if infra else "complete"
        m["infra_error"] = infra
        m["exit_code"] = 2 if infra else exit_code
        if status in ("PASS", "FAIL", "VOID") and not infra:
            m["verdict"] = {"verdict": status, "exit_code": exit_code}
            v = {"verdict": status, "exit_code": exit_code, "fail_reasons": list(reasons) if status == "FAIL" else [], "void_reasons": list(reasons) if status == "VOID" else [],
                 "time_to_done": {"done_entry_t": 1.0 if ttd is not None else None, "from_liftoff_s": ttd, "from_arm_s": None if ttd is None else ttd + 5.0},
                 "coverage": {"pct": cov}, "contacts": {"contacts": contacts}, "band_alignment": {"offset_dz": dz}, "criteria_summary": {"A": status, "B": status, "C": status, "D": status}}
            (d / "verdict.json").write_text(json.dumps(v))
    (d / "manifest.json").write_text(json.dumps(m))
    return d


@pytest.fixture
def runs(tmp_path):
    root = tmp_path / "runs"
    root.mkdir()
    (root / "not_a_run").mkdir()  # no manifest: must be skipped
    (root / "stray.stdout").write_text("x")
    return root


def _ids(records):
    return [r.run_id for r in records]


def test_CP1_every_attempt_is_listed_in_start_order_with_its_reason(runs):
    _write_run(runs, "r3_fail", SHA_A, "FAIL", "2026-09-30T10:03:00Z", reasons=["A: no DONE entry", "B: coverage 40 % < 90.00 %"])
    _write_run(runs, "r1_pass", SHA_A, "PASS", "2026-09-30T10:01:00Z", ttd=412.5)
    _write_run(runs, "r2_void", SHA_A, "VOID", "2026-09-30T10:02:00Z", reasons=["M3.stamp_bias: odom stamps not on the planning clock"])
    _write_run(runs, "r4_infra", SHA_A, None, "2026-09-30T10:04:00Z", infra="EKF did not converge within 60 s")
    _write_run(runs, "r5_abandoned", SHA_A, None, "2026-09-30T10:05:00Z", incomplete=True)
    recs = campaign.collect_runs(str(runs))
    assert _ids(recs) == ["r1_pass", "r2_void", "r3_fail", "r4_infra", "r5_abandoned"]
    by = {r.run_id: r for r in recs}
    assert by["r1_pass"].status == "PASS" and by["r1_pass"].time_to_done_s == 412.5 and by["r1_pass"].reason == ""
    assert by["r2_void"].status == "VOID" and "stamp_bias" in by["r2_void"].reason
    assert by["r3_fail"].status == "FAIL" and "no DONE entry" in by["r3_fail"].reason and "coverage 40" in by["r3_fail"].reason
    assert by["r4_infra"].status == "INFRA" and by["r4_infra"].reason.startswith("infra, no flight flown (never armed): EKF")
    assert by["r5_abandoned"].status == "INCOMPLETE"
    md = campaign.render_markdown(recs)
    for rid in _ids(recs):
        assert rid in md
    assert "412.5" in md and "**INCOMPLETE**" in md


def test_CP2_claim_needs_three_consecutive_pass_plus_both_variants(runs):
    seq = [("d1", "PASS"), ("d2", "PASS"), ("d3", "FAIL"), ("d4", "PASS")]
    for i, (rid, st) in enumerate(seq):
        _write_run(runs, rid, SHA_A, st, f"2026-09-30T1{i}:00:00Z", reasons=["D: contacts=1"] if st == "FAIL" else ())
    _write_run(runs, "v_spawn", SHA_A, "PASS", "2026-09-30T15:00:00Z", angle=90.0)
    _write_run(runs, "v_world", SHA_A, "PASS", "2026-09-30T16:00:00Z", world="seed_43_rooms.sdf")
    recs = campaign.collect_runs(str(runs))
    c = campaign.evaluate_claim(recs, SHA_A)
    assert not c.satisfied and c.default_streak == 2 and c.default_statuses == ["PASS", "PASS", "FAIL", "PASS"]
    assert len(c.reasons) == 1 and "longest consecutive PASS streak 2 < 3" in c.reasons[0]
    assert c.alt_spawn_pass == 1 and c.alt_world_pass == 1
    _write_run(runs, "d5", SHA_A, "PASS", "2026-09-30T17:00:00Z")
    _write_run(runs, "d6", SHA_A, "PASS", "2026-09-30T18:00:00Z")
    c2 = campaign.evaluate_claim(campaign.collect_runs(str(runs)), SHA_A)
    assert c2.satisfied and c2.default_streak == 3 and c2.reasons == []
    assert c2.counts == {"PASS": 7, "FAIL": 1, "VOID": 0, "INCOMPLETE": 0, "INFRA": 0}
    assert campaign.CLAIM_MIN_CONSECUTIVE == 3


def test_CP3_a_verdict_void_is_an_attempt_that_breaks_the_streak_and_stays_listed(runs):
    for i, (rid, st, reasons) in enumerate([("p1", "PASS", ()), ("p2", "PASS", ()), ("v", "VOID", ["band alignment: odom->gz dz +0.60 m exceeds 0.3 m"]), ("p3", "PASS", ()), ("p4", "PASS", ())]):
        _write_run(runs, rid, SHA_A, st, f"2026-09-30T1{i}:00:00Z", reasons=reasons)
    _write_run(runs, "v_spawn", SHA_A, "PASS", "2026-09-30T20:00:00Z", angle=90.0)
    _write_run(runs, "v_world", SHA_A, "PASS", "2026-09-30T21:00:00Z", world="seed_43_rooms.sdf")
    c = campaign.evaluate_claim(campaign.collect_runs(str(runs)), SHA_A)
    assert c.default_statuses == ["PASS", "PASS", "VOID", "PASS", "PASS"] and c.default_streak == 2 and not c.satisfied
    assert c.counts["VOID"] == 1 and "v" in c.default_attempts and "band alignment" in {r.run_id: r for r in campaign.collect_runs(str(runs))}["v"].reason
    assert campaign.longest_pass_streak(["PASS", "INCOMPLETE", "PASS", "PASS", "PASS", "FAIL"]) == 3


def test_CP4_dirty_tree_and_other_judge_runs_are_excluded_and_named(runs):
    for i, rid in enumerate(("c1", "c2")):
        _write_run(runs, rid, SHA_A, "PASS", f"2026-09-30T1{i}:00:00Z")
    _write_run(runs, "dirty3", SHA_A, "PASS", "2026-09-30T13:00:00Z", dirty=True)
    _write_run(runs, "oldjudge", SHA_A, "PASS", "2026-09-30T14:00:00Z", judge="p2-old")
    _write_run(runs, "other_sha", SHA_B, "PASS", "2026-09-30T15:00:00Z")
    _write_run(runs, "v_spawn", SHA_A, "PASS", "2026-09-30T16:00:00Z", angle=90.0)
    _write_run(runs, "v_world", SHA_A, "PASS", "2026-09-30T17:00:00Z", world="seed_43_rooms.sdf")
    c = campaign.evaluate_claim(campaign.collect_runs(str(runs)), SHA_A)
    assert not c.satisfied and c.default_streak == 2
    assert {e["run_id"] for e in c.excluded} == {"dirty3", "oldjudge"}
    assert any("dirty" in e["why"] for e in c.excluded) and any("never mixes judges" in e["why"] for e in c.excluded)
    assert "other_sha" not in c.default_attempts and not any(e["run_id"] == "other_sha" for e in c.excluded)


def test_CP5_variant_rules_name_the_missing_variant(runs):
    for i in range(3):
        _write_run(runs, f"d{i}", SHA_A, "PASS", f"2026-09-30T1{i}:00:00Z")
    c = campaign.evaluate_claim(campaign.collect_runs(str(runs)), SHA_A)
    assert not c.satisfied and c.default_streak == 3
    assert any("alternate spawn" in r and "0 PASS over 0 attempt" in r for r in c.reasons)
    assert any("seed_43_rooms.sdf" in r and "0 PASS" in r for r in c.reasons)
    _write_run(runs, "v_spawn_fail", SHA_A, "FAIL", "2026-09-30T14:00:00Z", angle=90.0, reasons=["D: contacts=1"])
    _write_run(runs, "v_world", SHA_A, "PASS", "2026-09-30T15:00:00Z", world="seed_43_rooms.sdf")
    c2 = campaign.evaluate_claim(campaign.collect_runs(str(runs)), SHA_A)
    assert not c2.satisfied and c2.alt_spawn_attempts == 1 and c2.alt_spawn_pass == 0 and c2.alt_world_pass == 1
    assert len(c2.reasons) == 1 and "alternate spawn" in c2.reasons[0]
    # A PASS at the alternate angle on the OTHER world is not the alternate-spawn variant.
    _write_run(runs, "v_both", SHA_A, "PASS", "2026-09-30T16:00:00Z", angle=45.0, world="seed_43_rooms.sdf")
    c3 = campaign.evaluate_claim(campaign.collect_runs(str(runs)), SHA_A)
    assert not c3.satisfied and c3.alt_spawn_pass == 0 and c3.alt_world_pass == 2


def test_CP6_filters(runs):
    _write_run(runs, "a0", SHA_A, "PASS", "2026-09-30T10:00:00Z")
    _write_run(runs, "a90", SHA_A, "PASS", "2026-09-30T11:00:00Z", angle=90.0)
    _write_run(runs, "b43", SHA_B, "FAIL", "2026-09-30T12:00:00Z", world="seed_43_rooms.sdf", reasons=["A: no DONE entry"])
    _write_run(runs, "aold", SHA_A, "PASS", "2026-09-30T13:00:00Z", judge="p2-old")
    recs = campaign.collect_runs(str(runs))
    assert _ids(campaign.filter_runs(recs, sha=SHA_A[:7])) == ["a0", "a90", "aold"]
    assert _ids(campaign.filter_runs(recs, world="seed_43_rooms.sdf")) == ["b43"]
    assert _ids(campaign.filter_runs(recs, spawn_angle_deg=90.0)) == ["a90"]
    assert _ids(campaign.filter_runs(recs, judge_version=JUDGE_VERSION)) == ["a0", "a90", "b43"]
    assert _ids(campaign.filter_runs(recs, sha=SHA_A, spawn_angle_deg=0.0, judge_version=JUDGE_VERSION)) == ["a0"]


def test_CP7_pre_p3_runs_read_as_unversioned_and_never_count(runs):
    d = _write_run(runs, "baseline", SHA_A, "FAIL", "2026-09-29T07:00:00Z", reasons=["A: no DONE entry"])
    m = json.load(open(d / "manifest.json"))
    del m["judge"], m["judge_version"]
    (d / "manifest.json").write_text(json.dumps(m))
    recs = campaign.collect_runs(str(runs))
    assert recs[0].judge_version is None and "unversioned" in campaign.render_markdown(recs)
    c = campaign.evaluate_claim(recs, SHA_A)
    assert c.excluded and c.excluded[0]["run_id"] == "baseline" and c.default_attempts == []


def test_CP8_cli_claim_exit_code_and_json_output(runs, tmp_path, monkeypatch):
    for i in range(3):
        _write_run(runs, f"d{i}", SHA_A, "PASS", f"2026-09-30T1{i}:00:00Z")
    _write_run(runs, "v_spawn", SHA_A, "PASS", "2026-09-30T14:00:00Z", angle=90.0)
    js = tmp_path / "campaign.json"
    md = tmp_path / "campaign.md"
    rc = campaign.main(["--runs-dir", str(runs), "--sha", SHA_A, "--claim", "--json", str(js), "--markdown", str(md)])
    assert rc == 1
    doc = json.load(open(js))
    assert doc["judge_version"] == JUDGE_VERSION and len(doc["runs"]) == 4 and doc["claim"]["satisfied"] is False
    assert "NOT satisfied" in open(md).read() and "seed_43_rooms.sdf" in open(md).read()
    _write_run(runs, "v_world", SHA_A, "PASS", "2026-09-30T15:00:00Z", world="seed_43_rooms.sdf")
    assert campaign.main(["--runs-dir", str(runs), "--sha", SHA_A[:7], "--claim"]) == 0
    assert campaign.main(["--runs-dir", str(runs)]) == 0
    monkeypatch.setattr(campaign, "head_sha", lambda ws: SHA_B)
    assert campaign.main(["--runs-dir", str(runs), "--head", "--claim"]) == 1


def test_CP9_same_version_different_fingerprint_is_excluded_and_named(runs, tmp_path):
    for i, rid in enumerate(("d0", "d1")):
        _write_run(runs, rid, SHA_A, "PASS", f"2026-09-30T1{i}:00:00Z")
    _write_run(runs, "d2_otherfp", SHA_A, "PASS", "2026-09-30T12:00:00Z", fingerprint=FP_OTHER)
    _write_run(runs, "d3_nofp", SHA_A, "PASS", "2026-09-30T13:00:00Z", fingerprint=None)
    _write_run(runs, "v_spawn", SHA_A, "PASS", "2026-09-30T14:00:00Z", angle=90.0)
    _write_run(runs, "v_world", SHA_A, "PASS", "2026-09-30T15:00:00Z", world="seed_43_rooms.sdf")
    recs = campaign.collect_runs(str(runs))
    loose = campaign.evaluate_claim(recs, SHA_A)
    assert loose.satisfied and loose.default_streak == 4 and loose.judge_fingerprint is None and loose.excluded == []
    strict = campaign.evaluate_claim(recs, SHA_A, fingerprint=FP_CURRENT)
    assert not strict.satisfied and strict.default_streak == 2 and strict.default_attempts == ["d0", "d1"]
    assert {e["run_id"] for e in strict.excluded} == {"d2_otherfp", "d3_nofp"}
    for e in strict.excluded:
        assert "fingerprint" in e["why"] and "never mixes judges" in e["why"] and JUDGE_VERSION in e["why"]
    assert any("none !=" in e["why"] for e in strict.excluded)
    md = campaign.render_markdown(recs, strict, current_fingerprint=FP_CURRENT)
    assert f"(fingerprint {FP_CURRENT[:12]})" in md and "d2_otherfp" in md and f"| {JUDGE_VERSION}! |" in md
    js = tmp_path / "c.json"
    assert campaign.main(["--runs-dir", str(runs), "--sha", SHA_A, "--claim", "--json", str(js)]) == 1
    doc = json.load(open(js))
    assert doc["claim"]["judge_fingerprint"] == FP_CURRENT and doc["claim"]["default_streak"] == 2
    _write_run(runs, "d4", SHA_A, "PASS", "2026-09-30T16:00:00Z")
    assert campaign.main(["--runs-dir", str(runs), "--sha", SHA_A, "--claim"]) == 0
    assert campaign.main(["--runs-dir", str(runs), "--sha", SHA_A, "--claim", "--judge-version", "p2-old", "--json", str(js)]) == 1
    assert json.load(open(js))["claim"]["judge_fingerprint"] is None


def test_CP10_exit_0_without_a_verdict_record_is_never_a_pass(runs):
    assert campaign.status_of({"status": "complete", "exit_code": 0}, None) == ("INCOMPLETE", "exit 0 but no verdict record (manifest verdict / verdict.json missing): never a PASS")
    assert campaign.status_of({"status": "complete", "exit_code": 0, "verdict": {"verdict": "PASS"}}, None)[0] == "PASS"
    for i, rid in enumerate(("p0", "p1")):
        _write_run(runs, rid, SHA_A, "PASS", f"2026-09-30T1{i}:00:00Z")
    d = _write_run(runs, "p2_truncated", SHA_A, "PASS", "2026-09-30T12:00:00Z")
    m = json.load(open(d / "manifest.json"))
    del m["verdict"]
    (d / "manifest.json").write_text(json.dumps(m))
    (d / "verdict.json").unlink()
    _write_run(runs, "p3", SHA_A, "PASS", "2026-09-30T13:00:00Z")
    recs = campaign.collect_runs(str(runs))
    by = {r.run_id: r for r in recs}
    assert by["p2_truncated"].status == "INCOMPLETE" and by["p2_truncated"].exit_code == 0 and "never a PASS" in by["p2_truncated"].reason
    c = campaign.evaluate_claim(recs, SHA_A, fingerprint=FP_CURRENT)
    assert c.default_statuses == ["PASS", "PASS", "INCOMPLETE", "PASS"] and c.default_streak == 2 and c.counts["INCOMPLETE"] == 1
