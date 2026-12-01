# SPDX-License-Identifier: Apache-2.0
import os
import re

import pytest

from aether_harness import campaign
from aether_harness.verdict import JUDGE_VERSION, launchlog
from aether_harness.verdict.verdict import compute_verdict, render_summary

from synth import T0, WS, accept_line, flight_log, inval_line
from test_campaign import FP_CURRENT, SHA_A, _write_run
from test_verdict_assembly import _pass_shaped_run

PILOT_NODE = os.path.join(WS, "src", "aether_pilot", "aether_pilot", "pilot_node.py")
_TS = re.compile(r"\[(\d{10})\.(\d+)\]")

H1_GEOMETRY = ("[pilot_node-5] [WARN] [1790738582.601849998] [aether_pilot_drone_1]: held target invalidated: "
               "ENU=(12.03,1.66,2.04) blocking OCCUPIED cell=(86, -5, 8). Hover-holding at current pose.")
H1_COMMANDED = ("[pilot_node-5] [WARN] [1790738558.968142479] [aether_pilot_drone_1]: held target invalidated: "
                "ENU=(10.76,-1.40,1.44) blocking OCCUPIED cell=(38, -11, 5) (braking margin). Hover-holding at current pose.")
H1_ACTUAL = ("[pilot_node-5] [WARN] [1790739093.712433035] [aether_pilot_drone_1]: held target invalidated: "
             "ENU=(-5.75,-7.27,2.05) blocking OCCUPIED cell=(-36, -42, 7) (braking margin, actual). Hover-holding at current pose.")

T_AIR = T0 + 40.0
TUP = (1.00, 0.50, 2.00)
TUP_B = (2.00, -0.50, 2.00)


def _row(v, rid):
    return next(r for r in v["rows"] if r["id"] == rid)


def _inject(inp, items):
    lines = open(inp.launch_log).read().splitlines()
    keyed, last = [], float("-inf")
    for i, ln in enumerate(lines):
        m = _TS.search(ln)
        if m:
            last = float(m.group(1) + "." + m.group(2))
        keyed.append((last, 0, i, ln))
    for k, (t, ln) in enumerate(items):
        keyed.append((t, 1, k, ln))
    keyed.sort(key=lambda x: (x[0], x[1], x[2]))
    with open(inp.launch_log, "w") as fh:
        fh.write("\n".join(ln for *_, ln in keyed) + "\n")
    return inp


def _p3b_letter(c):
    return c["hits"] + c["watch"] + c["governed"]


def _classified(items, liftoff_t=None):
    return launchlog.trigger2_classified(launchlog.analyze_launch_lines(flight_log(T0 + 1.0, [], items), drone_ns="drone_1"), liftoff_t=liftoff_t)


@pytest.mark.parametrize("actual,cause", [(False, "commanded"), (True, "actual")])
def test_G1_braking_only_reaccept_is_a_watch_row_and_the_run_passes(tmp_path, actual, cause):
    inp = _inject(_pass_shaped_run(tmp_path), [
        (T_AIR, accept_line(T_AIR, TUP)),
        (T_AIR + 1.0, inval_line(T_AIR + 1.0, TUP, braking=True, actual=actual)),
        (T_AIR + 2.5, accept_line(T_AIR + 2.5, TUP)),
        (T_AIR + 3.0, accept_line(T_AIR + 3.0, TUP)),
    ])
    v = compute_verdict(inp)
    assert v["verdict"] == "PASS" and v["exit_code"] == 0, (v["fail_reasons"], v["void_reasons"])
    d = _row(v, "D")
    assert d["status"] == "PASS" and "trig2=0 (geometry-class; braking watch 1; pre-liftoff 0)" in d["value"]
    w = _row(v, "D.watch")
    assert w["status"] == "WARN" and w["value"].startswith(f"watch=1 tuples=1 causes={{'{cause}': 1}}")
    assert "never FAIL" in w["threshold"] and "[1.0, 0.5, 2.0]" in w["detail"] and cause in w["detail"] and "x2" in w["detail"]
    assert any(x.startswith("D.watch: 1 braking-momentum re-commit(s)") for x in v["warnings"])
    m4 = v["m4"]
    assert m4["trigger2_exact_reaccept"] == [] and m4["trigger2_braking_after_geometry"] == []
    assert [(h["enu"], h["class"], h["cause"], h["reaccepts_braking_only"]) for h in m4["trigger2_braking_watch"]] == [([1.0, 0.5, 2.0], "braking", cause, 2)]
    assert "GEOMETRY-class" in m4["trigger2_rule"]
    c = launchlog.trigger2_classified(launchlog.analyze_launch_log(inp.launch_log), liftoff_t=v["lifecycle"]["liftoff_t"])
    assert len(_p3b_letter(c)) == 1 and c["hits"] == []
    md = render_summary(v)
    assert "trigger #2 (exact re-accept after a GEOMETRY-class invalidation, in flight): 0" in md and "trigger #2 braking watch: [1.0, 0.5, 2.0]" in md


def test_G2_geometry_only_reaccept_fails_d(tmp_path):
    inp = _inject(_pass_shaped_run(tmp_path), [
        (T_AIR, accept_line(T_AIR, TUP)),
        (T_AIR + 1.0, inval_line(T_AIR + 1.0, TUP)),
        (T_AIR + 4.0, accept_line(T_AIR + 4.0, TUP)),
    ])
    v = compute_verdict(inp)
    assert v["verdict"] == "FAIL" and v["exit_code"] == 1
    assert v["criteria_summary"]["D"] == "FAIL" and v["criteria_summary"]["passed_count"] == 3
    assert "D: contacts=0 trig1=0 trig2=1" in v["fail_reasons"]
    assert "trig2=1 (geometry-class; braking watch 0; pre-liftoff 0)" in _row(v, "D")["value"]
    assert _row(v, "D.watch")["status"] == "INFO" and _row(v, "D.watch")["value"].startswith("watch=0 tuples=0")
    assert [(h["enu"], h["class"], h["cause"]) for h in v["m4"]["trigger2_exact_reaccept"]] == [([1.0, 0.5, 2.0], "geometry", "guard")]
    assert "trigger #2 geometry: [1.0, 0.5, 2.0] guard" in render_summary(v)


@pytest.mark.parametrize("order", ["geometry_then_braking", "braking_then_geometry", "braking_reaccept_geometry_reaccept"])
def test_G3_a_tuple_invalidated_by_both_classes_fails_on_the_geometry_one(tmp_path, order):
    g = lambda t: inval_line(t, TUP)  # noqa: E731
    b = lambda t: inval_line(t, TUP, braking=True, actual=True)  # noqa: E731
    acc = lambda t: accept_line(t, TUP)  # noqa: E731
    items = [(T_AIR, acc(T_AIR))]
    if order == "geometry_then_braking":
        items += [(T_AIR + 1.0, g(T_AIR + 1.0)), (T_AIR + 2.0, b(T_AIR + 2.0)), (T_AIR + 3.0, acc(T_AIR + 3.0))]
    elif order == "braking_then_geometry":
        items += [(T_AIR + 1.0, b(T_AIR + 1.0)), (T_AIR + 2.0, g(T_AIR + 2.0)), (T_AIR + 3.0, acc(T_AIR + 3.0))]
    else:
        items += [(T_AIR + 1.0, b(T_AIR + 1.0)), (T_AIR + 1.5, acc(T_AIR + 1.5)), (T_AIR + 2.0, g(T_AIR + 2.0)), (T_AIR + 3.0, acc(T_AIR + 3.0))]
    v = compute_verdict(_inject(_pass_shaped_run(tmp_path), items))
    assert v["verdict"] == "FAIL" and v["criteria_summary"]["D"] == "FAIL" and "D: contacts=0 trig1=0 trig2=1" in v["fail_reasons"]
    m4 = v["m4"]
    assert [(h["class"], h["reaccepts"]) for h in m4["trigger2_exact_reaccept"]] == [("geometry", 1)]
    if order == "braking_reaccept_geometry_reaccept":
        assert [(h["reaccepts_braking_only"], h["reaccepts_after_geometry"]) for h in m4["trigger2_braking_watch"]] == [(1, 1)]
        assert m4["trigger2_braking_after_geometry"] == [] and _row(v, "D.watch")["status"] == "WARN"
    else:
        assert m4["trigger2_braking_watch"] == [] and _row(v, "D.watch")["status"] == "INFO"
        assert [(h["cause"], h["reaccepts_braking_only"]) for h in m4["trigger2_braking_after_geometry"]] == [("actual", 0)]
        assert "braking-after-geometry=1 (counted in D through the geometry record)" in _row(v, "D.watch")["value"]


@pytest.mark.parametrize("tail", [
    " blocking OCCUPIED cell=(3, 4, 5) (braking margin, predicted). Hover-holding at current pose.",
    " blocking OCCUPIED cell=(3, 4, 5) (braking margin) (late). Hover-holding at current pose.",
    " blocking OCCUPIED cell=(3, 4, 5) (shell). Hover-holding at current pose.",
    " blocking OCCUPIED cell=None (braking margin). Hover-holding at current pose.",
    " blocking OCCUPIED cell=(3, 4, 5) braking margin. Hover-holding at current pose.",
])
def test_G4_unparseable_class_counts_as_geometry(tmp_path, tail):
    a = launchlog.analyze_launch_lines([inval_line(T_AIR, TUP, tail=tail)])
    assert len(a.invalidations) == 1 and a.counts["held_invalidated"] == 1 and a.counts["held_invalidated_braking"] == 0
    inv = a.invalidations[0].data
    assert (inv["class"], inv["cause"], inv["braking"], inv["tail"]) == ("geometry", "unparsed", False, tail)
    assert inv["cell"] == (None if "cell=None" in tail else (3, 4, 5))
    inp = _inject(_pass_shaped_run(tmp_path), [
        (T_AIR, accept_line(T_AIR, TUP)),
        (T_AIR + 1.0, inval_line(T_AIR + 1.0, TUP, tail=tail)),
        (T_AIR + 2.0, accept_line(T_AIR + 2.0, TUP)),
    ])
    v = compute_verdict(inp)
    assert v["verdict"] == "FAIL" and "D: contacts=0 trig1=0 trig2=1" in v["fail_reasons"]
    assert [(h["cause"], h["tail"]) for h in v["m4"]["trigger2_exact_reaccept"]] == [("unparsed", tail)]


def test_G5_preliftoff_invalidations_are_reported_never_counted_whatever_the_class(tmp_path):
    takeoff_tup = (-0.22, -0.07, 2.00)
    items = [
        (T0 + 2.0, accept_line(T0 + 2.0, takeoff_tup)),
        (T0 + 3.0, inval_line(T0 + 3.0, takeoff_tup, braking=True)),
        (T0 + 3.5, inval_line(T0 + 3.5, takeoff_tup)),
        (T0 + 4.0, accept_line(T0 + 4.0, takeoff_tup)),
        (T0 + 12.0, accept_line(T0 + 12.0, takeoff_tup)),
        (T0 + 3.8, inval_line(T0 + 3.8, TUP_B)),
        (T_AIR + 1.0, inval_line(T_AIR + 1.0, TUP_B, braking=True)),
        (T_AIR + 2.0, accept_line(T_AIR + 2.0, TUP_B)),
    ]
    v = compute_verdict(_inject(_pass_shaped_run(tmp_path), items))
    lift = v["lifecycle"]["liftoff_t"]
    assert T0 + 4.0 < lift < T0 + 12.0
    assert v["verdict"] == "PASS", v["fail_reasons"]
    m4 = v["m4"]
    assert m4["trigger2_exact_reaccept"] == [] and m4["trigger2_braking_after_geometry"] == []
    assert sorted((tuple(h["enu"]), h["class"]) for h in m4["trigger2_preliftoff_reaccepts"]) == [
        ((-0.22, -0.07, 2.0), "braking"), ((-0.22, -0.07, 2.0), "geometry"), ((2.0, -0.5, 2.0), "geometry")]
    assert [(h["enu"], h["reaccepts_braking_only"]) for h in m4["trigger2_braking_watch"]] == [([2.0, -0.5, 2.0], 1)]
    assert "pre-liftoff 3)" in _row(v, "D")["value"]
    assert any("exact re-accept(s) after invalidation BEFORE liftoff" in x for x in v["warnings"])


def test_G6_the_three_pilot_forms_classify_and_the_pilot_still_logs_them():
    a = launchlog.analyze_launch_lines([H1_GEOMETRY, H1_COMMANDED, H1_ACTUAL])
    got = [(e.data["enu"], e.data["class"], e.data["cause"], e.data["cell"], e.data["braking"], e.data["actual"]) for e in a.invalidations]
    assert got == [
        ((12.03, 1.66, 2.04), "geometry", "guard", (86, -5, 8), False, False),
        ((10.76, -1.40, 1.44), "braking", "commanded", (38, -11, 5), True, False),
        ((-5.75, -7.27, 2.05), "braking", "actual", (-36, -42, 7), True, True),
    ]
    assert a.counts["held_invalidated"] == 3 and a.counts["held_invalidated_braking"] == 2
    assert all("tail" not in e.data for e in a.invalidations)
    src = open(PILOT_NODE).read()
    assert 'braking_cause = " (braking margin)"' in src and 'braking_cause = " (braking margin, actual)"' in src
    assert src.count("braking_cause = ") == 3
    assert 'f"held target invalidated: ENU=({held_enu[0]:.2f},"' in src
    assert 'f"blocking OCCUPIED cell="' in src and 'f"{held_block_cell}{braking_cause}. "' in src and 'f"Hover-holding at current pose."' in src


def test_G7_h1_run2_shape_partitions_the_p3b_letter_into_hits_watch_and_governed():
    t = T0 + 50.0
    T, U = (-5.75, -7.27, 2.05), (-6.69, -12.23, 2.33)
    items = [(t, accept_line(t, T)), (t + 1, inval_line(t + 1, T, actual=True)), (t + 1.2, accept_line(t + 1.2, T)),
             (t + 2, inval_line(t + 2, T)), (t + 7, accept_line(t + 7, T)),
             (t + 10, inval_line(t + 10, T, actual=True)), (t + 11, accept_line(t + 11, T)),
             (t + 20, inval_line(t + 20, T, actual=True)), (t + 21, accept_line(t + 21, T)),
             (t + 30, accept_line(t + 30, U)), (t + 31, inval_line(t + 31, U)), (t + 34, accept_line(t + 34, U)),
             (t + 40, inval_line(t + 40, U)), (t + 43, accept_line(t + 43, U))]
    c = _classified(items, liftoff_t=T0 + 10.0)
    assert len(_p3b_letter(c)) == 6 and c["pre"] == []
    assert [(tuple(h["enu"]), h["cause"]) for h in c["hits"]] == [(T, "guard"), (U, "guard"), (U, "guard")]
    assert [(tuple(h["enu"]), h["reaccepts_braking_only"], h["reaccepts_after_geometry"]) for h in c["watch"]] == [(T, 1, 3)]
    gov = c["governed"]
    assert [(tuple(h["enu"]), h["cause"], h["reaccepts_braking_only"]) for h in gov] == [(T, "actual", 0), (T, "actual", 0)]
    assert {h["governing_geometry_line"] for h in gov} == {c["hits"][0]["line"]}
    hits, pre = launchlog.trigger2_reaccepts(launchlog.analyze_launch_lines(flight_log(T0 + 1.0, [], items)), liftoff_t=T0 + 10.0)
    assert hits == c["hits"] and pre == []


def test_G8_judge_version_is_p3c_and_p3b_scored_runs_never_count_toward_a_p3c_claim(tmp_path):
    assert JUDGE_VERSION not in ("p3-2026-09-29", "p3b-2026-09-29") and campaign.JUDGE_VERSION == JUDGE_VERSION
    v = compute_verdict(_pass_shaped_run(tmp_path))
    assert v["judge_version"] == JUDGE_VERSION and v["judge"]["version"] == JUDGE_VERSION
    assert _row(v, "D.watch")["status"] == "INFO"
    root = tmp_path / "runs"
    root.mkdir()
    for i, judge in enumerate(["p3b-2026-09-29", JUDGE_VERSION, JUDGE_VERSION, JUDGE_VERSION]):
        _write_run(root, f"r{i}", SHA_A, "PASS", f"2026-09-30T0{i}:00:00Z", judge=judge, ttd=100.0)
    c = campaign.evaluate_claim(campaign.collect_runs(str(root)), SHA_A, fingerprint=FP_CURRENT)
    assert [e["run_id"] for e in c.excluded] == ["r0"] and f"p3b-2026-09-29 != {JUDGE_VERSION}" in c.excluded[0]["why"]
    assert c.default_attempts == ["r1", "r2", "r3"] and c.default_streak == 3


def test_G9_a_contact_fails_d_with_only_braking_reaccepts_present(tmp_path):
    from synth import tour
    b = tour()
    b.move_to(-2.5, -8.0).move_to(-4.80, -8.0, speed=1.0).hold(0.5, tilt_deg=40.0).move_to(-2.5, -8.0).hold(70.0)
    inp = _inject(_pass_shaped_run(tmp_path, truth=b.build()), [
        (T_AIR, accept_line(T_AIR, TUP)),
        (T_AIR + 1.0, inval_line(T_AIR + 1.0, TUP, braking=True)),
        (T_AIR + 2.0, accept_line(T_AIR + 2.0, TUP)),
    ])
    v = compute_verdict(inp)
    assert v["verdict"] == "FAIL" and v["criteria_summary"]["D"] == "FAIL"
    assert any(x.startswith("D: contacts=") and "trig2=0" in x and not x.startswith("D: contacts=0") for x in v["fail_reasons"])
    assert _row(v, "D.watch")["status"] == "WARN"
