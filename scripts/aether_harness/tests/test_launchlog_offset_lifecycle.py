# SPDX-License-Identifier: Apache-2.0
"""Tests for launch-log verdicts, frame offset, lifecycle, end conditions and preflight."""
import numpy as np
import pytest

from aether_harness import monitor, preflight
from aether_harness.verdict import contacts, launchlog, lifecycle, offset, pxhlog
from aether_harness.verdict.truth import make_track, quat_for_tilt

from synth import (PXH_RUN5_EXCERPT, T0, TrackBuilder, accept_line, done_flight_lines, flight_log, inval_line, plan_line,
                   solids, stamp_line, takeoff, tour)

AIR = lambda t: (2.0, 0.0)  # noqa: E731 - airborne, level


def _analysis(lines):
    return launchlog.analyze_launch_lines(lines, drone_ns="drone_1")


def test_A1_done_held_airborne_passes():
    t0 = T0 + 1.0
    a = _analysis(done_flight_lines(t0, t_done=t0 + 100.0, hold_s=65.0))
    ca = launchlog.criterion_a(a, AIR)
    assert ca.passed, ca.reasons
    assert ca.entries == 1 and ca.last_entry_retired == 0 and ca.done_span_s >= 60.0
    assert ca.final_mode == "Done" and ca.hover_max_dev_m <= 0.05


def test_A2_wake_after_done_is_not_held():
    t0 = T0 + 1.0
    a = _analysis(done_flight_lines(t0, t_done=t0 + 100.0, hold_s=65.0, wake_at=t0 + 130.0))
    ca = launchlog.criterion_a(a, AIR)
    assert not ca.passed
    assert ca.wakes_after_last_entry == 1 and ca.final_mode == "Local"
    assert any("wake" in r for r in ca.reasons)


def test_A3_give_ups_at_done_are_reported_not_failed():
    t0 = T0 + 1.0
    a = _analysis(done_flight_lines(t0, t_done=t0 + 100.0, hold_s=65.0, retired=3))
    ca = launchlog.criterion_a(a, AIR)
    assert a.done_entries[-1].data["note"]
    assert ca.passed, ca.reasons
    assert (ca.last_entry_live, ca.last_entry_retired) == (3, 3)


def test_A3b_wake_after_done_with_give_ups_still_fails():
    t0 = T0 + 1.0
    a = _analysis(done_flight_lines(t0, t_done=t0 + 100.0, hold_s=65.0, retired=3, wake_at=t0 + 130.0))
    ca = launchlog.criterion_a(a, AIR)
    assert not ca.passed and ca.wakes_after_last_entry == 1
    assert any("wake" in r for r in ca.reasons)


def test_A3c_done_entry_with_live_unretired_clusters_fails():
    t0 = T0 + 1.0
    a = _analysis(done_flight_lines(t0, t_done=t0 + 100.0, hold_s=65.0, retired=2, live=3))
    ca = launchlog.criterion_a(a, AIR)
    assert not ca.passed
    assert any("live=3 retired=2" in r for r in ca.reasons)
    assert len(ca.reasons) == 1  # held, Done, airborne: the unretired cluster is the only failure


def test_A4_short_done_span_fails():
    t0 = T0 + 1.0
    a = _analysis(done_flight_lines(t0, t_done=t0 + 100.0, hold_s=30.0))
    ca = launchlog.criterion_a(a, AIR)
    assert not ca.passed and any("span" in r for r in ca.reasons)


def test_A4b_hover_target_drift_fails():
    t0 = T0 + 1.0
    a = _analysis(done_flight_lines(t0, t_done=t0 + 100.0, hold_s=65.0, mismatch_hover=True))
    ca = launchlog.criterion_a(a, AIR)
    assert not ca.passed and any("hover" in r for r in ca.reasons)


def test_A4c_done_on_the_ground_fails():
    t0 = T0 + 1.0
    a = _analysis(done_flight_lines(t0, t_done=t0 + 100.0, hold_s=65.0))
    ca = launchlog.criterion_a(a, lambda t: (0.0, 0.0))
    assert not ca.passed and any("airborne" in r for r in ca.reasons)


def test_A5_no_done_token_fails_with_zero_entries():
    t0 = T0 + 1.0
    plans = [(t0 + 10 + 0.4 * i, "Local", (0, 0, 2.0), (3, 1, 2.0)) for i in range(50)]
    a = _analysis(flight_log(t0, plans))
    ca = launchlog.criterion_a(a, AIR)
    assert not ca.passed and ca.entries == 0 and ca.reasons == ["no DONE entry"]
    assert a.counts["plan_local"] == 50 and a.counts["plan_done"] == 0


def test_A6_aether_lines_carry_last_stamp_forward():
    t0 = T0 + 1.0
    lines = flight_log(t0, [(t0 + 20.0, "Local", (0, 0, 2.0), (3, 1, 2.0))])
    lines.append(stamp_line(t0 + 33.5))
    lines.append(plan_line("Local", (0, 0, 2.0), (3, 1, 2.0)))
    lines.append(plan_line("Local", (0, 0, 2.0), (3, 1, 2.0)))
    a = _analysis(lines)
    assert a.t0 == pytest.approx(t0, abs=1e-6)
    assert [p.t for p in a.plans] == pytest.approx([t0 + 20.0, t0 + 33.5, t0 + 33.5], abs=1e-6)


def test_A7_trigger2_exact_reaccept_only():
    t0 = T0 + 1.0
    extra = [
        (t0 + 30.0, accept_line(t0 + 30.0, (-2.50, -8.70, 3.10))),
        (t0 + 31.0, inval_line(t0 + 31.0, (-2.50, -8.70, 3.10), braking=True)),
        (t0 + 32.4, accept_line(t0 + 32.4, (-2.50, -8.70, 3.10))),
        (t0 + 40.0, inval_line(t0 + 40.0, (1.00, 2.00, 2.50))),
        (t0 + 41.0, accept_line(t0 + 41.0, (1.10, 2.00, 2.50))),
        (t0 + 50.0, inval_line(t0 + 50.0, (3.00, 1.00, 2.00))),
        (t0 + 51.2, accept_line(t0 + 51.2, (3.00, 1.00, 2.00))),
    ]
    a = _analysis(flight_log(t0, [], extra))
    c = launchlog.trigger2_classified(a)
    assert [h["enu"] for h in c["watch"]] == [[-2.5, -8.7, 3.1]] and c["watch"][0]["cause"] == "commanded"
    assert c["watch"][0]["first_reaccept_dt"] == pytest.approx(1.4, abs=0.01)
    assert [h["enu"] for h in c["hits"]] == [[3.0, 1.0, 2.0]] and c["hits"][0]["class"] == "geometry" and c["pre"] == [] and c["governed"] == []
    hits, pre = launchlog.trigger2_reaccepts(a)
    assert hits == c["hits"] and pre == []
    assert a.counts["held_invalidated"] == 3 and a.counts["held_invalidated_braking"] == 1


def test_A8_trigger2_ignores_preliftoff_takeoff_tuple_reaccepts():
    t0 = T0 + 1.0
    liftoff = t0 + 9.5
    tup = (0.06, 0.28, 2.00)
    extra = [
        (t0 + 7.0, accept_line(t0 + 7.0, tup)),
        (t0 + 8.1, "[pilot_node-4] [WARN] [%.9f] [aether_pilot_drone_1]: held target invalidated: ENU=(0.06,0.28,2.00) blocking OCCUPIED cell=(3, -1, 5) (braking margin, actual). Hover-holding at current pose." % (t0 + 8.1)),
        (t0 + 8.148, accept_line(t0 + 8.148, tup)),
        (t0 + 8.5, accept_line(t0 + 8.5, tup)),
        (t0 + 11.0, accept_line(t0 + 11.0, tup)),
        (t0 + 14.0, accept_line(t0 + 14.0, tup)),
        (t0 + 26.4, inval_line(t0 + 26.4, (-4.62, 2.16, 2.73), braking=True)),
        (t0 + 26.546, accept_line(t0 + 26.546, (-4.62, 2.16, 2.73))),
    ]
    a = _analysis(flight_log(t0, [], extra))
    c = launchlog.trigger2_classified(a, liftoff_t=liftoff)
    assert c["hits"] == [] and [h["enu"] for h in c["watch"]] == [[-4.62, 2.16, 2.73]]
    pre = c["pre"]
    assert [h["enu"] for h in pre] == [[0.06, 0.28, 2.0]] and pre[0]["reaccepts"] == 4 and pre[0]["reaccepts_after_liftoff"] == 2 and pre[0]["actual"] is True
    ungated = launchlog.trigger2_classified(a)
    assert len(ungated["hits"]) + len(ungated["watch"]) == 2 and ungated["pre"] == []
    # The liftoff gate keys on the invalidation time, so one 0.1 s after liftoff is in flight.
    extra2 = [(t0 + 9.6, inval_line(t0 + 9.6, tup, braking=True)), (t0 + 12.0, accept_line(t0 + 12.0, tup))]
    c2 = launchlog.trigger2_classified(_analysis(flight_log(t0, [], extra2)), liftoff_t=liftoff)
    assert len(c2["watch"]) == 1 and c2["hits"] == [] and c2["pre"] == []
    extra3 = [(t0 + 9.6, inval_line(t0 + 9.6, tup)), (t0 + 12.0, accept_line(t0 + 12.0, tup))]
    hits3, pre3 = launchlog.trigger2_reaccepts(_analysis(flight_log(t0, [], extra3)), liftoff_t=liftoff)
    assert len(hits3) == 1 and pre3 == []


def test_O1_offset_recovered_from_airborne_window():
    gz = tour().build()
    off = np.array([-2.4, 0.5, 0.6])
    odom_t = gz.t[::2] + 0.004  # 25 Hz, 4 ms skew (within the 30 ms pairing tol)
    odom_xyz = gz.xyz[::2] - off
    odom_xyz = odom_xyz.copy()
    odom_xyz[odom_t > gz.t[-1] - 10.0] += 5.0
    est = offset.estimate_offset(odom_t, odom_xyz, gz)
    assert est.offset == pytest.approx(tuple(off), abs=0.01)
    assert est.method == "airborne median" and est.consistent is True
    assert est.prearm == pytest.approx(tuple(off), abs=0.01)


def test_O2_contact_windows_excluded():
    gz = tour().build()
    off = np.array([-2.4, 0.5, 0.6])
    odom_t = gz.t.copy()
    odom_xyz = gz.xyz - off
    mid = (gz.t > gz.t[0] + 40) & (gz.t < gz.t[0] + 80)
    odom_xyz = odom_xyz.copy()
    odom_xyz[mid] += np.array([3.0, 3.0, 0.0])
    with_excl = offset.estimate_offset(odom_t, odom_xyz, gz, exclude_windows=[(gz.t[0] + 40, gz.t[0] + 80)])
    without = offset.estimate_offset(odom_t, odom_xyz, gz)
    assert with_excl.offset == pytest.approx(tuple(off), abs=0.01)
    assert with_excl.n_pairs_airborne < without.n_pairs_airborne


def test_L1_ansi_pxh_tokens():
    px = pxhlog.analyze_pxh_text(PXH_RUN5_EXCERPT)
    assert px.count("armed") == 1 and px.count("takeoff_detected") == 1
    assert px.count("failsafe_activated") == 4 and px.count("attitude_failure") == 2
    assert px.count("disarmed") == 0
    assert px.spawn_pose == (-2.5, 0.0, 0.1)
    assert px.ulg_path == "./log/2026-08-03/09_34_02.ulg"


def test_L2_never_airborne_has_no_liftoff():
    b = TrackBuilder()
    b.hold(30.0)
    lc = lifecycle.lifecycle(b.build())
    assert lc.liftoff_t is None and lc.last_airborne_t is None and lc.airborne_s == 0.0


def test_L3_grounded_while_flying_is_mission_loss():
    b = TrackBuilder()
    takeoff(b)
    b.move_to(0.0, 0.0).hold(5.0)
    x, y, _ = b.pos
    b.move_to(x, y, 0.05, speed=2.0).hold(15.0)
    b.move_to(x, y, 2.0, speed=0.5).hold(5.0)
    lc = lifecycle.lifecycle(b.build())
    assert len(lc.grounded_stretches) == 1 and lc.grounded_max_s > 10.0
    assert lc.mission_loss_t == pytest.approx(lc.grounded_stretches[0][0])
    # A 5 s touchdown (> 2 s) is a mission loss too: the pilot never lands on purpose.
    b2 = TrackBuilder()
    takeoff(b2)
    x, y, _ = b2.pos
    b2.move_to(x, y, 0.05, speed=2.0).hold(5.0).move_to(x, y, 2.0, speed=0.5).hold(5.0)
    lc2 = lifecycle.lifecycle(b2.build())
    assert len(lc2.grounded_stretches) == 1 and lc2.mission_loss_t is not None
    # A ~1.5 s bounce (0.8 s hold + the sub-0.3 m parts of the dip/climb) is not.
    b3 = TrackBuilder()
    takeoff(b3)
    x, y, _ = b3.pos
    b3.move_to(x, y, 0.2, speed=2.0).hold(0.8).move_to(x, y, 2.0, speed=2.0).hold(5.0)
    assert lifecycle.lifecycle(b3.build()).grounded_stretches == []


def test_L4_sustained_tilt_crash_vs_spike():
    b = TrackBuilder()
    takeoff(b)
    b.hold(2.0).hold(1.2, tilt_deg=95.0).hold(2.0)
    lc = lifecycle.lifecycle(b.build())
    assert lc.tilt_crash is not None and lc.tilt_crash[1] >= 1.0
    b2 = TrackBuilder()
    takeoff(b2)
    b2.hold(2.0).hold(0.5, tilt_deg=95.0).hold(2.0)
    assert lifecycle.lifecycle(b2.build()).tilt_crash is None


DONE = "[exploration_node-5] [AETHER] LOCAL → DONE: streak 3 ≥ 3 and no live unretired clusters (live=0 retired=0) — hovering"
WAKE = "[exploration_node-5] [AETHER] DONE → LOCAL: woken by feasible gain (live=0 retired=0 best_gain=80)"


def _tracker(cap=720.0):
    tr = monitor.EndConditionTracker(cap_s=cap)
    tr.mark_armed(1000.0)
    return tr


def test_E1_done_held_60s_ends():
    tr = _tracker()
    tr.observe_launch_line(DONE, 1100.0)
    assert tr.evaluate(1159.0) is None
    r = tr.evaluate(1160.0)
    assert r is not None and r.kind == "done_held"


def test_E2_wake_resets_done_hold():
    tr = _tracker()
    tr.observe_launch_line(DONE, 1100.0)
    tr.observe_launch_line(WAKE, 1130.0)
    assert tr.evaluate(1170.0) is None


def test_E3_crash_guard_ends_immediately():
    tr = _tracker()
    tr.observe_launch_line("[pilot_node-4] [ERROR] [1.0] [aether_pilot_drone_1]: CRASH GUARD: TILT crash: tilt 95 -- streaming and OFFBOARD retries STOPPED", 1100.0)
    r = tr.evaluate(1100.5)
    assert r is not None and r.kind == "crash"


def test_E4_settled_after_180s_stationary():
    tr = _tracker()
    tr.observe_status(1001.0, 2, 14, False)
    for i in range(0, 200):
        tr.observe_truth_z(1001.0 + i, 2.0)
        tr.observe_odom(1001.0 + i, 0.1 * (i % 3), 0.0, 3.2)
    assert tr.evaluate(1001.0 + 179.0) is None
    r = tr.evaluate(1001.0 + 199.0)
    assert r is not None and r.kind == "settled"
    tr2 = _tracker()
    tr2.observe_status(1001.0, 2, 14, False)
    for i in range(0, 200):
        tr2.observe_truth_z(1001.0 + i, 2.0)
        tr2.observe_odom(1001.0 + i, 0.02 * i, 0.0, 2.0)
    assert tr2.evaluate(1001.0 + 199.0) is None


def test_E5_cap_reached():
    tr = _tracker(cap=600.0)
    assert tr.evaluate(1599.0) is None
    r = tr.evaluate(1600.0)
    assert r is not None and r.kind == "cap"


def test_E6_grounded_after_ascent_release_uses_truth_z():
    tr = _tracker()
    tr.observe_status(1001.0, 2, 14, False)
    tr.observe_truth_z(1001.0, 2.0)
    tr.observe_odom(1001.0, 0.0, 0.0, 3.2)
    for i in range(1, 70):
        tr.observe_truth_z(1001.0 + i, 0.05)
        tr.observe_odom(1001.0 + i, 0.0, 0.0, 1.25)
    assert tr.evaluate(1001.0 + 60.0) is None
    r = tr.evaluate(1001.0 + 69.0)
    assert r is not None and r.kind == "grounded"
    tr2 = _tracker()
    tr2.observe_status(1001.0, 2, 14, False)
    for i in range(0, 5):
        tr2.observe_truth_z(1001.0 + i, 0.0)
        tr2.observe_odom(1001.0 + i, 0.0, 0.0, 2.2)
    assert tr2.ascent_released_t is None and tr2.max_z == pytest.approx(0.0)


def test_P1_foreign_gz_is_reported_not_killed():
    table = [(100, 1, "gz sim -s -r some.sdf"), (200, 1, "bash"), (300, 200, "python3 -m aether_harness")]
    hits = preflight.find_foreign(table, own_pids={300})
    assert hits == [(100, "gz sim -s -r some.sdf")]


def test_P2_own_lines_and_ancestors_pass():
    table = [(10, 1, "bash scripts/sim_headless.sh"), (20, 10, "python3 -m aether_harness --no-build"), (30, 20, "gz sim -s -r x.sdf"), (40, 20, "./build/px4_sitl_default/bin/px4 -d -i 1")]
    assert preflight.find_foreign(table, own_pids={20, 30, 40}) == []
