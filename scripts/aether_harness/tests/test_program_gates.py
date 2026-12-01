# SPDX-License-Identifier: Apache-2.0
import json
import math
import os

import numpy as np
import pytest

from aether_harness import program_gates as PG
from aether_harness.verdict import JUDGE_VERSION, judge_fingerprint

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
RUNS = os.path.join(WS, "logs_local", "runs")
FIXTURES = os.path.join(WS, "src", "aether_core", "tests", "fixtures", "h1")
T0 = 1_800_000_000.0
SLOW = os.environ.get("AETHER_SLOW_TESTS") == "1"


def _stamp(t: float) -> str:
    s = f"{t:.9f}"
    return s


def pilot(t, msg):
    return f"[pilot_node-5] [INFO] [{_stamp(t)}] [aether_pilot_drone_1]: {msg}"


def pilot_warn(t, msg):
    return f"[pilot_node-5] [WARN] [{_stamp(t)}] [aether_pilot_drone_1]: {msg}"


def node(t, msg):
    return f"[exploration_node-6] [INFO] [{_stamp(t)}] [drone_1.aether_exploration]: {msg}"


def aether(msg):
    return f"[exploration_node-6] [AETHER] {msg}"


def plan(mode, pos, target, gain=100, streak=0, committed=None):
    c = "none" if committed is None else f"{committed:.2f}"
    return aether(f"Plan[{mode}]: pos=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) → target=({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}) "
                  f"yaw=0.00 gain={gain} streak={streak} (of 500 candidates) {'committed=' + c}")


def view(lines):
    return PG.LogView.from_lines([pilot(T0, "aether_pilot up (namespace=drone_1, drone_id=1, target_sys_id=2)"),
                                  node(T0, "AETHER ready. Waiting for /odom and /cloud...")] + lines)


def test_line_stamps_are_the_judges_timebase():
    lines = [node(T0 + 1.0, "x"), plan("Local", (0, 0, 1), (1, 0, 1)), node(T0 + 2.5, "y"), plan("Global", (0, 0, 1), (5, 0, 1))]
    v = view(lines)
    for p in v.analysis.plans:
        assert v.stamps[p.line - 1] == p.t
    assert [round(p.t - T0, 3) for p in v.analysis.plans] == [1.0, 2.5]


def test_tokens_after_liftoff_count_only_lines_stamped_at_or_after_liftoff():
    lines = [pilot_warn(T0 + 1, "path blocked: start ENU=(0.00,0.00,1.00) -> target ENU=(1.00,0.00,1.00) first OCCUPIED cell=(1, 0, 5). Holding last safe target."),
             aether("GLOBAL: route stalled — skipping cluster 7 for 10 s"),
             pilot_warn(T0 + 5, "path blocked: start ENU=(0.00,0.00,1.00) -> target ENU=(1.00,0.00,1.00) first OCCUPIED cell=(1, 0, 5). Holding last safe target."),
             aether("GLOBAL → LOCAL: gain recovered (best 120 >= 50 for 6 cycles)"),
             pilot_warn(T0 + 6, "target latched: ENU=(1.00,0.00,1.00) previously invalidated. Holding last safe target."),
             plan("Global", (0, 0, 1), (5, 0, 1))]
    v = view(lines)
    after = PG.tokens_after(v, T0 + 4.0)
    assert after["path_blocked"] == 1 and after["gain_recovered"] == 1 and after["target_latched"] == 1 and after["plan_global"] == 1
    assert after["route_stalled"] == 0
    assert PG.tokens_after(v, None)["path_blocked"] == 2


def test_commitments_split_on_target_change_and_age_reset_and_end_on_none():
    a, b = (1.0, 0.0, 1.5), (2.0, 0.0, 1.5)
    seq = [(0.0, a, 0.0), (0.4, a, 0.4), (0.8, a, 0.8), (1.2, b, 0.0), (1.6, b, 0.4), (2.0, a, 0.0), (2.4, a, 0.4), (3.0, None, None)]
    lines = []
    for t, tgt, age in seq:
        lines.append(node(T0 + t, "tick"))
        lines.append(plan("Local", (0, 0, 1.5), tgt or (0, 0, 1.5), committed=age))
    comms = PG.commitments(view(lines))
    assert [(c.target, round(c.dwell_s, 3), c.last_age) for c in comms] == [(a, 1.2, 0.8), (b, 0.8, 0.4), (a, 1.0, 0.4)]
    s = PG.dwell_summary(comms)
    assert s["median_commit_to_release_s"] == 1.0 and s["median_last_age_s"] == 0.4


def test_an_open_commitment_has_no_release_and_is_left_out_of_the_median():
    lines = [node(T0, "t"), plan("Local", (0, 0, 1.5), (1, 0, 1.5), committed=0.0), node(T0 + 5, "t"), plan("Local", (0, 0, 1.5), (1, 0, 1.5), committed=5.0)]
    comms = PG.commitments(view(lines))
    assert len(comms) == 1 and comms[0].t_release is None
    assert PG.dwell_summary(comms)["median_commit_to_release_s"] is None


def test_mode_flips_count_changes_between_consecutive_plans_in_the_window():
    lines = []
    for i, m in enumerate(["Local", "Local", "Global", "Global", "Local", "Global"]):
        lines += [node(T0 + i, "t"), plan(m, (0, 0, 1), (1, 0, 1))]
    v = view(lines)
    assert PG.mode_flips(v.analysis.plans, T0 + 1, T0 + 5, 2.0) == {"flips": 3, "airborne_min": 2.0, "per_min": 1.5}
    assert PG.mode_flips(v.analysis.plans, T0 + 2, T0 + 3, 1.0)["flips"] == 0


def test_an_invalidation_counts_on_a_recenter_cycle_even_behind_a_retirement_line():
    lines = [node(T0, "t"), plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("Grid recentered on (1.00, 0.00, 1.00)"),
             aether("cluster retired: shell-blocked 10 consecutive ranks at (1.00, 2.00, 2.30) — cluster 9 leaves GLOBAL ranking"),
             aether("GLOBAL: route invalidated — re-routed to cluster 4 (2 hops, approach (1.00, 2.00, 2.30))"),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("GLOBAL: route invalidated — re-routed to cluster 5 (1 hops, approach (1.00, 2.00, 2.30))"),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("Grid recentered on (1.00, 0.00, 1.00)"), plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("GLOBAL: route invalidated — re-routed to cluster 6 (1 hops, approach (1.00, 2.00, 2.30))")]
    r = PG.invalidations_on_recenter_cycles(view(lines))
    assert r["total"] == 3 and r["on_recenter_cycle"] == 1 and len(r["other_lines"]) == 2


def test_a_stall_rerank_on_a_recenter_cycle_is_not_a_horizon_invalidation():
    stalled = ("GLOBAL: route stalled — skipping cluster 7 for 10 s (no 0.10 m progress toward the emission "
               "(1.00, 2.00, 2.30) in 3.0 s, 4.00 m away) — re-ranking")
    rerouted = "GLOBAL: route invalidated — re-routed to cluster 4 (2 hops, approach (1.00, 2.00, 2.30))"
    lines = [node(T0, "t"), plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("Grid recentered on (1.00, 0.00, 1.00)"), aether(stalled), aether(rerouted),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("Grid recentered on (1.00, 0.00, 1.00)"), aether(rerouted),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             aether(stalled), plan("Global", (0, 0, 1), (1, 0, 1)), aether(rerouted)]
    r = PG.invalidations_on_recenter_cycles(view(lines))
    assert (r["total"], r["on_recenter_cycle"], r["after_stall"], len(r["other_lines"])) == (3, 1, 1, 1)
    assert [c for _, c in PG.route_selections(view(lines))] == [4, 4, 4]


def test_pair_alternation_counts_adjacent_switches_with_repeats_collapsed():
    rows = PG.pair_alternations([225, 285, 62, 271, 40, 271, 40, 286, 326, 286, 326, 286, 286])
    top = rows[0]
    assert top["pair"] == [286, 326] and top["switches"] == 4 and top["selections"] == [4, 2]
    assert next(r for r in rows if r["pair"] == [40, 271])["switches"] == 3
    assert PG.pair_alternations([1, 1, 1, 2, 2, 1]) == [{"pair": [1, 2], "switches": 2, "selections": [4, 2]}]
    assert all(r["pair"][0] != r["pair"][1] for r in rows)
    assert PG.pair_alternations([7]) == []


def test_route_selections_read_both_the_arm_and_the_reroute_lines():
    lines = [aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 74 (2 hops, approach (5.90, 7.30, 2.30))"),
             aether("GLOBAL: route invalidated — re-routed to cluster 92 (3 hops, approach (-7.70, 1.90, 2.30))")]
    assert [c for _, c in PG.route_selections(view(lines))] == [74, 92]


def test_refusal_accounting_latches_geometry_class_invalidations_and_watches_braking_reaccepts():
    lift = T0 + 10
    lines = [
        pilot_warn(T0 + 5, "held target invalidated: ENU=(9.00,9.00,1.00) blocking OCCUPIED cell=(1, 1, 1). Hover-holding at current pose."),
        pilot(T0 + 11, "target accepted: ENU=(9.00,9.00,1.00) yaw_ned=0.00 grid_age=0.03s occupied_cells=10"),
        pilot_warn(T0 + 12, "held target invalidated: ENU=(1.00,2.00,1.50) blocking OCCUPIED cell=(1, 1, 1). Hover-holding at current pose."),
        pilot(T0 + 12.001, "target refusal published: ENU=(1.00,2.00,1.50) cause=held-target-invalidated"),
        pilot(T0 + 13, "target accepted: ENU=(1.00,2.00,1.50) yaw_ned=0.00 grid_age=0.03s occupied_cells=10"),
        pilot(T0 + 14, "target accepted: ENU=(1.30,2.00,1.50) yaw_ned=0.00 grid_age=0.03s occupied_cells=10"),
        pilot(T0 + 15, "target accepted: ENU=(1.50,2.00,1.50) yaw_ned=0.00 grid_age=0.03s occupied_cells=10"),
        pilot_warn(T0 + 16, "held target invalidated: ENU=(3.00,3.00,2.00) blocking OCCUPIED cell=(1, 1, 1) (braking margin, actual). Hover-holding at current pose."),
        pilot(T0 + 17, "target accepted: ENU=(3.00,3.00,2.00) yaw_ned=0.00 grid_age=0.03s occupied_cells=10"),
        pilot_warn(T0 + 18, "target latched: ENU=(4.00,4.00,2.00) previously-invalidated. Holding last safe target."),
        node(T0 + 19, "target refusal unmatched (rc=0): (4.00, 4.00, 2.00) names no live LOCAL commitment (unmatched=3)"),
        aether("LOCAL: commit released (pilot refused) target=(1.00, 2.00, 1.50) after 1.00 s at 2.00 m — ring-suppressed 10 s"),
    ]
    r = PG.refusal_accounting(view(lines), lift, r_cells=2)
    assert r["refusals_published"] == 1 and r["refusals_by_cause"] == {"held-target-invalidated": 1}
    assert r["bridge_unmatched_lines"] == 1 and r["bridge_unmatched_last_counter"] == 3
    assert r["local_releases"] == {"pilot refused": 1}
    assert r["latch_lines"] == 1 and r["latched_tuples_distinct"] == 2
    assert r["accepts_of_latched_tuple"] == 1
    assert r["braking_exact_reaccepts"] == 1
    assert r["near_duplicate_accepts"] == {"lines": 1, "distinct": 1, "r_cells": 2}


def _glob(t, tgt, pos=(0.0, 0.0, 2.0)):
    return [node(t, "tick"), plan("Global", pos, tgt)]


def _refuse(t, enu, cause="held-target-invalidated", braking=None, warn=True):
    e = f"{enu[0]:.2f},{enu[1]:.2f},{enu[2]:.2f}"
    out = []
    if warn:
        suffix = "" if braking is None else f" ({braking})"
        out.append(pilot_warn(t, f"held target invalidated: ENU=({e}) blocking OCCUPIED cell=(1, 1, 1){suffix}. Hover-holding at current pose."))
    out.append(pilot(t + 0.001, f"target refusal published: ENU=({e}) cause={cause}"))
    return out


A, B, C = (5.0, 5.0, 2.0), (8.0, 1.0, 2.2), (2.0, -3.0, 2.4)


def test_ban_reading_bans_a_refused_global_tuple_and_counts_its_later_emissions_without_the_planner():
    lines = (_glob(T0 + 20, A) + _glob(T0 + 21, B) + _refuse(T0 + 21.5, A)
             + _glob(T0 + 22, A) + _glob(T0 + 23, C) + _glob(T0 + 24, A))
    v = view(lines)
    b = PG.global_ban_reading(v, T0 + 10)
    assert [(e["tuple"], e["class"], e["kind"]) for e in b["events"]] == [(list(A), "geometry", "vertex")]
    assert b["emissions_after_ban"] == 2 and b["banned_vertices"] == [list(A)]
    r = PG.refusal_accounting(v, T0 + 10)
    assert r["guard_lines"] == 0 and r["ban"]["banned_tuples"] == 1
    rows = PG.h1b_rows(_metrics(refusals=r))
    assert _status(rows, "0 emissions of a banned tuple after its ban") == "FAIL"
    assert _status(rows, "ban cross-check: planner 'emission banned' lines vs the ban reading") == "WARN"
    ok = _glob(T0 + 20, A) + _glob(T0 + 21, B) + _refuse(T0 + 21.5, A) + [aether("GLOBAL emission banned — re-routing ENU=(5.00,5.00,2.00)")] + _glob(T0 + 22, C)
    r2 = PG.refusal_accounting(view(ok), T0 + 10)
    assert r2["ban"]["emissions_after_ban"] == 0 and r2["guard_tuples_distinct"] == 1
    rows = PG.h1b_rows(_metrics(refusals=r2))
    assert _status(rows, "0 emissions of a banned tuple after its ban") == "PASS"
    assert _status(rows, "ban cross-check: planner 'emission banned' lines vs the ban reading") == "INFO"


def test_ban_reading_follows_u1_braking_never_bans_unlabelled_does_path_blocked_never():
    lines = (_glob(T0 + 20, A) + _glob(T0 + 20.5, B) + _glob(T0 + 20.7, C)
             + _refuse(T0 + 21, A, braking="braking margin, actual")
             + _refuse(T0 + 22, B, warn=False)
             + _refuse(T0 + 23, C, cause="path-blocked", warn=False)
             + _glob(T0 + 24, A) + _glob(T0 + 25, B) + _glob(T0 + 26, C))
    v = view(lines)
    b = PG.global_ban_reading(v, T0 + 10)
    assert [(e["tuple"], e["class"]) for e in b["events"]] == [(list(B), "unlabelled")]
    assert b["emissions_after_ban"] == 1 and b["not_banned_by_class"] == 1 and b["eligible_refusals"] == 2
    every = PG.global_ban_reading(v, T0 + 10, ban_classes=PG.BAN_CLASSES_ALL)
    assert sorted(e["class"] for e in every["events"]) == ["braking", "unlabelled"] and every["emissions_after_ban"] == 2
    assert PG.refusal_class("held-target-braking", A, T0, None) == "braking"
    assert PG.refusal_class("previously-invalidated", A, T0, None) == "geometry"
    assert PG.refusal_class("held-target-invalidated", A, T0 + 1.0, (T0, A, False)) == "unlabelled"
    assert PG.refusal_class("held-target-invalidated", A, T0 + 0.01, (T0, B, True)) == "unlabelled"
    assert PG.refusal_class("held-target-invalidated", A, T0 + 0.01, (T0, A, True)) == "braking"


def _refuse_s34(t, enu, cause, marker, braking=None, warn=True):
    e = f"{enu[0]:.2f},{enu[1]:.2f},{enu[2]:.2f}"
    out = []
    if warn:
        suffix = "" if braking is None else f" ({braking})"
        out.append(pilot_warn(t, f"held target invalidated: ENU=({e}) blocking OCCUPIED cell=(1, 1, 1){suffix}. Hover-holding at current pose."))
    out.append(pilot(t + 0.001, f"target refusal published: ENU=({e}) cause={cause} class={marker}"))
    return out


def test_ban_reading_reads_the_s34_class_marker_by_name():
    D = (11.0, 4.0, 2.0)
    lines = (_glob(T0 + 20, A) + _glob(T0 + 20.5, B) + _glob(T0 + 20.7, C) + _glob(T0 + 20.8, D)
             + _refuse_s34(T0 + 21, A, "held-target-invalidated", "final", warn=False)
             + _refuse_s34(T0 + 22, B, "path-blocked", "final", warn=False)
             + _refuse_s34(T0 + 23, C, "held-target-invalidated-braking", "transient", braking="braking margin, actual")
             + [pilot(T0 + 24, f"target refusal published: ENU=({D[0]:.2f},{D[1]:.2f},{D[2]:.2f}) cause=path-blocked class=transient")]
             + _glob(T0 + 25, A) + _glob(T0 + 26, B) + _glob(T0 + 27, C) + _glob(T0 + 28, D))
    v = view(lines)
    b = PG.global_ban_reading(v, T0 + 10)
    assert [(e["tuple"], e["cause"], e["class"]) for e in b["events"]] == [
        (list(A), "held-target-invalidated", "geometry"), (list(B), "path-blocked", "geometry")]
    assert b["emissions_after_ban"] == 2 and b["not_banned_by_class"] == 1 and b["eligible_refusals"] == 3
    r = PG.refusal_accounting(v, T0 + 10)
    assert r["refusals_by_marker"] == {"final": 2, "transient": 2}
    assert r["refusals_by_cause"] == {"held-target-invalidated": 1, "path-blocked": 2, "held-target-invalidated-braking": 1}
    assert PG.refusal_class("held-target-invalidated", A, T0, None, marked="final") == "geometry"
    assert PG.refusal_class("held-target-invalidated", A, T0 + 0.01, (T0, A, True), marked="final") == "geometry"
    assert PG.refusal_class("held-target-invalidated", A, T0, None, marked="transient") == "braking"
    assert PG.refusal_class("held-target-invalidated", A, T0, None) == "unlabelled", "unmarked: the pre-S3-4 reading"
    m = PG.REFUSAL_PUB_RE.search("target refusal published: ENU=(1.00,2.00,3.00) cause=held-target-invalidated")
    assert m.group(4) == "held-target-invalidated" and m.group(5) is None


def test_ban_reading_matches_the_last_8_distinct_global_tuples_within_one_voxel_and_ignores_repeats():
    tail = [(10.0 + k, 0.0, 2.0) for k in range(7)]
    lines = _glob(T0 + 20, A)
    for k, tgt in enumerate(tail):
        lines += _glob(T0 + 21 + k, tgt)
    lines += _refuse(T0 + 30, (A[0] + 0.15, A[1], A[2]))
    lines += _refuse(T0 + 31, A)
    lines += _glob(T0 + 32, (20.0, 0.0, 2.0))
    lines += _refuse(T0 + 33, tail[0])
    v = view(lines)
    b = PG.global_ban_reading(v, T0 + 10)
    assert [e["tuple"] for e in b["events"]] == [list(A), list(tail[0])]
    assert b["repeat_refusals_of_banned"] == 1
    late = view(_glob(T0 + 20, A) + [_glob(T0 + 21 + k, (10.0 + k, 0.0, 2.0))[1] for k in range(8)] + _refuse(T0 + 40, A))
    assert PG.global_ban_reading(late, T0 + 10)["events"] == [] and PG.global_ban_reading(late, T0 + 10)["refusals_matching_no_global_tuple"] == 1
    assert PG.global_ban_reading(v, T0 + 50)["events"] == []


def test_ban_reading_classifies_goals_by_the_logged_approach():
    lines = ([aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 7 (1 hops, approach (8.00, 1.00, 2.20))")]
             + _glob(T0 + 20, A) + _glob(T0 + 21, B) + _refuse(T0 + 22, B) + _refuse(T0 + 23, A))
    b = PG.global_ban_reading(view(lines), T0 + 10)
    assert b["banned_goals"] == [list(B)] and b["banned_vertices"] == [list(A)]
    assert PG.global_vertices(view(lines)) == [A]


def test_route_graph_components_join_consecutive_strip_waypoints_and_count_banned_vertices():
    strips = [[(0.0, 0.0, 2.0), (5.0, 0.0, 2.0)], [(5.05, 0.0, 2.0), (9.0, 0.0, 2.0)], [(20.0, 0.0, 2.0), (25.0, 0.0, 2.0)]]
    comps = PG.route_graph_components(strips, [(40.0, 0.0, 2.0)], [(9.0, 0.0, 2.0), (25.0, 0.0, 2.0), (40.0, 0.0, 2.0)])
    assert [(c["vertices"], c["banned"]) for c in comps] == [(3, 1), (2, 1), (1, 1)]


def test_displacement_bins_episodes_and_phase_rates():
    t = np.arange(0.0, 180.0 + 1e-9, 0.02) + T0
    x = np.where(t - T0 < 120.0, 0.2 * (t - T0), 24.0)
    xy = np.column_stack([x, np.zeros_like(x)])
    bins = PG.displacement_bins(t, xy)
    assert [round(b, 2) for b in bins] == [12.0, 12.0, 0.0]
    lines = [node(T0 + 0.0, "t"), plan("Local", (0, 0, 1), (1, 0, 1)), node(T0 + 120.0, "t"), plan("Global", (0, 0, 1), (1, 0, 1)),
             node(T0 + 150.0, "t"), plan("Global", (0, 0, 1), (1, 0, 1))]
    eps = PG.mode_episodes(view(lines).analysis.plans, T0, T0 + 180.0)
    assert eps == [("Local", T0, T0 + 120.0), ("Global", T0 + 120.0, T0 + 180.0)]
    ph = PG.displacement_by_phase(t, xy, eps)
    assert ph["Local"]["net_m_per_min"] == 12.0 and ph["Global"]["net_m_per_min"] == 0.0


def test_longest_stationary_interval_is_the_hover_not_the_transit():
    t = np.arange(0.0, 200.0, 0.02) + T0
    x = np.where(t - T0 < 50.0, 0.5 * (t - T0), np.where(t - T0 < 120.0, 25.0, 25.0 + 0.5 * (t - T0 - 120.0)))
    xy = np.column_stack([x, np.zeros_like(x)])
    dur, start = PG.longest_stationary_s(t, xy)
    assert 70.0 <= dur <= 72.0 and 49.0 <= start - T0 <= 51.0


def test_stationary_row_masks_done_hovers_but_counts_the_same_hover_outside_done():
    t = np.arange(0.0, 300.0, 0.05) + T0
    x = np.where(t - T0 < 100.0, 0.5 * (t - T0), np.where(t - T0 < 190.0, 50.0, 50.0 + 0.5 * (t - T0 - 190.0)))
    xy = np.column_stack([x, np.zeros_like(x)])
    in_done = [("Local", T0, T0 + 100.0), ("Done", T0 + 100.0, T0 + 190.0), ("Local", T0 + 190.0, T0 + 300.0)]
    in_global = [("Local", T0, T0 + 100.0), ("Global", T0 + 100.0, T0 + 190.0), ("Local", T0 + 190.0, T0 + 300.0)]
    straddle = [("Local", T0, T0 + 100.0), ("Global", T0 + 100.0, T0 + 140.0), ("Done", T0 + 140.0, T0 + 190.0), ("Local", T0 + 190.0, T0 + 300.0)]
    assert PG.longest_stationary_outside(t, xy, in_done)[0] < 5.0
    dur, start = PG.longest_stationary_outside(t, xy, in_global)
    assert 89.0 <= dur <= 92.0 and abs(start - (T0 + 100.0)) < 1.5
    assert 39.0 <= PG.longest_stationary_outside(t, xy, straddle)[0] <= 42.0
    rows = PG.h1b_rows(_metrics(longest_stationary_not_done_s=round(dur, 1)))
    assert _status(rows, "no stationary interval > 60 s outside DONE") == "FAIL"


def test_window_origin_replay_reproduces_the_flown_windows():
    centres = [(6.31, -3.01, 1.46), (12.44, 2.24, 2.12), (18.50, 0.56, 2.40), (12.35, 1.54, 2.04), (6.17, -2.32, 1.20), (-0.14, 0.21, 1.10)]
    o = PG.window_origin_voxels(centres)
    assert o[0] == (-50, -50, -25)
    assert o[1] == (-18, -65, -18)
    assert o[2] == (12, -39, -14)
    assert o[4] == (12, -42, -15)
    assert o[5] == (-19, -62, -19)
    assert o[6] == (-51, -49, -19)


def _published_centres(ov, cells, res=0.2):
    r = np.float32(res)
    org = np.array([np.float32(np.float32(o) * r) for o in ov], dtype=np.float32)
    ix = np.asarray(cells, dtype=np.float32)
    return (org[None, :] + (ix + np.float32(0.5)) * r).astype(np.float32)


def test_origin_voxel_of_recovers_the_window_bit_exactly_and_refuses_an_ambiguous_guess():
    rng = np.random.default_rng(3)
    for ov in [(-50, -50, -25), (-82, -92, -12), (12, -39, -14), (-81, -88, -12)]:
        cells = rng.integers(0, [100, 100, 50], size=(500, 3))
        xyz = _published_centres(ov, cells)
        for dg in (-2, -1, 0, 1, 2):
            assert PG.origin_voxel_of(xyz, [ov[0] + dg, ov[1] - dg, ov[2]]) == ov
    with pytest.raises(ValueError):
        PG.origin_voxel_of(_published_centres((-82, -92, -12), [[0, 0, 0], [99, 99, 49]]), (-82, -86, -12))
    with pytest.raises(ValueError):
        PG.origin_voxel_of(np.zeros((0, 3), dtype=np.float32), (0, 0, 0))


def test_a_2dp_replay_is_one_voxel_off_at_run2_l1574_and_the_bit_exact_origin_corrects_it():
    fx = json.load(open(os.path.join(FIXTURES, "r2_hub_west_seq.json")))
    before = [g for g in fx["grids"] if g["t_rel"] < 147.41][-1]
    after = next(g for g in fx["grids"] if g["t_rel"] > 147.41 and g["origin_voxel"] != before["origin_voxel"])
    assert tuple(before["origin_voxel"]) == (-74, -61, -14) and tuple(after["origin_voxel"]) == (-82, -92, -12)
    replayed = PG.recenter_step(before["origin_voxel"], (-6.40, -8.30, 2.54))
    assert replayed == (-82, -91, -12)
    cells = np.random.default_rng(5).integers(0, [100, 100, 50], size=(2000, 3))
    assert PG.origin_voxel_of(_published_centres(after["origin_voxel"], cells), replayed) == (-82, -92, -12)


def test_never_in_window_mask_maps_world_cells_through_the_offset():
    origins = [(0, 0, 0)]
    dims = (10, 10, 10)
    off = (-1.0, 0.0, 0.0)
    den = np.array([[-5, 2, 2], [-4, 2, 2], [4, 2, 2], [5, 2, 2]])
    m = PG.never_in_window_mask(den, off, origins, dims=dims)
    assert m.tolist() == [False, False, False, True]


def _tiny_world():
    PG._ensure_src_paths()
    from aether_scenario_gen.world_model import Obstacle, WorldModel

    return WorldModel(seed=0, world_name="pg_fixture", room_side=6.0, ceiling_height=5.0, world_bounds=(-3.0, 3.0), center_clear_radius=0.0,
                      wall_density=0.0, wall_thickness=0.2,
                      obstacles=[Obstacle(kind="box", x=1.5, y=1.0, radius=0.0, half_x=0.3, half_y=0.3, height=4.5)], partitions=())


@pytest.mark.parametrize("offset", [(-0.33, 0.09, -0.01), (0.0, 0.10, 0.0)])
def test_coverage_accumulator_equals_the_judges_evaluate(offset):
    PG._ensure_src_paths()
    from aether_scenario_gen.coverage_eval.bands import resolve_band_source
    from aether_scenario_gen.coverage_eval.evaluate import evaluate_coverage
    from aether_scenario_gen.coverage_eval.ground_truth import build_ground_truth
    from aether_scenario_gen.coverage_eval.snapshot import STATE_FREE, STATE_OCCUPIED, LatticeUnion

    model = _tiny_world()
    band = resolve_band_source(None)
    truth = build_ground_truth(model, 0.2, seed_point=(0.0, 0.0, band.takeoff_alt))
    lo, hi = band.flight_min, band.flight_max
    den = np.array(sorted(c for c in truth.reachable if lo <= (c[2] + 0.5) * 0.2 <= hi))
    rng = np.random.default_rng(7)
    acc = PG.CoverageAccumulator(den, offset)
    union = LatticeUnion(0.2)
    for f in range(6):
        org = np.float32(-2.0 + 0.2 * f)
        ix = rng.integers(0, 30, size=(400, 3))
        xyz = (org + (ix.astype(np.float32) + np.float32(0.5)) * np.float32(0.2)).astype(np.float32)
        xyz[:, 2] = ((ix[:, 2] % 25).astype(np.float32) + np.float32(0.5)) * np.float32(0.2)
        occ = rng.random(400) < 0.3
        acc.add_frame(xyz, occ)
        union.add_frame([(float(p[0]), float(p[1]), float(p[2]), STATE_OCCUPIED if o else STATE_FREE) for p, o in zip(xyz, occ)])
    rep = evaluate_coverage(model, truth, band, 0.0, [union.to_snapshot()], frame_offset=offset)
    assert rep["aggregate"]["denominator"] == acc.den_total
    assert acc.covered() == rep["aggregate"]["covered"] > 0


def test_coverage_accumulator_counts_a_bin_once_whatever_its_state():
    den = np.array([[0, 0, 7], [1, 0, 7]])
    acc = PG.CoverageAccumulator(den, (0.0, 0.0, 0.0))
    p = np.array([[0.1, 0.1, 1.5]], dtype=np.float32)
    acc.add_frame(p, np.array([False]))
    acc.add_frame(p, np.array([True]))
    assert acc.covered() == 1
    acc.add_frame(np.array([[0.3, 0.1, 1.5], [9.9, 9.9, 1.5]], dtype=np.float32), np.array([False, False]))
    assert acc.covered() == 2


def test_decode_grid_points_refuses_palette_drift():
    class F:
        def __init__(self, n, o):
            self.name, self.offset = n, o

    class M:
        width, height, point_step = 2, 1, 16
        fields = [F("x", 0), F("y", 4), F("z", 8), F("rgb", 12)]

    buf = np.zeros(2, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4")])
    buf["rgb"] = [0x00FF0000, 0x0000C800]
    M.data = buf.tobytes()
    xyz, occ = PG.decode_grid_points(M)
    assert occ.tolist() == [True, False]
    buf["rgb"][1] = 0x00000001
    M.data = buf.tobytes()
    with pytest.raises(ValueError, match="palette"):
        PG.decode_grid_points(M)


def _ban(**over):
    b = {"ban_classes": ["geometry", "unlabelled"], "events": [], "banned_tuples": 0, "banned_vertices": [], "banned_goals": [], "by_class": {},
         "emissions_after_ban": 0, "emissions_after_ban_by_tuple": {}, "eligible_refusals": 0, "not_banned_by_class": 0,
         "repeat_refusals_of_banned": 0, "refusals_matching_no_global_tuple": 0}
    b.update(over)
    return b


def _refusals(**over):
    r = {"accepts_of_latched_tuple": 0, "latched_tuples_distinct": 0, "braking_exact_reaccepts": 0, "near_duplicate_accepts": {},
         "ban": _ban(), "ban_all_causes": {"banned_tuples": 0, "emissions_after_ban": 0}, "guard_lines": 0, "guard_tuples_distinct": 0}
    r.update(over)
    return r


def _metrics(**over):
    if "_unobs" in over:
        over = dict(over)
        over["unobs"] = _unobs_reading(over.pop("_unobs"))
        over.pop("unobs_labels", None)
    return _metrics_base(**over)


def _metrics_base(**over):
    m = {"run": "x", "contacts": 0, "trigger2": {"hits": 0}, "path_blocked_after_liftoff": 3, "target_rejected_after_liftoff": 0,
         "target_latched_after_liftoff": 0, "longest_block_train": 1, "end_reason": "cap",
         "commit_dwell": {"median_commit_to_release_s": 2.5, "at_or_above_gmin": {"commitments": 9, "median_commit_to_release_s": 2.6}},
         "net_displacement": {"mean_m_per_min": 25.0, "by_phase": {}},
         "mode_flips": {"per_min": 1.0}, "mode_flips_w1": {"per_min": 1.0, "trivial_episodes": 0, "removed": 0},
         "refusals_w2": {"count": 3, "plain": 3, "post_hold": 0, "bursts": 3, "longest_burst": 1},
         "banned_vertex_classes": [], "rooms_entered": ["WEST", "NORTH", "EAST", "SOUTH"], "coverage_at": {"t+300": {"pct": 55.0}, "t+600": {"pct": 75.0}},
         "longest_stationary_not_done_s": 10.0, "arrivals": 2, "refusals": _refusals(), "route_components": [{"vertices": 3, "banned": 0}],
         "recenter_invalidations": {"on_recenter_cycle": 1, "blocked_on_recenter": 1}, "refusals_unthrottled": {"count": 3, "by_cause": {"path-blocked": 3}, "channel": 5},
         "alternation": [{"switches": 2}], "retirements": [], "time_to_first_arrival_s": 50.0,
         "cycle_time_p95_ms": 12.0, "coverage_final_pct": 91.0, "done": {"entries": 1, "passed": True},
         "never_in_window": {"by_room": {"WEST": {"never_in_window": 0, "pct_of_room": 0.0}}}, "retired_at_flagged": [],
         "graph_watch": {"crumbs": 7, "first_crumb_s": 10.0, "wait_streaks": 1, "longest_wait_cycles": 17, "flown_severed": 0,
                         "flown_severed_out_of_view": 0, "unflown_blocked": 74, "readmitted": 73, "retired_inadmissible_edge": [],
                         "chain_bridged": [[35, 34, 1, "R+1"]], "chain_broken": []},
         "global_leg_watch": {"holds": 3, "released": 2, "released_into_margin_wait": 0, "longest_released_cycles": 13,
                              "ended_otherwise": 1, "no_flyable_start": 0},
         "margin_watch": {"f4_preference_commits": 2, "f4_gain_ratio_median": 0.8, "f4_plan_gain_is_r_best": 2,
                          "f4_dwell_median_s": 2.4, "f4_releases_by_reason": {"arrived": 2}, "f4_refused": 0,
                          "waits": {"started": 1, "ended": 1, "lapsed_by_time": 0, "lapsed_by_stall": 0,
                                    "hold_into_wait_fresh": 0, "hold_into_wait_resumed": 0, "wait_into_hold": 0},
                          "lapse_vertices_refused": 0, "lapse_vertex_hits": [], "route_starts_preferred": 1,
                          "approach_margin_fallbacks": 0},
         "route_start_watch": {"selections": 6, "no_bearing_or_yaw": 0, "at_goal": 0, "pivots": 2, "reversals": 1,
                               "reversals_one_node_ranking": 1, "reversals_goal_behind": 0, "reversal_lines": [(10, "reroute", 1, 170.0, 20.0)],
                               "starts_by_cost": 2, "starts_by_cost_saved_m_median": 8.0, "starts_by_cost_turns_saved_deg_median": 150.0},
         "global_stall_watch": {"stalls": 2, "clusters": [7, 9], "max_per_cluster": 1, "on_held_node": 1,
                                "segments_demoted": 1, "segments_re_preferred": 0, "stalls_on_a_remint": 0,
                                "max_per_pocket": 1, "pockets_repeated": []},
         "global_ban_watch": {"banned_tuples": 1, "suppressed": 2, "passed_through": 1, "repeat_noops": 1,
                              "ban_blocked_clusters": [], "ring_blocked_clusters": [], "retired_ban_blocked": [],
                              "ban_blocked_bound_s": 60.0, "spells": [], "spells_over_bound": [], "spells_transient": 0,
                              "spells_by_closure": {}, "spell_contradictions": [], "spells_retire_rule": []},
         "replacement_watch": {"replaced": 1, "in_route": 1, "in_ranking": 0, "minted": 1, "reused": 0, "r_only": 0,
                               "sole_anchor": 0, "joined": 0,
                               "banned_nodes": [2], "replacement_nodes": [14], "replacements_later_banned": [],
                               "reselections_uncounted": 1, "uncounted_clusters": [241],
                               "reselections_exemption_spent": 0, "spent_clusters": []},
         "brake_watch": {"brakes": 1, "by_source": {"pop": 1, "route_start": 0, "new_head": 0},
                         "by_reason": {"refused": 1, "turn": 0, "reversal": 0},
                         "max_speed_mps": 1.85, "released": {"slowed": 1, "bound": 0, "no_velocity": 0}, "unreleased": 0,
                         "longest_s": 2.39, "total_s": 2.39, "reselections": {"route": 1, "unroutable": 0, "done": 0},
                         "reselect_uncounted": 1, "reselect_counted": 0, "brake_targets_banned": 0,
                         "backstops_after_brake": 0, "brake_lines": [10], "brake_targets_ringed": 0,
                         "stop_model": {"latency_s": 0.41, "trail_s": 0.95, "max_accel_mps2": 2.0, "turn_deg": 90.0,
                                        "turn_mps": 1.0}, "warn": []},
         "dwell_watch": {"dwells": 2, "at_selection": 1, "completed": 2, "at_bound": 0, "dissolved": 0, "unfinished": 0,
                         "remints_ridden": 1, "pose_held": 0, "longest_s": 3.2, "total_s": 5.4, "min_facing_s": 2.0,
                         "bound_facing_s": [], "max_dwells_one_cluster": 1, "viewpoint_goals": 1,
                         "viewpoint_min_seen": [12, 16], "dwell_lines": [40, 90], "warn": []},
         "ledger_watch": {"arrivals": 2, "regions": [{"anchor": [1.0, 2.0, 2.1], "arrivals": 1, "clusters": [7]},
                                                     {"anchor": [9.0, 2.0, 2.1], "arrivals": 1, "clusters": [9]}],
                          "max_arrivals_one_region": 1, "regions_two_plus": 0, "retired": [], "retired_never_arrived": [],
                          "stalls": 0, "max_stalls_one_region": 0, "stall_backstops": [], "stall_retired": [], "warn": []},
         "gridpath_watch": {"selections": 2, "by_goal": {"approach": 0, "fallback": 2, "viewpoint": 0}, "from_route_end": 0,
                            "by_waypoints": {"2": 2}, "r_tier": 0, "longest_m": 13.1, "holds": {"leg": 1, "speed": 1},
                            "max_hold_speed_mps": 1.49, "released": 1, "waypoint_brakes": 0, "waypoint_bans": 0,
                            "budget_deferrals": 1, "max_deferred": 3, "gridpath_lines": [20, 40], "warn": []},
         "unobs_trail": {"lines": {"observable": 6, "observable_through_front": 0, "doubt": 2, "deferred": 0},
                         "doubt_by_reason": {"a member outside the window": 2}, "done_entries": 1,
                         "last_done": {"line": 90, "t": 600.0, "live": 0, "retired": 0, "note": None}, "orphan_notes": 0,
                         "retired_at_done": [], "by_cluster": {}, "reading": "none", "done_deferrals": [],
                         "done_deferred_lines": 0},
         "reselect_watch": {"backstops": [], "by_leave_cause": {}, "refunds": 2, "refunds_by_cause": {"brake": 1, "ring/ban": 1},
                            "refunds_per_lineage": [{"lineage": [7], "refunds": 2}], "count_mismatches": [], "warn": []},
         "skin_v_watch": {"marks": [], "clears": []}}
    m.update(over)
    return m


def _status(rows, gate):
    return next(r.status for r in rows if r.gate == gate)


UNOBS_FLAGGED = [
    {"bbox_lo": [5.7, 11.5, 1.1], "bbox_hi": [5.7, 12.3, 3.5], "class": "BLOCKING", "max_cells": 65, "name": "(5.7,11.9)"},
    {"bbox_lo": [-17.9, -5.5, 1.1], "bbox_hi": [-17.9, -5.5, 3.5], "class": "EXEMPT-PATH RISK", "max_cells": 13, "name": "(-17.9,-5.5)"},
    {"bbox_lo": [-17.9, -6.7, 1.1], "bbox_hi": [-17.9, -6.7, 3.5], "class": "EXEMPT-PATH RISK", "max_cells": 13, "name": "(-17.9,-6.7)"},
]
UNOBS_PARTITIONS = [(5.0, 5.2, -2.0, 18.197), (-5.2, -5.0, -18.197, 2.0), (-18.197, 2.0, 5.0, 5.2), (-2.0, 18.197, -5.2, -5.0)]
H1BPP_R2_OFFSET = (-2.63, -0.27, -0.01)


def unobs_label(cid, cells, centroid, lo, hi, faces=70, how="(69492 poses, 1578175 rays)"):
    return (f"UNOBS: cluster {cid} is unobservable residue — {cells} cells, centroid ({centroid[0]:.2f}, {centroid[1]:.2f}, "
            f"{centroid[2]:.2f}), box ({lo[0]:.2f}, {lo[1]:.2f}, {lo[2]:.2f})..({hi[0]:.2f}, {hi[1]:.2f}, {hi[2]:.2f}): no flyable "
            f"pose (in band, shell-clear, reachable) within 8.0 m images any of its {faces} UNKNOWN faces at >= 10 deg {how} — "
            "removed from the live set: never retired, never routed to")


UNOBS_SLOT = (14, 65, (8.31, 12.10, 2.30), (8.30, 11.70, 1.10), (8.50, 12.50, 3.50))


def _unobs_reading(where):
    if where == "outside":
        r = PG.unobs_labels(view([node(T0 + 10, "t"), aether(unobs_label(*U3T_WALL, faces=26))]))
        lab = r["labels"][0]
        a = PG.artefact_reading(PG.label_component(lab, _u3t_wall_map(), PG.DEMO_BANDS), H1BPP_R2_OFFSET, _seed42_solids())
        return PG.unobs_reading(r, H1BPP_R2_OFFSET, UNOBS_FLAGGED, UNOBS_PARTITIONS, artefacts={lab["line"]: a})
    cid, cells, c, lo, hi = UNOBS_SLOT
    lines = [node(T0 + 10, "t"), aether(unobs_label(cid, cells, c, lo, hi))]
    return PG.unobs_reading(PG.unobs_labels(view(lines)), H1BPP_R2_OFFSET, UNOBS_FLAGGED, UNOBS_PARTITIONS)


def test_gate_rows_pass_a_healthy_flight():
    assert all(r.status in ("PASS", "INFO") for r in PG.h1_rows(_metrics()))
    assert all(r.status in ("PASS", "INFO", "NA") for r in PG.h1b_rows(_metrics()))
    assert all(r.status in ("PASS", "INFO") for r in PG.h2_rows(_metrics()))


_H1_FAILS = [
    ("D contacts", {"contacts": 1}, {"contacts": 0}),
    ("'path blocked' + 'target rejected' after liftoff", {"path_blocked_after_liftoff": 6, "target_rejected_after_liftoff": 5},
     {"path_blocked_after_liftoff": 5, "target_rejected_after_liftoff": 5}),
    ("no 'settled' end", {"end_reason": "settled"}, {"end_reason": "done"}),
    ("commit-to-release dwell median", {"commit_dwell": {"median_commit_to_release_s": 1.99}}, {"commit_dwell": {"median_commit_to_release_s": 2.0}}),
    ("net displacement (60 s bins, mean)", {"net_displacement": {"mean_m_per_min": 19.9}}, {"net_displacement": {"mean_m_per_min": 20.0}}),
    ("mode flips per minute", {"mode_flips": {"per_min": 4.01}}, {"mode_flips": {"per_min": 4.0}}),
    ("rooms entered", {"rooms_entered": ["WEST"]}, {"rooms_entered": ["WEST", "EAST"]}),
    ("coverage at t+300", {"coverage_at": {"t+300": {"pct": 49.9}}}, {"coverage_at": {"t+300": {"pct": 50.0}}}),
]
_H1B_FAILS = [
    ("0 contacts", {"contacts": 1}, {"contacts": 0}),
    ("0 in-flight trigger-2 hits", {"trigger2": {"hits": 1}}, {"trigger2": {"hits": 0}}),
    ("no 'settled' end", {"end_reason": "settled"}, {"end_reason": "cap"}),
    ("no stationary interval > 60 s outside DONE", {"longest_stationary_not_done_s": 60.1}, {"longest_stationary_not_done_s": 60.0}),
    (">= 1 'GLOBAL: arrived'", {"arrivals": 0}, {"arrivals": 1}),
    ("0 emissions of a banned tuple after its ban", {"refusals": _refusals(ban=_ban(emissions_after_ban=1))}, {"refusals": _refusals(ban=_ban(emissions_after_ban=0))}),
    ("0 accepts of a latched tuple", {"refusals": _refusals(accepts_of_latched_tuple=1)}, {"refusals": _refusals(accepts_of_latched_tuple=0)}),
    ("RC4 signature: blocked-segment 'route invalidated' on a recenter cycle (R1)",
     {"recenter_invalidations": {"on_recenter_cycle": 4, "blocked_on_recenter": 4}},
     {"recenter_invalidations": {"on_recenter_cycle": 4, "blocked_on_recenter": 3}}),
    ("no cluster pair alternating >= 3 times", {"alternation": [{"switches": 3}]}, {"alternation": [{"switches": 2}]}),
    (PG.W2_ROW, {"refusals_w2": {"count": 30, "plain": 11, "post_hold": 19, "bursts": 9, "longest_burst": 6}},
     {"refusals_w2": {"count": 30, "plain": 10, "post_hold": 20, "bursts": 9, "longest_burst": 6}}),
    (PG.W1_ROW, {"mode_flips_w1": {"per_min": 4.01, "trivial_episodes": 0, "removed": 0}},
     {"mode_flips_w1": {"per_min": 4.0, "trivial_episodes": 0, "removed": 0}}),
    ("median commit-to-release dwell, commitments made at >= G_min (R2)",
     {"commit_dwell": {"median_commit_to_release_s": 0.4, "at_or_above_gmin": {"median_commit_to_release_s": 1.99}}},
     {"commit_dwell": {"median_commit_to_release_s": 0.4, "at_or_above_gmin": {"median_commit_to_release_s": 2.0}}}),
    (PG.BB_GATE_ROW,
     {"global_ban_watch": dict(_metrics()["global_ban_watch"], ban_blocked_clusters=[12], spells=[[12, 40.0, 60.01, "open"]],
                               spells_over_bound=[[12, 40.0, 60.01, "open"]], spells_by_closure={"open": 1})},
     {"global_ban_watch": dict(_metrics()["global_ban_watch"], ban_blocked_clusters=[12], spells=[[12, 40.0, 60.0, "scored"]],
                               spells_transient=1, spells_by_closure={"scored": 1})}),
]
_H2_FAILS = [
    ("D: 0 contacts and 0 trigger-2 hits", {"trigger2": {"hits": 1}}, {"trigger2": {"hits": 0}}),
    ("C: 4/4 rooms", {"rooms_entered": ["WEST", "NORTH", "EAST"]}, {"rooms_entered": ["WEST", "NORTH", "EAST", "SOUTH"]}),
    ("B: coverage at t+600", {"coverage_at": {"t+300": {"pct": 55.0}, "t+600": {"pct": 69.9}}}, {"coverage_at": {"t+300": {"pct": 55.0}, "t+600": {"pct": 70.0}}}),
    ("B: final coverage", {"coverage_final_pct": 89.9}, {"coverage_final_pct": 90.0}),
    ("A: stops on its own (DONE held >= 60 s)", {"done": {"entries": 1, "passed": False}}, {"done": {"entries": 1, "passed": True}}),
    (PG.UNOBS_GATE_ROW, {"unobs": None, "unobs_labels": None, "_unobs": "outside"}, {"unobs": None, "unobs_labels": None, "_unobs": "inside"}),
]


@pytest.mark.parametrize("rows,gate,bad,edge", [(PG.h1_rows,) + c for c in _H1_FAILS] + [(PG.h1b_rows,) + c for c in _H1B_FAILS]
                         + [(PG.h2_rows,) + c for c in _H2_FAILS])
def test_every_gate_row_fails_past_its_threshold_and_passes_at_it(rows, gate, bad, edge):
    assert _status(rows(_metrics(**bad)), gate) == "FAIL"
    assert _status(rows(_metrics(**edge)), gate) == "PASS"


def test_every_h1b_and_h2_gate_row_has_a_fail_case():
    for rows, fails in ((PG.h1b_rows, _H1B_FAILS), (PG.h2_rows, _H2_FAILS), (PG.h1_rows, _H1_FAILS)):
        gated = {r.gate for r in rows(_metrics()) if r.status in ("PASS", "FAIL")}
        gated.discard("trigger-2 in flight")
        assert gated == {g for g, _, _ in fails}


def test_report_and_branch_rows_flag_without_failing():
    assert _status(PG.h1_rows(_metrics(trigger2={"hits": 2})), "trigger-2 in flight") == "CLASSIFY"
    assert _status(PG.h1_rows(_metrics(coverage_at=None)), "coverage at t+300") == "NA"
    gap = _metrics(never_in_window={"by_room": {"EAST": {"never_in_window": 900, "pct_of_room": 1.0}}})
    assert _status(PG.h2_rows(gap), "never-in-any-window denominator per room") == "WARN"
    assert _status(PG.h2_rows(_metrics(retired_at_flagged=[{"cluster": 9, "reason": "shell-blocked", "region": "slot"}])),
                   "retired at a desk-check-flagged region") == "WARN"
    assert _status(PG.h2_rows(_metrics(retired_at_flagged=None)), "retired at a desk-check-flagged region") == "NA"
    assert _status(PG.h1b_rows(_metrics(route_components=None)), "banned vertices per route-graph component") == "NA"
    cut = _metrics(graph_watch=dict(_metrics()["graph_watch"], retired_inadmissible_edge=[12]))
    assert _status(PG.h1b_rows(cut), "retirements diagnosed 'inadmissible-edge'") == "WARN"
    assert _status(PG.h1b_rows(_metrics()), "retirements diagnosed 'inadmissible-edge'") == "INFO"
    assert _status(PG.h1b_rows(_metrics(graph_watch=None)), "retirements diagnosed 'inadmissible-edge'") == "NA"
    legs = "GLOBAL holds / released / longest released (cycles) / no flyable route start (S3-2)"
    assert _status(PG.h1b_rows(_metrics()), legs) == "INFO"
    assert _status(PG.h1b_rows(_metrics(global_leg_watch=None)), legs) == "NA"
    gm = "GMARGIN: F4 R+1 preference commits / pop margin waits / R+1 route starts + approach fallbacks"
    assert _status(PG.h1b_rows(_metrics()), gm) == "INFO"
    assert _status(PG.h1b_rows(_metrics(margin_watch=None)), gm) == "NA"
    node2 = dict(_metrics()["margin_watch"], lapse_vertices_refused=1)
    assert _status(PG.h1b_rows(_metrics(margin_watch=node2)), gm) == "WARN"
    rs = PG.RS_ROW
    assert rs.startswith("RSTART: route selections pivoting >= 60 / reversing >= 120 deg off the vehicle yaw")
    assert _status(PG.h1b_rows(_metrics()), rs) == "INFO"
    assert _status(PG.h1b_rows(_metrics(route_start_watch=None)), rs) == "NA"
    stalls = "GLOBAL stalls / clusters skipped / on a held node (S3-6)"
    assert _status(PG.h1b_rows(_metrics()), stalls) == "INFO"
    assert _status(PG.h1b_rows(_metrics(global_stall_watch=None)), stalls) == "NA"
    looped = dict(_metrics()["global_stall_watch"], max_per_pocket=3)
    assert _status(PG.h1b_rows(_metrics(global_stall_watch=looped)), stalls) == "WARN"
    twice = dict(_metrics()["global_stall_watch"], max_per_pocket=2)
    assert _status(PG.h1b_rows(_metrics(global_stall_watch=twice)), stalls) == "INFO"
    gb = PG.GB_ROW
    assert gb.startswith("GREF-b: banned nodes replaced (in the route / in the ranking; minted / reused; sole anchors / "
                         "drone-goal joins)")
    assert _status(PG.h1b_rows(_metrics()), gb) == "INFO"
    assert _status(PG.h1b_rows(_metrics(replacement_watch=None)), gb) == "NA"
    recur = dict(_metrics()["replacement_watch"], replacements_later_banned=[14])
    assert _status(PG.h1b_rows(_metrics(replacement_watch=recur)), gb) == "WARN"
    bans = "GLOBAL bans / 10 s rings / passed through / repeat no-ops / ring-blocked / retired ban-blocked (S3-3)"
    assert _status(PG.h1b_rows(_metrics()), bans) == "INFO"
    assert _status(PG.h1b_rows(_metrics(global_ban_watch=None)), bans) == "NA"
    assert _status(PG.h1b_rows(_metrics(global_ban_watch=None)), PG.BB_GATE_ROW) == "NA"


def test_graph_watch_reads_the_s31_tokens_after_liftoff():
    lines = [node(T0 + 1, "t"),
             aether("graph crumb minted: node 1 at (1.00, 2.00, 2.00) joined to node 0 (flown path at (1.50, 2.00, 2.00))"),
             aether(CB_BRIDGED_1[len("[AETHER] "):]),
             node(T0 + 10, "t"),
             aether("graph attachment waiting: node 0 is not visible from the flown path at (0.07, 0.29, 1.03) and no crumb is mintable — retried every cycle"),
             node(T0 + 11, "t"),
             aether("graph attachment resumed after 17 waiting cycles (attached to node 0)"),
             aether("graph crumb minted: node 2 at (1.00, 2.00, 2.00) joined to node 1 (flown path at (1.50, 2.00, 2.00))"),
             aether("graph edge blocked: 2-4 (unflown edge: the corridor rule blocks it on this grid)"),
             aether("graph edge re-admitted: 2-4 (unflown edge: the corridor rule clears it)"),
             aether("graph edge blocked: 2-5 (unflown edge: the corridor rule blocks it on this grid)"),
             aether("graph edge severed: 1-2 (flown edge: evidenced OCCUPIED on 10 consecutive grids)"),
             aether("graph edge severed: 3-6 (flown edge: evidenced OCCUPIED on 10 consecutive grids) — out of view: "
                    "blocked only through world memory beyond the window"),
             aether("graph attachment waiting: node 2 is not visible from the flown path at (0.07, 0.29, 1.03) and no crumb is mintable — retried every cycle"),
             aether("graph attachment resumed after 4 waiting cycles (attached to node 3)"),
             aether(CB_BRIDGED_2[len("[AETHER] "):]),
             aether(CB_BROKEN[len("[AETHER] "):]),
             aether("cluster retired: inadmissible-edge 10 consecutive ranks at (1.00, 2.00, 2.30) — cluster 9 leaves GLOBAL ranking"),
             aether("cluster retired: shell-blocked 10 consecutive ranks at (1.00, 2.00, 2.30) — cluster 8 leaves GLOBAL ranking")]
    v = view(lines)
    retired = PG.retirements(v, T0 + 5)
    assert [(r["cluster"], r["reason"]) for r in retired] == [(9, "inadmissible-edge"), (8, "shell-blocked")]
    gw = PG.graph_watch(v, T0 + 5, retired)
    assert gw == {"crumbs": 1, "first_crumb_s": 6.0, "wait_streaks": 2, "longest_wait_cycles": 17, "flown_severed": 2,
                  "flown_severed_out_of_view": 1, "unflown_blocked": 2, "readmitted": 1, "retired_inadmissible_edge": [9],
                  "chain_bridged": [[35, 34, 2, "R only"]], "chain_broken": [[35, 34]], "sever_bridged": [],
                  "sever_unbridged": []}
    row = [r for r in PG.h1b_rows(_metrics(graph_watch=gw)) if r.gate.startswith("graph: crumbs")]
    assert len(row) == 1 and row[0].value["flown_severed_out_of_view"] == 1 and row[0].status == "INFO"
    assert (row[0].value["chain_bridged"], row[0].value["chain_broken"]) == (1, 1)
    after = PG.tokens_after(v, T0 + 5)
    assert (after["graph_crumb_minted"], after["graph_edge_blocked"], after["graph_attachment_waiting"]) == (1, 2, 2)
    assert (after["graph_chain_bridged"], after["graph_chain_broken"]) == (1, 1), "the pre-liftoff bridge not counted"


CB_BRIDGED_1 = ("[AETHER] graph chain bridged: node 35 at (5.08, -14.34, 1.61) was minted out of sight of the flown path's "
                "attachment node 34 at (3.54, -9.43, 1.67) — joined to it through 1 planner-placed node 36 at (4.10, -9.50, "
                "1.70) (5.50 m, legs clear R+1)")
CB_BRIDGED_2 = ("[AETHER] graph chain bridged: node 35 at (5.08, -14.34, 1.61) was minted out of sight of the flown path's "
                "attachment node 34 at (3.54, -9.43, 1.67) — joined to it through 2 planner-placed nodes 36 at (4.10, -9.50, "
                "1.70) → 37 at (4.90, -12.10, 1.70) (6.25 m, legs clear R only)")
CB_BROKEN = ("[AETHER] graph chain broken: node 35 at (5.08, -14.34, 1.61) was minted out of sight of the flown path's "
             "attachment node 34 at (3.54, -9.43, 1.67) — no bridge on this grid (observed FREE, corridor-clear, in band, "
             "within 12 m, at most 3 legs, each clear both ways through observed FREE): the flown chain is split here")
SB_BRIDGED = ("[AETHER] graph edge bridged: 13-14 (severed flown edge) — joined through 2 planner-placed nodes 19 at "
              "(-9.90, 6.10, 2.30) → 20 at (-9.70, 8.50, 2.30) (5.12 m, legs clear R+1)")
SB_UNBRIDGED = ("[AETHER] graph edge unbridged: 14-15 (severed flown edge) — no bridge on this grid (observed FREE, "
                "corridor-clear, in band, within 12 m, at most 3 legs, each clear both ways through observed FREE): the "
                "graph splits here unless another path joins its ends")


def test_chain_bridge_lines_parse_and_the_h2_row_warns_on_a_broken_gap():
    m = PG.CHAIN_BRIDGED_RE.search(CB_BRIDGED_1)
    assert (m.group(1), m.group(5), m.group(9), m.group(10), m.group(11), m.group(12)) == \
        ("35", "34", "1", "36 at (4.10, -9.50, 1.70)", "5.50", "R+1")
    m = PG.CHAIN_BRIDGED_RE.search(CB_BRIDGED_2)
    assert (m.group(9), m.group(10), m.group(12)) == ("2", "36 at (4.10, -9.50, 1.70) → 37 at (4.90, -12.10, 1.70)", "R only")
    m = PG.CHAIN_BROKEN_RE.search(CB_BROKEN)
    assert (m.group(1), m.group(5)) == ("35", "34")
    assert PG.CHAIN_BROKEN_RE.search(CB_BRIDGED_1) is None and PG.CHAIN_BRIDGED_RE.search(CB_BROKEN) is None
    gw = PG.graph_watch(view([node(T0 + 1, "t"), aether(CB_BRIDGED_1[len("[AETHER] "):]),
                              aether(CB_BROKEN[len("[AETHER] "):])]), T0, [])
    assert (gw["chain_bridged"], gw["chain_broken"]) == ([[35, 34, 1, "R+1"]], [[35, 34]])
    rows = PG.h2_rows(_metrics(graph_watch=gw))
    assert _status(rows, PG.CB_ROW) == "WARN"
    assert next(r.value for r in rows if r.gate == PG.CB_ROW) == {"bridged": [[35, 34, 1, "R+1"]], "broken": [[35, 34]],
                                                                 "sever_bridged": [], "sever_unbridged": []}
    gw = PG.graph_watch(view([node(T0 + 1, "t"), aether(SB_BRIDGED[len("[AETHER] "):])]), T0, [])
    assert (gw["sever_bridged"], gw["sever_unbridged"], gw["flown_severed"]) == ([[13, 14, 2, "R+1"]], [], 0)
    assert _status(PG.h2_rows(_metrics(graph_watch=gw)), PG.CB_ROW) == "INFO"
    gw = PG.graph_watch(view([node(T0 + 1, "t"), aether(SB_UNBRIDGED[len("[AETHER] "):])]), T0, [])
    assert (gw["sever_bridged"], gw["sever_unbridged"]) == ([], [[14, 15]])
    assert _status(PG.h2_rows(_metrics(graph_watch=gw)), PG.CB_ROW) == "WARN"
    assert _status(PG.h2_rows(_metrics()), PG.CB_ROW) == "INFO"
    assert _status(PG.h2_rows(_metrics(graph_watch=None)), PG.CB_ROW) == "NA"


def test_global_leg_watch_reads_the_s32_tokens_after_liftoff():
    held = ("GLOBAL: holding node {n} at (-2.70, 3.89, 2.37) — the drone's leg to the next waypoint "
            "(-5.48, -1.60, 2.69) is corridor-blocked at cell (-14, 7, 9); the node stays the emission "
            "(not counted) until that leg clears")
    released = "GLOBAL: hold on node {n} released after {k} cycles — popped over a corridor-clear leg to the next waypoint"
    into_wait = ("GLOBAL: hold on node {n} released after {k} cycles — the leg to the next waypoint clears the "
                 "pilot's rule; a margin wait for R+1 follows")
    no_start = ("route start: none flyable — none of the 8 nearest graph nodes has a corridor-clear leg from "
                "the drone at (0.07, 0.29, 1.03); ranking reads Unroutable, no cluster skip counted")
    lines = [node(T0 + 1, "t"),
             aether(held.format(n=2)),
             aether(released.format(n=2, k=40)),
             aether(no_start),
             node(T0 + 10, "t"),
             aether(held.format(n=2)),
             aether(released.format(n=2, k=13)),
             aether(held.format(n=4)),
             aether(released.format(n=4, k=6)),
             aether(held.format(n=8)),
             aether(into_wait.format(n=8, k=99)),
             aether(held.format(n=9)),
             aether(no_start),
             aether(no_start)]
    v = view(lines)
    lw = PG.global_leg_watch(v, T0 + 5)
    assert lw == {"holds": 4, "released": 2, "released_into_margin_wait": 1, "longest_released_cycles": 13,
                  "ended_otherwise": 1, "no_flyable_start": 2}
    after = PG.tokens_after(v, T0 + 5)
    assert (after["global_node_held"], after["global_hold_released"], after["global_hold_into_margin_wait"],
            after["route_start_unflyable"]) == (4, 2, 1, 2)
    assert PG.global_leg_watch(view([node(T0, "t")]), T0) == {"holds": 0, "released": 0, "released_into_margin_wait": 0,
                                                              "longest_released_cycles": None, "ended_otherwise": 0,
                                                              "no_flyable_start": 0}


GM_PREF = ("LOCAL: R+1 preference — committing to ({t}) gain={g} over the R-feasible best ({b}) gain={bg} (its leg "
           "clears the pilot's rule but not the R+1 margin: cell (40, 23, 5))")
GM_WAIT = ("GLOBAL: margin wait on node {n} at (1.00, 2.00, 3.00) — the drone's leg to the next waypoint (4.00, 5.00, "
           "6.00) clears the pilot's rule but not the R+1 margin (cell (7, 8, 9)); the node stays the emission (not "
           "counted) until that leg clears R+1, at most 3.0 s")
GM_ENDED = "GLOBAL: margin wait on node {n} ended after 7 cycles (1.25 s) — popped over a leg clear at the R+1 margin"
GM_LAPSED = ("GLOBAL: margin wait on node {n} lapsed after 7 cycles (3.00 s) — popped over a leg clear at the pilot's "
             "rule (R) only to the next waypoint ({v})")
GM_LAPSED_STALL = ("GLOBAL: margin wait on node {n} lapsed after 7 cycles (2.10 s; S3-6's no-progress window: the drone "
                   "stopped closing on the node) — popped over a leg clear at the pilot's rule (R) only to the next "
                   "waypoint ({v})")
GM_INTO_FRESH = ("GLOBAL: hold on node {n} released after 12 cycles — the leg to the next waypoint clears the pilot's "
                 "rule; a margin wait for R+1 follows")
GM_INTO_RESUMED = ("GLOBAL: hold on node {n} released after 12 cycles — the leg to the next waypoint clears the pilot's "
                   "rule; the margin wait for R+1 resumes (1.50 s of 3.0 s used)")
GM_HOLD = ("GLOBAL: holding node {n} at (1.00, 2.00, 3.00) — the drone's leg to the next waypoint (4.00, 5.00, 6.00) is "
           "corridor-blocked at cell (7, 8, 9); the node stays the emission (not counted) until that leg clears")
GM_HOLD_KEEPS = GM_HOLD + "; the margin wait on this node keeps its clock (0.50 s of 3.0 s used)"
GM_HOLD_LAPSED = GM_HOLD + "; the margin wait on this node already lapsed (S3-6's no-progress window) — the hold's next stall is S3-6's"
GM_START = ("GLOBAL: route start node 4 preferred over the nearer node 2 — the drone's leg to it clears the R+1 margin, "
            "to node 2 only the pilot's rule (R)")
GM_APPROACH = ("GLOBAL: cluster 95 approach clears only the pilot's rule (R), not the R+1 margin — routing to the R+1-clear "
               "fallback (1.00, 2.00, 2.30), 0.40 m from the approach")
GM_APPROACH_P4 = ("GLOBAL: cluster 95 approach unflyable under the corridor rule — routing to the shell-clear fallback "
                  "(1.00, 2.00, 2.30), 0.60 m from the approach")
RS_START = ("GLOBAL: route start by total cost — node 5 at 15.19 m (15.12 m of flight, turns 2 deg) over the ranking's start "
            "node 6 at 31.93 m (18.25 m of flight, turns 392 deg, 2 hops); the drone's leg to it clears the R+1 margin")
RS_START_R = ("GLOBAL: route start by total cost — node 2 at 4.00 m (4.00 m of flight, turns 0 deg) over the ranking's start node 1 "
              "at 15.28 m (9.00 m of flight, turns 180 deg, 4 hops); the drone's leg to it clears only the pilot's rule (R) — no "
              "candidate clears the R+1 margin")
RS_REROUTE = ("GLOBAL: route invalidated — re-routed to cluster {c} ({h} hops, approach ({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f})); "
              "cause: target cluster 3 dissolved")
RS_L2G = "LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster {c} ({h} hops, approach ({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f}))"
FAR = (9.0, 9.0, 2.0)


def shim(t, yaw_deg, pos=(0.0, 0.0, 1.0)):
    h = math.radians(yaw_deg) / 2.0
    return (f"[python3-4] [INFO] [{_stamp(t)}] [px4_odom_shim_drone_1]: odom #50: pos=({pos[0]:.2f},{pos[1]:.2f},{pos[2]:.2f}) "
            f"quat=(0.0000,0.0000,{math.sin(h):.4f},{math.cos(h):.4f})")


def test_rstart_route_start_watch_reads_the_turn_off_the_vehicle_yaw_and_the_ranked_hops():
    lines = [node(T0 + 1, "t"), shim(T0 + 1, 0.0),
             plan("Global", (0, 0, 1), (5.00, 0.00, 1.00), gain=0),
             aether(RS_REROUTE.format(c=1, h=2, g=FAR)),
             plan("Global", (1, 0, 1), (-1.00, 0.00, 1.00), gain=0),
             node(T0 + 10, "t"),
             plan("Global", (0, 0, 1), (5.00, 0.00, 1.00), gain=0),
             aether(RS_REROUTE.format(c=2, h=2, g=FAR)),
             plan("Global", (1, 0, 1), (-1.00, 0.00, 1.00), gain=0),
             plan("Local", (0, 0, 1), (0.00, 5.00, 1.00), gain=10, streak=2),
             aether(RS_L2G.format(c=3, h=1, g=FAR)),
             plan("Global", (0, 1, 1), (0.00, -2.00, 1.00), gain=10, streak=3),
             shim(T0 + 10, 90.0),
             aether(RS_START),
             aether(RS_REROUTE.format(c=4, h=1, g=(0.0, -9.0, 1.0))),
             plan("Global", (0, 0, 1), (0.00, -6.00, 1.00), gain=0),
             shim(T0 + 10, 0.0),
             aether(RS_START_R),
             aether(RS_REROUTE.format(c=5, h=1, g=FAR)),
             plan("Global", (6, 6, 1), (6.10, 6.10, 1.00), gain=0),
             shim(T0 + 10, 180.0),
             aether(RS_REROUTE.format(c=6, h=1, g=(-4.0, 4.0, 1.0))),
             plan("Global", (0, 0, 1), (5.00, 0.00, 1.00), gain=0),
             shim(T0 + 10, 0.0),
             aether(RS_L2G.format(c=7, h=1, g=(9.0, 9.2, 2.0))),
             plan("Global", (9, 9, 2), (5.00, 9.00, 2.00), gain=0),
             aether(RS_REROUTE.format(c=8, h=2, g=(-8.0, 0.5, 1.0))),
             plan("Global", (0, 0, 1), (-3.00, 0.00, 1.00), gain=0)]
    v = view(lines)
    rs = PG.route_start_watch(v, T0 + 5)
    got = rs.pop("reversal_lines")
    assert [(x[0], x[2], x[3]) for x in got] == [(10, 2, 180.0), (17, 2, 180.0), (24, 1, 180.0), (29, 2, 180.0)], got
    assert [x[4] for x in got] == [48.4, 180.0, 45.0, 176.4], "the goal's turn off the yaw"
    assert rs == {"selections": 7, "braked": 0, "no_bearing_or_yaw": 1, "at_goal": 1, "pivots": 5, "reversals": 4,
                  "reversals_one_node_ranking": 1, "reversals_goal_behind": 2, "starts_by_cost": 2,
                  "starts_by_cost_saved_m_median": 14.01, "starts_by_cost_turns_saved_deg_median": 285.0}
    assert PG.tokens_after(v, T0 + 5)["route_start_by_cost"] == 2
    m = PG.RSTART_RE.search(v.lines[[i for i, ln in enumerate(v.lines) if "route start by total cost" in ln][0]])
    assert (m.group(1), m.group(5), m.group(9)) == ("5", "6", "2")


def test_gmargin_margin_watch_attributes_the_tiers_tokens_after_liftoff():
    a, b = "2.10, 7.10, 1.10", "8.10, 4.10, 1.10"
    a2 = "3.10, 6.10, 1.10"
    lines = [node(T0 + 1, "t"),
             aether(GM_PREF.format(t=a, g=120, b=b, bg=300)),
             aether(GM_WAIT.format(n=1)),
             node(T0 + 10, "t"),
             aether(GM_PREF.format(t=a, g=120, b=b, bg=300)),
             plan("Local", (0, 0, 1), (2.10, 7.10, 1.10), gain=300, committed=0.0),
             node(T0 + 11, "t"),
             plan("Local", (0, 0, 1), (2.10, 7.10, 1.10), gain=300, committed=1.0),
             pilot(T0 + 11.5, "target refusal published: ENU=(2.10,7.10,1.10) cause=path-blocked class=transient"),
             aether("LOCAL: commit released (pilot refused) target=(2.10, 7.10, 1.10) after 1.50 s at 3.00 m — ring-suppressed 10 s"),
             node(T0 + 12, "t"),
             plan("Local", (0, 0, 1), (5.00, 5.00, 1.10), gain=40),
             aether(GM_PREF.format(t=a2, g=200, b=b, bg=250)),
             plan("Local", (0, 0, 1), (3.10, 6.10, 1.10), gain=250, committed=0.0),
             node(T0 + 15, "t"),
             aether("LOCAL: commit released (arrived) target=(3.10, 6.10, 1.10) after 3.00 s at 0.20 m"),
             plan("Local", (3.1, 6.1, 1.1), (3.10, 6.10, 1.10), gain=30),
             node(T0 + 20, "t"),
             aether(GM_WAIT.format(n=4)),
             plan("Global", (0, 0, 1), (1.00, 2.00, 3.00), gain=0),
             aether(GM_HOLD_KEEPS.format(n=4)),
             aether(GM_INTO_RESUMED.format(n=4)),
             aether(GM_HOLD_LAPSED.format(n=4)),
             aether(GM_LAPSED_STALL.format(n=4, v="5.91, 5.01, 2.21")),
             plan("Global", (0, 0, 1), (5.91, 5.01, 2.21), gain=0),
             node(T0 + 25, "t"),
             plan("Global", (0, 0, 1), (5.91, 5.01, 2.21), gain=0),
             pilot_warn(T0 + 25.1, "held target invalidated: ENU=(5.91,5.01,2.21) blocking OCCUPIED cell=(20, 25, 7). "
                                   "Hover-holding at current pose."),
             pilot(T0 + 25.101, "target refusal published: ENU=(5.91,5.01,2.21) cause=held-target-invalidated class=final"),
             node(T0 + 27, "t"),
             plan("Global", (0, 0, 1), (7.00, 7.00, 2.00), gain=0),
             aether(GM_WAIT.format(n=6)),
             aether(GM_INTO_FRESH.format(n=6)),
             aether(GM_ENDED.format(n=6)),
             aether(GM_LAPSED.format(n=7, v="1.00, 1.00, 2.00")),
             plan("Global", (0, 0, 1), (1.00, 1.00, 2.00), gain=0),
             node(T0 + 30, "t"),
             plan("Global", (0, 0, 1), (8.00, 8.00, 2.00), gain=0),
             pilot(T0 + 30 + PG.LAPSE_DRAIN_S + 0.5, "target refusal published: ENU=(1.00,1.00,2.00) cause=path-blocked class=transient"),
             aether(GM_START),
             aether(GM_APPROACH),
             aether(GM_APPROACH_P4)]
    v = view(lines)
    comms = PG.commitments(v)
    mw = PG.margin_watch(v, T0 + 5, comms)
    assert mw == {
        "f4_preference_commits": 2, "f4_gain_ratio_median": 0.6, "f4_plan_gain_is_r_best": 2,
        "f4_dwell_median_s": 2.5, "f4_releases_by_reason": {"arrived": 1, "pilot refused": 1}, "f4_refused": 1,
        "waits": {"started": 2, "ended": 1, "lapsed_by_time": 1, "lapsed_by_stall": 1, "hold_into_wait_fresh": 1,
                  "hold_into_wait_resumed": 1, "wait_into_hold": 2},
        "lapse_vertices_refused": 1,
        "lapse_vertex_hits": [{"line": mw["lapse_vertex_hits"][0]["line"], "node": 4, "vertex": [5.91, 5.01, 2.21],
                               "refusals": 1, "invalidations": 1, "by_stall": True}],
        "route_starts_preferred": 1, "approach_margin_fallbacks": 1}
    assert v.lines[mw["lapse_vertex_hits"][0]["line"] - 1].endswith(GM_LAPSED_STALL.format(n=4, v="5.91, 5.01, 2.21"))
    after = PG.tokens_after(v, T0 + 5)
    assert (after["local_margin_preference"], after["global_margin_wait"], after["global_margin_wait_ended"],
            after["global_margin_wait_lapsed"], after["global_hold_into_margin_wait"], after["global_hold_released"],
            after["route_start_margin_preferred"], after["approach_margin_fallback"]) == (2, 2, 1, 2, 2, 0, 1, 1)
    lw = PG.global_leg_watch(v, T0 + 5)
    assert (lw["holds"], lw["released"], lw["released_into_margin_wait"], lw["ended_otherwise"]) == (2, 0, 2, 0)
    row = [r for r in PG.h1b_rows(_metrics(margin_watch=mw)) if r.gate.startswith("GMARGIN:")]
    assert len(row) == 1 and row[0].status == "WARN" and row[0].value is mw
    empty = PG.margin_watch(view([node(T0, "t")]), T0, [])
    assert empty["f4_preference_commits"] == 0 and empty["f4_gain_ratio_median"] is None
    assert empty["lapse_vertices_refused"] == 0 and sum(empty["waits"].values()) == 0


def test_global_ban_watch_reads_the_s33_tokens_after_liftoff():
    ban = ("GLOBAL emission banned: ENU=({x}, -7.27, 2.05) — the pilot refused this node 3 for good (final); "
           "never emitted again this flight, it stays a routing vertex (the planner's leg reads clear); "
           "exempt from graph spacing (a replacement mints >= 3 cells away)")
    reroute = ("GLOBAL emission banned — re-routing: ENU=({x}, -7.27, 2.05) — the route is stale because banned "
               "node 3 cannot be passed through")
    ring = ("GLOBAL emission suppressed 10 s: ENU=(8.72, -2.66, 1.29) — the pilot refused this node 2 (transient; "
            "never a ban) (first blocking cell (36, -11, 4)) — re-routing")
    passed = "GLOBAL: banned node 3 passed through — the drone's leg to the next waypoint clears; the node is never emitted"
    repeat = "GLOBAL refusal repeats a live ban: ENU=(-5.75, -7.27, 2.05) — no-op (no re-route, nothing counted)"
    blocked = ("GLOBAL: cluster {c} ban-blocked at (-3.10, -6.30, 2.30) — anchorable only through banned GLOBAL tuples; "
               "not counted toward retirement (retires after 10 ban-blocked ranks spanning 60 s)")
    retired = ("cluster retired: ban-blocked 12 consecutive ranks at (-3.10, -6.30, 2.30) — cluster {c} leaves GLOBAL "
               "ranking (bounded fate; a DONE with retired > 0 is NOT completion evidence)")
    lines = [node(T0 + 1, "t"),
             aether(ban.format(x="-9.00")),
             aether(blocked.format(c=5)),
             node(T0 + 10, "t"),
             aether(ban.format(x="-5.75")),
             aether(reroute.format(x="-5.75")),
             aether(ring),
             aether(passed),
             aether(repeat),
             aether(blocked.format(c=9)),
             aether(blocked.format(c=9)),
             aether(blocked.format(c=4)),
             aether(retired.format(c=9))]
    v = view(lines)
    bw = PG.global_ban_watch(v, T0 + 5, PG.retirements(v, T0 + 5))
    assert bw == {"banned_tuples": 1, "suppressed": 1, "passed_through": 1, "repeat_noops": 1,
                  "ban_blocked_clusters": [4, 9], "ring_blocked_clusters": [], "retired_ban_blocked": [9],
                  "ban_blocked_bound_s": 60.0,
                  "spells": [[9, 5.0, 0.0, "reopened"], [9, 5.0, 0.0, "retired"], [4, 5.0, 0.0, "open"]],
                  "spells_over_bound": [[9, 5.0, 0.0, "retired"]], "spells_transient": 1,
                  "spells_by_closure": {"reopened": 1, "retired": 1, "open": 1}, "spell_contradictions": [],
                  "spells_retire_rule": []}
    after = PG.tokens_after(v, T0 + 5)
    assert (after["emission_banned"], after["emission_suppressed"], after["banned_node_passed"],
            after["cluster_ban_blocked"], after["refusal_repeat_noop"]) == (2, 1, 1, 3, 1)
    ref = PG.refusal_accounting(v, T0 + 5)
    assert ref["guard_tuples_distinct"] == 1, "the guard cross-check reads the same distinct tuple"
    assert _status(PG.h1b_rows(_metrics(global_ban_watch=bw)), PG.BB_GATE_ROW) == "FAIL"


GB_REPLACED_ROUTE = ("GLOBAL: banned node 2 replaced by node 14 at (6.50, 5.10, 2.30) (minted, legs clear R+1, 0.60 m from it) "
                     "in the route — its pass-through leg the drone → node 1 is refused (first blocking cell (16, 25, 10))")
GB_REPLACED_RANKING = ("GLOBAL: banned node 8 replaced by node 10 at (-8.30, 14.30, 1.50) (reused, legs clear R only, 0.53 m "
                       "from it) in the ranking — its pass-through leg node 9 → node 7 is refused (first blocking cell (-51, "
                       "76, 10))")
GB_REPLACED_GOAL = ("GLOBAL: banned node 5 replaced by node 21 at (1.00, 2.00, 2.30) (minted, legs clear R+1, 0.62 m from it) "
                    "in the route — its pass-through leg node 4 → the goal is refused (first blocking cell (3, 4, 11))")
GB_UNCOUNTED = ("GLOBAL: re-selection of cluster 241 not counted toward RESELECT_CAP — a re-route forced only by bans / rings "
                "re-selected the route's own cluster (1 of 3 selections since its last arrival; 2 of 3 uncounted)")
GB_REPLACED_JOINED = ("GLOBAL: banned node 1 replaced by node 3 at (6.50, 9.70, 1.90) (minted, legs clear R+1, 0.52 m from it) "
                      "in the route — its pass-through leg the drone → the goal is refused (first blocking cell (29, 36, 10)); "
                      "joined to nodes 0, 2")
GB_SPENT = ("GLOBAL: re-selection of cluster 95 counted toward RESELECT_CAP — its 3 uncounted ban / ring re-selections / leave "
            "refunds since its last arrival are spent (2 of 3 selections since its last arrival)")
GB_SPENT_E248C18 = ("GLOBAL: re-selection of cluster 95 counted toward RESELECT_CAP — its 3 uncounted ban / ring re-selections "
                    "since its last arrival are spent (2 of 3 selections since its last arrival)")


RX_UNCOUNTED = ("GLOBAL: final-approach re-selection of cluster 1015 not counted toward RESELECT_CAP — a re-route caused only by "
                "a final-approach geometry discovery re-selected the route's own cluster (1 of 3 selections since its last "
                "arrival; 1 of 2 uncounted in its lineage)")
RX_SPENT = ("GLOBAL: final-approach re-selection of cluster 1093 counted toward RESELECT_CAP — its lineage's 2 uncounted "
            "final-approach re-selections are spent (2 of 3 selections since its last arrival)")


def test_final_approach_reselect_tokens_are_their_own():
    lines = [node(T0 + 1, "t"),
             aether(RX_UNCOUNTED),
             node(T0 + 10, "t"),
             aether(RX_UNCOUNTED),
             aether(RX_UNCOUNTED),
             aether(RX_SPENT)]
    v = view(lines)
    after = PG.tokens_after(v, T0 + 5)
    assert (after["final_approach_reselect_uncounted"], after["final_approach_reselect_spent"]) == (2, 1)
    for k in ("reselect_uncounted", "reselect_exemption_spent", "brake_reselect_uncounted", "brake_reselect_spent", "backstop"):
        assert after[k] == 0, k
    for ln in (RX_UNCOUNTED, RX_SPENT):
        for rx in (PG.RESELECT_UNCOUNTED_RE, PG.RESELECT_SPENT_RE, PG.BRAKE_RESELECT_RE):
            assert rx.search(aether(ln)) is None, (rx.pattern, ln)
    rw = PG.replacement_watch(v, T0 + 5)
    assert (rw["reselections_uncounted"], rw["reselections_exemption_spent"]) == (0, 0)


RL_BRAKE = ("GLOBAL: leave of cluster 783 refunded — a re-selection forced only by a brake before a turn selected cluster 823; "
            "its last counted selection toward RESELECT_CAP is refunded (0 of 3 selections since its last arrival; 1 of 3 "
            "uncounted)")
RL_BANS = ("GLOBAL: leave of cluster 485 refunded — a re-selection forced only by bans / rings read Unroutable; its last counted "
           "selection toward RESELECT_CAP is refunded (0 of 3 selections since its last arrival; 1 of 3 uncounted)")


def test_reselect_leave_refund_token_is_its_own():
    lines = [node(T0 + 1, "t"),
             aether(RL_BRAKE),
             node(T0 + 10, "t"),
             aether(RL_BRAKE),
             aether(RL_BANS)]
    v = view(lines)
    after = PG.tokens_after(v, T0 + 5)
    assert after["reselect_leave_refunded"] == 2
    for k in ("reselect_uncounted", "reselect_exemption_spent", "brake_reselect_uncounted", "brake_reselect_spent",
              "final_approach_reselect_uncounted", "final_approach_reselect_spent", "backstop", "route_invalidated",
              "global_reroute_unroutable", "arrived", "l2g"):
        assert after.get(k, 0) == 0, k
    m = PG.LEAVE_REFUND_RE.search(aether(RL_BRAKE))
    assert m.groups() == ("783", "a brake before a turn", "823", "0", "1")
    m = PG.LEAVE_REFUND_RE.search(aether(RL_BANS))
    assert m.groups() == ("485", "bans / rings", None, "0", "1")
    for ln in (RL_BRAKE, RL_BANS):
        for rx in (PG.RESELECT_UNCOUNTED_RE, PG.RESELECT_SPENT_RE, PG.BRAKE_RESELECT_RE, PG.RESELECT_EXEMPT_RE,
                   PG.BACKSTOP_CLUSTER_RE, PG.SELECT_L2G_RE, PG.SELECT_REROUTE_RE, PG.REROUTE_END_CAUSE_RE, PG.ROUTE_CAUSE_RE):
            assert rx.search(aether(ln)) is None, (rx.pattern, ln)
        assert PG._cluster_named(aether(ln)) is None


def test_spent_lines_read_alike_before_and_after_reselect_leave():
    for gb, ts in ((GB_SPENT, TS_RESELECT_SPENT), (GB_SPENT_E248C18, TS_RESELECT_SPENT_E248C18)):
        assert PG.RESELECT_SPENT_RE.search(aether(gb)).groups() == ("95", "3", "2", "3"), gb
        assert PG.BRAKE_RESELECT_RE.search(aether(ts)).groups() == ("263", "counted"), ts
        v = view([node(T0 + 1, "t"), node(T0 + 10, "t"), aether(gb), aether(ts)])
        rw = PG.replacement_watch(v, T0 + 5)
        assert (rw["reselections_exemption_spent"], rw["spent_clusters"], rw["reselections_uncounted"]) == (1, [95], 0)
        after = PG.tokens_after(v, T0 + 5)
        assert (after["reselect_exemption_spent"], after["brake_reselect_spent"]) == (1, 1)
        for k in ("reselect_uncounted", "brake_reselect_uncounted", "reselect_leave_refunded", "backstop"):
            assert after[k] == 0, (k, gb)
        assert PG.brake_watch(v, T0 + 5)["reselect_counted"] == 1
        for ln in (gb, ts):
            for rx in (PG.RESELECT_UNCOUNTED_RE, PG.LEAVE_REFUND_RE):
                assert rx.search(aether(ln)) is None, (rx.pattern, ln)
    assert PG.RESELECT_SPENT_RE.search(aether(TS_RESELECT_SPENT)) is None, "GREF-b's reader never reads the brake's"


def _rl_sel(c, cause=None):
    if cause is None:
        return aether(f"LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster {c} (2 hops, approach (1.00, 2.00, 2.10))")
    return aether(f"GLOBAL: route invalidated — re-routed to cluster {c} (2 hops, approach (1.00, 2.00, 2.10)); cause: {cause}")


def _rl_unroutable(cause):
    return aether(f"WARN: GLOBAL re-route unroutable (clusters live, no route) — falling back to LOCAL; cause: {cause}")


def _rl_refund(c, brake, to, n, u):
    why = "a brake before a turn" if brake else "bans / rings"
    dest = f"selected cluster {to}" if to is not None else "read Unroutable"
    return aether(f"GLOBAL: leave of cluster {c} refunded — a re-selection forced only by {why} {dest}; its last counted selection "
                  f"toward RESELECT_CAP is refunded ({n} of 3 selections since its last arrival; {u} of 3 uncounted)")


def test_reselect_watch_reads_backstops_by_leave_cause_and_refunds_per_lineage():
    lines = [node(T0 + 1, "t"),
             _rl_refund(5, True, 6, 0, 1),
             node(T0 + 10, "t"),
             _rl_sel(7),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("GLOBAL: brake re-selection of cluster 7 not counted toward RESELECT_CAP — the brake before a turn "
                    "re-selected the route's own cluster (1 of 3 selections since its last arrival; 1 of 3 uncounted)"),
             _rl_sel(7, "forced by a brake before a turn"),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             _rl_refund(7, True, 8, 0, 2),
             _rl_sel(8, "forced by a brake before a turn"),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             _rl_unroutable("segment blocked at cell (1, 2, 3) on edge node 4 → node 3"),
             plan("Local", (0, 0, 1), (1, 0, 1)),
             _rl_sel(7),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("GLOBAL: successor adopted: cluster 7 → cluster 70 (pure id re-mint: approach (19.70, 12.90, 2.30) 0.40 m "
                    "from the old approach, centroid moved 0.05 m) — route kept (1 hops left, no select_route), goal (18.70, 8.90, "
                    "2.30), a viewpoint 4.12 m from the approach; re-selection count 1 of 3 carried"),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             _rl_refund(70, False, None, 0, 1),
             _rl_unroutable("ring on the goal + forced by a ring"),
             plan("Local", (0, 0, 1), (1, 0, 1)),
             _rl_sel(70),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             _rl_sel(9, "forced by a stall"),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("GLOBAL: dwell at cluster 9 complete after 2.11 s (5 cycles, 2.11 s facing the cluster) — visit recorded "
                    "(1 of 3); switching to LOCAL"),
             plan("Local", (0, 0, 1), (1, 0, 1)),
             _rl_sel(70),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("GLOBAL: dwell at cluster 70 unseen after 5.35 s (14 cycles) at its bound — never faced the cluster with a "
                    "member in view (yaw within 36 deg of its bearing on 9 cycles, a member in the camera's view on 0) — no "
                    "visit recorded; one stall on its region; switching to LOCAL"),
             plan("Local", (0, 0, 1), (1, 0, 1)),
             _rl_sel(9),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             aether(RX_UNCOUNTED.replace("cluster 1015", "cluster 9")),
             _rl_sel(9, "segment blocked at cell (4, 5, 6) on the final hop from node 5 to the goal"),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             aether("WARN: backstop — cluster 70 re-selected 3x without arrival (any order); skipping it for the id's lifetime "
                    "and re-ranking")]
    rs = PG.reselect_watch(view(lines), T0 + 5)
    assert rs == {"backstops": [{"cluster": 70, "line": 38, "lineage": [7, 70],
                                 "attempts": [{"line": 23, "cluster": 70, "end": "stall", "end_line": 25},
                                              {"line": 29, "cluster": 70, "end": "unseen", "end_line": 31}]}],
                  "by_leave_cause": {"stall": 1, "unseen": 1}, "refunds": 2, "refunds_by_cause": {"brake": 1, "ring/ban": 1},
                  "refunds_per_lineage": [{"lineage": [7, 70], "refunds": 2}], "count_mismatches": [],
                  "warn": ["RESELECT_CAP backstop x1"]}
    assert _status(PG.h2_rows(_metrics(reselect_watch=rs)), PG.RL_ROW) == "WARN"
    assert _status(PG.h2_rows(_metrics()), PG.RL_ROW) == "INFO"
    assert _status(PG.h2_rows(_metrics(reselect_watch=None)), PG.RL_ROW) == "NA"
    bad = PG.reselect_watch(view([node(T0 + 10, "t"), _rl_sel(7), plan("Global", (0, 0, 1), (1, 0, 1)),
                                  _rl_refund(7, True, 8, 1, 1), _rl_sel(8, "forced by a brake before a turn")]), T0 + 5)
    assert bad["count_mismatches"] == [[6, 7, 0, 1]] and bad["warn"] == ["reader count mismatch x1"]
    for cause, cls in (("forced by a brake before a turn", "brake"), ("ring on the goal + forced by a ring", "ring/ban"),
                       ("ban on the goal", "ring/ban"), ("forced by a ban at the emission guard", "ring/ban"),
                       ("segment blocked at cell (1, 2, 3) on edge node 4 → node 3 + forced by a ring", "segment"),
                       ("target cluster 9 dissolved or re-minted + forced by a brake before a turn", "dissolution"),
                       ("forced by a stall", "stall"), ("unattributed (stale as validated; re-walked: clear with the bans "
                                                        "ignored, and clear with them live)", "other")):
        assert PG.leave_class(PG.parse_route_causes(cause)) == cls, cause
    empty = PG.reselect_watch(view([node(T0, "t")]), T0)
    assert (empty["backstops"], empty["refunds"], empty["warn"]) == ([], 0, [])


def test_replacement_watch_reads_the_grefb_tokens_after_liftoff():
    ban14 = ("GLOBAL emission banned: ENU=(6.50, 5.10, 2.30) — the pilot refused this node 14 for good (final); never "
             "emitted again this flight, it stays a routing vertex (the planner's leg reads clear)")
    ban3 = ("GLOBAL emission banned: ENU=(0.78, 7.04, 1.54) — the pilot refused this node 3 for good (final); never "
            "emitted again this flight, it stays a routing vertex (the planner's leg reads clear)")
    lines = [node(T0 + 1, "t"),
             aether(GB_REPLACED_ROUTE),
             aether(GB_UNCOUNTED),
             aether(GB_SPENT),
             node(T0 + 10, "t"),
             aether(GB_REPLACED_ROUTE),
             aether(GB_REPLACED_RANKING),
             aether(GB_UNCOUNTED),
             aether(ban3),
             node(T0 + 12, "t"),
             aether(ban14),
             aether(GB_REPLACED_GOAL),
             aether(GB_UNCOUNTED),
             aether(GB_REPLACED_JOINED),
             aether(GB_SPENT)]
    v = view(lines)
    rw = PG.replacement_watch(v, T0 + 5)
    assert rw == {"replaced": 4, "in_route": 3, "in_ranking": 1, "minted": 3, "reused": 1, "r_only": 1,
                  "sole_anchor": 0, "joined": 1,
                  "banned_nodes": [1, 2, 5, 8], "replacement_nodes": [3, 10, 14, 21], "replacements_later_banned": [14],
                  "reselections_uncounted": 2, "uncounted_clusters": [241],
                  "reselections_exemption_spent": 1, "spent_clusters": [95]}
    after = PG.tokens_after(v, T0 + 5)
    assert (after["banned_node_replaced"], after["reselect_uncounted"], after["reselect_exemption_spent"]) == (4, 2, 1)
    assert after["backstop"] == 0, "never the judge's 'WARN: backstop'"
    assert _status(PG.h1b_rows(_metrics(replacement_watch=rw)), PG.GB_ROW) == "WARN"
    m = PG.REPLACED_RE.search(aether(GB_REPLACED_GOAL))
    assert (m.group(1), m.group(2), m.group(9), m.group(10), m.group(11), m.group(12)) == (
        "5", "21", "the route", "node 4", "the goal", None)
    m = PG.REPLACED_RE.search(aether(GB_REPLACED_JOINED))
    assert (m.group(9), m.group(10), m.group(11), m.group(12)) == ("the route", "the drone", "the goal", "0, 2")
    assert PG.RESELECT_UNCOUNTED_RE.search(aether(GB_UNCOUNTED)).groups() == ("241", "1", "3", "2", "3")
    assert PG.RESELECT_SPENT_RE.search(aether(GB_SPENT)).groups() == ("95", "3", "2", "3")
    assert PG.RESELECT_SPENT_RE.search(aether(GB_UNCOUNTED)) is None
    assert PG.RESELECT_UNCOUNTED_RE.search(aether(GB_SPENT)) is None


def test_replacement_watch_counts_a_sole_anchor_bridge():
    sole = ("GLOBAL: banned node 1 replaced by node 3 at (6.50, 9.70, 1.90) (minted, legs clear R+1, 0.52 m from it) in the "
            "ranking — its pass-through leg node 0 → the goal is refused (first blocking cell (29, 36, 10))")
    v = view([node(T0 + 1, "t"), aether(sole), aether(GB_REPLACED_GOAL)])
    rw = PG.replacement_watch(v, None)
    assert (rw["replaced"], rw["sole_anchor"], rw["in_ranking"], rw["joined"]) == (2, 1, 1, 0)



TS_BRAKE_REFUSED = ("GLOBAL: braking before turn (v=1.85 m/s, head 8 at (-8.22, 14.38, 2.02), pop, 47 deg off the motion) — its "
                    "leg is corridor-blocked at cell (-52, 81, 13) from the stop point (-10.51, 16.55, 2.73) (3.38 m ahead); brake "
                    "target (-12.46, 13.82, 2.34) held while v > 0.30 m/s (at most 4.0 s), then the route is re-selected from the "
                    "near-stationary pose")
TS_BRAKE_TURN = ("GLOBAL: braking before turn (v=1.50 m/s, head goal at (-4.90, -14.70, 1.70), pop, 179 deg off the motion) — its "
                 "bearing is >= 90 deg off the motion above 1.0 m/s; brake target (-4.95, -13.10, 1.75) held while v > 0.30 m/s (at "
                 "most 4.0 s), then the route is re-selected from the near-stationary pose")
TS_BRAKE_REVERSAL = ("GLOBAL: braking before turn (v=1.20 m/s, head 13 at (-10.49, -11.37, 2.76), route start, no bearing) — a "
                     "route start >= 120 deg off the motion is never installed above 1.0 m/s; brake target (-11.50, -7.20, 2.76) "
                     "held while v > 0.30 m/s (at most 4.0 s), then the route is re-selected from the near-stationary pose")
TS_RELEASED_SLOWED = ("GLOBAL: brake released after 7 cycles (2.39 s) — v=0.12 m/s <= 0.30 m/s; re-selecting from the "
                      "near-stationary pose")
TS_RELEASED_BOUND = ("GLOBAL: brake released after 12 cycles (4.00 s) — the 4.0 s bound (v=1.50 m/s); re-selecting from the "
                     "near-stationary pose")
TS_RELEASED_NOVEL = ("GLOBAL: brake released after 11 cycles (4.00 s) — the 4.0 s bound (no velocity reading); re-selecting "
                     "from the near-stationary pose")
TS_BRAKE_NEW_HEAD = ("GLOBAL: braking before turn (v=1.90 m/s, head 2 at (8.00, 3.80, 1.10), new head, 80 deg off the motion) — "
                     "its bearing is >= 90 deg off the motion above 1.0 m/s; brake target (4.00, 3.10, 1.10) held while v > 0.30 "
                     "m/s (at most 4.0 s), then the route is re-selected from the near-stationary pose")
TS_RESELECT_UNCOUNTED = ("GLOBAL: brake re-selection of cluster 263 not counted toward RESELECT_CAP — the brake before a turn "
                         "re-selected the route's own cluster (1 of 3 selections since its last arrival; 1 of 3 uncounted)")
TS_RESELECT_SPENT = ("GLOBAL: brake re-selection of cluster 263 counted toward RESELECT_CAP — its 3 uncounted brake re-selections "
                     "/ leave refunds since its last arrival are spent (2 of 3 selections since its last arrival)")
TS_RESELECT_SPENT_E248C18 = ("GLOBAL: brake re-selection of cluster 263 counted toward RESELECT_CAP — its 3 uncounted brake "
                             "re-selections since its last arrival are spent (2 of 3 selections since its last arrival)")
TS_CAUSE = "; cause: forced by a brake before a turn"


DW_START_SEL = ("GLOBAL: arrived at cluster 985 at its selection — the goal lies 0.30 m away, within arrival_radius: no "
                "route installed, no brake; dwelling 2.0 s at the goal (9.50, -17.10, 2.30) facing the cluster (centroid "
                "(9.55, -16.38, 2.22)); the visit is recorded when the dwell ends")
DW_START = ("GLOBAL: arrived at cluster 148 — dwelling 2.0 s at the goal (14.30, 6.90, 2.10) facing the cluster (centroid "
            "(15.76, 9.90, 2.10)); the visit is recorded when the dwell ends")
DW_CONT = ("GLOBAL: dwell continues on cluster 986 after 0.70 s — cluster 985 re-minted (approach 0.28 m from the old, "
           "centroid moved 0.31 m): the same pocket, one dwell; re-selection count 1 of 3 carried")
DW_DONE = ("GLOBAL: dwell at cluster 986 complete after 3.15 s (9 cycles, 2.00 s facing the cluster) — visit recorded "
           "(1 of 3); switching to LOCAL")
DW_BOUND = ("GLOBAL: dwell at cluster 148 complete after 5.14 s (14 cycles) at its bound — faced the cluster 1.05 s of 2.0 s "
            "(yaw within 36 deg of its bearing, a member in view) — visit recorded (2 of 3); switching to LOCAL")
DW_ENDED = ("GLOBAL: dwell at cluster 60 ended after 0.35 s (1 cycles) — the cluster dissolved under observation (no visit); "
            "switching to LOCAL")
DW_POSE = ("GLOBAL: dwell holds the pose (14.30, 6.30, 2.10) — the drone's leg to the goal (14.30, 6.90, 2.10) is refused "
           "by the pilot's rule (cluster 148); facing the cluster from here")
DW_VIEW = ("GLOBAL: cluster 457 approach and fallbacks shell-blocked — routing to the viewpoint (-3.70, 3.10, 2.10), 2.47 m "
           "from the centroid and 2.90 m from the approach, seeing 13 of 16 sampled members")


def test_dwell_watch_reads_the_s38_tokens_after_liftoff():
    lines = [node(T0 + 1, "t"),
             aether(DW_START),
             node(T0 + 10, "t"),
             aether(DW_VIEW),
             aether(DW_START),
             aether(DW_POSE),
             aether(DW_BOUND),
             aether(DW_START_SEL),
             aether(DW_CONT),
             aether(DW_DONE),
             aether(DW_VIEW.replace("seeing 13 of 16", "seeing 9 of 16")),
             aether(DW_START.replace("cluster 148", "cluster 60")),
             aether(DW_ENDED),
             aether(DW_START)]
    v = view(lines)
    dw = PG.dwell_watch(v, T0 + 5)
    assert dw == {"dwells": 4, "at_selection": 1, "completed": 1, "at_bound": 1, "dissolved": 1, "unseen": 0, "unfinished": 1,
                  "remints_ridden": 1, "pose_held": 1, "longest_s": 5.14, "total_s": 8.64, "min_facing_s": 2.0,
                  "bound_facing_s": [1.05], "max_dwells_one_cluster": 2, "viewpoint_goals": 2, "viewpoint_min_seen": [9, 16],
                  "approach_out_of_view": 0, "retired_out_of_view": [], "dwell_lines": [7, 10, 14, 16],
                  "warn": ["dwell completed at its bound (never faced the cluster 2.0 s) x1",
                           "dwell held the pose (the goal's leg refused, or the goal banned) x1",
                           "dwell unfinished at the log's end x1"]}
    after = PG.tokens_after(v, T0 + 5)
    assert [after[k] for k in ("dwell_started", "dwell_at_selection", "dwell_continues", "dwell_complete", "dwell_dissolved",
                               "dwell_holds_pose", "viewpoint_routed")] == [4, 1, 1, 2, 1, 1, 2]
    assert after["arrived"] == 4, "the judge reads each dwell's start line as one arrival"
    m = PG.DWELL_END_RE.search(aether(DW_BOUND))
    assert (m.group(1), m.group(2), m.group(3), m.group(4), m.group(5), m.group(7)) == ("148", "complete", "5.14", "14", None, "1.05")
    m = PG.VIEWPOINT_RE.search(aether(DW_VIEW))
    assert [m.group(k) for k in range(1, 9)] == ["457", "-3.70", "3.10", "2.10", "2.47", "2.90", "13", "16"]
    assert _status(PG.h2_rows(_metrics(dwell_watch=dw)), PG.DW_ROW) == "WARN"
    assert _status(PG.h2_rows(_metrics()), PG.DW_ROW) == "INFO"
    assert _status(PG.h2_rows(_metrics(dwell_watch=None)), PG.DW_ROW) == "NA"
    empty = PG.dwell_watch(view([node(T0, "t")]), T0)
    assert (empty["dwells"], empty["longest_s"], empty["unfinished"], empty["warn"]) == (0, None, 0, [])


VIS_UNSEEN = ("GLOBAL: dwell at cluster 467 unseen after 5.14 s (14 cycles) at its bound — never faced the cluster with a "
              "member in view (yaw within 36 deg of its bearing on 14 cycles, a member in the camera's view on 0) — no visit "
              "recorded; one stall on its region; switching to LOCAL")
VIS_BLIND = ("GLOBAL: cluster 467 approach out of view — it sees 5 of 16 sampled members, below half — routing to the "
             "shell-clear fallback (-12.30, -2.30, 1.90), 0.89 m from the approach, seeing 10 of 16")
VIS_VIEW = ("GLOBAL: cluster 1093 approach and fallbacks shell-blocked or out of view — routing to the viewpoint (8.50, 14.10, "
            "2.30), 2.02 m from the centroid and 1.97 m from the approach, seeing 12 of 16 sampled members")
VIS_RETIRED = ("cluster retired: out-of-view 10 consecutive ranks at (9.50, -16.50, 2.30) — cluster 985 leaves GLOBAL "
               "ranking (bounded fate; a DONE with retired > 0 is NOT completion evidence)")
VIS_STALL = ("LEDGER: region at (-11.50, -1.90, 1.90) — stall 1 of 3 since its last arrival (cluster 467; counted across "
             "re-mints)")


def test_dwell_watch_reads_the_vis_tokens():
    lines = [node(T0 + 1, "t"),
             aether(VIS_UNSEEN),
             node(T0 + 10, "t"),
             aether(VIS_BLIND),
             aether(DW_START.replace("cluster 148", "cluster 467")),
             aether(VIS_UNSEEN),
             aether(VIS_STALL),
             aether(VIS_VIEW),
             aether(DW_VIEW),
             aether(VIS_RETIRED)]
    v = view(lines)
    dw = PG.dwell_watch(v, T0 + 5)
    assert (dw["dwells"], dw["unseen"], dw["completed"], dw["at_bound"], dw["approach_out_of_view"],
            dw["retired_out_of_view"], dw["viewpoint_goals"], dw["viewpoint_min_seen"], dw["longest_s"]) == \
        (1, 1, 0, 0, 1, [985], 2, [12, 16], 5.14)
    assert dw["warn"] == ["dwell UNSEEN at its bound (never the yaw and a member in view): no visit, one region stall x1",
                          "cluster retired out-of-view (no goal sees half of it) x1"]
    after = PG.tokens_after(v, T0 + 5)
    assert [after[k] for k in ("dwell_unseen", "approach_out_of_view", "viewpoint_routed", "dwell_complete")] == [1, 1, 2, 0]
    assert after["arrived"] == 1
    m = PG.DWELL_END_RE.search(aether(VIS_UNSEEN))
    assert (m.group(1), m.group(2), m.group(3), m.group(4), m.group(6)) == ("467", "unseen", "5.14", "14", None)
    m = PG.VIEWPOINT_RE.search(aether(VIS_VIEW))
    assert [m.group(k) for k in range(1, 9)] == ["1093", "8.50", "14.10", "2.30", "2.02", "1.97", "12", "16"]
    assert [(r["reason"], r["cluster"]) for r in PG.retirements(v, T0 + 5)] == [("out-of-view", 985)]
    assert _status(PG.h2_rows(_metrics(dwell_watch=dw)), PG.DW_ROW) == "WARN"


GP_SELECTED = ("GLOBAL: final approach by grid path to cluster 6 — no straight hop clears the corridor rule; a shell-clear "
               "fallback reached from node 8 at (2.93, 3.50, 2.28) via (5.30, 3.70, 2.30) → (5.50, 5.90, 2.30) (4.59 m, 2 "
               "waypoints, R+1 clear)")
GP_ADOPTED = ("GLOBAL: final approach by grid path to cluster 457 — no straight hop clears the corridor rule; a viewpoint "
              "reached from the route's end via (3.00, 4.00, 2.00) (5.00 m, 1 waypoint, clear at the pilot's rule R)")
GP_HOLD_LEG = ("GLOBAL: holding final-approach waypoint (-3.70, 2.30, 2.30) — the drone's leg to (5.30, 3.70, 2.30) is "
               "corridor-blocked at cell (-15, 7, 9); it stays the emission until the leg clears")
GP_HOLD_SPEED = ("GLOBAL: holding final-approach waypoint (-11.10, 16.70, 2.30) — the hand-over to (-10.70, 16.70, 2.30) waits "
                 "for the drone to slow (v=1.49 m/s: its leg is corridor-blocked at cell (-54, 89, 11) from the stop point "
                 "(-10.76, 18.26, 2.30) (2.59 m ahead)); the route is kept")
GP_RELEASED = ("GLOBAL: hold on final-approach waypoint (-11.10, 16.70, 2.30) released — popped over a corridor-clear leg to "
               "the next waypoint")
GP_DEFERRED = ("GLOBAL: grid-path budget spent — 3 clusters deferred (132, 133, 115): no answer this ranking (neither scored "
               "nor counted toward retirement); searched first at the next")
GP_BRAKE = ("GLOBAL: braking before turn (v=1.64 m/s, head waypoint 1 at (5.30, 3.70, 2.30), pop, 180 deg off the motion) — "
            "its bearing is >= 90 deg off the motion above 1.0 m/s; brake target (3.57, 3.55, 2.29) held while v > 0.30 m/s "
            "(at most 4.0 s), then the route is re-selected from the near-stationary pose")
GP_BAN_REROUTE = ("GLOBAL: route invalidated — re-routed to cluster 6 (1 hops, approach (5.50, 5.90, 2.30)); cause: ban on "
                  "final-approach waypoint 1")


def test_gridpath_watch_reads_the_gridpath_tokens_after_liftoff():
    lines = [node(T0 + 1, "t"),
             aether(GP_SELECTED),
             node(T0 + 10, "t"),
             aether(GP_SELECTED),
             aether(GP_HOLD_LEG),
             aether(GP_HOLD_SPEED),
             aether(GP_RELEASED),
             aether(GP_DEFERRED),
             aether(GP_ADOPTED),
             aether(GP_BRAKE),
             aether(GP_BAN_REROUTE)]
    v = view(lines)
    gp = PG.gridpath_watch(v, T0 + 5)
    assert gp == {"selections": 2, "by_goal": {"approach": 0, "fallback": 1, "viewpoint": 1}, "from_route_end": 1,
                  "by_waypoints": {"2": 1, "1": 1}, "r_tier": 1, "longest_m": 5.0, "holds": {"leg": 1, "speed": 1},
                  "max_hold_speed_mps": 1.49, "released": 1, "waypoint_brakes": 1, "waypoint_bans": 1,
                  "budget_deferrals": 1, "max_deferred": 3, "gridpath_lines": [6, 11],
                  "warn": ["brake on a final-approach waypoint x1", "re-route on a banned final-approach waypoint x1"]}
    after = PG.tokens_after(v, T0 + 5)
    assert [after[k] for k in ("gridpath_selected", "gridpath_waypoint_hold", "gridpath_waypoint_released",
                               "gridpath_waypoint_ban", "gridpath_budget_deferred")] == [2, 2, 1, 1, 1]
    m = PG.BRAKE_RE.search(aether(GP_BRAKE))
    assert (m.group("head"), m.group("src"), m.group("deg"), m.group("turn") is not None) == ("waypoint 1", "pop", "180", True)
    assert [c["key"] for c in PG.parse_route_causes("ban on final-approach waypoint 1")] == ["ban"]
    for alone in (GP_BRAKE, GP_BAN_REROUTE):
        one = PG.gridpath_watch(view([node(T0 + 10, "t"), aether(GP_SELECTED), aether(alone)]), T0 + 5)
        assert len(one["warn"]) == 1, one["warn"]
    clean = PG.gridpath_watch(view([node(T0 + 10, "t"), aether(GP_SELECTED), aether(GP_HOLD_SPEED), aether(GP_RELEASED),
                                    aether(GP_DEFERRED)]), T0 + 5)
    assert clean["warn"] == []
    assert _status(PG.h2_rows(_metrics(gridpath_watch=gp)), PG.GP_ROW) == "WARN"
    assert _status(PG.h2_rows(_metrics()), PG.GP_ROW) == "INFO"
    assert _status(PG.h2_rows(_metrics(gridpath_watch=None)), PG.GP_ROW) == "NA"
    empty = PG.gridpath_watch(view([node(T0, "t")]), T0)
    assert (empty["selections"], empty["longest_m"], empty["warn"]) == (0, None, [])


LG_ARRIVAL = ("LEDGER: region at (9.30, -16.30, 2.10) — arrival 2 of 3 (cluster 986; the region's count carries across "
              "re-mints)")
LG_RETIRED = ("cluster retired: region-visits 3 arrivals at (9.30, -16.30, 2.10) — cluster 988 leaves GLOBAL ranking, with "
              "every cluster minted within 1.5 m of it (bounded fate; a DONE with retired > 0 is NOT completion evidence)")
LG_STALL = "LEDGER: region at (13.90, 3.90, 2.30) — stall 2 of 3 since its last arrival (cluster 21; counted across re-mints)"
LG_RETIRED_NEIGHBOUR = ("cluster retired: region-visits 3 arrivals at (9.30, -16.30, 2.10) — cluster 989 leaves GLOBAL ranking, "
                        "with every cluster minted within 1.5 m of it (the region's count written back from the arrival at "
                        "cluster 988; bounded fate; a DONE with retired > 0 is NOT completion evidence)")
LG_BACKSTOP = ("WARN: region stall backstop — region at (13.90, 5.10, 2.30) stalled 3x without an arrival (across re-mints); "
               "skipping its clusters 34, 35 for their lifetime, and every cluster minted within 1.5 m of it (the region retires "
               "after 10 rankings that skip it), and re-ranking")
LG_STALL_RETIRED = ("cluster retired: region-stalls 10 skipped ranks at (13.90, 5.10, 2.30) — clusters 41, 42 leave GLOBAL "
                    "ranking, with every cluster minted within 1.5 m of the region (its routes stalled 4x without an arrival; "
                    "bounded fate; a DONE with retired > 0 is NOT completion evidence)")


def test_ledger_watch_reads_the_s39_tokens_after_liftoff():
    first = LG_ARRIVAL.replace("(9.30, -16.30, 2.10)", "(9.50, -16.50, 2.30)").replace("arrival 2", "arrival 1") \
        .replace("cluster 986", "cluster 985")
    lines = [node(T0 + 1, "t"),
             aether(first.replace("cluster 985", "cluster 1")),
             node(T0 + 10, "t"),
             aether(first),
             aether(LG_ARRIVAL),
             aether(LG_ARRIVAL.replace("arrival 2", "arrival 1").replace("(9.30, -16.30", "(-5.90, 4.10")
                    .replace("cluster 986", "cluster 40")),
             aether(LG_ARRIVAL.replace("arrival 2", "arrival 3").replace("cluster 986", "cluster 988")),
             aether(LG_RETIRED),
             aether(LG_RETIRED_NEIGHBOUR),
             aether(LG_STALL.replace("stall 2", "stall 1").replace("(13.90, 3.90", "(13.90, 5.10")),
             aether(LG_STALL),
             aether(LG_STALL.replace("stall 2", "stall 3").replace("(13.90, 3.90", "(13.90, 5.10")),
             aether(LG_BACKSTOP),
             aether(LG_STALL_RETIRED)]
    v = view(lines)
    lg = PG.ledger_watch(v, T0 + 5)
    assert lg == {"arrivals": 4,
                  "regions": [{"anchor": [9.3, -16.3, 2.1], "arrivals": 3, "clusters": [985, 986, 988]},
                              {"anchor": [-5.9, 4.1, 2.1], "arrivals": 1, "clusters": [40]}],
                  "max_arrivals_one_region": 3, "regions_two_plus": 1,
                  "retired": [{"line": 10, "anchor": [9.3, -16.3, 2.1], "arrivals": 3, "cluster": 988, "arrived_at": 988},
                              {"line": 11, "anchor": [9.3, -16.3, 2.1], "arrivals": 3, "cluster": 989, "arrived_at": 988}],
                  "retired_never_arrived": [989],
                  "stalls": 3, "max_stalls_one_region": 3,
                  "stall_backstops": [{"line": 15, "anchor": [13.9, 5.1, 2.3], "stalls": 3, "clusters": [34, 35]}],
                  "stall_retired": [{"line": 16, "anchor": [13.9, 5.1, 2.3], "ranks": 10, "stalls": 4, "clusters": [41, 42]}],
                  "warn": ["region retired after 3 arrivals x2", "region retirement of a cluster never arrived at x1",
                           "region stall-capped (lifetime skip) x1", "stall region retired x1"]}
    assert PG.retirements(v, T0 + 5) == [
        {"line": 10, "reason": "region-visits", "ranks": 3, "approach": [9.3, -16.3, 2.1], "cluster": 988, "arrived_at": 988},
        {"line": 11, "reason": "region-visits", "ranks": 3, "approach": [9.3, -16.3, 2.1], "cluster": 989, "arrived_at": 988},
        {"line": 16, "reason": "region-stalls", "ranks": 10, "approach": [13.9, 5.1, 2.3], "cluster": 41},
        {"line": 16, "reason": "region-stalls", "ranks": 10, "approach": [13.9, 5.1, 2.3], "cluster": 42}]
    after = PG.tokens_after(v, T0 + 5)
    assert [after[k] for k in ("ledger_arrival", "ledger_retired", "ledger_stall", "ledger_stall_backstop",
                               "ledger_stall_retired")] == [4, 2, 3, 1, 1]
    assert after.get("backstop", 0) == 0
    assert _status(PG.h2_rows(_metrics(ledger_watch=lg)), PG.LG_ROW) == "WARN"
    assert _status(PG.h2_rows(_metrics()), PG.LG_ROW) == "INFO"
    assert _status(PG.h2_rows(_metrics(ledger_watch=None)), PG.LG_ROW) == "NA"
    one = PG.LEDGER_BACKSTOP_RE.search(aether(LG_BACKSTOP.replace("clusters 34, 35", "cluster 7")))
    assert one.group(5) == "7"
    lone = PG.LEDGER_STALL_RETIRED_RE.search(aether(LG_STALL_RETIRED.replace("clusters 41, 42 leave", "cluster 41 leaves")))
    assert (lone.group(5), lone.group(6)) == ("41", "4")
    assert PG._cluster_named(aether(LG_STALL_RETIRED)) == 41
    assert PG._cluster_named(aether(LG_RETIRED_NEIGHBOUR)) == 989
    empty = PG.ledger_watch(view([node(T0, "t")]), T0)
    assert (empty["arrivals"], empty["regions"], empty["retired"], empty["stall_retired"], empty["warn"]) == (0, [], [], [], [])


def test_brake_watch_reads_the_brake_tokens_after_liftoff():
    reroute = "GLOBAL: route invalidated — re-routed to cluster 263 (4 hops, approach (5.70, 17.10, 2.30))" + TS_CAUSE
    unroutable = "WARN: GLOBAL re-route unroutable (clusters live, no route) — falling back to LOCAL" + TS_CAUSE
    done = ("GLOBAL → DONE: no live unretired clusters (live=0 retired=0) — hovering at current pose; reversible: a new live "
            "cluster or feasible gain ≥ 50 wakes to LOCAL" + TS_CAUSE)
    banned = ("GLOBAL emission banned: ENU=(-12.46, 13.82, 2.34) — the pilot refused this brake target for good (final); never "
              "emitted again this flight, it stays a routing vertex (first blocking cell (-52, 81, 13))")
    lines = [node(T0 + 1, "t"),
             aether(TS_BRAKE_REFUSED),
             node(T0 + 10, "t"),
             aether(TS_BRAKE_REFUSED),
             plan("Global", (-12.46, 13.82, 2.34), (-12.46, 13.82, 2.34), gain=0),
             aether(banned),
             plan("Global", (-12.10, 14.40, 2.40), (-12.10, 14.40, 2.40), gain=0),
             aether(TS_RELEASED_SLOWED),
             aether(TS_RESELECT_UNCOUNTED),
             aether(reroute),
             plan("Global", (-11.64, 16.36, 2.46), (-12.00, 14.29, 1.87), gain=0),
             node(T0 + 20, "t"),
             aether(TS_BRAKE_TURN),
             plan("Global", (-4.95, -13.10, 1.75), (-4.95, -13.10, 1.75), gain=0),
             aether(TS_RELEASED_BOUND),
             aether(unroutable),
             plan("Local", (-4.90, -13.00, 1.75), (-3.0, -12.0, 1.7)),
             node(T0 + 30, "t"),
             aether(TS_BRAKE_REVERSAL),
             plan("Global", (-11.50, -7.20, 2.76), (-11.50, -7.20, 2.76), gain=0),
             aether(TS_RELEASED_NOVEL),
             aether(TS_RESELECT_SPENT),
             aether(done),
             plan("Done", (-11.50, -7.20, 2.76), (-11.50, -7.20, 2.76), gain=0)]
    v = view(lines)
    bk = PG.brake_watch(v, T0 + 5)
    assert bk == {"brakes": 3, "by_source": {"pop": 2, "route_start": 1, "new_head": 0},
                  "by_reason": {"refused": 1, "turn": 1, "reversal": 1},
                  "max_speed_mps": 1.85, "released": {"slowed": 1, "bound": 1, "no_velocity": 1}, "unreleased": 0,
                  "longest_s": 4.0, "total_s": 10.39, "reselections": {"route": 1, "unroutable": 1, "done": 1},
                  "reselect_uncounted": 1, "reselect_counted": 1, "brake_targets_banned": 1, "backstops_after_brake": 0,
                  "brake_lines": [6, 15, 21], "brake_targets_ringed": 0, "stop_model": None,
                  "warn": ["released at the 4 s bound x1", "released with no velocity reading x1",
                           "brake re-selection counted toward RESELECT_CAP x1", "brake target banned x1"]}
    after = PG.tokens_after(v, T0 + 5)
    assert [after[k] for k in ("braking_before_turn", "brake_released", "brake_reselect_uncounted", "brake_reselect_spent")] == [3, 3, 1, 1]
    m = PG.BRAKE_RE.search(aether(TS_BRAKE_REFUSED))
    assert {k: m.group(k) for k in ("v", "head", "src", "deg", "cx", "cy", "cz", "sx", "sy", "off", "bx", "by", "bz")} == {
        "v": "1.85", "head": "8", "src": "pop", "deg": "47", "cx": "-52", "cy": "81", "cz": "13", "sx": "-10.51", "sy": "16.55",
        "off": "3.38", "bx": "-12.46", "by": "13.82", "bz": "2.34"}
    m = PG.BRAKE_RE.search(aether(TS_BRAKE_REVERSAL))
    assert (m.group("head"), m.group("src"), m.group("deg"), m.group("cx"), m.group("rev") is not None) == ("13", "route start", None, None, True)
    assert PG.BRAKE_RE.search(aether(TS_BRAKE_TURN)).group("turn") is not None
    rel = [PG.BRAKE_RELEASED_RE.search(aether(x)) for x in (TS_RELEASED_SLOWED, TS_RELEASED_BOUND, TS_RELEASED_NOVEL)]
    assert [(r.group("cycles"), r.group("secs"), r.group("slowed"), r.group("bound"), r.group("novel")) for r in rel] == [
        ("7", "2.39", "0.12", None, None), ("12", "4.00", None, "1.50", None), ("11", "4.00", None, None, "no velocity reading")]
    m = PG.BRAKE_RE.search(aether(TS_BRAKE_NEW_HEAD))
    assert (m.group("head"), m.group("src"), m.group("deg"), m.group("turn") is not None) == ("2", "new head", "80", True)
    assert [c["key"] for c in PG.parse_route_causes("forced by a brake before a turn")] == ["brake"]
    recs = PG.invalidation_causes(v)
    assert [(r["outcome"], r["causes"], r["inferred"], r["contradiction"]) for r in recs] == [
        ("route", ["brake"], ["brake"], None), ("unroutable", ["brake"], ["brake"], None), ("done", ["brake"], ["brake"], None)]
    assert PG.brake_emission_lines(v) == {7, 9, 16, 22}
    assert (-12.46, 13.82, 2.34) not in PG.global_vertices(v) and (-12.0, 14.29, 1.87) in PG.global_vertices(v)
    reg = PG.ban_registrations(v, T0 + 5)
    assert [(r["kind"], r["node"]) for r in reg] == [("brake", None)]
    assert _status(PG.h1b_rows(_metrics(brake_watch=bk)), PG.BK_ROW) == "WARN"
    assert _status(PG.h1b_rows(_metrics(brake_watch=None)), PG.BK_ROW) == "NA"
    empty = PG.brake_watch(view([node(T0, "t")]), T0)
    assert (empty["brakes"], empty["longest_s"], empty["unreleased"]) == (0, None, 0)
    assert PG.brake_watch(view([node(T0 + 10, "t"), aether(TS_BRAKE_TURN)]), T0)["unreleased"] == 1


def test_brake_watch_warns_on_each_review_signal_and_never_on_a_clean_brake():
    reroute = "GLOBAL: route invalidated — re-routed to cluster 263 (4 hops, approach (5.70, 17.10, 2.30))" + TS_CAUSE
    banned = ("GLOBAL emission banned: ENU=(-12.46, 13.82, 2.34) — the pilot refused this brake target for good (final); never "
              "emitted again this flight, it stays a routing vertex (first blocking cell (-52, 81, 13))")
    backstop = ("WARN: backstop — cluster 263 re-selected 3x without arrival (any order); skipping it for the id's lifetime "
                "and re-ranking")
    other_backstop = backstop.replace("cluster 263", "cluster 77")

    def watch(*body):
        return PG.brake_watch(view([node(T0 + 10, "t"), aether(TS_BRAKE_REFUSED), *[aether(b) for b in body]]), T0 + 5)

    clean = watch(TS_RELEASED_SLOWED, TS_RESELECT_UNCOUNTED, reroute, TS_BRAKE_NEW_HEAD, TS_RELEASED_SLOWED, reroute,
                  other_backstop)
    assert (clean["warn"], clean["by_source"], clean["backstops_after_brake"]) == (
        [], {"pop": 1, "route_start": 0, "new_head": 1}, 0)
    assert _status(PG.h1b_rows(_metrics(brake_watch=clean)), PG.BK_ROW) == "INFO"
    for body, want in (((TS_RELEASED_BOUND, reroute), "released at the 4 s bound x1"),
                       ((TS_RELEASED_NOVEL, reroute), "released with no velocity reading x1"),
                       ((TS_RELEASED_SLOWED, TS_RESELECT_SPENT, reroute), "brake re-selection counted toward RESELECT_CAP x1"),
                       ((banned, TS_RELEASED_SLOWED, reroute), "brake target banned x1"),
                       ((TS_RELEASED_SLOWED, backstop, reroute), "backstop after a brake re-selection x1"),
                       ((TS_RELEASED_SLOWED, TS_RESELECT_SPENT, reroute, backstop), None)):
        bk = watch(*body)
        if want is None:
            assert "backstop after a brake re-selection x1" in bk["warn"], bk["warn"]
        else:
            assert bk["warn"] == [want], (body, bk["warn"])
        assert _status(PG.h1b_rows(_metrics(brake_watch=bk)), PG.BK_ROW) == "WARN"


TS_BANNER = ("TURNSTOP stop model: stop = pose + v_hat * (v * (0.41 s planning lag + 0.95 s PX4 trail) + v^2 / (2 * 3.50 "
             "m/s^2)) — a = the pilot's max_accel, shared via the launch; a new GLOBAL head refused from it, or >= 90 deg off "
             "the motion above 1.0 m/s, brakes first")
TS_RINGED = ("GLOBAL emission suppressed 10 s: ENU=(-12.46, 13.82, 2.34) — the pilot refused this brake target (transient; "
             "never a ban) (the planner's leg reads clear)")


def test_brake_watch_reads_the_stop_model_banner_wherever_it_is_logged():
    lines = [aether(TS_BANNER), node(T0 + 1, "t"), node(T0 + 10, "t")]
    bk = PG.brake_watch(view(lines), T0 + 5)
    assert bk["stop_model"] == {"latency_s": 0.41, "trail_s": 0.95, "max_accel_mps2": 3.5, "turn_deg": 90.0, "turn_mps": 1.0}
    assert bk["warn"] == [] and bk["brakes"] == 0
    assert _status(PG.h1b_rows(_metrics(brake_watch=bk)), PG.BK_ROW) == "INFO"
    again = lines + [aether(TS_BANNER.replace("3.50 m/s^2", "2.00 m/s^2"))]
    assert PG.brake_watch(view(again), T0 + 5)["stop_model"]["max_accel_mps2"] == 2.0
    assert PG.brake_watch(view([node(T0 + 10, "t"), aether(TS_BRAKE_TURN)]), T0 + 5)["stop_model"] is None
    m = PG.TURNSTOP_BANNER_RE.search(aether(TS_BANNER))
    assert m is not None and m.group("a") == "3.50"


def test_brake_watch_counts_a_ringed_brake_target_and_warns_on_it_alone():
    node_ring = ("GLOBAL emission suppressed 10 s: ENU=(8.72, -2.66, 1.29) — the pilot refused this node 2 (transient; never a "
                 "ban) (first blocking cell (36, -11, 4)) — re-routing")
    lines = [node(T0 + 1, "t"), aether(TS_RINGED), node(T0 + 10, "t"), aether(TS_BRAKE_REFUSED), aether(TS_RINGED),
             aether(node_ring), aether(TS_RELEASED_SLOWED)]
    bk = PG.brake_watch(view(lines), T0 + 5)
    assert (bk["brake_targets_ringed"], bk["brake_targets_banned"]) == (1, 0)
    assert bk["warn"] == ["brake target ringed x1"]
    assert _status(PG.h1b_rows(_metrics(brake_watch=bk)), PG.BK_ROW) == "WARN"
    clean = PG.brake_watch(view([node(T0 + 10, "t"), aether(TS_BRAKE_REFUSED), aether(node_ring), aether(TS_RELEASED_SLOWED)]),
                           T0 + 5)
    assert (clean["brake_targets_ringed"], clean["warn"]) == (0, [])


def test_route_start_watch_counts_a_braked_selection_apart():
    sel = "LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 7 (2 hops, approach (9.00, 0.00, 1.00))"
    lines = [node(T0 + 10, "t"),
             shim(T0 + 10, 90.0),
             aether(sel),
             aether(TS_BRAKE_REVERSAL),
             plan("Global", (0, 0, 1), (0.00, 0.00, 1.00), gain=0)]
    rs = PG.route_start_watch(view(lines), T0 + 5)
    assert (rs["selections"], rs["braked"], rs["no_bearing_or_yaw"], rs["pivots"], rs["reversals"]) == (1, 1, 0, 0, 0)


AD_PURE = ("GLOBAL: successor adopted: cluster 588 → cluster 589 (pure id re-mint: approach (-5.10, -14.50, 1.70) 0.45 m "
           "from the old approach, centroid moved 0.20 m) — route kept (2 hops left, no select_route), goal (-5.10, -14.50, "
           "1.70); re-selection count 1 of 3 carried")
AD_SPLIT = ("GLOBAL: successor adopted: cluster 7 → cluster 12 (successor: approach (4.00, 2.00, 2.30) 1.21 m from the old "
            "approach, centroid moved 0.93 m) — route kept (0 hops left, no select_route), goal (4.00, 2.60, 2.30), a "
            "shell-clear fallback 0.60 m from the approach; re-selection count 2 of 3 carried")


def test_adoption_watch_reads_the_adopt_tokens_and_the_copt_d_trigger():
    def reroute(cluster, goal, cause):
        return aether(f"GLOBAL: route invalidated — re-routed to cluster {cluster} (2 hops, approach ({goal[0]:.2f}, "
                      f"{goal[1]:.2f}, {goal[2]:.2f})); cause: {cause}")
    lines = [node(T0 + 1, "t"),
             aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 588 (2 hops, approach (-4.90, -14.70, 1.70))"),
             aether(AD_PURE),
             reroute(589, (-5.00, -14.50, 1.70), "target cluster 589 dissolved or re-minted"),
             node(T0 + 10, "t"),
             aether("GLOBAL: route invalidated — re-routed to cluster 588 (2 hops, approach (-7.00, -14.70, 1.70)); cause: "
                    "forced by a stall"),
             aether(AD_PURE),
             reroute(590, (-5.10, -14.00, 1.70), "target cluster 589 dissolved or re-minted"),
             reroute(591, (4.00, -14.00, 1.70), "target cluster 590 dissolved or re-minted"),
             reroute(591, (4.10, -14.00, 1.70), "segment blocked at cell (1, 2, 3) on the drone's leg to node 4"),
             aether("GLOBAL: arrived at cluster 591 — switching to LOCAL"),
             aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 7 (1 hops, approach (4.00, 2.00, 2.30))"),
             aether(AD_SPLIT)]
    v = view(lines)
    aw = PG.adoption_watch(v, T0 + 5)
    assert {k: aw[k] for k in ("adoptions", "pure_id_remints", "successors", "fallback_goals", "final_hop",
                               "max_approach_move_m", "max_centroid_move_m", "max_carried_count")} == {
        "adoptions": 2, "pure_id_remints": 1, "successors": 1, "fallback_goals": 1, "final_hop": 1,
        "max_approach_move_m": 1.21, "max_centroid_move_m": 0.93, "max_carried_count": 2}
    assert (aw["dissolution_reroutes"], aw["near_goal_dissolution_reroutes"], aw["arrivals"]) == (2, 1, 1)
    assert aw["adoption_lines"] == [9, 15], "the line numbers of the two counted adoptions (view() prepends 2)"
    assert aw["dissolution_reroutes_per_arrival"] == 2.0
    assert PG.tokens_after(v, T0 + 5)["successor_adopted"] == 2
    assert _status(PG.h1b_rows(_metrics(adoption_watch=aw)), PG.AD_ROW) == "WARN"
    calm = dict(aw, dissolution_reroutes=1)
    assert _status(PG.h1b_rows(_metrics(adoption_watch=calm)), PG.AD_ROW) == "INFO"
    m = PG.SUCCESSOR_ADOPTED_RE.search(aether(AD_PURE))
    assert m.groups() == ("588", "589", "pure id re-mint", "-5.10", "-14.50", "1.70", "0.45", "0.20", "2", "-5.10", "-14.50",
                          "1.70", None, "1", "3")
    m = PG.SUCCESSOR_ADOPTED_RE.search(aether(AD_SPLIT))
    assert (m.group(3), m.group(9), m.group(13), m.group(14)) == ("successor", "0", "0.60", "2")


def test_an_adoption_moves_the_route_cluster_the_cause_reader_holds():
    sel = aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 588 (2 hops, approach (-4.90, -14.70, 1.70))")
    untagged = aether("GLOBAL: route invalidated — re-routed to cluster 589 (2 hops, approach (-5.10, -14.50, 1.70))")
    p = plan("Global", (0, 0, 1), (1, 0, 1), gain=5)
    live = PG.invalidation_causes(view([node(T0 + 1, "t"), sel, p, aether(AD_PURE), p, untagged, p]))
    assert [r["causes"] for r in live] == [["blocked"]], "589 (adopted) is re-selected: it was live"
    assert live[0]["old_cluster"] == 589
    gone = aether("GLOBAL: route invalidated — re-routed to cluster 600 (2 hops, approach (-5.10, -14.50, 1.70))")
    dead = PG.invalidation_causes(view([node(T0 + 1, "t"), sel, p, aether(AD_PURE), p, gone, p]))
    assert [r["causes"] for r in dead] == [["dissolved"]] and dead[0]["old_cluster"] == 589
    tagged = aether("GLOBAL: route invalidated — re-routed to cluster 600 (2 hops, approach (-5.10, -14.50, 1.70)); "
                    "cause: target cluster 589 dissolved or re-minted")
    t = PG.invalidation_causes(view([node(T0 + 1, "t"), sel, p, aether(AD_PURE), p, tagged, p]))
    assert t[0]["causes"] == ["dissolved"] and t[0]["contradiction"] is None
    away = aether("GLOBAL: route invalidated — re-routed to cluster 700 (2 hops, approach (3.00, 0.00, 1.70))")
    back = aether("GLOBAL: successor adopted: cluster 700 → cluster 588 (successor: approach (3.00, 1.00, 1.70) 1.00 m from "
                  "the old approach, centroid moved 0.90 m) — route kept (1 hops left, no select_route), goal (3.00, 1.00, "
                  "1.70); re-selection count 1 of 3 carried")
    late = PG.invalidation_causes(view([node(T0 + 1, "t"), sel, p, away, p, back, p]))
    assert [r["causes"] for r in late] == [["blocked"]], "588 named live (adopted) after the re-route"
    first = PG.invalidation_causes(view([node(T0 + 1, "t"), sel, p, away, p,
                                         aether(back.split("[AETHER] ")[1].replace("cluster 700 → cluster 588", "cluster 588 → cluster 701")), p]))
    assert [r["causes"] for r in first] == [["dissolved"]], "the DEAD target an adoption names first is never read live"


def test_a_stall_on_a_remint_cycle_still_reads_its_cluster_and_skip():
    ln = aether("GLOBAL: route stalled — skipping cluster 8 for 10 s (no 0.10 m progress toward the emission (6.00, 2.00, "
                "2.00) in 3.0 s, 4.00 m away; node 3 held 2 cycles; target re-minted this cycle — successor 9 skipped with "
                "it) — re-ranking")
    m = PG.STALL_RE.search(ln)
    assert (m.group(1), m.group(2)) == ("8", "10")
    assert PG.STALL_HELD_RE.search(ln) is not None

def _adopted(old, new, goal, approach=None, hops=2, count=1):
    ap = goal if approach is None else approach
    note = "" if approach is None else f", a shell-clear fallback {math.dist(goal, approach):.2f} m from the approach"
    return aether(f"GLOBAL: successor adopted: cluster {old} → cluster {new} (pure id re-mint: approach ({ap[0]:.2f}, "
                  f"{ap[1]:.2f}, {ap[2]:.2f}) 0.20 m from the old approach, centroid moved 0.10 m) — route kept ({hops} hops "
                  f"left, no select_route), goal ({goal[0]:.2f}, {goal[1]:.2f}, {goal[2]:.2f}){note}; re-selection count "
                  f"{count} of 3 carried")


def _stalled(cluster, successors=(), held=""):
    suffix = ""
    if successors:
        suffix = (f"; target re-minted this cycle — successor{'s' if len(successors) > 1 else ''} "
                  f"{', '.join(str(c) for c in successors)} skipped with it")
    return aether(f"GLOBAL: route stalled — skipping cluster {cluster} for 10 s (no 0.10 m progress toward the emission "
                  f"(6.00, 2.00, 2.00) in 3.0 s, 4.00 m away{held}{suffix}) — re-ranking")


def test_global_stall_watch_folds_a_remint_lineage_per_pocket():
    g = lambda y: (13.90, y, 2.30)  # noqa: E731 - the pocket's goal drifting south 0.2 m per re-mint
    lines = [node(T0 + 1, "t"),
             aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 50 (2 hops, approach (2.00, 2.00, 2.00))"),
             _stalled(50),
             node(T0 + 10, "t"),
             aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 0 (3 hops, approach (13.90, 5.90, 2.30))"),
             _adopted(0, 1, g(5.70)),
             _adopted(1, 8, g(5.10)),
             _stalled(8, successors=[9]),
             aether("WARN: GLOBAL re-route unroutable (clusters live, no route) — falling back to LOCAL; cause: target "
                    "cluster 8 dissolved or re-minted + forced by a stall"),
             aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 12 (3 hops, approach (13.90, 4.90, 2.30))"),
             _adopted(12, 13, g(4.70)),
             _stalled(13, successors=[14]),
             aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 20 (3 hops, approach (13.90, 4.50, 2.30))"),
             _stalled(20),
             aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 50 (2 hops, approach (2.00, 2.00, 2.00))"),
             _stalled(50)]
    sw = PG.global_stall_watch(view(lines), T0 + 5)
    assert (sw["stalls"], sw["clusters"], sw["max_per_cluster"]) == (4, [8, 13, 20, 50], 1)
    assert (sw["stalls_on_a_remint"], sw["max_per_pocket"]) == (2, 3)
    assert sw["pockets_repeated"] == [{"clusters": [0, 1, 8, 9, 12, 13, 14, 20], "stalls": 3, "goal": [13.9, 4.5, 2.3]}]
    rows = PG.h1b_rows(_metrics(global_stall_watch=sw))
    assert _status(rows, "GLOBAL stalls / clusters skipped / on a held node (S3-6)") == "WARN"
    whole = PG.global_stall_watch(view(lines), None)
    assert whole["stalls"] == 5
    assert whole["pockets_repeated"][1] == {"clusters": [50], "stalls": 2, "goal": [2.0, 2.0, 2.0]}
    far = lines[:-2] + [aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 30 (3 hops, approach (13.90, 2.90, 2.30))"),
                        _stalled(30)]
    assert PG.global_stall_watch(view(far), T0 + 5)["pockets_repeated"][0]["clusters"] == [0, 1, 8, 9, 12, 13, 14, 20]
    assert PG.global_stall_watch(view(far), T0 + 5)["max_per_pocket"] == 3
    split = [ln for ln in lines if "routing to cluster 20" not in ln and "cluster 20 for" not in ln]
    assert PG.global_stall_watch(view(split), T0 + 5)["max_per_pocket"] == 2
    by_id = [node(T0 + 10, "t"),
             aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 0 (3 hops, approach (13.90, 5.90, 2.30))"),
             _stalled(0, successors=[9]),
             aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 9 (3 hops, approach (13.90, 4.20, 2.30))"),
             _stalled(9)]
    sw = PG.global_stall_watch(view(by_id), T0 + 5)
    assert sw["max_per_pocket"] == 2 and sw["pockets_repeated"][0]["clusters"] == [0, 9]
    m = PG.STALL_SUCCESSORS_RE.search(_stalled(8, successors=[9, 11]))
    assert m.group(1) == "9, 11"


def test_route_goals_and_global_vertices_read_an_adoptions_goal():
    n = (6.00, 2.00, 2.30)
    lines = ([aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 7 (1 hops, approach (4.00, 2.00, 2.30))")]
             + _glob(T0 + 20, n) + [aether(AD_SPLIT)] + _glob(T0 + 21, (4.00, 2.60, 2.30)))
    v = view(lines)
    assert PG.route_goals(v) == [(4.0, 2.0, 2.3), (4.0, 2.6, 2.3)]
    assert PG.global_vertices(v) == [n]


def test_an_inferred_ban_on_an_adopted_goal_reads_kind_goal():
    goal = (4.00, 2.60, 2.30)
    lines = ([aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 7 (1 hops, approach (4.00, 2.00, 2.30))"),
              aether(AD_SPLIT)]
             + _glob(T0 + 20, goal) + _refuse(T0 + 21, goal))
    b = PG.global_ban_reading(view(lines), T0 + 10)
    assert [(e["tuple"], e["source"], e["kind"]) for e in b["events"]] == [(list(goal), "inferred", "goal")]
    assert b["banned_goals"] == [list(goal)] and b["banned_vertices"] == []


def test_global_episodes_follow_an_adoption_to_the_arrival():
    lines = [node(T0 + 10, "t"),
             aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 7 (1 hops, approach (4.00, 2.00, 2.30))"),
             plan("Global", (0, 0, 2.3), (4.0, 2.0, 2.3)),
             aether(AD_SPLIT),
             plan("Global", (2.0, 1.0, 2.3), (4.0, 2.6, 2.3)),
             aether("GLOBAL: arrived at cluster 12 — switching to LOCAL")]
    eps = PG.global_episodes(view(lines))
    assert len(eps) == 1
    assert (eps[0]["clusters"], eps[0]["end"], eps[0]["exit_cluster"]) == ([7, 12], "arrived", 12)


def test_ring_blocked_clusters_are_reported_never_read_by_the_d_gate():
    ring = ("GLOBAL emission suppressed 10 s: ENU=(10.00, 2.00, 2.00) — the pilot refused this node 2 (transient; "
            "never a ban) (the planner's leg reads clear) — re-routing")
    ringed = ("GLOBAL: cluster {c} ring-blocked at (15.10, 2.10, 2.30) — unscored only because of 10 s emission "
              "rings (transient refusals, never a ban); neutral: not counted toward retirement")
    lines = [node(T0 + 10, "t"), aether(ring), aether(ringed.format(c=7)), aether(ringed.format(c=7)),
             aether(ringed.format(c=3))]
    v = view(lines)
    bw = PG.global_ban_watch(v, T0 + 5, PG.retirements(v, T0 + 5))
    assert bw["ban_blocked_clusters"] == [] and bw["ring_blocked_clusters"] == [3, 7]
    assert bw["banned_tuples"] == 0 and bw["suppressed"] == 1
    assert PG.tokens_after(v, T0 + 5)["cluster_ring_blocked"] == 3
    rows = PG.h1b_rows(_metrics(global_ban_watch=bw))
    assert _status(rows, PG.BB_GATE_ROW) == "PASS"
    assert (_status(rows, PG.BB_LETTER_ROW), _status(rows, PG.BB_WATCH_ROW)) == ("INFO", "INFO")
    assert _status(rows, "GLOBAL bans / 10 s rings / passed through / repeat no-ops / ring-blocked / retired ban-blocked (S3-3)") == "INFO"


V3_BLOCKED = ("GLOBAL: cluster {c} ban-blocked at (-0.10, -9.90, 2.30) — anchorable only through banned GLOBAL tuples; not "
              "counted toward retirement (retires after 10 ban-blocked ranks spanning {s} s)")
V3_RETIRED = ("cluster retired: {r} {k} consecutive ranks at (-1.10, -6.30, 2.30) — cluster {c} leaves GLOBAL ranking (bounded "
              "fate; a DONE with retired > 0 is NOT completion evidence)")
V3_RINGED = ("GLOBAL: cluster {c} ring-blocked at (-0.10, -9.90, 2.30) — unscored only because of 10 s emission rings "
             "(transient refusals, never a ban); neutral: not counted toward retirement")
V3_BAN_NODE = ("GLOBAL emission banned: ENU=({x}, 3.51, 1.82) — the pilot refused this node {n} for good (final); never "
               "emitted again this flight, it stays a routing vertex (the planner's leg reads clear); exempt from graph "
               "spacing (a replacement mints >= 3 cells away)")
V3_BAN_GOAL = ("GLOBAL emission banned: ENU=(-15.30, -16.10, 2.30) — the pilot refused this goal for good (final); never "
               "emitted again this flight, it stays a routing vertex (first blocking cell (-77, -81, 11))")
V3_REPLACED = ("GLOBAL: banned node {b} replaced by node {w} at (-2.10, 3.50, 1.90) (minted, legs clear R+1, 0.51 m from it) "
               "in {site} — its pass-through leg node 5 → node 1 is refused (first blocking cell (-13, 10, 9))")
V3_L2G = "LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster {c} (1 hops, approach (19.90, -14.70, 2.30))"
V3_REROUTE = ("GLOBAL: route invalidated — re-routed to cluster {c} (3 hops, approach (0.50, 0.30, 3.10)); cause: target "
              "cluster {d} dissolved or re-minted")
V3_DONE = ("LOCAL → DONE: streak 179 ≥ 3 and no live unretired clusters (live=4 retired=4) — hovering at current pose; "
           "reversible: a new live cluster or feasible gain ≥ 50 wakes to LOCAL — retired clusters remain — NOT completion "
           "evidence")


def _bb(c, s=60):
    return aether(V3_BLOCKED.format(c=c, s=s))


def _ban_node(n, x="-2.60"):
    return aether(V3_BAN_NODE.format(n=n, x=x))


def _replaced(b, w=17, site="the ranking"):
    return aether(V3_REPLACED.format(b=b, w=w, site=site))


def _spells(body, t_end=None):
    v = view([node(T0 + 1, "t"), _bb(1),
              node(T0 + 10, "t"), _ban_node(4)] + body)
    out = PG.ban_blocked_spells(v, T0 + 5, t_end)
    return [(s["cluster"], s["start_rel"], s["length_s"], s["closure"], s["over"]) for s in out["spells"]], out["contradictions"]


@pytest.mark.parametrize("body,t_end,want", [
    ([_bb(7), node(T0 + 20, "t"), aether(V3_L2G.format(c=7))], None, [(7, 5.0, 10.0, "scored", False)]),
    ([_bb(7), node(T0 + 21, "t"), aether(V3_REROUTE.format(c=7, d=364))], None, [(7, 5.0, 11.0, "scored", False)]),
    ([_bb(7), node(T0 + 22, "t"), aether(V3_RINGED.format(c=7))], None, [(7, 5.0, 12.0, "ring", False)]),
    ([_bb(7), node(T0 + 20, "t"), _bb(7)], T0 + 30, [(7, 5.0, 10.0, "reopened", False), (7, 15.0, 10.0, "open", False)]),
    ([_bb(7), node(T0 + 40, "t"), aether(V3_RETIRED.format(r="ban-blocked", k=171, c=7))], None, [(7, 5.0, 30.0, "retired", True)]),
    ([_bb(7), node(T0 + 23, "t"), aether(V3_RETIRED.format(r="shell-blocked", k=10, c=7))], None,
     [(7, 5.0, 13.0, "retired-other", False)]),
    ([_bb(7), node(T0 + 23, "t"), aether(LG_RETIRED.replace("cluster 988", "cluster 7"))], None,
     [(7, 5.0, 13.0, "retired-other", False)]),
    ([_bb(7), node(T0 + 23, "t"), aether(LG_RETIRED_NEIGHBOUR.replace("cluster 989", "cluster 7"))], None,
     [(7, 5.0, 13.0, "retired-other", False)]),
    ([_bb(7), node(T0 + 23, "t"), aether(LG_STALL_RETIRED.replace("clusters 41, 42", "clusters 41, 7"))], None,
     [(7, 5.0, 13.0, "retired-other", False)]),
    ([_bb(588), node(T0 + 24, "t"), aether(AD_PURE)], None, [(588, 5.0, 14.0, "dead", False)]),
    ([_bb(7), node(T0 + 25, "t"), aether(V3_REROUTE.format(c=9, d=7))], None, [(7, 5.0, 15.0, "dead", False)]),
    ([_bb(7), _bb(8), node(T0 + 26, "t"), aether(V3_DONE)], None, [(7, 5.0, 16.0, "done", False), (8, 5.0, 16.0, "done", False)]),
    ([_bb(7), node(T0 + 16.3, "t"), _replaced(4)], None, [(7, 5.0, 6.3, "bridged", False)]),
    ([_bb(7)], T0 + 70.01, [(7, 5.0, 60.01, "open", True)]),
    ([_bb(7)], T0 + 70.0, [(7, 5.0, 60.0, "open", False)]),
    ([_bb(7), node(T0 + 33, "t")], None, [(7, 5.0, 23.0, "open", False)]),
])
def test_v3_a_ban_blocked_spell_closes_on_the_first_line_that_proves_it_over(body, t_end, want):
    spells, contra = _spells(body, t_end)
    assert spells == want
    assert contra == []


def test_v3_the_bridge_inference_needs_every_final_banned_node_replaced_in_the_ranking_since_the_spell_began():
    two = [_ban_node(6, x="-4.61"), _bb(7), node(T0 + 12, "t"), _replaced(4)]
    assert _spells(two, T0 + 30)[0] == [(7, 5.0, 20.0, "open", False)]
    assert _spells(two + [node(T0 + 14, "t"), _replaced(6, w=15)], T0 + 30)[0] == [(7, 5.0, 4.0, "bridged", False)]
    assert _spells([_bb(7), node(T0 + 12, "t"), _replaced(4, site="the route")], T0 + 30)[0] == [(7, 5.0, 20.0, "open", False)]
    assert _spells([_replaced(4), _bb(7)], T0 + 30)[0] == [(7, 5.0, 20.0, "open", False)]
    pre = [_ban_node(6, x="-4.61"), _replaced(4), _bb(7), node(T0 + 12, "t"), _replaced(6, w=15)]
    assert _spells(pre, T0 + 30)[0] == [(7, 5.0, 20.0, "open", False)]
    during = [_bb(7), node(T0 + 12, "t"), _ban_node(6, x="-4.61"), node(T0 + 13, "t"), _replaced(4)]
    assert _spells(during, T0 + 30)[0] == [(7, 5.0, 20.0, "open", False)]
    assert _spells(during + [node(T0 + 15, "t"), _replaced(6, w=15)], T0 + 30)[0] == [(7, 5.0, 5.0, "bridged", False)]
    v = view([node(T0 + 10, "t"), aether(V3_BAN_GOAL), _bb(7), node(T0 + 12, "t"), _replaced(4)])
    out = PG.ban_blocked_spells(v, T0 + 5, T0 + 30)
    assert [(s["cluster"], s["closure"]) for s in out["spells"]] == [(7, "open")]
    same = [_bb(7), node(T0 + 12, "t"), _replaced(4), _bb(8)]
    assert _spells(same, T0 + 30)[0] == [(7, 5.0, 2.0, "bridged", False), (8, 7.0, 18.0, "open", False)]
    sel = aether(V3_REROUTE.format(c=7, d=364))
    assert _spells([_bb(7), node(T0 + 12, "t"), _replaced(4), sel], T0 + 30)[0] == [(7, 5.0, 2.0, "scored", False)]
    later = [_bb(7), node(T0 + 12, "t"), _replaced(4), plan("Global", (0, 0, 2), (1, 0, 2)), node(T0 + 13, "t"), sel]
    assert _spells(later, T0 + 30)[0] == [(7, 5.0, 2.0, "bridged", False)]


def test_v3_a_retirement_after_a_bridge_contradicts_the_inference_and_the_spell_runs_to_it():
    body = [_bb(7), node(T0 + 18, "t"), _replaced(4), node(T0 + 80, "t"), aether(V3_RETIRED.format(r="ban-blocked", k=171, c=7))]
    spells, contra = _spells(body)
    assert spells == [(7, 5.0, 70.0, "retired", True)]
    assert contra == [{"cluster": 7, "bridged_rel": 13.0, "retired_rel": 75.0}]
    body = [_bb(7), node(T0 + 18, "t"), _replaced(4), node(T0 + 19, "t"), _bb(7), node(T0 + 80, "t"),
            aether(V3_RETIRED.format(r="ban-blocked", k=171, c=7))]
    spells, contra = _spells(body)
    assert spells == [(7, 5.0, 8.0, "bridged", False), (7, 14.0, 61.0, "retired", True)]
    assert contra == []
    v = view([node(T0 + 1, "t"), _bb(7), node(T0 + 80, "t"), aether(V3_RETIRED.format(r="ban-blocked", k=12, c=7))])
    out = PG.ban_blocked_spells(v, T0 + 5)
    assert [(s["cluster"], s["start_rel"], s["length_s"], s["closure"], s["over"]) for s in out["spells"]] == [
        (7, None, None, "retired", True)]


def test_v3_the_bound_is_the_planners_own_number_on_its_ban_blocked_line():
    short = [aether(V3_BLOCKED.format(c=7, s=30)), node(T0 + 40.01, "t"), aether(V3_L2G.format(c=7))]
    assert _spells(short)[0] == [(7, 5.0, 30.01, "scored", True)]
    assert _spells(short[:1] + [node(T0 + 40, "t"), aether(V3_L2G.format(c=7))])[0] == [(7, 5.0, 30.0, "scored", False)]
    bare = aether("GLOBAL: cluster 7 ban-blocked at (-0.10, -9.90, 2.30)")
    v = view([node(T0 + 10, "t"), bare])
    assert PG.ban_blocked_spells(v, T0 + 5, T0 + 70.01)["spells"][0]["bound_s"] == PG.BAN_BLOCKED_RETIRE_S == 60.0


def test_v3_the_planners_bound_reaches_the_summary_and_the_gate_rows_value():
    lines = [node(T0 + 1, "t"), _bb(9, s=30),
             node(T0 + 10, "t"), aether(V3_RETIRED.format(r="ban-blocked", k=12, c=9)), _bb(7, s=30)]
    v = view(lines)
    bw = PG.global_ban_watch(v, T0 + 5, PG.retirements(v, T0 + 5), t_end=T0 + 30)
    assert bw["ban_blocked_bound_s"] == 30.0
    assert [s[3] for s in bw["spells"]] == ["retired", "open"]
    gate = next(r for r in PG.h1b_rows(_metrics(global_ban_watch=bw)) if r.gate == PG.BB_GATE_ROW)
    assert gate.value["bound_s"] == 30.0 and gate.status == "FAIL"
    assert next(r for r in PG.h1b_rows(_metrics()) if r.gate == PG.BB_GATE_ROW).value["bound_s"] == 60.0


V3_UNROUTABLE = "WARN: low-gain streak 3 ≥ 3 but routing unroutable (clusters live, no route) — staying LOCAL"
V3_NO_START = ("route start: none flyable — none of the 8 nearest graph nodes has a corridor-clear leg from the drone at "
               "(0.07, 0.29, 1.03); ranking reads Unroutable, no cluster skip counted")
TEN_IN_8S = (0, 1, 2, 3, 4, 5, 6, 7, 7.5, 8)


def _ranked(*ages, at=T0 + 10):
    out = []
    for a in ages:
        out += [node(at + a, "t"), aether(V3_UNROUTABLE)]
    return out


def _reopen(age, at=T0 + 10):
    return [node(at + age, "t"), _bb(7), aether(V3_UNROUTABLE)]


_RETIRE_RULE_CASES = [
    ([_bb(7)] + _ranked(*TEN_IN_8S) + _reopen(61.6), T0 + 80,
     [(7, 5.0, 8.0, "retire-rule", False), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S[:9]) + _reopen(61.6), T0 + 80,
     [(7, 5.0, 61.6, "reopened", True), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S[:9], 58.9) + _reopen(61.6), T0 + 80,
     [(7, 5.0, 58.9, "retire-rule", False), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S[:9], 59.0) + _reopen(61.6), T0 + 80,
     [(7, 5.0, 61.6, "reopened", True), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S, 60.5) + _reopen(61.6), T0 + 80,
     [(7, 5.0, 60.5, "retire-rule", False), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S) + _reopen(61.0), T0 + 80,
     [(7, 5.0, 8.0, "retire-rule", False), (7, 66.0, 9.0, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S) + _reopen(60.9), T0 + 80,
     [(7, 5.0, 60.9, "reopened", True), (7, 65.9, 9.1, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S[:3]) + [node(T0 + 13, "t"), _stalled(7)] + _ranked(*TEN_IN_8S[3:]) + _reopen(61.6),
     T0 + 80, [(7, 5.0, 61.6, "reopened", True), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S[:3]) + [node(T0 + 13, "t"), _stalled(9)] + _ranked(*TEN_IN_8S[3:]) + _reopen(61.6),
     T0 + 80, [(7, 5.0, 8.0, "retire-rule", False), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S[:3]) + [node(T0 + 13, "t"), _stalled(9, successors=(7,))] + _ranked(*TEN_IN_8S[3:])
     + _reopen(61.6), T0 + 80, [(7, 5.0, 61.6, "reopened", True), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(0) + [node(T0 + 11, "t"), _stalled(7)] + _ranked(11.5, 12.5, 13, 14, 15, 16, 17, 18, 19.5)
     + _reopen(61.6), T0 + 80, [(7, 5.0, 61.6, "reopened", True), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(0) + [node(T0 + 11, "t"), _stalled(7)] + _ranked(12.1, 12.5, 13, 14, 15, 16, 17, 18, 19.5)
     + _reopen(61.6), T0 + 80, [(7, 5.0, 19.5, "retire-rule", False), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S[:4]) + [node(T0 + 14, "t"), aether(V3_NO_START), aether(V3_UNROUTABLE)]
     + _ranked(*TEN_IN_8S[5:]) + _reopen(61.6), T0 + 80, [(7, 5.0, 61.6, "reopened", True), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S[:4]) + [node(T0 + 14, "t"), aether(V3_NO_START), aether(V3_UNROUTABLE)]
     + _ranked(*TEN_IN_8S[5:], 8.5) + _reopen(61.6), T0 + 80,
     [(7, 5.0, 8.5, "retire-rule", False), (7, 66.6, 8.4, "open", False)]),
    ([aether(V3_BLOCKED.format(c=7, s=60).replace("after 10 ban-blocked", "after 5 ban-blocked"))] + _ranked(0, 1, 2, 3, 4)
     + _reopen(61.6), T0 + 80, [(7, 5.0, 4.0, "retire-rule", False), (7, 66.6, 8.4, "open", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S, 65), T0 + 80, [(7, 5.0, 8.0, "retire-rule", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S), T0 + 80, [(7, 5.0, 70.0, "open", True)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S, 75), T0 + 80, [(7, 5.0, 70.0, "open", True)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S, 61.5) + [node(T0 + 130, "t"), aether(V3_DONE)], None, [(7, 5.0, 8.0, "retire-rule", False)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S) + [node(T0 + 71.6, "t"), aether(V3_RETIRED.format(r="ban-blocked", k=10, c=7)),
                                       aether(V3_UNROUTABLE)], None, [(7, 5.0, 61.6, "retired", True)]),
    ([_bb(7)] + _ranked(*TEN_IN_8S) + [node(T0 + 70.5, "t"), aether(V3_L2G.format(c=7))] + _ranked(62), None,
     [(7, 5.0, 60.5, "scored", True)]),
]


@pytest.mark.parametrize("body,t_end,want", _RETIRE_RULE_CASES)
def test_v3_the_planners_retirement_rule_closes_a_spell_read_past_the_bound_within_it(body, t_end, want):
    spells, contra = _spells(body, t_end)
    assert spells == want
    assert contra == []


def test_v3_a_retire_rule_spell_keeps_its_late_reading_beside_it():
    lines = [node(T0 + 10, "t"), _ban_node(4), _bb(7)] + _ranked(*TEN_IN_8S, 61.5) + [node(T0 + 130, "t"), aether(V3_DONE)]
    v = view(lines)
    sp = PG.ban_blocked_spells(v, T0 + 5)["spells"]
    assert [(s["closure"], s["length_s"], s["read_closure"], s["read_length_s"], s["over"]) for s in sp] == [
        ("retire-rule", 8.0, "done", 120.0, False)]
    bw = PG.global_ban_watch(v, T0 + 5, PG.retirements(v, T0 + 5), t_end=T0 + 140)
    assert (bw["spells"], bw["spells_over_bound"], bw["spells_transient"]) == ([[7, 5.0, 8.0, "retire-rule"]], [], 1)
    assert bw["spells_retire_rule"] == [[7, 5.0, "done", 120.0]]
    rows = PG.h1b_rows(_metrics(global_ban_watch=bw))
    assert (_status(rows, PG.BB_GATE_ROW), _status(rows, PG.BB_WATCH_ROW)) == ("PASS", "INFO")
    assert next(r.value for r in rows if r.gate == PG.BB_WATCH_ROW)["retire_rule"] == [[7, 5.0, "done", 120.0]]


def test_v3_the_bridge_inference_never_closes_a_spell_inside_a_final_tuples_keep_out():
    assert PG.V3_BRIDGE_KEEPOUT_M == 2.39

    def goal(x, y, z):
        return aether(V3_BAN_GOAL.replace("(-15.30, -16.10, 2.30)", f"({x:.2f}, {y:.2f}, {z:.2f})"))

    bridge = [node(T0 + 12, "t"), _replaced(4)]
    assert _spells([goal(-0.10, -7.52, 2.30), _bb(7)] + bridge, T0 + 30)[0] == [(7, 5.0, 20.0, "open", False)]
    assert _spells([goal(-0.10, -7.50, 2.30), _bb(7)] + bridge, T0 + 30)[0] == [(7, 5.0, 2.0, "bridged", False)]
    assert _spells([_bb(7), node(T0 + 11, "t"), goal(-1.10, -9.40, 1.90)] + bridge, T0 + 30)[0] == [(7, 5.0, 20.0, "open", False)]
    near_node = [_ban_node(6, x="-0.10").replace("3.51, 1.82", "-8.40, 2.30"), _bb(7), node(T0 + 12, "t"), _replaced(4),
                 _replaced(6, w=15)]
    assert _spells(near_node, T0 + 30)[0] == [(7, 5.0, 20.0, "open", False)]
    brake = aether("GLOBAL emission banned: ENU=(0.90, -9.90, 2.30) — the pilot refused this brake target for good (final); "
                   "never emitted again this flight, it stays a routing vertex (first blocking cell (-52, 81, 13))")
    assert _spells([brake, _bb(7)] + bridge, T0 + 30)[0] == [(7, 5.0, 20.0, "open", False)]
    ring = aether("GLOBAL emission suppressed 10 s: ENU=(-0.10, -9.40, 2.30) — the pilot refused this goal (transient; never "
                  "a ban) (the planner's leg reads clear)")
    assert _spells([ring, _bb(7)] + bridge, T0 + 30)[0] == [(7, 5.0, 2.0, "bridged", False)]
    bare = aether("GLOBAL: cluster 7 ban-blocked")
    assert _spells([bare] + bridge, T0 + 30)[0] == [(7, 5.0, 20.0, "open", False)]


def _bw(**over):
    b = dict(_metrics()["global_ban_watch"])
    b.update(over)
    return b


def test_v3_the_gate_reads_retirements_and_spells_over_the_bound_the_letter_and_the_watch_sit_beside_it():
    transient = _bw(ban_blocked_clusters=[108, 120, 134],
                    spells=[[108, 92.15, 6.3, "bridged"], [120, 92.15, 6.3, "bridged"], [134, 92.15, 6.3, "scored"]],
                    spells_over_bound=[], spells_transient=3, spells_by_closure={"bridged": 2, "scored": 1},
                    spell_contradictions=[])
    rows = PG.h1b_rows(_metrics(global_ban_watch=transient))
    assert _status(rows, PG.BB_GATE_ROW) == "PASS"
    assert _status(rows, PG.BB_LETTER_ROW) == "WARN"
    assert next(r.value for r in rows if r.gate == PG.BB_LETTER_ROW) == [108, 120, 134]
    assert _status(rows, PG.BB_WATCH_ROW) == "WARN"
    proven = _bw(ban_blocked_clusters=[134], spells=[[134, 92.15, 6.3, "scored"]], spells_over_bound=[], spells_transient=1,
                 spells_by_closure={"scored": 1}, spell_contradictions=[])
    rows = PG.h1b_rows(_metrics(global_ban_watch=proven))
    assert (_status(rows, PG.BB_GATE_ROW), _status(rows, PG.BB_LETTER_ROW), _status(rows, PG.BB_WATCH_ROW)) == ("PASS", "WARN", "INFO")
    opened = _bw(ban_blocked_clusters=[7], spells=[[7, 100.0, 20.0, "open"]], spells_over_bound=[], spells_transient=0,
                 spells_by_closure={"open": 1}, spell_contradictions=[])
    rows = PG.h1b_rows(_metrics(global_ban_watch=opened))
    assert (_status(rows, PG.BB_GATE_ROW), _status(rows, PG.BB_WATCH_ROW)) == ("PASS", "WARN")
    contra = _bw(ban_blocked_clusters=[7], spells=[[7, 5.0, 70.0, "retired"]], spells_over_bound=[[7, 5.0, 70.0, "retired"]],
                 spells_transient=0, spells_by_closure={"retired": 1}, retired_ban_blocked=[7],
                 spell_contradictions=[{"cluster": 7, "bridged_rel": 13.0, "retired_rel": 75.0}])
    rows = PG.h1b_rows(_metrics(global_ban_watch=contra))
    assert (_status(rows, PG.BB_GATE_ROW), _status(rows, PG.BB_WATCH_ROW)) == ("FAIL", "WARN")
    retired_only = _bw(retired_ban_blocked=[85])
    assert _status(PG.h1b_rows(_metrics(global_ban_watch=retired_only)), PG.BB_GATE_ROW) == "FAIL"
    rows = PG.h1b_rows(_metrics())
    assert (_status(rows, PG.BB_GATE_ROW), _status(rows, PG.BB_LETTER_ROW), _status(rows, PG.BB_WATCH_ROW)) == ("PASS", "INFO", "INFO")
    for row in (PG.BB_GATE_ROW, PG.BB_LETTER_ROW, PG.BB_WATCH_ROW):
        assert _status(PG.h1b_rows(_metrics(global_ban_watch=None)), row) == "NA"


def test_v3_global_ban_watch_carries_the_spells_relative_to_liftoff_and_the_end_stamp():
    lines = [node(T0 + 10, "t"), _ban_node(4), _bb(7), _bb(8), _bb(9),
             node(T0 + 16.3, "t"), _replaced(4), node(T0 + 17, "t"), aether(V3_REROUTE.format(c=9, d=364)),
             node(T0 + 20, "t"), _bb(11)]
    v = view(lines)
    bw = PG.global_ban_watch(v, T0 + 5, PG.retirements(v, T0 + 5), t_end=T0 + 90)
    assert bw["ban_blocked_clusters"] == [7, 8, 9, 11]
    assert bw["spells"] == [[7, 5.0, 6.3, "bridged"], [8, 5.0, 6.3, "bridged"], [9, 5.0, 7.0, "scored"], [11, 15.0, 70.0, "open"]]
    assert bw["spells_over_bound"] == [[11, 15.0, 70.0, "open"]]
    assert (bw["spells_transient"], bw["spells_by_closure"], bw["spell_contradictions"]) == (
        3, {"bridged": 2, "scored": 1, "open": 1}, [])
    assert _status(PG.h1b_rows(_metrics(global_ban_watch=bw)), PG.BB_GATE_ROW) == "FAIL"
    bw = PG.global_ban_watch(v, T0 + 5, PG.retirements(v, T0 + 5))
    assert bw["spells"][-1] == [11, 15.0, 0.0, "open"] and bw["spells_over_bound"] == []


def test_v3_run_metrics_runs_an_open_spell_to_the_verdicts_end(tmp_path):
    lines = [pilot(T0, "aether_pilot up (namespace=drone_1, drone_id=1, target_sys_id=2)"),
             node(T0, "AETHER ready. Waiting for /odom and /cloud..."),
             node(T0 + 10, "t"), _ban_node(4), _bb(7), node(T0 + 20, "t")]
    (tmp_path / "launch.log").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (tmp_path / "verdict.json").write_text(json.dumps({"t0": T0, "lifecycle": {"liftoff_t": T0 + 5}, "end_t": T0 + 90,
                                                       "end_reason": {"reason": "cap"}}), encoding="utf-8")
    m = PG.run_metrics(str(tmp_path), use_bag=False)
    assert m["global_ban_watch"]["spells"] == [[7, 5.0, 80.0, "open"]]
    assert _status(PG.h1b_rows(dict(_metrics(), global_ban_watch=m["global_ban_watch"])), PG.BB_GATE_ROW) == "FAIL"


def _registered(enu):
    return aether(f"GLOBAL emission banned: ENU=({enu[0]:.2f}, {enu[1]:.2f}, {enu[2]:.2f}) — the pilot refused this "
                  "node 3 for good (final); never emitted again this flight, it stays a routing vertex "
                  "(the planner's leg reads clear)")


def test_post_ban_emissions_count_from_the_planners_registration_within_the_drain_race():
    race = (_glob(T0 + 20, A) + _refuse(T0 + 20.2, A) + _glob(T0 + 20.3, A)
            + [_registered(A)] + _glob(T0 + 20.6, B) + _glob(T0 + 20.9, C))
    b = PG.global_ban_reading(view(race), T0 + 10)
    assert b["emissions_after_ban"] == 0
    assert b["events"][0]["counted_from"] == "registration"
    rows = PG.h1b_rows(_metrics(refusals=PG.refusal_accounting(view(race), T0 + 10)))
    assert _status(rows, "0 emissions of a banned tuple after its ban") == "PASS"
    two = (_glob(T0 + 20, A) + _refuse(T0 + 20.2, A) + _glob(T0 + 20.3, A) + _glob(T0 + 20.6, A)
           + [_registered(A)] + _glob(T0 + 20.9, B))
    assert PG.global_ban_reading(view(two), T0 + 10)["emissions_after_ban"] == 0, "two cycles late: still the race"
    again = race + _glob(T0 + 21.2, A)
    b = PG.global_ban_reading(view(again), T0 + 10)
    assert b["emissions_after_ban"] == 1, "a re-emission after the registration counts"
    rows = PG.h1b_rows(_metrics(refusals=PG.refusal_accounting(view(again), T0 + 10)))
    assert _status(rows, "0 emissions of a banned tuple after its ban") == "FAIL"
    never = _glob(T0 + 20, A) + _refuse(T0 + 20.2, A) + _glob(T0 + 20.3, A) + _glob(T0 + 20.6, B)
    b = PG.global_ban_reading(view(never), T0 + 10)
    assert (b["emissions_after_ban"], b["events"][0]["counted_from"]) == (1, "refusal")
    late = (_glob(T0 + 20, A) + _refuse(T0 + 20.2, A) + _glob(T0 + 20.3, A) + _glob(T0 + 20.6, A)
            + _glob(T0 + 20.9, A) + [_registered(A)])
    b = PG.global_ban_reading(view(late), T0 + 10)
    assert (b["emissions_after_ban"], b["events"][0]["counted_from"]) == (3, "refusal"), "beyond the race bound"
    other = _glob(T0 + 20, A) + _refuse(T0 + 20.2, A) + _glob(T0 + 20.3, A) + [_registered(B)] + _glob(T0 + 20.6, C)
    assert PG.global_ban_reading(view(other), T0 + 10)["emissions_after_ban"] == 1


def test_global_stall_watch_reads_the_s36_token_after_liftoff():
    stalled = ("GLOBAL: route stalled — skipping cluster {c} for 10 s (no 0.10 m progress toward the emission "
               "(-2.70, 3.89, 2.37) in 3.0 s, {d} m away{held}) — re-ranking")
    lines = [node(T0 + 1, "t"),
             aether(stalled.format(c=3, d="4.00", held="")),
             aether("graph segment re-preferred: 1→2 (the corridor rule clears it from node 1 again)"),
             node(T0 + 10, "t"),
             aether(stalled.format(c=9, d="0.02", held="; node 4 held 12 cycles; segment 4→5 demoted")),
             aether(stalled.format(c=7, d="9.31", held="")),
             aether(stalled.format(c=9, d="0.03", held="; node 4 held 9 cycles")),
             aether("graph segment re-preferred: 4→5 (the corridor rule clears it from node 4 again)"),
             aether(stalled.format(c=9, d="1.20", held=""))]
    v = view(lines)
    assert PG.global_stall_watch(v, T0 + 5) == {"stalls": 4, "clusters": [7, 9], "max_per_cluster": 3,
                                                "on_held_node": 2, "segments_demoted": 1,
                                                "segments_re_preferred": 1, "stalls_on_a_remint": 0,
                                                "max_per_pocket": 3,
                                                "pockets_repeated": [{"clusters": [9], "stalls": 3, "goal": None}]}
    LL = PG.LL
    frozen = [n for n in dir(LL) if n.endswith("_RE") and not n.startswith("_") and hasattr(getattr(LL, n), "search")]
    assert "ROUTE_INVAL_RE" in frozen and "BACKSTOP_RE" in frozen
    for ln in (lines[4], lines[7]):
        assert [n for n in frozen if getattr(LL, n).search(ln)] == []
    after = PG.tokens_after(v, T0 + 5)
    assert after["route_stalled"] == 4 and after["graph_segment_repreferred"] == 1
    assert PG.global_stall_watch(view([node(T0, "t")]), T0) == {"stalls": 0, "clusters": [], "max_per_cluster": 0,
                                                                 "on_held_node": 0, "segments_demoted": 0,
                                                                 "segments_re_preferred": 0, "stalls_on_a_remint": 0,
                                                                 "max_per_pocket": 0, "pockets_repeated": []}


def test_reselect_backstop_row_reads_the_judges_backstop_token_after_liftoff():
    line = ("WARN: backstop \u2014 cluster 286 re-selected 3x without arrival (any order); "
            "skipping it for the id's lifetime and re-ranking")
    v = view([node(T0 + 1, "t"), aether(line), node(T0 + 10, "t"), aether(line), aether(line)])
    assert PG.LL.BACKSTOP_RE.search(line)
    assert PG.tokens_after(v, T0 + 5)["backstop"] == 2
    row = "RESELECT_CAP lifetime skips (S3-5: any order)"
    assert _status(PG.h1b_rows(_metrics(tokens_after_liftoff={"backstop": 2})), row) == "INFO"
    assert next(r.value for r in PG.h1b_rows(_metrics(tokens_after_liftoff={"backstop": 2})) if r.gate == row) == 2
    assert _status(PG.h1b_rows(_metrics()), row) == "NA"


def test_retirements_are_matched_to_flagged_regions_in_the_world_frame():
    flagged = [{"name": "slot", "bbox_lo": [-18.0, -6.6, 1.1], "bbox_hi": [-17.8, -5.5, 3.5]}]
    retired = [{"cluster": 1, "reason": "shell-blocked", "approach": [-15.4, -6.3, 2.3]},
               {"cluster": 2, "reason": "shell-blocked", "approach": [-10.0, -6.3, 2.3]}]
    hits = PG.retirements_at_flagged(retired, (-2.33, 0.09, -0.01), flagged, [])
    assert [h["cluster"] for h in hits] == [1] and hits[0]["region"] == "slot"
    assert PG.retirements_at_flagged(retired, None, flagged, []) == []
    assert PG.retirements_at_flagged(retired, (-2.33, 0.09, -0.01), flagged, None)[0]["partition_side"] == "unknown"


U3_SLOT = {"name": "(5.7,11.9)", "class": "BLOCKING", "bbox_lo": [5.7, 11.5, 1.1], "bbox_hi": [5.7, 12.3, 3.5]}
PART_V_S = (5.0, 5.2, -1.99995, 18.19715)


def test_u3_matcher_tests_the_flagged_box_on_the_same_side_of_every_partition():
    r1 = [{"cluster": 349, "reason": "shell-blocked", "approach": [7.3, 10.7, 2.1]},
          {"cluster": 533, "reason": "shell-blocked", "approach": [8.5, 12.5, 2.3]}]
    r2 = [{"cluster": 355, "reason": "shell-blocked", "approach": [8.3, 12.5, 2.3]}]
    off1, off2 = (-2.51, 0.08, -0.01), (-2.63, -0.27, -0.01)
    parts = [PART_V_S, (-5.2, -5.0, -18.19715, 1.99995)]
    assert [h["cluster"] for h in PG.retirements_at_flagged(r1, off1, [U3_SLOT], parts)] == [533]
    assert [h["cluster"] for h in PG.retirements_at_flagged(r2, off2, [U3_SLOT], parts)] == [355]
    assert [h["cluster"] for h in PG.retirements_at_flagged(r1, off1, [U3_SLOT], [])] == [349, 533]
    lo, hi = U3_SLOT["bbox_lo"], U3_SLOT["bbox_hi"]
    assert PG.DR.separated_by_partition((4.79, 10.78), lo, hi, [PART_V_S])
    assert not PG.DR.separated_by_partition((5.25, 12.0), lo, hi, [PART_V_S])
    assert not PG.DR.separated_by_partition((5.7, 12.0), lo, hi, [PART_V_S])
    assert not PG.DR.separated_by_partition((4.8, 19.0), [5.7, 18.5], [5.7, 18.9], [PART_V_S])
    assert not PG.DR.separated_by_partition((4.8, 18.3), [5.7, 17.0], [5.7, 19.0], [PART_V_S])
    assert PG.DR.separated_by_partition((5.0, 12.0), lo, hi, [PART_V_S])
    assert PG.DR.separated_by_partition((5.2, 10.0), [5.2, 11.5], [5.7, 12.3], [PART_V_S])


def _arm(c, approach=(1.0, 2.0, 2.3)):
    return aether(f"LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster {c} (2 hops, approach "
                  f"({approach[0]:.2f}, {approach[1]:.2f}, {approach[2]:.2f}))")


def _reroute(c, approach=(1.0, 2.0, 2.3)):
    return aether(f"GLOBAL: route invalidated — re-routed to cluster {c} (1 hops, approach "
                  f"({approach[0]:.2f}, {approach[1]:.2f}, {approach[2]:.2f}))")


def _gain_exit(c):
    return aether(f"GLOBAL → LOCAL: gain recovered — best feasible gain 120 ≥ 50 on 6 consecutive GLOBAL cycles (≥ 6), "
                  f"3.10 m from where this GLOBAL episode armed at (0.00, 0.00, 2.00) (≥ 2.50 m); route to cluster {c} "
                  f"dropped, no visit recorded")


_RING_REL = "LOCAL: commit released (pilot refused) target=(4.10, 0.10, 2.05) after 1.05 s at 3.20 m — ring-suppressed 10 s"
_STALL_CAP = ("WARN: local commit stalled — 3 stall abandons this LOCAL episode (cap 3); LOCAL treated as all-blocked "
              "(best_gain 0) until a mode transition")
_STALLED_REL = ("LOCAL: commit released (stalled) target=(-3.90, 0.10, 0.10) after 6.30 s at 4.00 m — ring-suppressed 10 s "
                "(stall abandon {k}/3); pivot pause 6.30 s (cap 3.0 s: lapsed)")
_ARRIVED = "GLOBAL: arrived at cluster {c} — switching to LOCAL"
_UNROUTABLE = "WARN: GLOBAL re-route unroutable (clusters live, no route) — falling back to LOCAL"


def _gplans(t, xs):
    out = []
    for k, x in enumerate(xs):
        out += [node(t + k, "tick"), plan("Global", (x, 0.0, 2.0), (9.0, 0.0, 2.0))]
    return out


def _lplan(t):
    return [node(t, "tick"), plan("Local", (0.0, 0.0, 2.0), (1.0, 0.0, 2.0), committed=0.0)]


def test_gain_exit_watch_reads_the_episodes_arming_causes_metres_and_per_cluster():
    abandons = [aether(_STALLED_REL.format(k=k)) for k in (1, 2, 3)]
    lines = (_lplan(T0 + 1) + [aether(_STALL_CAP)] + [node(T0 + 2, "t"), _arm(5)] + _gplans(T0 + 3, [0.0])
             + [aether(_ARRIVED.format(c=5))]
             + _lplan(T0 + 20) + abandons + [aether(_STALL_CAP)] + [node(T0 + 21, "t"), _arm(7)] + _gplans(T0 + 22, [0.0, 1.0, 3.0])
             + [_gain_exit(7)]
             + _lplan(T0 + 30) + [node(T0 + 31, "t"), aether(_RING_REL)] + _lplan(T0 + 35)
             + [node(T0 + 40, "t"), _arm(7)] + _gplans(T0 + 41, [5.0, 5.0, 7.0]) + [_reroute(9), _gain_exit(9)]
             + _lplan(T0 + 50) + [node(T0 + 52, "t"), _arm(7)] + _gplans(T0 + 53, [1.0]) + [_gain_exit(7)]
             + _lplan(T0 + 60) + [node(T0 + 61, "t"), _arm(7)] + _gplans(T0 + 62, [1.0, 2.0]) + [_gain_exit(7)]
             + [node(T0 + 70, "t"), _arm(11)] + _gplans(T0 + 71, [1.0]) + [aether(_ARRIVED.format(c=11))]
             + [node(T0 + 80, "t"), _arm(12)] + _gplans(T0 + 81, [1.0]) + [aether(_UNROUTABLE)]
             + [node(T0 + 90, "t"), _arm(13)] + _gplans(T0 + 91, [1.0]))
    v = view(lines)
    eps = PG.global_episodes(v)
    assert [(e["cause"], e["end"], e["exit_cluster"]) for e in eps] == [
        ("stall-abandon cap", "arrived", 5), ("stall-abandon cap", "gain", 7), ("ring", "gain", 9),
        ("low gain", "gain", 7), ("low gain", "gain", 7), ("low gain", "arrived", 11), ("low gain", "unroutable", None),
        ("low gain", "open", None)]
    assert eps[2]["clusters"] == [7, 9] and eps[2]["arm_pos"] == [5.0, 0.0, 2.0]
    w = PG.gain_exit_watch(eps, T0 + 10)
    assert w["gain_exits"] == 4
    assert w["by_arming_cause"] == {"stall-abandon cap": 1, "ring": 1, "low gain": 2}
    assert w["global_m"] == [3.0, 2.0, 0.0, 1.0]
    assert w["per_cluster"] == {"7": 3, "9": 1} and w["clusters_3plus"] == [7] and w["max_per_cluster"] == 3
    assert w["episodes_by_end"] == {"gain": 4, "arrived": 1, "unroutable": 1, "open": 1}
    row = "GLOBAL -> LOCAL gain exits / arming cause / GLOBAL metres / per cluster (S3-7)"
    assert _status(PG.h1b_rows(_metrics(gain_exit_watch=w)), row) == "WARN"
    two = PG.gain_exit_watch(PG.global_episodes(view(lines[: lines.index(_gain_exit(7), lines.index(_gain_exit(9))) + 1])), T0 + 10)
    assert two["per_cluster"] == {"7": 2, "9": 1} and two["clusters_3plus"] == []
    assert _status(PG.h1b_rows(_metrics(gain_exit_watch=two)), row) == "INFO"
    assert _status(PG.h1b_rows(_metrics()), row) == "NA"


_UNC_RING_REL = ("LOCAL: uncommitted emission released (pilot refused) target=(4.10, 0.10, 2.05) after 0.35 s at "
                 "3.20 m — ring-suppressed 10 s")


def test_a_refused_uncommitted_emission_rings_like_a_refused_commitment_but_is_never_a_release():
    def arm_after(ring_line):
        return (_lplan(T0 + 30) + [node(T0 + 31, "t"), aether(ring_line)] + _lplan(T0 + 35)
                + [node(T0 + 40, "t"), _arm(7)] + _gplans(T0 + 41, [5.0]) + [_gain_exit(7)]
                + _lplan(T0 + 50) + [node(T0 + 52, "t"), _arm(8)] + _gplans(T0 + 53, [5.0]) + [_gain_exit(8)])
    for ring_line, committed in ((_UNC_RING_REL, False), (_RING_REL, True)):
        v = view(arm_after(ring_line))
        assert [e["cause"] for e in PG.global_episodes(v)] == ["ring", "low gain"], ring_line
        tok = PG.tokens_after(v, None)
        assert (tok["uncommitted_released"], tok["commit_released"]) == ((0, 1) if committed else (1, 0))
        rel = {"pilot refused": 1} if committed else {}
        assert PG.refusal_accounting(v, None, r_cells=2)["local_releases"] == rel
        assert PG.local_stall_watch(v, None)["releases_by_reason"] == rel


def test_the_alternation_gate_reads_switches_within_one_episode_and_watches_cross_episode_ones():
    X, Y = 286, 326
    lines = ([node(T0 + 1, "t"), _arm(X), _reroute(Y), _gain_exit(Y)] + _lplan(T0 + 5)
             + [node(T0 + 6, "t"), _arm(X), _reroute(Y), _gain_exit(Y)] + _lplan(T0 + 9)
             + [node(T0 + 10, "t"), _arm(Y), _gain_exit(Y), node(T0 + 12, "t"), _arm(Y)])
    v = view(lines)
    sels = PG.route_selections(v)
    exits = [n for n, _, ln in v.iter() if PG.GAIN_EXIT_RE.search(ln)]
    within, cross = PG.pair_alternations_split(sels, exits)
    assert within == [{"pair": [X, Y], "switches": 2, "selections": [2, 4]}]
    assert cross == [{"pair": [X, Y], "switches": 1, "selections": [2, 4]}]
    assert PG.pair_alternations([c for _, c in sels])[0]["switches"] == 3, "the pre-split reading"
    alt = PG.alternation_readings(v, sels)
    assert (alt["alternation"], alt["alternation_cross_episode"]) == (within, cross)
    assert alt["alternation_all"][0]["switches"] == 3 and alt["alternation_arrival_separated"] == []
    gate = "no cluster pair alternating >= 3 times"
    assert _status(PG.h1b_rows(_metrics(alternation=within, alternation_cross_episode=cross)), gate) == "PASS"
    assert _status(PG.h1b_rows(_metrics(alternation=[{"switches": 3}])), gate) == "FAIL"
    row = "cluster-pair switches across gain-exit episodes (S3-7 split)"
    assert next(r.value for r in PG.h1b_rows(_metrics(alternation_cross_episode=cross)) if r.gate == row) == [([X, Y], 1)]
    same = view([node(T0 + 1, "t"), _arm(X), _reroute(Y), _reroute(X), _reroute(Y)])
    w, c = PG.pair_alternations_split(PG.route_selections(same), [])
    assert w[0]["switches"] == 3 and c == [], "a within-episode X,Y,X,Y stays an RC4 reading (MINOR 3 open)"
    span = view([node(T0 + 1, "t"), _arm(X), _gain_exit(X)] + _lplan(T0 + 5) + [node(T0 + 6, "t"), _arm(X), _reroute(Y)])
    w, c = PG.pair_alternations_split(PG.route_selections(span), [n for n, _, ln in span.iter() if PG.GAIN_EXIT_RE.search(ln)])
    assert w == [{"pair": [X, Y], "switches": 1, "selections": [2, 1]}] and c == []


def test_arrival_separated_alternation_still_counts_toward_the_gate_and_is_watched():
    X, Y = 40, 41
    lines = []
    t = T0 + 1
    for c in (X, Y, X, Y):
        lines += _lplan(t) + [node(t + 1, "t"), _arm(c)] + _gplans(t + 2, [0.0, 3.0]) + [aether(_ARRIVED.format(c=c))]
        t += 10
    v = view(lines)
    assert [(e["clusters"], e["end"]) for e in PG.global_episodes(v)] == [([X], "arrived"), ([Y], "arrived"), ([X], "arrived"), ([Y], "arrived")]
    alt = PG.alternation_readings(v, PG.route_selections(v))
    within, cross, sep = alt["alternation"], alt["alternation_cross_episode"], alt["alternation_arrival_separated"]
    assert within == [{"pair": [X, Y], "switches": 3, "selections": [2, 2]}] and cross == []
    assert sep == [{"pair": [X, Y], "switches": 3, "of_gate_switches": 3}]
    rows = PG.h1b_rows(_metrics(**alt))
    assert _status(rows, "no cluster pair alternating >= 3 times") == "FAIL"
    watch = "gate switches an arrival / DONE separates (S3-5 MINOR 3 watch)"
    assert _status(rows, watch) == "WARN"
    assert next(r.value for r in rows if r.gate == watch) == [([X, Y], 3, 3)]
    assert _status(PG.h1b_rows(_metrics(alternation_arrival_separated=[])), watch) == "INFO"
    assert _status(PG.h1b_rows(_metrics()), watch) == "NA"
    done = aether("GLOBAL → DONE: no live unretired clusters (live=2 retired=0) — hovering at current pose")
    wake = aether("DONE → LOCAL: woken by feasible gain (live=2 retired=0 best_gain=80)")
    mixed = view([node(T0 + 1, "t"), _arm(X), aether(_UNROUTABLE), _arm(Y), done, wake, _arm(X), _gain_exit(X), _arm(Y)])
    ms = PG.route_selections(mixed)
    gx = [n for n, _, ln in mixed.iter() if PG.GAIN_EXIT_RE.search(ln)]
    md = [n for n, _, ln in mixed.iter() if PG.LL.ARRIVED_RE.search(ln) or PG.LL.DONE_ENTRY_RE.search(ln)]
    assert PG.pair_alternations_split(ms, gx)[0] == [{"pair": [X, Y], "switches": 2, "selections": [2, 2]}]
    assert PG.gate_switches_separated(ms, gx, md) == [{"pair": [X, Y], "switches": 1, "of_gate_switches": 2}]


def test_mode_flip_causes_classify_every_transition_and_the_branch_fires_over_4_per_min():
    stalled = ("GLOBAL: route stalled — skipping cluster 7 for 10 s (no 0.10 m progress toward the emission "
               "(1.00, 2.00, 2.30) in 3.0 s, 4.00 m away) — re-ranking")
    lines = (_lplan(T0 + 1) + [aether(_RING_REL), node(T0 + 2, "t"), _arm(7)] + _gplans(T0 + 3, [0.0]) + [_gain_exit(7)]
             + _lplan(T0 + 10) + [node(T0 + 11, "t"), _arm(8)] + _gplans(T0 + 12, [0.0]) + [aether(_ARRIVED.format(c=8))]
             + _lplan(T0 + 20) + [node(T0 + 21, "t"), _arm(9)] + _gplans(T0 + 22, [0.0])
             + [aether(stalled), aether(_UNROUTABLE)]
             + _lplan(T0 + 30) + [node(T0 + 31, "t"), _arm(10)] + _gplans(T0 + 32, [0.0]) + [aether(_UNROUTABLE)]
             + [aether("GLOBAL → DONE: no live unretired clusters (live=2 retired=2) — hovering at current pose")]
             + [aether("DONE → LOCAL: woken by feasible gain (live=2 retired=2 best_gain=80)")]
             + [aether("LOCAL → DONE: streak 3 ≥ 3 and no live unretired clusters (live=0 retired=0) — hovering")])
    v = view(lines)
    c = PG.mode_flip_causes(v, PG.global_episodes(v), T0, None)
    assert c == {"done->local (wake)": 1, "global->done": 1, "global->local (arrived)": 1, "global->local (gain recovered)": 1,
                 "global->local (unroutable after a stall)": 1, "global->local (unroutable)": 1,
                 "local->done": 1, "local->global (low gain)": 3, "local->global (ring)": 1}
    row = "mode flips by cause (the H1b flip branch)"
    assert _status(PG.h1b_rows(_metrics(mode_flip_causes=c, mode_flips={"per_min": 4.01})), row) == "WARN"
    assert _status(PG.h1b_rows(_metrics(mode_flip_causes=c, mode_flips={"per_min": 4.0})), row) == "INFO"
    assert _status(PG.h1b_rows(_metrics()), row) == "NA"
    assert PG.mode_flip_causes(v, PG.global_episodes(v), T0 + 1000, None) == {}


def test_ban_reading_takes_the_banned_tuple_and_its_kind_from_the_planners_registration_token():
    A = (5.0, 5.0, 2.0)
    A_reg = (5.1, 5.0, 2.0)
    lines = ([aether("LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster 9 (1 hops, approach (5.00, 5.00, 2.00))")]
             + _glob(T0 + 20, A_reg) + _glob(T0 + 20.5, A) + _refuse_s34(T0 + 21, A, "held-target-invalidated", "final")
             + [aether(f"GLOBAL emission banned: ENU=({A_reg[0]:.2f}, {A_reg[1]:.2f}, {A_reg[2]:.2f}) — the pilot refused this "
                       "node 7 for good (final); never emitted again this flight, it stays a routing vertex (the planner's leg "
                       "reads clear)")]
             + _glob(T0 + 22, C) + _glob(T0 + 23, A_reg))
    b = PG.global_ban_reading(view(lines), T0 + 10)
    assert [(e["tuple"], e["kind"], e["source"], e["counted_from"]) for e in b["events"]] == [(list(A_reg), "vertex", "token", "registration")]
    assert b["banned_vertices"] == [list(A_reg)] and b["banned_goals"] == []
    assert b["emissions_after_ban"] == 1 and b["sources"] == {"token": 1} and b["final_unregistered"] == 0
    assert b["events"][0]["reader_match"] == list(A) and b["events"][0]["token_agrees"] is False
    assert (b["token_crosscheck"]["linked"], b["token_crosscheck"]["agree"]) == (1, 0)
    assert [(d["token"], d["reader"]) for d in b["token_crosscheck"]["disagree"]] == [(list(A_reg), list(A))]
    xrow = "ban token vs the reader's own nearest-emission match (S3-0 independence)"
    assert _status(PG.h1b_rows(_metrics(refusals=_refusals(ban=b))), xrow) == "WARN"
    agree = PG.global_ban_reading(view(_glob(T0 + 20, A) + _refuse_s34(T0 + 21, A, "held-target-invalidated", "final")
                                       + [_registered(A)] + _glob(T0 + 22, C)), T0 + 10)
    assert agree["token_crosscheck"]["linked"] == 1 and agree["token_crosscheck"]["disagree"] == []
    assert _status(PG.h1b_rows(_metrics(refusals=_refusals(ban=agree))), xrow) == "INFO"
    assert _status(PG.h1b_rows(_metrics()), xrow) == "NA", "no token linked: nothing to cross-check"
    orphan = (_glob(T0 + 5, B) + _refuse_s34(T0 + 5.5, B, "held-target-invalidated", "final") + [node(T0 + 12, "t")]
              + [aether(f"GLOBAL emission banned: ENU=({B[0]:.2f}, {B[1]:.2f}, {B[2]:.2f}) — the pilot refused this goal for "
                        "good (final); never emitted again this flight")] + _glob(T0 + 13, B))
    ob = PG.global_ban_reading(view(orphan), T0 + 10)
    assert [(e["kind"], e["source"]) for e in ob["events"]] == [("goal", "token-orphan")] and ob["emissions_after_ban"] == 1
    lost = _glob(T0 + 20, A) + _refuse_s34(T0 + 21, A, "held-target-invalidated", "final") + _glob(T0 + 22, C)
    lb = PG.global_ban_reading(view(lost), T0 + 10)
    assert lb["sources"] == {"inferred": 1} and lb["final_unregistered"] == 1
    row = "pilot FINAL refusals the planner never registered (S3-3/S3-4 tokens)"
    assert _status(PG.h1b_rows(_metrics(refusals=_refusals(ban=lb))), row) == "WARN"
    assert _status(PG.h1b_rows(_metrics(refusals=_refusals(ban=b))), row) == "INFO"
    unmarked = PG.global_ban_reading(view(_glob(T0 + 20, A) + _refuse(T0 + 21, A)), T0 + 10)
    assert unmarked["marked_refusals"] == 0 and _status(PG.h1b_rows(_metrics(refusals=_refusals(ban=unmarked))), row) == "NA"


def test_a_registration_links_to_the_final_refusal_never_to_the_transient_one_it_upgrades():
    lines = (_glob(T0 + 20, A)
             + _refuse_s34(T0 + 20.1, A, "held-target-invalidated-braking", "transient", braking="braking margin, actual")
             + _refuse_s34(T0 + 20.4, A, "held-target-invalidated", "final")
             + [_registered(A)] + _glob(T0 + 20.6, B) + _glob(T0 + 21.0, C))
    b = PG.global_ban_reading(view(lines), T0 + 10)
    assert [(e["class"], e["marker"], e["cause"], e["source"]) for e in b["events"]] == [
        ("geometry", "final", "held-target-invalidated", "token")]
    assert b["by_class"] == {"geometry": 1} and b["not_banned_by_class"] == 1 and b["repeat_refusals_of_banned"] == 0
    assert b["token_crosscheck"]["linked"] == 1 and b["token_crosscheck"]["disagree"] == []
    assert _status(PG.h1b_rows(_metrics(refusals=PG.refusal_accounting(view(lines), T0 + 10))),
                   "0 emissions of a banned tuple after its ban") == "PASS"
    unmarked = (_glob(T0 + 20, A) + _refuse(T0 + 20.1, A, braking="braking margin") + _refuse(T0 + 20.4, A)
                + [_registered(A)] + _glob(T0 + 20.6, B))
    u = PG.global_ban_reading(view(unmarked), T0 + 10)
    assert [(e["class"], e["source"], e["line"]) for e in u["events"]] == [("geometry", "token", b["events"][0]["line"])]
    assert u["not_banned_by_class"] == 1
    alone = (_glob(T0 + 20, A) + _refuse_s34(T0 + 20.1, A, "held-target-invalidated-braking", "transient", braking="braking margin")
             + [_registered(A)] + _glob(T0 + 20.6, A))
    o = PG.global_ban_reading(view(alone), T0 + 10)
    assert [(e["class"], e["source"]) for e in o["events"]] == [(None, "token-orphan")] and o["emissions_after_ban"] == 1
    assert o["by_class"] == {} and o["not_banned_by_class"] == 1


def test_latch_reads_the_pilots_final_refusal_when_the_invalidation_warn_was_throttled():
    lift = T0 + 10
    A2, B2 = (1.0, 2.0, 1.5), (3.0, 3.0, 2.0)
    lines = (_refuse_s34(T0 + 12, A2, "held-target-invalidated", "final", warn=False)
             + [pilot(T0 + 13, "target accepted: ENU=(1.00,2.00,1.50) yaw_ned=0.00 grid_age=0.03s occupied_cells=10")]
             + _refuse_s34(T0 + 14, B2, "held-target-invalidated-braking", "transient", braking="braking margin, actual")
             + [pilot(T0 + 15, "target accepted: ENU=(3.00,3.00,2.00) yaw_ned=0.00 grid_age=0.03s occupied_cells=10")])
    r = PG.refusal_accounting(view(lines), lift)
    assert r["accepts_of_latched_tuple"] == 1
    assert r["latch_sources"] == {"invalidation_lines": 0, "final_refusals": 1, "latched_lines": 0, "final_refusal_only": 1}
    assert r["latched_tuples_distinct"] == 1 and r["braking_exact_reaccepts"] == 1
    assert _status(PG.h1b_rows(_metrics(refusals=r)), "0 accepts of a latched tuple") == "FAIL"
    both = (_refuse_s34(T0 + 12, A2, "held-target-invalidated", "final")
            + [pilot(T0 + 13, "target accepted: ENU=(1.00,2.00,1.50) yaw_ned=0.00 grid_age=0.03s occupied_cells=10")])
    rb = PG.refusal_accounting(view(both), lift)
    assert rb["latched_tuples_distinct"] == 1 and rb["latch_sources"]["final_refusal_only"] == 0 and rb["accepts_of_latched_tuple"] == 1


def test_window_relation_and_window_at_line():
    origins = [(-50, -50, -25), (0, 0, -25)]
    assert PG.window_at_line([100], origins, 99) == (-50, -50, -25)
    assert PG.window_at_line([100], origins, 101) == (0, 0, -25)
    o = (0, 0, -25)
    assert PG.window_relation((10.0, 10.0, 2.0), o) == "inside"
    assert PG.window_relation((0.99, 10.0, 2.0), o) == "edge" and PG.window_relation((1.0, 10.0, 2.0), o) == "inside"
    assert PG.window_relation((19.01, 10.0, 2.0), o) == "edge" and PG.window_relation((18.99, 10.0, 2.0), o) == "inside"
    assert PG.window_relation((-0.01, 10.0, 2.0), o) == "beyond" and PG.window_relation((20.0, 10.0, 2.0), o) == "beyond"
    assert PG.window_relation((10.0, 10.0, -4.9), o) == "inside", "a z face is never an edge"


def test_memory_routing_watch_reads_goals_and_retirements_against_the_window_history():
    rec = "Grid recentered on ({x:.2f}, 10.00, 0.00)"
    lines = ([node(T0 + 1, "t"), _arm(1, (30.0, 10.0, 2.0))]
             + [node(T0 + 11, "t"), aether(rec.format(x=10.0)),
                _arm(2, (10.0, 10.0, 2.0)), _reroute(3, (0.5, 10.0, 2.0)), _reroute(4, (25.0, 10.0, 2.0)),
                aether("cluster retired: shell-blocked 10 consecutive ranks at (25.00, 10.00, 2.30) — cluster 4 leaves GLOBAL ranking"),
                aether("cluster retired: ban-blocked 12 consecutive ranks at (19.50, 10.00, 2.30) — cluster 5 leaves GLOBAL ranking"),
                aether("graph edge severed: 3-6 (flown edge: evidenced OCCUPIED on 10 consecutive grids) — out of view: "
                       "blocked only through world memory beyond the window"),
                aether("WARN: backstop — cluster 4 re-selected 3x without arrival (any order); skipping it")])
    v = view(lines)
    recs = PG.recenter_centres(v)
    origins = PG.window_origin_voxels([c for _, _, c in recs])
    assert origins[1][:2] == (0, 0)
    w = PG.memory_routing_watch(v, T0 + 10, [n for n, _, _ in recs], origins, room_of=lambda p: "EAST" if p[0] > 20 else "HUB")
    assert (w["selections"], w["goal_beyond_window"], w["goal_near_window_edge"]) == (3, 1, 1)
    assert w["retired_beyond_window"] == {"shell-blocked": 1} and w["retired_near_window_edge"] == {"ban-blocked": 1}
    assert (w["flown_severed_out_of_view"], w["backstops"]) == (1, 1)
    assert w["by_room"] == {"HUB": {"goal_near_window_edge": 1, "retired_near_window_edge": 1},
                            "EAST": {"goal_beyond_window": 1, "retired_beyond_window": 1}}
    row = "GLOBAL routing beyond the window / horizon proxy (S3-5, derived)"
    assert _status(PG.h1b_rows(_metrics(memory_routing_watch=w)), row) == "WARN"
    calm = dict(w, retired_beyond_window={})
    assert _status(PG.h1b_rows(_metrics(memory_routing_watch=calm)), row) == "INFO"
    assert _status(PG.h1b_rows(_metrics()), row) == "NA"


def test_local_stall_watch_reads_releases_cf_pivot_lapses_and_capped_episodes():
    nolapse = ("LOCAL: commit released (stalled) target=(1.00, 0.10, 2.00) after 3.15 s at 4.00 m — ring-suppressed 10 s "
               "(stall abandon 2/3); pivot pause 0.00 s (cap 3.0 s)")
    precf = ("LOCAL: commit released (stalled) target=(2.00, 0.10, 2.00) after 3.15 s at 4.00 m — ring-suppressed 10 s "
             "(stall abandon 1/3)")
    arrived = "LOCAL: commit released (arrived) target=(2.00, 0.10, 2.00) after 4.20 s at 0.80 m"
    lines = ([node(T0 + 1, "t"), aether(_STALLED_REL.format(k=1)), aether(_STALL_CAP)]
             + _lplan(T0 + 10) + [node(T0 + 11, "t"), aether(_STALLED_REL.format(k=1)), aether(nolapse),
                                  aether(_STALLED_REL.format(k=3))]
             + [aether(_STALL_CAP)] + _lplan(T0 + 12) + [aether(_STALL_CAP)] + _lplan(T0 + 12.3)
             + [aether(_STALL_CAP), node(T0 + 12.6, "t"), _arm(7)] + _gplans(T0 + 13, [0.0])
             + [aether(_ARRIVED.format(c=7))] + _lplan(T0 + 20)
             + [aether(precf), aether(_RING_REL), aether(arrived), aether(_STALL_CAP)] + _lplan(T0 + 21))
    w = PG.local_stall_watch(view(lines), T0 + 5)
    assert w["releases_by_reason"] == {"arrived": 1, "pilot refused": 1, "stalled": 4}
    assert (w["stall_abandons"], w["with_pivot_token"], w["pivot_cap_lapsed"], w["max_pivot_pause_s"]) == (4, 3, 2, 6.3)
    assert (w["capped_episodes"], w["capped_cycles"]) == (2, 4)
    row = "LOCAL stall abandons / capped episodes (R5C6 + CF)"
    assert _status(PG.h1b_rows(_metrics(local_stall_watch=w)), row) == "INFO"
    assert next(r.value for r in PG.h1b_rows(_metrics(local_stall_watch=w)) if r.gate == row)["pivot_cap_lapsed"] == 2
    assert _status(PG.h1b_rows(_metrics()), row) == "NA"
    m = PG.LOCAL_STALLED_RE.search(aether(precf))
    assert m.group(1) == "1" and m.group(3) is None, "a pre-CF line parses, without the token"


def test_program_gates_live_outside_the_frozen_judge():
    here = os.path.dirname(PG.__file__)
    assert os.path.basename(here) == "aether_harness"
    assert not os.path.exists(os.path.join(here, "verdict", "program_gates.py"))
    assert JUDGE_VERSION == "p3d-2026-11-30"
    assert judge_fingerprint().startswith("d2432731ab7b")


RCAUSE_LINE = ("[AETHER] GLOBAL: route invalidated — re-routed to cluster 300 (2 hops, approach (6.10, 17.10, 2.30)); "
               "cause: segment blocked at cell (22, 25, 10) on the drone leg to node 2 + target cluster 95 dissolved or "
               "re-minted + forced by a stall")
RCAUSE_TEXTS = [
    ("segment blocked at cell (1, -2, 3) on the final hop from node 3 to the goal", "blocked", [1, -2, 3], None),
    ("segment blocked on the final hop from the drone to the goal", "blocked", None, None),
    ("segment blocked on edge node 3 → node 5", "blocked", None, None),
    ("segment blocked on the pass-through leg node 4 → node 7", "blocked", None, None),
    ("segment blocked on node 9 (no position)", "blocked", None, None),
    ("segment blocked on a missing route (none cached)", "blocked", None, None),
    ("ban on the goal", "ban", None, None),
    ("ban on the goal (the validation stops at cell (4, 5, 6) on the final hop from node 3 to the goal)", "ban", None, None),
    ("ring on node 8 (not passable: the validation stops at cell (1, 2, 3) on the pass-through leg node 4 → node 7)",
     "ring", None, 8),
    ("ban on node 8 (not passable: the validation stops on trailing banned nodes (no goal))", "ban", None, 8),
    ("unattributed (stale as validated; re-walked: clear with the bans ignored, and clear with them live)",
     "unattributed", None, None),
    ("unattributed (stale as validated; re-walked: clear with the bans ignored, no banned tuple named, the validation "
     "stops on the banned goal)", "unattributed", None, None),
    ("target cluster none (the route had no target)", "dissolved", None, None),
    ("forced by a ban at the emission guard", "ban", None, None),
    ("forced by a ring", "ring", None, None),
    ("forced by a stall", "stall", None, None),
    ("unattributed", "unattributed", None, None),
]


def reroute(cluster, cause=None):
    tail = "" if cause is None else f"; cause: {cause}"
    return aether(f"GLOBAL: route invalidated — re-routed to cluster {cluster} (2 hops, approach (1.00, 2.00, 2.30)){tail}")


def arm(cluster):
    return aether(f"LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster {cluster} (2 hops, approach (1.00, 2.00, 2.30))")


RECENTER = aether("Grid recentered on (1.00, 0.00, 1.00)")
STALLED = aether("GLOBAL: route stalled — skipping cluster 7 for 10 s (no 0.10 m progress toward the emission "
                 "(1.00, 2.00, 2.30) in 3.0 s, 4.00 m away) — re-ranking")


def test_rcause_the_reader_parses_the_planners_cause_token_and_the_judge_still_reads_the_line():
    assert PG.LL.ROUTE_INVAL_RE.search(RCAUSE_LINE)
    assert PG.SELECT_REROUTE_RE.search(RCAUSE_LINE).group(1) == "300"
    assert [float(PG.APPROACH_RE.search(RCAUSE_LINE).group(k)) for k in (1, 2, 3)] == [6.1, 17.1, 2.3]
    items = PG.parse_route_causes(PG.ROUTE_CAUSE_RE.search(RCAUSE_LINE).group(1))
    assert [(i["key"], i["cell"]) for i in items] == [("blocked", [22, 25, 10]), ("dissolved", None), ("stall", None)]
    for text, key, cell, ban_node in RCAUSE_TEXTS:
        (got,) = PG.parse_route_causes(text)
        assert (got["key"], got["cell"], got["node"]) == (key, cell, ban_node), text
    assert PG.parse_route_causes("teleported")[0]["key"] == "unattributed"
    assert PG.ROUTE_CAUSE_RE.search(reroute(4)) is None, "an untagged (pre-RCAUSE) line carries no token"


def test_rcause_r1_gates_blocked_segments_on_recenter_cycles_and_watches_the_rest():
    blk = "segment blocked at cell (22, 25, 10) on the drone leg to node 2"
    lines = [node(T0, "t"), plan("Local", (0, 0, 1), (1, 0, 1)), arm(5), plan("Global", (0, 0, 1), (1, 0, 1)),
             RECENTER, reroute(6, blk), plan("Global", (0, 0, 1), (1, 0, 1)),
             RECENTER, reroute(7, "target cluster 6 dissolved or re-minted"), plan("Global", (0, 0, 1), (1, 0, 1)),
             reroute(7, "segment blocked at cell (1, 2, 3) on edge node 3 → node 5"), plan("Global", (0, 0, 1), (1, 0, 1)),
             RECENTER, STALLED, reroute(8, "segment blocked at cell (4, 5, 6) on the final hop from node 4 to the goal + forced by a stall"),
             plan("Global", (0, 0, 1), (1, 0, 1)),
             RECENTER, aether("GLOBAL emission suppressed — re-routing: ENU=(1.00, 2.00, 2.30) — the route is stale because "
                              "banned node 3 cannot be passed through"),
             reroute(9, "ring on node 3 (not passable)")]
    r = PG.invalidations_on_recenter_cycles(view(lines))
    assert (r["total"], r["on_recenter_cycle"], r["after_stall"]) == (5, 3, 1)
    assert r["blocked_on_recenter"] == 2
    assert [(x["cells"], x["source"]) for x in r["blocked_on_recenter_lines"]] == [([[22, 25, 10]], "token"), ([[4, 5, 6]], "token")]
    assert r["by_cause_on_recenter"] == {"blocked": 2, "dissolved": 1, "ring": 1, "stall": 1}
    assert r["by_cause_all"] == {"blocked": 3, "dissolved": 1, "ring": 1, "stall": 1}
    assert r["sources"] == {"token": 5} and r["contradictions"] == []
    m = _metrics(recenter_invalidations=r)
    rows = PG.h1b_rows(m)
    assert _status(rows, "RC4 signature: blocked-segment 'route invalidated' on a recenter cycle (R1)") == "PASS"
    odd = PG.invalidations_on_recenter_cycles(view(lines + [plan("Global", (0, 0, 1), (1, 0, 1)), RECENTER, reroute(9, "teleported"),
                                                            plan("Global", (0, 0, 1), (1, 0, 1)), reroute(9, "teleported")]))
    assert odd["blocked_on_recenter"] == 3 and odd["by_cause_all"]["unattributed"] == 2
    assert _status(rows, "route-invalidation cause token vs the reader's log evidence (RCAUSE)") == "INFO"
    watch = next(x for x in rows if x.gate == "re-routes by cause: on recenter cycles / all (R1 watch)")
    assert watch.status == "INFO" and watch.value["on_recenter"] == r["by_cause_on_recenter"]


def unroutable(cause=None):
    tail = "" if cause is None else f"; cause: {cause}"
    return aether(f"WARN: GLOBAL re-route unroutable (clusters live, no route) — falling back to LOCAL{tail}")


def global_done(cause=None, retired=0):
    note = " — retired clusters remain — NOT completion evidence" if retired else ""
    tail = "" if cause is None else f"; cause: {cause}"
    return aether(f"GLOBAL → DONE: no live unretired clusters (live={retired} retired={retired}) — hovering at current pose; "
                  f"reversible: a new live cluster or feasible gain ≥ 50 wakes to LOCAL{note}{tail}")


def test_rcause_r1_reads_every_tagged_outcome_of_an_invalidation():
    blk = "segment blocked at cell (3, 4, 5) on the drone leg to node 2"
    gone = "target cluster 6 dissolved or re-minted"
    assert PG.LL.GLOBAL_REROUTE_UNROUTABLE_RE.search(unroutable(blk))
    m = PG.LL.DONE_ENTRY_RE.search(global_done(blk, retired=2))
    assert (m.group(1), m.group(2), m.group(3)) == ("GLOBAL", "2", "2")
    assert "NOT completion evidence" in global_done(blk, retired=2)
    p, loc = plan("Global", (0, 0, 1), (1, 0, 1)), plan("Local", (0, 0, 1), (1, 0, 1))
    lines = [node(T0, "t"), loc, arm(5), p,
             RECENTER, unroutable(blk), loc,
             arm(6), p, RECENTER, global_done(gone), plan("Done", (0, 0, 1), (0, 0, 1)),
             arm(7), p, RECENTER, global_done(blk, retired=1), plan("Done", (0, 0, 1), (0, 0, 1)),
             arm(8), p, RECENTER, unroutable(), loc,
             arm(9), p, unroutable(blk)]
    r = PG.invalidations_on_recenter_cycles(view(lines))
    assert r["blocked_on_recenter"] == 2
    assert [(x["line"], x["outcome"], x["cells"]) for x in r["blocked_on_recenter_lines"]] == [
        (8, "unroutable", [[3, 4, 5]]), (18, "done", [[3, 4, 5]])]
    assert r["by_outcome"] == {"unroutable": 2, "done": 2}
    assert (r["total"], r["on_recenter_cycle"]) == (0, 0), "the letter reads re-route lines only"
    assert r["by_cause_on_recenter"] == {"blocked": 2, "dissolved": 1}
    assert r["by_cause_all"] == {"blocked": 3, "dissolved": 1} and r["contradictions"] == []


def test_rcause_r1_counts_a_ban_cause_on_a_node_banned_two_cycles_earlier():
    p = plan("Global", (0, 0, 1), (1, 0, 1))

    def reg(n):
        return aether(f"GLOBAL emission banned: ENU=(1.00, {n}.00, 2.30) — the pilot refused this node {n} for good (final); "
                      "never emitted again this flight, it stays a routing vertex (first blocking cell (5, 6, 7))")

    def ring(n):
        return aether(f"GLOBAL emission suppressed 10 s: ENU=(1.00, {n}.00, 2.30) — the pilot refused this node {n} "
                      "(transient; never a ban) (the planner's leg reads clear)")

    def stale(n):
        return aether(f"GLOBAL emission banned — re-routing: ENU=(1.00, {n}.00, 2.30) — the route is stale because banned "
                      f"node {n} cannot be passed through")

    def ban_on(n, kind="ban"):
        return f"{kind} on node {n} (not passable: the validation stops at cell (1, 2, 3) on the drone's pass-through leg to node 99)"

    lines = [node(T0, "t"), plan("Local", (0, 0, 1), (1, 0, 1)), arm(5), p,
             reg(3), p, ring(4), p, p,
             RECENTER, stale(3), reroute(6, ban_on(3)), p,
             RECENTER, reroute(7, ban_on(4, "ring")), p,
             reg(8), RECENTER, stale(8), reroute(9, ban_on(8)), p,
             reg(10), p, RECENTER, stale(10), reroute(11, ban_on(10)), p,
             RECENTER, reroute(12, ban_on(77)), p,
             p, p, RECENTER, reroute(13, "ban on the goal"), p,
             p, p, reroute(14, ban_on(3))]
    recs = {x["line"]: x for x in PG.invalidation_causes(view(lines))}
    assert [(n, recs[n]["old_bans"]) for n in sorted(recs)] == [
        (14, [{"node": 3, "cycles": 3}]), (17, [{"node": 4, "cycles": 3}]), (22, []), (28, []), (31, []), (36, []),
        (40, [{"node": 3, "cycles": 14}])]
    r = PG.invalidations_on_recenter_cycles(view(lines))
    assert [x["line"] for x in r["blocked_on_recenter_lines"]] == [14, 17]
    assert r["blocked_on_recenter"] == 2 and "blocked" not in r["by_cause_all"]
    assert r["contradictions"] == []


def test_rcause_the_legacy_inference_reads_liveness_and_the_forcing_lines():
    reg = aether("GLOBAL emission banned: ENU=(1.00, 2.00, 2.30) — the pilot refused this node 2 for good (final); never "
                 "emitted again this flight, it stays a routing vertex (the planner's leg reads clear)")
    stale_ban = aether("GLOBAL emission banned — re-routing: ENU=(1.00, 2.00, 2.30) — the route is stale because banned "
                       "node 2 cannot be passed through")
    guard = aether("GLOBAL emission suppressed — re-routing: ENU=(1.00, 2.00, 2.30) would have been emitted; nothing "
                   "emitted in GLOBAL this cycle")
    transient = aether("GLOBAL emission suppressed 10 s: ENU=(1.00, 2.00, 2.30) — the pilot refused this node 4 "
                       "(transient; never a ban) (the planner's leg reads clear) — re-routing")
    backstop = aether("WARN: backstop — cluster 12 re-selected 3x without arrival (any order); skipping it for the id's "
                      "lifetime and re-ranking")
    p = plan("Global", (0, 0, 1), (1, 0, 1))
    lines = [node(T0, "t"), plan("Local", (0, 0, 1), (1, 0, 1)), arm(10), p,
             RECENTER, reroute(11), p,
             reroute(12), p,
             backstop, reroute(13), p,
             stale_ban, reroute(10), p,
             reg, reroute(10), p,
             reroute(14), guard, p,
             reroute(15), p,
             transient, reroute(16), p,
             STALLED, reroute(17)]
    recs = PG.invalidation_causes(view(lines))
    assert [x["causes"] for x in recs] == [["blocked"], ["dissolved"], ["blocked"], ["ban"], ["blocked"], ["dissolved"],
                                           ["ring"], ["ring"], ["stall"]]
    assert {x["source"] for x in recs} == {"inferred"}
    assert [x["old_cluster"] for x in recs] == [10, 11, 12, 13, 10, 10, 14, 15, 16]
    r = PG.invalidations_on_recenter_cycles(view(lines))
    assert (r["on_recenter_cycle"], r["blocked_on_recenter"]) == (1, 1)
    assert _status(PG.h1b_rows(_metrics(recenter_invalidations=r)), "route-invalidation cause token vs the reader's log evidence (RCAUSE)") == "NA"


def test_rcause_a_token_the_log_contradicts_is_flagged():
    p = plan("Global", (0, 0, 1), (1, 0, 1))
    backstop = aether("WARN: backstop — cluster 20 re-selected 3x without arrival (any order); skipping it for the id's "
                      "lifetime and re-ranking")
    ban_blocked = aether("GLOBAL: cluster 21 ban-blocked (every anchor's hop crosses a banned tuple's keep-out)")
    stale_ban = aether("GLOBAL emission banned — re-routing: ENU=(1.00, 2.00, 2.30) — the route is stale because banned "
                       "node 2 cannot be passed through")
    guard = aether("GLOBAL emission suppressed — re-routing: ENU=(1.00, 2.00, 2.30) would have been emitted; nothing "
                   "emitted in GLOBAL this cycle")
    blk = "segment blocked at cell (1, 2, 3) on the drone leg to node 2"
    lines = [node(T0, "t"), plan("Local", (0, 0, 1), (1, 0, 1)), arm(7), p,
             RECENTER, reroute(8, "target cluster 7 dissolved or re-minted"), p,
             STALLED, reroute(9, blk), p,
             reroute(7, "target cluster 9 dissolved or re-minted"), p,
             arm(20), p, backstop, reroute(22, "target cluster 20 dissolved or re-minted"), p,
             arm(21), p, ban_blocked, reroute(23, "target cluster 21 dissolved or re-minted"), p,
             stale_ban, reroute(24, blk), p,
             guard, p, reroute(25, blk)]
    r = PG.invalidations_on_recenter_cycles(view(lines))
    assert [c["line"] for c in r["contradictions"]] == [8, 11, 18, 23, 26, 30]
    why = {c["line"]: c["why"] for c in r["contradictions"]}
    assert "cluster 7 is named live" in why[8] and "['stall']" in why[11]
    assert "cluster 20 is named live" in why[18] and "cluster 21 is named live" in why[23]
    assert "['ban']" in why[26] and "['ring']" in why[30]
    row = "route-invalidation cause token vs the reader's log evidence (RCAUSE)"
    assert _status(PG.h1b_rows(_metrics(recenter_invalidations=r)), row) == "WARN"
    assert r["blocked_on_recenter"] == 0 and r["by_cause_all"] == {"blocked": 3, "dissolved": 4}


def test_rcause_r2_the_dwell_gate_reads_commitments_made_at_or_above_g_min():
    a, b, c = (1, 0, 1), (2, 0, 1), (3, 0, 1)
    lines = [node(T0, "t"), plan("Local", (0, 0, 1), a, gain=50, committed=0.0),
             node(T0 + 1, "t"), plan("Local", (0, 0, 1), a, gain=40, committed=1.0),
             node(T0 + 3, "t"), plan("Local", (0, 0, 1), b, gain=49, committed=0.0),
             node(T0 + 3.4, "t"), plan("Local", (0, 0, 1), c, gain=120, committed=0.0),
             node(T0 + 4.4, "t"), plan("Global", (0, 0, 1), c, gain=10)]
    comms = PG.commitments(view(lines))
    assert [(cm.gain, round(cm.dwell_s, 2)) for cm in comms] == [(50, 3.0), (49, 0.4), (120, 1.0)]
    s = PG.dwell_summary(comms)
    assert (s["g_min"], s["median_commit_to_release_s"]) == (PG.G_MIN, 1.0)
    assert s["at_or_above_gmin"] == {"commitments": 2, "median_commit_to_release_s": 2.0}
    assert s["below_gmin"] == {"commitments": 1, "median_commit_to_release_s": 0.4}
    rows = PG.h1b_rows(_metrics(commit_dwell=s))
    assert _status(rows, "median commit-to-release dwell, commitments made at >= G_min (R2)") == "PASS"
    assert _status(rows, "median commit-to-release dwell, all commitments -- the pre-R2 reading") == "WARN"
    none = PG.dwell_summary([])
    assert _status(PG.h1b_rows(_metrics(commit_dwell=none)), "median commit-to-release dwell, commitments made at >= G_min (R2)") == "NA"


def test_rcause_r5_the_refusal_gate_reads_the_unthrottled_channel():
    g = PG.refusal_gate_reading({"path-blocked": 5, "held-target-invalidated": 4, "previously-invalidated": 2,
                                 "target-cell-rejected": 1, "held-target-invalidated-braking": 6})
    assert g == {"count": 8, "by_cause": {"path-blocked": 5, "target-cell-rejected": 1, "previously-invalidated": 2}, "channel": 18}
    gate = PG.W2_LETTER_ROW
    letter = "pilot refusals after liftoff, throttled WARN lines (blocked + rejected + latched) -- the pre-R5 reading"
    rows = PG.h1b_rows(_metrics(refusals_unthrottled=g, path_blocked_after_liftoff=11))
    assert (_status(rows, gate), _status(rows, letter), _status(rows, PG.W2_ROW)) == ("INFO", "WARN", "PASS")
    absent = PG.refusal_gate_reading({})
    no_ch = PG.h1b_rows(_metrics(refusals_unthrottled=absent, path_blocked_after_liftoff=3))
    assert (_status(no_ch, gate), _status(no_ch, PG.W2_ROW)) == ("NA", "NA")
    quiet = PG.h1b_rows(_metrics(refusals_unthrottled=absent, path_blocked_after_liftoff=0))
    assert (_status(quiet, gate), _status(quiet, PG.W2_ROW)) == ("INFO", "PASS")
    v = view([node(T0 + 10, "t"), pilot(T0 + 10, "target refusal published: ENU=(1.00,2.00,2.30) cause=path-blocked class=transient"),
              pilot(T0 + 11, "target refusal published: ENU=(1.00,2.00,2.30) cause=previously-invalidated class=final"),
              pilot(T0 + 12, "target refusal published: ENU=(1.00,2.00,2.30) cause=held-target-invalidated class=final")])
    assert PG.refusal_gate_reading(PG.refusal_accounting(v, T0 + 10.5)["refusals_by_cause"])["count"] == 1, "after liftoff only"


def test_rcause_the_uncommitted_local_change_rate_counts_non_hover_changes_per_uncommitted_minute():
    lines = [node(T0, "t"), plan("Local", (0, 0, 1), (1, 0, 1)),
             node(T0 + 30, "t"), plan("Local", (0, 0, 1), (2, 0, 1)),
             node(T0 + 60, "t"), plan("Local", (0, 0, 1), (2, 0, 1)),
             node(T0 + 90, "t"), plan("Local", (0.5, 0, 1), (0.5, 0, 1)),
             node(T0 + 120, "t"), plan("Local", (0, 0, 1), (3, 0, 1), committed=0.0),
             node(T0 + 150, "t"), plan("Global", (0, 0, 1), (4, 0, 1)),
             node(T0 + 180, "t"), plan("Local", (0, 0, 1), (5, 0, 1)),
             node(T0 + 210, "t"), plan("Local", (0, 0, 1), (6, 0, 1))]
    w = PG.uncommitted_local_churn(view(lines), T0, T0 + 200)
    assert w == {"uncommitted_cycles": 3, "hovers": 1, "changes": 1, "minutes": 1.5, "changes_per_min": 0.67,
                 "below_gmin": {"cycles": 0, "hovers": 0, "changes": 0, "minutes": 0.0, "changes_per_min": None,
                                "g_min": PG.G_MIN}}
    row = "uncommitted LOCAL target-change rate (RCAUSE watch; COMMIT-GMIN)"
    assert _status(PG.h1b_rows(_metrics(uncommitted_local_churn=w)), row) == "INFO"
    assert _status(PG.h1b_rows(_metrics()), row) == "NA"
    sub = [node(T0, "t"), plan("Local", (0, 0, 1), (1, 0, 1), gain=80, committed=0.0),
           node(T0 + 10, "t"), plan("Local", (0, 0, 1), (2, 0, 1), gain=30, committed=0.0),
           node(T0 + 20, "t"), plan("Local", (0, 0, 1), (3, 0, 1), gain=49, committed=0.0),
           node(T0 + 30, "t"), plan("Local", (0, 0, 1), (3, 0, 1), gain=10, committed=1.0),
           node(T0 + 40, "t"), plan("Local", (0.2, 0, 1), (0.2, 0, 1), gain=0),
           node(T0 + 50, "t"), plan("Local", (0, 0, 1), (4, 0, 1), gain=50, committed=0.0),
           node(T0 + 60, "t"), plan("Local", (0, 0, 1), (5, 0, 1), gain=20)]
    b = PG.uncommitted_local_churn(view(sub), T0, T0 + 60)
    assert b["below_gmin"] == {"cycles": 5, "hovers": 1, "changes": 3, "minutes": 0.833, "changes_per_min": 3.6,
                               "g_min": PG.G_MIN}
    assert (b["uncommitted_cycles"], b["changes"], b["hovers"]) == (2, 1, 1), "the uncommitted reading beside it"


def test_rcause_every_in_flight_stamp_skew_window_is_listed_with_its_fallback():
    def skew(t, p50, fb, tot):
        return f"[python3-4] [INFO] [{t:.9f}] [px4_odom_shim_drone_1]: stamp skew: latency p50={p50} p95={p50} fallback={fb}/{tot}"
    lines = [skew(T0 + 0, "3.2ms", 1, 10), skew(T0 + 30, "n/a", 3750, 3750), skew(T0 + 60, "6.5ms", 12, 3751),
             skew(T0 + 90, "8.0ms", 0, 3750), skew(T0 + 120, "9.0ms", 7, 3750)]
    w = PG.stamp_skew_windows(view(lines), T0 + 20, T0 + 70)
    assert [(r["t_end_rel"], r["fallback"], r["total"], r["p50_ms"]) for r in w["windows"]] == [
        (10.0, 3750, 3750, None), (40.0, 12, 3751, 6.5), (70.0, 0, 3750, 8.0)]
    assert w["with_fallback"] == 2 and w["max_fallback_fraction"] == 1.0
    row = "shim stamp-skew windows in flight: fallback per window (F7 watch)"
    assert _status(PG.h1b_rows(_metrics(stamp_skew_windows=w)), row) == "WARN"
    calm = PG.stamp_skew_windows(view(lines), T0 + 75, T0 + 89)
    assert [r["fallback"] for r in calm["windows"]] == [0]
    assert _status(PG.h1b_rows(_metrics(stamp_skew_windows=calm)), row) == "INFO"
    assert _status(PG.h1b_rows(_metrics(stamp_skew_windows=PG.stamp_skew_windows(view([]), T0, T0 + 1))), row) == "NA"


def test_rcause_the_letter_rows_flag_explicitly_beside_the_re_read_gates():
    rows = PG.h1b_rows(_metrics(recenter_invalidations={"on_recenter_cycle": 4, "blocked_on_recenter": 1}))
    assert _status(rows, "RC4 signature: blocked-segment 'route invalidated' on a recenter cycle (R1)") == "PASS"
    assert _status(rows, "'route invalidated' on a recenter cycle -- the pre-R1 letter (stall re-ranks apart)") == "WARN"
    rows = PG.h1b_rows(_metrics())
    assert _status(rows, "'route invalidated' on a recenter cycle -- the pre-R1 letter (stall re-ranks apart)") == "INFO"
    assert _status(rows, "re-routes by cause: on recenter cycles / all (R1 watch)") == "NA", "a pre-RCAUSE metrics dict"


H1 = ("h1_df922c9_1", "h1_df922c9_2")
_HAVE_H1 = SLOW and all(os.path.exists(os.path.join(RUNS, r, "verdict.json")) for r in H1)
_SKIP_H1 = "opt-in (AETHER_SLOW_TESTS=1) and needs the H1 run dirs (logs_local is local-only)"


def _have_rclpy():
    try:
        import rclpy.serialization  # noqa: F401
        import sensor_msgs.msg  # noqa: F401
    except ImportError:
        return False
    return True


@pytest.fixture(scope="module")
def h1_metrics():
    return [PG.run_metrics(os.path.join(RUNS, r), use_bag=_have_rclpy()) for r in H1]


@pytest.mark.skipif(not _HAVE_H1, reason=_SKIP_H1)
def test_program_gates_reproduce_the_judges_h1_table(h1_metrics):
    m1, m2 = h1_metrics
    assert (m1["path_blocked_after_liftoff"] + m1["target_rejected_after_liftoff"], m2["path_blocked_after_liftoff"] + m2["target_rejected_after_liftoff"]) == (185, 14)
    assert (m1["longest_block_train"], m2["longest_block_train"]) == (181, 3)
    assert (m1["mode_flips"]["flips"], m2["mode_flips"]["flips"]) == (1, 1)
    assert (m1["trigger2"]["hits"], m2["trigger2"]["hits"]) == (1, 5)
    assert (round(m1["commit_dwell"]["median_commit_to_release_s"], 2), round(m2["commit_dwell"]["median_commit_to_release_s"], 2)) == (2.25, 2.59)
    assert (round(m1["commit_dwell"]["median_last_age_s"], 2), round(m2["commit_dwell"]["median_last_age_s"], 2)) == (1.98, 2.23)
    assert m2["recenter_invalidations"]["total"] == 114 and m2["recenter_invalidations"]["on_recenter_cycle"] == 111
    assert m2["recenter_invalidations"]["other_lines"] == [1055, 1060, 1078]
    top = m2["alternation"][0]
    assert top["pair"] == [286, 326] and top["selections"] == [52, 51]
    assert m1["net_displacement"]["bins_m"] == [11.5, 11.4, 0.1, 0.1]
    assert (m1["end_reason"], m2["end_reason"]) == ("settled", "cap")
    assert (m1["rooms_entered"], m2["rooms_entered"]) == (["EAST"], ["WEST"])
    assert m1["longest_stationary_not_done_s"] >= 180.0
    assert [r["cluster"] for r in m2["retirements"]] == [276, 295, 300, 302, 316, 323, 324, 40]
    assert m1["refusals"]["bridge_unmatched_last_counter"] == 567 and m2["refusals"]["bridge_unmatched_last_counter"] == 66


@pytest.mark.skipif(not _HAVE_H1, reason=_SKIP_H1)
def test_the_independent_ban_reading_is_red_on_the_h1_parent_flights(h1_metrics):
    m1, m2 = h1_metrics
    b1, b2 = m1["refusals"]["ban"], m2["refusals"]["ban"]
    a1, a2 = m1["refusals"]["ban_all_causes"], m2["refusals"]["ban_all_causes"]
    assert (a1["banned_tuples"], a2["banned_tuples"]) == (2, 3)
    assert (a1["emissions_after_ban"], a2["emissions_after_ban"]) == (27, 1306)
    assert (b1["banned_tuples"], b2["banned_tuples"]) == (1, 3)
    assert (b1["emissions_after_ban"], b2["emissions_after_ban"]) == (24, 1299)
    assert b1["banned_vertices"] == [[12.03, 1.66, 2.04]]
    assert b2["banned_vertices"] == [[-5.75, -7.27, 2.05], [-6.69, -12.23, 2.33]] and b2["banned_goals"] == [[-7.3, -15.1, 2.5]]
    assert [e["line"] for e in b2["events"]] == [1069, 1207, 4020]
    for m in (m1, m2):
        rows = PG.h1b_rows(m)
        assert _status(rows, "0 emissions of a banned tuple after its ban") == "FAIL"
        assert _status(rows, "ban cross-check: planner 'emission banned' lines vs the ban reading") == "WARN"
    assert _status(PG.h1b_rows(m2), PG.W3_ROW) == "WARN"
    assert (m1["refusals"]["accepts_of_latched_tuple"], m2["refusals"]["accepts_of_latched_tuple"]) == (16, 1223)
    assert (m1["refusals"]["braking_exact_reaccepts"], m2["refusals"]["braking_exact_reaccepts"]) == (5, 7)


@pytest.mark.skipif(not _HAVE_H1, reason=_SKIP_H1)
def test_the_cf_readings_on_the_h1_parent_flights(h1_metrics):
    m1, m2 = h1_metrics
    for m, flips in ((m1, 0.233), (m2, 0.05)):
        ge = m["gain_exit_watch"]
        assert (ge["gain_exits"], ge["episodes"], ge["episodes_by_end"], ge["episodes_by_cause"]) == (0, 1, {"open": 1}, {"ring": 1})
        assert m["mode_flip_causes"] == {"local->global (ring)": 1} and m["mode_flips"]["per_min"] == flips
        assert m["alternation"] == m["alternation_all"] and m["alternation_cross_episode"] == []
        rows = PG.h1b_rows(m)
        assert _status(rows, "mode flips by cause (the H1b flip branch)") == "INFO"
        assert _status(rows, "pilot FINAL refusals the planner never registered (S3-3/S3-4 tokens)") == "NA"
        assert m["refusals"]["latch_sources"]["final_refusals"] == 0
    assert m2["alternation"][0] == {"pair": [286, 326], "switches": 102, "selections": [52, 51]}
    assert (m1["refusals"]["ban"]["sources"], m2["refusals"]["ban"]["sources"]) == ({"inferred": 1}, {"inferred": 3})
    assert (m1["refusals"]["ban"]["emissions_after_ban"], m2["refusals"]["ban"]["emissions_after_ban"]) == (24, 1299)
    assert (m1["refusals"]["accepts_of_latched_tuple"], m2["refusals"]["accepts_of_latched_tuple"]) == (16, 1223)
    w1, w2 = m1["memory_routing_watch"], m2["memory_routing_watch"]
    assert (w1["selections"], w1["goal_beyond_window"], w1["retired_beyond_window"]) == (4, 4, {})
    assert (w2["selections"], w2["goal_beyond_window"]) == (115, 114)
    assert (w2["retired_beyond_window"], w2["retired_near_window_edge"]) == ({"shell-blocked": 1}, {"shell-blocked": 1})
    row = "GLOBAL routing beyond the window / horizon proxy (S3-5, derived)"
    assert (_status(PG.h1b_rows(m1), row), _status(PG.h1b_rows(m2), row)) == ("INFO", "WARN")
    for m, rel in ((m1, {"arrived": 5, "gain collapsed": 7, "pilot refused": 5}),
                   (m2, {"arrived": 6, "gain collapsed": 9, "pilot refused": 3})):
        rows = PG.h1b_rows(m)
        assert m["refusals"]["ban"]["token_crosscheck"] == {"linked": 0, "agree": 0, "disagree": []}
        assert _status(rows, "ban token vs the reader's own nearest-emission match (S3-0 independence)") == "NA"
        assert m["alternation_arrival_separated"] == []
        assert _status(rows, "gate switches an arrival / DONE separates (S3-5 MINOR 3 watch)") == "INFO"
        ls = m["local_stall_watch"]
        assert ls["releases_by_reason"] == rel and m["refusals"]["local_releases"] == rel
        assert (ls["stall_abandons"], ls["with_pivot_token"], ls["capped_episodes"], ls["capped_cycles"]) == (0, 0, 0, 0)
        assert _status(rows, "LOCAL stall abandons / capped episodes (R5C6 + CF)") == "INFO"


@pytest.mark.skipif(not (_HAVE_H1 and _have_rclpy()), reason=_SKIP_H1 + " + a sourced ROS 2 (rclpy)")
def test_window_origins_come_bit_exact_from_the_h1_bags(h1_metrics):
    w1, w2 = h1_metrics[0]["window_origins"], h1_metrics[1]["window_origins"]
    assert w1["source"].startswith("bag") and w1["recenters"] == 6 and w1["unresolved"] == 0 and w1["replay_differs"] == []
    assert w2["recenters"] == 116 and w2["unresolved"] == 0 and len(w2["replay_differs"]) == 11
    assert {"line": 1574, "replay": [-82, -91, -12], "bag": [-82, -92, -12]} in w2["replay_differs"]
    by_room = h1_metrics[1]["never_in_window"]["by_room"]
    assert by_room["NORTH"]["never_in_window"] == 38107 and by_room["WEST"]["never_in_window"] == 0
    assert [(c["vertices"], c["banned"]) for c in h1_metrics[1]["route_components"]] == [(2, 1), (2, 1)]


@pytest.mark.skipif(not (_HAVE_H1 and _have_rclpy()), reason=_SKIP_H1 + " + a sourced ROS 2 (rclpy)")
def test_program_gates_reproduce_the_h1_coverage_at_t300(h1_metrics):
    out = [m["coverage_at"]["t+300"] for m in h1_metrics]
    assert [round(c["pct"], 2) for c in out] == [28.18, 32.40]
    assert out[0]["covered"] == 115606
    assert h1_metrics[0]["coverage_at"]["t+600"]["flight_ended_before"] is True
    assert h1_metrics[1]["coverage_at"]["t+600"]["flight_ended_before"] is False


H1B = ("h1b_20c1dc0_1", "h1b_20c1dc0_2")
_HAVE_H1B = SLOW and all(os.path.exists(os.path.join(RUNS, r, "verdict.json")) for r in H1B)
_SKIP_H1B = "opt-in (AETHER_SLOW_TESTS=1) and needs the H1b run dirs (logs_local is local-only)"


@pytest.fixture(scope="module")
def h1b_metrics():
    return [PG.run_metrics(os.path.join(RUNS, r), use_bag=False) for r in H1B]


@pytest.mark.skipif(not _HAVE_H1B, reason=_SKIP_H1B)
def test_rcause_reproduces_the_h1b_read_on_both_runs(h1b_metrics):
    m1, m2 = h1b_metrics
    r1, r2 = m1["recenter_invalidations"], m2["recenter_invalidations"]
    assert (r1["blocked_on_recenter"], r2["blocked_on_recenter"]) == (1, 0)
    assert [x["line"] for x in r1["blocked_on_recenter_lines"]] == [1515]
    assert (r1["on_recenter_cycle"], r2["on_recenter_cycle"]) == (4, 4)
    assert r1["by_cause_on_recenter"] == {"blocked": 1, "dissolved": 2, "ban": 1}
    assert r2["by_cause_on_recenter"] == {"dissolved": 4}
    assert (r1["sources"], r2["sources"]) == ({"inferred": 9}, {"inferred": 16})
    assert (m1["refusals_unthrottled"]["count"], m2["refusals_unthrottled"]["count"]) == (5, 11)
    assert m2["refusals_unthrottled"]["by_cause"] == {"path-blocked": 11}
    warn = [m["path_blocked_after_liftoff"] + m["target_rejected_after_liftoff"] + m["target_latched_after_liftoff"] for m in (m1, m2)]
    assert warn == [0, 4]
    g1, g2 = m1["commit_dwell"]["at_or_above_gmin"], m2["commit_dwell"]["at_or_above_gmin"]
    assert (round(g1["median_commit_to_release_s"], 2), round(g2["median_commit_to_release_s"], 2)) == (2.42, 1.20)
    assert (g1["commitments"], g2["commitments"]) == (24, 60)
    assert (round(m1["commit_dwell"]["median_commit_to_release_s"], 2), round(m2["commit_dwell"]["median_commit_to_release_s"], 2)) == (0.40, 0.40)
    w1 = [(w["t_end_rel"], w["fallback"], w["total"]) for w in m1["stamp_skew_windows"]["windows"][:3]]
    assert w1 == [(21.4, 3750, 3750), (51.5, 3750, 3750), (81.6, 1382, 3751)]
    w2 = [w["fallback"] for w in m2["stamp_skew_windows"]["windows"]]
    assert w2[:3] == [3679, 3750, 2081] and w2[-1] == 1865
    assert (r1["by_outcome"], r2["by_outcome"]) == ({"route": 9}, {"route": 16})
    c1, c2 = m1["uncommitted_local_churn"], m2["uncommitted_local_churn"]
    assert (c1["uncommitted_cycles"], c2["uncommitted_cycles"]) == (0, 0)
    assert [(c["below_gmin"]["cycles"], c["below_gmin"]["changes"], c["below_gmin"]["changes_per_min"]) for c in (c1, c2)] == [
        (204, 204, 178.46), (24, 24, 189.34)]
    want = {
        "RC4 signature: blocked-segment 'route invalidated' on a recenter cycle (R1)": ("PASS", "PASS"),
        "'route invalidated' on a recenter cycle -- the pre-R1 letter (stall re-ranks apart)": ("WARN", "WARN"),
        PG.W2_LETTER_ROW: ("INFO", "WARN"),
        PG.W2_ROW: ("PASS", "PASS"),
        "pilot refusals after liftoff, throttled WARN lines (blocked + rejected + latched) -- the pre-R5 reading": ("INFO", "INFO"),
        "median commit-to-release dwell, commitments made at >= G_min (R2)": ("PASS", "FAIL"),
        "median commit-to-release dwell, all commitments -- the pre-R2 reading": ("WARN", "WARN"),
        "shim stamp-skew windows in flight: fallback per window (F7 watch)": ("WARN", "WARN"),
        "route-invalidation cause token vs the reader's log evidence (RCAUSE)": ("NA", "NA"),
    }
    for gate, (s1, s2) in want.items():
        assert (_status(PG.h1b_rows(m1), gate), _status(PG.h1b_rows(m2), gate)) == (s1, s2), gate


@pytest.mark.skipif(not _HAVE_H1B, reason=_SKIP_H1B)
def test_rstart_reads_the_h1b_f3_reversals_on_both_runs(h1b_metrics):
    m1, m2 = h1b_metrics
    r1, r2 = m1["route_start_watch"], m2["route_start_watch"]
    keys = ("selections", "no_bearing_or_yaw", "at_goal", "pivots", "reversals", "reversals_one_node_ranking", "reversals_goal_behind")
    assert tuple(r1[k] for k in keys) == (14, 1, 1, 11, 8, 3, 2)
    assert tuple(r2[k] for k in keys) == (24, 0, 2, 11, 6, 5, 0)
    assert [(x[0], x[2]) for x in r1["reversal_lines"]] == [(795, 1), (815, 1), (921, 1), (1439, 3), (1515, 2), (1590, 4), (1778, 2), (1790, 2)]
    assert [(x[0], x[2]) for x in r2["reversal_lines"]] == [(1183, 1), (1288, 1), (1749, 2), (2073, 1), (2361, 1), (2460, 1)]
    turns = {x[0]: x[3] for x in r1["reversal_lines"]}
    assert [round(turns[n]) for n in (1515, 1590, 1778)] == [145, 167, 120]
    assert (r1["starts_by_cost"], r2["starts_by_cost"]) == (0, 0)
    assert (_status(PG.h1b_rows(m1), PG.RS_ROW), _status(PG.h1b_rows(m2), PG.RS_ROW)) == ("INFO", "INFO")



@pytest.mark.skipif(not _HAVE_H1B, reason=_SKIP_H1B)
def test_adoption_watch_reads_the_h1b_copt_d_trigger_on_both_runs(h1b_metrics):
    m1, m2 = h1b_metrics
    a1, a2 = m1["adoption_watch"], m2["adoption_watch"]
    keys = ("adoptions", "dissolution_reroutes", "arrivals", "dissolution_reroutes_per_arrival", "near_goal_dissolution_reroutes")
    assert tuple(a1[k] for k in keys) == (0, 4, 1, 4.0, 2)
    assert tuple(a2[k] for k in keys) == (0, 14, 2, 7.0, 8)
    assert (_status(PG.h1b_rows(m1), PG.AD_ROW), _status(PG.h1b_rows(m2), PG.AD_ROW)) == ("WARN", "WARN")
    assert (m1["tokens_after_liftoff"]["successor_adopted"], m2["tokens_after_liftoff"]["successor_adopted"]) == (0, 0)
    for m in (m1, m2):
        bk = m["brake_watch"]
        assert (bk["brakes"], bk["released"], bk["reselections"]) == (0, {"slowed": 0, "bound": 0, "no_velocity": 0},
                                                                      {"route": 0, "unroutable": 0, "done": 0})
        assert [m["tokens_after_liftoff"][k] for k in ("braking_before_turn", "brake_released", "brake_reselect_uncounted",
                                                        "brake_reselect_spent")] == [0, 0, 0, 0]
        assert _status(PG.h1b_rows(m), PG.BK_ROW) == "INFO"

@pytest.mark.skipif(not _HAVE_H1, reason=_SKIP_H1)
def test_rcause_the_r1_re_reading_stays_red_on_rc4s_own_flight(h1_metrics):
    m1, m2 = h1_metrics
    r1, r2 = m1["recenter_invalidations"], m2["recenter_invalidations"]
    assert (r2["on_recenter_cycle"], r2["blocked_on_recenter"]) == (111, 109)
    assert r2["by_cause_on_recenter"] == {"blocked": 109, "dissolved": 2}
    assert (r1["on_recenter_cycle"], r1["blocked_on_recenter"]) == (2, 0)
    gate = "RC4 signature: blocked-segment 'route invalidated' on a recenter cycle (R1)"
    assert (_status(PG.h1b_rows(m1), gate), _status(PG.h1b_rows(m2), gate)) == ("PASS", "FAIL")


H1BP = ("h1bp_960092b_1", "h1bp_960092b_2")
_HAVE_H1BP = SLOW and all(os.path.exists(os.path.join(RUNS, r, "verdict.json")) for r in H1BP)
_SKIP_H1BP = "opt-in (AETHER_SLOW_TESTS=1) and needs the H1b' run dirs (logs_local is local-only)"


@pytest.fixture(scope="module")
def h1bp_metrics():
    return [PG.run_metrics(os.path.join(RUNS, r), use_bag=False) for r in H1BP]


def _v3_rows(m):
    rows = PG.h1b_rows(m)
    return tuple(_status(rows, g) for g in (PG.BB_GATE_ROW, PG.BB_LETTER_ROW, PG.BB_WATCH_ROW))


@pytest.mark.skipif(not _HAVE_H1BP, reason=_SKIP_H1BP)
def test_v3_h1bp_run2_bridged_spells_pass_v3_and_fail_the_letter(h1bp_metrics):
    m1, m2 = h1bp_metrics
    b2 = m2["global_ban_watch"]
    assert b2["ban_blocked_clusters"] == [108, 120, 134]
    assert b2["spells"] == [[108, 92.15, 6.3, "bridged"], [120, 92.15, 6.3, "bridged"], [134, 92.15, 6.3, "scored"]]
    assert (b2["retired_ban_blocked"], b2["spells_over_bound"], b2["spell_contradictions"]) == ([], [], [])
    assert (b2["spells_transient"], b2["spells_retire_rule"]) == (3, [])
    assert next(r.value for r in PG.h1b_rows(m2) if r.gate == PG.BB_LETTER_ROW) == [108, 120, 134]
    assert _v3_rows(m2) == ("PASS", "WARN", "WARN")
    b1 = m1["global_ban_watch"]
    assert (b1["ban_blocked_clusters"], b1["spells"]) == ([], [])
    assert _v3_rows(m1) == ("PASS", "INFO", "INFO")
    for m in (m1, m2):
        bk = m["brake_watch"]
        assert (bk["stop_model"], bk["brakes"], bk["brake_targets_ringed"], bk["warn"]) == (None, 0, 0, [])


@pytest.mark.skipif(not _HAVE_H1B, reason=_SKIP_H1B)
def test_v3_h1b_run1_retired_ban_blocked_fails_v3_and_the_letter(h1b_metrics):
    m1, m2 = h1b_metrics
    b1 = m1["global_ban_watch"]
    assert b1["retired_ban_blocked"] == [85, 306]
    assert b1["ban_blocked_clusters"] == [85, 95, 105, 108, 241, 263, 265, 306]
    assert b1["spells"] == [
        [85, 70.15, 41.54, "retire-rule"], [95, 70.15, 24.46, "scored"], [105, 70.15, 41.54, "retire-rule"],
        [108, 70.15, 41.54, "scored"], [241, 70.15, 41.54, "retire-rule"], [263, 70.15, 41.54, "retire-rule"],
        [265, 70.15, 41.54, "retire-rule"], [85, 131.79, 59.95, "retired"], [105, 131.79, 60.74, "retire-rule"],
        [108, 131.79, 60.74, "retire-rule"], [306, 134.75, 60.19, "retired"]]
    assert b1["spells_over_bound"] == [[85, 131.79, 59.95, "retired"], [306, 134.75, 60.19, "retired"]]
    assert b1["spells_retire_rule"] == [
        [85, 70.15, "reopened", 61.64], [105, 70.15, "reopened", 61.64], [241, 70.15, "scored", 61.64],
        [263, 70.15, "done", 124.78], [265, 70.15, "done", 124.78], [105, 131.79, "done", 63.14], [108, 131.79, "done", 63.14]]
    assert (b1["spells_transient"], b1["spell_contradictions"], b1["ban_blocked_bound_s"]) == (9, [], 60.0)
    assert _v3_rows(m1) == ("FAIL", "WARN", "INFO")
    assert _v3_rows(m2) == ("PASS", "INFO", "INFO")
    for m in (m1, m2):
        assert (m["brake_watch"]["stop_model"], m["brake_watch"]["brake_targets_ringed"]) == (None, 0)


@pytest.mark.skipif(not _HAVE_H1B, reason=_SKIP_H1B)
def test_v3_the_retire_rules_ranking_model_reproduces_the_planners_own_count_on_h1b_run1():
    d = os.path.join(RUNS, H1B[0])
    v = json.load(open(os.path.join(d, "verdict.json"), encoding="utf-8"))
    lines = open(os.path.join(d, "launch.log"), encoding="utf-8", errors="replace").read().splitlines()
    lv = PG.LogView.from_lines(lines)
    lift = v["lifecycle"]["liftoff_t"]
    rankings, stalls = PG.ranking_ledger(lv, lift)
    got = []
    for sp in PG.ban_blocked_spells(lv, lift, v["end_t"])["spells"]:
        if sp["closure"] != "retired" or sp["line"] is None:
            continue
        k = int(PG.RETIRED_RE.search(lines[sp["close_line"] - 1]).group(2))
        own = next(n for n, _, _ in rankings if n > sp["close_line"])
        counted = sum(1 for n, _ in PG.counted_rankings(sp["cluster"], sp["line"], rankings, stalls) if n <= own)
        got.append((sp["cluster"], sp["line"], sp["close_line"], k, counted))
    assert got == [(85, 1774, 2713, 171, 171), (306, 1817, 2760, 178, 178)]


def _w_arm(c):
    return aether(f"LOCAL → GLOBAL: streak 3 ≥ 3, routing to cluster {c} (1 hops, approach (4.00, 2.00, 2.30))")


def test_w1_flips_drop_the_two_flips_of_each_trivial_arrival_episode():
    lines = [node(T0 + 6, "t"), plan("Local", (0, 0, 2), (1, 0, 2)),
             node(T0 + 10, "t"), _w_arm(7), plan("Global", (0, 0, 2), (4, 2, 2.3)),
             node(T0 + 10.5, "t"), aether(_ARRIVED.format(c=7)), plan("Local", (4, 2, 2.3), (5, 2, 2)),
             node(T0 + 20, "t"), _w_arm(8), plan("Global", (0, 0, 2), (4, 2, 2.3)),
             node(T0 + 21.5, "t"), plan("Global", (2, 1, 2), (4, 2, 2.3)),
             node(T0 + 23, "t"), aether(_ARRIVED.format(c=8)), plan("Local", (4, 2, 2.3), (5, 2, 2)),
             node(T0 + 30, "t"), _w_arm(9),
             aether("GLOBAL: arrived at cluster 9 at its selection — the goal lies 0.40 m away, within arrival_radius: no "
                    "route installed, no brake; dwelling 2.0 s at the goal (4.00, 2.00, 2.30) facing the cluster; the "
                    "visit is recorded when the dwell ends"),
             plan("Global", (4, 2, 2.3), (4, 2, 2.3)),
             node(T0 + 31, "t"), plan("Global", (4, 2, 2.3), (4, 2, 2.3)),
             node(T0 + 32, "t"), aether("GLOBAL: dwell at cluster 9 complete after 2.00 s (6 cycles) — visit recorded "
                                        "(1 of 3); switching to LOCAL"),
             plan("Local", (4, 2, 2.3), (6, 2, 2))]
    v = view(lines)
    eps = PG.global_episodes(v)
    assert [(e["end"], round(e["end_t"] - e["arm_t"], 1)) for e in eps] == [("arrived", 0.5), ("arrived", 3.0), ("arrived", 0.0)]
    w1 = PG.mode_flips_without_trivial(v.analysis.plans, eps, T0 + 5, T0 + 100, 2.0)
    assert (w1["letter_flips"], w1["trivial_episodes"], w1["removed"], w1["flips"], w1["per_min"]) == (6, 2, 4, 2, 1.0)
    assert PG.mode_flips(v.analysis.plans, T0 + 5, T0 + 100, 2.0)["flips"] == w1["letter_flips"]
    late = PG.mode_flips_without_trivial(v.analysis.plans, eps, T0 + 15, T0 + 100, 2.0)
    assert (late["trivial_episodes"], late["removed"], late["letter_flips"], late["flips"]) == (1, 2, 3, 1)


def _w2_ref(t, cause="path-blocked"):
    return pilot(t, f"target refusal published: ENU=(1.00,2.00,1.50) cause={cause} class=transient")


def _w2_hold(t):
    return pilot_warn(t, "held target invalidated: ENU=(9.00,9.00,1.00) blocking OCCUPIED cell=(1, 1, 1). Hover-holding at current pose.")


def test_w2_refusals_split_plain_from_post_hold_and_read_the_bursts():
    lines = [_w2_hold(T0 + 4.0), _w2_ref(T0 + 4.5),
             _w2_ref(T0 + 5.2),
             _w2_ref(T0 + 10.0),
             _w2_ref(T0 + 11.5),
             _w2_ref(T0 + 15.0, "held-target-invalidated"),
             _w2_hold(T0 + 21.6), _w2_ref(T0 + 23.1),
             _w2_ref(T0 + 30.0, "target-cell-rejected"),
             _w2_ref(T0 + 31.6, "previously-invalidated")]
    w2 = PG.refusal_split(view(lines), T0 + 5)
    assert w2 == {"count": 6, "plain": 3, "post_hold": 3, "bursts": 5, "longest_burst": 2}
    assert PG.refusal_split(view(lines), None)["count"] == 7


def test_w1_w2_w3_rows_sit_beside_their_letters():
    rows = PG.h1b_rows(_metrics(mode_flips={"per_min": 5.51}, mode_flips_w1={"per_min": 3.9, "trivial_episodes": 7, "removed": 14}))
    assert (_status(rows, PG.W1_ROW), _status(rows, PG.W1_LETTER_ROW)) == ("PASS", "WARN")
    assert _status(PG.h1b_rows(_metrics()), PG.W1_LETTER_ROW) == "INFO"
    assert _status(PG.h1b_rows(_metrics(mode_flips_w1=None)), PG.W1_ROW) == "NA"
    w2 = {"count": 13, "plain": 1, "post_hold": 12, "bursts": 7, "longest_burst": 4}
    rows = PG.h1b_rows(_metrics(refusals_w2=w2, refusals_unthrottled={"count": 13, "by_cause": {}, "channel": 13}))
    assert (_status(rows, PG.W2_ROW), _status(rows, PG.W2_LETTER_ROW), _status(rows, PG.W2_WATCH_ROW)) == ("PASS", "WARN", "INFO")
    assert next(r.value for r in rows if r.gate == PG.W2_WATCH_ROW) == {"post_hold": 12, "longest_burst": 4, "bursts": 7}
    no_ch = PG.h1b_rows(_metrics(refusals_unthrottled={"count": 0, "by_cause": {}, "channel": 0}))
    assert (_status(no_ch, PG.W2_ROW), _status(no_ch, PG.W2_WATCH_ROW), _status(no_ch, PG.W2_LETTER_ROW)) == ("NA", "NA", "NA")
    two = _metrics(refusals=_refusals(ban=_ban(banned_vertices=[[1, 1, 2], [2, 2, 2]])),
                   banned_vertex_classes=[{"node": 21, "t": 311.57, "class": "pivot-reveal"},
                                          {"node": 37, "t": 442.68, "class": "post-brake start"}])
    row = next(r for r in PG.h1b_rows(two) if r.gate == PG.W3_ROW)
    assert row.status == "WARN" and row.value == {"count": 2, "by_class": {"pivot-reveal": 1, "post-brake start": 1},
                                                  "vertices": [[21, 311.57, "pivot-reveal"], [37, 442.68, "post-brake start"]]}
    one = _metrics(refusals=_refusals(ban=_ban(banned_vertices=[[1, 1, 2]])))
    assert _status(PG.h1b_rows(one), PG.W3_ROW) == "INFO"


def _w3_ban(x, y, n):
    return aether(f"GLOBAL emission banned: ENU=({x:.2f}, {y:.2f}, 2.00) — the pilot refused this node {n} for good (final); "
                  "never emitted again this flight, it stays a routing vertex (the planner's leg reads clear); exempt from "
                  "graph spacing (a replacement mints >= 3 cells away)")


def _w3_refusal(t, x, y):
    return pilot(t, f"target refusal published: ENU=({x:.2f},{y:.2f},2.00) cause=held-target-invalidated class=final")


def test_w3_banned_vertices_are_classed_post_brake_pivot_reveal_or_other():
    lines = [node(T0 + 10, "t"), shim(T0 + 10, 0.0, (0.0, 0.0, 2.0)), plan("Global", (0, 0, 2), (5, 0, 2)),
             node(T0 + 10.4, "t"), plan("Global", (0.5, 0, 2), (5, 0, 2)),
             _w3_refusal(T0 + 10.8, 5, 0), _w3_ban(5, 0, 3),
             node(T0 + 20, "t"), shim(T0 + 20, 0.0, (0.0, 0.0, 2.0)), plan("Global", (0, 0, 2), (0, 5, 2)),
             _w3_refusal(T0 + 20.5, 0, 5), _w3_ban(0, 5, 4),
             node(T0 + 30, "t"), shim(T0 + 30, 0.0, (0.0, 0.0, 2.0)), plan("Global", (0, 0, 2), (3, 3, 2)),
             node(T0 + 30.4, "t"), aether(TS_RELEASED_SLOWED), plan("Global", (0, 0, 2), (-5, 0, 2)),
             _w3_refusal(T0 + 31.0, -5, 0), _w3_ban(-5, 0, 5)]
    v = view(lines)
    ban = PG.global_ban_reading(v, T0 + 5)
    assert ban["banned_vertices"] == [[5.0, 0.0, 2.0], [0.0, 5.0, 2.0], [-5.0, 0.0, 2.0]]
    got = [(c["node"], c["class"], c["turn_deg"]) for c in PG.banned_vertex_classes(v, T0 + 5, ban)]
    assert got == [(3, "other", 0.0), (4, "pivot-reveal", 90.0), (5, "post-brake start", 180.0)]
    assert [c["class"] for c in PG.banned_vertex_classes(v, T0 + 5, ban, pivot_deg=90.0)][1] == "pivot-reveal"
    assert [c["class"] for c in PG.banned_vertex_classes(v, T0 + 5, ban, pivot_deg=90.1)][1] == "other"


H1BPP = ("h1bpp_7876177_1", "h1bpp_7876177_2")
_HAVE_H1BPP = SLOW and all(os.path.exists(os.path.join(RUNS, r, "verdict.json")) for r in H1BPP)
_SKIP_H1BPP = "opt-in (AETHER_SLOW_TESTS=1) and needs the H1b'' run dirs (logs_local is local-only)"


@pytest.fixture(scope="module")
def h1bpp_metrics():
    return [PG.run_metrics(os.path.join(RUNS, r), use_bag=False) for r in H1BPP]


@pytest.mark.skipif(not _HAVE_H1BPP, reason=_SKIP_H1BPP)
def test_w1_w3_rulings_reproduce_the_h1bpp_read(h1bpp_metrics):
    m1, m2 = h1bpp_metrics
    assert (m1["mode_flips_w1"]["per_min"], m2["mode_flips_w1"]["per_min"]) == (3.901, 2.004)
    assert (m1["mode_flips_w1"]["trivial_episodes"], m1["mode_flips_w1"]["removed"]) == (7, 14)
    assert (m1["mode_flips"]["per_min"], m2["mode_flips"]["per_min"]) == (5.507, 2.004)
    w2 = [{k: m["refusals_w2"][k] for k in ("plain", "post_hold", "longest_burst")} for m in (m1, m2)]
    assert w2 == [{"plain": 1, "post_hold": 12, "longest_burst": 4}, {"plain": 0, "post_hold": 4, "longest_burst": 1}]
    assert [(c["node"], round(c["t"], 1), c["class"]) for c in m1["banned_vertex_classes"]] == [
        (21, 311.6, "pivot-reveal"), (37, 442.7, "post-brake start")]
    assert m2["banned_vertex_classes"] == []
    want = {PG.W1_ROW: ("PASS", "PASS"), PG.W1_LETTER_ROW: ("WARN", "INFO"), PG.W2_ROW: ("PASS", "PASS"),
            PG.W2_LETTER_ROW: ("WARN", "INFO"), PG.W2_WATCH_ROW: ("INFO", "INFO"), PG.W3_ROW: ("WARN", "INFO"),
            PG.BB_GATE_ROW: ("PASS", "PASS")}
    for gate, st in want.items():
        assert (_status(PG.h1b_rows(m1), gate), _status(PG.h1b_rows(m2), gate)) == st, gate


@pytest.mark.skipif(not _HAVE_H1BPP, reason=_SKIP_H1BPP)
def test_u3_matcher_on_the_h1bpp_flights_349_is_not_u3_355_is(h1bpp_metrics):
    m1, m2 = h1bpp_metrics
    assert PART_V_S in [tuple(round(v, 5) for v in p) for p in m1["partitions"]] and len(m1["partitions"]) == 4
    hits = [[h["cluster"] for h in PG.retirements_at_flagged(m["retirements"], m["frame_offset"], [U3_SLOT], m["partitions"])]
            for m in (m1, m2)]
    assert hits == [[533], [355]]
    parent = [[h["cluster"] for h in PG.retirements_at_flagged(m["retirements"], m["frame_offset"], [U3_SLOT], [])]
              for m in (m1, m2)]
    assert parent == [[533, 349], [355]]


@pytest.mark.skipif(not (_HAVE_H1BPP and _HAVE_H1B and _HAVE_H1BP), reason=_SKIP_H1BPP + " (+ the H1b / H1b' run dirs)")
def test_w2_post_hold_share_across_the_six_h1b_family_flights(h1b_metrics, h1bp_metrics, h1bpp_metrics):
    ms = list(h1b_metrics) + list(h1bp_metrics) + list(h1bpp_metrics)
    assert [(m["refusals_w2"]["post_hold"], m["refusals_w2"]["count"]) for m in ms] == [
        (5, 5), (10, 11), (9, 10), (11, 11), (12, 13), (4, 4)]


@pytest.mark.skipif(not (_HAVE_H1BPP and _have_rclpy()), reason=_SKIP_H1BPP + " + a sourced ROS 2 (rclpy)")
def test_u3_flight_evidence_on_the_h1bpp_bags_keeps_to_the_slots_side_of_part_v_s():
    from aether_harness import done_reachability as DR

    got = []
    for r in H1BPP:
        d = os.path.join(RUNS, r)
        v = json.load(open(os.path.join(d, "verdict.json"), encoding="utf-8"))
        frames = DR.frontier_frames(os.path.join(d, "bag"), "drone_1", float(v["t0"]))
        off = v["coverage"]["offset"]
        parts = DR.world_partitions(v["world"]["path"])
        (new,) = DR.clusters_in_regions(frames, [U3_SLOT], off, parts)
        (old,) = DR.clusters_in_regions(frames, [U3_SLOT], off, [])
        got.append(((new["frames_with_cluster"], new["first_t_rel"], new["at"][:2]),
                    (old["frames_with_cluster"], old["first_t_rel"], old["at"][:2])))
    assert got == [((978, 216.59, (6.09, 12.58)), (1358, 80.83, (4.77, 10.61))),
                   ((918, 91.33, (5.57, 12.23)), (918, 91.33, (5.57, 12.23)))]


def test_unobs_labels_read_the_planner_lines_and_their_fates():
    lines = [node(T0 + 1, "t"),
             aether(unobs_label(351, 57, (-15.36, -6.21, 2.30), (-15.50, -6.70, 1.10), (-15.30, -5.70, 3.50), faces=83,
                                how="(37887 poses, 536504 rays)")),
             node(T0 + 10, "t"),
             aether(unobs_label(*UNOBS_SLOT)),
             aether("UNOBS: residue cluster 14 dissolved — one of its 65 cells changed state under observation; its successors are "
                    "judged afresh"),
             aether(unobs_label(15, 64, (8.31, 12.11, 2.30), (8.30, 11.70, 1.10), (8.50, 12.50, 3.50), faces=69,
                                how="(inherited from residue cluster 14: its cells and faces a subset, its search box no weaker)")),
             aether("UNOBS: residue cluster 351 released — its search box changed: a pose at (-14.10, -6.30, 2.30) images its "
                    "UNKNOWN face (-77, -31, 11)->(-78, -31, 11) — back in the live set"),
             aether("UNOBS: residue cluster 999 released — its search box changed: no longer provable (the ray budget spent) — back "
                    "in the live set"),
             aether("UNOBS: DONE with 1 unobservable residue cluster(s), 64 cells (ids 15) — reported, not clusters (U3): never "
                    "retired, not completion counter-evidence")]
    r = PG.unobs_labels(view(lines))
    assert [(x["cluster"], x["cells"], x["faces"], x["poses"], x["rays"], x["inherited_from"], x["fate"]) for x in r["labels"]] == [
        (351, 57, 83, 37887, 536504, None, "released"), (14, 65, 70, 69492, 1578175, None, "dissolved"),
        (15, 64, 69, None, None, 14, "standing")]
    assert r["labels"][0]["centroid"] == [-15.36, -6.21, 2.3] and r["labels"][0]["box_lo"] == [-15.5, -6.7, 1.1]
    assert r["labels"][0]["release"].startswith("a pose at (-14.10, -6.30, 2.30) images")
    assert (r["standing"], r["standing_cells"], r["released"], r["dissolved"]) == (1, 64, 1, 1)
    assert r["last_done_note"]["clusters"] == 1 and r["last_done_note"]["cells"] == 64
    after = PG.tokens_after(view(lines), T0 + 5)
    assert [after[k] for k in ("unobs_residue", "unobs_released", "unobs_dissolved", "unobs_done")] == [2, 2, 1, 1]
    empty = PG.unobs_labels(view([node(T0, "t")]))
    assert (empty["labels"], empty["standing"], empty["last_done_note"]) == ([], 0, None)


def test_unobs_tripwire_passes_labels_inside_the_flagged_regions_and_fails_any_outside():
    def reading(labels, offset=H1BPP_R2_OFFSET, flagged=UNOBS_FLAGGED, partitions=UNOBS_PARTITIONS):
        lines = [node(T0 + 10, "t")] + [aether(unobs_label(*lab)) for lab in labels]
        return PG.unobs_reading(PG.unobs_labels(view(lines)), offset, flagged, partitions)

    ok = reading([UNOBS_SLOT])
    assert ok["gate"] == "PASS" and ok["labels"][0]["region"] == "(5.7,11.9)", ok
    assert ok["labels"][0]["centroid_world"] == [5.68, 11.83, 2.29]
    l351 = (351, 57, (-15.36, -6.21, 2.30), (-15.50, -6.70, 1.10), (-15.30, -5.70, 3.50))
    r351 = reading([l351], offset=(-2.57, 0.10, -0.03))
    assert r351["gate"] == "PASS" and set(r351["labels"][0]["region"].split(", ")) == {"(-17.9,-5.5)", "(-17.9,-6.7)"}, r351
    centre = (7, 30, (0.0, 0.0, 2.3), (-0.1, -0.2, 1.1), (0.1, 0.2, 3.5))
    bad = reading([UNOBS_SLOT, centre])
    assert bad["gate"] == "FAIL" and bad["outside"] == [7] and "outside every flagged region: [7]" in bad["why"]
    west = (349, 32, (7.45, 11.70, 2.06), (7.40, 11.50, 1.10), (7.50, 11.90, 3.10))
    assert reading([west])["gate"] == "FAIL"
    assert PG.unobs_label_region({"box_lo": [7.40, 11.50, 1.10], "box_hi": [7.50, 11.90, 3.10]}, H1BPP_R2_OFFSET, UNOBS_FLAGGED,
                                 None) == ["(5.7,11.9)"], "only the partition side separates it"
    for labs in ([west], [UNOBS_SLOT]):
        blind = reading(labs, partitions=None)
        assert blind["gate"] == "FAIL" and "partitions" in blind["why"] and blind["labels"][0]["region"] == "UNVERIFIED", blind
    long = (21, 90, (8.40, 12.60, 2.30), (8.30, 11.70, 1.10), (8.50, 14.00, 3.50))
    assert reading([long])["gate"] == "FAIL"
    unverified = reading([UNOBS_SLOT], flagged=None)
    assert unverified["gate"] == "FAIL" and unverified["why"].startswith("unverified") and unverified["labels"][0]["region"] == "UNVERIFIED"
    assert reading([UNOBS_SLOT], offset=None)["gate"] == "FAIL"
    none = reading([], flagged=None, offset=None, partitions=None)
    assert none["gate"] == "PASS" and none["why"] == "no residue labels"


def test_unobs_h2_rows_gate_list_and_count():
    rows = PG.h2_rows(_metrics(_unobs="inside"))
    assert _status(rows, PG.UNOBS_GATE_ROW) == "PASS"
    assert _status(rows, PG.UNOBS_LIST_ROW) == "WARN" and _status(rows, PG.UNOBS_COUNT_ROW) == "WARN"
    assert next(r.value for r in rows if r.gate == PG.UNOBS_COUNT_ROW) == [1, 65, 0, 0]
    rows = PG.h2_rows(_metrics(_unobs="outside"))
    assert _status(rows, PG.UNOBS_GATE_ROW) == "FAIL"
    healthy = PG.h2_rows(_metrics())
    assert [_status(healthy, g) for g in (PG.UNOBS_GATE_ROW, PG.UNOBS_LIST_ROW, PG.UNOBS_COUNT_ROW)] == ["PASS", "INFO", "INFO"]
    labels_only = PG.unobs_labels(view([node(T0 + 10, "t"), aether(unobs_label(*UNOBS_SLOT))]))
    rows = PG.h2_rows(_metrics(unobs_labels=labels_only, frame_offset=list(H1BPP_R2_OFFSET)))
    assert _status(rows, PG.UNOBS_GATE_ROW) == "FAIL", "no --flagged: fail closed"


SKIN_V_LABEL = ("UNOBS: cluster 1 is unobservable residue — 50 cells, centroid (4.30, 4.00, 2.10), box (4.30, 3.10, 1.70)..(4.30, "
                "4.90, 2.50): no flyable pose (in band, shell-clear, reachable) that passes the VIS bar (>= 8 of 16 sampled "
                "members seen) within 19.1 m images any of its 50 UNKNOWN faces at >= 10 deg (6634 poses, 0 rays; U3-V: after an "
                "unseen dwell at its region a pose counts only if it also passes the VIS bar — best 2 of 16 sampled members seen, "
                "0 poses pass) — removed from the live set: never retired, never routed to")
SKIN_V_HOLD = ("UNOBS: residue cluster 1 held under U3-V — an unseen dwell marked its region: its re-proof found no flyable pose "
               "(in band, shell-clear, reachable) that passes the VIS bar (>= 8 of 16 sampled members seen) within 19.1 m imaging "
               "any of its 50 UNKNOWN faces at >= 10 deg (6634 poses, 0 rays; U3-V: after an unseen dwell at its region a pose "
               "counts only if it also passes the VIS bar — best 2 of 16 sampled members seen, 0 poses pass) — stays residue")
SKIN_V_HOLD_U3 = ("UNOBS: residue cluster 1 held under U3's letter — its region no longer marked by an unseen dwell: its re-proof "
                  "found no flyable pose (in band, shell-clear, reachable) within 19.1 m imaging any of its 50 UNKNOWN faces at >= 10 "
                  "deg (6634 poses, 0 rays) — stays residue")
SKIN_V_MARK = ("LEDGER: region at (4.30, 3.90, 2.10) — unseen dwell recorded (cluster 1; carried across re-mints): SKIN-V — its "
               "clusters' residue witnesses must also pass the VIS bar until an arrival there")
SKIN_V_CLEAR = ("LEDGER: region at (4.30, 3.90, 2.10) — unseen mark cleared by the arrival (cluster 1; 1 mark): SKIN-V — U3's "
                "letter there again (no VIS bar)")


def test_skin_v_labels_marks_and_clears_read_the_planner_texts():
    lines = [node(T0 - 5, "t"), aether(SKIN_V_MARK),
             node(T0 + 1, "t"), aether(SKIN_V_MARK.replace("cluster 1;", "cluster 7;")), aether(SKIN_V_LABEL),
             aether(unobs_label(*UNOBS_SLOT)),
             node(T0 + 5, "t"), aether(SKIN_V_CLEAR), aether(SKIN_V_CLEAR.replace("(cluster 1; 1 mark)", "(cluster 9; 2 marks)"))]
    r = PG.unobs_labels(view(lines))
    assert [(x["cluster"], x["cells"], x["faces"], x["poses"], x["rays"], x["u3v"]) for x in r["labels"]] == [
        (1, 50, 50, 6634, 0, {"best": 2, "sampled": 16, "passing": 0}), (14, 65, 70, 69492, 1578175, None)]
    assert r["labels"][0]["centroid"] == [4.3, 4.0, 2.1] and r["labels"][0]["box_hi"] == [4.3, 4.9, 2.5]
    w = PG.skin_v_watch(view(lines), T0)
    assert [(k["cluster"], k["anchor"]) for k in w["marks"]] == [(7, [4.3, 3.9, 2.1])], "after liftoff only"
    assert [(k["cluster"], k["marks"]) for k in w["clears"]] == [(1, 1), (9, 2)]
    assert len(PG.skin_v_watch(view(lines), None)["marks"]) == 2
    after = PG.tokens_after(view(lines), T0)
    assert [after[k] for k in ("skin_v_mark", "skin_v_clear", "skin_v_label", "unobs_residue", "skin_v_hold")] == [1, 2, 1, 2, 0]
    lw = PG.ledger_watch(view(lines), None)
    assert (lw["arrivals"], lw["stalls"]) == (0, 0), "a mark / clear is no arrival, no stall"
    assert all(x["holds"] == [] for x in r["labels"]), "no hold read"


def test_skin_v_hold_lines_attach_to_their_open_label():
    plain = SKIN_V_LABEL.replace("that passes the VIS bar (>= 8 of 16 sampled members seen) ", "").replace(
        "; U3-V: after an unseen dwell at its region a pose counts only if it also passes the VIS bar — best 2 of 16 sampled "
        "members seen, 0 poses pass", "")
    assert "U3-V" not in plain and "VIS bar" not in plain
    lines = [node(T0 + 1, "t"), aether(plain), node(T0 + 2, "t"), aether(SKIN_V_HOLD), node(T0 + 3, "t"),
             aether(SKIN_V_HOLD_U3), aether(SKIN_V_HOLD.replace("cluster 1 ", "cluster 5 ")),
             aether("UNOBS: residue cluster 1 released — its search box changed: no longer provable (a member changed state) — "
                    "back in the live set"),
             aether(SKIN_V_HOLD)]
    r = PG.unobs_labels(view(lines))
    assert len(r["labels"]) == 1
    lab = r["labels"][0]
    assert lab["u3v"] is None, "labelled under U3's letter"
    assert [(h["rule"], h["u3v"]) for h in lab["holds"]] == [
        ("U3-V", {"best": 2, "sampled": 16, "passing": 0}), ("U3", None)], "the later hold after the release: dropped"
    assert [h["line"] for h in lab["holds"]] == sorted(h["line"] for h in lab["holds"])
    assert (lab["fate"], r["released"], r["standing"]) == ("released", 1, 0)
    after = PG.tokens_after(view(lines), T0)
    assert [after[k] for k in ("skin_v_hold", "unobs_released", "unobs_dissolved", "unobs_residue", "skin_v_label")] == [
        4, 1, 0, 1, 0]


def test_skin_v_row_lists_a_u3_label_the_bar_holds_with_its_label_reading():
    u3 = unobs_label(*UNOBS_SLOT)
    held_bar = SKIN_V_HOLD.replace("cluster 1 ", "cluster 14 ").replace("best 2 of 16", "best 4 of 16")
    held_u3 = SKIN_V_HOLD_U3.replace("cluster 1 ", "cluster 14 ")
    other_u3 = unobs_label(21, 30, (2.0, 2.0, 2.3), (1.9, 1.9, 1.7), (2.1, 2.1, 2.5))
    lines = [node(T0 + 1, "t"), aether(u3), aether(other_u3), node(T0 + 2, "t"), aether(held_bar),
             aether(SKIN_V_HOLD_U3.replace("cluster 1 ", "cluster 21 ")), node(T0 + 3, "t"), aether(held_u3),
             aether(SKIN_V_LABEL)]
    labels = PG.unobs_labels(view(lines))
    by = {lab["cluster"]: lab["line"] for lab in labels["labels"]}
    arts = {by[14]: {"status": "ARTEFACT", "targets": 70, "inside": 70, "open_air": 0, "faces": 70, "depth_m": [0.1, 0.3],
                     "solids": ["obstacle_12"]},
            by[21]: {"status": "ARTEFACT", "targets": 70, "inside": 70, "open_air": 0, "faces": 70, "depth_m": [0.1, 0.3],
                     "solids": ["obstacle_12"]},
            by[1]: {"status": "ARTEFACT", "targets": 50, "inside": 50, "open_air": 0, "faces": 50, "depth_m": [0.1, 0.3],
                    "solids": ["obstacle_12"]}}
    u = PG.unobs_reading(labels, H1BPP_R2_OFFSET, UNOBS_FLAGGED, UNOBS_PARTITIONS, artefacts=arts)
    m = _metrics(unobs=u, unobs_labels=labels, skin_v_watch=PG.skin_v_watch(view(lines), T0))
    row = PG.skin_v_row(m)
    assert row.status == "WARN"
    got = {x["cluster"]: x for x in row.value["labels"]}
    assert sorted(got) == [1, 14], "21: held only under U3's letter -- never by the bar"
    h = got[14]
    hold_line = next(n for n, _, ln in view(lines).iter() if "residue cluster 14 held under U3-V" in ln)
    again_line = next(n for n, _, ln in view(lines).iter() if "residue cluster 14 held under U3's letter" in ln)
    assert (h["basis"], h["held_under_bar"], h["best_bar_score"], h["poses_passing"], h["u3_letter_again"]) == (
        "hold", [hold_line], "4 of 16", 0, again_line)
    assert (h["line"], h["u3t"], h["verdict"], h["fate"]) == (by[14], "ARTEFACT", "IN-REGION", "standing"), "its label line's reading"
    assert (got[1]["basis"], got[1]["held_under_bar"], got[1]["best_bar_score"], got[1]["u3_letter_again"]) == (
        "label", [], "2 of 16", None)
    only = [node(T0 + 1, "t"), aether(u3), node(T0 + 3, "t"), aether(held_u3)]
    lo = PG.unobs_labels(view(only))
    r2 = PG.skin_v_row(_metrics(unobs_labels=lo, skin_v_watch=PG.skin_v_watch(view(only), T0)))
    assert (r2.status, r2.value["labels"]) == ("INFO", [])


def test_skin_v_row_lists_each_bar_label_with_its_best_score_and_u3t_reading():
    other = SKIN_V_LABEL.replace("cluster 1 ", "cluster 2 ").replace("best 2 of 16", "best 5 of 16").replace("0 poses pass",
                                                                                                          "3 poses pass")
    lines = [node(T0 + 1, "t"), aether(SKIN_V_MARK), aether(SKIN_V_LABEL), aether(other), aether(unobs_label(*UNOBS_SLOT))]
    labels = PG.unobs_labels(view(lines))
    by = {lab["cluster"]: lab["line"] for lab in labels["labels"]}
    arts = {by[1]: {"status": "ARTEFACT", "targets": 50, "inside": 50, "open_air": 0, "faces": 50, "depth_m": [0.1, 0.3],
                    "solids": ["obstacle_12"]},
            by[2]: {"status": "NOT-ARTEFACT", "targets": 50, "inside": 40, "open_air": 10},
            by[14]: {"status": "NOT-ARTEFACT", "targets": 70, "inside": 0, "open_air": 70}}
    u = PG.unobs_reading(labels, H1BPP_R2_OFFSET, UNOBS_FLAGGED, UNOBS_PARTITIONS, artefacts=arts)
    m = _metrics(unobs=u, unobs_labels=labels, skin_v_watch=PG.skin_v_watch(view(lines), T0))
    row = PG.skin_v_row(m)
    assert row.status == "WARN"
    got = [(x["cluster"], x["best_bar_score"], x["poses_passing"], x["u3t"], x["verdict"], x["fate"]) for x in row.value["labels"]]
    assert got == [(1, "2 of 16", 0, "ARTEFACT", "ARTEFACT", "standing"), (2, "5 of 16", 3, "NOT-ARTEFACT", "OUTSIDE", "standing")]
    assert (row.value["marks"], row.value["clears"], row.value["marked_clusters"]) == (1, 0, [1])
    assert next(r for r in PG.h2_rows(m) if r.gate == PG.UNOBS_GATE_ROW).status == "FAIL", "the tripwire FAILs cluster 2"
    assert [r.gate for r in PG.h2_rows(m)].count(PG.SKIN_V_ROW) == 1
    u2 = PG.unobs_reading(labels, H1BPP_R2_OFFSET, UNOBS_FLAGGED, UNOBS_PARTITIONS, artefacts=None)
    row2 = PG.skin_v_row(_metrics(unobs=u2, unobs_labels=labels, skin_v_watch={"marks": [], "clears": []}))
    assert [x["u3t"] for x in row2.value["labels"]] == ["UNVERIFIED", "UNVERIFIED"]
    assert all(x["u3t_why"] for x in row2.value["labels"])
    plain = PG.unobs_labels(view([node(T0 + 1, "t"), aether(unobs_label(*UNOBS_SLOT))]))
    assert PG.skin_v_row(_metrics(unobs_labels=plain)).status == "INFO"
    assert PG.skin_v_row(_metrics(unobs_labels=plain)).value["labels"] == []
    assert PG.skin_v_row(_metrics()).status == "INFO"
    na = _metrics()
    na.pop("skin_v_watch")
    assert PG.skin_v_row(na).status == "NA"


TRAIL_OBS_FRONT = ("UNOBS: cluster 1093 observable — a pose at (6.30, 12.10, 1.10) images its UNKNOWN face (38, 60, 6)->(39, 60, 6) "
                   "through its OCCUPIED front voxel (37, 60, 6) — stays a cluster")
TRAIL_OBS = ("UNOBS: cluster 467 observable — a pose at (-12.30, -2.30, 1.10) images its UNKNOWN face (-59, -12, 5)->(-58, -12, 5) "
             "— stays a cluster")
TRAIL_DOUBT = "UNOBS: cluster 1093 in doubt — a member outside the window — stays a cluster (U3: any doubt keeps it one)"
TRAIL_DEFERRED = ("UNOBS: cluster 1100 deferred — its first proof is in progress, sliced over planning cycles — stays a cluster, "
                  "unjudged: never ranked until its verdict lands")
TRAIL_DEFERRED_LOG = ("UNOBS: cluster 1100 deferred — the refresh's ray budget was spent before it — stays a cluster, unjudged; "
                      "judged first at the next refresh")
TRAIL_RELEASE = ("UNOBS: residue cluster 15 released — its search box changed: a pose at (-3.30, -8.50, 1.10) images its UNKNOWN "
                 "face (-20, -43, 5)->(-21, -43, 5) — back in the live set")
DONE_ENTRY_2 = ("LOCAL → DONE: streak 5 ≥ 3 and no live unretired clusters (live=2 retired=2) — hovering at current pose; reversible: "
                "a new live cluster or feasible gain ≥ 50 wakes to LOCAL — retired clusters remain — NOT completion evidence")
DONE_NOTE_2 = ("UNOBS: DONE leaves 2 retired cluster(s), ids 467, 1093 — the last verdict of each: 467 observable (a pose at "
               "(-12.30, -2.30, 1.10) images its UNKNOWN face (-59, -12, 5)->(-58, -12, 5)); 1093 in doubt (a member outside the "
               "window) — each one's trail is its UNOBS lines")


def _trail_lines(entry=DONE_ENTRY_2, note=DONE_NOTE_2):
    lines = [node(T0 + 1, "t"), aether(TRAIL_OBS_FRONT), aether(TRAIL_OBS), aether(TRAIL_DEFERRED),
             node(T0 + 5, "t"), aether(unobs_label(*UNOBS_SLOT)),
             aether(unobs_label(15, 64, (8.31, 12.11, 2.30), (8.30, 11.70, 1.10), (8.50, 12.50, 3.50))),
             node(T0 + 9, "t"), aether(TRAIL_RELEASE), aether(TRAIL_DOUBT), node(T0 + 20, "t")]
    if entry is not None:
        lines.append(aether(entry))
    if note is not None:
        lines.append(aether(note))
    return lines


def test_unobs_trail_reads_the_planner_trail_and_the_clusters_retired_at_done():
    tr = PG.unobs_trail(view(_trail_lines()), T0)
    assert tr["lines"] == {"observable": 2, "observable_through_front": 1, "doubt": 1, "deferred": 1}
    assert tr["doubt_by_reason"] == {"a member outside the window": 1}
    t1093 = tr["by_cluster"][1093]
    assert [e["verdict"] for e in t1093] == ["observable", "doubt"]
    assert (t1093[0]["pose"], t1093[0]["f"], t1093[0]["u"], t1093[0]["through_front"], t1093[0]["front"]) == (
        [6.3, 12.1, 1.1], [38, 60, 6], [39, 60, 6], True, [37, 60, 6])
    assert (t1093[0]["t"], t1093[1]["t"], t1093[1]["reason"]) == (1.0, 9.0, "a member outside the window")
    assert tr["by_cluster"][467][0]["through_front"] is False and "front" not in tr["by_cluster"][467][0]
    assert [e["verdict"] for e in tr["by_cluster"][1100]] == ["deferred"]
    t15 = tr["by_cluster"][15]
    assert [e["verdict"] for e in t15] == ["residue", "released"]
    assert (t15[1]["pose"], t15[1]["f"], t15[1]["u"]) == ([-3.3, -8.5, 1.1], [-20, -43, 5], [-21, -43, 5])
    assert tr["reading"] == "noted" and tr["note_matches_entry"] is True and tr["done_entries"] == 1
    assert (tr["last_done"]["live"], tr["last_done"]["retired"]) == (2, 2)
    got = [(r["cluster"], r["last_verdict"], [e["verdict"] for e in r["trail"]]) for r in tr["retired_at_done"]]
    assert got == [(467, "observable (a pose at (-12.30, -2.30, 1.10) images its UNKNOWN face (-59, -12, 5)->(-58, -12, 5))",
                    ["observable"]),
                   (1093, "in doubt (a member outside the window)", ["observable", "doubt"])]
    after = PG.tokens_after(view(_trail_lines()), T0)
    assert [after[k] for k in ("unobs_observable", "unobs_doubt", "unobs_deferred", "unobs_done_retired")] == [2, 1, 1, 1]
    labs = PG.unobs_labels(view(_trail_lines()))
    assert [(x["cluster"], x["fate"]) for x in labs["labels"]] == [(14, "standing"), (15, "released")]


def test_unobs_trail_row_reports_each_retired_clusters_trail():
    def row(lines, offset=(-2.39, -0.27, -0.01)):
        rows = PG.h2_rows(_metrics(unobs_trail=PG.unobs_trail(view(lines), T0), frame_offset=None if offset is None else list(offset)))
        return next(r for r in rows if r.gate == PG.UNOBS_TRAIL_ROW)

    r = row(_trail_lines())
    assert r.status == "WARN" and r.value["note_matches_entry"] is True
    c1093 = next(c for c in r.value["retired_at_done"] if c["cluster"] == 1093)
    e = c1093["trail"][0]
    assert e["pose_world"] == [3.91, 11.83, 1.09] and e["face_world"] == [5.41, 11.83, 1.29]
    assert r.value["lines"]["observable_through_front"] == 1
    assert "pose_world" not in row(_trail_lines(), offset=None).value["retired_at_done"][0]["trail"][0]
    bad = DONE_NOTE_2.replace("DONE leaves 2 retired", "DONE leaves 3 retired")
    assert row(_trail_lines(note=bad)).value["note_matches_entry"] is False
    none = row(_trail_lines(entry=None, note=None))
    assert none.status == "INFO" and none.value["retired_at_done"] == [] and none.value["lines"]["observable"] == 2
    zero = DONE_ENTRY_2.replace("(live=2 retired=2)", "(live=0 retired=0)").replace(" — retired clusters remain — NOT completion evidence", "")
    assert row(_trail_lines(entry=zero, note=None)).status == "INFO"
    later = _trail_lines() + [aether("DONE → LOCAL: woken by live unretired cluster (live=3 retired=2 best_gain=0)"), node(T0 + 40, "t"),
                              aether(zero)]
    assert row(later).status == "INFO", "the LAST entry is criterion A's"
    old = row(_trail_lines(note=None))
    assert old.status == "NA" and "predates UNOBS-LOG" in old.value["why"]
    assert next(x for x in PG.h2_rows(_metrics(unobs_trail=None)) if x.gate == PG.UNOBS_TRAIL_ROW).status == "NA"


def test_unobs_trail_reads_both_deferred_texts():
    for text in (TRAIL_DEFERRED, TRAIL_DEFERRED_LOG):
        lines = [node(T0 + 1, "t"), aether(text)]
        tr = PG.unobs_trail(view(lines), T0)
        assert [e["verdict"] for e in tr["by_cluster"][1100]] == ["deferred"], text
        assert tr["lines"]["deferred"] == 1
        assert PG.tokens_after(view(lines), T0)["unobs_deferred"] == 1


DONE_DEFERRED = ("UNOBS: DONE deferred — the re-proof of residue cluster(s) 1014 (held) in progress — the DONE entry waits for "
                 "their verdicts")
DONE_DEFERRAL_END = "UNOBS: DONE deferral over after 10 cycle(s), 3.50 s — re-proofs forced: none — DONE entered"
DONE_DEFERRAL_LEFT = ("UNOBS: DONE deferral over after 61 cycle(s), 23.40 s — re-proofs forced: 1014, 1093 — the entry left (a "
                      "ranking read a live unretired cluster, or none ran)")


def test_unobs_deferral_row_reads_the_done_entry_episodes():
    lines = [node(T0 + 1, "t"), aether(DONE_DEFERRED), node(T0 + 4.5, "t"), aether(DONE_DEFERRAL_END)]
    tr = PG.unobs_trail(view(lines), T0)
    assert tr["done_deferred_lines"] == 1
    assert tr["done_deferrals"] == [{"line": 6, "t": 4.5, "cycles": 10, "span_s": 3.5, "forced": [], "entered": True}]

    def row(ls):
        rows = PG.h2_rows(_metrics(unobs_trail=PG.unobs_trail(view(ls), T0)))
        return next(r for r in rows if r.gate == PG.UNOBS_DEFERRAL_ROW)
    r = row(lines)
    assert r.status == "INFO"
    assert (r.value["episodes"], r.value["entered"], r.value["max_cycles"], r.value["max_span_s"], r.value["forced_reproofs"],
            r.value["deferred_lines"]) == (1, 1, 10, 3.5, 0, 1)
    long = lines + [node(T0 + 40, "t"), aether(DONE_DEFERRAL_LEFT)]
    r = row(long)
    assert r.status == "WARN" and r.value["episodes"] == 2 and r.value["entered"] == 1
    assert r.value["list"][1]["forced"] == [1014, 1093] and r.value["list"][1]["entered"] is False
    assert (r.value["max_cycles"], r.value["max_span_s"], r.value["total_span_s"], r.value["forced_reproofs"]) == (61, 23.4, 26.9, 2)
    assert row([node(T0 + 1, "t")]).status == "INFO" and row([node(T0 + 1, "t")]).value["episodes"] == 0
    assert next(x for x in PG.h2_rows(_metrics(unobs_trail=None)) if x.gate == PG.UNOBS_DEFERRAL_ROW).status == "NA"
    after = PG.tokens_after(view(long), T0)
    assert (after["unobs_done_deferred"], after["unobs_done_deferral"]) == (1, 2)


TRAIL_RELEASE_FRONT = ("UNOBS: cluster 15 observable — a pose at (-3.30, -8.50, 1.10) images its UNKNOWN face (-20, -43, 5)->(-21, -43, 5) "
                       "through its OCCUPIED front voxel (-19, -43, 5) — stays a cluster")
DONE_NOTE_FRONT = ("UNOBS: DONE leaves 2 retired cluster(s), ids 467, 1093 — the last verdict of each: 467 observable (a pose at "
                   "(-12.30, -2.30, 1.10) images its UNKNOWN face (-59, -12, 5)->(-58, -12, 5)); 1093 observable (a pose at (6.30, 12.10, "
                   "1.10) images its UNKNOWN face (38, 60, 6)->(39, 60, 6) through its OCCUPIED front voxel (37, 60, 6)) — each one's "
                   "trail is its UNOBS lines")


def test_unobs_trail_reads_a_front_release_and_the_done_notes_front_reading():
    lines = [node(T0 + 1, "t"), aether(TRAIL_OBS_FRONT), aether(TRAIL_OBS), node(T0 + 5, "t"),
             aether(unobs_label(15, 64, (8.31, 12.11, 2.30), (8.30, 11.70, 1.10), (8.50, 12.50, 3.50))),
             node(T0 + 9, "t"), aether(TRAIL_RELEASE), aether(TRAIL_RELEASE_FRONT), node(T0 + 20, "t"),
             aether(DONE_ENTRY_2), aether(DONE_NOTE_FRONT)]
    tr = PG.unobs_trail(view(lines), T0)
    t15 = tr["by_cluster"][15]
    assert [e["verdict"] for e in t15] == ["residue", "released", "observable"]
    assert "through_front" not in t15[1] and (t15[1]["f"], t15[1]["u"]) == ([-20, -43, 5], [-21, -43, 5])
    assert (t15[2]["through_front"], t15[2]["front"], t15[2]["f"], t15[2]["u"], t15[2]["line"]) == (
        True, [-19, -43, 5], [-20, -43, 5], [-21, -43, 5], t15[1]["line"] + 1)
    assert tr["lines"] == {"observable": 3, "observable_through_front": 2, "doubt": 0, "deferred": 0}
    assert tr["reading"] == "noted" and tr["note_matches_entry"] is True
    got = [(r["cluster"], r["last_through_front"]) for r in tr["retired_at_done"]]
    assert got == [(467, False), (1093, True)]
    assert tr["retired_at_done"][1]["last_verdict"].endswith("through its OCCUPIED front voxel (37, 60, 6))")
    rows = PG.h2_rows(_metrics(unobs_trail=tr, frame_offset=[-2.39, -0.27, -0.01]))
    r = next(x for x in rows if x.gate == PG.UNOBS_TRAIL_ROW)
    assert r.status == "WARN" and [(c["cluster"], c["last_through_front"]) for c in r.value["retired_at_done"]] == got
    tr2 = PG.unobs_trail(view(_trail_lines()), T0)
    assert [r["last_through_front"] for r in tr2["retired_at_done"]] == [False, False]


SEED42_SDF = os.path.join(WS, "worlds", "demo", "seed_42_rooms.sdf")
_SOLIDS_CACHE: dict = {}


def _seed42_solids():
    if "s" not in _SOLIDS_CACHE:
        _SOLIDS_CACHE["s"] = PG.W.parse_sdf_solids(SEED42_SDF)
    return _SOLIDS_CACHE["s"]


def _u3t_wall_map(window_lo=(-20, -20, -10), window_hi=(29, 29, 39), xs=10, js=(0, 1), ks=range(5, 18), extra_unknown=()):
    unknown = {(xs + 1, j, k) for j in js for k in ks} | set(extra_unknown)

    def state(c):
        if not all(window_lo[a] <= c[a] <= window_hi[a] for a in range(3)):
            return None
        if c in unknown:
            return 0
        return 1 if c[0] <= xs else 2
    return state


U3T_WALL = (77, 26, (2.10, 0.20, 2.30), (2.10, 0.10, 1.10), (2.10, 0.30, 3.50))
DEMO = PG.DEMO_BANDS


def _label(lab, faces=26):
    return PG.unobs_labels(view([node(T0 + 10, "t"), aether(unobs_label(*lab, faces=faces))]))["labels"][0]


def test_u3t_solid_depth_is_signed_inside_boxes_and_cylinders():
    box = PG.W.Solid("b", "box", 0.0, 0.0, 1.0, 0.5, 0.3, 1.0)
    cyl = PG.W.Solid("c", "cylinder", 5.0, 0.0, 2.0, 0.4, 0.4, 2.0)
    assert PG.solid_depth(box, (0.4, 0.0, 1.0)) == pytest.approx(0.1)
    assert PG.solid_depth(box, (0.0, -0.25, 1.0)) == pytest.approx(0.05)
    assert PG.solid_depth(box, (0.0, 0.0, 1.95)) == pytest.approx(0.05)
    assert PG.solid_depth(box, (0.8, 0.0, 1.0)) == pytest.approx(-0.3)
    assert PG.solid_depth(box, (0.8, 0.7, 1.0)) == pytest.approx(-0.5)
    assert PG.solid_depth(cyl, (5.1, 0.0, 2.0)) == pytest.approx(0.3)
    assert PG.solid_depth(cyl, (5.0, 0.0, 3.95)) == pytest.approx(0.05)
    assert PG.solid_depth(cyl, (5.0, 0.7, 2.0)) == pytest.approx(-0.3)
    assert PG.solid_depth(box, (0.5, 0.0, 1.0)) == 0.0, "on the face: depth 0 (not inside by any margin)"
    d, name = PG.deepest_solid([box, cyl], (5.1, 0.0, 2.0))
    assert (round(d, 6), name) == (0.3, "c")
    d, name = PG.deepest_solid([box, cyl], (2.5, 0.0, 1.0))
    assert name == "b" and d == pytest.approx(-2.0), "outside both: the nearest (least negative)"
    assert PG.deepest_solid([], (0.0, 0.0, 0.0)) == (-math.inf, None)


def test_u3t_label_component_rebuilds_the_labelled_frontier_component_or_says_why_not():
    st = _u3t_wall_map()
    comp, why = PG.rebuild_label(_label(U3T_WALL), st, DEMO)
    assert why is None and len(comp["cells"]) == 26 and len(comp["targets"]) == 26
    assert {u for _, u in comp["targets"]} == {(11, j, k) for j in (0, 1) for k in range(5, 18)}
    assert all(u == (f[0] + 1, f[1], f[2]) for f, u in comp["targets"])
    assert PG.label_component(_label(U3T_WALL), st, DEMO) == comp
    for bad in [(77, 25, (2.10, 0.20, 2.30), (2.10, 0.10, 1.10), (2.10, 0.30, 3.50)),
                (77, 26, (2.10, 0.21, 2.30), (2.10, 0.10, 1.10), (2.10, 0.30, 3.50)),
                (77, 26, (2.10, 0.20, 2.30), (2.10, 0.10, 1.10), (2.10, 0.30, 3.30))]:
        assert PG.rebuild_label(_label(bad), st, DEMO) == (None, PG.U3T_WHY_COMPONENT), bad
    assert PG.rebuild_label(_label(U3T_WALL, faces=27), st, DEMO) == (None, PG.U3T_WHY_FACES), "faces must match too"
    assert PG.label_component(_label(U3T_WALL), _u3t_wall_map(window_hi=(10, 29, 39)), DEMO) is None
    edge = PG.label_component(_label(U3T_WALL), _u3t_wall_map(window_hi=(29, 1, 39)), DEMO)
    assert edge is not None and len(edge["targets"]) == 26 and all(u[0] == 11 for _, u in edge["targets"])
    assert len(PG.label_component(_label(U3T_WALL), _u3t_wall_map(ks=range(3, 20)), DEMO)["cells"]) == 26


def test_u3t_out_of_band_unknown_neighbours_are_neither_evidence_nor_targets():
    above, below = [(10, j, 18) for j in (0, 1)], [(10, j, 4) for j in (0, 1)]
    st = _u3t_wall_map(extra_unknown=above + below + [(9, 0, 18)])
    comp, why = PG.rebuild_label(_label(U3T_WALL), st, DEMO)
    assert why is None and len(comp["cells"]) == 26 and len(comp["targets"]) == 26
    assert not {u for _, u in comp["targets"]} & set(above + below)
    assert st((9, 0, 17)) == 1 and (9, 0, 17) not in comp["cells"]
    assert not PG.is_frontier_cell(st, (9, 0, 17), DEMO)
    assert PG.is_frontier_cell(st, (9, 0, 17), PG.Bands((1.0, 3.5), None))
    assert not PG.is_frontier_cell(st, (9, 0, 18), PG.Bands(None, None)), "UNKNOWN is never a member"


def _banner(mode, lo, hi, margin):
    return node(T0, f"gain_band_mode = {mode}, flight_band_min_z = {lo:.4f}, flight_band_max_z = {hi:.4f}, "
                    f"gain_band_margin_z = {margin:.4f}")


def test_u3t_bands_are_the_flights_banner_bands_with_its_margin():
    b, why = PG.u3t_bands(view([_banner(1, 1.0, 3.5, 0.2)]).analysis.node_init)
    assert why is None and b.flight == (1.0, 3.5) and b.gain == (pytest.approx(0.8), pytest.approx(3.7))
    assert PG.u3t_bands(view([_banner(1, 1.0, 3.5, 0.0)]).analysis.node_init) == (DEMO, None)
    assert PG.u3t_bands(view([_banner(0, 0.0, 0.0, 0.0)]).analysis.node_init) == (PG.Bands(None, None), None)
    none, why = PG.u3t_bands(view([node(T0, "t")]).analysis.node_init)
    assert none is None and "banner" in why
    two, why = PG.u3t_bands(view([_banner(2, 1.0, 3.5, 0.0)]).analysis.node_init)
    assert two is None and "gain_band_mode 2" in why
    st = _u3t_wall_map(extra_unknown=[(10, j, 18) for j in (0, 1)] + [(10, j, 4) for j in (0, 1)])
    comp, why = PG.rebuild_label(_label(U3T_WALL, faces=30), st, b)
    assert why is None and len(comp["cells"]) == 26 and len(comp["targets"]) == 30
    assert {(10, 0, 18), (10, 1, 18), (10, 0, 4), (10, 1, 4)} <= {u for _, u in comp["targets"]}
    assert PG.rebuild_label(_label(U3T_WALL, faces=30), st, DEMO) == (None, PG.U3T_WHY_FACES)
    assert PG.rebuild_label(_label(U3T_WALL), st, b) == (None, PG.U3T_WHY_FACES)
    low, st_low = PG.Bands((0.8, 3.3), (0.8, 3.3)), _u3t_wall_map(ks=range(4, 18))
    low_wall = (77, 26, (2.10, 0.20, 2.10), (2.10, 0.10, 0.90), (2.10, 0.30, 3.30))
    comp = PG.label_component(_label(low_wall), st_low, low)
    assert comp is not None and sorted({c[2] for c in comp["cells"]}) == list(range(4, 17))
    assert PG.label_component(_label(U3T_WALL), st_low, low) is None
    assert PG.label_component(_label(low_wall), st_low, DEMO) is None


def test_u3t_label_component_matches_a_split_part_of_a_long_component():
    st = _u3t_wall_map(window_hi=(29, 59, 39), js=range(0, 46))
    whole = [(10, j, k) for j in range(46) for k in range(5, 18)]
    parts = PG.DR.split_parts(whole)
    assert len(parts) > 1
    part = max(parts, key=lambda p: min(c[1] for c in p))
    ctr = [(c[1] + 0.5) * 0.2 for c in part]
    zs = [(c[2] + 0.5) * 0.2 for c in part]
    lab = (78, len(part), (2.10, sum(ctr) / len(ctr), sum(zs) / len(zs)), (2.10, min(ctr), 1.10), (2.10, max(ctr), 3.50))
    comp = PG.label_component(_label(lab, faces=len(part)), st, DEMO)
    assert comp is not None and sorted(comp["cells"]) == sorted(part) and comp["split"]
    assert len(comp["targets"]) == len(part)


def test_u3t_artefact_reading_needs_every_target_inside_by_the_threshold():
    comp = PG.label_component(_label(U3T_WALL), _u3t_wall_map(), DEMO)
    off = (-2.45, 0.09, -0.02)
    xs = 2.3 + off[0]

    def solid(depth_x, cy=0.2 + off[1], hy=1.0):
        return PG.W.Solid("syn", "box", xs - depth_x + 0.5, cy, 2.3, 0.5, hy, 2.0)

    deep = PG.artefact_reading(comp, off, [solid(0.0501)])
    assert deep["status"] == "ARTEFACT" and (deep["targets"], deep["faces"], deep["inside"], deep["open_air"]) == (26, 26, 26, 0)
    assert deep["depth_m"][0] == pytest.approx(0.0501, abs=0.00005) and deep["solids"] == ["syn"]
    shallow = PG.artefact_reading(comp, off, [solid(0.0499)])
    assert shallow["status"] == "NOT-ARTEFACT" and shallow["inside"] == 0 and shallow["open_air"] == 0
    assert shallow["depth_m"][1] < PG.U3T_DEPTH_M, "a sub-threshold depth never prints as the threshold"
    one_out = PG.artefact_reading(comp, off, [solid(0.2, cy=0.1 + off[1], hy=0.09)])
    assert one_out["status"] == "NOT-ARTEFACT" and (one_out["inside"], one_out["open_air"]) == (13, 13)
    sol = [solid(0.0501)]
    exact = min(PG.deepest_solid(sol, [(u[a] + 0.5) * 0.2 + off[a] for a in range(3)])[0] for _, u in comp["targets"])
    assert PG.artefact_reading(comp, off, sol, depth_m=exact)["status"] == "ARTEFACT"
    assert PG.artefact_reading(comp, off, sol, depth_m=exact + 1e-9)["status"] == "NOT-ARTEFACT"
    assert PG.artefact_reading(comp, (0.0, 0.0, 0.0), [solid(0.0501)])["status"] == "NOT-ARTEFACT"
    assert PG.U3T_DEPTH_M == 0.05


def test_u3t_one_open_air_or_shallow_target_of_26_is_not_artefact_and_fails_the_tripwire():
    off = H1BPP_R2_OFFSET
    r = PG.unobs_labels(view([node(T0 + 10, "t"), aether(unobs_label(*U3T_WALL, faces=26))]))
    lab = r["labels"][0]
    comp = PG.label_component(lab, _u3t_wall_map(), DEMO)
    xs = 2.3 + off[0]
    a = PG.W.Solid("A", "box", xs + 0.3, 0.1 + off[1], 2.3, 0.5, 0.1, 2.0)
    b = PG.W.Solid("B", "box", xs + 0.3, 0.3 + off[1], 2.2 + off[2], 0.5, 0.1, 1.2)
    one_air = PG.artefact_reading(comp, off, [a, b])
    assert (one_air["status"], one_air["targets"], one_air["inside"], one_air["open_air"]) == ("NOT-ARTEFACT", 26, 25, 1)
    u = PG.unobs_reading(r, off, UNOBS_FLAGGED, UNOBS_PARTITIONS, artefacts={lab["line"]: one_air})
    assert u["gate"] == "FAIL" and u["outside"] == [77] and (u["artefact"], u["relaxed"]) == ([], [])
    assert (u["labels"][0]["region"], u["labels"][0]["u3t"], u["labels"][0]["verdict"]) == ("OUTSIDE", "NOT-ARTEFACT", "OUTSIDE")
    assert "77 NOT-ARTEFACT (25/26 targets >= 0.05 m inside a solid, 1 in open air)" in u["why"], u["why"]
    top = 3.5 + off[2] + 0.0499
    c = PG.W.Solid("C", "box", xs + 0.3, 0.3 + off[1], top - 0.25, 0.5, 0.1, 0.25)
    shallow = PG.artefact_reading(comp, off, [a, b, c])
    assert (shallow["status"], shallow["inside"], shallow["open_air"]) == ("NOT-ARTEFACT", 25, 0)
    assert shallow["depth_m"][0] == pytest.approx(0.0499, abs=0.00005)
    u = PG.unobs_reading(r, off, UNOBS_FLAGGED, UNOBS_PARTITIONS, artefacts={lab["line"]: shallow})
    assert u["gate"] == "FAIL" and u["labels"][0]["verdict"] == "OUTSIDE"


def _u3t_reading(labels, artefacts, offset=H1BPP_R2_OFFSET, flagged=UNOBS_FLAGGED, partitions=UNOBS_PARTITIONS):
    lines = [node(T0 + 10, "t")] + [aether(unobs_label(*lab)) for lab in labels]
    r = PG.unobs_labels(view(lines))
    by_line = {r["labels"][i]["line"]: a for i, a in enumerate(artefacts) if a is not None}
    return PG.unobs_reading(r, offset, flagged, partitions, artefacts=by_line)


_ART = {"status": "ARTEFACT", "targets": 26, "faces": 26, "inside": 26, "open_air": 0, "depth_m": [0.165, 0.265],
        "solids": ["obstacle_11"]}
_NOT = {"status": "NOT-ARTEFACT", "targets": 26, "faces": 26, "inside": 0, "open_air": 26, "depth_m": [-0.5, -0.4],
        "solids": []}
_UNV = PG.u3t_unverified(PG.U3T_WHY_COMPONENT, "no bag frame of 7 round the label line reproduces its component (no component 7)")
_CENTRE = (7, 30, (0.0, 0.0, 2.3), (-0.1, -0.2, 1.1), (0.1, 0.2, 3.5))


def test_u3t_the_tripwire_reads_the_region_rule_first_then_the_artefact_relaxation():
    r = _u3t_reading([UNOBS_SLOT, _CENTRE], [_ART, _ART])
    assert r["gate"] == "PASS" and r["u3t"] == "tested", r
    assert [(x["cluster"], x["region"], x["u3t"], x["verdict"]) for x in r["labels"]] == [
        (14, "(5.7,11.9)", "ARTEFACT", "IN-REGION"), (7, "OUTSIDE", "ARTEFACT", "ARTEFACT")]
    assert (r["artefact"], r["relaxed"], r["outside"], r["unverified"]) == ([14, 7], [7], [], [])
    assert r["labels"][1]["artefact"]["depth_m"] == [0.165, 0.265]
    assert r["why"].startswith("2 label(s): 1 inside a flagged region (1 also ARTEFACT: [14]), 1 ARTEFACT in no flagged region"), r["why"]
    for a, brief in ((_NOT, "7 NOT-ARTEFACT (0/26 targets >= 0.05 m inside a solid, 26 in open air)"),
                     (_UNV, "7 UNVERIFIED (no component)"), (None, f"7 UNVERIFIED ({PG.U3T_WHY_NOT_RUN})")):
        bad = _u3t_reading([UNOBS_SLOT, _CENTRE], [_ART, a])
        assert bad["gate"] == "FAIL" and bad["outside"] == [7] and (bad["artefact"], bad["relaxed"]) == ([14], []), a
        assert "outside every flagged region: [7]" in bad["why"] and brief in bad["why"], bad["why"]
        assert bad["labels"][1]["u3t"] == ("UNVERIFIED" if a is None else a["status"])
    assert _u3t_reading([UNOBS_SLOT], [_UNV])["labels"][0]["u3t_why"] == PG.U3T_WHY_COMPONENT
    ok_in = _u3t_reading([UNOBS_SLOT], [_NOT])
    assert ok_in["labels"][0]["verdict"] == "IN-REGION" and ok_in["why"] == "1 label(s), each inside a flagged region", \
        "in-region: the targets do not matter"
    for missing in ({"flagged": None}, {"partitions": None}):
        ok = _u3t_reading([_CENTRE], [_ART], **missing)
        assert ok["gate"] == "PASS" and ok["labels"][0]["region"] == "UNVERIFIED" and ok["labels"][0]["verdict"] == "ARTEFACT"
        no = _u3t_reading([_CENTRE, UNOBS_SLOT], [_ART, _NOT], **missing)
        assert no["gate"] == "FAIL" and no["unverified"] == [14] and no["why"].startswith("unverified"), no
        assert "14 NOT-ARTEFACT" in no["why"]
    parent = PG.unobs_reading(PG.unobs_labels(view([node(T0 + 10, "t"), aether(unobs_label(*_CENTRE))])), H1BPP_R2_OFFSET,
                              UNOBS_FLAGGED, UNOBS_PARTITIONS)
    assert parent["gate"] == "FAIL" and parent["u3t"] == "untested" and parent["labels"][0]["u3t"] == "UNVERIFIED"
    assert parent["labels"][0]["u3t_why"] == PG.U3T_WHY_NOT_RUN


def test_u3t_h2_rows_list_every_artefact_label_with_its_verdict():
    rows = PG.h2_rows(_metrics(unobs=_u3t_reading([_CENTRE], [_ART])))
    assert _status(rows, PG.UNOBS_GATE_ROW) == "PASS" and _status(rows, PG.UNOBS_ARTEFACT_ROW) == "WARN"
    val = next(r.value for r in rows if r.gate == PG.UNOBS_ARTEFACT_ROW)
    assert [(v["cluster"], v["verdict"], v["targets"], v["depth_m"], v["solids"]) for v in val] == [
        (7, "ARTEFACT", 26, [0.165, 0.265], ["obstacle_11"])]
    rows = PG.h2_rows(_metrics(unobs=_u3t_reading([UNOBS_SLOT, _CENTRE], [_ART, _NOT])))
    assert _status(rows, PG.UNOBS_GATE_ROW) == "FAIL" and _status(rows, PG.UNOBS_ARTEFACT_ROW) == "WARN"
    assert [(v["cluster"], v["verdict"], v["region"]) for v in next(r.value for r in rows if r.gate == PG.UNOBS_ARTEFACT_ROW)] == [
        (14, "IN-REGION", "(5.7,11.9)")], "an in-region ARTEFACT label is reported too"
    rows = PG.h2_rows(_metrics(unobs=_u3t_reading([UNOBS_SLOT], [_NOT])))
    assert _status(rows, PG.UNOBS_ARTEFACT_ROW) == "INFO" and next(r.value for r in rows if r.gate == PG.UNOBS_ARTEFACT_ROW) == []
    assert _status(PG.h2_rows(_metrics()), PG.UNOBS_ARTEFACT_ROW) == "INFO"
    untested = PG.unobs_reading(PG.unobs_labels(view([node(T0 + 10, "t"), aether(unobs_label(*UNOBS_SLOT))])),
                                H1BPP_R2_OFFSET, UNOBS_FLAGGED, UNOBS_PARTITIONS)
    rows = PG.h2_rows(_metrics(unobs=untested, unobs_artefacts_error="no bag (--no-bag)"))
    assert _status(rows, PG.UNOBS_ARTEFACT_ROW) == "NA"
    assert next(r.value for r in rows if r.gate == PG.UNOBS_ARTEFACT_ROW) == "U3-T not run: no bag (--no-bag)"
    out = _unobs_reading("outside")
    assert out["gate"] == "FAIL" and out["labels"][0]["u3t"] == "NOT-ARTEFACT" and out["labels"][0]["artefact"]["open_air"] > 0


def test_u3t_unverified_reason_classes_reach_the_gate_and_the_list_row():
    st, far = _u3t_wall_map(), _u3t_wall_map(xs=12)
    sol, off = _seed42_solids(), H1BPP_R2_OFFSET
    lab = _label(U3T_WALL)
    reading, used = PG.u3t_frames_reading(lab, [(5, None), (4, far), (6, st)], DEMO, off, sol)
    assert used == 6 and reading["status"] == "NOT-ARTEFACT" and reading["targets"] == 26
    lab27 = _label(U3T_WALL, faces=27)
    for frames, cls in (([(5, None)], PG.U3T_WHY_FRAME), ([(5, None), (4, far)], PG.U3T_WHY_COMPONENT),
                        ([(5, None), (4, far), (6, st)], PG.U3T_WHY_FACES), ([(6, st), (5, None)], PG.U3T_WHY_FACES)):
        reading, used = PG.u3t_frames_reading(lab27, frames, DEMO, off, sol)
        assert used is None and (reading["status"], reading["why_class"]) == ("UNVERIFIED", cls), frames
    assert reading["why"].endswith(f"({PG.U3T_WHY_FACES} 1, {PG.U3T_WHY_FRAME} 1)"), reading["why"]
    r = _u3t_reading([UNOBS_SLOT, _CENTRE], [_ART, reading])
    assert r["gate"] == "FAIL" and r["labels"][1]["u3t_why"] == PG.U3T_WHY_FACES
    assert f"7 UNVERIFIED ({PG.U3T_WHY_FACES})" in r["why"]
    lst = next(x.value for x in PG.h2_rows(_metrics(unobs=r)) if x.gate == PG.UNOBS_LIST_ROW)
    assert [(x["cluster"], x.get("u3t_why")) for x in lst] == [(14, None), (7, PG.U3T_WHY_FACES)]


def test_u3t_world_check_needs_the_sdf_the_verdict_hashed(tmp_path):
    import hashlib

    sdf = tmp_path / "w.sdf"
    sdf.write_bytes(b"<sdf version='1.9'><world name='w'/></sdf>\n")
    good = hashlib.sha256(sdf.read_bytes()).hexdigest()
    assert PG.u3t_world_check({"path": str(sdf), "sha256": good}) is None
    sdf.write_bytes(b"<sdf version='1.9'><world name='w2'/></sdf>\n")
    assert "sha256" in PG.u3t_world_check({"path": str(sdf), "sha256": good})
    assert "no sha256" in PG.u3t_world_check({"path": str(sdf)})
    assert "missing" in PG.u3t_world_check({"path": str(tmp_path / "gone.sdf"), "sha256": good})
    assert "missing" in PG.u3t_world_check({})


def test_u3t_run_metrics_reads_the_banner_and_the_hashed_sdf_or_marks_the_labels_unverified(tmp_path):
    import hashlib

    good = hashlib.sha256(open(SEED42_SDF, "rb").read()).hexdigest()

    def run(lines, sha):
        d = tmp_path / f"r{len(list(tmp_path.iterdir()))}"
        d.mkdir()
        log = [pilot(T0, "aether_pilot up (namespace=drone_1, drone_id=1, target_sys_id=2)"),
               node(T0, "AETHER ready. Waiting for /odom and /cloud...")] + lines + [
            node(T0 + 10, "t"), aether(unobs_label(*U3T_WALL, faces=26)), node(T0 + 20, "t")]
        (d / "launch.log").write_text("\n".join(log) + "\n", encoding="utf-8")
        (d / "verdict.json").write_text(json.dumps({
            "t0": T0, "lifecycle": {"liftoff_t": T0 + 5}, "end_t": T0 + 30, "end_reason": {"reason": "cap"},
            "coverage": {"offset": list(H1BPP_R2_OFFSET)}, "world": {"path": SEED42_SDF, "sha256": sha}}), encoding="utf-8")
        m = PG.run_metrics(str(d), use_bag=False)
        m["unobs"] = PG.unobs_reading(m["unobs_labels"], m["frame_offset"], UNOBS_FLAGGED, m["partitions"],
                                      artefacts=m["unobs_artefacts"])
        return m

    banner = _banner(1, 1.0, 3.5, 0.0)
    for lines, sha, cls in (([], good, PG.U3T_WHY_BANNER), ([banner], "0" * 64, PG.U3T_WHY_WORLD)):
        m = run(lines, sha)
        (a,) = m["unobs_artefacts"].values()
        assert (a["status"], a["why_class"]) == ("UNVERIFIED", cls), a
        assert m["unobs"]["gate"] == "FAIL" and f"77 UNVERIFIED ({cls})" in m["unobs"]["why"]
    m = run([banner], good)
    assert m["unobs_artefacts"] is None and m["unobs_artefacts_error"] == "no bag (--no-bag)"
    assert m["unobs"]["gate"] == "FAIL" and f"77 UNVERIFIED ({PG.U3T_WHY_NOT_RUN})" in m["unobs"]["why"]
    rows = PG.unobs_rows(m)
    assert _status(rows, PG.UNOBS_ARTEFACT_ROW) == "NA"
    assert next(r.value for r in rows if r.gate == PG.UNOBS_ARTEFACT_ROW) == "U3-T not run: no bag (--no-bag)"


def test_u3t_window_state_and_frame_order():
    ov = (-79, -109, -13)
    res32 = np.float32(0.2)
    cells = np.array([[1, 2, 3], [5, 5, 20], [99, 99, 49]])
    xyz = (np.float32(np.asarray(ov, dtype=np.float32) * res32)[None, :]
           + (cells.astype(np.float32) + np.float32(0.5)) * res32).astype(np.float32)
    st = PG.window_state_fn(xyz, np.array([False, True, False]), ov)
    g = [tuple(int(ov[a] + c[a]) for a in range(3)) for c in cells]
    assert [st(c) for c in g] == [1, 2, 1]
    assert st((ov[0], ov[1], ov[2])) == 0 and st((ov[0] - 1, ov[1], ov[2])) is None and st((ov[0] + 100, ov[1], ov[2])) is None
    assert PG.label_frame_order(10, 100) == [10, 9, 11, 8, 12, 7, 13]
    assert PG.label_frame_order(0, 3) == [0, 1, 2]
    assert PG.label_frame_order(5, 5) == [4, 3, 2], "no frame at or after: the latest ones before"
    assert PG.U3T_FRAME_REACH == 3
    for wrong in ((ov[0] + 2, ov[1], ov[2]), (ov[0], ov[1], ov[2] - 1)):
        with pytest.raises(ValueError):
            PG.window_state_fn(xyz, np.array([False, True, False]), wrong)


H2R2_L1441 = ("[exploration_node-6] [AETHER] UNOBS: cluster 324 is unobservable residue — 26 cells, centroid (-3.90, -8.40, 2.30), "
              "box (-3.90, -8.50, 1.10)..(-3.90, -8.30, 3.50): no flyable pose (in band, shell-clear, reachable) within 8.0 m "
              "images any of its 26 UNKNOWN faces at >= 10 deg (58611 poses, 195455 rays) — removed from the live set: never "
              "retired, never routed to")
H2R2_L3739 = ("[exploration_node-6] [AETHER] UNOBS: cluster 679 is unobservable residue — 52 cells, centroid (8.12, 11.80, 2.30), "
              "box (8.10, 11.50, 1.10)..(8.30, 12.10, 3.50): no flyable pose (in band, shell-clear, reachable) within 8.0 m "
              "images any of its 65 UNKNOWN faces at >= 10 deg (68708 poses, 1427612 rays) — removed from the live set: never "
              "retired, never routed to")


def _fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h = ((h ^ b) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def _decode_rle(s, n, base=None):
    import re as _re

    out = np.zeros(n, dtype=np.uint8) if base is None else base.copy()
    pos = 0
    for ch, cnt in _re.findall(r"([UFO.])(\d+)", s):
        c = int(cnt)
        if ch != ".":
            out[pos:pos + c] = {"U": 0, "F": 1, "O": 2}[ch]
        pos += c
    assert pos == n
    return out


def _fixture_state(name, label, composite=False):
    import struct

    fx = json.load(open(os.path.join(FIXTURES, name + ".json")))
    prev = None
    for g in fx["grids"]:
        lo, hi = g["roi_lo"], g["roi_hi"]
        d = [hi[a] - lo[a] + 1 for a in range(3)]
        prev = _decode_rle(g["rle"], d[0] * d[1] * d[2], prev if g.get("base") else None)
        if g["label"] == label:
            break
    assert g["label"] == label
    head = b"G" + struct.pack("<9i", *g["origin_voxel"], *lo, *hi)
    assert f"{_fnv1a64(head + prev.tobytes()):016x}" == g["fnv1a64"], f"{name}/{label}: checksum"
    arr = prev.reshape(d[2], d[1], d[0])
    ov = g["origin_voxel"]

    def state(c):
        if not composite and not all(ov[a] <= c[a] < ov[a] + PG.WINDOW_DIMS[a] for a in range(3)):
            return None
        if not all(lo[a] <= c[a] <= hi[a] for a in range(3)):
            return None
        return int(arr[c[2] - lo[2], c[1] - lo[1], c[0] - lo[0]])
    return fx, state


def _label_cycle_grid(fx):
    ln = fx["facts"]["label"]["line"]
    return f"L{min(c['line'] for c in fx['cycles'] if c['line'] > ln)}"


def test_u3t_h2_run2_324_reads_artefact_and_679_passes_in_region():
    view_ = PG.LogView.from_lines([node(T0, "AETHER ready."), H2R2_L1441, node(T0 + 230, "t"), H2R2_L3739])
    labs = PG.unobs_labels(view_)
    art = {}
    expect = {324: ("h2r2_hold_324", "L1444", 26, 26, "obstacle_11", (0.165, 0.265)),
              679: ("h2r2_hold_679", "L3742", 52, 65, "obstacle_10", (0.101, 0.301))}
    for lab in labs["labels"]:
        name, grid, n_t, n_f, solid, (dlo, dhi) = expect[lab["cluster"]]
        fx, st = _fixture_state(name, grid)
        assert _label_cycle_grid(fx) == grid and fx["world_offset"] == [-2.45, 0.09, -0.02]
        comp = PG.label_component(lab, st, DEMO)
        assert comp is not None and len(comp["cells"]) == lab["cells"], lab["cluster"]
        a = PG.artefact_reading(comp, fx["world_offset"], _seed42_solids())
        assert (a["status"], a["targets"], a["faces"], a["inside"], a["open_air"], a["solids"]) == (
            "ARTEFACT", n_t, n_f, n_t, 0, [solid]), (lab["cluster"], a)
        assert a["depth_m"] == [pytest.approx(dlo, abs=0.0015), pytest.approx(dhi, abs=0.0015)], a
        art[lab["line"]] = a
    off = (-2.45, 0.09, -0.02)
    r = PG.unobs_reading(labs, off, UNOBS_FLAGGED, UNOBS_PARTITIONS, artefacts=art)
    assert r["gate"] == "PASS", r
    assert [(x["cluster"], x["region"], x["u3t"], x["verdict"]) for x in r["labels"]] == [
        (324, "OUTSIDE", "ARTEFACT", "ARTEFACT"), (679, "(5.7,11.9)", "ARTEFACT", "IN-REGION")]
    assert (r["artefact"], r["relaxed"]) == ([324, 679], [324])
    assert "1 inside a flagged region (1 also ARTEFACT: [679])" in r["why"], r["why"]
    rows = PG.h2_rows(_metrics(unobs=r))
    assert _status(rows, PG.UNOBS_GATE_ROW) == "PASS" and _status(rows, PG.UNOBS_ARTEFACT_ROW) == "WARN"
    assert [(v["cluster"], v["verdict"]) for v in next(x.value for x in rows if x.gate == PG.UNOBS_ARTEFACT_ROW)] == [
        (324, "ARTEFACT"), (679, "IN-REGION")]
    parent = PG.unobs_reading(labs, off, UNOBS_FLAGGED, UNOBS_PARTITIONS)
    assert parent["gate"] == "FAIL" and parent["outside"] == [324]


def test_u3t_the_unobs_reviews_phantom_fixtures_read_under_both_rules():
    cases = [("h1b_r1_unobs", 26, (-77, -76), (90, 90), "NOT-ARTEFACT", "OUTSIDE", "FAIL"),
             ("h1bp_r1_unobs", 39, (16, 16), (-56, -54), "ARTEFACT", "ARTEFACT", "PASS")]
    got = {}
    for name, n, xr, yr, u3t, verdict, gate in cases:
        fx, st = _fixture_state(name, "phantom", composite=True)
        cells = [(i, j, k) for i in range(xr[0], xr[1] + 1) for j in range(yr[0], yr[1] + 1) for k in range(5, 18)]
        assert len(cells) == n
        c = [sum((v[a] + 0.5) * 0.2 for v in cells) / n for a in range(3)]
        lo = [min((v[a] + 0.5) * 0.2 for v in cells) for a in range(3)]
        hi = [max((v[a] + 0.5) * 0.2 for v in cells) for a in range(3)]
        mk = min(fx["markers"][0]["clusters"], key=lambda m: math.hypot(m[0] - c[0], m[1] - c[1]))
        assert (round(mk[0], 2), round(mk[1], 2), mk[3]) == (round(c[0], 2), round(c[1], 2), float(n)), "the marker is the phantom"
        lab = _label((90, n, tuple(c), tuple(lo), tuple(hi)), faces=n)
        comp = PG.label_component(lab, st, DEMO)
        assert comp is not None and sorted(comp["cells"]) == sorted(cells), name
        a = PG.artefact_reading(comp, fx["world_offset"], _seed42_solids())
        r = PG.unobs_reading({"labels": [lab], "standing": 1, "standing_cells": n, "released": 0, "dissolved": 0,
                              "last_done_note": None}, fx["world_offset"], UNOBS_FLAGGED, UNOBS_PARTITIONS, artefacts={lab["line"]: a})
        row = r["labels"][0]
        assert (row["region"], row["u3t"], row["verdict"], r["gate"]) == ("OUTSIDE", u3t, verdict, gate), (name, row, a)
        got[name] = (a["targets"], a["inside"], a["open_air"], a["depth_m"], a["solids"])
    assert got["h1b_r1_unobs"][:3] == (26, 0, 26) and got["h1b_r1_unobs"][3] == [pytest.approx(-0.083, abs=0.002)] * 2
    assert got["h1bp_r1_unobs"][:3] == (39, 39, 0) and got["h1bp_r1_unobs"][4] == ["obstacle_18"]
    assert got["h1bp_r1_unobs"][3] == [pytest.approx(0.143, abs=0.002), pytest.approx(0.228, abs=0.002)]


H2C = ("h2_e248c18_1", "h2_e248c18_2")
_HAVE_H2C = SLOW and all(os.path.exists(os.path.join(RUNS, r, "verdict.json")) for r in H2C)


@pytest.mark.skipif(not _HAVE_H2C, reason="opt-in (AETHER_SLOW_TESTS=1) and the H2 #3 run dirs (logs_local is local-only)")
def test_reselect_watch_reproduces_the_h2_3_reads_n1_table():
    want = {
        "h2_e248c18_1": ({"brake": 5, "ring/ban": 3, "segment": 2}, [
            (485, 5516, [(5285, 485, "ring/ban", 5350), (5386, 485, "ring/ban", 5441)]),
            (508, 6492, [(3947, 119, "segment", 4043), (5441, 119, "brake", 5587)]),
            (770, 6883, [(6530, 770, "brake", 6568), (6757, 770, "ring/ban", 6824)]),
            (750, 7111, [(6008, 750, "brake", 6068), (6143, 750, "brake", 6167)]),
            (509, 7201, [(6867, 509, "brake", 6886), (6947, 509, "segment", 7114)])]),
        "h2_e248c18_2": ({"brake": 3, "unseen": 1}, [
            (1044, 7241, [(5384, 823, "brake", 5612), (5801, 823, "unseen", 5936)]),
            (783, 7242, [(5734, 783, "brake", 5801), (5949, 783, "brake", 6012)])]),
    }
    for rid in H2C:
        d = os.path.join(RUNS, rid)
        lift = json.load(open(os.path.join(d, "verdict.json")))["lifecycle"]["liftoff_t"]
        rs = PG.reselect_watch(PG.LogView.from_lines(PG.read_lines(os.path.join(d, "launch.log"))), lift)
        by, backstops = want[rid]
        assert rs["by_leave_cause"] == by, rid
        got = [(b["cluster"], b["line"], [(a["line"], a["cluster"], a["end"], a["end_line"]) for a in b["attempts"]])
               for b in rs["backstops"]]
        assert got == backstops, rid
        assert (rs["refunds"], rs["count_mismatches"]) == (0, []), rid
        if rid == "h2_e248c18_2":
            assert {823, 1043, 1044} <= set(next(b["lineage"] for b in rs["backstops"] if b["cluster"] == 1044))
        assert _status(PG.h2_rows(_metrics(reselect_watch=rs)), PG.RL_ROW) == "WARN"


H2 = ("h2_a7e1f40_1", "h2_a7e1f40_2")
_HAVE_H2R2 = SLOW and os.path.exists(os.path.join(RUNS, H2[1], "verdict.json"))


@pytest.mark.skipif(not (_HAVE_H2R2 and _have_rclpy()), reason="opt-in (AETHER_SLOW_TESTS=1), the H2 run 2 dir and a sourced ROS 2")
def test_u3t_the_cli_reads_324_artefact_on_the_h2_run2_bag(tmp_path):
    flagged = tmp_path / "dr.json"
    flagged.write_text(json.dumps({"census": {"flagged_regions": UNOBS_FLAGGED}}))
    out = tmp_path / "pg.json"
    assert PG.main([os.path.join(RUNS, H2[1]), "--gates", "H2", "--flagged", str(flagged), "--json", str(out)]) == 0
    (m,) = json.load(open(out))
    u = m["unobs"]
    assert u["gate"] == "PASS" and (u["artefact"], u["relaxed"]) == ([324, 679], [324]) and u["outside"] == [] and u["unverified"] == []
    assert m["unobs_artefacts_error"] is None
    by = {x["cluster"]: x for x in u["labels"]}
    assert (by[324]["region"], by[324]["u3t"], by[324]["verdict"]) == ("OUTSIDE", "ARTEFACT", "ARTEFACT")
    assert (by[679]["region"], by[679]["u3t"], by[679]["verdict"]) == ("(5.7,11.9)", "ARTEFACT", "IN-REGION")
    a324, a679 = by[324]["artefact"], by[679]["artefact"]
    assert (a324["targets"], a324["inside"], a324["solids"]) == (26, 26, ["obstacle_11"])
    assert a324["depth_m"] == [pytest.approx(0.165, abs=0.0015), pytest.approx(0.265, abs=0.0015)]
    assert (a679["targets"], a679["faces"], a679["inside"], a679["solids"]) == (52, 65, 52, ["obstacle_10"])
    assert (a324["frame_index"], a679["frame_index"]) == (390, 1071)
    assert a324["frame_dt_s"] == pytest.approx(0.075, abs=0.002) and a679["frame_dt_s"] == pytest.approx(0.047, abs=0.002)
    rows = {r["gate"]: r for r in m["gates"]["H2"]}
    assert rows[PG.UNOBS_GATE_ROW]["status"] == "PASS" and rows[PG.UNOBS_ARTEFACT_ROW]["status"] == "WARN"
    assert [(v["cluster"], v["verdict"]) for v in rows[PG.UNOBS_ARTEFACT_ROW]["value"]] == [(324, "ARTEFACT"), (679, "IN-REGION")]
    parent = PG.unobs_reading(m["unobs_labels"], m["frame_offset"], UNOBS_FLAGGED, m["partitions"])
    assert parent["gate"] == "FAIL" and parent["outside"] == [324]
    assert (m["unobs_trail"]["reading"], m["unobs_trail"]["last_done"]["line"], m["unobs_trail"]["last_done"]["retired"]) == (
        "no-note", 7749, 3)
    assert rows[PG.UNOBS_TRAIL_ROW]["status"] == "NA" and m["unobs_trail"]["lines"]["observable"] == 0
