# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import bisect
import functools
import hashlib
import json
import math
import os
import re
import sqlite3
import statistics
import sys
from dataclasses import dataclass
from typing import Callable, Dict, Iterable, Iterator, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from aether_harness import done_reachability as DR
from aether_harness.verdict import launchlog as LL
from aether_harness.verdict import truth as TR
from aether_harness.verdict import world as W

RES = 0.2
WINDOW_DIMS = (100, 100, 50)
WINDOW_INIT_ORIGIN_M = (-10.0, -10.0, -5.0)
BIN_TIE_BREAK_M = 1e-5
TUPLE_TOL_M = 0.005
DEFAULT_CORRIDOR_R_CELLS = 2
STATIONARY_RADIUS_M = 0.5
COVERAGE_TIMES_S = (300.0, 600.0)
BAN_ELIGIBLE_CAUSES = ("held-target-invalidated", "previously-invalidated")
BAN_MATCH_RECENT = 8
BAN_CLASSES_U1 = ("geometry", "unlabelled")
BAN_CLASSES_ALL = ("geometry", "unlabelled", "braking")
DRAIN_RACE_MAX_PLANS = 2
PAIR_WINDOW_S = 0.05

_NUM = r"([-\d.]+)"

PROGRAM_TOKENS: Tuple[Tuple[str, "re.Pattern[str]"], ...] = (
    ("commit_released", re.compile(r"\[AETHER\] LOCAL: commit released \(")),
    ("uncommitted_released", re.compile(r"\[AETHER\] LOCAL: uncommitted emission released \(")),
    ("local_commit_stalled", re.compile(r"\[AETHER\] WARN: local commit stalled")),
    ("refusal_published", re.compile(r"target refusal published: ENU=")),
    ("refusal_unmatched", re.compile(r"target refusal unmatched \(")),
    ("cluster_retired", re.compile(r"\[AETHER\] cluster retired: ")),
    ("speed_governed_heading", re.compile(r"speed governed \(heading\):")),
    ("route_stalled", re.compile(r"\[AETHER\] GLOBAL: route stalled")),
    ("gain_recovered", re.compile(r"\[AETHER\] GLOBAL \S+ LOCAL: gain recovered")),
    ("emission_banned", re.compile(r"\[AETHER\] GLOBAL emission banned")),
    ("target_latched", re.compile(r"target latched:")),
    ("graph_crumb_minted", re.compile(r"\[AETHER\] graph crumb minted: ")),
    ("graph_edge_severed", re.compile(r"\[AETHER\] graph edge severed: ")),
    ("graph_edge_blocked", re.compile(r"\[AETHER\] graph edge blocked: ")),
    ("graph_edge_readmitted", re.compile(r"\[AETHER\] graph edge re-admitted: ")),
    ("graph_attachment_waiting", re.compile(r"\[AETHER\] graph attachment waiting: ")),
    ("graph_chain_bridged", re.compile(r"\[AETHER\] graph chain bridged: ")),
    ("graph_chain_broken", re.compile(r"\[AETHER\] graph chain broken: ")),
    ("graph_sever_bridged", re.compile(r"\[AETHER\] graph edge bridged: ")),
    ("graph_sever_unbridged", re.compile(r"\[AETHER\] graph edge unbridged: ")),
    ("global_node_held", re.compile(r"\[AETHER\] GLOBAL: holding node \d+ ")),
    ("global_hold_released", re.compile(r"\[AETHER\] GLOBAL: hold on node \d+ released after \d+ cycles \S+ popped over ")),
    ("route_start_unflyable", re.compile(r"\[AETHER\] route start: none flyable")),
    ("graph_segment_repreferred", re.compile(r"\[AETHER\] graph segment re-preferred: ")),
    ("emission_suppressed", re.compile(r"\[AETHER\] GLOBAL emission suppressed")),
    ("banned_node_passed", re.compile(r"\[AETHER\] GLOBAL: banned node \d+ passed through")),
    ("cluster_ban_blocked", re.compile(r"\[AETHER\] GLOBAL: cluster \d+ ban-blocked")),
    ("cluster_ring_blocked", re.compile(r"\[AETHER\] GLOBAL: cluster \d+ ring-blocked")),
    ("refusal_repeat_noop", re.compile(r"\[AETHER\] GLOBAL refusal repeats a live ban")),
    ("local_margin_preference", re.compile(r"\[AETHER\] LOCAL: R\+1 preference \S+ committing to ")),
    ("global_margin_wait", re.compile(r"\[AETHER\] GLOBAL: margin wait on node \d+ at ")),
    ("global_margin_wait_ended", re.compile(r"\[AETHER\] GLOBAL: margin wait on node \d+ ended after ")),
    ("global_margin_wait_lapsed", re.compile(r"\[AETHER\] GLOBAL: margin wait on node \d+ lapsed after ")),
    ("global_hold_into_margin_wait", re.compile(r"\[AETHER\] GLOBAL: hold on node \d+ released after \d+ cycles \S+ the leg to the "
                                                r"next waypoint clears the pilot's rule; ")),
    ("route_start_margin_preferred", re.compile(r"\[AETHER\] GLOBAL: route start node \d+ preferred over the nearer node ")),
    ("approach_margin_fallback", re.compile(r"\[AETHER\] GLOBAL: cluster \d+ approach clears only the pilot's rule \(R\)")),
    ("route_start_by_cost", re.compile(r"\[AETHER\] GLOBAL: route start by total cost \S+ node \d+ at ")),
    ("banned_node_replaced", re.compile(r"\[AETHER\] GLOBAL: banned node \d+ replaced by node \d+ at ")),
    ("reselect_uncounted", re.compile(r"\[AETHER\] GLOBAL: re-selection of cluster \d+ not counted toward RESELECT_CAP")),
    ("reselect_exemption_spent", re.compile(r"\[AETHER\] GLOBAL: re-selection of cluster \d+ counted toward RESELECT_CAP")),
    ("successor_adopted", re.compile(r"\[AETHER\] GLOBAL: successor adopted: cluster \d+ ")),
    ("braking_before_turn", re.compile(r"\[AETHER\] GLOBAL: braking before turn \(v=")),
    ("brake_released", re.compile(r"\[AETHER\] GLOBAL: brake released after \d+ cycles")),
    ("brake_reselect_uncounted", re.compile(r"\[AETHER\] GLOBAL: brake re-selection of cluster \d+ not counted toward RESELECT_CAP")),
    ("brake_reselect_spent", re.compile(r"\[AETHER\] GLOBAL: brake re-selection of cluster \d+ counted toward RESELECT_CAP")),
    ("final_approach_reselect_uncounted", re.compile(r"\[AETHER\] GLOBAL: final-approach re-selection of cluster \d+ not counted "
                                                     r"toward RESELECT_CAP")),
    ("final_approach_reselect_spent", re.compile(r"\[AETHER\] GLOBAL: final-approach re-selection of cluster \d+ counted toward "
                                                 r"RESELECT_CAP")),
    ("reselect_leave_refunded", re.compile(r"\[AETHER\] GLOBAL: leave of cluster \d+ refunded ")),
    ("dwell_started", re.compile(r"\[AETHER\] GLOBAL: arrived at cluster \d+ .*dwelling [\d.]+ s at the goal \(")),
    ("dwell_at_selection", re.compile(r"\[AETHER\] GLOBAL: arrived at cluster \d+ at its selection \S+ the goal lies ")),
    ("dwell_continues", re.compile(r"\[AETHER\] GLOBAL: dwell continues on cluster \d+ after ")),
    ("dwell_complete", re.compile(r"\[AETHER\] GLOBAL: dwell at cluster \d+ complete after ")),
    ("dwell_dissolved", re.compile(r"\[AETHER\] GLOBAL: dwell at cluster \d+ ended after ")),
    ("dwell_holds_pose", re.compile(r"\[AETHER\] GLOBAL: dwell holds the pose \(")),
    ("viewpoint_routed", re.compile(r"\[AETHER\] GLOBAL: cluster \d+ approach and fallbacks shell-blocked(?: or out of view)? \S+ "
                                    r"routing to the viewpoint \(")),
    ("dwell_unseen", re.compile(r"\[AETHER\] GLOBAL: dwell at cluster \d+ unseen after ")),
    ("approach_out_of_view", re.compile(r"\[AETHER\] GLOBAL: cluster \d+ approach out of view \S+ it sees \d+ of \d+ sampled members")),
    ("unobs_residue", re.compile(r"\[AETHER\] UNOBS: cluster \d+ is unobservable residue ")),
    ("unobs_released", re.compile(r"\[AETHER\] UNOBS: residue cluster \d+ released ")),
    ("unobs_dissolved", re.compile(r"\[AETHER\] UNOBS: residue cluster \d+ dissolved ")),
    ("unobs_done", re.compile(r"\[AETHER\] UNOBS: DONE with \d+ unobservable residue cluster\(s\)")),
    ("unobs_observable", re.compile(r"\[AETHER\] UNOBS: cluster \d+ observable \S+ a pose at \(")),
    ("unobs_doubt", re.compile(r"\[AETHER\] UNOBS: cluster \d+ in doubt \S+ ")),
    ("unobs_deferred", re.compile(r"\[AETHER\] UNOBS: cluster \d+ deferred \S+ ")),
    ("unobs_done_retired", re.compile(r"\[AETHER\] UNOBS: DONE leaves \d+ retired cluster\(s\), ids ")),
    ("unobs_done_deferred", re.compile(r"\[AETHER\] UNOBS: DONE deferred \S+ ")),
    ("unobs_done_deferral", re.compile(r"\[AETHER\] UNOBS: DONE deferral over after \d+ cycle\(s\), ")),
    ("ledger_arrival", re.compile(r"\[AETHER\] LEDGER: region at \([^)]*\) \S+ arrival \d+ of \d+ \(cluster \d+")),
    ("ledger_retired", re.compile(r"\[AETHER\] cluster retired: region-visits \d+ arrivals at \(")),
    ("ledger_stall", re.compile(r"\[AETHER\] LEDGER: region at \([^)]*\) \S+ stall \d+ of \d+ since its last arrival")),
    ("ledger_stall_backstop", re.compile(r"\[AETHER\] WARN: region stall backstop \S+ region at \([^)]*\) stalled \d+x without an arrival")),
    ("ledger_stall_retired", re.compile(r"\[AETHER\] cluster retired: region-stalls \d+ skipped ranks at \(")),
    ("skin_v_mark", re.compile(r"\[AETHER\] LEDGER: region at \([^)]*\) \S+ unseen dwell recorded \(cluster \d+")),
    ("skin_v_clear", re.compile(r"\[AETHER\] LEDGER: region at \([^)]*\) \S+ unseen mark cleared by the arrival \(cluster \d+")),
    ("skin_v_label", re.compile(r"\[AETHER\] UNOBS: cluster \d+ is unobservable residue .*; U3-V: after an unseen dwell at its region ")),
    ("skin_v_hold", re.compile(r"\[AETHER\] UNOBS: residue cluster \d+ held under (?:U3-V|U3's letter) ")),
    ("gridpath_selected", re.compile(r"\[AETHER\] GLOBAL: final approach by grid path to cluster \d+ ")),
    ("gridpath_waypoint_hold", re.compile(r"\[AETHER\] GLOBAL: holding final-approach waypoint \(")),
    ("gridpath_waypoint_released", re.compile(r"\[AETHER\] GLOBAL: hold on final-approach waypoint \([^)]*\) released ")),
    ("gridpath_waypoint_ban", re.compile(r"\[AETHER\] GLOBAL: route invalidated .*; cause: .*\b(?:ban|ring) on final-approach waypoint \d+")),
    ("gridpath_budget_deferred", re.compile(r"\[AETHER\] GLOBAL: grid-path budget spent \S+ \d+ clusters? deferred ")),
)

_PROGRAM_TOKEN_RE = dict(PROGRAM_TOKENS)

COMMIT_RE = re.compile(r"committed=([-\d.]+|none)")
RELEASE_RE = re.compile(r"\[AETHER\] LOCAL: commit released \(([^)]+)\)")
REFUSAL_PUB_RE = re.compile(r"target refusal published: ENU=\(" + _NUM + "," + _NUM + "," + _NUM + r"\) cause=(\S+)(?: class=(final|transient))?")
UNMATCHED_RE = re.compile(r"target refusal unmatched \(rc=(-?\d+)[^)]*\):.*\(unmatched=(\d+)\)")
SELECT_L2G_RE = re.compile(r"\[AETHER\] LOCAL \S+ GLOBAL: streak \d+ \S+ \d+, routing to cluster (\d+)")
SELECT_REROUTE_RE = re.compile(r"\[AETHER\] GLOBAL: route invalidated \S+ re-routed to cluster (\d+)")
RETIRED_RE = re.compile(r"\[AETHER\] cluster retired: (\S+) (\d+) consecutive ranks at \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\) \S+ cluster (\d+)")
LEDGER_RETIRED_RE = re.compile(r"\[AETHER\] cluster retired: region-visits (\d+) arrivals at \(" + _NUM + ", " + _NUM + ", " + _NUM
                               + r"\) \S+ cluster (\d+) ")
LEDGER_RETIRED_FROM_RE = re.compile(r"written back from the arrival at cluster (\d+);")
LEDGER_STALL_RETIRED_RE = re.compile(r"\[AETHER\] cluster retired: region-stalls (\d+) skipped ranks at \(" + _NUM + ", " + _NUM + ", "
                                     + _NUM + r"\) \S+ clusters? (\d+(?:, \d+)*) leaves? GLOBAL ranking.*?its routes stalled (\d+)x")
LEDGER_ARRIVAL_RE = re.compile(r"\[AETHER\] LEDGER: region at \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\) \S+ arrival (\d+) of (\d+) "
                               r"\(cluster (\d+);")
LEDGER_STALL_RE = re.compile(r"\[AETHER\] LEDGER: region at \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\) \S+ stall (\d+) of (\d+) "
                             r"since its last arrival \(cluster (\d+);")
LEDGER_BACKSTOP_RE = re.compile(r"\[AETHER\] WARN: region stall backstop \S+ region at \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\) stalled (\d+)x "
                                r"without an arrival \(across re-mints\); skipping its clusters? (\d+(?:, \d+)*) for their lifetime")
GRAPH_RESUMED_RE = re.compile(r"\[AETHER\] graph attachment resumed after (\d+) waiting cycles")
_CHAIN_HEAD = (r"node (\d+) at \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\) was minted out of sight of the flown path's "
               r"attachment node (\d+) at \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\)")
CHAIN_BRIDGED_RE = re.compile(r"\[AETHER\] graph chain bridged: " + _CHAIN_HEAD + r" \S+ joined to it through (\d+) "
                              r"planner-placed nodes? (.*) \(([\d.]+) m, legs clear (R\+1|R only)\)$")
CHAIN_BROKEN_RE = re.compile(r"\[AETHER\] graph chain broken: " + _CHAIN_HEAD + r" \S+ no bridge on this grid")
SEVER_BRIDGED_RE = re.compile(r"\[AETHER\] graph edge bridged: (\d+)-(\d+) \(severed flown edge\) \S+ joined through (\d+) "
                              r"planner-placed nodes? .* \([\d.]+ m, legs clear (R\+1|R only)\)$")
SEVER_UNBRIDGED_RE = re.compile(r"\[AETHER\] graph edge unbridged: (\d+)-(\d+) \(severed flown edge\) \S+ no bridge on this grid")
GRAPH_SEVER_OUT_OF_VIEW_RE = re.compile(r"\[AETHER\] graph edge severed: .* out of view: blocked only through world memory")
HOLD_RELEASED_RE = re.compile(r"\[AETHER\] GLOBAL: hold on node (\d+) released after (\d+) cycles \S+ popped over")
HOLD_INTO_WAIT_RE = re.compile(r"\[AETHER\] GLOBAL: hold on node (\d+) released after (\d+) cycles \S+ the leg to the next waypoint "
                               r"clears the pilot's rule; (a margin wait for R\+1 follows|the margin wait for R\+1 resumes)")
HOLD_KEEPS_WAIT_RE = re.compile(r"\[AETHER\] GLOBAL: holding node (\d+) .*; the margin wait on this node (keeps its clock|already lapsed)")
WAIT_LAPSED_RE = re.compile(r"\[AETHER\] GLOBAL: margin wait on node (\d+) lapsed after (\d+) cycles \(" + _NUM
                            + r" s(; S3-6's no-progress window)?[^)]*\) \S+ popped over .*?to the next waypoint \(" + _NUM + ", " + _NUM + ", "
                            + _NUM + r"\)")
WAIT_ENDED_RE = re.compile(r"\[AETHER\] GLOBAL: margin wait on node (\d+) ended after (\d+) cycles \(" + _NUM + r" s\)")
MARGIN_PREF_RE = re.compile(r"\[AETHER\] LOCAL: R\+1 preference \S+ committing to \(" + _NUM + ", " + _NUM + ", " + _NUM
                            + r"\) gain=(\d+) over the R-feasible best \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\) gain=(\d+)")
COMMIT_RELEASE_TARGET_RE = re.compile(r"\[AETHER\] LOCAL: commit released \(([^)]+)\) target=\(" + _NUM + ", " + _NUM + ", " + _NUM + r"\)")
STALL_RE = re.compile(r"\[AETHER\] GLOBAL: route stalled \S+ skipping cluster (\d+) for (\d+) s")
STALL_SUCCESSORS_RE = re.compile(r"; target re-minted this cycle \S+ successors? (\d+(?:, \d+)*) skipped with it")
RSTART_RE = re.compile(r"\[AETHER\] GLOBAL: route start by total cost \S+ node (\d+) at " + _NUM + r" m \(" + _NUM
                       + r" m of flight, turns " + _NUM + r" deg\) over the ranking's start node (\d+) at " + _NUM + r" m \("
                       + _NUM + r" m of flight, turns " + _NUM + r" deg, (\d+) hops\)")
SELECT_HOPS_RE = re.compile(r"\[AETHER\] (LOCAL \S+ GLOBAL: streak \d+ \S+ \d+, routing to|GLOBAL: route invalidated \S+ re-routed to) "
                            r"cluster (\d+) \((\d+) hops, approach \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\)\)")
SHIM_ODOM_QUAT_RE = re.compile(r"\[px4_odom_shim_\w+\]: odom #\d+: pos=\(" + _NUM + "," + _NUM + "," + _NUM + r"\) quat=\("
                               + _NUM + "," + _NUM + "," + _NUM + "," + _NUM + r"\)")
STALL_HELD_RE = re.compile(r"; node \d+ held \d+ cycles")
STALL_DEMOTED_RE = re.compile(r"; segment \d+\S\d+ demoted")
BAN_BLOCKED_RE = re.compile(r"\[AETHER\] GLOBAL: cluster (\d+) ban-blocked")
BAN_BLOCKED_BOUND_RE = re.compile(r"\[AETHER\] GLOBAL: cluster \d+ ban-blocked at .*?\(retires after (\d+) ban-blocked ranks "
                                  r"spanning (\d+(?:\.\d+)?) s\)")
BAN_BLOCKED_AT_RE = re.compile(r"\[AETHER\] GLOBAL: cluster \d+ ban-blocked at \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\)")
BAN_BLOCKED_RETIRE_S = 60.0
BAN_BLOCKED_RETIRE_RANKS = 10
V3_CLOCK_MARGIN_S = 1.0
RANKING_OUTCOME_RES = (SELECT_L2G_RE, SELECT_REROUTE_RE, LL.STREAK_UNROUTABLE_RE, LL.GLOBAL_REROUTE_UNROUTABLE_RE,
                       LL.DONE_ENTRY_RE)
V3_BRIDGE_KEEPOUT_M = round(math.sqrt(3.0) * (3 + 1) * 0.2 + 1.0, 2)
DISSOLVED_CAUSE_RE = re.compile(r"; cause: .*?\btarget cluster (\d+) dissolved")
REPLACED_RE = re.compile(r"\[AETHER\] GLOBAL: banned node (\d+) replaced by node (\d+) at \(" + _NUM + ", " + _NUM + ", "
                         + _NUM + r"\) \((minted|reused), legs clear (R\+1|R only), " + _NUM + r" m from it\) in "
                         r"(the route|the ranking) \S+ its pass-through leg (the drone|node \d+) \S+ (node \d+|the goal) is refused"
                         r" \(first blocking cell \(-?\d+, -?\d+, -?\d+\)\)(?:; joined to nodes? (\d+(?:, \d+)*))?")
RESELECT_UNCOUNTED_RE = re.compile(r"\[AETHER\] GLOBAL: re-selection of cluster (\d+) not counted toward RESELECT_CAP .*?\((\d+) of "
                                   r"(\d+) selections since its last arrival; (\d+) of (\d+) uncounted\)")
RESELECT_SPENT_RE = re.compile(r"\[AETHER\] GLOBAL: re-selection of cluster (\d+) counted toward RESELECT_CAP \S+ its (\d+) "
                               r"uncounted ban / ring re-selections(?: / leave refunds)? since its last arrival are spent "
                               r"\((\d+) of (\d+) selections since its last arrival\)")
SUCCESSOR_ADOPTED_RE = re.compile(r"\[AETHER\] GLOBAL: successor adopted: cluster (\d+) \S+ cluster (\d+) \((pure id re-mint|successor): "
                                  r"approach \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\) " + _NUM + r" m from the old approach, "
                                  r"centroid moved " + _NUM + r" m\) \S+ route kept \((\d+) hops left, no select_route\), goal \("
                                  + _NUM + ", " + _NUM + ", " + _NUM + r"\)(?:, a shell-clear fallback " + _NUM
                                  + r" m from the approach)?; re-selection count (\d+) of (\d+) carried")
_XYZ = r"\(" + _NUM + ", " + _NUM + ", " + _NUM + r"\)"
_CELL = r"\((-?\d+), (-?\d+), (-?\d+)\)"
_F = r"[-\d.]+"
BRAKE_RE = re.compile(r"\[AETHER\] GLOBAL: braking before turn \(v=(?P<v>" + _F + r") m/s, head (?P<head>\d+|goal|waypoint \d+) at \((?P<hx>" + _F
                      + r"), (?P<hy>" + _F + r"), (?P<hz>" + _F + r")\), (?P<src>pop|route start|new head), (?:(?P<deg>\d+) deg off the motion|"
                      r"no bearing)\) \S+ (?:its leg is corridor-blocked at cell \((?P<cx>-?\d+), (?P<cy>-?\d+), (?P<cz>-?\d+)\) from "
                      r"the stop point \((?P<sx>" + _F + r"), (?P<sy>" + _F + r"), (?P<sz>" + _F + r")\) \((?P<off>" + _F + r") m ahead\)|"
                      r"(?P<turn>its bearing is >= \d+ deg off the motion above " + _F + r" m/s)|(?P<rev>a route start >= \d+ deg off "
                      r"the motion is never installed above " + _F + r" m/s)); brake target \((?P<bx>" + _F + r"), (?P<by>" + _F
                      + r"), (?P<bz>" + _F + r")\)")
BRAKE_RELEASED_RE = re.compile(r"\[AETHER\] GLOBAL: brake released after (?P<cycles>\d+) cycles \((?P<secs>" + _F + r") s\) \S+ "
                               r"(?:v=(?P<slowed>" + _F + r") m/s <= " + _F + r" m/s|the " + _F + r" s bound \((?:v=(?P<bound>" + _F
                               + r") m/s|(?P<novel>no velocity reading))\)); re-selecting from the near-stationary pose")
BRAKE_RESELECT_RE = re.compile(r"\[AETHER\] GLOBAL: brake re-selection of cluster (\d+) (not counted|counted) toward RESELECT_CAP")
TURNSTOP_BANNER_RE = re.compile(r"\[AETHER\] TURNSTOP stop model: stop = pose \+ v_hat \* \(v \* \((?P<lag>" + _F + r") s planning "
                                r"lag \+ (?P<trail>" + _F + r") s PX4 trail\) \+ v\^2 / \(2 \* (?P<a>" + _F + r") m/s\^2\)\) \S+ a = "
                                r"the pilot's max_accel, shared via the launch; a new GLOBAL head refused from it, or >= "
                                r"(?P<deg>\d+) deg off the motion above (?P<mps>" + _F + r") m/s, brakes first")
BRAKE_TARGET_RINGED_RE = re.compile(r"\[AETHER\] GLOBAL emission suppressed \d+ s: ENU=\([^)]*\) \S+ the pilot refused this brake "
                                    r"target \(transient")
BACKSTOP_CLUSTER_RE = re.compile(r"\[AETHER\] WARN: backstop \S+ cluster (\d+) re-selected")
SUCCESSOR_M = 1.5
LEDGER_MATCH_M = 1.5
LEDGER_REGION_CAP = 3
RESELECT_CAP = 3
RING_BLOCKED_RE = re.compile(r"\[AETHER\] GLOBAL: cluster (\d+) ring-blocked")
BAN_REGISTERED_RE = re.compile(r"\[AETHER\] GLOBAL emission banned: ENU=\(")
BAN_REGISTERED_KIND_RE = re.compile(r"\[AETHER\] GLOBAL emission banned: ENU=\(" + _NUM + ", " + _NUM + ", " + _NUM
                                    + r"\) \S+ the pilot refused this (node (\d+)|goal|brake target) for good")
GAIN_EXIT_RE = re.compile(r"\[AETHER\] GLOBAL \S+ LOCAL: gain recovered .*?route to cluster (\d+|none) dropped")
RING_RELEASE_RE = re.compile(r"\[AETHER\] LOCAL: (?:commit|uncommitted emission) released \(([^)]+)\) .*ring-suppressed (\d+) s")
LOCAL_STALL_CAP_RE = re.compile(r"\[AETHER\] WARN: local commit stalled")
LOCAL_STALLED_RE = re.compile(r"\[AETHER\] LOCAL: commit released \(stalled\) .*?\(stall abandon (\d+)/(\d+)\)"
                              r"(?:; pivot pause ([\d.]+) s \(cap ([\d.]+) s(: lapsed)?\))?")
RETIRE_INADMISSIBLE_EDGE = "inadmissible-edge"
RETIRE_OUT_OF_VIEW = "out-of-view"
ROUTE_CAUSE_RE = re.compile(r"\[AETHER\] GLOBAL: route invalidated .*?\); cause: (.+?)\s*$")
REROUTE_END_CAUSE_RE = re.compile(r"\[AETHER\] (WARN: GLOBAL re-route unroutable|GLOBAL \S+ DONE:) .*?; cause: (.+?)\s*$")
ROUTE_CAUSE_KEYS: Tuple[Tuple[str, Tuple[str, ...]], ...] = (
    ("blocked", ("segment blocked",)),
    ("ban", ("ban on ", "forced by a ban")),
    ("ring", ("ring on ", "forced by a ring")),
    ("dissolved", ("target cluster ",)),
    ("stall", ("forced by a stall",)),
    ("brake", ("forced by a brake",)),
    ("unattributed", ("unattributed",)),
)
CAUSE_ORDER = ("blocked", "dissolved", "ban", "ring", "stall", "brake", "unattributed")
CAUSE_CELL_RE = re.compile(r"^segment blocked at cell \((-?\d+), (-?\d+), (-?\d+)\)")
CAUSE_BAN_NODE_RE = re.compile(r"^(?:ban|ring) on node (\d+)\b")
RING_REGISTERED_RE = re.compile(r"\[AETHER\] GLOBAL emission suppressed \d+ s: ENU=\([^)]*\) \S+ the pilot refused this node (\d+) ")
OLD_BAN_CYCLES = 2
FORCE_STALE_RE = re.compile(r"\[AETHER\] GLOBAL emission (banned|suppressed)\b.*re-routing")
GUARD_FORCE_RE = re.compile(r"\[AETHER\] GLOBAL emission (banned|suppressed) \S+ re-routing: ENU=\(.*would have been emitted")
LIVE_CLUSTER_RES: Tuple["re.Pattern[str]", ...] = (
    SELECT_L2G_RE, SELECT_REROUTE_RE, LL.ARRIVED_RE, RETIRED_RE,
    re.compile(r"\[AETHER\] cluster retired: region-visits \d+ arrivals at \([^)]*\) \S+ cluster (\d+) "),
    re.compile(r"\[AETHER\] cluster retired: region-stalls \d+ skipped ranks at \([^)]*\) \S+ clusters? (\d+)"),
    re.compile(r"\[AETHER\] GLOBAL: cluster (\d+) "),
    re.compile(r"\[AETHER\] WARN: backstop \S+ cluster (\d+) re-selected"),
    re.compile(r"\[AETHER\] GLOBAL: successor adopted: cluster \d+ \S+ cluster (\d+) "),
)
G_MIN = 50
REFUSAL_GATE_CAUSES = ("path-blocked", "target-cell-rejected", "previously-invalidated")
RECENTER_ON_RE = re.compile(r"\[AETHER\] Grid recentered on \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\)")
CORRIDOR_BANNER_RE = re.compile(r"\[AETHER\] CORRIDOR clearance R=(\d+) cells")
ENU_RE = re.compile(r"ENU=\(" + _NUM + r", ?" + _NUM + r", ?" + _NUM + r"\)")
CAUSE_RE = re.compile(r"cause=(\S+)")
APPROACH_RE = re.compile(r"approach \(" + _NUM + ", " + _NUM + ", " + _NUM + r"\)")

_TS_RE = re.compile(r"\[(\d{10})\.(\d+)\]")
_PREFIX_RE = re.compile(r"^\[([A-Za-z0-9_]+-\d+)\]")


def line_stamps(lines: Sequence[str]) -> List[float]:
    out: List[Optional[float]] = []
    last: Optional[float] = None
    first: Optional[float] = None
    for ln in lines:
        m = _TS_RE.search(ln)
        if m:
            last = float(m.group(1)) + float("0." + m.group(2))
            if first is None:
                first = last
        out.append(last)
    if first is None:
        return [0.0] * len(lines)
    return [s if s is not None else first for s in out]


def drone_line_mask(lines: Sequence[str], ns: str = "drone_1") -> List[bool]:
    node_tag = f"[{ns}.aether_exploration]"
    pilot_tag = f"[aether_pilot_{ns}]"
    shim_tag = f"[px4_odom_shim_{ns}]"
    node_prefix: Optional[str] = None
    for ln in lines:
        if node_tag in ln:
            pm = _PREFIX_RE.match(ln)
            if pm:
                node_prefix = pm.group(1)
                break
    out: List[bool] = []
    for ln in lines:
        if pilot_tag in ln or shim_tag in ln or node_tag in ln:
            out.append(True)
        elif "[AETHER]" in ln:
            if node_prefix is None:
                out.append(True)
            else:
                pm = _PREFIX_RE.match(ln)
                out.append(pm is not None and pm.group(1) == node_prefix)
        else:
            out.append(not any(tag in ln for tag in ("[aether_pilot_", "[px4_odom_shim_", ".aether_exploration]")))
    return out


@dataclass
class LogView:
    lines: List[str]
    stamps: List[float]
    mine: List[bool]
    analysis: LL.LaunchLogAnalysis

    @classmethod
    def from_lines(cls, lines: Sequence[str], ns: str = "drone_1", path: str = "<lines>") -> "LogView":
        lines = list(lines)
        return cls(lines, line_stamps(lines), drone_line_mask(lines, ns), LL.analyze_launch_lines(lines, drone_ns=ns, path=path))

    def iter(self) -> Iterator[Tuple[int, float, str]]:
        for i, (ln, t, ok) in enumerate(zip(self.lines, self.stamps, self.mine)):
            if ok:
                yield i + 1, t, ln


def tokens_after(view: LogView, t_from: Optional[float]) -> Dict[str, int]:
    judge = [(k, rx) for k, rx in LL._COUNTED if rx is not None]  # noqa: SLF001 - the judge's own table, read-only
    out: Dict[str, int] = {"plan_local": 0, "plan_global": 0, "plan_done": 0}
    for k, _ in judge + list(PROGRAM_TOKENS):
        out[k] = 0
    for _, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        m = LL.PLAN_RE.search(ln)
        if m:
            out["plan_" + m.group(1).lower()] += 1
            continue
        for k, rx in judge:
            if rx.search(ln):
                out[k] += 1
        for k, rx in PROGRAM_TOKENS:
            if rx.search(ln):
                out[k] += 1
    return out


@dataclass
class Commitment:
    target: Tuple[float, float, float]
    t_commit: float
    t_release: Optional[float]
    last_age: float
    line: int
    gain: Optional[int] = None

    @property
    def dwell_s(self) -> Optional[float]:
        return None if self.t_release is None else self.t_release - self.t_commit


def commitments(view: LogView) -> List[Commitment]:
    out: List[Commitment] = []
    cur: Optional[Commitment] = None
    for p in view.analysis.plans:
        m = COMMIT_RE.search(view.lines[p.line - 1])
        age = None if (m is None or m.group(1) == "none") else float(m.group(1))
        new = age is not None and (cur is None or p.target != cur.target or age < cur.last_age - 1e-6)
        if cur is not None and (age is None or new):
            cur.t_release = p.t
            out.append(cur)
            cur = None
        if age is not None and cur is None:
            cur = Commitment(p.target, p.t, None, age, p.line, p.gain)
        elif age is not None and cur is not None:
            cur.last_age = age
    if cur is not None:
        out.append(cur)
    return out


def dwell_summary(comms: Sequence[Commitment], g_min: int = G_MIN) -> Dict:
    closed = [c.dwell_s for c in comms if c.dwell_s is not None]

    def split(sel: Sequence[Commitment]) -> Dict:
        d = [c.dwell_s for c in sel if c.dwell_s is not None]
        return {"commitments": len(sel), "median_commit_to_release_s": round(statistics.median(d), 3) if d else None}

    return {
        "commitments": len(comms),
        "median_commit_to_release_s": round(statistics.median(closed), 3) if closed else None,
        "median_last_age_s": round(statistics.median([c.last_age for c in comms]), 3) if comms else None,
        "g_min": g_min,
        "at_or_above_gmin": split([c for c in comms if c.gain is not None and c.gain >= g_min]),
        "below_gmin": split([c for c in comms if c.gain is not None and c.gain < g_min]),
    }


def mode_flips(plans: Sequence[LL.Plan], t_from: float, t_to: float, air_minutes: float) -> Dict:
    air = [p for p in plans if t_from <= p.t <= t_to]
    flips = sum(1 for a, b in zip(air, air[1:]) if a.mode != b.mode)
    return {"flips": flips, "airborne_min": round(air_minutes, 3), "per_min": round(flips / air_minutes, 3) if air_minutes > 0 else None}


def displacement_bins(t: np.ndarray, xy: np.ndarray, bin_s: float = 60.0) -> List[float]:
    bins: List[float] = []
    if len(t) < 2:
        return bins
    tb = t[0]
    while tb + bin_s <= t[-1]:
        i0 = int(np.searchsorted(t, tb))
        i1 = min(int(np.searchsorted(t, tb + bin_s)), len(t) - 1)
        bins.append(float(np.linalg.norm(xy[i1] - xy[i0])))
        tb += bin_s
    return bins


def mode_episodes(plans: Sequence[LL.Plan], t_from: float, t_to: float) -> List[Tuple[str, float, float]]:
    eps: List[List] = []
    for p in plans:
        if not (t_from <= p.t <= t_to):
            continue
        if eps and eps[-1][0] == p.mode:
            continue
        if eps:
            eps[-1][2] = p.t
        eps.append([p.mode, p.t, t_to])
    if eps:
        eps[0][1] = t_from
    return [(e[0], float(e[1]), float(e[2])) for e in eps]


def displacement_by_phase(t: np.ndarray, xy: np.ndarray, episodes: Sequence[Tuple[str, float, float]]) -> Dict[str, Dict]:
    acc: Dict[str, List[float]] = {}
    for mode, a, b in episodes:
        if b <= a or len(t) == 0:
            continue
        i0 = min(int(np.searchsorted(t, a)), len(t) - 1)
        i1 = min(int(np.searchsorted(t, b)), len(t) - 1)
        net = float(np.linalg.norm(xy[i1] - xy[i0]))
        s = acc.setdefault(mode, [0.0, 0.0, 0.0])
        s[0] += net
        s[1] += (b - a) / 60.0
        s[2] += 1
    return {m: {"net_m_per_min": round(v[0] / v[1], 2) if v[1] > 0 else None, "minutes": round(v[1], 3), "episodes": int(v[2])} for m, v in acc.items()}


def longest_stationary_s(t: np.ndarray, xy: np.ndarray, radius: float = STATIONARY_RADIUS_M, start_step_s: float = 1.0) -> Tuple[float, Optional[float]]:
    best = (0.0, None)
    if len(t) < 2:
        return best
    starts = np.searchsorted(t, np.arange(t[0], t[-1], start_step_s))
    for i in np.unique(starts):
        d = np.linalg.norm(xy[i:] - xy[i], axis=1)
        out = np.nonzero(d >= radius)[0]
        j = (i + int(out[0])) if out.size else len(t) - 1
        dur = float(t[j] - t[i])
        if dur > best[0]:
            best = (dur, float(t[i]))
    return best


def longest_stationary_outside(t: np.ndarray, xy: np.ndarray, episodes: Sequence[Tuple[str, float, float]], masked_mode: str = "Done",
                               radius: float = STATIONARY_RADIUS_M, start_step_s: float = 1.0) -> Tuple[float, Optional[float]]:
    keep = np.ones(len(t), dtype=bool)
    for mode, a0, a1 in episodes:
        if mode == masked_mode:
            keep &= ~((t >= a0) & (t <= a1))
    best: Tuple[float, Optional[float]] = (0.0, None)
    edges = np.flatnonzero(np.diff(np.concatenate(([0], keep.astype(np.int8), [0]))))
    for s0, s1 in zip(edges[0::2], edges[1::2]):
        cand = longest_stationary_s(t[s0:s1], xy[s0:s1], radius, start_step_s)
        if cand[0] > best[0]:
            best = cand
    return best


def parse_route_causes(text: str) -> List[Dict]:
    out: List[Dict] = []
    for item in text.split(" + "):
        key = next((k for k, pre in ROUTE_CAUSE_KEYS if item.startswith(pre)), "unattributed")
        cm = CAUSE_CELL_RE.match(item)
        bm = CAUSE_BAN_NODE_RE.match(item)
        out.append({"key": key, "text": item, "cell": None if cm is None else [int(cm.group(k)) for k in (1, 2, 3)],
                    "node": None if bm is None else int(bm.group(1))})
    return out


def _cluster_named(ln: str) -> Optional[int]:
    for rx in LIVE_CLUSTER_RES:
        m = rx.search(ln)
        if m:
            return int(m.group(m.lastindex))
    return None


def invalidation_causes(view: LogView) -> List[Dict]:
    lines = list(view.iter())
    cluster_lines: Dict[int, List[int]] = {}
    for n, _, ln in lines:
        c = _cluster_named(ln)
        if c is not None:
            cluster_lines.setdefault(c, []).append(n)
    out: List[Dict] = []
    recenter = stall = False
    forcing: List[str] = []
    pending: List[str] = []
    pending_next: List[str] = []
    cycle_start = 0
    last_sel: Optional[int] = None
    plans = 0
    registered: Dict[int, int] = {}

    def named_live(new_cluster: Optional[int]) -> bool:
        return last_sel is not None and (
            new_cluster == last_sel or any(k >= cycle_start for k in cluster_lines.get(last_sel, [])))

    for n, t, ln in lines:
        if LL.PLAN_RE.search(ln):
            recenter = stall = False
            forcing = []
            pending, pending_next = pending_next, []
            cycle_start = n + 1
            plans += 1
            continue
        reg = BAN_REGISTERED_KIND_RE.search(ln)
        node = reg.group(5) if reg else None
        if node is None:
            rr = RING_REGISTERED_RE.search(ln)
            node = rr.group(1) if rr else None
        if node is not None:
            registered[int(node)] = plans
        if LL.RECENTER_RE.search(ln):
            recenter = True
            continue
        if STALL_RE.search(ln):
            stall = True
            continue
        g = GUARD_FORCE_RE.search(ln)
        if g:
            pending_next.append("ban" if g.group(1) == "banned" else "ring")
            continue
        f = FORCE_STALE_RE.search(ln)
        if f:
            forcing.append("ban" if f.group(1) == "banned" else "ring")
            continue
        if BRAKE_RELEASED_RE.search(ln):
            forcing.append("brake")
            continue
        route = LL.ROUTE_INVAL_RE.search(ln) is not None
        end = None if route else REROUTE_END_CAUSE_RE.search(ln)
        if not route and end is None:
            sm = SELECT_L2G_RE.search(ln)
            if sm:
                last_sel = int(sm.group(1))
            am = SUCCESSOR_ADOPTED_RE.search(ln)
            if am:
                last_sel = int(am.group(2))
            continue
        sm = SELECT_REROUTE_RE.search(ln) if route else None
        new_cluster = None if sm is None else int(sm.group(1))
        keys = (["stall"] if stall else []) + sorted(set(forcing + pending))
        if not keys:
            keys = ["blocked" if named_live(new_cluster) else "dissolved"]
        inferred = [k for k in CAUSE_ORDER if k in keys]
        tm = ROUTE_CAUSE_RE.search(ln) if route else end
        outcome = "route" if route else ("unroutable" if end.group(1).startswith("WARN") else "done")
        rec = {"line": n, "t": t, "outcome": outcome, "recenter": recenter, "stall_in_cycle": stall,
               "old_cluster": last_sel, "new_cluster": new_cluster, "inferred": inferred, "contradiction": None,
               "old_bans": []}
        if tm is None:
            rec.update({"source": "inferred", "causes": inferred, "cells": []})
        else:
            items = parse_route_causes(tm.group(tm.lastindex))
            token = [k for k in CAUSE_ORDER if any(i["key"] == k for i in items)]
            rec.update({"source": "token", "causes": token, "cells": [i["cell"] for i in items if i["cell"] is not None],
                        "token_text": tm.group(tm.lastindex)})
            rec["old_bans"] = [{"node": i["node"], "cycles": plans - registered[i["node"]]} for i in items
                               if i["key"] in ("ban", "ring") and i["node"] in registered
                               and plans - registered[i["node"]] >= OLD_BAN_CYCLES]
            why = []
            if "dissolved" in token and named_live(new_cluster):
                why.append(f"token 'dissolved' but cluster {last_sel} is named live at or after the cycle")
            missing = [k for k in ("stall", "ban", "ring", "brake") if k in inferred and k not in token]
            if missing:
                why.append(f"forcing line(s) {missing} in the cycle, not in the token")
            rec["contradiction"] = "; ".join(why) or None
        out.append(rec)
        if new_cluster is not None:
            last_sel = new_cluster
    return out


def invalidations_on_recenter_cycles(view: LogView) -> Dict:
    recs = invalidation_causes(view)
    routes = [r for r in recs if r["outcome"] == "route"]
    on = [r for r in routes if r["recenter"] and not r["stall_in_cycle"]]

    def tally(rows: Sequence[Dict]) -> Dict[str, int]:
        return {k: v for k, v in ((k, sum(1 for r in rows if k in r["causes"])) for k in CAUSE_ORDER) if v}

    rc4 = [r for r in recs if r["recenter"] and ("blocked" in r["causes"] or "unattributed" in r["causes"] or r["old_bans"])]
    sources: Dict[str, int] = {}
    outcomes: Dict[str, int] = {}
    for r in recs:
        sources[r["source"]] = sources.get(r["source"], 0) + 1
        outcomes[r["outcome"]] = outcomes.get(r["outcome"], 0) + 1
    return {
        "total": len(routes),
        "on_recenter_cycle": len(on),
        "after_stall": sum(1 for r in routes if r["stall_in_cycle"]),
        "other_lines": [r["line"] for r in routes if not r["recenter"] and not r["stall_in_cycle"]],
        "blocked_on_recenter": len(rc4),
        "blocked_on_recenter_lines": [{"line": r["line"], "source": r["source"], "outcome": r["outcome"], "cells": r["cells"],
                                       "old_bans": r["old_bans"]} for r in rc4],
        "by_cause_on_recenter": tally([r for r in recs if r["recenter"]]),
        "by_cause_all": tally(recs),
        "by_outcome": outcomes,
        "sources": sources,
        "contradictions": [{"line": r["line"], "why": r["contradiction"]} for r in recs if r["contradiction"]],
    }


def route_selections(view: LogView) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    for ln_no, _, ln in view.iter():
        m = SELECT_L2G_RE.search(ln) or SELECT_REROUTE_RE.search(ln)
        if m:
            out.append((ln_no, int(m.group(1))))
    return out


def pair_alternations(seq: Sequence[int]) -> List[Dict]:
    dedup: List[int] = []
    for c in seq:
        if not dedup or dedup[-1] != c:
            dedup.append(c)
    counts: Dict[Tuple[int, int], int] = {}
    for a, b in zip(dedup, dedup[1:]):
        key = (min(a, b), max(a, b))
        counts[key] = counts.get(key, 0) + 1
    rows = [{"pair": list(k), "switches": v, "selections": [seq.count(k[0]), seq.count(k[1])]} for k, v in counts.items()]
    rows.sort(key=lambda r: (-r["switches"], r["pair"]))
    return rows


def pair_alternations_split(sels: Sequence[Tuple[int, int]], separators: Sequence[int]) -> Tuple[List[Dict], List[Dict]]:
    runs: List[Tuple[int, int, int]] = []
    for ln, c in sels:
        if runs and runs[-1][2] == c:
            runs[-1] = (runs[-1][0], ln, c)
        else:
            runs.append((ln, ln, c))
    seps = sorted(separators)
    seq = [c for _, c in sels]
    within: Dict[Tuple[int, int], int] = {}
    cross: Dict[Tuple[int, int], int] = {}
    for (_, la, a), (lb, _, b) in zip(runs, runs[1:]):
        key = (min(a, b), max(a, b))
        i = bisect.bisect_right(seps, la)
        sep_between = i < len(seps) and seps[i] < lb
        tally = cross if sep_between else within
        tally[key] = tally.get(key, 0) + 1

    def rows(counts: Dict[Tuple[int, int], int]) -> List[Dict]:
        out = [{"pair": list(k), "switches": v, "selections": [seq.count(k[0]), seq.count(k[1])]} for k, v in counts.items()]
        out.sort(key=lambda r: (-r["switches"], r["pair"]))
        return out

    return rows(within), rows(cross)


def gate_switches_separated(sels: Sequence[Tuple[int, int]], gate_separators: Sequence[int],
                            other_separators: Sequence[int]) -> List[Dict]:
    gate, _ = pair_alternations_split(sels, gate_separators)
    strict, _ = pair_alternations_split(sels, list(gate_separators) + list(other_separators))
    kept = {tuple(r["pair"]): r["switches"] for r in strict}
    out = []
    for r in gate:
        d = r["switches"] - kept.get(tuple(r["pair"]), 0)
        if d:
            out.append({"pair": r["pair"], "switches": d, "of_gate_switches": r["switches"]})
    out.sort(key=lambda r: (-r["switches"], r["pair"]))
    return out


def alternation_readings(view: LogView, sels: Sequence[Tuple[int, int]], top: int = 5) -> Dict:
    gain_exit_lines = [n for n, _, ln in view.iter() if GAIN_EXIT_RE.search(ln)]
    arrival_done_lines = [n for n, _, ln in view.iter() if LL.ARRIVED_RE.search(ln) or LL.DONE_ENTRY_RE.search(ln)]
    within, cross = pair_alternations_split(sels, gain_exit_lines)
    return {"alternation": within[:top], "alternation_cross_episode": cross[:top],
            "alternation_all": pair_alternations([c for _, c in sels])[:top],
            "alternation_arrival_separated": gate_switches_separated(sels, gain_exit_lines, arrival_done_lines)[:top]}


def _enu(ln: str) -> Optional[Tuple[float, float, float]]:
    m = ENU_RE.search(ln)
    return None if m is None else (float(m.group(1)), float(m.group(2)), float(m.group(3)))


def _same(a: Sequence[float], b: Sequence[float], tol: float = TUPLE_TOL_M) -> bool:
    return all(abs(a[k] - b[k]) < tol for k in range(3))


def _cheb(a: Sequence[float], b: Sequence[float]) -> float:
    return max(abs(a[k] - b[k]) for k in range(3))


def refusal_class(cause: str, refused: Sequence[float], t: float, last_inval: Optional[Tuple[float, Tuple[float, float, float], bool]],
                  res: float = RES, marked: Optional[str] = None) -> str:
    if "braking" in cause:
        return "braking"
    if marked == "final":
        return "geometry"
    if marked == "transient":
        return "braking"
    if cause == "previously-invalidated":
        return "geometry"
    if last_inval is not None:
        t_inv, enu, braking = last_inval
        if 0.0 <= t - t_inv <= PAIR_WINDOW_S and _cheb(enu, refused) <= res + 1e-9:
            return "braking" if braking else "geometry"
    return "unlabelled"


def ban_registrations(view: LogView, t_from: Optional[float]) -> List[Dict]:
    out: List[Dict] = []
    for n, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        m = BAN_REGISTERED_KIND_RE.search(ln)
        if m:
            node = m.group(5)
            kind = "vertex" if node is not None else ("brake" if m.group(4) == "brake target" else "goal")
            out.append({"line": n, "t": t, "tuple": (float(m.group(1)), float(m.group(2)), float(m.group(3))),
                        "kind": kind, "node": None if node is None else int(node)})
    return out


def global_ban_reading(view: LogView, t_from: Optional[float], res: float = RES, recent_n: int = BAN_MATCH_RECENT,
                       ban_classes: Sequence[str] = BAN_CLASSES_U1) -> Dict:
    plans_by_line = {p.line: p for p in view.analysis.plans}
    plan_lines = [p.line for p in view.analysis.plans]

    def plans_between(a: int, b: int) -> int:
        return bisect.bisect_left(plan_lines, b) - bisect.bisect_right(plan_lines, a)

    goals = route_goals(view)
    regs = ban_registrations(view, t_from)
    brake_lines = brake_emission_lines(view)
    brake_tuples = [tuple(p.target) for p in view.analysis.plans if p.line in brake_lines]
    linked: set = set()
    token_checks: List[Dict] = []
    recent: List[Tuple[float, float, float]] = []
    last_inval: Optional[Tuple[float, Tuple[float, float, float], bool]] = None
    bans: List[Dict] = []
    braking_matched = 0
    repeats = 0
    unmatched = 0
    eligible_seen = 0
    marked_seen = 0
    for n, t, ln in view.iter():
        p = plans_by_line.get(n)
        if p is not None:
            if p.mode == "Global":
                tup = tuple(p.target)
                if tup in recent:
                    recent.remove(tup)
                recent.append(tup)
                del recent[:-recent_n]
            continue
        m = LL.INVAL_RE.search(ln)
        if m:
            cls, _cause, _cell = LL.classify_invalidation_tail(m.group(4))
            last_inval = (t, (float(m.group(1)), float(m.group(2)), float(m.group(3))), cls == LL.INVAL_CLASS_BRAKING)
            continue
        m = REFUSAL_PUB_RE.search(ln)
        if not m or (t_from is not None and t < t_from):
            continue
        cause = m.group(4)
        marked = m.group(5)
        if cause not in BAN_ELIGIBLE_CAUSES and "braking" not in cause and marked != "final":
            continue
        eligible_seen += 1
        marked_seen += int(marked is not None)
        refused = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        klass = refusal_class(cause, refused, t, last_inval, res, marked=marked)
        cands = [(i, g) for i, g in enumerate(recent) if _cheb(g, refused) <= res + 1e-9]
        own = None if not cands else min(cands, key=lambda c: (_cheb(c[1], refused), -c[0]))[1]
        linkable = marked == "final" or (marked is None and klass in ban_classes)
        reg = None if not linkable else next(
            (r for r in regs if r["line"] not in linked and r["line"] >= n and plans_between(n, r["line"]) <= DRAIN_RACE_MAX_PLANS
             and _cheb(r["tuple"], refused) <= res + 1e-9), None)
        if reg is not None:
            linked.add(reg["line"])
            agrees = own is not None and _same(own, reg["tuple"])
            token_checks.append({"line": n, "registration_line": reg["line"], "refused": list(refused),
                                 "token": list(reg["tuple"]), "reader": None if own is None else list(own), "agrees": agrees})
            if any(_same(b["tuple"], reg["tuple"]) for b in bans):
                repeats += 1
                continue
            bans.append({"line": n, "t": t, "refused": list(refused), "cause": cause, "class": klass, "marker": marked,
                         "tuple": list(reg["tuple"]), "kind": reg["kind"], "source": "token",
                         "registration_line": reg["line"], "counted_from": "registration",
                         "reader_match": None if own is None else list(own), "token_agrees": agrees})
            continue
        if own is None:
            unmatched += 1
            continue
        tup = own
        if klass not in ban_classes:
            braking_matched += 1
            continue
        if any(_same(b["tuple"], tup) for b in bans):
            repeats += 1
            continue
        kind = ("brake" if any(_same(tup, b) for b in brake_tuples)
                else "goal" if any(_cheb(tup, g) <= res + 1e-9 for g in goals) else "vertex")
        late = next((r["line"] for r in regs if r["line"] >= n and _same(r["tuple"], tup)), None)
        bans.append({"line": n, "t": t, "refused": list(refused), "cause": cause, "class": klass, "marker": marked,
                     "tuple": list(tup), "kind": kind, "source": "inferred", "registration_line": late,
                     "counted_from": "refusal"})
    for r in regs:
        if r["line"] in linked or any(_same(b["tuple"], r["tuple"]) for b in bans):
            continue
        bans.append({"line": r["line"], "t": r["t"], "refused": None, "cause": None, "class": None, "marker": None,
                     "tuple": list(r["tuple"]), "kind": r["kind"], "source": "token-orphan",
                     "registration_line": r["line"], "counted_from": "registration"})
    bans.sort(key=lambda b: b["line"])
    per_tuple: Dict[str, int] = {}
    total = 0
    for b in bans:
        start = b["registration_line"] if b["counted_from"] == "registration" else b["line"]
        c = sum(1 for p in view.analysis.plans if p.line > start and _same(p.target, b["tuple"]))
        b["emissions_after_ban"] = c
        per_tuple[str(tuple(b["tuple"]))] = c
        total += c
    by_class: Dict[str, int] = {}
    sources: Dict[str, int] = {}
    for b in bans:
        if b["class"] is not None:
            by_class[b["class"]] = by_class.get(b["class"], 0) + 1
        sources[b["source"]] = sources.get(b["source"], 0) + 1
    return {
        "ban_classes": list(ban_classes),
        "events": bans,
        "banned_tuples": len(bans),
        "banned_vertices": [b["tuple"] for b in bans if b["kind"] == "vertex"],
        "banned_goals": [b["tuple"] for b in bans if b["kind"] == "goal"],
        "banned_brake_targets": [b["tuple"] for b in bans if b["kind"] == "brake"],
        "by_class": by_class,
        "sources": sources,
        "registrations": len(regs),
        "marked_refusals": marked_seen,
        "final_unregistered": sum(1 for b in bans if b["source"] == "inferred" and b["marker"] == "final"),
        "token_crosscheck": {"linked": len(token_checks), "agree": sum(1 for c in token_checks if c["agrees"]),
                             "disagree": [c for c in token_checks if not c["agrees"]]},
        "emissions_after_ban": total,
        "emissions_after_ban_by_tuple": per_tuple,
        "eligible_refusals": eligible_seen,
        "not_banned_by_class": braking_matched,
        "repeat_refusals_of_banned": repeats,
        "refusals_matching_no_global_tuple": unmatched,
    }


def route_graph_components(strips: Sequence[Sequence[Sequence[float]]], vertices: Sequence[Sequence[float]],
                           banned_vertices: Sequence[Sequence[float]], res: float = RES) -> List[Dict]:
    reps: List[Tuple[float, float, float]] = []

    def vid(p: Sequence[float]) -> int:
        for i, r in enumerate(reps):
            if _cheb(r, p) <= res + 1e-9:
                return i
        reps.append((float(p[0]), float(p[1]), float(p[2])))
        return len(reps) - 1

    parent: Dict[int, int] = {}

    def find(i: int) -> int:
        while parent.setdefault(i, i) != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for strip in strips:
        ids = [vid(p) for p in strip]
        for a, b in zip(ids, ids[1:]):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
        for i in ids:
            find(i)
    for v in list(vertices) + list(banned_vertices):
        find(vid(v))
    banned_ids = {vid(v) for v in banned_vertices}
    comps: Dict[int, List[int]] = {}
    for i in range(len(reps)):
        comps.setdefault(find(i), []).append(i)
    out = [{"vertices": len(m), "banned": sum(1 for i in m if i in banned_ids),
            "members": [[round(c, 2) for c in reps[i]] for i in m]} for m in comps.values()]
    out.sort(key=lambda c: (-c["vertices"], c["members"]))
    return out


def route_goals(view: LogView) -> List[Tuple[float, float, float]]:
    goals: List[Tuple[float, float, float]] = []
    for _, _, ln in view.iter():
        m = APPROACH_RE.search(ln)
        if m and (SELECT_L2G_RE.search(ln) or SELECT_REROUTE_RE.search(ln)):
            goals.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
            continue
        m = SUCCESSOR_ADOPTED_RE.search(ln)
        if m:
            goals.append((float(m.group(10)), float(m.group(11)), float(m.group(12))))
    return goals


def brake_emission_lines(view: LogView) -> set:
    out = set()
    braking = False
    for n, _, ln in view.iter():
        if BRAKE_RE.search(ln):
            braking = True
            continue
        if BRAKE_RELEASED_RE.search(ln):
            braking = False
            continue
        m = LL.PLAN_RE.search(ln)
        if m:
            if braking and m.group(1) == "Global":
                out.add(n)
            elif m.group(1) != "Global":
                braking = False
    return out


def global_vertices(view: LogView, goals_tol: float = RES) -> List[Tuple[float, float, float]]:
    goals = route_goals(view)
    brakes = brake_emission_lines(view)
    out: List[Tuple[float, float, float]] = []
    for p in view.analysis.plans:
        if p.mode != "Global" or p.line in brakes:
            continue
        t = tuple(p.target)
        if any(_cheb(t, g) <= goals_tol + 1e-9 for g in goals) or any(_same(t, o) for o in out):
            continue
        out.append(t)
    return out


def refusal_accounting(view: LogView, t_from: Optional[float], r_cells: int = DEFAULT_CORRIDOR_R_CELLS, res: float = RES) -> Dict:
    after = [(n, t, ln) for n, t, ln in view.iter() if t_from is None or t >= t_from]
    by_cause: Dict[str, int] = {}
    by_marker: Dict[str, int] = {}
    unmatched_lines = 0
    unmatched_last: Optional[int] = None
    releases: Dict[str, int] = {}
    latched: List[Tuple[int, Tuple[float, float, float]]] = []
    finals: List[Tuple[int, Tuple[float, float, float]]] = []
    guard: List[Tuple[int, Tuple[float, float, float]]] = []
    latch_lines = guard_lines = 0
    for n, _, ln in after:
        m = REFUSAL_PUB_RE.search(ln)
        if m:
            by_cause[m.group(4)] = by_cause.get(m.group(4), 0) + 1
            mk = m.group(5) or "unmarked"
            by_marker[mk] = by_marker.get(mk, 0) + 1
            if mk == "final":
                finals.append((n, (float(m.group(1)), float(m.group(2)), float(m.group(3)))))
            continue
        m = UNMATCHED_RE.search(ln)
        if m:
            unmatched_lines += 1
            unmatched_last = int(m.group(2))
            continue
        m = RELEASE_RE.search(ln)
        if m:
            releases[m.group(1)] = releases.get(m.group(1), 0) + 1
            continue
        if _PROGRAM_TOKEN_RE["target_latched"].search(ln):
            latch_lines += 1
            e = _enu(ln)
            if e is not None:
                latched.append((n, e))
            continue
        if _PROGRAM_TOKEN_RE["emission_banned"].search(ln):
            guard_lines += 1
            e = _enu(ln)
            if e is not None:
                guard.append((n, e))
            continue
    a = view.analysis
    inval_after = [e for e in a.invalidations if t_from is None or e.t >= t_from]
    geo = [e for e in inval_after if not e.data.get("braking")]
    brk = [e for e in inval_after if e.data.get("braking")]
    geo_set = [(e.line, tuple(e.data["enu"])) for e in geo]
    latch_set: List[Tuple[int, Tuple[float, float, float]]] = geo_set + latched + finals
    seen_other = [tup for _, tup in geo_set + latched]
    final_only = {tup for _, tup in finals if not any(_same(tup, o) for o in seen_other)}
    accepts_after = [e for e in a.accepts if t_from is None or e.t >= t_from]
    latched_accepts = sum(1 for acc in accepts_after if any(acc.line > ln0 and _same(acc.data["enu"], tup) for ln0, tup in latch_set))
    braking_reaccepts = sum(1 for acc in accepts_after
                            if any(acc.line > e.line and _same(acc.data["enu"], e.data["enu"]) for e in brk)
                            and not any(acc.line > ln0 and _same(acc.data["enu"], tup) for ln0, tup in latch_set))
    r_m = r_cells * res
    near_dups: List[Tuple[float, float, float]] = []
    near_lines = 0
    for acc in accepts_after:
        e = acc.data["enu"]
        hit = False
        for ln0, tup in latch_set:
            if acc.line <= ln0 or _same(e, tup):
                continue
            if max(abs(e[k] - tup[k]) for k in range(3)) <= r_m + 1e-9:
                hit = True
                break
        if hit:
            near_lines += 1
            if tuple(e) not in near_dups:
                near_dups.append(tuple(e))
    ban = global_ban_reading(view, t_from, res)
    ban_all = global_ban_reading(view, t_from, res, ban_classes=BAN_CLASSES_ALL)
    return {
        "refusals_published": sum(by_cause.values()),
        "refusals_by_cause": by_cause,
        "refusals_by_marker": by_marker,
        "bridge_unmatched_lines": unmatched_lines,
        "bridge_unmatched_last_counter": unmatched_last,
        "local_releases": releases,
        "latch_lines": latch_lines,
        "latched_tuples_distinct": len({tup for _, tup in latch_set}),
        "latch_sources": {"invalidation_lines": len({tup for _, tup in geo_set}), "final_refusals": len({tup for _, tup in finals}),
                          "latched_lines": len({tup for _, tup in latched}), "final_refusal_only": len(final_only)},
        "accepts_of_latched_tuple": latched_accepts,
        "braking_exact_reaccepts": braking_reaccepts,
        "near_duplicate_accepts": {"lines": near_lines, "distinct": len(near_dups), "r_cells": r_cells},
        "ban": ban,
        "ban_all_causes": {k: ban_all[k] for k in ("banned_tuples", "emissions_after_ban", "emissions_after_ban_by_tuple", "by_class")},
        "guard_lines": guard_lines,
        "guard_tuples_distinct": len({tup for _, tup in guard}),
    }


def refusal_gate_reading(by_cause: Dict[str, int]) -> Dict:
    return {"count": sum(by_cause.get(c, 0) for c in REFUSAL_GATE_CAUSES),
            "by_cause": {c: by_cause[c] for c in REFUSAL_GATE_CAUSES if by_cause.get(c)},
            "channel": sum(by_cause.values())}


def retirements(view: LogView, t_from: Optional[float]) -> List[Dict]:
    out = []
    for n, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        m = RETIRED_RE.search(ln)
        if m:
            out.append({"line": n, "reason": m.group(1), "ranks": int(m.group(2)), "approach": [float(m.group(k)) for k in (3, 4, 5)], "cluster": int(m.group(6))})
            continue
        m = LEDGER_RETIRED_RE.search(ln)
        if m:
            w = LEDGER_RETIRED_FROM_RE.search(ln)
            out.append({"line": n, "reason": "region-visits", "ranks": int(m.group(1)),
                        "approach": [float(m.group(k)) for k in (2, 3, 4)], "cluster": int(m.group(5)),
                        "arrived_at": int(w.group(1)) if w else int(m.group(5))})
            continue
        m = LEDGER_STALL_RETIRED_RE.search(ln)
        if m:
            for c in m.group(5).split(", "):
                out.append({"line": n, "reason": "region-stalls", "ranks": int(m.group(1)),
                            "approach": [float(m.group(k)) for k in (2, 3, 4)], "cluster": int(c)})
    return out


def graph_watch(view: LogView, t_from: Optional[float], retired: Sequence[Dict]) -> Dict:
    rx = _PROGRAM_TOKEN_RE
    out: Dict = {"crumbs": 0, "first_crumb_s": None, "wait_streaks": 0, "longest_wait_cycles": None,
                 "flown_severed": 0, "flown_severed_out_of_view": 0, "unflown_blocked": 0, "readmitted": 0,
                 "chain_bridged": [], "chain_broken": [], "sever_bridged": [], "sever_unbridged": []}
    for _, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        if rx["graph_crumb_minted"].search(ln):
            out["crumbs"] += 1
            if out["first_crumb_s"] is None and t_from is not None:
                out["first_crumb_s"] = round(t - t_from, 2)
        elif rx["graph_attachment_waiting"].search(ln):
            out["wait_streaks"] += 1
        elif rx["graph_edge_severed"].search(ln):
            out["flown_severed"] += 1
            if GRAPH_SEVER_OUT_OF_VIEW_RE.search(ln):
                out["flown_severed_out_of_view"] += 1
        elif rx["graph_edge_blocked"].search(ln):
            out["unflown_blocked"] += 1
        elif rx["graph_edge_readmitted"].search(ln):
            out["readmitted"] += 1
        elif rx["graph_chain_bridged"].search(ln):
            m = CHAIN_BRIDGED_RE.search(ln)
            out["chain_bridged"].append(None if m is None else [int(m.group(1)), int(m.group(5)), int(m.group(9)), m.group(12)])
        elif rx["graph_chain_broken"].search(ln):
            m = CHAIN_BROKEN_RE.search(ln)
            out["chain_broken"].append(None if m is None else [int(m.group(1)), int(m.group(5))])
        elif rx["graph_sever_bridged"].search(ln):
            m = SEVER_BRIDGED_RE.search(ln)
            out["sever_bridged"].append(None if m is None else [int(m.group(1)), int(m.group(2)), int(m.group(3)), m.group(4)])
        elif rx["graph_sever_unbridged"].search(ln):
            m = SEVER_UNBRIDGED_RE.search(ln)
            out["sever_unbridged"].append(None if m is None else [int(m.group(1)), int(m.group(2))])
        else:
            m = GRAPH_RESUMED_RE.search(ln)
            if m:
                n = int(m.group(1))
                out["longest_wait_cycles"] = max(out["longest_wait_cycles"] or 0, n)
    out["retired_inadmissible_edge"] = [r["cluster"] for r in retired if r["reason"] == RETIRE_INADMISSIBLE_EDGE]
    return out


def global_leg_watch(view: LogView, t_from: Optional[float]) -> Dict:
    rx = _PROGRAM_TOKEN_RE
    out: Dict = {"holds": 0, "released": 0, "released_into_margin_wait": 0, "longest_released_cycles": None,
                 "no_flyable_start": 0}
    for _, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        if rx["global_node_held"].search(ln):
            out["holds"] += 1
        elif rx["route_start_unflyable"].search(ln):
            out["no_flyable_start"] += 1
        elif HOLD_INTO_WAIT_RE.search(ln):
            out["released_into_margin_wait"] += 1
        else:
            m = HOLD_RELEASED_RE.search(ln)
            if m:
                out["released"] += 1
                out["longest_released_cycles"] = max(out["longest_released_cycles"] or 0, int(m.group(2)))
    out["ended_otherwise"] = max(out["holds"] - out["released"] - out["released_into_margin_wait"], 0)
    return out


REVERSAL_DEG = 120.0
PIVOT_DEG = 60.0
AD_ROW = ("ADOPT: successor adoptions (pure id re-mints / successors; fallback goals, final hop) / dissolution "
          "re-routes per arrival (the C-OPT-D trigger) / near-goal dissolution re-routes")
BK_ROW = ("TURNSTOP: brakes before a turn (pop / route start / new head; refused from the stop point / turn >= 90 deg at "
          "speed / start >= 120 deg) / released (slowed / 4 s bound / no velocity; longest, total s) / re-selections")
GB_ROW = ("GREF-b: banned nodes replaced (in the route / in the ranking; minted / reused; sole anchors / drone-goal joins) / "
          "re-selections not counted toward RESELECT_CAP (bound spent)")
RS_ROW = ("RSTART: route selections pivoting >= 60 / reversing >= 120 deg off the vehicle yaw / reversals on one-node "
          "ranked routes / starts moved by total cost")
BB_GATE_ROW = "no ban leaves a live cluster with zero anchors (V3: none retired ban-blocked, no ban-blocked spell > the bound)"
BB_LETTER_ROW = "no ban leaves a live cluster with zero anchors -- the pre-V3 letter ('ban-blocked' clusters)"
BB_WATCH_ROW = "ban-blocked spells: transient / by closure / over the bound / inference contradictions (V3 watch)"
DW_ROW = ("S3-8: dwells (at a selection) / complete, at the bound, dissolved, unseen, unfinished / re-mints ridden / pose "
          "held / viewpoint goals / approach out of view / retired out-of-view")
LG_ROW = ("S3-9: arrivals per region (most on one region, regions >= 2) / regions retired (region-visits; never arrived at) / "
          "region stalls / region stall backstops / stall regions retired (region-stalls)")
GP_ROW = ("C-OPT-C GRIDPATH: grid-path selections (by goal / from the route's end / by waypoints) / waypoint holds (leg, "
          "speed) and releases / waypoint brakes / waypoint bans / budget deferrals")
RL_ROW = "RESELECT: backstops by leave cause / refunds per lineage"
CB_ROW = ("CHAIN-BRIDGE: 5 m mints out of the flown path's attachment's sight -- bridged ([node, attachment, bridge nodes, "
          "tier]) / broken ([node, attachment]: the split stays); severed flown edges -- bridged ([a, b, bridge nodes, "
          "tier]) / unbridged ([a, b]: the edge stays severed)")
W1_ROW = "mode flips per minute without TRIVIAL-ARRIVAL episodes (W1)"
W1_LETTER_ROW = "mode flips per minute -- the pre-W1 letter"
W2_ROW = "pilot refusals after liftoff, un-throttled channel, PLAIN (W2)"
W2_LETTER_ROW = "pilot refusals after liftoff, un-throttled channel (R5) -- the pre-W2 letter"
W2_WATCH_ROW = "POST-HOLD refusals / longest refusal burst (W2 watch)"
W3_ROW = "banned GLOBAL vertices per flight, by class (W3 watch; the pre-W3 letter <= 1)"
HEADING_MIN_XY_M = 0.3
ARRIVAL_M = 1.0


def _quat_yaw(x: float, y: float, z: float, w: float) -> float:
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _heading_turn_deg(pos: Sequence[float], target: Sequence[float], yaw: float) -> Optional[float]:
    dx, dy = target[0] - pos[0], target[1] - pos[1]
    if math.hypot(dx, dy) < HEADING_MIN_XY_M:
        return None
    d = (math.atan2(dy, dx) - yaw) % (2.0 * math.pi)
    return math.degrees(2.0 * math.pi - d if d > math.pi else d)


def route_start_watch(view: LogView, t_from: Optional[float]) -> Dict:
    plans = view.analysis.plans
    brakes = brake_emission_lines(view)
    plan_lines = [p.line for p in plans]
    yaws: List[Tuple[int, float]] = []
    moved_at: List[Tuple[int, "re.Match[str]"]] = []
    sels: List[Tuple[int, "re.Match[str]"]] = []
    for n, t, ln in view.iter():
        m = SHIM_ODOM_QUAT_RE.search(ln)
        if m:
            yaws.append((n, _quat_yaw(*(float(m.group(k)) for k in (4, 5, 6, 7)))))
            continue
        if t_from is not None and t < t_from:
            continue
        m = RSTART_RE.search(ln)
        if m:
            moved_at.append((n, m))
            continue
        m = SELECT_HOPS_RE.search(ln)
        if m:
            sels.append((n, m))
    yaw_lines = [n for n, _ in yaws]
    moved_lines = [n for n, _ in moved_at]
    out_sel: List[Dict] = []
    for n, m in sels:
        k = bisect.bisect_left(plan_lines, n)
        if k >= len(plans):
            continue
        cur = plans[k]
        prev_plan = plan_lines[k - 1] if k > 0 else 0
        j = bisect.bisect_left(moved_lines, n) - 1
        by_cost = moved_at[j][1] if j >= 0 and moved_lines[j] > prev_plan else None
        ranked_hops = int(by_cost.group(9)) if by_cost else int(m.group(3))
        y = bisect.bisect_left(yaw_lines, cur.line) - 1
        yaw = yaws[y][1] if y >= 0 else None
        goal = tuple(float(m.group(i)) for i in (4, 5, 6))
        braked = cur.line in brakes
        turn = None if yaw is None or braked else _heading_turn_deg(cur.pos, cur.target, yaw)
        goal_turn = None if yaw is None else _heading_turn_deg(cur.pos, goal, yaw)
        out_sel.append({"line": n, "kind": "l2g" if m.group(1).startswith("LOCAL") else "reroute", "hops": int(m.group(3)),
                        "braked": braked,
                        "ranked_hops": ranked_hops, "turn_deg": None if turn is None else round(turn, 1),
                        "goal_turn_deg": None if goal_turn is None else round(goal_turn, 1),
                        "at_goal": math.dist(cur.pos, goal) < ARRIVAL_M,
                        "first_emission_m": round(math.dist(cur.pos[:2], cur.target[:2]), 2)})
    flown = [x for x in out_sel if x["turn_deg"] is not None and not x["at_goal"]]
    rev = [x for x in flown if x["turn_deg"] >= REVERSAL_DEG]
    moved = [{"node": int(mm.group(1)), "from_node": int(mm.group(5)), "saved_m": round(float(mm.group(6)) - float(mm.group(2)), 2),
              "turns_saved_deg": round(float(mm.group(8)) - float(mm.group(4)), 1)} for _, mm in moved_at]
    return {
        "selections": len(out_sel),
        "braked": sum(1 for x in out_sel if x["braked"]),
        "no_bearing_or_yaw": sum(1 for x in out_sel if x["turn_deg"] is None and not x["braked"]),
        "at_goal": sum(1 for x in out_sel if x["turn_deg"] is not None and x["at_goal"]),
        "pivots": sum(1 for x in flown if x["turn_deg"] >= PIVOT_DEG),
        "reversals": len(rev),
        "reversals_one_node_ranking": sum(1 for x in rev if x["ranked_hops"] == 1),
        "reversals_goal_behind": sum(1 for x in rev if x["goal_turn_deg"] is not None and x["goal_turn_deg"] >= REVERSAL_DEG),
        "reversal_lines": [(x["line"], x["kind"], x["ranked_hops"], x["turn_deg"], x["goal_turn_deg"]) for x in rev],
        "starts_by_cost": len(moved),
        "starts_by_cost_saved_m_median": round(statistics.median(x["saved_m"] for x in moved), 2) if moved else None,
        "starts_by_cost_turns_saved_deg_median": round(statistics.median(x["turns_saved_deg"] for x in moved), 1) if moved else None,
    }


LAPSE_DRAIN_S = 1.0


def margin_watch(view: LogView, t_from: Optional[float], comms: Sequence[Commitment]) -> Dict:
    rx = _PROGRAM_TOKEN_RE
    lines = [(n, t, ln) for n, t, ln in view.iter() if t_from is None or t >= t_from]
    prefs: List[Dict] = []
    waits = {"started": 0, "ended": 0, "lapsed_by_time": 0, "lapsed_by_stall": 0,
             "hold_into_wait_fresh": 0, "hold_into_wait_resumed": 0, "wait_into_hold": 0}
    lapses: List[Dict] = []
    starts = fallbacks = 0
    for n, t, ln in lines:
        m = MARGIN_PREF_RE.search(ln)
        if m:
            prefs.append({"line": n, "t": t, "target": (float(m.group(1)), float(m.group(2)), float(m.group(3))),
                          "gain": int(m.group(4)), "best_gain": int(m.group(8))})
            continue
        if rx["global_margin_wait"].search(ln):
            waits["started"] += 1
            continue
        if WAIT_ENDED_RE.search(ln):
            waits["ended"] += 1
            continue
        m = WAIT_LAPSED_RE.search(ln)
        if m:
            waits["lapsed_by_stall" if m.group(4) else "lapsed_by_time"] += 1
            lapses.append({"line": n, "t": t, "node": int(m.group(1)), "by_stall": bool(m.group(4)),
                           "next": (float(m.group(5)), float(m.group(6)), float(m.group(7)))})
            continue
        m = HOLD_INTO_WAIT_RE.search(ln)
        if m:
            waits["hold_into_wait_resumed" if "resumes" in m.group(3) else "hold_into_wait_fresh"] += 1
            continue
        if HOLD_KEEPS_WAIT_RE.search(ln):
            waits["wait_into_hold"] += 1
            continue
        if rx["route_start_margin_preferred"].search(ln):
            starts += 1
        elif rx["approach_margin_fallback"].search(ln):
            fallbacks += 1
    releases = [(n, m.group(1), (float(m.group(2)), float(m.group(3)), float(m.group(4))))
                for n, _, ln in lines for m in [COMMIT_RELEASE_TARGET_RE.search(ln)] if m]
    refusals = [(t, (float(m.group(1)), float(m.group(2)), float(m.group(3))))
                for _, t, ln in lines for m in [REFUSAL_PUB_RE.search(ln)] if m]
    by_reason: Dict[str, int] = {}
    dwells: List[float] = []
    refused = plan_agrees = 0
    ratios: List[float] = []
    for p in prefs:
        if p["best_gain"] > 0:
            ratios.append(p["gain"] / p["best_gain"])
        c = next((c for c in comms if c.line > p["line"] and _same(c.target, p["target"])), None)
        if c is None:
            continue
        plan_agrees += int(c.gain == p["best_gain"])
        if c.dwell_s is not None:
            dwells.append(c.dwell_s)
        rel = next((r for r in releases if r[0] > c.line and _same(r[2], p["target"])), None)
        if rel is not None:
            by_reason[rel[1]] = by_reason.get(rel[1], 0) + 1
        t_end = c.t_release if c.t_release is not None else math.inf
        refused += int(any(c.t_commit <= rt <= t_end + LAPSE_DRAIN_S and _same(e, p["target"]) for rt, e in refusals))
    plans = view.analysis.plans
    invals = [(e.t, tuple(e.data["enu"])) for e in view.analysis.invalidations]
    hit_lapses: List[Dict] = []
    for lp in lapses:
        after = [p for p in plans if p.line > lp["line"]]
        if not after or after[0].mode != "Global":
            continue
        tup = after[0].target
        t_end = next((p.t for p in after if not _same(p.target, tup)), math.inf)
        n_ref = sum(1 for rt, e in refusals if lp["t"] <= rt <= t_end + LAPSE_DRAIN_S and _same(e, tup))
        n_inv = sum(1 for it, e in invals if lp["t"] <= it <= t_end + LAPSE_DRAIN_S and _same(e, tup))
        if n_ref or n_inv:
            hit_lapses.append({"line": lp["line"], "node": lp["node"], "vertex": list(tup), "refusals": n_ref,
                               "invalidations": n_inv, "by_stall": lp["by_stall"]})
    return {
        "f4_preference_commits": len(prefs),
        "f4_gain_ratio_median": round(statistics.median(ratios), 3) if ratios else None,
        "f4_plan_gain_is_r_best": plan_agrees,
        "f4_dwell_median_s": round(statistics.median(dwells), 3) if dwells else None,
        "f4_releases_by_reason": dict(sorted(by_reason.items())),
        "f4_refused": refused,
        "waits": waits,
        "lapse_vertices_refused": len(hit_lapses),
        "lapse_vertex_hits": hit_lapses,
        "route_starts_preferred": starts,
        "approach_margin_fallbacks": fallbacks,
    }


def global_stall_watch(view: LogView, t_from: Optional[float]) -> Dict:
    out: Dict = {"stalls": 0, "clusters": [], "max_per_cluster": 0, "on_held_node": 0,
                 "segments_demoted": 0, "segments_re_preferred": 0,
                 "stalls_on_a_remint": 0, "max_per_pocket": 0, "pockets_repeated": []}
    per: Dict[int, int] = {}
    repreferred = _PROGRAM_TOKEN_RE["graph_segment_repreferred"]
    pocket_of: Dict[int, int] = {}
    members: List[List[int]] = []
    goal_of: Dict[int, Tuple[float, float, float]] = {}
    pocket_stalls: Dict[int, int] = {}

    def pocket(cid: int, goal: Optional[Tuple[float, float, float]] = None, into: Optional[int] = None) -> int:
        p = pocket_of.get(cid, into)
        if p is None and goal is not None:
            near = [(math.dist(g, goal), q) for q, g in goal_of.items() if math.dist(g, goal) <= SUCCESSOR_M + 1e-9]
            p = min(near)[1] if near else None
        if p is None:
            p = len(members)
            members.append([])
        if cid not in members[p]:
            members[p].append(cid)
        pocket_of[cid] = p
        if goal is not None:
            goal_of[p] = goal
        return p

    for _, t, ln in view.iter():
        m = SELECT_HOPS_RE.search(ln)
        if m:
            pocket(int(m.group(2)), (float(m.group(4)), float(m.group(5)), float(m.group(6))))
            continue
        m = SUCCESSOR_ADOPTED_RE.search(ln)
        if m:
            pocket(int(m.group(2)), (float(m.group(10)), float(m.group(11)), float(m.group(12))), into=pocket(int(m.group(1))))
            continue
        counted = t_from is None or t >= t_from
        if repreferred.search(ln):
            out["segments_re_preferred"] += int(counted)
            continue
        m = STALL_RE.search(ln)
        if not m:
            continue
        cid = int(m.group(1))
        p = pocket(cid)
        sm = STALL_SUCCESSORS_RE.search(ln)
        for succ in ([] if sm is None else sm.group(1).split(", ")):
            pocket(int(succ), into=p)
        if not counted:
            continue
        out["stalls"] += 1
        out["stalls_on_a_remint"] += int(sm is not None)
        per[cid] = per.get(cid, 0) + 1
        pocket_stalls[p] = pocket_stalls.get(p, 0) + 1
        if STALL_HELD_RE.search(ln):
            out["on_held_node"] += 1
            if STALL_DEMOTED_RE.search(ln):
                out["segments_demoted"] += 1
    out["clusters"] = sorted(per)
    out["max_per_cluster"] = max(per.values(), default=0)
    out["max_per_pocket"] = max(pocket_stalls.values(), default=0)
    out["pockets_repeated"] = [{"clusters": members[p], "stalls": n,
                                "goal": None if p not in goal_of else [round(v, 2) for v in goal_of[p]]}
                               for p, n in sorted(pocket_stalls.items(), key=lambda kv: (-kv[1], kv[0])) if n > 1]
    return out


def ranking_ledger(view: LogView, t_from: Optional[float]) -> Tuple[List[Tuple[int, float, bool]], List[Tuple[set, int, float]]]:
    rankings: List[Tuple[int, float, bool]] = []
    stalls: List[Tuple[set, int, float]] = []
    unaccounted = False
    for n, t, ln in view.iter():
        if (t_from is not None and t < t_from) or "[AETHER]" not in ln:
            continue
        if _PROGRAM_TOKEN_RE["route_start_unflyable"].search(ln):
            unaccounted = True
            continue
        m = STALL_RE.search(ln)
        if m:
            s = STALL_SUCCESSORS_RE.search(ln)
            ids = {int(m.group(1))} | ({int(x) for x in s.group(1).split(", ")} if s else set())
            stalls.append((ids, n, t + float(m.group(2))))
            continue
        if any(rx.search(ln) for rx in RANKING_OUTCOME_RES):
            rankings.append((n, t, not unaccounted))
            unaccounted = False
    return rankings, stalls


def counted_rankings(cluster: int, after_line: int, rankings: Sequence[Tuple[int, float, bool]],
                     stalls: Sequence[Tuple[set, int, float]]) -> Iterator[Tuple[int, float]]:
    for n, t, accounted in rankings:
        if n <= after_line or not accounted:
            continue
        if any(cluster in ids and n > at and t <= until + V3_CLOCK_MARGIN_S for ids, at, until in stalls):
            continue
        yield n, t


def _retire_rule_end(sp: Dict, rankings: Sequence[Tuple[int, float, bool]],
                     stalls: Sequence[Tuple[set, int, float]]) -> Optional[Tuple[float, int]]:
    bound, ranks, margin = sp["bound_s"], sp["ranks"], V3_CLOCK_MARGIN_S
    if sp["closure"] == "open":
        upto_n, upto_t = math.inf, sp["end"]
    else:
        upto_n, upto_t = next((n for n, _, _ in rankings if n >= sp["close_line"]), math.inf), math.inf
    kth: Optional[float] = None
    last: Optional[float] = None
    for count, (n, t) in enumerate(counted_rankings(sp["cluster"], sp["line"], rankings, stalls), start=1):
        if n > upto_n or t > upto_t:
            break
        age = t - sp["start"]
        if count == ranks:
            kth = age
        if kth is not None and age >= bound + margin:
            return (last, n) if kth < bound - margin and last is not None else None
        last = t
    return None


def ban_blocked_spells(view: LogView, t_from: Optional[float], t_end: Optional[float] = None) -> Dict:
    spells: List[Dict] = []
    open_: Dict[int, Dict] = {}
    last: Dict[int, Dict] = {}
    final_nodes: set = set()
    final_tuples: List[Tuple[float, float, float]] = []
    contradictions: List[Dict] = []
    last_t: Optional[float] = None
    cycle = 0

    def rel(t: Optional[float]) -> Optional[float]:
        return None if t is None else round(t - (t_from if t_from is not None else 0.0), 2)

    def close(sp: Dict, t: float, n: int, kind: str) -> None:
        sp.update(end=t, close_line=n, closure=kind, close_cycle=cycle)
        open_.pop(sp["cluster"], None)

    def prove(c: int, t: float, n: int, kind: str) -> None:
        if c in open_:
            close(open_[c], t, n, kind)
        elif c in last and last[c]["closure"] == "bridged" and last[c]["close_cycle"] == cycle:
            close(last[c], t, n, kind)

    def keep_out(sp: Dict) -> bool:
        a = sp["approach"]
        return a is None or any(math.dist(a, b) <= V3_BRIDGE_KEEPOUT_M for b in final_tuples)

    for n, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        last_t = t
        if "[AETHER]" not in ln:
            continue
        if LL.PLAN_RE.search(ln):
            cycle += 1
            continue
        m = BAN_REGISTERED_KIND_RE.search(ln)
        if m:
            final_tuples.append((float(m.group(1)), float(m.group(2)), float(m.group(3))))
            if m.group(5) is not None:
                final_nodes.add(int(m.group(5)))
            continue
        m = BAN_BLOCKED_RE.search(ln)
        if m:
            c = int(m.group(1))
            if c in open_:
                close(open_[c], t, n, "reopened")
            b = BAN_BLOCKED_BOUND_RE.search(ln)
            a = BAN_BLOCKED_AT_RE.search(ln)
            sp = {"cluster": c, "line": n, "start": t, "end": None, "close_line": None, "closure": None,
                  "approach": (float(a.group(1)), float(a.group(2)), float(a.group(3))) if a else None,
                  "bound_s": float(b.group(2)) if b else BAN_BLOCKED_RETIRE_S,
                  "ranks": int(b.group(1)) if b else BAN_BLOCKED_RETIRE_RANKS, "bridged_nodes": set()}
            spells.append(sp)
            open_[c] = last[c] = sp
            continue
        m = RING_BLOCKED_RE.search(ln)
        if m:
            prove(int(m.group(1)), t, n, "ring")
            continue
        m = LEDGER_RETIRED_RE.search(ln)
        if m:
            prove(int(m.group(5)), t, n, "retired-other")
            continue
        m = LEDGER_STALL_RETIRED_RE.search(ln)
        if m:
            for c in m.group(5).split(", "):
                prove(int(c), t, n, "retired-other")
            continue
        m = RETIRED_RE.search(ln)
        if m:
            c = int(m.group(6))
            if m.group(1) != "ban-blocked":
                prove(c, t, n, "retired-other")
            elif c in open_:
                close(open_[c], t, n, "retired")
            elif c in last and last[c]["closure"] == "bridged":
                sp = last[c]
                contradictions.append({"cluster": c, "bridged_rel": rel(sp["end"]), "retired_rel": rel(t)})
                sp.update(end=t, close_line=n, closure="retired")
            else:
                sp = {"cluster": c, "line": None, "start": None, "end": t, "close_line": n, "closure": "retired",
                      "close_cycle": cycle, "approach": None, "bound_s": BAN_BLOCKED_RETIRE_S,
                      "ranks": BAN_BLOCKED_RETIRE_RANKS, "bridged_nodes": set()}
                spells.append(sp)
                last[c] = sp
            continue
        m = REPLACED_RE.search(ln)
        if m:
            if m.group(9) == "the ranking":
                for sp in list(open_.values()):
                    sp["bridged_nodes"].add(int(m.group(1)))
                    if final_nodes and final_nodes <= sp["bridged_nodes"] and not keep_out(sp):
                        close(sp, t, n, "bridged")
            continue
        if LL.DONE_ENTRY_RE.search(ln):
            for c in sorted(open_):
                close(open_[c], t, n, "done")
            continue
        m = SELECT_L2G_RE.search(ln) or SELECT_REROUTE_RE.search(ln)
        if m:
            prove(int(m.group(1)), t, n, "scored")
        for m in (SUCCESSOR_ADOPTED_RE.search(ln), DISSOLVED_CAUSE_RE.search(ln)):
            if m:
                prove(int(m.group(1)), t, n, "dead")
    end = t_end if t_end is not None else last_t
    for sp in list(open_.values()):
        close(sp, end if end is not None else sp["start"], 0, "open")
    rankings, stalls = ranking_ledger(view, t_from)
    for sp in spells:
        sp["read_closure"] = sp["read_length_s"] = None
        if sp["start"] is None or sp["closure"] == "retired" or round(max(sp["end"] - sp["start"], 0.0), 2) <= sp["bound_s"]:
            continue
        hit = _retire_rule_end(sp, rankings, stalls)
        if hit is not None:
            sp.update(read_closure=sp["closure"], read_length_s=round(sp["end"] - sp["start"], 2), end=hit[0],
                      close_line=hit[1], closure="retire-rule")
    for sp in spells:
        sp["start_rel"], sp["end_rel"] = rel(sp["start"]), rel(sp["end"])
        sp["length_s"] = None if sp["start"] is None else round(max(sp["end"] - sp["start"], 0.0), 2)
        sp["over"] = sp["closure"] == "retired" or (sp["closure"] != "retire-rule" and sp["length_s"] > sp["bound_s"])
        sp["close_line"] = sp["close_line"] or None
        del sp["bridged_nodes"], sp["close_cycle"]
    return {"spells": spells, "contradictions": contradictions,
            "bound_s": next((sp["bound_s"] for sp in spells if sp["line"] is not None), BAN_BLOCKED_RETIRE_S)}


def global_ban_watch(view: LogView, t_from: Optional[float], retired: Sequence[Dict], t_end: Optional[float] = None) -> Dict:
    rx = _PROGRAM_TOKEN_RE
    out: Dict = {"banned_tuples": 0, "suppressed": 0, "passed_through": 0, "repeat_noops": 0,
                 "ban_blocked_clusters": [], "ring_blocked_clusters": [], "retired_ban_blocked": []}
    banned: List[Tuple[float, float, float]] = []
    blocked: List[int] = []
    ringed: List[int] = []
    for _, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        if rx["emission_banned"].search(ln):
            e = _enu(ln)
            if e is not None and not any(_same(e, b) for b in banned):
                banned.append(e)
        elif rx["emission_suppressed"].search(ln):
            out["suppressed"] += 1
        elif rx["banned_node_passed"].search(ln):
            out["passed_through"] += 1
        elif rx["refusal_repeat_noop"].search(ln):
            out["repeat_noops"] += 1
        else:
            m = BAN_BLOCKED_RE.search(ln)
            if m and int(m.group(1)) not in blocked:
                blocked.append(int(m.group(1)))
            m = RING_BLOCKED_RE.search(ln)
            if m and int(m.group(1)) not in ringed:
                ringed.append(int(m.group(1)))
    out["banned_tuples"] = len(banned)
    out["ban_blocked_clusters"] = sorted(blocked)
    out["ring_blocked_clusters"] = sorted(ringed)
    out["retired_ban_blocked"] = [r["cluster"] for r in retired if r["reason"] == "ban-blocked"]
    sp = ban_blocked_spells(view, t_from, t_end)
    out["ban_blocked_bound_s"] = sp["bound_s"]
    out["spells"] = [[s["cluster"], s["start_rel"], s["length_s"], s["closure"]] for s in sp["spells"]]
    out["spells_over_bound"] = [[s["cluster"], s["start_rel"], s["length_s"], s["closure"]] for s in sp["spells"] if s["over"]]
    out["spells_transient"] = sum(1 for s in sp["spells"] if not s["over"] and s["closure"] != "open")
    by: Dict[str, int] = {}
    for s in sp["spells"]:
        by[s["closure"]] = by.get(s["closure"], 0) + 1
    out["spells_by_closure"] = by
    out["spell_contradictions"] = sp["contradictions"]
    out["spells_retire_rule"] = [[s["cluster"], s["start_rel"], s["read_closure"], s["read_length_s"]] for s in sp["spells"]
                                 if s["closure"] == "retire-rule"]
    return out


def replacement_watch(view: LogView, t_from: Optional[float]) -> Dict:
    out: Dict = {"replaced": 0, "in_route": 0, "in_ranking": 0, "minted": 0, "reused": 0, "r_only": 0,
                 "sole_anchor": 0, "joined": 0,
                 "banned_nodes": [], "replacement_nodes": [], "replacements_later_banned": [],
                 "reselections_uncounted": 0, "uncounted_clusters": [],
                 "reselections_exemption_spent": 0, "spent_clusters": []}
    banned: List[int] = []
    reps: List[int] = []
    later: List[int] = []
    uncounted: List[int] = []
    spent: List[int] = []
    for _, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        m = REPLACED_RE.search(ln)
        if m:
            out["replaced"] += 1
            out["in_route" if m.group(9) == "the route" else "in_ranking"] += 1
            out[m.group(6)] += 1
            out["r_only"] += int(m.group(7) == "R only")
            out["sole_anchor"] += int(m.group(9) == "the ranking" and m.group(11) == "the goal")
            out["joined"] += int(m.group(12) is not None)
            b, w = int(m.group(1)), int(m.group(2))
            if b not in banned:
                banned.append(b)
            if w not in reps:
                reps.append(w)
            continue
        m = BAN_REGISTERED_KIND_RE.search(ln)
        if m and m.group(5) is not None and int(m.group(5)) in reps and int(m.group(5)) not in later:
            later.append(int(m.group(5)))
            continue
        m = RESELECT_UNCOUNTED_RE.search(ln)
        if m:
            out["reselections_uncounted"] += 1
            if int(m.group(1)) not in uncounted:
                uncounted.append(int(m.group(1)))
            continue
        m = RESELECT_SPENT_RE.search(ln)
        if m:
            out["reselections_exemption_spent"] += 1
            if int(m.group(1)) not in spent:
                spent.append(int(m.group(1)))
    out["banned_nodes"] = sorted(banned)
    out["replacement_nodes"] = sorted(reps)
    out["replacements_later_banned"] = sorted(later)
    out["uncounted_clusters"] = sorted(uncounted)
    out["spent_clusters"] = sorted(spent)
    return out


def brake_watch(view: LogView, t_from: Optional[float]) -> Dict:
    out: Dict = {"brakes": 0, "by_source": {"pop": 0, "route_start": 0, "new_head": 0},
                 "by_reason": {"refused": 0, "turn": 0, "reversal": 0},
                 "max_speed_mps": None, "released": {"slowed": 0, "bound": 0, "no_velocity": 0}, "unreleased": 0,
                 "longest_s": None, "total_s": 0.0, "reselections": {"route": 0, "unroutable": 0, "done": 0},
                 "reselect_uncounted": 0, "reselect_counted": 0, "brake_targets_banned": 0, "backstops_after_brake": 0,
                 "brake_lines": [], "brake_targets_ringed": 0, "stop_model": None, "warn": []}
    live = False
    releasing = False
    counted_clusters: set = set()
    for n, t, ln in view.iter():
        m = TURNSTOP_BANNER_RE.search(ln)
        if m:
            out["stop_model"] = {"latency_s": float(m.group("lag")), "trail_s": float(m.group("trail")),
                                 "max_accel_mps2": float(m.group("a")), "turn_deg": float(m.group("deg")),
                                 "turn_mps": float(m.group("mps"))}
            continue
        if t_from is not None and t < t_from:
            continue
        m = BRAKE_RE.search(ln)
        if m:
            out["brakes"] += 1
            out["brake_lines"].append(n)
            out["by_source"][m.group("src").replace(" ", "_")] += 1
            out["by_reason"]["refused" if m.group("cx") is not None else ("turn" if m.group("turn") else "reversal")] += 1
            out["max_speed_mps"] = max(out["max_speed_mps"] or 0.0, float(m.group("v")))
            live = True
            continue
        m = BRAKE_RELEASED_RE.search(ln)
        if m:
            why = "slowed" if m.group("slowed") is not None else ("bound" if m.group("bound") is not None else "no_velocity")
            out["released"][why] += 1
            secs = float(m.group("secs"))
            out["longest_s"] = round(max(out["longest_s"] or 0.0, secs), 2)
            out["total_s"] = round(out["total_s"] + secs, 2)
            live = False
            releasing = True
            continue
        m = BRAKE_RESELECT_RE.search(ln)
        if m:
            if m.group(2) == "not counted":
                out["reselect_uncounted"] += 1
            else:
                out["reselect_counted"] += 1
                counted_clusters.add(int(m.group(1)))
            continue
        m = BACKSTOP_CLUSTER_RE.search(ln)
        if m:
            if releasing or int(m.group(1)) in counted_clusters:
                out["backstops_after_brake"] += 1
            continue
        m = ROUTE_CAUSE_RE.search(ln) or REROUTE_END_CAUSE_RE.search(ln)
        if m and any(i["key"] == "brake" for i in parse_route_causes(m.group(m.lastindex))):
            outcome = "route" if ROUTE_CAUSE_RE.search(ln) else ("unroutable" if m.group(1).startswith("WARN") else "done")
            out["reselections"][outcome] += 1
            releasing = False
            continue
        m = BAN_REGISTERED_KIND_RE.search(ln)
        if m and m.group(4) == "brake target":
            out["brake_targets_banned"] += 1
            continue
        if BRAKE_TARGET_RINGED_RE.search(ln):
            out["brake_targets_ringed"] += 1
    out["unreleased"] = int(live)
    for key, hit in (("released at the 4 s bound", out["released"]["bound"]),
                     ("released with no velocity reading", out["released"]["no_velocity"]),
                     ("brake re-selection counted toward RESELECT_CAP", out["reselect_counted"]),
                     ("brake target banned", out["brake_targets_banned"]),
                     ("brake target ringed", out["brake_targets_ringed"]),
                     ("backstop after a brake re-selection", out["backstops_after_brake"])):
        if hit:
            out["warn"].append(f"{key} x{hit}")
    return out


def adoption_watch(view: LogView, t_from: Optional[float]) -> Dict:
    out: Dict = {"adoptions": 0, "pure_id_remints": 0, "successors": 0, "fallback_goals": 0, "final_hop": 0,
                 "max_approach_move_m": None, "max_centroid_move_m": None, "max_carried_count": None,
                 "dissolution_reroutes": 0, "near_goal_dissolution_reroutes": 0, "arrivals": 0,
                 "dissolution_reroutes_per_arrival": None, "adoption_lines": []}
    goal: Optional[Tuple[float, float, float]] = None
    goal_at: Dict[int, Optional[Tuple[float, float, float]]] = {}
    for n, t, ln in view.iter():
        m = SELECT_HOPS_RE.search(ln)
        if m:
            goal_at[n] = goal
            goal = (float(m.group(4)), float(m.group(5)), float(m.group(6)))
            continue
        m = SUCCESSOR_ADOPTED_RE.search(ln)
        if m:
            goal = (float(m.group(10)), float(m.group(11)), float(m.group(12)))
            if t_from is not None and t < t_from:
                continue
            out["adoptions"] += 1
            out["pure_id_remints" if m.group(3) == "pure id re-mint" else "successors"] += 1
            out["fallback_goals"] += int(m.group(13) is not None)
            out["final_hop"] += int(m.group(9) == "0")
            da, dc, cnt = float(m.group(7)), float(m.group(8)), int(m.group(14))
            out["max_approach_move_m"] = da if out["max_approach_move_m"] is None else max(out["max_approach_move_m"], da)
            out["max_centroid_move_m"] = dc if out["max_centroid_move_m"] is None else max(out["max_centroid_move_m"], dc)
            out["max_carried_count"] = cnt if out["max_carried_count"] is None else max(out["max_carried_count"], cnt)
            out["adoption_lines"].append(n)
            continue
        if LL.ARRIVED_RE.search(ln) and (t_from is None or t >= t_from):
            out["arrivals"] += 1
    for r in invalidation_causes(view):
        if "dissolved" not in r["causes"] or (t_from is not None and r["t"] < t_from):
            continue
        out["dissolution_reroutes"] += 1
        m = SELECT_HOPS_RE.search(view.lines[r["line"] - 1]) if r["outcome"] == "route" else None
        before = goal_at.get(r["line"])
        if m and before is not None:
            new = (float(m.group(4)), float(m.group(5)), float(m.group(6)))
            out["near_goal_dissolution_reroutes"] += int(math.dist(before, new) <= SUCCESSOR_M)
    if out["arrivals"]:
        out["dissolution_reroutes_per_arrival"] = round(out["dissolution_reroutes"] / out["arrivals"], 2)
    return out


DWELL_START_RE = re.compile(r"\[AETHER\] GLOBAL: arrived at cluster (\d+)( at its selection \S+ the goal lies ([\d.]+) m away)?"
                            r".*dwelling [\d.]+ s at the goal \(")
DWELL_CONT_RE = re.compile(r"\[AETHER\] GLOBAL: dwell continues on cluster (\d+) after ([\d.]+) s \S+ cluster (\d+) re-minted")
DWELL_END_RE = re.compile(r"\[AETHER\] GLOBAL: dwell at cluster (\d+) (complete|ended|unseen) after ([\d.]+) s \((\d+) cycles"
                          r"(?:, ([\d.]+) s facing the cluster)?\)( at its bound \S+ faced the cluster ([\d.]+) s)?")
DWELL_POSE_RE = re.compile(r"\[AETHER\] GLOBAL: dwell holds the pose \(")
VIEWPOINT_RE = re.compile(r"\[AETHER\] GLOBAL: cluster (\d+) approach and fallbacks shell-blocked(?: or out of view)? \S+ routing to the viewpoint \("
                          + _NUM + ", " + _NUM + ", " + _NUM + r"\), ([\d.]+) m from the centroid and ([\d.]+) m from the "
                          r"approach, seeing (\d+) of (\d+) sampled members")


GRIDPATH_RE = re.compile(r"\[AETHER\] GLOBAL: final approach by grid path to cluster (\d+) \S+ no straight hop clears the corridor "
                         r"rule; (its approach|a shell-clear fallback|a viewpoint) reached from (node \d+ at \([^)]*\)|the route's end) "
                         r"via (.+) \((" + _F + r") m, (\d+) waypoints?, (R\+1 clear|clear at the pilot's rule R)\)")
VIA_HOLD_RE = re.compile(r"\[AETHER\] GLOBAL: holding final-approach waypoint \(" + _NUM + ", " + _NUM + ", " + _NUM
                         + r"\) \S+ (?:the drone's leg to .* is corridor-blocked at cell|(?P<speed>the hand-over to .* waits for the "
                         r"drone to slow \(v=(?P<v>" + _F + r") m/s))")
VIA_RELEASED_RE = re.compile(r"\[AETHER\] GLOBAL: hold on final-approach waypoint \([^)]*\) released ")
GRID_DEFERRED_RE = re.compile(r"\[AETHER\] GLOBAL: grid-path budget spent \S+ (\d+) clusters? deferred \(([\d, ]+)\)")
VIA_BAN_CAUSE_RE = re.compile(r"; cause: .*?\b(?:ban|ring) on final-approach waypoint (\d+)")


def gridpath_watch(view: LogView, t_from: Optional[float]) -> Dict:
    out: Dict = {"selections": 0, "by_goal": {"approach": 0, "fallback": 0, "viewpoint": 0}, "from_route_end": 0,
                 "by_waypoints": {}, "r_tier": 0, "longest_m": None, "holds": {"leg": 0, "speed": 0},
                 "max_hold_speed_mps": None, "released": 0, "waypoint_brakes": 0, "waypoint_bans": 0,
                 "budget_deferrals": 0, "max_deferred": 0, "gridpath_lines": [], "warn": []}
    goal_key = {"its approach": "approach", "a shell-clear fallback": "fallback", "a viewpoint": "viewpoint"}
    for n, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        m = GRIDPATH_RE.search(ln)
        if m:
            out["selections"] += 1
            out["by_goal"][goal_key[m.group(2)]] += 1
            out["from_route_end"] += int(m.group(3) == "the route's end")
            k = m.group(6)
            out["by_waypoints"][k] = out["by_waypoints"].get(k, 0) + 1
            out["r_tier"] += int(m.group(7) != "R+1 clear")
            out["longest_m"] = round(max(out["longest_m"] or 0.0, float(m.group(5))), 2)
            out["gridpath_lines"].append(n)
            continue
        m = VIA_HOLD_RE.search(ln)
        if m:
            if m.group("speed") is not None:
                out["holds"]["speed"] += 1
                out["max_hold_speed_mps"] = max(out["max_hold_speed_mps"] or 0.0, float(m.group("v")))
            else:
                out["holds"]["leg"] += 1
            continue
        if VIA_RELEASED_RE.search(ln):
            out["released"] += 1
            continue
        m = BRAKE_RE.search(ln)
        if m:
            out["waypoint_brakes"] += int(m.group("head").startswith("waypoint"))
            continue
        m = GRID_DEFERRED_RE.search(ln)
        if m:
            out["budget_deferrals"] += 1
            out["max_deferred"] = max(out["max_deferred"], int(m.group(1)))
            continue
        if ROUTE_CAUSE_RE.search(ln) and VIA_BAN_CAUSE_RE.search(ln):
            out["waypoint_bans"] += 1
    for key, hit in (("brake on a final-approach waypoint", out["waypoint_brakes"]),
                     ("re-route on a banned final-approach waypoint", out["waypoint_bans"])):
        if hit:
            out["warn"].append(f"{key} x{hit}")
    return out


def dwell_watch(view: LogView, t_from: Optional[float]) -> Dict:
    out: Dict = {"dwells": 0, "at_selection": 0, "completed": 0, "at_bound": 0, "dissolved": 0, "unseen": 0, "unfinished": 0,
                 "remints_ridden": 0, "pose_held": 0, "longest_s": None, "total_s": 0.0, "min_facing_s": None,
                 "bound_facing_s": [], "max_dwells_one_cluster": 0, "viewpoint_goals": 0, "viewpoint_min_seen": None,
                 "approach_out_of_view": 0, "retired_out_of_view": [], "dwell_lines": [], "warn": []}
    live = False
    per_cluster: Dict[int, int] = {}
    for n, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        m = DWELL_START_RE.search(ln)
        if m:
            out["dwells"] += 1
            out["at_selection"] += int(m.group(2) is not None)
            c = int(m.group(1))
            per_cluster[c] = per_cluster.get(c, 0) + 1
            out["dwell_lines"].append(n)
            live = True
            continue
        if DWELL_CONT_RE.search(ln):
            out["remints_ridden"] += 1
            continue
        m = DWELL_END_RE.search(ln)
        if m:
            live = False
            secs = float(m.group(3))
            out["longest_s"] = round(max(out["longest_s"] or 0.0, secs), 2)
            out["total_s"] = round(out["total_s"] + secs, 2)
            if m.group(2) == "ended":
                out["dissolved"] += 1
            elif m.group(2) == "unseen":
                out["unseen"] += 1
            elif m.group(6) is not None:
                out["at_bound"] += 1
                out["bound_facing_s"].append(float(m.group(7)))
            else:
                out["completed"] += 1
                if m.group(5) is not None:
                    f = float(m.group(5))
                    out["min_facing_s"] = f if out["min_facing_s"] is None else min(out["min_facing_s"], f)
            continue
        if DWELL_POSE_RE.search(ln):
            out["pose_held"] += 1
            continue
        if _PROGRAM_TOKEN_RE["approach_out_of_view"].search(ln):
            out["approach_out_of_view"] += 1
            continue
        m = RETIRED_RE.search(ln)
        if m:
            if m.group(1) == RETIRE_OUT_OF_VIEW:
                out["retired_out_of_view"].append(int(m.group(6)))
            continue
        m = VIEWPOINT_RE.search(ln)
        if m:
            out["viewpoint_goals"] += 1
            seen, sampled = int(m.group(7)), int(m.group(8))
            low = out["viewpoint_min_seen"]
            if sampled and (low is None or seen * low[1] < low[0] * sampled):
                out["viewpoint_min_seen"] = [seen, sampled]
    out["unfinished"] = int(live)
    out["max_dwells_one_cluster"] = max(per_cluster.values(), default=0)
    for key, hit in (("dwell completed at its bound (never faced the cluster 2.0 s)", out["at_bound"]),
                     ("dwell held the pose (the goal's leg refused, or the goal banned)", out["pose_held"]),
                     ("dwell UNSEEN at its bound (never the yaw and a member in view): no visit, one region stall",
                      out["unseen"]),
                     ("cluster retired out-of-view (no goal sees half of it)", len(out["retired_out_of_view"])),
                     ("dwell unfinished at the log's end", out["unfinished"])):
        if hit:
            out["warn"].append(f"{key} x{hit}")
    return out


def ledger_watch(view: LogView, t_from: Optional[float]) -> Dict:
    out: Dict = {"arrivals": 0, "regions": [], "max_arrivals_one_region": 0, "regions_two_plus": 0, "retired": [],
                 "retired_never_arrived": [], "stalls": 0, "max_stalls_one_region": 0, "stall_backstops": [],
                 "stall_retired": [], "warn": []}
    regions: List[Dict] = []
    arrived: set = set()
    for n, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        m = LEDGER_ARRIVAL_RE.search(ln)
        if m:
            at = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
            v, cid = int(m.group(4)), int(m.group(6))
            out["arrivals"] += 1
            arrived.add(cid)
            near = [(math.dist(r["anchor"], at), k) for k, r in enumerate(regions)
                    if math.dist(r["anchor"], at) <= LEDGER_MATCH_M + 1e-9]
            if near:
                r = regions[min(near)[1]]
            else:
                r = {"anchor": at, "arrivals": 0, "clusters": []}
                regions.append(r)
            r["anchor"], r["arrivals"] = at, max(r["arrivals"], v)
            if cid not in r["clusters"]:
                r["clusters"].append(cid)
            continue
        m = LEDGER_RETIRED_RE.search(ln)
        if m:
            w = LEDGER_RETIRED_FROM_RE.search(ln)
            out["retired"].append({"line": n, "anchor": [float(m.group(k)) for k in (2, 3, 4)],
                                   "arrivals": int(m.group(1)), "cluster": int(m.group(5)),
                                   "arrived_at": int(w.group(1)) if w else int(m.group(5))})
            continue
        m = LEDGER_STALL_RETIRED_RE.search(ln)
        if m:
            out["stall_retired"].append({"line": n, "anchor": [float(m.group(k)) for k in (2, 3, 4)],
                                         "ranks": int(m.group(1)), "stalls": int(m.group(6)),
                                         "clusters": [int(c) for c in m.group(5).split(", ")]})
            continue
        m = LEDGER_STALL_RE.search(ln)
        if m:
            out["stalls"] += 1
            out["max_stalls_one_region"] = max(out["max_stalls_one_region"], int(m.group(4)))
            continue
        m = LEDGER_BACKSTOP_RE.search(ln)
        if m:
            out["stall_backstops"].append({"line": n, "anchor": [float(m.group(k)) for k in (1, 2, 3)],
                                           "stalls": int(m.group(4)),
                                           "clusters": [int(c) for c in m.group(5).split(", ")]})
    out["regions"] = [{"anchor": [round(v, 2) for v in r["anchor"]], "arrivals": r["arrivals"], "clusters": r["clusters"]}
                      for r in regions]
    out["max_arrivals_one_region"] = max((r["arrivals"] for r in regions), default=0)
    out["regions_two_plus"] = sum(1 for r in regions if r["arrivals"] >= 2)
    out["retired_never_arrived"] = [r["cluster"] for r in out["retired"] if r["cluster"] not in arrived]
    if out["retired"]:
        out["warn"].append(f"region retired after {LEDGER_REGION_CAP} arrivals x{len(out['retired'])}")
    if out["retired_never_arrived"]:
        out["warn"].append(f"region retirement of a cluster never arrived at x{len(out['retired_never_arrived'])}")
    if out["stall_backstops"]:
        out["warn"].append(f"region stall-capped (lifetime skip) x{len(out['stall_backstops'])}")
    if out["stall_retired"]:
        out["warn"].append(f"stall region retired x{len(out['stall_retired'])}")
    return out


LEAVE_REFUND_RE = re.compile(r"\[AETHER\] GLOBAL: leave of cluster (\d+) refunded \S+ a re-selection forced only by (a brake before a turn|"
                             r"bans / rings) (?:selected cluster (\d+)|read Unroutable); its last counted selection toward "
                             r"RESELECT_CAP is refunded \((\d+) of \d+ selections since its last arrival; (\d+) of \d+ uncounted\)")
RESELECT_EXEMPT_RE = re.compile(r"\[AETHER\] GLOBAL: (?:brake |final-approach )?re-selection of cluster (\d+) not counted toward "
                                r"RESELECT_CAP .*?\((\d+) of \d+ selections since its last arrival")
DWELL_CARRIED_RE = re.compile(r"re-selection count (\d+) of \d+ carried")
ADOPT_CARRY_RE = re.compile(r"\[AETHER\] GLOBAL: successor adopted: cluster (\d+) \S+ cluster (\d+) .*re-selection count (\d+) of \d+ "
                            r"carried")
ARRIVED_SWITCH_RE = re.compile(r"\[AETHER\] GLOBAL: arrived at cluster (\d+) \S+ switching to LOCAL")
RS_CLASSES = ("brake", "ring/ban", "segment", "dissolution", "stall", "unseen", "dwell-dissolved", "visit", "gain-exit",
              "self-counted", "other", "open")


def leave_class(causes: Sequence[Dict]) -> str:
    keys = {c["key"] for c in causes}
    if keys == {"brake"}:
        return "brake"
    if keys and keys <= {"ban", "ring"}:
        return "ring/ban"
    for key, cls in (("blocked", "segment"), ("dissolved", "dissolution"), ("stall", "stall")):
        if key in keys:
            return cls
    return "other"


def reselect_watch(view: LogView, t_from: Optional[float]) -> Dict:
    out: Dict = {"backstops": [], "by_leave_cause": {}, "refunds": 0, "refunds_by_cause": {"brake": 0, "ring/ban": 0},
                 "refunds_per_lineage": [], "count_mismatches": [], "warn": []}
    hist: Dict[int, List[Dict]] = {}
    counts: Dict[int, int] = {}
    root: Dict[int, int] = {}
    members: Dict[int, List[int]] = {}
    refunds: Dict[int, int] = {}
    pending: set = set()
    route: Optional[Tuple[int, Optional[Dict]]] = None

    def lineage(c: int) -> int:
        if c not in root:
            root[c] = c
            members[c] = [c]
        return root[c]

    def close(cls: str, line: int) -> None:
        nonlocal route
        if route is not None and route[1] is not None and route[1]["end"] is None:
            route[1]["end"], route[1]["end_line"] = cls, line
        route = None

    def check(line: int, c: int, read: int, printed: int) -> None:
        if read != printed:
            out["count_mismatches"].append([line, c, read, printed])

    def carry(a: int, b: int, n: int, line: int) -> None:
        nonlocal route
        ra, rb = lineage(a), lineage(b)
        if ra != rb:
            for c in members.pop(rb):
                root[c] = ra
                members[ra].append(c)
        if counts.get(a, 0) >= counts.get(b, 0):
            hist[b] = hist.pop(a, [])
        else:
            hist.pop(a, None)
        counts[b] = max(counts.pop(a, 0), counts.get(b, 0))
        check(line, b, counts[b], n)
        if route is not None and route[0] == a:
            route = (b, route[1])

    for n, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        if LL.PLAN_RE.search(ln):
            pending.clear()
            continue
        m = RESELECT_EXEMPT_RE.search(ln)
        if m:
            c = int(m.group(1))
            pending.add(c)
            check(n, c, counts.get(c, 0), int(m.group(2)))
            continue
        m = LEAVE_REFUND_RE.search(ln)
        if m:
            c = int(m.group(1))
            cause = "brake" if m.group(2).startswith("a brake") else "ring/ban"
            out["refunds"] += 1
            out["refunds_by_cause"][cause] += 1
            r = lineage(c)
            refunds[r] = refunds.get(r, 0) + 1
            if hist.get(c):
                hist[c].pop()["refund_line"] = n
            counts[c] = max(counts.get(c, 0) - 1, 0)
            check(n, c, counts[c], int(m.group(4)))
            continue
        m = SELECT_L2G_RE.search(ln) or SELECT_REROUTE_RE.search(ln)
        if m:
            c = int(m.group(1))
            lineage(c)
            counted = c not in pending
            pending.discard(c)
            cm = ROUTE_CAUSE_RE.search(ln)
            if route is not None and route[0] != c:
                close(leave_class(parse_route_causes(cm.group(1))) if cm else "other", n)
            elif route is not None and counted:
                close("self-counted", n)
            if counted:
                att = {"line": n, "cluster": c, "end": None, "end_line": None}
                hist.setdefault(c, []).append(att)
                counts[c] = counts.get(c, 0) + 1
                route = (c, att)
            elif route is None:
                route = (c, None)
            continue
        m = REROUTE_END_CAUSE_RE.search(ln)
        if m:
            close(leave_class(parse_route_causes(m.group(2))), n)
            continue
        m = BACKSTOP_CLUSTER_RE.search(ln)
        if m:
            c = int(m.group(1))
            check(n, c, counts.get(c, 0) + 1, int(re.search(r"re-selected (\d+)x", ln).group(1)))
            r = lineage(c)
            out["backstops"].append({"cluster": c, "line": n, "lineage": list(members[r]),
                                     "attempts": [{"line": a["line"], "cluster": a["cluster"], "end": a["end"] or "open",
                                                   "end_line": a["end_line"]} for a in hist.get(c, [])]})
            hist[c], counts[c] = [], 0
            continue
        m = ADOPT_CARRY_RE.search(ln)
        if m:
            carry(int(m.group(1)), int(m.group(2)), int(m.group(3)), n)
            continue
        m = DWELL_CONT_RE.search(ln)
        if m:
            k = DWELL_CARRIED_RE.search(ln)
            carry(int(m.group(3)), int(m.group(1)), int(k.group(1)) if k else 0, n)
            continue
        m = DWELL_END_RE.search(ln)
        if m:
            c = int(m.group(1))
            visit = m.group(2) == "complete" and "visit recorded (" in ln
            close("visit" if visit else ("unseen" if m.group(2) == "unseen" else "dwell-dissolved"), n)
            if visit:
                hist[c], counts[c] = [], 0
            continue
        m = ARRIVED_SWITCH_RE.search(ln)
        if m:
            c = int(m.group(1))
            close("visit", n)
            hist[c], counts[c] = [], 0
            continue
        m = GAIN_EXIT_RE.search(ln)
        if m:
            close("gain-exit", n)
            if m.group(1).isdigit():
                hist[int(m.group(1))], counts[int(m.group(1))] = [], 0
            continue
    by: Dict[str, int] = {}
    for b in out["backstops"]:
        for a in b["attempts"]:
            by[a["end"]] = by.get(a["end"], 0) + 1
    out["by_leave_cause"] = {k: by[k] for k in RS_CLASSES if k in by}
    out["refunds_per_lineage"] = [{"lineage": list(members[r]), "refunds": k} for r, k in sorted(refunds.items(), key=lambda kv: -kv[1])]
    for key, hit in (("RESELECT_CAP backstop", len(out["backstops"])), ("reader count mismatch", len(out["count_mismatches"]))):
        if hit:
            out["warn"].append(f"{key} x{hit}")
    return out


def local_stall_watch(view: LogView, t_from: Optional[float]) -> Dict:
    plans_by_line = {p.line: p for p in view.analysis.plans}
    releases: Dict[str, int] = {}
    abandons = with_token = lapsed = 0
    max_pause: Optional[float] = None
    episodes = cycles = 0
    in_cap = False
    for n, t, ln in view.iter():
        p = plans_by_line.get(n)
        if p is not None:
            if p.mode != "Local":
                in_cap = False
            continue
        if t_from is not None and t < t_from:
            continue
        if LOCAL_STALL_CAP_RE.search(ln):
            cycles += 1
            if not in_cap:
                episodes += 1
                in_cap = True
            continue
        m = RELEASE_RE.search(ln)
        if not m:
            continue
        releases[m.group(1)] = releases.get(m.group(1), 0) + 1
        s = LOCAL_STALLED_RE.search(ln)
        if s is None:
            continue
        abandons += 1
        if s.group(3) is not None:
            with_token += 1
            pause = float(s.group(3))
            max_pause = pause if max_pause is None else max(max_pause, pause)
            lapsed += int(s.group(5) is not None)
    return {"releases_by_reason": dict(sorted(releases.items())), "stall_abandons": abandons,
            "with_pivot_token": with_token, "pivot_cap_lapsed": lapsed, "max_pivot_pause_s": max_pause,
            "capped_episodes": episodes, "capped_cycles": cycles}


HOVER_TOL_M = 0.01


def uncommitted_local_churn(view: LogView, t_from: Optional[float], t_to: Optional[float], g_min: int = G_MIN) -> Dict:
    plans = [p for p in view.analysis.plans if (t_from is None or p.t >= t_from) and (t_to is None or p.t <= t_to)]

    def reading(sel) -> Dict:
        cycles = hovers = changes = 0
        secs = 0.0
        for a, b in zip(plans, plans[1:]):
            if a.mode != "Local" or b.mode != "Local" or not sel(b):
                continue
            cycles += 1
            secs += b.t - a.t
            if math.dist(b.target, b.pos) <= HOVER_TOL_M:
                hovers += 1
            elif not _same(b.target, a.target):
                changes += 1
        minutes = secs / 60.0
        return {"cycles": cycles, "hovers": hovers, "changes": changes, "minutes": round(minutes, 3),
                "changes_per_min": round(changes / minutes, 2) if minutes > 0 else None}

    def uncommitted(b) -> bool:
        m = COMMIT_RE.search(view.lines[b.line - 1])
        return m is not None and m.group(1) == "none"

    out = reading(uncommitted)
    out["uncommitted_cycles"] = out.pop("cycles")
    out["below_gmin"] = dict(reading(lambda b: b.gain is not None and b.gain < g_min), g_min=g_min)
    return out


def stamp_skew_windows(view: LogView, t_from: Optional[float], t_to: Optional[float]) -> Dict:
    rows: List[Dict] = []
    prev_t: Optional[float] = None
    for _, t, ln in view.iter():
        m = LL.STAMP_SKEW_VALUES_RE.search(ln)
        if not m:
            continue
        start = prev_t
        prev_t = t
        if (t_from is not None and t < t_from) or (t_to is not None and start is not None and start > t_to):
            continue
        num = (lambda v: None if v == "n/a" else float(v))
        rows.append({"t_end_rel": None if t_from is None else round(t - t_from, 1), "fallback": int(m.group(3)),
                     "total": int(m.group(4)), "p50_ms": num(m.group(1)), "p95_ms": num(m.group(2))})
    return {"windows": rows, "with_fallback": sum(1 for r in rows if r["fallback"] > 0),
            "max_fallback_fraction": max((r["fallback"] / r["total"] for r in rows if r["total"]), default=None)}


EPISODE_ENDS = ("gain", "arrived", "unroutable", "done", "open")
ARM_CAUSES = ("stall-abandon cap", "ring", "low gain")


def global_episodes(view: LogView) -> List[Dict]:
    eps: List[Dict] = []
    cur: Optional[Dict] = None
    stall_cap_in_local = False
    rings: List[Tuple[float, float]] = []
    last_global_pos: Optional[Tuple[float, float, float]] = None
    plans_by_line = {p.line: p for p in view.analysis.plans}

    def close(end: str, n: int, t: float, cluster: Optional[int] = None) -> None:
        nonlocal cur, stall_cap_in_local
        if cur is not None:
            cur.update({"end": end, "end_line": n, "end_t": t, "exit_cluster": cluster})
            eps.append(cur)
        cur = None
        stall_cap_in_local = False

    for n, t, ln in view.iter():
        p = plans_by_line.get(n)
        if p is not None:
            if cur is not None and p.mode == "Global":
                if cur["arm_pos"] is None:
                    cur["arm_pos"] = list(p.pos)
                if last_global_pos is not None:
                    cur["global_m"] += math.dist(last_global_pos, p.pos)
                last_global_pos = p.pos
            continue
        m = SELECT_L2G_RE.search(ln)
        if m:
            if cur is not None:
                close("open", n, t)
            cause = "low gain"
            if stall_cap_in_local:
                cause = "stall-abandon cap"
            elif any(0.0 <= t - tr < ttl for tr, ttl in rings):
                cause = "ring"
            cur = {"arm_line": n, "arm_t": t, "arm_pos": None, "cause": cause, "clusters": [int(m.group(1))], "global_m": 0.0}
            last_global_pos = None
            continue
        if cur is not None:
            m = SELECT_REROUTE_RE.search(ln)
            if m:
                cur["clusters"].append(int(m.group(1)))
                continue
            m = SUCCESSOR_ADOPTED_RE.search(ln)
            if m:
                cur["clusters"].append(int(m.group(2)))
                continue
            m = GAIN_EXIT_RE.search(ln)
            if m:
                close("gain", n, t, None if m.group(1) == "none" else int(m.group(1)))
                continue
            m = LL.ARRIVED_RE.search(ln)
            if m:
                close("arrived", n, t, int(m.group(1)))
                continue
            if LL.GLOBAL_REROUTE_UNROUTABLE_RE.search(ln):
                close("unroutable", n, t)
                continue
            m = LL.DONE_ENTRY_RE.search(ln)
            if m and m.group(1) == "GLOBAL":
                close("done", n, t)
                continue
        if LL.WAKE_RE.search(ln) or LL.DONE_ENTRY_RE.search(ln):
            stall_cap_in_local = False
            continue
        if LOCAL_STALL_CAP_RE.search(ln):
            stall_cap_in_local = True
            continue
        m = RING_RELEASE_RE.search(ln)
        if m:
            rings.append((t, float(m.group(2))))
    if cur is not None:
        n_last = len(view.lines)
        cur.update({"end": "open", "end_line": n_last, "end_t": None, "exit_cluster": None})
        eps.append(cur)
    for e in eps:
        e["global_m"] = round(e["global_m"], 2)
    return eps


def gain_exit_watch(episodes: Sequence[Dict], t_from: Optional[float]) -> Dict:
    eps = [e for e in episodes if t_from is None or e["arm_t"] >= t_from]
    gx = [e for e in eps if e["end"] == "gain"]
    per: Dict[int, int] = {}
    for e in gx:
        if e["exit_cluster"] is not None:
            per[e["exit_cluster"]] = per.get(e["exit_cluster"], 0) + 1
    by_cause = {c: sum(1 for e in gx if e["cause"] == c) for c in ARM_CAUSES}
    return {
        "gain_exits": len(gx),
        "by_arming_cause": {c: v for c, v in by_cause.items() if v},
        "global_m": [e["global_m"] for e in gx],
        "per_cluster": {str(k): v for k, v in sorted(per.items())},
        "max_per_cluster": max(per.values(), default=0),
        "clusters_3plus": sorted(k for k, v in per.items() if v >= 3),
        "episodes": len(eps),
        "episodes_by_end": {k: v for k, v in ((k, sum(1 for e in eps if e["end"] == k)) for k in EPISODE_ENDS) if v},
        "episodes_by_cause": {k: v for k, v in ((k, sum(1 for e in eps if e["cause"] == k)) for k in ARM_CAUSES) if v},
    }


def mode_flip_causes(view: LogView, episodes: Sequence[Dict], t_from: Optional[float], t_to: Optional[float]) -> Dict:
    def inside(t: float) -> bool:
        return (t_from is None or t >= t_from) and (t_to is None or t <= t_to)

    out: Dict[str, int] = {}

    def add(k: str) -> None:
        out[k] = out.get(k, 0) + 1

    for e in episodes:
        if inside(e["arm_t"]):
            add("local->global (" + e["cause"] + ")")
    stall_in_cycle = False
    for n, t, ln in view.iter():
        if LL.PLAN_RE.search(ln):
            stall_in_cycle = False
            continue
        if STALL_RE.search(ln):
            stall_in_cycle = True
            continue
        if not inside(t):
            continue
        if GAIN_EXIT_RE.search(ln):
            add("global->local (gain recovered)")
        elif LL.ARRIVED_RE.search(ln):
            add("global->local (arrived)")
        elif LL.GLOBAL_REROUTE_UNROUTABLE_RE.search(ln):
            add("global->local (unroutable after a stall)" if stall_in_cycle else "global->local (unroutable)")
        elif LL.WAKE_RE.search(ln):
            add("done->local (wake)")
        else:
            m = LL.DONE_ENTRY_RE.search(ln)
            if m:
                add(m.group(1).lower() + "->done")
    return dict(sorted(out.items()))


TRIVIAL_ARRIVAL_S = 2.0
POST_HOLD_S = 1.5


def mode_flips_without_trivial(plans: Sequence[LL.Plan], episodes: Sequence[Dict], t_from: float, t_to: float,
                               air_minutes: float, trivial_s: float = TRIVIAL_ARRIVAL_S) -> Dict:
    air = [p for p in plans if t_from <= p.t <= t_to]
    flips = [(b.line, a.mode, b.mode) for a, b in zip(air, air[1:]) if a.mode != b.mode]
    trivial = [e for e in episodes if e["end"] == "arrived" and e.get("end_t") is not None
               and t_from <= e["arm_t"] <= t_to and e["end_t"] - e["arm_t"] <= trivial_s]
    drop: set = set()
    for e in trivial:
        arm = next((f for f in flips if f[0] > e["arm_line"] and f[2] == "Global"), None)
        end = next((f for f in flips if f[0] > e["end_line"] and f[1] == "Global"), None)
        drop.update(f[0] for f in (arm, end) if f is not None)
    kept = len(flips) - len(drop)
    return {"flips": kept, "letter_flips": len(flips), "trivial_episodes": len(trivial), "removed": len(drop),
            "airborne_min": round(air_minutes, 3), "per_min": round(kept / air_minutes, 3) if air_minutes > 0 else None}


def refusal_split(view: LogView, t_from: Optional[float], window_s: float = POST_HOLD_S) -> Dict:
    holds: List[float] = []
    refs: List[Tuple[float, bool]] = []
    for _, t, ln in view.iter():
        if LL.INVAL_RE.search(ln):
            holds.append(t)
            continue
        m = REFUSAL_PUB_RE.search(ln)
        if not m or m.group(4) not in REFUSAL_GATE_CAUSES or (t_from is not None and t < t_from):
            continue
        post = any(0.0 <= t - h <= window_s for h in holds) or any(0.0 < t - q <= window_s for q, _ in refs)
        refs.append((t, post))
    bursts: List[int] = []
    for i, (t, _) in enumerate(refs):
        if i and t - refs[i - 1][0] <= window_s:
            bursts[-1] += 1
        else:
            bursts.append(1)
    return {"count": len(refs), "plain": sum(1 for _, p in refs if not p), "post_hold": sum(1 for _, p in refs if p),
            "bursts": len(bursts), "longest_burst": max(bursts, default=0)}


def banned_vertex_classes(view: LogView, t_from: Optional[float], ban: Dict, pivot_deg: float = PIVOT_DEG) -> List[Dict]:
    plans = view.analysis.plans
    plan_lines = [p.line for p in plans]
    regs = {r["line"]: r for r in ban_registrations(view, None)}
    yaws: List[Tuple[int, float]] = []
    released: List[int] = []
    for n, _, ln in view.iter():
        m = SHIM_ODOM_QUAT_RE.search(ln)
        if m:
            yaws.append((n, _quat_yaw(*(float(m.group(k)) for k in (4, 5, 6, 7)))))
        elif BRAKE_RELEASED_RE.search(ln):
            released.append(n)
    yaw_lines = [n for n, _ in yaws]

    def yaw_before(line: int) -> Optional[float]:
        k = bisect.bisect_left(yaw_lines, line) - 1
        return yaws[k][1] if k >= 0 else None

    out: List[Dict] = []
    for e in ban.get("events", []):
        if e["kind"] != "vertex":
            continue
        tup = e["tuple"]
        k = bisect.bisect_left(plan_lines, e["line"]) - 1
        while k >= 0 and not _same(plans[k].target, tup):
            k -= 1
        first = k
        while first > 0 and _same(plans[first - 1].target, tup):
            first -= 1
        reg = regs.get(e.get("registration_line"))
        row: Dict = {"node": None if reg is None else reg["node"],
                     "t": round(e["t"] - t_from, 2) if t_from is not None else round(e["t"], 2),
                     "class": "other", "turn_deg": None, "first_emission_line": None}
        if first >= 0:
            fp = plans[first]
            row["first_emission_line"] = fp.line
            prev = plans[first - 1].line if first > 0 else 0
            yaw = yaw_before(fp.line)
            turn = None if yaw is None else _heading_turn_deg(fp.pos, tup, yaw)
            row["turn_deg"] = None if turn is None else round(turn, 1)
            if any(prev < r < fp.line for r in released):
                row["class"] = "post-brake start"
            elif turn is not None and turn >= pivot_deg:
                row["class"] = "pivot-reveal"
        out.append(row)
    return out


def window_at_line(recenter_lines: Sequence[int], origins: Sequence[Tuple[int, int, int]], line: int) -> Tuple[int, int, int]:
    k = bisect.bisect_left(list(recenter_lines), line)
    return tuple(origins[min(k, len(origins) - 1)])  # type: ignore[return-value]


def window_relation(p: Sequence[float], origin: Sequence[int], res: float = RES, dims: Tuple[int, int, int] = WINDOW_DIMS,
                    edge_m: float = 1.0) -> str:
    cell = [math.floor(p[k] / res) for k in range(3)]
    rel = [cell[k] - origin[k] for k in range(3)]
    if not all(0 <= rel[k] < dims[k] for k in range(3)):
        return "beyond"
    margin = int(round(edge_m / res))
    if any(rel[k] < margin or rel[k] >= dims[k] - margin for k in range(2)):
        return "edge"
    return "inside"


def memory_routing_watch(view: LogView, t_from: Optional[float], recenter_lines: Sequence[int], origins: Sequence[Tuple[int, int, int]],
                         room_of=None) -> Dict:
    out: Dict = {"selections": 0, "goal_beyond_window": 0, "goal_near_window_edge": 0,
                 "retired_beyond_window": {}, "retired_near_window_edge": {}, "flown_severed_out_of_view": 0, "backstops": 0}
    rooms: Dict[str, Dict[str, int]] = {}

    def room_add(p: Sequence[float], key: str) -> None:
        if room_of is None:
            return
        tally = rooms.setdefault(room_of(p), {})
        tally[key] = tally.get(key, 0) + 1

    for n, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        if GRAPH_SEVER_OUT_OF_VIEW_RE.search(ln):
            out["flown_severed_out_of_view"] += 1
            continue
        if LL.BACKSTOP_RE.search(ln):
            out["backstops"] += 1
            continue
        m = APPROACH_RE.search(ln)
        if m and (SELECT_L2G_RE.search(ln) or SELECT_REROUTE_RE.search(ln)):
            p = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
            out["selections"] += 1
            rel = window_relation(p, window_at_line(recenter_lines, origins, n))
            if rel == "beyond":
                out["goal_beyond_window"] += 1
                room_add(p, "goal_beyond_window")
            elif rel == "edge":
                out["goal_near_window_edge"] += 1
                room_add(p, "goal_near_window_edge")
            continue
        m = RETIRED_RE.search(ln)
        if m:
            p = (float(m.group(3)), float(m.group(4)), float(m.group(5)))
            rel = window_relation(p, window_at_line(recenter_lines, origins, n))
            if rel in ("beyond", "edge"):
                key = "retired_beyond_window" if rel == "beyond" else "retired_near_window_edge"
                out[key][m.group(1)] = out[key].get(m.group(1), 0) + 1
                room_add(p, key)
    out["by_room"] = rooms if room_of is not None else None
    return out


def corridor_r_cells(view: LogView) -> int:
    for _, _, ln in view.iter():
        m = CORRIDOR_BANNER_RE.search(ln)
        if m:
            return int(m.group(1))
    return DEFAULT_CORRIDOR_R_CELLS


def recenter_centres(view: LogView) -> List[Tuple[int, float, Tuple[float, float, float]]]:
    out = []
    for n, t, ln in view.iter():
        m = RECENTER_ON_RE.search(ln)
        if m:
            out.append((n, t, (float(m.group(1)), float(m.group(2)), float(m.group(3)))))
    return out


def recenter_step(ov: Sequence[int], c: Sequence[float], res: float = RES, dims: Tuple[int, int, int] = WINDOW_DIMS) -> Tuple[int, int, int]:
    shift = [int(round(((c[i] - dims[i] * res / 2.0) - ov[i] * res) / res)) for i in range(3)]
    return (ov[0] + shift[0], ov[1] + shift[1], ov[2] + shift[2])


def window_origin_voxels(centres: Iterable[Tuple[float, float, float]], res: float = RES, dims: Tuple[int, int, int] = WINDOW_DIMS,
                         init_origin_m: Tuple[float, float, float] = WINDOW_INIT_ORIGIN_M) -> List[Tuple[int, int, int]]:
    ov: Tuple[int, int, int] = tuple(int(round(init_origin_m[i] / res)) for i in range(3))  # type: ignore[assignment]
    out = [ov]
    for c in centres:
        ov = recenter_step(ov, c, res, dims)
        out.append(ov)
    return out


def origin_voxel_of(xyz: np.ndarray, guess: Sequence[int], res: float = RES, dims: Tuple[int, int, int] = WINDOW_DIMS,
                    span: int = 2) -> Tuple[int, int, int]:
    xyz = np.asarray(xyz, dtype=np.float32).reshape(-1, 3)
    if len(xyz) == 0:
        raise ValueError("empty grid: no centres to recover an origin from")
    res32 = np.float32(res)
    out = []
    for a in range(3):
        vals = np.unique(xyz[:, a])
        hits = []
        for cand in range(int(guess[a]) - span, int(guess[a]) + span + 1):
            org = np.float32(np.float32(cand) * res32)
            ix = np.rint(vals.astype(np.float64) / res - 0.5).astype(np.int64) - cand
            if ix.min() < 0 or ix.max() >= dims[a]:
                continue
            rebuilt = (org + (ix.astype(np.float32) + np.float32(0.5)) * res32).astype(np.float32)
            if np.array_equal(rebuilt, vals):
                hits.append(cand)
        if len(hits) != 1:
            raise ValueError(f"axis {a}: origin candidates {hits} (guess {guess[a]})")
        out.append(hits[0])
    return (out[0], out[1], out[2])


def window_origins_from_bag(bag_dir: str, ns: str, recenters: Sequence[Tuple[int, float, Tuple[float, float, float]]],
                            res: float = RES, dims: Tuple[int, int, int] = WINDOW_DIMS, lookahead: int = 6) -> Tuple[List[Tuple[int, int, int]], Dict]:
    import bisect

    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    db = BagDB(bag_dir)
    topic = f"/{ns}/aether/viz/voxel_grid"
    stamps = db.stamps(topic)
    if not stamps:
        raise FileNotFoundError(f"no {topic} frames in {bag_dir}")
    secs = [n * 1e-9 for n in stamps]

    def xyz_at(k: int) -> np.ndarray:
        xyz, _ = decode_grid_points(deserialize_message(db.data_at(topic, stamps[k]), PointCloud2))
        return xyz

    replay = window_origin_voxels([c for _, _, c in recenters], res, dims)
    prev = None
    for k in range(min(lookahead, len(stamps))):
        try:
            prev = origin_voxel_of(xyz_at(k), replay[0], res, dims)
            break
        except ValueError:
            continue
    unresolved = 0
    if prev is None:
        prev = replay[0]
        unresolved += 1
    origins = [prev]
    differs: List[Dict] = []
    for i, (ln, t, c) in enumerate(recenters):
        guess = recenter_step(prev, c, res, dims)
        got = None
        k0 = bisect.bisect_right(secs, t)
        for k in range(k0, min(k0 + lookahead, len(stamps))):
            try:
                xyz = xyz_at(k)
            except ValueError:
                continue
            ov = None
            for g in (guess, prev):
                try:
                    ov = origin_voxel_of(xyz, g, res, dims)
                    break
                except ValueError:
                    continue
            if ov is not None and ov != prev:
                got = ov
                break
        if got is None:
            if guess != prev:
                unresolved += 1
            got = guess
        if got != replay[i + 1]:
            differs.append({"line": ln, "replay": list(replay[i + 1]), "bag": list(got)})
        origins.append(got)
        prev = got
    return origins, {"source": "bag (bit-exact)", "recenters": len(recenters), "unresolved": unresolved, "replay_differs": differs}


def never_in_window_mask(den_idx: np.ndarray, offset: Sequence[float], origins: Sequence[Tuple[int, int, int]],
                         res: float = RES, dims: Tuple[int, int, int] = WINDOW_DIMS) -> np.ndarray:
    centres = (den_idx.astype(np.float64) + 0.5) * res - np.asarray(offset, dtype=np.float64)[None, :]
    cells = np.floor(centres / res).astype(np.int64)
    inside = np.zeros(len(den_idx), dtype=bool)
    for ov in {tuple(o) for o in origins}:
        lo = np.asarray(ov, dtype=np.int64)
        hi = lo + np.asarray(dims, dtype=np.int64)
        inside |= np.all((cells >= lo[None, :]) & (cells < hi[None, :]), axis=1)
    return ~inside


def lattice_index_array(v: np.ndarray, res: float = RES) -> np.ndarray:
    return np.rint(v.astype(np.float64) / res - 0.5).astype(np.int64)


def world_cell_of_lattice(idx: int, off: float, res: float = RES) -> int:
    return math.floor(((idx + 0.5) * res + off + BIN_TIE_BREAK_M) / res)


class CoverageAccumulator:
    def __init__(self, den_world: np.ndarray, offset: Sequence[float], res: float = RES, pad: int = 2) -> None:
        self.res = res
        self.offset = tuple(float(o) for o in offset)
        den_world = np.asarray(den_world, dtype=np.int64).reshape(-1, 3)
        self.den_total = int(len(den_world))
        lo_w = den_world.min(axis=0) - pad
        hi_w = den_world.max(axis=0) + pad
        axes = []
        for a in range(3):
            m_lo = int(math.floor((lo_w[a] * res - self.offset[a]) / res)) - 2
            m_hi = int(math.floor(((hi_w[a] + 1) * res - self.offset[a]) / res)) + 2
            idx = np.arange(m_lo, m_hi + 1, dtype=np.int64)
            wcell = np.array([world_cell_of_lattice(int(i), self.offset[a], res) for i in idx], dtype=np.int64)
            if np.any(np.diff(wcell) == 0):
                raise ValueError("map->world binning is not injective on this axis (offset on a bin boundary)")
            axes.append((m_lo, idx, wcell))
        self.m_lo = np.array([ax[0] for ax in axes], dtype=np.int64)
        self.shape = tuple(len(ax[1]) for ax in axes)
        den_set = np.zeros(tuple(int(hi_w[a] - lo_w[a] + 1) for a in range(3)), dtype=bool)
        den_set[tuple((den_world - lo_w[None, :]).T)] = True
        wi, wj, wk = (axes[a][2] - lo_w[a] for a in range(3))
        ok_i, ok_j, ok_k = ((w >= 0) & (w < den_set.shape[a]) for a, w in enumerate((wi, wj, wk)))
        mask = np.zeros(self.shape, dtype=bool)
        sub = den_set[np.ix_(np.clip(wi, 0, den_set.shape[0] - 1), np.clip(wj, 0, den_set.shape[1] - 1), np.clip(wk, 0, den_set.shape[2] - 1))]
        sub &= ok_i[:, None, None] & ok_j[None, :, None] & ok_k[None, None, :]
        mask[:] = sub
        self.den_map = mask
        if int(mask.sum()) != self.den_total:
            raise ValueError(f"denominator pull-back lost cells ({int(mask.sum())} != {self.den_total})")
        self.state = np.zeros(self.shape, dtype=np.uint8)
        self.frames = 0

    def add_frame(self, xyz: np.ndarray, occupied: np.ndarray) -> None:
        idx = lattice_index_array(np.asarray(xyz).reshape(-1, 3), self.res) - self.m_lo[None, :]
        ok = np.all((idx >= 0) & (idx < np.asarray(self.shape)[None, :]), axis=1)
        st = np.where(np.asarray(occupied, dtype=bool), 2, 1).astype(np.uint8)
        self.state[tuple(idx[ok].T)] = st[ok]
        self.frames += 1

    def covered(self) -> int:
        return int(((self.state > 0) & self.den_map).sum())


def judge_denominator(seed: int, layout: str, res: float = RES) -> Tuple[np.ndarray, Tuple[float, float]]:
    _ensure_src_paths()
    from aether_scenario_gen.world_model import build_world_model
    from aether_scenario_gen.coverage_eval.bands import gain_band, resolve_band_source
    from aether_scenario_gen.coverage_eval.ground_truth import build_ground_truth

    model = build_world_model(seed=seed, layout=layout)
    band = resolve_band_source(None)
    truth = build_ground_truth(model, res, seed_point=(0.0, 0.0, band.takeoff_alt))
    lo, hi = gain_band(band.flight_min, band.flight_max, 0.0)
    den = np.array(sorted(c for c in truth.reachable if lo <= (c[2] + 0.5) * res <= hi), dtype=np.int64)
    return den, (lo, hi)


def _ensure_src_paths() -> None:
    ws = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for sub in ("src/aether_scenario_gen", "src/aether_pilot"):
        p = os.path.join(ws, sub)
        if p not in sys.path:
            sys.path.insert(0, p)


_RGB_OCC = 0x00FF0000
_RGB_FREE = 0x0000C800


def decode_grid_points(msg) -> Tuple[np.ndarray, np.ndarray]:
    n = msg.width * msg.height
    offs = {f.name: f.offset for f in msg.fields}
    buf = np.frombuffer(bytes(msg.data), dtype=np.uint8)[: n * msg.point_step].reshape(n, msg.point_step)
    xyz = np.stack([buf[:, offs[a]:offs[a] + 4].copy().view("<f4").ravel() for a in "xyz"], axis=1)
    rgb = buf[:, offs["rgb"]:offs["rgb"] + 4].copy().view("<u4").ravel()
    bad = (rgb != _RGB_OCC) & (rgb != _RGB_FREE)
    if bad.any():
        raise ValueError(f"voxel grid palette drift: {int(bad.sum())} point(s) not OCC/FREE")
    if not np.isfinite(xyz).all():
        raise ValueError("voxel grid carries non-finite coordinates")
    return xyz, rgb == _RGB_OCC


class BagDB:
    def __init__(self, bag_dir: str) -> None:
        dbs = sorted(f for f in os.listdir(bag_dir) if f.endswith(".db3"))
        if not dbs:
            raise FileNotFoundError(f"no .db3 in {bag_dir}")
        self.cons = [sqlite3.connect(f"file:{os.path.join(bag_dir, f)}?mode=ro", uri=True) for f in dbs]

    def _tid(self, con: sqlite3.Connection, topic: str) -> Optional[int]:
        return {name: i for i, name in con.execute("select id, name from topics").fetchall()}.get(topic)

    def stamps(self, topic: str) -> List[int]:
        out: List[int] = []
        for con in self.cons:
            tid = self._tid(con, topic)
            if tid is not None:
                out += [r[0] for r in con.execute("select timestamp from messages where topic_id = ? order by timestamp asc", (tid,))]
        return sorted(out)

    def data_at(self, topic: str, stamp_ns: int) -> bytes:
        for con in self.cons:
            tid = self._tid(con, topic)
            if tid is None:
                continue
            row = con.execute("select data from messages where topic_id = ? and timestamp = ?", (tid, stamp_ns)).fetchone()
            if row is not None:
                return row[0]
        raise KeyError(f"{topic} @ {stamp_ns}")

    def rows(self, topic: str, t_hi: Optional[float] = None, t_lo: Optional[float] = None) -> Iterator[Tuple[float, bytes]]:
        for con in self.cons:
            tid = {name: i for i, name in con.execute("select id, name from topics").fetchall()}.get(topic)
            if tid is None:
                continue
            sql = "select timestamp, data from messages where topic_id = ?"
            args: List = [tid]
            if t_lo is not None:
                sql += " and timestamp >= ?"
                args.append(int(t_lo * 1e9))
            if t_hi is not None:
                sql += " and timestamp <= ?"
                args.append(int(t_hi * 1e9))
            sql += " order by timestamp asc"
            for ts, raw in con.execute(sql, args):
                yield ts * 1e-9, raw


def route_strips_from_bag(bag_dir: str, ns: str) -> List[List[Tuple[float, float, float]]]:
    from rclpy.serialization import deserialize_message
    from visualization_msgs.msg import MarkerArray

    seen = set()
    out: List[List[Tuple[float, float, float]]] = []
    for _, raw in BagDB(bag_dir).rows(f"/{ns}/aether/viz/global_path"):
        for mk in deserialize_message(raw, MarkerArray).markers:
            if mk.action == 0 and mk.type == 4 and len(mk.points) >= 2:
                pts = tuple((round(p.x, 3), round(p.y, 3), round(p.z, 3)) for p in mk.points)
                if pts not in seen:
                    seen.add(pts)
                    out.append(list(pts))
    return out


def coverage_at_times(bag_dir: str, ns: str, den_world: np.ndarray, offset: Sequence[float], t0: float,
                      times_s: Sequence[float] = COVERAGE_TIMES_S) -> Dict[str, Dict]:
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    acc = CoverageAccumulator(den_world, offset)
    targets = sorted(times_s)
    out: Dict[str, Dict] = {}
    last_t = None
    ti = 0
    t_stop = t0 + targets[-1]
    for ts, raw in BagDB(bag_dir).rows(f"/{ns}/aether/viz/voxel_grid"):
        while ti < len(targets) and ts > t0 + targets[ti]:
            out[f"t+{int(targets[ti])}"] = _cov_row(acc, last_t, t0, targets[ti], ended=False)
            ti += 1
        if ts > t_stop:
            break
        xyz, occ = decode_grid_points(deserialize_message(raw, PointCloud2))
        acc.add_frame(xyz, occ)
        last_t = ts
    while ti < len(targets):
        out[f"t+{int(targets[ti])}"] = _cov_row(acc, last_t, t0, targets[ti], ended=True)
        ti += 1
    return out


def _cov_row(acc: CoverageAccumulator, last_t: Optional[float], t0: float, T: float, ended: bool) -> Dict:
    cov = acc.covered()
    return {"covered": cov, "denominator": acc.den_total, "pct": round(100.0 * cov / acc.den_total, 4) if acc.den_total else None,
            "frames": acc.frames, "last_frame_rel": None if last_t is None else round(last_t - t0, 2), "flight_ended_before": bool(ended)}


def read_lines(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return fh.read().splitlines()


def room_census(den_world: np.ndarray, never: np.ndarray, regions: W.Regions, res: float = RES) -> Dict[str, Dict]:
    x = (den_world[:, 0] + 0.5) * res
    y = (den_world[:, 1] + 0.5) * res
    rooms = regions.room_of_array(x, y, 0.0)
    out: Dict[str, Dict] = {}
    for r in ("HUB", "WEST", "NORTH", "EAST", "SOUTH", "SEAM"):
        m = rooms == r
        tot = int(m.sum())
        if tot == 0:
            continue
        nv = int((m & never).sum())
        out[r] = {"denominator": tot, "never_in_window": nv, "pct_of_room": round(100.0 * nv / tot, 2)}
    return out


def map_point_room(regions: W.Regions, offset: Sequence[float]):
    off = [float(o) for o in offset]

    def room_of(p: Sequence[float]) -> str:
        return regions.room_of(p[0] + off[0], p[1] + off[1])

    return room_of


def run_metrics(run_dir: str, use_bag: bool = True, ns: str = "drone_1") -> Dict:
    v = json.load(open(os.path.join(run_dir, "verdict.json")))
    t0 = float(v["t0"])
    lc = v.get("lifecycle", {})
    lift = lc.get("liftoff_t")
    end_t = float(v["end_t"])
    last_air = lc.get("last_airborne_t") or end_t
    view = LogView.from_lines(read_lines(os.path.join(run_dir, "launch.log")), ns=ns, path=os.path.join(run_dir, "launch.log"))
    a = view.analysis
    m: Dict = {"run": os.path.basename(os.path.normpath(run_dir)), "t0": t0, "liftoff_rel": None if lift is None else round(lift - t0, 2),
               "end_rel": round(end_t - t0, 2), "end_reason": v.get("end_reason", {}).get("reason"), "judge_version": v.get("judge_version")}
    m["tokens_after_liftoff"] = tokens_after(view, lift)
    blk = [e for e in a.blocks if lift is None or e.t >= lift]
    rej = sum(1 for n, t, ln in view.iter() if LL.REJECT_RE.search(ln) and (lift is None or t >= lift))
    m["path_blocked_after_liftoff"] = len(blk)
    m["target_rejected_after_liftoff"] = rej
    m["target_latched_after_liftoff"] = m["tokens_after_liftoff"]["target_latched"]
    m["longest_block_train"] = LL.longest_block_train(a)
    hits, pre = LL.trigger2_reaccepts(a, liftoff_t=lift)
    m["trigger2"] = {"hits": len(hits), "distinct_tuples": sorted({tuple(h["enu"]) for h in hits}), "preliftoff": len(pre)}
    comms = commitments(view)
    m["commit_dwell"] = dwell_summary(comms)
    plans = a.plans
    air_min = ((min(end_t, last_air) - lift) / 60.0) if lift is not None else 0.0
    m["mode_flips"] = mode_flips(plans, lift if lift is not None else t0, end_t, air_min)
    m["recenter_invalidations"] = invalidations_on_recenter_cycles(view)
    m["uncommitted_local_churn"] = uncommitted_local_churn(view, lift, end_t)
    m["stamp_skew_windows"] = stamp_skew_windows(view, lift, end_t)
    sels = route_selections(view)
    m["route_selections"] = len(sels)
    m.update(alternation_readings(view, sels))
    episodes = global_episodes(view)
    m["gain_exit_watch"] = gain_exit_watch(episodes, lift)
    m["mode_flip_causes"] = mode_flip_causes(view, episodes, lift if lift is not None else t0, end_t)
    m["mode_flips_w1"] = mode_flips_without_trivial(plans, episodes, lift if lift is not None else t0, end_t, air_min)
    r_cells = corridor_r_cells(view)
    m["refusals"] = refusal_accounting(view, lift, r_cells=r_cells)
    m["refusals_unthrottled"] = refusal_gate_reading(m["refusals"]["refusals_by_cause"])
    m["refusals_w2"] = refusal_split(view, lift)
    m["banned_vertex_classes"] = banned_vertex_classes(view, lift, m["refusals"]["ban"])
    m["retirements"] = retirements(view, lift)
    m["graph_watch"] = graph_watch(view, lift, m["retirements"])
    m["global_leg_watch"] = global_leg_watch(view, lift)
    m["margin_watch"] = margin_watch(view, lift, comms)
    m["route_start_watch"] = route_start_watch(view, lift)
    m["global_stall_watch"] = global_stall_watch(view, lift)
    m["global_ban_watch"] = global_ban_watch(view, lift, m["retirements"], t_end=end_t)
    m["replacement_watch"] = replacement_watch(view, lift)
    m["adoption_watch"] = adoption_watch(view, lift)
    m["brake_watch"] = brake_watch(view, lift)
    m["dwell_watch"] = dwell_watch(view, lift)
    m["ledger_watch"] = ledger_watch(view, lift)
    m["gridpath_watch"] = gridpath_watch(view, lift)
    m["reselect_watch"] = reselect_watch(view, lift)
    m["unobs_labels"] = unobs_labels(view)
    m["unobs_trail"] = unobs_trail(view, lift)
    m["skin_v_watch"] = skin_v_watch(view, lift)
    m["local_stall_watch"] = local_stall_watch(view, lift)
    arrivals = [e for e in a.transitions if e.kind == "arrived"]
    m["arrivals"] = len(arrivals)
    m["time_to_first_arrival_s"] = round(arrivals[0].t - lift, 2) if (arrivals and lift is not None) else None
    m["contacts"] = v.get("contacts", {}).get("contacts")
    q = v.get("quadrants") or {}
    m["rooms_entered"] = q.get("entered") if isinstance(q, dict) else None
    ct = (v.get("timing") or {}).get("cycle_time_ms") or {}
    m["cycle_time_p95_ms"] = ct.get("p95")
    cov = v.get("coverage") or {}
    m["coverage_final_pct"] = None if cov.get("pct") is None else round(float(cov["pct"]), 4)
    ca = v.get("criterion_a") or {}
    m["done"] = {"entries": ca.get("entries"), "last_retired": ca.get("last_entry_retired"), "passed": ca.get("passed")}
    truth_path = os.path.join(run_dir, "gz_truth.log")
    if os.path.exists(truth_path) and lift is not None:
        tracks = TR.parse_truth_file(truth_path)
        model = (v.get("inputs") or {}).get("model") or "x500_depth_1"
        tk = tracks.get(model) or next(iter(tracks.values()))
        sel = (tk.t >= lift) & (tk.t <= end_t)
        t, xy = tk.t[sel], tk.xyz[sel][:, :2]
        bins = displacement_bins(t, xy)
        m["net_displacement"] = {"bins_m": [round(b, 1) for b in bins], "mean_m_per_min": round(float(np.mean(bins)), 2) if bins else None,
                                 "by_phase": displacement_by_phase(t, xy, mode_episodes(plans, lift, end_t))}
        done_t = [p.t for p in plans if p.mode == "Done"]
        best = longest_stationary_outside(t, xy, mode_episodes(plans, lift, end_t))
        m["longest_stationary_not_done_s"] = round(best[0], 1)
        m["longest_stationary_start_rel"] = None if best[1] is None else round(best[1] - t0, 1)
        m["done_plan_lines"] = len(done_t)
    world = v.get("world") or {}
    offset = (cov.get("offset") or (v.get("offset") or {}).get("offset"))
    m["frame_offset"] = offset
    m["coverage_at"] = None
    m["never_in_window"] = None
    bag_dir = os.path.join(run_dir, "bag")
    have_bag = use_bag and os.path.isdir(bag_dir)
    recs = recenter_centres(view)
    origins = window_origin_voxels([c for _, _, c in recs])
    m["window_origins"] = {"source": "replay-2dp (no bag)", "recenters": len(recs)}
    m["route_components"] = None
    if have_bag:
        try:
            origins, m["window_origins"] = window_origins_from_bag(bag_dir, ns, recs)
        except (ImportError, FileNotFoundError) as exc:
            m["window_origins"] = {"source": "replay-2dp (no usable bag grids)", "recenters": len(recs), "error": str(exc)}
        try:
            ban = m["refusals"]["ban"]
            m["route_components"] = route_graph_components(route_strips_from_bag(bag_dir, ns), global_vertices(view), ban["banned_vertices"])
        except (ImportError, FileNotFoundError) as exc:
            m["route_components"] = None
            m["route_components_error"] = str(exc)
    solids = W.parse_sdf_solids(world["path"]) if world.get("path") and os.path.exists(world["path"]) else None
    m["partitions"] = None if solids is None else DR.partition_footprints(solids)
    m["unobs_artefacts"] = None
    m["unobs_artefacts_error"] = None
    labs = m["unobs_labels"]["labels"]
    if labs:
        bands, u3t_pre = u3t_bands(a.node_init)
        pre_class = U3T_WHY_BANNER
        if u3t_pre is None:
            u3t_pre, pre_class = u3t_world_check(world), U3T_WHY_WORLD
        if u3t_pre is not None:
            m["unobs_artefacts"] = {lab["line"]: u3t_unverified(pre_class, u3t_pre) for lab in labs}
        elif offset is None:
            m["unobs_artefacts_error"] = "no frame offset in the verdict"
        elif not have_bag:
            m["unobs_artefacts_error"] = f"no bag ({'--no-bag' if not use_bag else 'no bag dir in the run'})"
        elif solids is None:
            m["unobs_artefacts_error"] = "the world SDF did not parse"
        else:
            try:
                m["unobs_artefacts"] = unobs_artefacts_from_bag(bag_dir, ns, labs, offset, solids, [n for n, _, _ in recs],
                                                                origins, bands)  # type: ignore[arg-type]
            except (ImportError, FileNotFoundError) as exc:
                m["unobs_artefacts_error"] = f"{type(exc).__name__}: {exc}"
    regions = W.regions_from_solids(solids) if solids and W.layout_from_solids(solids) == "rooms" else None
    room_of = map_point_room(regions, offset) if (regions is not None and offset is not None) else None
    m["memory_routing_watch"] = memory_routing_watch(view, lift, [n for n, _, _ in recs], origins, room_of)
    if offset is not None and world.get("seed") is not None:
        den, _ = judge_denominator(int(world["seed"]), world.get("layout") or "rooms")
        never = never_in_window_mask(den, offset, origins)
        m["never_in_window"] = {"windows": len(origins), "total": int(never.sum()), "denominator": int(len(den)),
                                "by_room": room_census(den, never, regions) if regions is not None else None}
        if have_bag:
            try:
                m["coverage_at"] = coverage_at_times(bag_dir, ns, den, offset, t0)
            except ImportError as exc:
                m["coverage_at"] = {"error": f"bag decode needs a sourced ROS 2 (rclpy): {exc}"}
    return m


@dataclass
class Row:
    gate: str
    threshold: str
    value: object
    status: str

    def as_dict(self) -> Dict:
        return {"gate": self.gate, "threshold": self.threshold, "value": self.value, "status": self.status}


def _ok(cond: Optional[bool]) -> str:
    return "NA" if cond is None else ("PASS" if cond else "FAIL")


def _cov(m: Dict, key: str) -> Optional[float]:
    c = m.get("coverage_at") or {}
    row = c.get(key) if isinstance(c, dict) else None
    return None if not isinstance(row, dict) else row.get("pct")


def h1_rows(m: Dict) -> List[Row]:
    nd = (m.get("net_displacement") or {}).get("mean_m_per_min")
    t2 = m["trigger2"]["hits"]
    return [
        Row("D contacts", "== 0", m.get("contacts"), _ok(None if m.get("contacts") is None else m["contacts"] == 0)),
        Row("trigger-2 in flight", "classified (strict D wants 0)", t2, "PASS" if t2 == 0 else "CLASSIFY"),
        Row("'path blocked' + 'target rejected' after liftoff", "<= 10", m["path_blocked_after_liftoff"] + m["target_rejected_after_liftoff"],
            _ok(m["path_blocked_after_liftoff"] + m["target_rejected_after_liftoff"] <= 10)),
        Row("longest block train", "report", m["longest_block_train"], "INFO"),
        Row("no 'settled' end", "end_reason != settled", m.get("end_reason"), _ok(m.get("end_reason") != "settled")),
        Row("commit-to-release dwell median", ">= 2 s", m["commit_dwell"]["median_commit_to_release_s"],
            _ok(None if m["commit_dwell"]["median_commit_to_release_s"] is None else m["commit_dwell"]["median_commit_to_release_s"] >= 2.0)),
        Row("net displacement (60 s bins, mean)", ">= 20 m/min", nd, _ok(None if nd is None else nd >= 20.0)),
        Row("mode flips per minute", "<= 4", m["mode_flips"]["per_min"], _ok(None if m["mode_flips"]["per_min"] is None else m["mode_flips"]["per_min"] <= 4.0)),
        Row("rooms entered", ">= 2/4", None if m.get("rooms_entered") is None else len(m["rooms_entered"]),
            _ok(None if m.get("rooms_entered") is None else len(m["rooms_entered"]) >= 2)),
        Row("coverage at t+300", ">= 50 %", _cov(m, "t+300"), _ok(None if _cov(m, "t+300") is None else _cov(m, "t+300") >= 50.0)),
    ]


def h1b_rows(m: Dict) -> List[Row]:
    ref = m["refusals"]
    ban = ref["ban"]
    refusals = m["path_blocked_after_liftoff"] + m["target_rejected_after_liftoff"] + m["target_latched_after_liftoff"]
    alt = m["alternation"][0]["switches"] if m["alternation"] else 0
    stat = m.get("longest_stationary_not_done_s")
    d = m["commit_dwell"]["median_commit_to_release_s"]
    n_vert = len(ban["banned_vertices"])
    comps = m.get("route_components")
    gw = m.get("graph_watch")
    lw = m.get("global_leg_watch")
    mw = m.get("margin_watch")
    rs = m.get("route_start_watch")
    sw = m.get("global_stall_watch")
    bw = m.get("global_ban_watch")
    rw = m.get("replacement_watch")
    aw = m.get("adoption_watch")
    bk = m.get("brake_watch")
    bb_watch_warn = bw is not None and bool(bw["spell_contradictions"] or any(sp[3] in ("bridged", "open") for sp in bw["spells"]))
    backstops = (m.get("tokens_after_liftoff") or {}).get("backstop")
    guard_agrees = ref["guard_tuples_distinct"] == ban["banned_tuples"]
    ge = m.get("gain_exit_watch")
    fc = m.get("mode_flip_causes")
    mr = m.get("memory_routing_watch")
    cross = m.get("alternation_cross_episode")
    arr_sep = m.get("alternation_arrival_separated")
    per_min = m["mode_flips"]["per_min"]
    unregistered = ban.get("final_unregistered")
    xc = ban.get("token_crosscheck")
    ls = m.get("local_stall_watch")
    ri = m["recenter_invalidations"]
    rc4 = ri.get("blocked_on_recenter")
    letter_inval = ri["on_recenter_cycle"]
    unthr = m.get("refusals_unthrottled")
    unthr_n = None if (unthr is None or (unthr["channel"] == 0 and refusals > 0)) else unthr["count"]
    d_gmin = (m["commit_dwell"].get("at_or_above_gmin") or {}).get("median_commit_to_release_s")
    churn = m.get("uncommitted_local_churn")
    skew = m.get("stamp_skew_windows")
    w1 = m.get("mode_flips_w1")
    w1_rate = None if w1 is None else w1["per_min"]
    w2 = m.get("refusals_w2")
    w2_plain = None if (w2 is None or unthr_n is None) else w2["plain"]
    w3 = m.get("banned_vertex_classes")
    return [
        Row("0 contacts", "== 0", m.get("contacts"), _ok(None if m.get("contacts") is None else m["contacts"] == 0)),
        Row("0 in-flight trigger-2 hits", "== 0 (the judge's reading)", m["trigger2"]["hits"], _ok(m["trigger2"]["hits"] == 0)),
        Row("no 'settled' end", "end_reason != settled", m.get("end_reason"), _ok(m.get("end_reason") != "settled")),
        Row("no stationary interval > 60 s outside DONE", f"<= 60 s (xy within {STATIONARY_RADIUS_M} m)", stat, _ok(None if stat is None else stat <= 60.0)),
        Row(">= 1 'GLOBAL: arrived'", ">= 1", m["arrivals"], _ok(m["arrivals"] >= 1)),
        Row("0 emissions of a banned tuple after its ban",
            "== 0 (the planner's ban tokens where logged, else pilot refusals x Plan emissions; U1 classes)",
            ban["emissions_after_ban"], _ok(ban["emissions_after_ban"] == 0)),
        Row("0 accepts of a latched tuple", "== 0 (U1: geometry-class invalidations + the pilot's FINAL-marked refusals latch)",
            ref["accepts_of_latched_tuple"], _ok(ref["accepts_of_latched_tuple"] == 0)),
        Row("RC4 signature: blocked-segment 'route invalidated' on a recenter cycle (R1)",
            "<= 3 (the planner's cause token -- 'segment blocked', 'unattributed' (fail-closed), or a cause this reader "
            "cannot key, among the causes; a ban / ring cause on a node banned >= 2 cycles earlier counts (its "
            "pass-through leg was clear since: geometric); every tagged invalidation, whether its re-rank re-routed, "
            "read Unroutable or entered DONE; an untagged log: the legacy inference on re-route lines only, a cluster "
            "named live at or after the cycle)", rc4,
            _ok(None if rc4 is None else rc4 <= 3)),
        Row("'route invalidated' on a recenter cycle -- the pre-R1 letter (stall re-ranks apart)",
            "report beside the R1 gate (the letter read <= 3: WARN past it -- an explicit re-reading, never silent)",
            letter_inval, "WARN" if letter_inval > 3 else "INFO"),
        Row("no cluster pair alternating >= 3 times",
            "max switches < 3 (no gain exit between the two selections -- the S3-7 split; switches an arrival / DONE / "
            "Unroutable separates still count: S3-5 MINOR 3 ruling open)", alt, _ok(alt < 3)),
        Row(W2_ROW,
            "<= 10 'target refusal published' lines, cause path-blocked / target-cell-rejected / previously-invalidated, "
            f"none within {POST_HOLD_S} s after a pilot hover-hold ('held target invalidated', any class) or an earlier "
            "refusal of the channel (ruling W2; NA: no refusal channel in the log)",
            w2_plain, _ok(None if w2_plain is None else w2_plain <= 10)),
        Row(W2_WATCH_ROW,
            f"watch (W2: the POST-HOLD refusals -- within {POST_HOLD_S} s of a hover-hold or of the burst's previous "
            f"refusal: the pilot holding its last safe target -- and the longest burst, refusals <= {POST_HOLD_S} s apart)",
            None if w2 is None or unthr_n is None else {"post_hold": w2["post_hold"], "longest_burst": w2["longest_burst"],
                                                        "bursts": w2["bursts"]},
            "NA" if w2 is None or unthr_n is None else "INFO"),
        Row(W2_LETTER_ROW,
            "report beside the W2 gate (the letter read <= 10 un-throttled refusals of any precedence: WARN past it -- "
            "an explicit re-reading, never silent)", unthr_n,
            "NA" if unthr_n is None else ("WARN" if unthr_n > 10 else "INFO")),
        Row("pilot refusals after liftoff, throttled WARN lines (blocked + rejected + latched) -- the pre-R5 reading",
            "report beside the R5 gate (the letter read <= 10: WARN past it)", refusals, "WARN" if refusals > 10 else "INFO"),
        Row(W1_ROW,
            f"<= 4 (ruling W1: Plan-mode changes in [liftoff, end] over airborne minutes, without the two flips of each "
            f"TRIVIAL-ARRIVAL episode -- ended 'arrived' within {TRIVIAL_ARRIVAL_S} s of its arming)",
            None if w1 is None else {"per_min": w1_rate, "trivial_episodes": w1["trivial_episodes"], "removed": w1["removed"]},
            _ok(None if w1_rate is None else w1_rate <= 4.0)),
        Row(W1_LETTER_ROW, "report beside the W1 gate (the letter read <= 4 / min: WARN past it -- an explicit re-reading, "
            "never silent)", per_min, "NA" if per_min is None else ("WARN" if per_min > 4.0 else "INFO")),
        Row("median commit-to-release dwell, commitments made at >= G_min (R2)",
            f">= 2 s (commit cycle's Plan gain >= {G_MIN})", d_gmin, _ok(None if d_gmin is None else d_gmin >= 2.0)),
        Row("median commit-to-release dwell, all commitments -- the pre-R2 reading",
            "report beside the R2 gate (the letter read >= 2 s: WARN short of it)", d,
            "NA" if d is None else ("WARN" if d < 2.0 else "INFO")),
        Row(W3_ROW,
            "watch (ruling W3: the refuter's (d) gate is V3's consequence rows; each banned vertex [node, t after liftoff, "
            "class]: 'post-brake start' -- the head a TURNSTOP brake's re-selection installed (H1b'' node 37), "
            f"'pivot-reveal' -- the vehicle yaw turned >= {PIVOT_DEG:g} deg between its first emission and its refusal "
            "(H1b'' node 21), 'other'; the registration token's 'node N' where logged, else inferred; WARN: more than "
            "the letter's 1)",
            {"count": n_vert, "by_class": {} if w3 is None else {c: sum(1 for x in w3 if x["class"] == c)
                                                                    for c in sorted({x["class"] for x in w3})},
             "vertices": None if w3 is None else [[x["node"], x["t"], x["class"]] for x in w3]},
            "WARN" if n_vert > 1 else "INFO"),
        Row(BB_GATE_ROW,
            "== 0 clusters 'cluster retired: ban-blocked' and no ban-blocked spell longer than the planner's "
            "BAN_BLOCKED_RETIRE_NS (bound_s: read off its 'ban-blocked' line, 60 s at HEAD): a spell runs from its "
            "'ban-blocked' line to the first line proving the run over (the cluster selected / ring-blocked / re-opened / "
            "retired / dead, a DONE entry), else to GREF-b's ranking bridge of every FINAL-banned node (INFERRED; never "
            "for an approach within 2.39 m of a FINAL tuple's keep-out), else to the flight's end (fail-closed); a spell "
            "read past the bound whose run the planner's own retirement rule proves ended within it (its 10th accounted "
            "ranking before bound - 1 s, an accounted ranking at bound + 1 s or later, no ban-blocked retirement) is "
            "closed 'retire-rule'; a retired spell is over the bound by the planner's own clock",
            None if bw is None else {"retired_ban_blocked": bw["retired_ban_blocked"], "over_bound": bw["spells_over_bound"],
                                     "bound_s": bw["ban_blocked_bound_s"]},
            "NA" if bw is None else _ok(not bw["retired_ban_blocked"] and not bw["spells_over_bound"])),
        Row(BB_LETTER_ROW,
            "report beside the V3 gate (the letter read == 0 clusters 'ban-blocked': WARN past it -- an explicit "
            "re-reading, never silent)",
            None if bw is None else bw["ban_blocked_clusters"],
            "NA" if bw is None else ("WARN" if bw["ban_blocked_clusters"] else "INFO")),
        Row(BB_WATCH_ROW,
            "watch (ruling V3: transient 'ban-blocked' spells -- closed within the bound -- are WATCH lines; each spell "
            "[cluster, start after liftoff, length s, closure]; retire_rule: the spells READ past the bound that the "
            "planner's retirement rule proves ended within it [cluster, start, the late closure read, its length]; WARN: a "
            "spell closed only by the bridge INFERENCE (the log names no end for the cluster; keyed per banned NODE, not "
            "per (prev, banned, next) triple -- GREF-b memoises a failed bridge search silently, so a node replaced for one "
            "triple reads bridged behind every triple through it), a spell open at the flight's end, or an inference a "
            "later retirement contradicts)",
            None if bw is None else {"spells": bw["spells"], "transient": bw["spells_transient"],
                                     "by_closure": bw["spells_by_closure"], "retire_rule": bw["spells_retire_rule"],
                                     "contradictions": bw["spell_contradictions"]},
            "NA" if bw is None else ("WARN" if bb_watch_warn else "INFO")),
        Row("banned vertices per route-graph component", "report (route graph drawn on global_path: a lower bound)",
            None if comps is None else [(c["vertices"], c["banned"]) for c in comps], "INFO" if comps is not None else "NA"),
        Row("ban cross-check: planner 'emission banned' lines vs the ban reading",
            "agree (the planner's registration + guard lines, distinct tuples, vs the ban reading -- token-first since CF; "
            "the token-independent check is the row below)",
            {"guard_distinct": ref["guard_tuples_distinct"], "ban_reading": ban["banned_tuples"]}, "INFO" if guard_agrees else "WARN"),
        Row("ban token vs the reader's own nearest-emission match (S3-0 independence)",
            "agree (every refusal linked to a registration: the planner's banned tuple == the reader's own nearest of "
            "the last 8 GLOBAL emissions; a disagreement = the planner banned a tuple other than the one the pilot refused)",
            None if xc is None else {"linked": xc["linked"], "agree": xc["agree"], "disagree": len(xc["disagree"])},
            "NA" if not xc or not xc["linked"] else ("WARN" if xc["disagree"] else "INFO")),
        Row("banned tuples by class", "report (U1)", ban["by_class"], "INFO"),
        Row("pre-U1 all-cause ban reading (braking banned too)", "report (cross-check)",
            [ref["ban_all_causes"]["banned_tuples"], ref["ban_all_causes"]["emissions_after_ban"]], "INFO"),
        Row("braking-class exact re-accepts", "watch (U1)", ref["braking_exact_reaccepts"], "INFO"),
        Row("latched tuples per flight", "report (pairs with D)", ref["latched_tuples_distinct"], "INFO"),
        Row("near-duplicate accepts (within R of a latched tuple)", "watch", ref["near_duplicate_accepts"], "INFO"),
        Row("pilot refusals by class marker (S3-4: final / transient / unmarked)", "report",
            ref.get("refusals_by_marker"), "INFO"),
        Row("ban sources (S3-3 tokens: token / token-orphan / inferred)", "report (the planner's registration line wherever logged)",
            ban.get("sources"), "INFO"),
        Row("pilot FINAL refusals the planner never registered (S3-3/S3-4 tokens)",
            "watch (== 0: every FINAL refusal of a GLOBAL tuple is followed by the planner's 'GLOBAL emission banned: "
            "ENU=' registration within the drain race)",
            unregistered, "NA" if not ban.get("marked_refusals") else ("WARN" if unregistered else "INFO")),
        Row("latch set sources (S3-4 tokens)", "report (final_refusal_only > 0: latches whose invalidation WARN the warn throttle swallowed)",
            ref.get("latch_sources"), "NA" if ref.get("latch_sources") is None else "INFO"),
        Row("cluster-pair switches across gain-exit episodes (S3-7 split)",
            "watch (a later gain-exit episode re-selecting a cluster -- never an RC4 flip)",
            None if cross is None else [(r["pair"], r["switches"]) for r in cross], "NA" if cross is None else "INFO"),
        Row("gate switches an arrival / DONE separates (S3-5 MINOR 3 watch)",
            "watch (the gate above still counts them -- split at gain exits only, ruling open; WARN: read the gate's "
            "pair here before the NO-GO branch blames the S3-5 variant)",
            None if arr_sep is None else [(r["pair"], r["switches"], r["of_gate_switches"]) for r in arr_sep],
            "NA" if arr_sep is None else ("WARN" if arr_sep else "INFO")),
        Row("LOCAL stall abandons / capped episodes (R5C6 + CF)",
            "report (watch; pivot_cap_lapsed = stall abandons whose pivot pause outlasted the 3.0 s cap -- CF's bound "
            "fired; capped_episodes = R5C6's 'local commit stalled' episodes)",
            None if ls is None else {k: ls[k] for k in ("releases_by_reason", "stall_abandons", "with_pivot_token",
                                                        "pivot_cap_lapsed", "max_pivot_pause_s", "capped_episodes",
                                                        "capped_cycles")},
            "NA" if ls is None else "INFO"),
        Row("GLOBAL -> LOCAL gain exits / arming cause / GLOBAL metres / per cluster (S3-7)",
            "watch (>= 3 gain exits on one cluster id = it never dissolved between them: the undissolvable-pocket class)",
            None if ge is None else {k: ge[k] for k in ("gain_exits", "by_arming_cause", "global_m", "per_cluster",
                                                        "clusters_3plus", "episodes_by_end", "episodes_by_cause")},
            "NA" if ge is None else ("WARN" if ge["clusters_3plus"] else "INFO")),
        Row("mode flips by cause (the H1b flip branch)",
            "branch: > 4/min -> read the causes before acting (gain exits dominate -> S3-7's K_exit / displacement rule; "
            "arms by 'stall-abandon cap' / 'ring' -> R5C6's LOCAL releases)",
            None if fc is None else {"per_min": per_min, "causes": fc},
            "NA" if fc is None else ("WARN" if (per_min is not None and per_min > 4.0) else "INFO")),
        Row("GLOBAL routing beyond the window / horizon proxy (S3-5, derived)",
            "watch (goals beyond / near the edge of the window at selection, retirements beyond / near it by reason, "
            "flown severs out of view, any-order backstops; WARN: a shell-blocked retirement beyond the window -- the "
            "S3-8 addendum; the planner logs no horizon-cluster token, the edge row is a proxy)",
            mr, "NA" if mr is None else ("WARN" if (mr["retired_beyond_window"].get("shell-blocked")) else "INFO")),
        Row("re-routes by cause: on recenter cycles / all (R1 watch)",
            "watch (dissolution / re-mint, ban, ring, stall re-routes beside the RC4 gate; a line counts once per cause "
            "it names; outcomes: re-routed / tagged Unroutable / tagged DONE; sources: the planner's token vs the "
            "legacy inference)",
            None if "by_cause_all" not in ri else {"on_recenter": ri["by_cause_on_recenter"], "all": ri["by_cause_all"],
                                                   "outcomes": ri.get("by_outcome"), "sources": ri["sources"]},
            "NA" if "by_cause_all" not in ri else "INFO"),
        Row("route-invalidation cause token vs the reader's log evidence (RCAUSE)",
            "agree (WARN: a token 'dissolved' on a cluster the log names live at or after the cycle, or a forcing "
            "stall / ban / ring line the token omits)",
            None if "contradictions" not in ri else {"tagged": ri["sources"].get("token", 0), "contradictions": ri["contradictions"]},
            "NA" if not ri.get("sources", {}).get("token") else ("WARN" if ri["contradictions"] else "INFO")),
        Row("uncommitted LOCAL target-change rate (RCAUSE watch; COMMIT-GMIN)",
            "watch (changes of a non-hover uncommitted LOCAL emission per minute of uncommitted LOCAL time; beside it "
            f"'below_gmin': the same rate over LOCAL cycles whose Plan gain < {G_MIN}, committed or not -- the "
            "pre-COMMIT-GMIN baseline)",
            churn, "NA" if churn is None else "INFO"),
        Row("shim stamp-skew windows in flight: fallback per window (F7 watch)",
            "watch (every in-flight window: t_end after liftoff, fallback/total -- the judge prints the last window "
            "only; WARN: any window with fallback > 0)",
            None if skew is None else {"windows": [(w["t_end_rel"], f"{w['fallback']}/{w['total']}") for w in skew["windows"]],
                                       "with_fallback": skew["with_fallback"]},
            "NA" if not skew or not skew["windows"] else ("WARN" if skew["with_fallback"] else "INFO")),
        Row("rooms entered", "report", m.get("rooms_entered"), "INFO"),
        Row("coverage at t+300 / t+600", "report", [_cov(m, "t+300"), _cov(m, "t+600")], "INFO"),
        Row("retirements with reasons", "report", [(r["cluster"], r["reason"]) for r in m["retirements"]], "INFO"),
        Row("graph: crumbs / waits / flown severs (out of view) / unflown blocks / re-admits / chain gaps bridged, broken "
            "(S3-1, S3-5, CHAIN-BRIDGE)",
            "report (watch; flown_severed_out_of_view > 0 = S3-5's departure residual fired: a flown edge "
            "severed while out of view; chain gaps = 5 m mints out of the attachment's sight)",
            None if gw is None else dict({k: gw[k] for k in ("crumbs", "first_crumb_s", "wait_streaks", "longest_wait_cycles",
                                                             "flown_severed", "flown_severed_out_of_view",
                                                             "unflown_blocked", "readmitted")},
                                         chain_bridged=len(gw.get("chain_bridged", [])), chain_broken=len(gw.get("chain_broken", []))),
            "NA" if gw is None else "INFO"),
        Row("retirements diagnosed 'inadmissible-edge'", "watch (S3-3 refuter correction (b) owns the count)",
            None if gw is None else gw["retired_inadmissible_edge"],
            "NA" if gw is None else ("WARN" if gw["retired_inadmissible_edge"] else "INFO")),
        Row("GLOBAL holds / released / longest released (cycles) / no flyable route start (S3-2)",
            "report (watch; a hold the drone never closes on is S3-6's to bound; GMARGIN: 'released' = popped, "
            "'released_into_margin_wait' = the node stays the emission in the pop's margin wait)",
            None if lw is None else {k: lw.get(k) for k in ("holds", "released", "released_into_margin_wait",
                                                            "longest_released_cycles", "ended_otherwise",
                                                            "no_flyable_start")},
            "NA" if lw is None else "INFO"),
        Row("GMARGIN: F4 R+1 preference commits / pop margin waits / R+1 route starts + approach fallbacks",
            "watch (attributes dwell / refusal / coverage changes to GMARGIN: the F4 tier's commitments -- their gain "
            "over the R-best's (the Plan line's gain=), dwell, release reasons, refusals; margin waits started / ended / "
            "lapsed by time / by S3-6's stall and the hold <-> wait flips; WARN: a vertex a lapsed wait handed over "
            "(an R-only leg) was refused or invalidated -- the node-2 signature, EXPECTED to recur on doorway "
            "knife-edge legs: GREF-b recovers from it, sub-legs would prevent it)",
            mw, "NA" if mw is None else ("WARN" if mw["lapse_vertices_refused"] else "INFO")),
        Row(RS_ROW,
            "watch (the H1b read's F3: 7 of 8 recenter re-routes started at a node 1.3-4.5 m behind the drone; RSTART "
            "starts the route by total route cost; turns read off the VEHICLE yaw (the odom shim), as the heading gate "
            "pivots -- a reversal on a ONE-node ranked route is the named residual: the start IS the anchor, PATH_TO_BAR "
            "'RSTART AS LANDED')",
            rs, "NA" if rs is None else "INFO"),
        Row("GLOBAL stalls / clusters skipped / on a held node (S3-6)",
            "report (watch; each a 10 s skip, never counted toward retirement; "
            "max_per_cluster > 2 = repeated stalls, bounded by S3-5's any-order cap; ADOPT: the stalls folded per "
            "POCKET -- a re-mint lineage (adoption lines, the stall line's skipped successors, a selection within "
            "1.5 m of a pocket's goal); WARN: a pocket stalled >= 3 times -- the id-keyed skips do not bound a "
            "target that keeps re-minting (the stated ADOPT residual, R-a; region identity is S3-9 LEDGER's))",
            None if sw is None else {k: sw.get(k) for k in ("stalls", "clusters", "max_per_cluster", "on_held_node",
                                                            "segments_demoted", "segments_re_preferred",
                                                            "stalls_on_a_remint", "max_per_pocket",
                                                            "pockets_repeated")},
            "NA" if sw is None else ("WARN" if (sw.get("max_per_pocket") or 0) >= RESELECT_CAP else "INFO")),
        Row("GLOBAL bans / 10 s rings / passed through / repeat no-ops / ring-blocked / retired ban-blocked (S3-3)",
            "report (watch; a ban is emission-only -- the node stays a routing vertex)",
            None if bw is None else {k: bw.get(k) for k in ("banned_tuples", "suppressed", "passed_through",
                                                            "repeat_noops", "ring_blocked_clusters",
                                                            "retired_ban_blocked")},
            "NA" if bw is None else "INFO"),
        Row(GB_ROW,
            "watch (the H1b read's F2: node 2's NORTH-doorway ban cut the room off, node 8's left 7 clusters "
            "ban-blocked; GREF-b replaces a FINAL-banned node whose pass-through is refused -- in the live route, "
            "for a cluster the ranking left unrouted, and for a cluster whose ONLY anchor is banned (sole anchor) -- "
            "never as an edge-less node (a drone -> goal splice is joined to graph nodes), and does not count up to "
            "RESELECT_CAP re-routes per arrival forced only by bans / rings that re-select the route's own cluster "
            "(then they count: bound spent); WARN: a replacement node the pilot later refused for good -- the K4 "
            "class recurring beside the banned node)",
            rw, "NA" if rw is None else ("WARN" if rw["replacements_later_banned"] else "INFO")),
        Row(AD_ROW,
            "watch (the H1b read's F6: every re-mint of a route's target ran a full select_route -- 4 / 1 and 14 / 2 "
            "dissolution re-routes per arrival, the C-OPT-D trigger (>= 2 per arrival) met; ADOPT keeps the route and "
            "the re-selection count when a successor's approach lies within 1.5 m of the target's or its centroid "
            "within 0.6 m, it has a goal from the kept route's end and the adopted route validates; WARN: the trigger "
            "still met -- >= 2 dissolution re-routes per arrival (>= 2 with no arrival); the near-goal re-routes are "
            "successors ADOPT could not take, a proxy)",
            aw, "NA" if aw is None else ("WARN" if (aw["dissolution_reroutes"] >= 2 * max(aw["arrivals"], 1)) else "INFO")),
        Row(BK_ROW,
            "watch (the H1b read's F1 / the H1b' read's N4: a new GLOBAL head handed to the pilot at speed -- node 8 "
            "(H1b run 1) and node 6 (H1b' run 2) were invalidated from the drone's drifted pose and banned; TURNSTOP "
            "judges every NEW head also from the stop point, pose + v_hat (v (L + T) + v^2 / 2a), and against the "
            "motion; refused there, or a turn >= 90 deg above 1.0 m/s, the drone BRAKES first and the route is "
            "re-selected from the near-stationary pose; read: the brakes per flight and what triggered them, how they "
            "ended -- a brake released at its 4 s bound did not slow the drone -- the time they cost, and what the "
            "re-selections did; stop_model = the planner's 'TURNSTOP stop model' banner (L, T, a, the turn rule) -- None: "
            "this planner could not brake; WARN (the TURNSTOP review's watch signals): a release at the 4 s bound or with "
            "no velocity reading, a brake re-selection COUNTED toward RESELECT_CAP, a banned or ringed brake target, a "
            "backstop after a brake re-selection)",
            bk, "NA" if bk is None else ("WARN" if bk.get("warn") else "INFO")),
        Row("RESELECT_CAP lifetime skips (S3-5: any order)",
            "watch (the judge's 'backstop' token after liftoff: a cluster selected 3x without an arrival, "
            "in any order -- each then counts toward retirement; read against the cluster's reachability; S3-9's "
            "REGION stall backstops are never counted here -- their text carries no 'WARN: backstop': the S3-9 row)",
            backstops, "NA" if backstops is None else "INFO"),
        Row("time to first arrival", "report", m["time_to_first_arrival_s"], "INFO"),
        Row("cycle time p95", "report (50 ms dev / 100 ms Jetson)", m.get("cycle_time_p95_ms"), "INFO"),
        Row("net displacement by phase", "report (retired as a gate)", (m.get("net_displacement") or {}).get("by_phase"), "INFO"),
    ]


UNOBS_LABEL_RE = re.compile(r"\[AETHER\] UNOBS: cluster (?P<id>\d+) is unobservable residue \S+ (?P<cells>\d+) cells, centroid "
                            r"\((?P<cx>[-\d.]+), (?P<cy>[-\d.]+), (?P<cz>[-\d.]+)\), box \((?P<lx>[-\d.]+), (?P<ly>[-\d.]+), "
                            r"(?P<lz>[-\d.]+)\)\.\.\((?P<hx>[-\d.]+), (?P<hy>[-\d.]+), (?P<hz>[-\d.]+)\): .*?images any of its "
                            r"(?P<faces>\d+) UNKNOWN faces at >= (?P<deg>\d+) deg \((?:(?P<poses>\d+) poses, (?P<rays>\d+) rays"
                            r"|inherited from residue cluster (?P<from>\d+))")
UNOBS_RELEASE_RE = re.compile(r"\[AETHER\] UNOBS: residue cluster (\d+) released \S+ its search box changed: (.*?) \S+ back in the live set")
UNOBS_DISSOLVED_RE = re.compile(r"\[AETHER\] UNOBS: residue cluster (\d+) dissolved ")
UNOBS_DONE_RE = re.compile(r"\[AETHER\] UNOBS: DONE with (\d+) unobservable residue cluster\(s\), (\d+) cells \(ids ([\d, ]*)\)")
UNOBS_TOL_M = 1.0
U3V_LABEL_RE = re.compile(r"; U3-V: after an unseen dwell at its region a pose counts only if it also passes the VIS bar \S+ "
                          r"best (?P<best>\d+) of (?P<sampled>\d+) sampled members seen, (?P<passing>\d+) poses pass\)")
SKIN_V_MARK_RE = re.compile(r"\[AETHER\] LEDGER: region at \((?P<x>[-\d.]+), (?P<y>[-\d.]+), (?P<z>[-\d.]+)\) \S+ unseen dwell "
                            r"recorded \(cluster (?P<id>\d+);")
SKIN_V_CLEAR_RE = re.compile(r"\[AETHER\] LEDGER: region at \((?P<x>[-\d.]+), (?P<y>[-\d.]+), (?P<z>[-\d.]+)\) \S+ unseen mark "
                             r"cleared by the arrival \(cluster (?P<id>\d+); (?P<n>\d+) marks?\)")
SKIN_V_HOLD_RE = re.compile(r"\[AETHER\] UNOBS: residue cluster (?P<id>\d+) held under (?P<rule>U3-V|U3's letter) \S+ ")
_TRIPLE = r"(-?\d+), (-?\d+), (-?\d+)"
UNOBS_WITNESS_RE = re.compile(r"a pose at \((?P<px>[-\d.]+), (?P<py>[-\d.]+), (?P<pz>[-\d.]+)\) images its UNKNOWN face \("
                              r"(?P<f>-?\d+, -?\d+, -?\d+)\)->\((?P<u>-?\d+, -?\d+, -?\d+)\)")
UNOBS_TRAIL_OBS_RE = re.compile(r"\[AETHER\] UNOBS: cluster (?P<id>\d+) observable \S+ (?P<w>a pose at .*?\)->\([^)]*\))"
                                r"(?: through its OCCUPIED front voxel \((?P<front>-?\d+, -?\d+, -?\d+)\))? \S+ stays a cluster")
UNOBS_TRAIL_DOUBT_RE = re.compile(r"\[AETHER\] UNOBS: cluster (\d+) in doubt \S+ (.+?) \S+ stays a cluster")
UNOBS_TRAIL_DEFER_RE = re.compile(r"\[AETHER\] UNOBS: cluster (\d+) deferred \S+ (?:its first proof is in progress|"
                                  r"the refresh's ray budget was spent before it)")
UNOBS_DONE_DEFERRAL_RE = re.compile(r"\[AETHER\] UNOBS: DONE deferral over after (\d+) cycle\(s\), ([\d.]+) s \S+ re-proofs forced: "
                                    r"(none|[\d, ]+) \S+ (DONE entered|the entry left)")
UNOBS_DONE_DEFERRED_RE = re.compile(r"\[AETHER\] UNOBS: DONE deferred \S+ ")
UNOBS_FRONT_TEXT = " through its OCCUPIED front voxel ("
UNOBS_DONE_RETIRED_RE = re.compile(r"\[AETHER\] UNOBS: DONE leaves (\d+) retired cluster\(s\), ids ([\d, ]+) \S+ the last verdict of "
                                   r"each: (.*?) \S+ each one's trail is its UNOBS lines")


def _triple(text: str) -> List[int]:
    return [int(v) for v in text.split(", ")]


def _witness(text: str) -> Optional[Dict]:
    m = UNOBS_WITNESS_RE.search(text)
    if not m:
        return None
    return {"pose": [float(m.group(k)) for k in ("px", "py", "pz")], "f": _triple(m.group("f")), "u": _triple(m.group("u"))}


def unobs_trail(view: LogView, t_from: Optional[float]) -> Dict:
    def rel(t: Optional[float]) -> Optional[float]:
        if t is None:
            return None
        return round(t - t_from, 2) if t_from is not None else round(t, 2)

    by_cluster: Dict[int, List[Dict]] = {}
    lines = {"observable": 0, "observable_through_front": 0, "doubt": 0, "deferred": 0}
    doubt_by_reason: Dict[str, int] = {}
    entries: List[Dict] = []
    orphan_notes = 0
    deferrals: List[Dict] = []
    deferred_lines = 0

    def add(cid: int, row: Dict) -> None:
        by_cluster.setdefault(cid, []).append(row)

    for n, t, ln in view.iter():
        if "UNOBS:" not in ln and "DONE" not in ln:
            continue
        m = UNOBS_TRAIL_OBS_RE.search(ln)
        if m:
            w = _witness(m.group("w")) or {}
            row = {"line": n, "t": rel(t), "verdict": "observable", **w, "through_front": m.group("front") is not None}
            if m.group("front") is not None:
                row["front"] = _triple(m.group("front"))
                lines["observable_through_front"] += 1
            lines["observable"] += 1
            add(int(m.group("id")), row)
            continue
        m = UNOBS_TRAIL_DOUBT_RE.search(ln)
        if m:
            lines["doubt"] += 1
            doubt_by_reason[m.group(2)] = doubt_by_reason.get(m.group(2), 0) + 1
            add(int(m.group(1)), {"line": n, "t": rel(t), "verdict": "doubt", "reason": m.group(2)})
            continue
        m = UNOBS_TRAIL_DEFER_RE.search(ln)
        if m:
            lines["deferred"] += 1
            add(int(m.group(1)), {"line": n, "t": rel(t), "verdict": "deferred"})
            continue
        m = UNOBS_LABEL_RE.search(ln)
        if m:
            add(int(m.group("id")), {"line": n, "t": rel(t), "verdict": "residue"})
            continue
        m = UNOBS_RELEASE_RE.search(ln)
        if m:
            row = {"line": n, "t": rel(t), "verdict": "released"}
            w = _witness(m.group(2))
            if w is not None:
                row.update(w)
            else:
                row["reason"] = m.group(2)
            add(int(m.group(1)), row)
            continue
        m = UNOBS_DISSOLVED_RE.search(ln)
        if m:
            add(int(m.group(1)), {"line": n, "t": rel(t), "verdict": "dissolved"})
            continue
        m = UNOBS_DONE_DEFERRAL_RE.search(ln)
        if m:
            forced = [] if m.group(3) == "none" else [int(v) for v in m.group(3).split(", ")]
            deferrals.append({"line": n, "t": rel(t), "cycles": int(m.group(1)), "span_s": float(m.group(2)),
                              "forced": forced, "entered": m.group(4) == "DONE entered"})
            continue
        if UNOBS_DONE_DEFERRED_RE.search(ln):
            deferred_lines += 1
            continue
        m = UNOBS_DONE_RETIRED_RE.search(ln)
        if m:
            last_by_id = {int(part.split(" ", 1)[0]): part.split(" ", 1)[1] for part in m.group(3).split("; ")}
            note = {"line": n, "count": int(m.group(1)), "ids": [int(v) for v in m.group(2).split(", ")], "last": last_by_id}
            if entries and entries[-1]["note"] is None:
                entries[-1]["note"] = note
            else:
                orphan_notes += 1
            continue
        m = LL.DONE_ENTRY_RE.search(ln)
        if m:
            entries.append({"line": n, "t": rel(t), "live": int(m.group(2)), "retired": int(m.group(3)), "note": None})
    last = entries[-1] if entries else None
    out: Dict = {"lines": lines, "doubt_by_reason": doubt_by_reason, "done_entries": len(entries), "last_done": last,
                 "orphan_notes": orphan_notes, "retired_at_done": [], "by_cluster": by_cluster,
                 "done_deferrals": deferrals, "done_deferred_lines": deferred_lines}
    if last is None or last["retired"] == 0:
        out["reading"] = "none"
    elif last["note"] is None:
        out["reading"] = "no-note"
    else:
        out["reading"] = "noted"
        out["note_matches_entry"] = last["note"]["count"] == last["retired"] == len(last["note"]["ids"])
        out["retired_at_done"] = [{"cluster": c, "last_verdict": last["note"]["last"].get(c),
                                   "last_through_front": UNOBS_FRONT_TEXT in (last["note"]["last"].get(c) or ""),
                                   "trail": by_cluster.get(c, [])}
                                  for c in last["note"]["ids"]]
    return out


def unobs_labels(view: LogView) -> Dict:
    labels: List[Dict] = []
    open_by_id: Dict[int, Dict] = {}
    done_note = None
    for n, t, ln in view.iter():
        m = UNOBS_LABEL_RE.search(ln)
        if m:
            g = m.groupdict()
            row = {"cluster": int(g["id"]), "cells": int(g["cells"]), "centroid": [float(g[k]) for k in ("cx", "cy", "cz")],
                   "box_lo": [float(g[k]) for k in ("lx", "ly", "lz")], "box_hi": [float(g[k]) for k in ("hx", "hy", "hz")],
                   "faces": int(g["faces"]), "poses": None if g["poses"] is None else int(g["poses"]),
                   "rays": None if g["rays"] is None else int(g["rays"]),
                   "inherited_from": None if g["from"] is None else int(g["from"]), "line": n, "t": t, "fate": "standing"}
            v = U3V_LABEL_RE.search(ln)
            row["u3v"] = None if v is None else {k: int(v.group(k)) for k in ("best", "sampled", "passing")}
            row["holds"] = []
            labels.append(row)
            open_by_id[row["cluster"]] = row
            continue
        m = SKIN_V_HOLD_RE.search(ln)
        if m:
            row = open_by_id.get(int(m.group("id")))
            if row is not None:
                v = U3V_LABEL_RE.search(ln)
                row["holds"].append({"line": n, "t": t, "rule": "U3-V" if m.group("rule") == "U3-V" else "U3",
                                     "u3v": None if v is None else {k: int(v.group(k)) for k in ("best", "sampled", "passing")}})
            continue
        m = UNOBS_RELEASE_RE.search(ln)
        if m:
            row = open_by_id.pop(int(m.group(1)), None)
            if row is not None:
                row["fate"] = "released"
                row["release"] = m.group(2)
            continue
        m = UNOBS_DISSOLVED_RE.search(ln)
        if m:
            row = open_by_id.pop(int(m.group(1)), None)
            if row is not None:
                row["fate"] = "dissolved"
            continue
        m = UNOBS_DONE_RE.search(ln)
        if m:
            done_note = {"clusters": int(m.group(1)), "cells": int(m.group(2)), "line": n}
    standing = [r for r in labels if r["fate"] == "standing"]
    return {"labels": labels, "standing": len(standing), "standing_cells": sum(r["cells"] for r in standing),
            "released": sum(1 for r in labels if r["fate"] == "released"),
            "dissolved": sum(1 for r in labels if r["fate"] == "dissolved"), "last_done_note": done_note}


def skin_v_watch(view: LogView, t_from: Optional[float]) -> Dict:
    def rel(t: float) -> float:
        return round(t - t_from, 2) if t_from is not None else round(t, 2)

    out: Dict = {"marks": [], "clears": []}
    for n, t, ln in view.iter():
        if t_from is not None and t < t_from:
            continue
        m = SKIN_V_MARK_RE.search(ln)
        if m:
            out["marks"].append({"line": n, "t": rel(t), "cluster": int(m.group("id")),
                                 "anchor": [float(m.group(k)) for k in ("x", "y", "z")]})
            continue
        m = SKIN_V_CLEAR_RE.search(ln)
        if m:
            out["clears"].append({"line": n, "t": rel(t), "cluster": int(m.group("id")), "marks": int(m.group("n")),
                                  "anchor": [float(m.group(k)) for k in ("x", "y", "z")]})
    return out


def unobs_label_region(label: Dict, offset: Sequence[float], flagged: Sequence[Dict],
                       partitions: Optional[Sequence[Sequence[float]]], tol_m: float = UNOBS_TOL_M) -> Optional[List[str]]:
    lo = [label["box_lo"][k] + float(offset[k]) for k in range(2)]
    hi = [label["box_hi"][k] + float(offset[k]) for k in range(2)]
    steps = [max(1, int(round((hi[k] - lo[k]) / RES))) for k in range(2)]
    hit: List[str] = []
    for i in range(steps[0] + 1):
        for j in range(steps[1] + 1):
            p = (lo[0] + (hi[0] - lo[0]) * i / steps[0], lo[1] + (hi[1] - lo[1]) * j / steps[1])
            names = [f["name"] for f in flagged
                     if all(f["bbox_lo"][k] - tol_m <= p[k] <= f["bbox_hi"][k] + tol_m for k in range(2))
                     and not (partitions is not None and DR.separated_by_partition(p, f["bbox_lo"], f["bbox_hi"], partitions))]
            if not names:
                return None
            for nm in names:
                if nm not in hit:
                    hit.append(nm)
    return hit


U3T_DEPTH_M = 0.05
U3T_MATCH_M = 0.006
U3T_FRAME_REACH = 3
_FACES6 = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))

Cell = Tuple[int, int, int]
StateFn = Callable[[Cell], Optional[int]]
Band = Optional[Tuple[float, float]]


class Bands(NamedTuple):
    flight: Band
    gain: Band


DEMO_BANDS = Bands((1.0, 3.5), (1.0, 3.5))

U3T_WHY_BANNER = "no band banner"
U3T_WHY_WORLD = "world SDF unverified"
U3T_WHY_FRAME = "frame not decodable"
U3T_WHY_COMPONENT = "no component"
U3T_WHY_FACES = "face mismatch"
U3T_WHY_NOT_RUN = "U3-T not run"
_U3T_WHY_RANK = (U3T_WHY_FACES, U3T_WHY_COMPONENT, U3T_WHY_FRAME)


def u3t_unverified(why_class: str, why: str) -> Dict:
    return {"status": "UNVERIFIED", "why_class": why_class, "why": why}


def u3t_bands(node_init: Optional[Dict]) -> Tuple[Optional[Bands], Optional[str]]:
    if node_init is None:
        return None, "no planner band banner ('gain_band_mode = ..., flight_band_min_z = ...') in the log"
    mode = int(node_init["gain_band_mode"])
    if mode == 0:
        return Bands(None, None), None
    if mode != 1:
        return None, f"gain_band_mode {mode} (neither 0 nor 1): the planner's bands are unknown"
    lo, hi, mg = (np.float32(node_init[k]) for k in ("flight_band_min_z", "flight_band_max_z", "gain_band_margin_z"))
    return Bands((float(lo), float(hi)), (float(np.float32(lo - mg)), float(np.float32(hi + mg)))), None


def u3t_world_check(world: Dict) -> Optional[str]:
    path, want = world.get("path"), world.get("sha256")
    if not path or not os.path.exists(path):
        return f"the verdict's world SDF is missing ({path})"
    if not want:
        return f"the verdict records no sha256 for the world SDF {path}"
    with open(path, "rb") as fh:
        got = hashlib.sha256(fh.read()).hexdigest()
    return None if got == want else f"the world SDF {path} has sha256 {got[:12]}.., the verdict recorded {want[:12]}.."


def solid_depth(s: "W.Solid", p: Sequence[float]) -> float:
    d = W.distance_to_solid(s, float(p[0]), float(p[1]), float(p[2]))
    if d > 0.0:
        return -d
    dz = s.hz - abs(p[2] - s.cz)
    if s.kind == "box":
        return min(s.hx - abs(p[0] - s.cx), s.hy - abs(p[1] - s.cy), dz)
    return min(s.hx - math.hypot(p[0] - s.cx, p[1] - s.cy), dz)


def deepest_solid(solids: Sequence["W.Solid"], p: Sequence[float]) -> Tuple[float, Optional[str]]:
    best: Tuple[float, Optional[str]] = (-math.inf, None)
    for s in solids:
        d = solid_depth(s, p)
        if d > best[0]:
            best = (d, s.name)
    return best


@functools.lru_cache(maxsize=None)
def _in_band(k: int, band: Band, res: float) -> bool:
    if band is None:
        return True
    cz = (np.float32(k) + np.float32(0.5)) * np.float32(res)
    return bool(np.float32(band[0]) <= cz <= np.float32(band[1]))


def is_frontier_cell(state: StateFn, c: Cell, bands: Bands, res: float = RES) -> bool:
    if state(c) != 1 or not _in_band(c[2], bands.flight, res):
        return False
    return any(state((c[0] + d[0], c[1] + d[1], c[2] + d[2])) == 0 and _in_band(c[2] + d[2], bands.gain, res)
               for d in _FACES6)


def frontier_targets(state: StateFn, cells: Sequence[Cell], bands: Bands, res: float = RES) -> List[Tuple[Cell, Cell]]:
    out = []
    for f in cells:
        for d in _FACES6:
            u = (f[0] + d[0], f[1] + d[1], f[2] + d[2])
            if state(u) == 0 and _in_band(u[2], bands.gain, res):
                out.append((f, u))
    return out


def _matches_label(cells: Sequence[Cell], label: Dict, res: float, tol: float) -> bool:
    if len(cells) != label["cells"]:
        return False
    ctr = [[(c[a] + 0.5) * res for c in cells] for a in range(3)]
    cen = [sum(v) / len(v) for v in ctr]
    return all(abs(cen[a] - label["centroid"][a]) <= tol and abs(min(ctr[a]) - label["box_lo"][a]) <= tol
               and abs(max(ctr[a]) - label["box_hi"][a]) <= tol for a in range(3))


def rebuild_label(label: Dict, state: StateFn, bands: Bands, res: float = RES,
                  tol_m: float = U3T_MATCH_M) -> Tuple[Optional[Dict], Optional[str]]:
    lo = [math.ceil((label["box_lo"][a] - tol_m) / res - 0.5) for a in range(3)]
    hi = [math.floor((label["box_hi"][a] + tol_m) / res - 0.5) for a in range(3)]
    seeds = [(i, j, k) for i in range(lo[0], hi[0] + 1) for j in range(lo[1], hi[1] + 1) for k in range(lo[2], hi[2] + 1)
             if is_frontier_cell(state, (i, j, k), bands, res)]
    seen: set = set()
    why = U3T_WHY_COMPONENT
    for s0 in seeds:
        if s0 in seen:
            continue
        comp: List[Cell] = []
        stack = [s0]
        seen.add(s0)
        while stack:
            c = stack.pop()
            comp.append(c)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nb = (c[0] + dx, c[1] + dy, c[2] + dz)
                        if nb not in seen and is_frontier_cell(state, nb, bands, res):
                            seen.add(nb)
                            stack.append(nb)
        comp.sort()
        parts = [comp] if len(comp) <= label["cells"] else [comp] + DR.split_parts(comp, res=res)
        for k, part in enumerate(parts):
            if not _matches_label(part, label, res, tol_m):
                continue
            targets = frontier_targets(state, part, bands, res)
            if len(targets) == label["faces"]:
                return {"cells": list(part), "targets": targets, "split": k > 0}, None
            why = U3T_WHY_FACES
    return None, why


def label_component(label: Dict, state: StateFn, bands: Bands, res: float = RES,
                    tol_m: float = U3T_MATCH_M) -> Optional[Dict]:
    return rebuild_label(label, state, bands, res, tol_m)[0]


def artefact_reading(component: Dict, offset: Sequence[float], solids: Sequence["W.Solid"],
                     depth_m: float = U3T_DEPTH_M, res: float = RES) -> Dict:
    us = sorted({u for _, u in component["targets"]})
    reads = [deepest_solid(solids, [(u[a] + 0.5) * res + float(offset[a]) for a in range(3)]) for u in us]
    inside = sum(1 for d, _ in reads if d >= depth_m)
    return {"status": "ARTEFACT" if us and inside == len(us) else "NOT-ARTEFACT", "targets": len(us),
            "faces": len(component["targets"]), "inside": inside, "open_air": sum(1 for d, _ in reads if d <= 0.0),
            "depth_m": [round(min(d for d, _ in reads), 4), round(max(d for d, _ in reads), 4)] if reads else None,
            "solids": sorted({nm for d, nm in reads if d > 0.0 and nm is not None})}


def window_state_fn(xyz: np.ndarray, occupied: np.ndarray, origin: Sequence[int], res: float = RES,
                    dims: Tuple[int, int, int] = WINDOW_DIMS) -> StateFn:
    ov = np.asarray(origin, dtype=np.int64)
    loc = np.rint(np.asarray(xyz, dtype=np.float64).reshape(-1, 3) / res - 0.5).astype(np.int64) - ov[None, :]
    if len(loc) and (loc.min() < 0 or np.any(loc.max(axis=0) >= np.asarray(dims))):
        raise ValueError("a published cell lies outside the window")
    grid = np.zeros(dims, dtype=np.uint8)
    grid[loc[:, 0], loc[:, 1], loc[:, 2]] = np.where(np.asarray(occupied, dtype=bool), 2, 1)
    o = [int(v) for v in origin]

    def state(c: Cell) -> Optional[int]:
        r = (c[0] - o[0], c[1] - o[1], c[2] - o[2])
        if not all(0 <= r[a] < dims[a] for a in range(3)):
            return None
        return int(grid[r])
    return state


def label_frame_order(k0: int, n: int, reach: int = U3T_FRAME_REACH) -> List[int]:
    order = [k0]
    for d in range(1, reach + 1):
        order += [k0 - d, k0 + d]
    return [k for k in order if 0 <= k < n]


def u3t_frames_reading(label: Dict, frames: Sequence[Tuple[int, Optional[StateFn]]], bands: Bands,
                       offset: Sequence[float], solids: Sequence["W.Solid"]) -> Tuple[Dict, Optional[int]]:
    seen: Dict[str, int] = {}
    for k, st in frames:
        if st is None:
            seen[U3T_WHY_FRAME] = seen.get(U3T_WHY_FRAME, 0) + 1
            continue
        comp, why = rebuild_label(label, st, bands)
        if comp is not None:
            reading = artefact_reading(comp, offset, solids)
            reading["split"] = comp["split"]
            return reading, k
        seen[why] = seen.get(why, 0) + 1  # type: ignore[index]
    cls = next((w for w in _U3T_WHY_RANK if w in seen), U3T_WHY_FRAME)
    counts = ", ".join(f"{w} {seen[w]}" for w in _U3T_WHY_RANK if w in seen) or "no frame tried"
    return u3t_unverified(cls, f"no bag frame of {len(frames)} round the label line reproduces its component ({counts})"), None


def unobs_artefacts_from_bag(bag_dir: str, ns: str, labels: Sequence[Dict], offset: Sequence[float],
                             solids: Sequence["W.Solid"], recenter_lines: Sequence[int],
                             origins: Sequence[Tuple[int, int, int]], bands: Bands,
                             reach: int = U3T_FRAME_REACH) -> Dict[int, Dict]:
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    db = BagDB(bag_dir)
    topic = f"/{ns}/aether/viz/voxel_grid"
    stamps = db.stamps(topic)
    if not stamps:
        raise FileNotFoundError(f"no {topic} frames in {bag_dir}")
    secs = [v * 1e-9 for v in stamps]
    cache: Dict[Tuple[int, Tuple[int, int, int]], Optional[StateFn]] = {}
    out: Dict[int, Dict] = {}
    for lab in labels:
        guess = tuple(window_at_line(recenter_lines, origins, lab["line"]))
        frames: List[Tuple[int, Optional[StateFn]]] = []
        for k in label_frame_order(bisect.bisect_left(secs, lab["t"]), len(stamps), reach):
            key = (k, guess)
            if key not in cache:
                try:
                    xyz, occ = decode_grid_points(deserialize_message(db.data_at(topic, stamps[k]), PointCloud2))
                    cache[key] = window_state_fn(xyz, occ, origin_voxel_of(xyz, guess))
                except ValueError:
                    cache[key] = None
            frames.append((k, cache[key]))
        reading, used = u3t_frames_reading(lab, frames, bands, offset, solids)
        if used is not None:
            reading.update({"frame_index": used, "frame_dt_s": round(secs[used] - lab["t"], 3)})
        out[lab["line"]] = reading
    return out


UNOBS_VERDICT_FAIL = ("OUTSIDE", "UNVERIFIED")


def _u3t_brief(row: Dict) -> str:
    a = row.get("artefact") or {}
    if row["u3t"] == "NOT-ARTEFACT":
        return (f"NOT-ARTEFACT ({a.get('inside')}/{a.get('targets')} targets >= {U3T_DEPTH_M} m inside a solid, "
                f"{a.get('open_air')} in open air)")
    if row["u3t"] == "UNVERIFIED":
        return f"UNVERIFIED ({row.get('u3t_why')})"
    return row["u3t"]


def unobs_reading(reading: Dict, offset: Optional[Sequence[float]], flagged: Optional[Sequence[Dict]],
                  partitions: Optional[Sequence[Sequence[float]]], tol_m: float = UNOBS_TOL_M,
                  artefacts: Optional[Dict[int, Dict]] = None) -> Dict:
    out = {"labels": [], "outside": [], "unverified": [], "artefact": [], "relaxed": [], "gate": "PASS",
           "why": "no residue labels", "standing": reading["standing"], "standing_cells": reading["standing_cells"],
           "released": reading["released"], "dissolved": reading["dissolved"], "last_done_note": reading["last_done_note"],
           "partition_side": "unknown" if partitions is None else "tested", "u3t": "untested" if artefacts is None else "tested"}
    missing = ("the desk check's flagged regions (--flagged)" if flagged is None else "the frame offset" if offset is None
               else "the world's partitions (the same-side test)" if partitions is None else None)
    for lab in reading["labels"]:
        row = {"cluster": lab["cluster"], "cells": lab["cells"], "faces": lab["faces"], "fate": lab["fate"],
               "inherited_from": lab["inherited_from"], "line": lab["line"]}
        if offset is not None:
            row["centroid_world"] = [round(lab["centroid"][k] + float(offset[k]), 2) for k in range(3)]
            row["box_world"] = [[round(lab["box_lo"][k] + float(offset[k]), 2) for k in range(3)],
                                [round(lab["box_hi"][k] + float(offset[k]), 2) for k in range(3)]]
        if missing is not None:
            row["region"] = "UNVERIFIED"
        else:
            names = unobs_label_region(lab, offset, flagged, partitions, tol_m)  # type: ignore[arg-type]
            row["region"] = "OUTSIDE" if names is None else ", ".join(names)
        a = None if artefacts is None else artefacts.get(lab["line"])
        row["u3t"] = "UNVERIFIED" if a is None else a["status"]
        if a is not None:
            row["artefact"] = dict(a)
        if row["u3t"] == "UNVERIFIED":
            row["u3t_why"] = U3T_WHY_NOT_RUN if a is None else a.get("why_class", U3T_WHY_NOT_RUN)
        if row["region"] not in UNOBS_VERDICT_FAIL:
            row["verdict"] = "IN-REGION"
        elif row["u3t"] == "ARTEFACT":
            row["verdict"] = "ARTEFACT"
        else:
            row["verdict"] = row["region"]
        out["labels"].append(row)
    if not out["labels"]:
        return out
    rows = out["labels"]
    out["outside"] = [r["cluster"] for r in rows if r["verdict"] == "OUTSIDE"]
    out["unverified"] = [r["cluster"] for r in rows if r["verdict"] == "UNVERIFIED"]
    out["artefact"] = [r["cluster"] for r in rows if r["u3t"] == "ARTEFACT"]
    out["relaxed"] = [r["cluster"] for r in rows if r["verdict"] == "ARTEFACT"]

    def u3t_of(verdict: str) -> str:
        return "; ".join(f"{r['cluster']} {_u3t_brief(r)}" for r in rows if r["verdict"] == verdict)

    fails = []
    if out["unverified"]:
        fails.append(f"unverified: residue labels without {missing}: {out['unverified']} (not ARTEFACT -- U3-T: "
                     f"{u3t_of('UNVERIFIED')})")
    if out["outside"]:
        fails.append(f"label(s) outside every flagged region: {out['outside']} (not ARTEFACT -- U3-T: {u3t_of('OUTSIDE')})")
    if fails:
        out["gate"] = "FAIL"
        out["why"] = "; ".join(fails)
        return out
    in_region = [r for r in rows if r["verdict"] == "IN-REGION"]
    also = [r["cluster"] for r in in_region if r["u3t"] == "ARTEFACT"]
    also_txt = f" ({len(also)} also ARTEFACT: {also})" if also else ""
    if not out["relaxed"]:
        out["why"] = f"{len(rows)} label(s), each inside a flagged region{also_txt}"
    else:
        out["why"] = (f"{len(rows)} label(s): {len(in_region)} inside a flagged region{also_txt}, {len(out['relaxed'])} "
                      f"ARTEFACT in no flagged region (every UNKNOWN target >= {U3T_DEPTH_M} m inside a solid, U3-T): "
                      f"{out['relaxed']}")
    return out


def retirements_at_flagged(retired: Sequence[Dict], offset: Optional[Sequence[float]], flagged: Sequence[Dict],
                           partitions: Optional[Sequence[Sequence[float]]], tol_m: float = 1.0) -> List[Dict]:
    if offset is None:
        return []
    out = []
    for r in retired:
        w = [r["approach"][k] + float(offset[k]) for k in range(3)]
        for f in flagged:
            lo, hi = f["bbox_lo"], f["bbox_hi"]
            if not all(lo[k] - tol_m <= w[k] <= hi[k] + tol_m for k in range(3)):
                continue
            if partitions is not None and DR.separated_by_partition(w, lo, hi, partitions):
                continue
            hit = {"cluster": r["cluster"], "reason": r["reason"], "region": f["name"]}
            if partitions is None:
                hit["partition_side"] = "unknown"
            out.append(hit)
            break
    return out


UNOBS_GATE_ROW = "UNOBS: every residue label inside a desk-check flagged region or ARTEFACT (the laundering tripwire, U3 / U3-T)"
UNOBS_ARTEFACT_ROW = "UNOBS: ARTEFACT residue labels -- every UNKNOWN target >= 0.05 m inside a true solid (U3-T, README evidence)"
UNOBS_LIST_ROW = "UNOBS: residue labels (cluster, cells, world centroid / box, flagged region, U3-T reading, verdict, fate)"
UNOBS_COUNT_ROW = "UNOBS: residue standing at the end -- clusters / cells (released / dissolved labels)"
UNOBS_TRAIL_ROW = ("UNOBS-LOG: the verdict trail of each cluster retired at DONE (observable with its witness, doubt with its "
                   "reason, deferred; labels, releases) + the trail's line counts")


def _face_world(f: Sequence[int], u: Sequence[int], offset: Sequence[float], res: float = RES) -> List[float]:
    return [round((f[k] + u[k] + 1) / 2.0 * res + float(offset[k]), 3) for k in range(3)]


def unobs_trail_row(m: Dict) -> Row:
    tr = m.get("unobs_trail")
    gate = UNOBS_TRAIL_ROW
    threshold = ("report (WARN when the last DONE entry leaves retired clusters: each one's trail; INFO otherwise; NA without "
                 "the reading or the entry's UNOBS-LOG note -- a planner predating UNOBS-LOG)")
    if tr is None:
        return Row(gate, threshold, None, "NA")
    counts = {"lines": tr["lines"], "doubt_by_reason": tr["doubt_by_reason"]}
    if tr["reading"] == "no-note":
        last = tr["last_done"]
        return Row(gate, threshold, {**counts, "why": f"the last DONE entry (line {last['line']}) leaves {last['retired']} retired "
                                     "cluster(s) and no UNOBS-LOG note: the planner predates UNOBS-LOG"}, "NA")
    if tr["reading"] == "none":
        return Row(gate, threshold, {**counts, "retired_at_done": []}, "INFO")
    off = m.get("frame_offset")
    clusters = []
    for r in tr["retired_at_done"]:
        trail = []
        for e in r["trail"]:
            e = dict(e)
            if off is not None and "pose" in e:
                e["pose_world"] = [round(e["pose"][k] + float(off[k]), 3) for k in range(3)]
                e["face_world"] = _face_world(e["f"], e["u"], off)
            trail.append(e)
        clusters.append({"cluster": r["cluster"], "last_verdict": r["last_verdict"],
                         "last_through_front": r.get("last_through_front", False), "trail": trail})
    value = {**counts, "retired_at_done": clusters, "note_matches_entry": tr.get("note_matches_entry"),
             "done_entry_line": tr["last_done"]["line"]}
    return Row(gate, threshold, value, "WARN")


UNOBS_DEFERRAL_ROW = ("UNOBS-SLICE: DONE-entry deferrals (the DONE entry waiting for the residue proofs fixed at its first "
                      "call; time-budget watch)")
DEFERRAL_WARN_S = 15.0


def unobs_deferral_row(m: Dict) -> Row:
    tr = m.get("unobs_trail")
    gate = UNOBS_DEFERRAL_ROW
    threshold = (f"report (WARN when an episode spans >= {DEFERRAL_WARN_S:.0f} s -- the time-budget watch; INFO otherwise; NA "
                 "without the trail reading)")
    if tr is None or "done_deferrals" not in tr:
        return Row(gate, threshold, None, "NA")
    eps = tr["done_deferrals"]
    value = {"episodes": len(eps), "entered": sum(1 for e in eps if e["entered"]),
             "max_cycles": max((e["cycles"] for e in eps), default=0),
             "max_span_s": max((e["span_s"] for e in eps), default=0.0),
             "total_span_s": round(sum(e["span_s"] for e in eps), 2),
             "forced_reproofs": sum(len(e["forced"]) for e in eps),
             "deferred_lines": tr.get("done_deferred_lines", 0), "list": eps}
    return Row(gate, threshold, value, "WARN" if value["max_span_s"] >= DEFERRAL_WARN_S else "INFO")


def _unobs_reading_of(m: Dict) -> Dict:
    u = m.get("unobs")
    if u is None:
        u = unobs_reading(m.get("unobs_labels") or {"labels": [], "standing": 0, "standing_cells": 0, "released": 0,
                                                    "dissolved": 0, "last_done_note": None},
                          m.get("frame_offset"), None, m.get("partitions"), artefacts=m.get("unobs_artefacts"))
    return u


SKIN_V_ROW = ("SKIN-V (U3-V): residue labels placed or held after an UNSEEN dwell (each one's best VIS bar score, U3-T "
              "reading and tripwire verdict) + the region marks / clears")


def skin_v_row(m: Dict) -> Row:
    labs = (m.get("unobs_labels") or {"labels": []})["labels"]
    sw = m.get("skin_v_watch")
    threshold = ("watch (U3-V: after an UNSEEN dwell at its region a cluster is residue only if no reachable flyable pose "
                 "both passes the VIS bar -- >= 8 of 16 sampled members seen -- and images a face; WARN when any label is "
                 "proved or held under the bar: its best bar score and U3-T reading -- ARTEFACT or IN-REGION, else the "
                 "tripwire FAILs; INFO when none; NA without the readings)")
    if sw is None:
        return Row(SKIN_V_ROW, threshold, None, "NA")
    by_line = {r["line"]: r for r in _unobs_reading_of(m)["labels"]}
    rows = []
    for lab in labs:
        bar = lab.get("u3v")
        holds = lab.get("holds") or []
        bar_holds = [h for h in holds if h["rule"] == "U3-V"]
        if bar is None and not bar_holds:
            continue
        reading = bar_holds[-1]["u3v"] if bar_holds else bar
        last_bar = bar_holds[-1]["line"] if bar_holds else lab["line"]
        again = [h["line"] for h in holds if h["rule"] == "U3" and h["line"] > last_bar]
        r = by_line.get(lab["line"], {})
        row = {"cluster": lab["cluster"], "line": lab["line"], "cells": lab["cells"],
               "basis": "label" if bar is not None else "hold", "held_under_bar": [h["line"] for h in bar_holds],
               "best_bar_score": None if reading is None else f"{reading['best']} of {reading['sampled']}",
               "poses_passing": None if reading is None else reading["passing"],
               "u3_letter_again": again[0] if again else None, "fate": lab["fate"],
               "region": r.get("region"), "u3t": r.get("u3t"), "verdict": r.get("verdict")}
        if r.get("u3t") == "UNVERIFIED":
            row["u3t_why"] = r.get("u3t_why")
        if r.get("centroid_world") is not None:
            row["centroid_world"] = r["centroid_world"]
        rows.append(row)
    value = {"labels": rows, "marks": len(sw["marks"]), "clears": len(sw["clears"]),
             "marked_clusters": sorted({k["cluster"] for k in sw["marks"]})}
    return Row(SKIN_V_ROW, threshold, value, "WARN" if rows else "INFO")


def unobs_rows(m: Dict) -> List[Row]:
    u = _unobs_reading_of(m)
    arts = [{"cluster": r["cluster"], "line": r["line"], "verdict": r["verdict"], "region": r["region"],
             "targets": r["artefact"]["targets"], "faces": r["artefact"]["faces"], "depth_m": r["artefact"]["depth_m"],
             "solids": r["artefact"]["solids"], "box_world": r.get("box_world")}
            for r in u["labels"] if r.get("u3t") == "ARTEFACT"]
    if arts:
        art_value: object = arts
        art_status = "WARN"
    elif u["labels"] and u.get("u3t", "untested") == "untested":
        art_value = f"U3-T not run: {m.get('unobs_artefacts_error') or 'no artefact readings'}"
        art_status = "NA"
    else:
        art_value, art_status = [], "INFO"
    return [
        Row(UNOBS_GATE_ROW,
            "every label's member-centre box within 1.0 m (xy) of a flagged region's box AND on its side of every partition "
            "(done_reachability --json via --flagged) -- or, outside every region, ARTEFACT (U3-T: its frontier component "
            "rebuilt from the bag frame at its label line under the flight's banner bands, EVERY UNKNOWN target >= 0.05 m "
            "inside a solid of the SDF the verdict hashed, world = map + offset); any other label FAILS (one without "
            "--flagged, the frame offset or the partitions, and not ARTEFACT, FAILS closed; a label U3-T cannot read is "
            "UNVERIFIED -- its reason class in the why -- never ARTEFACT)",
            u["why"], u["gate"]),
        Row(UNOBS_ARTEFACT_ROW,
            "report (WARN when any: EVERY label U3-T reads ARTEFACT -- it hides no open air -- with its verdict: ARTEFACT "
            "= in no flagged region, passed by U3-T; IN-REGION = the region rule passed it first; NA when labels exist "
            "but U3-T never ran -- the cause shown)", art_value, art_status),
        Row(UNOBS_LIST_ROW, "report (WARN when any label exists)", u["labels"], "WARN" if u["labels"] else "INFO"),
        Row(UNOBS_COUNT_ROW, "report (WARN past 0)", [u["standing"], u["standing_cells"], u["released"], u["dissolved"]],
            "WARN" if u["standing"] else "INFO"),
        unobs_trail_row(m),
        unobs_deferral_row(m),
    ]


def h2_rows(m: Dict) -> List[Row]:
    done = m.get("done") or {}
    rooms = m.get("rooms_entered")
    c600 = _cov(m, "t+600")
    fin = m.get("coverage_final_pct")
    niw = m.get("never_in_window") or {}
    by_room = niw.get("by_room") or {}
    gap_rooms = {r: v["pct_of_room"] for r, v in by_room.items() if v["never_in_window"] > 0}
    horizon_status = "INFO" if not gap_rooms else ("WARN" if done.get("entries") else "INFO")
    dw = m.get("dwell_watch")
    lg = m.get("ledger_watch")
    gp = m.get("gridpath_watch")
    rs = m.get("reselect_watch")
    gw = m.get("graph_watch")
    return [
        Row("D: 0 contacts and 0 trigger-2 hits", "== 0 / == 0", [m.get("contacts"), m["trigger2"]["hits"]],
            _ok(None if m.get("contacts") is None else (m["contacts"] == 0 and m["trigger2"]["hits"] == 0))),
        Row("C: 4/4 rooms", "4", None if rooms is None else len(rooms), _ok(None if rooms is None else len(rooms) >= 4)),
        Row("B: coverage at t+600", ">= 70 %", c600, _ok(None if c600 is None else c600 >= 70.0)),
        Row("B: final coverage", ">= 90 %", fin, _ok(None if fin is None else fin >= 90.0)),
        Row("A: stops on its own (DONE held >= 60 s)", "criterion A", done, _ok(done.get("passed"))),
        Row("never-in-any-window denominator per room",
            "branch: a DONE entry with a room never windowed -> window-horizon gap (S3-5's horizon "
            "frontier is in force: read the room's horizon clusters -- never minted, or retired)", gap_rooms, horizon_status),
        Row("retired at a desk-check-flagged region",
            "branch: any -> U3 (else retired > 0 -> C-OPT-C); an approach within 1.0 m of a flagged box AND on its side "
            "of every partition (the H1b'' ruling)",
            m.get("retired_at_flagged"), "NA" if m.get("retired_at_flagged") is None else ("WARN" if m["retired_at_flagged"] else "INFO")),
        *unobs_rows(m),
        skin_v_row(m),
        Row(DW_ROW,
            "watch (S3-8: an arrival dwells 2.0 s at its goal facing the cluster -- counted while the vehicle yaw is "
            "within 36 deg of the cluster's bearing, at most 2.0 s + pi s -- one visit at its end, none if it "
            "dissolves; a selection whose goal is within arrival_radius dwells at once (no route, no brake); a "
            "goal is a VIEWPOINT when the approach and every fallback are shell-blocked; S3-8 VIS: every goal must "
            "see >= 8 of 16 sampled members, and the dwell clock starts only on a cycle with the yaw AND a member "
            "in the camera's view from the drone's cell -- a dwell whose bound comes first is UNSEEN: no visit, one "
            "S3-9 stall; "
            "read: the dwells, how they ended, the re-mints they rode, the most on one cluster id (arrivals per "
            "REGION are S3-9's), the viewpoint goals and the least sampled fraction one saw, the approaches out of "
            "view, the out-of-view retirements; WARN: a dwell completed at its bound, a dwell that held the pose, "
            "an unseen dwell, an out-of-view retirement, a dwell unfinished at the log's end)",
            dw, "NA" if dw is None else ("WARN" if dw.get("warn") else "INFO")),
        Row(LG_ROW,
            "watch (S3-9 LEDGER: a dwell's visit is recorded on the cluster's REGION -- its approach, matched within "
            "1.5 m -- and carried across re-mints; 3 arrivals RETIRE the region, a backstop, never acceptance evidence; "
            "3 S3-6 stalls on a stall region since its last arrival lifetime-skip it, and 10 rankings that skip it "
            "retire it (every later mint born retired); read: the arrivals per region, the retired clusters never "
            "arrived at (pooled by the 1.5 m region); WARN: a region retired or stall-capped -- a region that needs 3+ "
            "arrivals is a reach defect (S3-8 / C-OPT-C), never a reason to raise max_cluster_visits)",
            lg, "NA" if lg is None else ("WARN" if lg.get("warn") else "INFO")),
        Row(GP_ROW,
            "watch (C-OPT-C GRIDPATH: a cluster with no straight hop from any examined node is reached by a bounded "
            "2.5D grid path -- observed FREE, corridor-clear at R, in band, <= 3 waypoints -- from an anchor to its "
            "approach, a fallback or a viewpoint; a reached waypoint whose leg ahead is refused, or whose hand-over "
            "TURNSTOP refuses at speed, is HELD (never braked; the route kept); a ranking's grid-path budget defers "
            "searches past it -- neutral, served first next ranking; read: the selections by goal, the holds, the "
            "deferrals; WARN: a brake on a final-approach waypoint, a re-route on a banned one)",
            gp, "NA" if gp is None else ("WARN" if gp.get("warn") else "INFO")),
        Row(RL_ROW,
            "watch (RESELECT-LEAVE, ruling F1: a re-selection forced ONLY by a brake before a turn, or only by bans / "
            "rings, that LEAVES the route's cluster -- another cluster selected, or Unroutable -- refunds that cluster's "
            "last counted selection on the cause's budget, shared with its uncounted re-selections, at most 3 since its "
            "last arrival; a segment / dissolution / stall / gain-exit / UNSEEN leave still counts; read: every RESELECT_CAP "
            "backstop with the counted attempts it ended, by how each attempt's route ended (the leave cause), the refunds "
            "by cause and per lineage, the reader's count cross-check; WARN: a backstop, a count mismatch)",
            rs, "NA" if rs is None else ("WARN" if rs.get("warn") else "INFO")),
        Row(CB_ROW,
            "watch (CHAIN-BRIDGE, ruling G2: a 5 m node minted where the flown path's attachment is not visible is "
            "joined to it by a bounded grid path -- observed FREE, corridor-clear, in band, within 12 m, at most 3 legs, "
            "each clear both ways through observed FREE -- through planner-placed nodes; with none on that grid it is "
            "'broken' and the graph splits there (COMPONENT-NEUTRAL bounds the retirement cost); a severed flown "
            "edge's ends get the same search once; read: every gap and every sever's search, bridged or not; WARN: "
            "a broken gap, an unbridged sever)",
            None if gw is None else {"bridged": gw.get("chain_bridged", []), "broken": gw.get("chain_broken", []),
                                     "sever_bridged": gw.get("sever_bridged", []),
                                     "sever_unbridged": gw.get("sever_unbridged", [])},
            "NA" if gw is None else ("WARN" if gw.get("chain_broken") or gw.get("sever_unbridged") else "INFO")),
    ]


GATE_SETS = {"H1": h1_rows, "H1b": h1b_rows, "H2": h2_rows}


def render_markdown(results: Sequence[Dict], gates: Sequence[str]) -> str:
    out: List[str] = []
    for g in gates:
        runs = [r for r in results]
        out.append(f"## {g}")
        out.append("| gate | threshold | " + " | ".join(r["run"] for r in runs) + " |")
        out.append("|---|---|" + "---|" * len(runs))
        tables = [r["gates"][g] for r in runs]
        for i, row in enumerate(tables[0]):
            cells = [f"{json.dumps(t[i]['value'], default=str)} {t[i]['status']}" for t in tables]
            out.append(f"| {row['gate']} | {row['threshold']} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PATH_TO_BAR program gates (outside the frozen judge)")
    ap.add_argument("run_dirs", nargs="+")
    ap.add_argument("--gates", default="H1,H1b,H2")
    ap.add_argument("--json", default=None)
    ap.add_argument("--no-bag", action="store_true", help="skip the bag coverage rows (no ROS needed)")
    ap.add_argument("--ns", default="drone_1")
    ap.add_argument("--flagged", default=None, help="done_reachability --json output: classify retirements against its flagged regions (H2 U3 branch)")
    args = ap.parse_args(argv)
    flagged = None
    if args.flagged:
        census = json.load(open(args.flagged)).get("census") or {}
        flagged = census.get("flagged_regions")
        if flagged is None:
            ap.error(f"{args.flagged}: no census.flagged_regions")
    gates = [g for g in args.gates.split(",") if g]
    for g in gates:
        if g not in GATE_SETS:
            ap.error(f"unknown gate set {g!r} (known: {sorted(GATE_SETS)})")
    results = []
    for d in args.run_dirs:
        m = run_metrics(d, use_bag=not args.no_bag, ns=args.ns)
        if flagged is not None:
            m["retired_at_flagged"] = retirements_at_flagged(m["retirements"], m.get("frame_offset"), flagged, m.get("partitions"))
        m["unobs"] = unobs_reading(m["unobs_labels"], m.get("frame_offset"), flagged, m.get("partitions"),
                                   artefacts=m.get("unobs_artefacts"))
        m["gates"] = {g: [row.as_dict() for row in GATE_SETS[g](m)] for g in gates}
        results.append(m)
    sys.stdout.write(render_markdown(results, gates) + "\n")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
