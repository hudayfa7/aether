# SPDX-License-Identifier: Apache-2.0
"""The Plan line's committed suffix and new log lines must fit the launch-log parser."""
from aether_harness.verdict import launchlog

_PARENT = (
    "[exploration_node-5] [AETHER] Plan[Local]: pos=(1.00, -2.00, 1.50) → "
    "target=(4.25, 0.50, 2.00) yaw=0.12 gain=321 streak=2 (of 500 candidates)"
)
_HELD = _PARENT + " committed=1.23"
_NONE = _PARENT + " committed=none"

_NEW_LINES = [
    "[exploration_node-5] [AETHER] LOCAL: commit released (pilot refused) "
    "target=(4.10, 0.10, 2.05) after 1.05 s at 3.20 m — ring-suppressed 10 s",
    "[exploration_node-5] [AETHER] LOCAL: commit released (stalled) "
    "target=(4.10, 0.10, 2.05) after 3.15 s at 4.00 m — ring-suppressed 10 s "
    "(stall abandon 2/3)",
    "[exploration_node-5] [AETHER] LOCAL: commit released (stalled) "
    "target=(4.10, 0.10, 2.05) after 6.32 s at 4.00 m — ring-suppressed 10 s "
    "(stall abandon 1/3); pivot pause 6.32 s (cap 3.0 s: lapsed)",
    "[exploration_node-5] [AETHER] LOCAL: commit released (arrived) "
    "target=(4.10, 0.10, 2.05) after 4.20 s at 0.80 m",
    "[exploration_node-5] [AETHER] WARN: local commit stalled — 3 stall abandons "
    "this LOCAL episode (cap 3); LOCAL treated as all-blocked (best_gain 0) until "
    "a mode transition",
    "[exploration_node-5] [AETHER] LOCAL stall clock armed: liftoff at "
    "pos=(0.74, 0.57, 2.09) — >= 0.5 m xy from the first pose, inside the "
    "flight band",
    "[exploration_node-5] [AETHER] STALL heading gate: floor=60.0 deg — the LOCAL "
    "stall clock pauses while |bearing(pos→committed target) − yaw| >= floor "
    "(shared with the pilot via the launch)",
    "[pilot_node-4] [INFO] [1785750424.140343403] [aether_pilot_drone_1]: target "
    "refusal published: ENU=(4.10,0.10,2.05) cause=held-target-invalidated",
    "[pilot_node-4] [INFO] [1785750424.140343403] [aether_pilot_drone_1]: target "
    "refusal published: ENU=(4.10,0.10,2.05) cause=target-cell-rejected",
    "[pilot_node-4] [INFO] [1785750424.140343403] [aether_pilot_drone_1]: target "
    "refusal published: ENU=(4.10,0.10,2.05) cause=path-blocked",
    "[exploration_node-5] [INFO] [1785750424.140343403] "
    "[drone_1.aether_exploration]: target refusal unmatched (rc=0): "
    "(4.10, 0.10, 2.05) names no live LOCAL commitment (unmatched=4)",
]


def test_frozen_plan_re_parses_the_suffixed_line_to_the_same_groups():
    parent = launchlog.PLAN_RE.search(_PARENT)
    assert parent is not None
    for line in (_HELD, _NONE):
        m = launchlog.PLAN_RE.search(line)
        assert m is not None, line
        assert m.groups() == parent.groups(), line


def test_the_analyzer_reads_suffixed_plan_lines_exactly_like_the_parent_lines():
    a_parent = launchlog.analyze_launch_lines([_PARENT, _PARENT])
    a_r5c6 = launchlog.analyze_launch_lines([_HELD, _NONE])
    assert len(a_r5c6.plans) == len(a_parent.plans) == 2
    for p, q in zip(a_parent.plans, a_r5c6.plans):
        assert (q.mode, q.pos, q.target, q.yaw, q.gain, q.streak) == (
            p.mode, p.pos, p.target, p.yaw, p.gain, p.streak
        )
    assert a_r5c6.counts["plan_local"] == a_parent.counts["plan_local"] == 2


def test_no_frozen_pattern_claims_a_new_r5c6_line():
    # Private patterns parse line structure and match every line by design.
    frozen = {
        name: getattr(launchlog, name)
        for name in dir(launchlog)
        if name.endswith("_RE")
        and not name.startswith("_")
        and hasattr(getattr(launchlog, name), "search")
    }
    for name in ("PLAN_RE", "INVAL_RE", "BLOCK_RE", "REJECT_RE", "ACCEPT_RE",
                 "ALL_BLOCKED_RE", "BACKSTOP_RE", "ROUTE_INVAL_RE", "GOVERNED_RE"):
        assert name in frozen, name
    for line in _NEW_LINES:
        claimed = [name for name, rx in frozen.items() if rx.search(line)]
        assert claimed == [], (line, claimed)
    a = launchlog.analyze_launch_lines(_NEW_LINES)
    assert a.plans == []
