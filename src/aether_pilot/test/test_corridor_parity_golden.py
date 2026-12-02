# SPDX-License-Identifier: Apache-2.0
"""Pilot-generated golden the Rust corridor rule must match; run this file to regenerate."""
import json
import math
import os
import random

from aether_pilot.safety import (
    K_DILATION_EXEMPT_CELLS,
    R_DILATION_CELLS,
    first_blocking_cell,
    is_path_safe,
    segment_supercover_cells,
    world_to_voxel_cell,
)

GOLDEN_PATH = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        os.pardir,
        os.pardir,
        "aether_core",
        "testdata",
        "corridor_parity_golden.json",
    )
)

SEED = 20260929
RANDOM_CASES = 200
# Cases must fit this window: the Rust core reads cells outside it as free.
WINDOW_ORIGIN_M = (-20.0, -20.0, -5.0)
WINDOW_SIZE_M = (40.0, 40.0, 10.0)
POLICIES = ((2, 2.0), (0, 0.0), (1, 2.0), (3, 2.0), (2, 0.0), (2, 3.0))


def _q(x):
    """Quantise to 1/1024 m -- exactly representable in f32 AND f64."""
    return round(x * 1024.0) / 1024.0


def _in_window(cell, res):
    for axis in range(3):
        lo = int(math.floor(WINDOW_ORIGIN_M[axis] / res + 0.5))
        n = int(round(WINDOW_SIZE_M[axis] / res))
        if cell[axis] < lo or cell[axis] >= lo + n:
            return False
    return True


def _case(name, res, start, target, occupied):
    occ = sorted({tuple(int(v) for v in c) for c in occupied})
    for c in occ:
        assert _in_window(c, res), f"{name}: occupied {c} outside the window"
    for p in (start, target):
        assert _in_window(world_to_voxel_cell(p, res), res), f"{name}: endpoint {p} outside"
    occ_set = set(occ)
    verdicts = []
    for r, k in POLICIES:
        named = first_blocking_cell(start, target, res, occ_set, r_cells=r, k_cells=k)
        assert (named is None) is is_path_safe(
            start, target, res, occ_set, True, 0.0, 5.0, r_cells=r, k_cells=k
        ), f"{name}: None-iff-clear parity broke at R={r} K={k}"
        verdicts.append(None if named is None else list(named))
    return {
        "name": name,
        "resolution": res,
        "start": [float(v) for v in start],
        "target": [float(v) for v in target],
        "occupied": [list(c) for c in occ],
        "first_block": verdicts,
    }


def _hand_picked():
    cases = []
    res = 0.2
    wall = [
        (ix, iy, iz) for ix in (-14, -13) for iy in range(-37, -27) for iz in range(10, 18)
    ]
    pose = (-3.0078125, -6.3515625, 2.8671875)
    cases.append(_case("self_target_wall_pinned", res, pose, pose, wall))
    hop = (-3.0097656, -6.3593750, 2.8593750)
    hop = tuple(_q(v) for v in hop)
    assert world_to_voxel_cell(hop, res) == world_to_voxel_cell(pose, res)
    cases.append(_case("same_cell_hop_wall_pinned", res, pose, hop, wall))
    cases.append(
        _case("start_hug_in_shadow_target", res, pose, (-2.9501953125, -6.349609375, 2.869140625), wall)
    )
    cases.append(_case("exact_lattice_endpoints_clear", res, (1.0, 1.0, 1.0), (3.0, 2.0, 1.0), []))
    cases.append(
        _case("exact_lattice_endpoints_shell", res, (1.0, 1.0, 1.0), (3.0, 2.0, 1.0), [(11, 7, 5)])
    )
    # Endpoints on cell planes catch a port that divides by an f32 res or offsets by the origin.
    corner = (1.0, 1.0, 1.0)
    cases.append(_case("lattice_start_occupied_own_cell", res, corner, (3.0, 1.5, 1.0), [(5, 5, 5)]))
    cases.append(_case("lattice_start_occupied_tie_cell", res, corner, (3.0, 1.5, 1.0), [(4, 4, 4)]))
    cases.append(
        _case("lattice_target_anchor_sub_k_hop", res, (2.875, 1.875, 0.875), (3.0, 2.0, 1.0), [(17, 10, 5)])
    )
    cases.append(_case("occupied_start_cell_escape", res, (0.5, 0.5, 1.5), (2.5, 0.5, 1.5), [(2, 2, 7)]))
    cases.append(_case("occupied_target_cell", res, (0.5, 0.5, 1.5), (2.5, 0.5, 1.5), [(12, 2, 7)]))
    cases.append(_case("d3_boundary_wall_010", res, (0.099609375, 0.099609375, 0.099609375), (1.900390625, 0.099609375, 0.099609375), [(0, 1, 0)]))
    cases.append(_case("d3_boundary_wall_110", res, (0.099609375, 0.099609375, 0.099609375), (1.900390625, 0.099609375, 0.099609375), [(1, 1, 0)]))
    door = [
        (4, iy, iz) for iy in range(-20, 21) for iz in range(0, 16) if not (0 <= iy <= 14)
    ]
    for tag, s, t in (
        ("d5_centre", (0.099609375, 1.5, 1.099609375), (1.900390625, 1.5, 1.099609375)),
        ("d5_oblique", (0.099609375, 0.7001953125, 0.900390625), (1.900390625, 2.2998046875, 1.2998046875)),
        ("d5_minimal_iy2", (0.099609375, 0.4501953125, 1.099609375), (1.900390625, 0.4501953125, 1.099609375)),
        ("d5_one_in_iy1", (0.099609375, 0.2998046875, 1.099609375), (1.900390625, 0.2998046875, 1.099609375)),
        ("d5_jamb_iy0", (0.099609375, 0.099609375, 1.099609375), (1.900390625, 0.099609375, 1.099609375)),
    ):
        cases.append(_case(tag, res, s, t, door))
    res5 = 0.5
    cases.append(_case("b1_negative_x_walk", res5, (2.25, 0.25, 0.25), (-1.75, 0.25, 0.25), [(1, 0, 0), (-3, 0, 0)]))
    cases.append(_case("b6_corner_tie", res5, (0.25, 0.25, 0.25), (0.75, 0.75, 0.25), [(1, 0, 0), (0, 1, 0)]))
    cases.append(_case("b7_descent_upper_slab_first", res5, (0.25, 0.25, 4.25), (0.25, 0.25, 0.25), [(0, 0, 5), (0, 0, 2)]))
    door5 = [(4, iy, iz) for iy in range(-6, 7) for iz in range(0, 9) if (4, iy, iz) != (4, 2, 4)]
    for dy_tag, dy in (("0", 0.0), ("p", 2.0**-30), ("m", -(2.0**-30))):
        cases.append(_case(f"u6_corner_squeeze_{dy_tag}", res5, (1.0, 0.0 + dy, 2.25), (3.0, 2.0 + dy, 2.25), door5))
    cases.append(_case("n1_dilation_names_rim", res5, (0.25, 1.25, 2.25), (4.25, 1.25, 2.25), door5))
    chain = (
        ((-3.008, -6.352, 2.867), (-8.3, -9.7, 2.3), (-37, -42, 10)),
        ((-3.332, -6.393, 2.886), (-2.95, -11.66, 1.46), (-14, -44, 9)),
        ((-3.197, -6.347, 2.936), (-7.63, -10.28, 1.47), (-36, -46, 7)),
        ((-6.21, -17.279, 2.445), (-12.97, -18.89, 3.27), (-55, -95, 13)),
        ((-8.186, -17.326, 2.41), (-12.06, -19.2, 3.45), (-52, -94, 12)),
        ((-14.423, -12.608, 2.275), (-15.36, -10.37, 2.73), (-73, -55, 10)),
        ((-13.176, -11.645, 1.189), (-15.62, -15.57, 2.7), (-81, -76, 11)),
        ((-14.903, -16.606, 1.897), (-15.86, -15.49, 3.42), (-79, -84, 9)),
    )
    for i, (s, t, occ) in enumerate(chain):
        cases.append(_case(f"run5_contact_chain_{i}", res, tuple(_q(v) for v in s), tuple(_q(v) for v in t), [occ]))
    return cases


def _random_cases(rng):
    cases = []
    res = 0.2
    for i in range(RANDOM_CASES):
        start = (_q(rng.uniform(-6.0, 6.0)), _q(rng.uniform(-6.0, 6.0)), _q(rng.uniform(0.4, 3.6)))
        length = rng.choice((0.0, 0.15, 0.35, 0.8)) if i % 10 == 0 else rng.uniform(0.3, 6.0)
        u = (rng.gauss(0, 1), rng.gauss(0, 1), rng.gauss(0, 1) * 0.35)
        n = math.sqrt(sum(v * v for v in u)) or 1.0
        target = tuple(_q(start[a] + u[a] / n * length) for a in range(3))
        target = (target[0], target[1], _q(min(3.8, max(0.3, target[2]))))
        traversed = sorted(segment_supercover_cells(start, target, res))
        occ = set()
        for _ in range(rng.choice((0, 1, 1, 2, 3, 5, 8, 12))):
            c = rng.choice(traversed)
            off = (rng.randint(-3, 3), rng.randint(-3, 3), rng.randint(-3, 3))
            occ.add((c[0] + off[0], c[1] + off[1], c[2] + off[2]))
        if i % 7 == 3 and traversed:
            c = traversed[-1]
            for k in range(-2, 3):
                occ.add((c[0] + 2, c[1] + k, c[2]))
        cases.append(_case(f"random_{i}", res, start, target, occ))
    return cases


def _generate():
    rng = random.Random(SEED)
    cases = _hand_picked() + _random_cases(rng)
    return {
        "schema": "aether corridor parity golden v1",
        "emitter": "aether_pilot.safety.first_blocking_cell",
        "seed": SEED,
        "defaults": {"clearance_cells": R_DILATION_CELLS, "start_exempt_cells": K_DILATION_EXEMPT_CELLS},
        "policies": [[r, k] for r, k in POLICIES],
        "window": {"origin_m": list(WINDOW_ORIGIN_M), "size_m": list(WINDOW_SIZE_M)},
        "cases": cases,
    }


def _dumps(golden):
    return json.dumps(golden, indent=1, sort_keys=True) + "\n"


def test_golden_policy_zero_is_the_demo_default():
    assert POLICIES[0] == (R_DILATION_CELLS, K_DILATION_EXEMPT_CELLS) == (2, 2.0)


def test_golden_file_is_the_pilots_live_output():
    assert os.path.exists(GOLDEN_PATH), f"golden missing at {GOLDEN_PATH} -- run this module to emit it"
    with open(GOLDEN_PATH, "r", encoding="utf-8") as fh:
        committed = fh.read()
    assert committed == _dumps(_generate()), (
        "committed corridor golden differs from the pilot's live output -- "
        "either the rule changed (regenerate + re-run the Rust parity test) "
        "or the file was hand-edited"
    )


def test_golden_corpus_is_non_vacuous():
    golden = _generate()
    clear = pierced = dilation_only = 0
    for case in golden["cases"]:
        res = case["resolution"]
        start, target = tuple(case["start"]), tuple(case["target"])
        path = segment_supercover_cells(start, target, res)
        path.discard(world_to_voxel_cell(start, res))
        default, undilated = case["first_block"][0], case["first_block"][1]
        if default is None:
            clear += 1
            assert undilated is None
        elif tuple(default) in path:
            pierced += 1
            assert undilated == default, case["name"]
        else:
            dilation_only += 1
            assert undilated is None, case["name"]
    assert clear >= 30 and pierced >= 30 and dilation_only >= 30, (clear, pierced, dilation_only)
    chain = [c for c in golden["cases"] if c["name"].startswith("run5_contact_chain_")]
    assert len(chain) == 8
    for case in chain:
        assert case["first_block"][0] == case["occupied"][0] and case["first_block"][1] is None


if __name__ == "__main__":
    os.makedirs(os.path.dirname(GOLDEN_PATH), exist_ok=True)
    with open(GOLDEN_PATH, "w", encoding="utf-8") as fh:
        fh.write(_dumps(_generate()))
    print(f"wrote {GOLDEN_PATH}")
