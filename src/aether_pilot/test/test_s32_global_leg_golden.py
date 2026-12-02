# SPDX-License-Identifier: Apache-2.0
"""Checks the planner's recorded GLOBAL legs against the pilot's own corridor rule."""
import json
import os
import struct

from aether_pilot.safety import (
    K_DILATION_EXEMPT_CELLS,
    R_DILATION_CELLS,
    first_blocking_cell,
    is_path_safe,
)

TESTDATA = os.path.normpath(
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        os.pardir,
        os.pardir,
        "aether_core",
        "testdata",
    )
)
BLOCKS = 4
SCENARIOS = 1000
WINDOW = (60, 60, 12)


def _golden(block):
    path = os.path.join(TESTDATA, "s32_global_leg_golden_%d.json" % block)
    with open(path) as f:
        return json.load(f)


def _f32(v):
    return struct.unpack("<f", struct.pack("<f", float(v)))[0]


def _xyz(row, start):
    return tuple(_f32(row[start + k]) for k in range(3))


def _in_window(cell):
    return all(0 <= cell[k] < WINDOW[k] for k in range(3))


def _world(case, n_phantoms):
    occ = set()
    for b in case["boxes"]:
        for x in range(b[0], b[3] + 1):
            for y in range(b[1], b[4] + 1):
                for z in range(b[2], b[5] + 1):
                    occ.add((x, y, z))
    for c in case["phantoms"][:n_phantoms]:
        occ.add(tuple(c))
    assert all(_in_window(c) for c in occ), "seed %d: an OCC cell off-window" % case["seed"]
    return occ


def _cases():
    for block in range(BLOCKS):
        g = _golden(block)
        for case in g["cases"]:
            yield g, case


def test_golden_header_is_the_pilot_default_policy():
    seeds = []
    for block in range(BLOCKS):
        g = _golden(block)
        assert g["schema"] == "aether-s32-global-leg-golden/1"
        assert g["block"] == block and g["blocks"] == BLOCKS
        assert g["resolution"] == 0.2
        assert g["r_cells"] == R_DILATION_CELLS
        assert g["k_cells"] == K_DILATION_EXEMPT_CELLS
        assert g["scenarios"] == len(g["cases"]) == SCENARIOS // BLOCKS
        seeds.extend(c["seed"] for c in g["cases"])
    assert seeds == list(range(SCENARIOS)), "the 1000 seeds, each once"


def test_every_emitted_global_leg_is_clear_under_the_pilot_rule():
    legs = pop_legs = 0
    for g, case in _cases():
        worlds = {}
        for row in case["legs"]:
            n = row[0]
            if n not in worlds:
                worlds[n] = _world(case, n)
            drone, target = _xyz(row, 1), _xyz(row, 4)
            cell = first_blocking_cell(
                drone, target, g["resolution"], worlds[n], g["r_cells"], g["k_cells"]
            )
            assert cell is None, "seed %d: emitted %r -> %r refused at %r" % (
                case["seed"], drone, target, cell)
            assert is_path_safe(
                drone, target, g["resolution"], worlds[n], True, 0.0,
                r_cells=g["r_cells"], k_cells=g["k_cells"],
            )
            legs += 1
            pop_legs += row[7]
    assert legs >= 2000, legs
    assert pop_legs >= 600, pop_legs


def test_every_control_leg_names_the_cores_blocking_cell():
    controls = 0
    for g, case in _cases():
        for row in case["controls"]:
            occ = _world(case, row[0])
            drone, nxt = _xyz(row, 1), _xyz(row, 4)
            want = tuple(row[7:10])
            got = first_blocking_cell(
                drone, nxt, g["resolution"], occ, g["r_cells"], g["k_cells"]
            )
            assert got == want, "seed %d: control %r -> %r: pilot %r, core %r" % (
                case["seed"], drone, nxt, got, want)
            controls += 1
    assert controls >= 300, controls


def test_golden_totals_are_non_vacuous():
    totals = [_golden(b)["totals"] for b in range(BLOCKS)]
    assert sum(t["emissions"] for t in totals) >= 3600
    assert sum(t["pop_case_emissions"] for t in totals) >= 600
    assert sum(t["controls"] for t in totals) >= 300
