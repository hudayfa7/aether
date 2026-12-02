# SPDX-License-Identifier: Apache-2.0
"""Tests for aether_pilot.latch: printed position keys and the takeoff floor slab."""
import random

import pytest

from aether_pilot.latch import (
    ASCENT_FLOOR_CAPTURE_MAX_CELL_Z,
    ASCENT_FLOOR_Z_MARGIN_CELLS,
    ascent_floor_footprint_cells,
    ascent_floor_takeoff_cell,
    floor_slab_cells,
    printed_triple,
    without_ascent_floor_slab,
)
from aether_pilot.safety import (
    BRAKE_PROBE_CAP_M,
    R_DILATION_CELLS,
    VOXEL_RESOLUTION,
    braking_probe_end,
    is_braking_path_safe,
    is_path_safe,
)


def _judge_same(a, b):
    pa = [float(f"{c:.2f}") for c in a]
    pb = [float(f"{c:.2f}") for c in b]
    return all(abs(pa[k] - pb[k]) < 0.005 for k in range(3))


def test_printed_triple_is_the_judges_tuple_equivalence():
    rng = random.Random(34)
    for i in range(20000):
        a = tuple(rng.uniform(-30.0, 30.0) for _ in range(3))
        if i % 4 == 0:
            b = list(a)
            b[i % 3] += rng.choice((-1, 1)) * rng.uniform(0.001, 0.009)
            b = tuple(b)
        elif i % 4 == 1:
            a = (rng.uniform(-0.004, 0.004), a[1], a[2])
            b = (rng.uniform(-0.004, 0.004), a[1], a[2])
        else:
            b = tuple(rng.uniform(-30.0, 30.0) for _ in range(3))
        same = printed_triple(a) == printed_triple(b)
        assert same == _judge_same(a, b), (a, b)
        assert (printed_triple(b) in {printed_triple(a)}) == same


def test_printed_triple_named_cases():
    t = (-5.75, -7.27, 2.05)
    assert printed_triple((-5.7500000001, -7.2699999999, 2.05)) == printed_triple(t)
    assert printed_triple((-5.74, -7.27, 2.05)) != printed_triple(t)
    assert printed_triple((-5.753, -7.27, 2.05)) == printed_triple(t)
    assert printed_triple((-0.001, 1.0, 2.0)) == printed_triple((0.001, 1.0, 2.0))
    assert f"{-0.001:.2f}" == "-0.00"
    nan_key = printed_triple((float("nan"), 1.0, 2.0))
    assert nan_key != printed_triple((float("nan"), 1.0, 2.0))


def test_footprint_radius_reaches_every_cell_a_capped_probe_shell_can():
    fp = ascent_floor_footprint_cells(R_DILATION_CELLS, BRAKE_PROBE_CAP_M, VOXEL_RESOLUTION)
    assert fp == R_DILATION_CELLS + 13
    assert ascent_floor_footprint_cells(4, BRAKE_PROBE_CAP_M, VOXEL_RESOLUTION) == 4 + 13
    assert ascent_floor_footprint_cells(2, 2.0, 0.2) == 2 + 10, "exact multiples do not round up"
    import math

    from aether_pilot.safety import segment_supercover_cells

    start = (0.1, 0.1, 0.1)
    takeoff = (0, 0, 0)
    for deg in range(0, 360, 5):
        a = math.radians(deg)
        end = (start[0] + BRAKE_PROBE_CAP_M * math.cos(a), start[1] + BRAKE_PROBE_CAP_M * math.sin(a), start[2])
        for c in segment_supercover_cells(start, end, VOXEL_RESOLUTION):
            reach = max(abs(c[0] - takeoff[0]), abs(c[1] - takeoff[1])) + R_DILATION_CELLS
            assert reach <= fp, (deg, c, reach, fp)


def test_floor_slab_is_exactly_the_layered_footprint_and_removal_is_pure():
    rng = random.Random(7)
    takeoff = (3, -2, -1)
    fp = 5
    cells = {(rng.randint(-10, 16), rng.randint(-16, 10), rng.randint(-4, 6)) for _ in range(4000)}
    before = set(cells)
    slab = floor_slab_cells(cells, takeoff, fp)
    expect = {
        c for c in cells
        if c[2] <= takeoff[2] + ASCENT_FLOOR_Z_MARGIN_CELLS
        and abs(c[0] - takeoff[0]) <= fp and abs(c[1] - takeoff[1]) <= fp
    }
    assert slab == expect and len(slab) > 50
    assert any(c[2] == takeoff[2] + 1 for c in slab)
    assert not any(c[2] == takeoff[2] + 2 for c in slab)
    assert any(abs(c[0] - takeoff[0]) == fp for c in slab)
    view = without_ascent_floor_slab(cells, takeoff, fp)
    assert view == cells - expect
    assert view <= cells
    assert without_ascent_floor_slab(view, takeoff, fp) == view
    assert cells == before, "the input set is never mutated"
    high = {c for c in cells if c[2] > takeoff[2] + 1}
    assert without_ascent_floor_slab(high, takeoff, fp) is high


def test_slab_removal_never_clears_a_climb_or_probe_past_a_wall():
    takeoff = (0, 0, 0)
    fp = ascent_floor_footprint_cells(R_DILATION_CELLS, BRAKE_PROBE_CAP_M, VOXEL_RESOLUTION)
    start = (0.1, 0.1, 0.1)
    climb = (0.1, 0.1, 2.0)
    wall = {(2, y, z) for y in range(-3, 4) for z in range(0, 16)}
    view = without_ascent_floor_slab(wall, takeoff, fp)
    assert not is_path_safe(start, climb, VOXEL_RESOLUTION, view, True, 0.0)
    probe_v = (1.0, 0.0, 0.0)
    assert braking_probe_end(start, probe_v, 2.0) is not None
    assert not is_braking_path_safe(start, probe_v, 2.0, VOXEL_RESOLUTION, view, True, 0.0)
    stub = {(2, y, z) for y in range(-3, 4) for z in range(-1, 2)}
    stub_view = without_ascent_floor_slab(stub, takeoff, fp)
    assert stub_view == set()
    assert is_path_safe(start, climb, VOXEL_RESOLUTION, stub_view, True, 0.0)
    low = (0.1, 0.1, -0.03)
    assert not is_path_safe(low, climb, VOXEL_RESOLUTION, stub, True, 0.0)
    assert is_path_safe(low, climb, VOXEL_RESOLUTION, stub_view, True, 0.0)


@pytest.mark.parametrize("z_margin", [0, 1, 2])
def test_floor_slab_margin_parameter_is_honoured(z_margin):
    cells = {(0, 0, z) for z in range(-3, 6)}
    slab = floor_slab_cells(cells, (0, 0, 0), 3, z_margin_cells=z_margin)
    assert max(c[2] for c in slab) == z_margin
    assert ASCENT_FLOOR_Z_MARGIN_CELLS == 1


def test_the_takeoff_cell_exists_only_for_a_floor_capture():
    h1_ground = (0.052248, 0.156312, -0.130775, -0.005106, 0.112285, -0.089468)
    for z in h1_ground:
        cell = ascent_floor_takeoff_cell((-0.17, 0.39, z), VOXEL_RESOLUTION)
        assert cell is not None and cell[2] in (-1, 0), z
        assert cell == (-1, 1, cell[2])
    assert ascent_floor_takeoff_cell((0.1, 0.1, 0.1999), VOXEL_RESOLUTION) == (0, 0, 0)
    assert ascent_floor_takeoff_cell((0.1, 0.1, -0.5), VOXEL_RESOLUTION) == (0, 0, -3), "below the floor: nothing above it"
    for z in (0.2, 0.35, 1.05, 1.95):
        assert ascent_floor_takeoff_cell((0.1, 0.1, z), VOXEL_RESOLUTION) is None, z
    for bad in ((float("nan"), 0.1, 0.0), (0.1, float("inf"), 0.0), (0.1, 0.1, float("-inf")), (0.1, 0.1, float("nan"))):
        assert ascent_floor_takeoff_cell(bad, VOXEL_RESOLUTION) is None, bad
    assert ASCENT_FLOOR_CAPTURE_MAX_CELL_Z == 0
    column = {(0, 0, z) for z in range(-4, 12)}
    for z in h1_ground + (0.1999, -0.5):
        cell = ascent_floor_takeoff_cell((0.1, 0.1, z), VOXEL_RESOLUTION)
        slab = floor_slab_cells(column, cell, 15)
        assert max(c[2] for c in slab) <= 1, (z, cell)
