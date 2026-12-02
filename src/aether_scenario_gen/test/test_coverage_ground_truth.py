# SPDX-License-Identifier: Apache-2.0
import math
import os
from collections import Counter

import pytest

from aether_scenario_gen.coverage_eval import bands
from aether_scenario_gen.coverage_eval.ground_truth import (
    build_ground_truth,
    cell_center,
)
from aether_scenario_gen.generator import render_sdf
from aether_scenario_gen.world_model import (
    Obstacle,
    Partition,
    WorldModel,
    build_world_model,
)

RES = 0.2


def _hand_world(obstacles=(), partitions=()):
    """Room sized so no cell center lies on a solid face."""
    return WorldModel(
        seed=0,
        world_name="hand",
        room_side=4.5,
        ceiling_height=2.4,
        world_bounds=(50.0, 50.0),
        center_clear_radius=0.0,
        wall_density=0.0,
        wall_thickness=0.2,
        obstacles=list(obstacles),
        partitions=tuple(partitions),
    )


# Closed ring of full-height arms sealing a 4x4-cell pocket per slice.
_RING_SEALED = (
    Partition("ring_w", 0.45, 0.95, 0.2, 1.2),
    Partition("ring_e", 1.45, 0.95, 0.2, 1.2),
    Partition("ring_s", 0.95, 0.45, 1.2, 0.2),
    Partition("ring_n", 0.95, 1.45, 1.2, 0.2),
)
_POCKET = frozenset(
    (i, j, k) for i in (3, 4, 5, 6) for j in (3, 4, 5, 6) for k in range(11)
)


def test_voxelized_interior_matches_analytic_count():
    truth = build_ground_truth(_hand_world(), RES, seed_point=(0.0, 0.0, 1.0))
    by_k = Counter(c[2] for c in truth.free)
    assert dict(by_k) == {k: 484 for k in range(11)}


def test_solid_subtraction_matches_analytic_box_count():
    box = Obstacle(
        kind="box",
        x=0.0,
        y=0.0,
        radius=math.hypot(0.45, 0.45),
        half_x=0.45,
        half_y=0.45,
        height=1.0,
    )
    truth = build_ground_truth(
        _hand_world(obstacles=[box]), RES, seed_point=(0.0, 0.0, 1.5)
    )
    by_k = Counter(c[2] for c in truth.free)
    expected = {k: (468 if k <= 4 else 484) for k in range(11)}
    assert dict(by_k) == expected


def test_cylinder_subtraction_within_inscribed_circumscribed_bounds():
    cyl = Obstacle(
        kind="cylinder",
        x=0.0,
        y=0.0,
        radius=0.75,
        half_x=0.0,
        half_y=0.0,
        height=1.0,
    )
    base = build_ground_truth(_hand_world(), RES, seed_point=(0.0, 0.0, 1.0))
    truth = build_ground_truth(
        _hand_world(obstacles=[cyl]), RES, seed_point=(0.0, 0.0, 1.5)
    )
    base_k = Counter(c[2] for c in base.free)
    cyl_k = Counter(c[2] for c in truth.free)
    for k in range(11):
        removed = base_k[k] - cyl_k.get(k, 0)
        if k <= 4:
            assert 36 <= removed <= 64
        else:
            assert removed == 0
    removed_cells = base.free - truth.free
    for cell in removed_cells:
        cx, cy, _cz = cell_center(cell, RES)
        assert abs(cx) <= 0.75 and abs(cy) <= 0.75


def test_full_height_solid_blocks_every_band_slice_identically():
    part = Partition("part_test", 0.0, 1.05, 2.3, 0.2)
    base = build_ground_truth(_hand_world(), RES, seed_point=(0.0, 0.0, 1.0))
    truth = build_ground_truth(
        _hand_world(partitions=[part]), RES, seed_point=(0.0, 0.0, 1.0)
    )
    expected_footprint = {(i, 5) for i in range(-6, 6)}
    for k in range(11):
        base_ij = {(c[0], c[1]) for c in base.free if c[2] == k}
        got_ij = {(c[0], c[1]) for c in truth.free if c[2] == k}
        assert base_ij - got_ij == expected_footprint


def test_reachability_excludes_sealed_pocket_and_rejects_solid_seed():
    truth = build_ground_truth(
        _hand_world(partitions=_RING_SEALED), RES, seed_point=(0.0, 0.0, 1.0)
    )
    assert _POCKET <= truth.free
    assert truth.reachable == truth.free - _POCKET
    # This seed's cell center lies inside the ring's south-west corner solid.
    with pytest.raises(ValueError):
        build_ground_truth(
            _hand_world(partitions=_RING_SEALED),
            RES,
            seed_point=(0.5, 0.5, 1.0),
        )


def test_reachability_monotone_under_doorway_open():
    ring_open = (Partition("ring_w", 0.45, 0.75, 0.2, 0.8),) + _RING_SEALED[1:]
    sealed = build_ground_truth(
        _hand_world(partitions=_RING_SEALED), RES, seed_point=(0.0, 0.0, 1.0)
    )
    opened = build_ground_truth(
        _hand_world(partitions=ring_open), RES, seed_point=(0.0, 0.0, 1.0)
    )
    assert sealed.reachable < opened.reachable
    assert len(opened.reachable) - len(sealed.reachable) >= len(_POCKET)


def test_seed42_rooms_all_four_quadrants_reachable():
    model = build_world_model(seed=42, layout="rooms")
    takeoff = bands.flight_band_source().takeoff_alt
    truth = build_ground_truth(model, RES, seed_point=(0.0, 0.0, takeoff))
    assert truth.seed_cell in truth.reachable
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        assert any(
            sx * (c[0] + 0.5) * RES > 6.0 and sy * (c[1] + 0.5) * RES > 6.0
            for c in truth.reachable
        ), f"quadrant ({sx}, {sy}) unreachable"


def test_ground_truth_determinism():
    a = build_ground_truth(_hand_world(), RES, seed_point=(0.0, 0.0, 1.0))
    b = build_ground_truth(_hand_world(), RES, seed_point=(0.0, 0.0, 1.0))
    assert repr(sorted(a.free)) == repr(sorted(b.free))
    assert repr(sorted(a.reachable)) == repr(sorted(b.reachable))
    assert a.seed_cell == b.seed_cell


def test_seed42_rooms_sdf_matches_tracked_demo_world():
    tracked = os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "..",
        "worlds",
        "demo",
        "seed_42_rooms.sdf",
    )
    with open(tracked, encoding="utf-8") as fh:
        disk = fh.read()
    assert render_sdf(seed=42, layout="rooms") == disk
