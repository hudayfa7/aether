# SPDX-License-Identifier: Apache-2.0
"""Density invariants for the scenario generator."""
from aether_scenario_gen.generator import render_sdf
from aether_scenario_gen.world_model import (
    DENSITY_MAX_OBSTACLES,
    OBSTACLE_MIN_H,
    build_world_model,
    obstacle_count_for_density,
)


def test_density_zero_has_no_obstacles_but_full_containment():
    model = build_world_model(seed=42, wall_density=0.0)
    assert len(model.obstacles) == 0
    sdf = render_sdf(seed=42, wall_density=0.0)
    assert sdf.count("name='wall_") == 4
    assert "name='roof'" in sdf
    assert "name='ground_plane'" in sdf
    assert "name='obstacle_" not in sdf


def test_obstacle_count_mapping_endpoints():
    assert obstacle_count_for_density(0.0) == 0
    assert obstacle_count_for_density(1.0) == DENSITY_MAX_OBSTACLES


def test_realized_count_monotone_non_decreasing():
    counts = [
        len(build_world_model(seed=11, wall_density=d).obstacles)
        for d in (0.0, 0.25, 0.5, 1.0)
    ]
    for i in range(len(counts) - 1):
        assert counts[i] <= counts[i + 1]


def test_obstacle_height_within_floor_and_below_ceiling():
    ceiling = 12.0
    model = build_world_model(seed=5, wall_density=1.0, ceiling_height=ceiling)
    assert model.obstacles
    for obs in model.obstacles:
        assert obs.height >= OBSTACLE_MIN_H
        assert obs.height < ceiling


def test_obstacles_are_cylinders_or_boxes_only():
    model = build_world_model(seed=8, wall_density=1.0)
    for obs in model.obstacles:
        assert obs.kind in ("cylinder", "box")
