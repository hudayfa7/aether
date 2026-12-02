# SPDX-License-Identifier: Apache-2.0
"""Placement invariants for the scenario generator's world model."""
from aether_scenario_gen.world_model import (
    OBSTACLE_CLEARANCE,
    WALL_THICKNESS,
    _place_obstacles,
    build_world_model,
    obstacle_count_for_density,
)
import random

_EPS = 1e-9


def _footprint_overlaps_box(obs, part) -> bool:
    half_x = part.size_x / 2.0
    half_y = part.size_y / 2.0
    dx = max(abs(obs.x - part.cx) - half_x, 0.0)
    dy = max(abs(obs.y - part.cy) - half_y, 0.0)
    return (dx * dx + dy * dy) < (obs.radius * obs.radius) - _EPS


def test_every_obstacle_footprint_within_perimeter():
    model = build_world_model(seed=3, wall_density=1.0)
    limit = model.room_side / 2.0 - WALL_THICKNESS / 2.0
    for obs in model.obstacles:
        assert abs(obs.x) + obs.radius <= limit + _EPS
        assert abs(obs.y) + obs.radius <= limit + _EPS


def test_perimeter_and_roof_within_world_bounds():
    model = build_world_model(seed=3)
    bx, by = model.world_bounds
    outer = model.room_side / 2.0 + model.wall_thickness / 2.0
    assert outer <= bx / 2.0 + _EPS
    assert outer <= by / 2.0 + _EPS


def test_center_clear_respected_across_seeds_and_densities():
    for seed in range(5):
        for density in (0.25, 0.5, 1.0):
            model = build_world_model(seed=seed, wall_density=density)
            r = model.center_clear_radius
            for obs in model.obstacles:
                dist = (obs.x * obs.x + obs.y * obs.y) ** 0.5
                assert dist - obs.radius >= r - _EPS


def test_obstacles_pairwise_non_overlap():
    model = build_world_model(seed=3, wall_density=1.0)
    obs = model.obstacles
    for i in range(len(obs)):
        for j in range(i + 1, len(obs)):
            dist = (
                (obs[i].x - obs[j].x) ** 2 + (obs[i].y - obs[j].y) ** 2
            ) ** 0.5
            assert dist >= obs[i].radius + obs[j].radius + OBSTACLE_CLEARANCE - _EPS


def test_realized_count_at_most_requested():
    for density in (0.0, 0.25, 0.5, 1.0):
        model = build_world_model(seed=4, wall_density=density)
        assert len(model.obstacles) <= obstacle_count_for_density(density)


def test_placement_terminates_and_skips_on_exhaustion():
    model = build_world_model(
        seed=7,
        wall_density=1.0,
        room_size_range=(24.0, 24.0),
        center_clear_radius=10.0,
    )
    assert len(model.obstacles) < obstacle_count_for_density(1.0)
    for obs in model.obstacles:
        dist = (obs.x * obs.x + obs.y * obs.y) ** 0.5
        assert dist - obs.radius >= 10.0 - _EPS


def test_place_obstacles_bounded_attempts_always_returns():
    rng = random.Random(2)
    placed = _place_obstacles(
        rng,
        requested=500,
        room_side=24.0,
        ceiling_height=12.0,
        center_clear_radius=11.0,
    )
    assert isinstance(placed, list)
    assert len(placed) <= 500


def test_no_obstacle_footprint_overlaps_any_partition_under_rooms():
    for seed in range(5):
        for density in (0.25, 0.5, 1.0):
            model = build_world_model(
                seed=seed, layout="rooms", wall_density=density
            )
            assert len(model.partitions) == 4
            for obs in model.obstacles:
                for part in model.partitions:
                    assert not _footprint_overlaps_box(
                        obs, part
                    ), f"obstacle {obs} overlaps partition {part.name}"
            assert len(model.obstacles) <= obstacle_count_for_density(density)
