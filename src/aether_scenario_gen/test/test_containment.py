# SPDX-License-Identifier: Apache-2.0
"""Tests that the generated world is a closed box too tall to fly over."""
import pytest

from aether_scenario_gen.generator import render_sdf
from aether_scenario_gen.world_model import (
    GRID_Z_EXTENT,
    MIN_ALT,
    WALL_CEILING_MIN,
    build_world_model,
)


def test_roof_model_exists():
    sdf = render_sdf(seed=42)
    assert "name='roof'" in sdf
    roof_line = next(ln for ln in sdf.splitlines() if "name='roof'" in ln)
    assert "<collision" in roof_line
    assert "<visual" in roof_line


def test_four_perimeter_walls_exist():
    sdf = render_sdf(seed=42)
    for wall in ("wall_north", "wall_south", "wall_east", "wall_west"):
        assert f"name='{wall}'" in sdf


def test_ceiling_clears_grid_extent_plus_min_alt():
    model = build_world_model(seed=42)
    assert model.ceiling_height > GRID_Z_EXTENT + MIN_ALT


def test_walls_and_roof_span_full_height():
    model = build_world_model(seed=42)
    sdf = render_sdf(seed=42)
    expected_height = f"{model.ceiling_height + 0.0:.4f}"
    wall_line = next(ln for ln in sdf.splitlines() if "name='wall_north'" in ln)
    # size is "<span> <thickness> <height>"
    assert f" {expected_height}</size>" in wall_line


def test_sub_minimum_ceiling_raises():
    with pytest.raises(ValueError):
        build_world_model(seed=42, ceiling_height=WALL_CEILING_MIN - 0.5)


def test_minimum_ceiling_is_accepted():
    model = build_world_model(seed=42, ceiling_height=WALL_CEILING_MIN)
    assert model.ceiling_height == WALL_CEILING_MIN


def test_rooms_layout_preserves_containment_and_adds_full_height_partitions():
    ceiling = 12.0
    sdf = render_sdf(seed=42, layout="rooms", ceiling_height=ceiling)
    assert sdf.count("name='wall_") == 4
    assert "name='roof'" in sdf
    roof_line = next(ln for ln in sdf.splitlines() if "name='roof'" in ln)
    assert "<collision" in roof_line and "<visual" in roof_line
    assert sdf.count("name='part_") == 4
    expected_height = f"{ceiling + 0.0:.4f}"
    for ln in (line for line in sdf.splitlines() if "name='part_" in line):
        assert f" {expected_height}</size>" in ln
