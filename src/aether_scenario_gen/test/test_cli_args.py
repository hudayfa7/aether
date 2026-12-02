# SPDX-License-Identifier: Apache-2.0
"""CLI argument tests for the scenario generator; needs no ROS or PX4."""
import pytest

from aether_scenario_gen.cli import build_arg_parser, main
from aether_scenario_gen.world_model import (
    DEFAULT_CEILING_HEIGHT,
    DEFAULT_CENTER_CLEAR_RADIUS,
    DEFAULT_DOORWAY_WIDTH,
    DEFAULT_HUB_HALF,
    DEFAULT_LAYOUT,
    DEFAULT_ROOM_SIZE_RANGE,
    DEFAULT_WALL_DENSITY,
    DEFAULT_WORLD_BOUNDS,
)


def test_seed_and_output_parse():
    parser = build_arg_parser()
    args = parser.parse_args(["--seed", "42", "--output", "worlds/demo/seed_42.sdf"])
    assert args.seed == 42
    assert isinstance(args.seed, int)
    assert args.output == "worlds/demo/seed_42.sdf"


def test_defaults_match_d_locks():
    parser = build_arg_parser()
    args = parser.parse_args(["--seed", "1", "--output", "/tmp/x.sdf"])
    assert args.wall_density == DEFAULT_WALL_DENSITY
    assert args.room_size_range == DEFAULT_ROOM_SIZE_RANGE
    assert args.world_bounds == DEFAULT_WORLD_BOUNDS
    assert args.ceiling_height == DEFAULT_CEILING_HEIGHT
    assert args.center_clear_radius == DEFAULT_CENTER_CLEAR_RADIUS


def test_room_size_range_parses_as_float_pair():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--seed", "1", "--output", "/tmp/x.sdf", "--room-size-range", "28,36"]
    )
    assert args.room_size_range == (28.0, 36.0)
    assert all(isinstance(v, float) for v in args.room_size_range)


def test_world_bounds_parses_as_float_pair():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--seed", "1", "--output", "/tmp/x.sdf", "--world-bounds", "60,55"]
    )
    assert args.world_bounds == (60.0, 55.0)


def test_wall_density_parses_in_range():
    parser = build_arg_parser()
    args = parser.parse_args(
        ["--seed", "1", "--output", "/tmp/x.sdf", "--wall-density", "0.75"]
    )
    assert args.wall_density == 0.75
    assert isinstance(args.wall_density, float)


def test_wall_density_above_one_rejected():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--seed", "1", "--output", "/tmp/x.sdf", "--wall-density", "1.5"]
        )


def test_wall_density_below_zero_rejected():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--seed", "1", "--output", "/tmp/x.sdf", "--wall-density", "-0.1"]
        )


def test_extra_params_propagate_independently():
    parser = build_arg_parser()
    args = parser.parse_args(
        [
            "--seed",
            "1",
            "--output",
            "/tmp/x.sdf",
            "--ceiling-height",
            "15.0",
            "--center-clear-radius",
            "6.0",
        ]
    )
    assert args.ceiling_height == 15.0
    assert args.center_clear_radius == 6.0
    assert args.wall_density == DEFAULT_WALL_DENSITY


def test_layout_defaults_and_geometry_knobs():
    parser = build_arg_parser()
    args = parser.parse_args(["--seed", "1", "--output", "/tmp/x.sdf"])
    assert args.layout == DEFAULT_LAYOUT == "single"
    assert args.hub_half == DEFAULT_HUB_HALF == 5.0
    assert args.doorway_width == DEFAULT_DOORWAY_WIDTH == 3.0

    args = parser.parse_args(
        ["--seed", "1", "--output", "/tmp/x.sdf", "--layout", "rooms"]
    )
    assert args.layout == "rooms"

    args = parser.parse_args(
        [
            "--seed",
            "1",
            "--output",
            "/tmp/x.sdf",
            "--hub-half",
            "6.5",
            "--doorway-width",
            "2.5",
        ]
    )
    assert args.hub_half == 6.5
    assert args.doorway_width == 2.5
    assert isinstance(args.hub_half, float)
    assert isinstance(args.doorway_width, float)
    assert args.layout == "single"
    assert args.wall_density == DEFAULT_WALL_DENSITY


def test_unknown_layout_rejected():
    parser = build_arg_parser()
    with pytest.raises(SystemExit):
        parser.parse_args(
            ["--seed", "1", "--output", "/tmp/x.sdf", "--layout", "bogus"]
        )


def test_main_writes_output_file(tmp_path):
    out = tmp_path / "demo" / "seed_42.sdf"
    rc = main(["--seed", "42", "--output", str(out)])
    assert rc == 0
    assert out.exists()
    assert out.stat().st_size > 0
    assert "aether_gen_seed_42" in out.read_text(encoding="utf-8")
