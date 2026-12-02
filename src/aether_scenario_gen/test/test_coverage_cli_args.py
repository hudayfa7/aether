# SPDX-License-Identifier: Apache-2.0
"""Hermetic tests of the coverage_eval CLI; no ROS needed."""
import json

import pytest

from aether_scenario_gen.coverage_eval.bands import (
    BAND_SOURCE_OVERRIDE,
    resolve_band_source,
)
from aether_scenario_gen.coverage_eval.cli import build_arg_parser, main
from aether_scenario_gen.coverage_eval.snapshot import SNAPSHOT_HEADER_V1
from aether_scenario_gen.world_model import (
    DEFAULT_CEILING_HEIGHT,
    DEFAULT_CENTER_CLEAR_RADIUS,
    DEFAULT_DOORWAY_WIDTH,
    DEFAULT_HUB_HALF,
    DEFAULT_LAYOUT,
    DEFAULT_ROOM_SIZE_RANGE,
    DEFAULT_WALL_DENSITY,
    DEFAULT_WORLD_BOUNDS,
    build_world_model,
)


def test_parser_defaults_and_band_override_precedence():
    parser = build_arg_parser()
    args = parser.parse_args(["evaluate", "--seed", "42", "--snapshot", "s"])
    assert args.wall_density == DEFAULT_WALL_DENSITY
    assert args.room_size_range == DEFAULT_ROOM_SIZE_RANGE
    assert args.world_bounds == DEFAULT_WORLD_BOUNDS
    assert args.ceiling_height == DEFAULT_CEILING_HEIGHT
    assert args.center_clear_radius == DEFAULT_CENTER_CLEAR_RADIUS
    assert args.layout == DEFAULT_LAYOUT == "single"
    assert args.hub_half == DEFAULT_HUB_HALF
    assert args.doorway_width == DEFAULT_DOORWAY_WIDTH
    assert args.seed == 42
    assert args.snapshot == ["s"]
    assert args.resolution == 0.2
    assert args.gain_margin == 0.0
    assert args.frame_offset == (0.0, 0.0, 0.0)
    assert args.flight_band is None
    assert args.seed_point is None
    assert args.json is None

    args = parser.parse_args(
        ["evaluate", "--seed", "42", "--snapshot", "s", "--flight-band", "1.2,3.0"]
    )
    assert args.flight_band == (1.2, 3.0)
    band = resolve_band_source(args.flight_band)
    assert band.source == BAND_SOURCE_OVERRIDE
    assert (band.flight_min, band.flight_max) == (1.2, 3.0)


def test_parser_rejects_bad_domains():
    parser = build_arg_parser()
    base = ["evaluate", "--seed", "1", "--snapshot", "s"]
    with pytest.raises(SystemExit):
        parser.parse_args(base + ["--frame-offset", "1.0,2.0"])
    with pytest.raises(SystemExit):
        parser.parse_args(base + ["--flight-band", "3.0,1.0"])
    with pytest.raises(SystemExit):
        parser.parse_args(base + ["--resolution", "0"])
    with pytest.raises(SystemExit):
        parser.parse_args(["evaluate", "--seed", "1"])


def test_main_end_to_end_exact_numbers(tmp_path):
    res = 0.4
    model = build_world_model(seed=7, wall_density=0.0)
    inner = model.room_side / 2.0 - model.wall_thickness / 2.0
    axis = [i for i in range(-80, 80) if abs((i + 0.5) * res) < inner]
    n = len(axis)
    band_slices = [k for k in range(0, 40) if 1.0 <= (k + 0.5) * res <= 3.5]
    assert len(band_slices) == 7
    assert band_slices == [2, 3, 4, 5, 6, 7, 8]

    rows = [
        f"{(i + 0.5) * res!r},{(j + 0.5) * res!r},{(k + 0.5) * res!r},FREE"
        for i in axis
        for j in axis
        for k in (0, 1, 2)
    ]
    snap = tmp_path / "c3.snap"
    snap.write_text(
        SNAPSHOT_HEADER_V1 + "\n# resolution: 0.4\n" + "\n".join(rows) + "\n",
        encoding="utf-8",
    )
    out_json = tmp_path / "c3.json"
    rc = main(
        [
            "evaluate",
            "--seed",
            "7",
            "--wall-density",
            "0.0",
            "--resolution",
            "0.4",
            "--snapshot",
            str(snap),
            "--json",
            str(out_json),
        ]
    )
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["aggregate"] == {
        # Of the three observed layers only k=2 lands in the band.
        "covered": n * n * 1,
        "denominator": n * n * len(band_slices),
        "pct": f"{100.0 * 1 / 7:.2f}",
    }
    assert data["band"]["band_min"] == 1.0
    assert data["band"]["band_max"] == 3.5
    assert "band-qualified coverage" in data["labels"]["headline"]
    # Margin 0.0 makes gain band equal flight band, so both shell groups are empty.
    assert data["groups"]["below_flight_floor"] == {
        "covered": 0,
        "denominator": 0,
        "pct": "0.00",
    }
    assert data["groups"]["above_ceiling_margin"] == {
        "covered": 0,
        "denominator": 0,
        "pct": "0.00",
    }
