# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the aether_pilot.cli argument parser; they need no ROS."""
import pytest

from aether_pilot.altitude import (
    MAX_ALT_M_ENU,
    TAKEOFF_ALT_M_ENU,
    ascent_gate_active,
    clamp_altitude,
)
from aether_pilot.cli import (
    build_arg_parser,
    format_map_frame_line,
    parse_spawn_pose_gz,
)


def test_target_sys_id_default_is_one():
    """PX4 SITL started without -i N has MAV_SYS_ID 1."""
    parser = build_arg_parser()
    args = parser.parse_args([])
    assert args.target_sys_id == 1
    assert args.drone_id == 1
    assert args.namespace == ""


def test_target_sys_id_parses_as_integer():
    parser = build_arg_parser()
    args = parser.parse_args(["--target-sys-id", "7"])
    assert args.target_sys_id == 7
    assert isinstance(args.target_sys_id, int)


def test_drone_id_and_target_sys_id_are_independent():
    parser = build_arg_parser()
    args = parser.parse_args(["--drone-id", "1", "--target-sys-id", "2"])
    assert args.drone_id == 1
    assert args.target_sys_id == 2


def test_smoothing_defaults_match_spec_and_locked_values():
    parser = build_arg_parser()
    args = parser.parse_args([])
    assert args.max_velocity == 2.0
    assert args.max_accel == 2.0
    assert args.max_yaw_rate == 1.0
    assert args.smoothing_tau == 0.2
    assert isinstance(args.max_velocity, float)
    assert isinstance(args.max_accel, float)
    assert isinstance(args.max_yaw_rate, float)
    assert isinstance(args.smoothing_tau, float)


def test_smoothing_overrides_propagate_independently():
    parser = build_arg_parser()
    args = parser.parse_args(["--max-velocity", "5.0", "--smoothing-tau", "0.1"])
    assert args.max_velocity == 5.0
    assert args.smoothing_tau == 0.1
    assert args.max_accel == 2.0
    assert args.max_yaw_rate == 1.0


def test_altitude_args_defaults_and_types():
    parser = build_arg_parser()
    args = parser.parse_args([])
    assert args.max_alt == MAX_ALT_M_ENU
    assert args.max_alt == 3.5
    assert args.takeoff_alt == TAKEOFF_ALT_M_ENU
    assert args.takeoff_alt == 2.0
    assert isinstance(args.max_alt, float)
    assert isinstance(args.takeoff_alt, float)


def test_altitude_args_do_not_disturb_existing_args():
    parser = build_arg_parser()
    args = parser.parse_args(["--max-alt", "4.0", "--takeoff-alt", "2.5"])
    assert args.max_alt == 4.0
    assert args.takeoff_alt == 2.5
    assert args.target_sys_id == 1
    assert args.drone_id == 1
    assert args.namespace == ""
    assert args.max_velocity == 2.0
    assert args.max_accel == 2.0
    assert args.max_yaw_rate == 1.0
    assert args.smoothing_tau == 0.2


def test_backward_compat_released_gate_and_in_band_target_is_noop():
    in_band_z = 2.0
    assert clamp_altitude(in_band_z, 1.0, MAX_ALT_M_ENU) == in_band_z
    assert ascent_gate_active(in_band_z, TAKEOFF_ALT_M_ENU, already_released=True) is False


def test_parse_spawn_pose_operator_and_launcher_strings_agree():
    expected = (-2.5, 0.0, 0.1)
    for text in (
        "-2.5,0,0.1",
        "-2.500000,0.000000,0.100000",
        " -2.5 , 0 , 0.1 ",
    ):
        assert parse_spawn_pose_gz(text) == expected


def test_parse_spawn_pose_malformed_fail_loud():
    for text in ("1,2", "1,2,3,4", "a,b,c", "nan,0,0", "inf,0,0", ""):
        with pytest.raises(ValueError):
            parse_spawn_pose_gz(text)


def test_cli_expected_spawn_default_none_and_typed():
    """Default is None, not zeros: a zeros default would print as a real pose."""
    parser = build_arg_parser()
    assert parser.parse_args([]).expected_spawn_gz is None
    args = parser.parse_args(["--expected-spawn-gz", "-2.5,0,0.1"])
    assert args.expected_spawn_gz == (-2.5, 0.0, 0.1)
    assert isinstance(args.expected_spawn_gz, tuple)


def test_map_frame_line_declares_never_measures():
    """The pose is operator-supplied, so the line may only declare it, never claim it measured."""
    line = format_map_frame_line((-2.5, 0.0, 0.1))
    assert "MAP FRAME" in line
    assert "expected spawn gz=(" in line
    assert "-2.500000" in line and "0.100000" in line
    assert ("expected" in line) or ("declared" in line)
    for banned in ("measured", "actual", "verified"):
        assert banned not in line.lower()


def test_map_frame_line_unknown_fabricates_nothing():
    line = format_map_frame_line(None)
    assert "MAP FRAME" in line
    assert "expected spawn gz=UNKNOWN" in line
    assert "gz=(" not in line


def test_corridor_args_default_to_safety_constants():
    from aether_pilot.safety import K_DILATION_EXEMPT_CELLS, R_DILATION_CELLS

    args = build_arg_parser().parse_args([])
    assert args.corridor_clearance_cells == R_DILATION_CELLS == 2
    assert args.corridor_start_exempt_cells == K_DILATION_EXEMPT_CELLS == 2.0
    assert isinstance(args.corridor_clearance_cells, int)
    assert isinstance(args.corridor_start_exempt_cells, float)


def test_corridor_args_parse_typed_and_independently():
    args = build_arg_parser().parse_args(
        ["--corridor-clearance-cells", "3", "--corridor-start-exempt-cells", "1.5"]
    )
    assert args.corridor_clearance_cells == 3
    assert isinstance(args.corridor_clearance_cells, int)
    assert args.corridor_start_exempt_cells == 1.5
    args = build_arg_parser().parse_args(["--corridor-clearance-cells", "0"])
    assert args.corridor_clearance_cells == 0
    assert args.corridor_start_exempt_cells == 2.0


def test_heading_gate_args_default_to_safety_constants():
    from aether_pilot.safety import (
        HEADING_GATE_FLOOR_DEG,
        HEADING_GATE_FULL_DEG,
        validate_heading_gate_params,
    )

    args = build_arg_parser().parse_args([])
    assert args.heading_gate_full_deg == HEADING_GATE_FULL_DEG == 20.0
    assert args.heading_gate_floor_deg == HEADING_GATE_FLOOR_DEG == 60.0
    assert isinstance(args.heading_gate_full_deg, float)
    assert isinstance(args.heading_gate_floor_deg, float)
    validate_heading_gate_params(args.heading_gate_full_deg, args.heading_gate_floor_deg)


def test_heading_gate_args_parse_typed_off_and_independently():
    from aether_pilot.safety import validate_heading_gate_params

    args = build_arg_parser().parse_args(
        ["--heading-gate-full-deg", "15", "--heading-gate-floor-deg", "45.5"]
    )
    assert (args.heading_gate_full_deg, args.heading_gate_floor_deg) == (15.0, 45.5)
    args = build_arg_parser().parse_args(["--heading-gate-floor-deg", "90"])
    assert (args.heading_gate_full_deg, args.heading_gate_floor_deg) == (20.0, 90.0)
    off = build_arg_parser().parse_args(
        ["--heading-gate-full-deg", "0", "--heading-gate-floor-deg", "0"]
    )
    assert (off.heading_gate_full_deg, off.heading_gate_floor_deg) == (0.0, 0.0)
    validate_heading_gate_params(off.heading_gate_full_deg, off.heading_gate_floor_deg)
    with pytest.raises(SystemExit):
        build_arg_parser().parse_args(["--heading-gate-full-deg", "twenty"])
    # A lone full 0 with the floor at 60 is a stricter ramp from 0 deg, not off, so it is refused.
    lone = build_arg_parser().parse_args(["--heading-gate-full-deg", "0"])
    assert (lone.heading_gate_full_deg, lone.heading_gate_floor_deg) == (0.0, 60.0)
    with pytest.raises(ValueError, match="NOT off"):
        validate_heading_gate_params(
            lone.heading_gate_full_deg, lone.heading_gate_floor_deg
        )
