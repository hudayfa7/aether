# SPDX-License-Identifier: Apache-2.0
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
    parser = build_arg_parser()
    assert parser.parse_args([]).expected_spawn_gz is None
    args = parser.parse_args(["--expected-spawn-gz", "-2.5,0,0.1"])
    assert args.expected_spawn_gz == (-2.5, 0.0, 0.1)
    assert isinstance(args.expected_spawn_gz, tuple)


def test_map_frame_line_declares_never_measures():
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
