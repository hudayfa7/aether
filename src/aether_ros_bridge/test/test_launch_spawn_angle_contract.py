# SPDX-License-Identifier: Apache-2.0
"""Launch tests: spawn_angle rotates the declared and commanded spawn poses together."""
import pytest

pytest.importorskip("launch", reason="P3 launch tests need the ROS `launch` package")
pytest.importorskip("launch_ros", reason="P3 launch tests need the ROS `launch_ros` package")

from launch.actions import ExecuteProcess  # noqa: E402
from launch.substitutions import TextSubstitution  # noqa: E402
from launch.utilities import perform_substitutions  # noqa: E402
from launch_ros.actions import Node  # noqa: E402

from n_drone_layout import compute_ring_poses, format_spawn_pose  # noqa: E402
from test_launch_band_contract import (  # noqa: E402,F401  (fixtures re-exported on purpose)
    _declared_defaults,
    _flag_value,
    _pilot_nodes,
    _redirect_tempfile_litter,
    _resolve,
    _text_argv,
    n_drones_mod,
    world_sdf,
)

PX4_BIN = "./build/px4_sitl_default/bin/px4"
PRE_P3_N1_POSE = "-2.500000,0.000000,0.100000"


def _px4_env(actions, context):
    out = {}
    for a in actions:
        if isinstance(a, ExecuteProcess) and not isinstance(a, Node):
            argv = [perform_substitutions(context, part) for part in a.cmd if all(isinstance(s, TextSubstitution) for s in part)]
            if argv[:1] == [PX4_BIN]:
                k = int(argv[argv.index("-i") + 1])
                out[k] = {perform_substitutions(context, key): perform_substitutions(context, val) for key, val in (a.additional_env or [])}
    return out


def test_spawn_angle_is_declared_with_a_zero_default(n_drones_mod):
    assert _declared_defaults(n_drones_mod)["spawn_angle"] == "0.0"


def test_default_launch_declares_the_pre_p3_pose_byte_for_byte(n_drones_mod, world_sdf):
    actions, context = _resolve(n_drones_mod, {"world": world_sdf, "px4_owned": "false", "rviz": "false", "num_drones": "1"})
    (pilot,) = _pilot_nodes(actions)
    assert _flag_value(_text_argv(pilot, context), "--expected-spawn-gz") == PRE_P3_N1_POSE


@pytest.mark.parametrize("angle", ["90", "37.5", "-120"])
def test_spawn_angle_rotates_the_declared_and_commanded_pose_together(n_drones_mod, world_sdf, angle):
    expect = [format_spawn_pose(p) for p in compute_ring_poses(2, 2.5, 0.1, float(angle))]
    assert expect[0] != PRE_P3_N1_POSE
    actions, context = _resolve(n_drones_mod, {"world": world_sdf, "px4_owned": "false", "rviz": "false", "num_drones": "2", "spawn_angle": angle})
    declared = {int(_flag_value(_text_argv(p, context), "--drone-id")): _flag_value(_text_argv(p, context), "--expected-spawn-gz") for p in _pilot_nodes(actions)}
    assert declared == {1: expect[0], 2: expect[1]}
    owned, ctx2 = _resolve(n_drones_mod, {"world": world_sdf, "px4_owned": "true", "rviz": "false", "num_drones": "2", "spawn_angle": angle})
    env = _px4_env(owned, ctx2)
    assert env[1]["PX4_GZ_MODEL_POSE"] == expect[0] and env[2]["PX4_GZ_MODEL_POSE"] == expect[1]


def test_n1_at_90_degrees_lands_on_the_negative_y_axis(n_drones_mod, world_sdf):
    actions, context = _resolve(n_drones_mod, {"world": world_sdf, "px4_owned": "false", "rviz": "false", "num_drones": "1", "spawn_angle": "90"})
    (pilot,) = _pilot_nodes(actions)
    declared = _flag_value(_text_argv(pilot, context), "--expected-spawn-gz")
    # cos(3pi/2) is about -1.8e-16, so x may format as "-0.000000".
    assert declared in ("0.000000,-2.500000,0.100000", "-0.000000,-2.500000,0.100000")
    assert declared == format_spawn_pose(compute_ring_poses(1, 2.5, 0.1, 90.0)[0])
