# SPDX-License-Identifier: Apache-2.0
"""Launch contract: one max_accel value feeds every pilot and every exploration node."""
import pytest

pytest.importorskip("launch", reason="launch tests need the ROS `launch` package")
pytest.importorskip("launch_ros", reason="launch tests need the ROS `launch_ros` package")

from aether_pilot.cli import build_arg_parser  # noqa: E402
from aether_pilot.smoothing import MAX_ACCEL_MPS2  # noqa: E402
from test_launch_band_contract import (  # noqa: E402,F401  (fixtures re-exported on purpose)
    _declared_defaults,
    _exploration_nodes,
    _flag_value,
    _merged_dict_params,
    _pilot_nodes,
    _redirect_tempfile_litter,
    _resolve_n_drones,
    _text_argv,
    n_drones_mod,
    world_sdf,
)


def test_max_accel_default_is_the_pilot_constant(n_drones_mod):
    defaults = _declared_defaults(n_drones_mod)
    assert float(defaults["max_accel"]) == MAX_ACCEL_MPS2 == 2.0
    assert build_arg_parser().parse_args([]).max_accel == MAX_ACCEL_MPS2


def test_max_accel_default_reaches_every_pilot_once_and_every_node(n_drones_mod, world_sdf):
    """The node declares pilot_max_accel as a double, so an int would fail at construction."""
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf)
    pilots = _pilot_nodes(actions)
    assert len(pilots) == 2
    for pilot in pilots:
        argv = _text_argv(pilot, context)
        assert argv.count("--max-accel") == 1, argv
        assert float(_flag_value(argv, "--max-accel")) == MAX_ACCEL_MPS2
    nodes = _exploration_nodes(actions)
    assert len(nodes) == 2
    for node in nodes:
        params = _merged_dict_params(node, context)
        assert params["pilot_max_accel"] == MAX_ACCEL_MPS2
        assert isinstance(params["pilot_max_accel"], float)


def test_one_max_accel_override_feeds_both_consumers(n_drones_mod, world_sdf):
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf, max_accel="3.5")
    for pilot in _pilot_nodes(actions):
        assert float(_flag_value(_text_argv(pilot, context), "--max-accel")) == 3.5
    for node in _exploration_nodes(actions):
        assert _merged_dict_params(node, context)["pilot_max_accel"] == 3.5


def test_max_accel_launch_layer_is_a_pure_pipe(n_drones_mod, world_sdf):
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf, max_accel="-1")
    for pilot in _pilot_nodes(actions):
        assert float(_flag_value(_text_argv(pilot, context), "--max-accel")) == -1.0
    for node in _exploration_nodes(actions):
        assert _merged_dict_params(node, context)["pilot_max_accel"] == -1.0
    with pytest.raises(ValueError):
        _resolve_n_drones(n_drones_mod, world_sdf, max_accel="fast")
