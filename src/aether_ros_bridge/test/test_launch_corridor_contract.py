# SPDX-License-Identifier: Apache-2.0
import pytest

pytest.importorskip("launch", reason="launch tests need the ROS `launch` package")
pytest.importorskip("launch_ros", reason="launch tests need the ROS `launch_ros` package")

from aether_pilot.safety import K_DILATION_EXEMPT_CELLS, R_DILATION_CELLS  # noqa: E402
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


def test_corridor_defaults_equal_pilot_safety_constants(n_drones_mod):
    defaults = _declared_defaults(n_drones_mod)
    assert int(defaults["corridor_clearance_cells"]) == R_DILATION_CELLS == 2
    assert float(defaults["corridor_start_exempt_cells"]) == K_DILATION_EXEMPT_CELLS == 2.0


def test_one_corridor_override_feeds_every_pilot_argv_and_every_node_dict(
    n_drones_mod, world_sdf
):
    """Values must arrive as native int/float; a string breaks declare_parameter at node start."""
    actions, context = _resolve_n_drones(
        n_drones_mod,
        world_sdf,
        corridor_clearance_cells="3",
        corridor_start_exempt_cells="1.5",
    )
    pilots = _pilot_nodes(actions)
    exploration = _exploration_nodes(actions)
    assert len(pilots) == 2 and len(exploration) == 2
    for pilot in pilots:
        argv = _text_argv(pilot, context)
        assert int(_flag_value(argv, "--corridor-clearance-cells")) == 3
        assert float(_flag_value(argv, "--corridor-start-exempt-cells")) == 1.5
    for node in exploration:
        params = _merged_dict_params(node, context)
        assert params["corridor_clearance_cells"] == 3
        assert isinstance(params["corridor_clearance_cells"], int)
        assert not isinstance(params["corridor_clearance_cells"], bool)
        assert params["corridor_start_exempt_cells"] == 1.5
        assert isinstance(params["corridor_start_exempt_cells"], float)


def test_corridor_defaults_reach_both_consumers_unchanged(n_drones_mod, world_sdf):
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf)
    for pilot in _pilot_nodes(actions):
        argv = _text_argv(pilot, context)
        assert int(_flag_value(argv, "--corridor-clearance-cells")) == R_DILATION_CELLS
        assert float(_flag_value(argv, "--corridor-start-exempt-cells")) == K_DILATION_EXEMPT_CELLS
    for node in _exploration_nodes(actions):
        params = _merged_dict_params(node, context)
        assert params["corridor_clearance_cells"] == R_DILATION_CELLS
        assert params["corridor_start_exempt_cells"] == K_DILATION_EXEMPT_CELLS
    actions, context = _resolve_n_drones(
        n_drones_mod, world_sdf, corridor_start_exempt_cells="3"
    )
    for node in _exploration_nodes(actions):
        value = _merged_dict_params(node, context)["corridor_start_exempt_cells"]
        assert value == 3.0 and isinstance(value, float)


def test_corridor_launch_layer_is_a_pure_pipe(n_drones_mod, world_sdf):
    actions, context = _resolve_n_drones(
        n_drones_mod, world_sdf, corridor_clearance_cells="9"
    )
    for pilot in _pilot_nodes(actions):
        assert int(_flag_value(_text_argv(pilot, context), "--corridor-clearance-cells")) == 9
    for node in _exploration_nodes(actions):
        assert _merged_dict_params(node, context)["corridor_clearance_cells"] == 9
    with pytest.raises(ValueError):
        _resolve_n_drones(n_drones_mod, world_sdf, corridor_clearance_cells="2.5")
