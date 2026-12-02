# SPDX-License-Identifier: Apache-2.0
"""Launch contract: the heading-gate band reaches every pilot, only the floor reaches nodes."""
import pytest

pytest.importorskip("launch", reason="launch tests need the ROS `launch` package")
pytest.importorskip("launch_ros", reason="launch tests need the ROS `launch_ros` package")

from aether_pilot.safety import (  # noqa: E402
    HEADING_GATE_FLOOR_DEG,
    HEADING_GATE_FULL_DEG,
    validate_heading_gate_params,
)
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

_FLAGS = ("--heading-gate-full-deg", "--heading-gate-floor-deg")


def test_heading_gate_defaults_equal_pilot_safety_constants(n_drones_mod):
    defaults = _declared_defaults(n_drones_mod)
    full = float(defaults["heading_gate_full_deg"])
    floor = float(defaults["heading_gate_floor_deg"])
    assert full == HEADING_GATE_FULL_DEG == 20.0
    assert floor == HEADING_GATE_FLOOR_DEG == 60.0
    validate_heading_gate_params(full, floor)


def test_heading_gate_defaults_reach_every_pilot_once_and_the_floor_every_node(
    n_drones_mod, world_sdf
):
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf)
    pilots = _pilot_nodes(actions)
    assert len(pilots) == 2
    for pilot in pilots:
        argv = _text_argv(pilot, context)
        for flag in _FLAGS:
            assert argv.count(flag) == 1, (flag, argv)
        assert float(_flag_value(argv, "--heading-gate-full-deg")) == HEADING_GATE_FULL_DEG
        assert float(_flag_value(argv, "--heading-gate-floor-deg")) == HEADING_GATE_FLOOR_DEG
    nodes = _exploration_nodes(actions)
    assert len(nodes) == 2
    for node in nodes:
        params = _merged_dict_params(node, context)
        heading = {key: value for key, value in params.items() if "heading" in key}
        assert heading == {"heading_gate_floor_deg": HEADING_GATE_FLOOR_DEG}, heading
        assert isinstance(heading["heading_gate_floor_deg"], float)


def test_one_heading_gate_override_feeds_every_pilot_including_off(
    n_drones_mod, world_sdf
):
    for full, floor in (("15", "45.5"), ("0", "0")):
        actions, context = _resolve_n_drones(
            n_drones_mod,
            world_sdf,
            heading_gate_full_deg=full,
            heading_gate_floor_deg=floor,
        )
        pilots = _pilot_nodes(actions)
        assert len(pilots) == 2
        for pilot in pilots:
            argv = _text_argv(pilot, context)
            assert float(_flag_value(argv, "--heading-gate-full-deg")) == float(full)
            assert float(_flag_value(argv, "--heading-gate-floor-deg")) == float(floor)
        for node in _exploration_nodes(actions):
            params = _merged_dict_params(node, context)
            assert params["heading_gate_floor_deg"] == float(floor)
            assert "heading_gate_full_deg" not in params


def test_heading_gate_launch_layer_is_a_pure_pipe(n_drones_mod, world_sdf):
    actions, context = _resolve_n_drones(
        n_drones_mod, world_sdf, heading_gate_floor_deg="270"
    )
    for pilot in _pilot_nodes(actions):
        assert float(_flag_value(_text_argv(pilot, context), "--heading-gate-floor-deg")) == 270.0
    with pytest.raises(ValueError):
        validate_heading_gate_params(HEADING_GATE_FULL_DEG, 270.0)
    actions, context = _resolve_n_drones(
        n_drones_mod, world_sdf, heading_gate_full_deg="0"
    )
    for pilot in _pilot_nodes(actions):
        argv = _text_argv(pilot, context)
        full = float(_flag_value(argv, "--heading-gate-full-deg"))
        floor = float(_flag_value(argv, "--heading-gate-floor-deg"))
        assert (full, floor) == (0.0, HEADING_GATE_FLOOR_DEG)
        with pytest.raises(ValueError, match="NOT off"):
            validate_heading_gate_params(full, floor)
    with pytest.raises(ValueError):
        _resolve_n_drones(n_drones_mod, world_sdf, heading_gate_full_deg="twenty")
