# SPDX-License-Identifier: Apache-2.0
"""Tests that the launch files route altitude-band arguments; no process is started."""
import importlib.util
import os
import sys
import tempfile

import pytest

pytest.importorskip("launch", reason="EX6 launch tests need the ROS `launch` package")
pytest.importorskip("launch_ros", reason="EX6 launch tests need the ROS `launch_ros` package")

from launch.actions import DeclareLaunchArgument, OpaqueFunction  # noqa: E402
from launch.launch_context import LaunchContext  # noqa: E402
from launch.substitutions import TextSubstitution  # noqa: E402
from launch.utilities import perform_substitutions  # noqa: E402
from launch_ros.actions import Node  # noqa: E402
from launch_ros.utilities import evaluate_parameters  # noqa: E402

from aether_pilot.altitude import (  # noqa: E402
    MAX_ALT_M_ENU,
    MIN_ALT_M_ENU,
    TAKEOFF_ALT_M_ENU,
)
from n_drone_layout import px4_owned_str_to_bool  # noqa: E402

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LAUNCH_DIR = os.path.join(_PKG_ROOT, "launch")


def _load_launch_module(filename, module_name):
    spec = importlib.util.spec_from_file_location(
        module_name, os.path.join(_LAUNCH_DIR, filename)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def n_drones_mod():
    return _load_launch_module(
        "aether_n_drones_full.launch.py", "ex6_n_drones_launch"
    )


@pytest.fixture(scope="module")
def explore_mod():
    return _load_launch_module("explore.launch.py", "ex6_explore_launch")


@pytest.fixture(scope="module")
def world_sdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("ex6_world") / "ex6_band_test.sdf"
    path.write_text(
        '<sdf version="1.9"><world name="ex6_band_test_world"></world></sdf>\n'
    )
    return str(path)


@pytest.fixture(autouse=True)
def _redirect_tempfile_litter(tmp_path, monkeypatch):
    """The launcher writes its bridge YAML with delete=False; keep it in tmp_path."""
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def _declared_defaults(module):
    context = LaunchContext()
    defaults = {}
    for entity in module.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            defaults[entity.name] = (
                None
                if entity.default_value is None
                else perform_substitutions(context, entity.default_value)
            )
    return defaults


def _resolve(module, overrides):
    context = LaunchContext()
    context.launch_configurations.update(overrides)
    opaque = None
    for entity in module.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
        elif isinstance(entity, OpaqueFunction):
            assert opaque is None, "expected exactly ONE OpaqueFunction"
            opaque = entity
    assert opaque is not None, "launcher lost its OpaqueFunction resolution body"
    return opaque.execute(context), context


def _resolve_n_drones(module, world, **band_overrides):
    overrides = {
        "world": world,
        "px4_owned": "false",
        "rviz": "false",
        "num_drones": "2",
    }
    overrides.update(band_overrides)
    return _resolve(module, overrides)


def _pilot_nodes(actions):
    return [
        a for a in actions if isinstance(a, Node) and a.node_package == "aether_pilot"
    ]


def _exploration_nodes(actions):
    return [
        a
        for a in actions
        if isinstance(a, Node) and a.node_package == "aether_ros_bridge"
    ]


def _text_argv(node, context):
    """Plain-text argv tokens in order; package lookups and other substitutions are skipped."""
    argv = []
    for part in node.cmd:
        if part and all(isinstance(sub, TextSubstitution) for sub in part):
            argv.append(perform_substitutions(context, part))
    return argv


def _flag_value(argv, flag):
    assert flag in argv, f"{flag} missing from pilot argv {argv}"
    idx = argv.index(flag)
    assert idx + 1 < len(argv), f"{flag} has no adjacent value in {argv}"
    return argv[idx + 1]


def _merged_dict_params(node, context):
    """Merged parameter dicts, read from the private _Node__parameters (no public accessor)."""
    merged = {}
    for entry in evaluate_parameters(context, node._Node__parameters):
        assert isinstance(entry, dict), (
            f"non-dict parameters entry {entry!r}: a params-file entry "
            "crept back into the launch wiring (R0 regression)"
        )
        merged.update(entry)
    return merged


def test_n_drones_band_defaults_equal_altitude_constants(n_drones_mod):
    defaults = _declared_defaults(n_drones_mod)
    assert float(defaults["max_alt"]) == MAX_ALT_M_ENU
    assert float(defaults["takeoff_alt"]) == TAKEOFF_ALT_M_ENU
    assert float(defaults["gain_band_margin_z"]) == 0.0
    assert px4_owned_str_to_bool(defaults["gain_band_enabled"]) is True


def test_explore_defaults_parity_and_no_dead_args(explore_mod, n_drones_mod):
    defaults = _declared_defaults(explore_mod)
    scored = _declared_defaults(n_drones_mod)
    for name in ("max_alt", "gain_band_margin_z", "gain_band_enabled"):
        assert defaults[name] == scored[name], name
    assert float(defaults["max_alt"]) == MAX_ALT_M_ENU
    assert float(defaults["gain_band_margin_z"]) == 0.0
    assert px4_owned_str_to_bool(defaults["gain_band_enabled"]) is True
    assert "takeoff_alt" not in defaults
    assert "min_alt" not in defaults
    assert "min_alt" not in _declared_defaults(n_drones_mod)


def test_one_max_alt_override_feeds_pilot_cli_and_all_node_params(
    n_drones_mod, world_sdf
):
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf, max_alt="2.7")
    pilots = _pilot_nodes(actions)
    exploration = _exploration_nodes(actions)
    assert len(pilots) == 2 and len(exploration) == 2

    for pilot in pilots:
        argv = _text_argv(pilot, context)
        assert float(_flag_value(argv, "--max-alt")) == 2.7

    drone_ids = []
    for node in exploration:
        params = _merged_dict_params(node, context)
        assert params["flight_band_max_z"] == 2.7
        assert isinstance(params["flight_band_max_z"], float)
        assert "swarm_penalty" in params
        drone_ids.append(params["drone_id"])
    assert sorted(drone_ids) == [1, 2]


def test_takeoff_alt_reaches_pilot_only(n_drones_mod, world_sdf):
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf, takeoff_alt="1.6")
    pilots = _pilot_nodes(actions)
    assert pilots
    for pilot in pilots:
        argv = _text_argv(pilot, context)
        assert float(_flag_value(argv, "--takeoff-alt")) == 1.6
    for node in _exploration_nodes(actions):
        assert "takeoff_alt" not in _merged_dict_params(node, context)


def test_margin_reaches_node_only(n_drones_mod, world_sdf):
    actions, context = _resolve_n_drones(
        n_drones_mod, world_sdf, gain_band_margin_z="0.5"
    )
    exploration = _exploration_nodes(actions)
    assert exploration
    for node in exploration:
        params = _merged_dict_params(node, context)
        assert params["gain_band_margin_z"] == 0.5
        assert isinstance(params["gain_band_margin_z"], float)
    for pilot in _pilot_nodes(actions):
        argv = _text_argv(pilot, context)
        assert not any("margin" in token for token in argv)


def test_flight_band_min_z_is_the_constant(n_drones_mod, world_sdf):
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf)
    exploration = _exploration_nodes(actions)
    assert exploration
    for node in exploration:
        params = _merged_dict_params(node, context)
        assert params["flight_band_min_z"] == MIN_ALT_M_ENU
        assert isinstance(params["flight_band_min_z"], float)


def test_n_drones_enabled_maps_mode_1_disabled_maps_mode_0(n_drones_mod, world_sdf):
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf)
    exploration = _exploration_nodes(actions)
    assert exploration
    for node in exploration:
        mode = _merged_dict_params(node, context)["gain_band_mode"]
        assert mode == 1
        assert isinstance(mode, int) and not isinstance(mode, bool)

    actions, context = _resolve_n_drones(
        n_drones_mod, world_sdf, gain_band_enabled="false"
    )
    for node in _exploration_nodes(actions):
        mode = _merged_dict_params(node, context)["gain_band_mode"]
        assert mode == 0
        assert isinstance(mode, int) and not isinstance(mode, bool)


def test_explore_enabled_mapping(explore_mod):
    actions, context = _resolve(explore_mod, {})
    [node] = _exploration_nodes(actions)
    assert _merged_dict_params(node, context)["gain_band_mode"] == 1

    actions, context = _resolve(explore_mod, {"gain_band_enabled": "false"})
    [node] = _exploration_nodes(actions)
    assert _merged_dict_params(node, context)["gain_band_mode"] == 0


def test_garbage_gain_band_enabled_fails_loud(n_drones_mod, explore_mod, world_sdf):
    with pytest.raises(ValueError):
        _resolve_n_drones(n_drones_mod, world_sdf, gain_band_enabled="ture")
    with pytest.raises(ValueError):
        _resolve(explore_mod, {"gain_band_enabled": "ture"})


def test_int_looking_max_alt_arrives_as_float(n_drones_mod, world_sdf):
    """An untyped max_alt:=4 would become an int and fail the node's double parameter."""
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf, max_alt="4")
    exploration = _exploration_nodes(actions)
    assert exploration
    for node in exploration:
        params = _merged_dict_params(node, context)
        assert params["flight_band_max_z"] == 4.0
        assert isinstance(params["flight_band_max_z"], float)
        mode = params["gain_band_mode"]
        assert isinstance(mode, int) and not isinstance(mode, bool)


def test_launch_module_import_pulls_no_px4_or_pilot_node():
    """pilot_node exits without px4_msgs, so a launch file importing it would break ros2 launch."""
    for ghost in ("px4_msgs", "aether_pilot.pilot_node"):
        sys.modules.pop(ghost, None)
    _load_launch_module("aether_n_drones_full.launch.py", "ex6_hygiene_n_drones")
    _load_launch_module("explore.launch.py", "ex6_hygiene_explore")
    assert "px4_msgs" not in sys.modules
    assert "aether_pilot.pilot_node" not in sys.modules


def test_inverted_band_passes_through_unvalidated(n_drones_mod, world_sdf):
    """Validation belongs to the pilot and the Rust core; the launch layer passes values raw."""
    actions, context = _resolve_n_drones(n_drones_mod, world_sdf, max_alt="0.5")
    pilots = _pilot_nodes(actions)
    exploration = _exploration_nodes(actions)
    assert pilots and exploration
    for pilot in pilots:
        argv = _text_argv(pilot, context)
        assert float(_flag_value(argv, "--max-alt")) == 0.5
    for node in exploration:
        assert _merged_dict_params(node, context)["flight_band_max_z"] == 0.5
