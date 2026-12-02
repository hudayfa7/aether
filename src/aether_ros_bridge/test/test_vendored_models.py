# SPDX-License-Identifier: Apache-2.0
"""Hermetic tests for the vendored gz models in models/ and the gz resource path."""
import importlib.util
import os
import tempfile
import xml.etree.ElementTree as ET

import pytest

from n_drone_layout import build_bridge_entries, gz_resource_path

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.normpath(os.path.join(_PKG_ROOT, os.pardir, os.pardir))
_MODELS_DIR = os.path.join(_REPO_ROOT, "models")
_OAKD_DIR = os.path.join(_MODELS_DIR, "OakD-Lite")
_X500D_DIR = os.path.join(_MODELS_DIR, "x500_depth")
_LAUNCH_DIR = os.path.join(_PKG_ROOT, "launch")

_EXPECTED_LINK = "OakD-Lite/base_link"
_EXPECTED_DEPTH_SENSOR = "StereoOV7251"


def _root(path):
    return ET.parse(path).getroot()


def _oakd_link():
    links = _root(os.path.join(_OAKD_DIR, "model.sdf")).findall("./model/link")
    assert len(links) == 1, "vendored OakD-Lite must have exactly one link"
    return links[0]


def test_vendored_oakd_sensors_have_no_flat_topic():
    """A flat <topic> would make every drone publish on the same gz topic."""
    link = _oakd_link()
    sensors = {s.get("name"): s for s in link.findall("sensor")}
    assert set(sensors) == {"IMX214", _EXPECTED_DEPTH_SENSOR}
    assert sensors[_EXPECTED_DEPTH_SENSOR].get("type") == "depth_camera"
    for name, sensor in sensors.items():
        assert sensor.find("topic") is None, f"sensor {name} carries a flat <topic>"


def test_vendored_x500_depth_includes_model_uri_and_joint_matches_link():
    model = _root(os.path.join(_X500D_DIR, "model.sdf")).find("model")
    uris = [inc.findtext("uri") for inc in model.findall("include")]
    assert uris.count("model://OakD-Lite") == 1
    assert "x500" in uris
    joints = [j for j in model.findall("joint") if j.get("name") == "CameraJoint"]
    assert len(joints) == 1
    assert joints[0].findtext("child") == _oakd_link().get("name") == _EXPECTED_LINK
    assert joints[0].findtext("parent") == "base_link"


def test_vendored_oakd_dir_name_matches_model_uri():
    assert os.path.basename(_OAKD_DIR) == "OakD-Lite"
    cfg = _root(os.path.join(_OAKD_DIR, "model.config"))
    assert cfg.findtext("name") == "OakD-Lite"
    sdf_rel = cfg.findtext("sdf")
    assert sdf_rel and os.path.isfile(os.path.join(_OAKD_DIR, sdf_rel))


def test_vendored_models_have_no_network_uris_and_mesh_is_present():
    mesh_uris = []
    for path in (os.path.join(_OAKD_DIR, "model.sdf"), os.path.join(_X500D_DIR, "model.sdf")):
        for uri in _root(path).iter("uri"):
            assert not uri.text.startswith(("http://", "https://")), f"{path}: {uri.text}"
            if uri.text.startswith("model://OakD-Lite/"):
                mesh_uris.append(uri.text)
    assert mesh_uris == ["model://OakD-Lite/meshes/OakDLite.dae"]
    rel = mesh_uris[0][len("model://OakD-Lite/"):]
    assert os.path.isfile(os.path.join(_OAKD_DIR, rel))


def test_bridge_gz_path_embeds_vendored_link_and_sensor_names():
    link = _oakd_link()
    depth = [s for s in link.findall("sensor") if s.get("type") == "depth_camera"]
    assert len(depth) == 1
    suffix = f"/link/{link.get('name')}/sensor/{depth[0].get('name')}/depth_image/points"
    for k in (1, 3):
        entry = build_bridge_entries(k, "w")[k]
        assert entry["ros_topic_name"] == f"/drone_{k}/cloud"
        assert entry["gz_topic_name"] == f"/world/w/model/x500_depth_{k}{suffix}"


def test_gz_resource_path_models_dir_first_and_inherited_order_kept():
    out = gz_resource_path("/ws/models", "/px4/models:/px4/worlds:/other")
    assert out.split(":") == ["/ws/models", "/px4/models", "/px4/worlds", "/other"]
    assert gz_resource_path("/ws/models", "") == "/ws/models"


def test_gz_resource_path_drops_empty_entries_and_duplicates_of_models_dir():
    out = gz_resource_path("/ws/models", ":/px4/models::/ws/models:/px4/worlds:")
    assert out.split(":") == ["/ws/models", "/px4/models", "/px4/worlds"]
    again = gz_resource_path("/ws/models", out)
    assert again == out


def _load_launch_module(filename, module_name):
    spec = importlib.util.spec_from_file_location(module_name, os.path.join(_LAUNCH_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _resolve(module, overrides):
    from launch.actions import DeclareLaunchArgument, OpaqueFunction
    from launch.launch_context import LaunchContext

    context = LaunchContext()
    context.launch_configurations.update(overrides)
    opaque = None
    for entity in module.generate_launch_description().entities:
        if isinstance(entity, DeclareLaunchArgument):
            entity.execute(context)
        elif isinstance(entity, OpaqueFunction):
            assert opaque is None
            opaque = entity
    assert opaque is not None
    return opaque.execute(context), context


def _env_of(action, context):
    from launch.utilities import perform_substitutions

    return {
        perform_substitutions(context, k): perform_substitutions(context, v)
        for k, v in (action.additional_env or [])
    }


def test_owned_mode_px4_processes_carry_models_dir_first(tmp_path, monkeypatch):
    pytest.importorskip("launch")
    pytest.importorskip("launch_ros")
    from launch.actions import ExecuteProcess
    from launch_ros.actions import Node

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setenv("GZ_SIM_RESOURCE_PATH", "/px4/models:/px4/worlds")
    world = tmp_path / "w.sdf"
    world.write_text('<sdf version="1.9"><world name="c10_world"></world></sdf>\n')
    module = _load_launch_module("aether_n_drones_full.launch.py", "c10_n_drones_launch")
    monkeypatch.chdir(tmp_path)
    actions, context = _resolve(module, {
        "world": str(world), "px4_owned": "true", "rviz": "false", "num_drones": "2",
        "models_dir": "rel_models",
    })
    # launch_ros Node subclasses ExecuteProcess, so Nodes are excluded explicitly.
    from launch.utilities import perform_substitutions

    raw = [a for a in actions if isinstance(a, ExecuteProcess) and not isinstance(a, Node)]
    px4 = [a for a in raw if _env_of(a, context).get("PX4_GZ_MODEL") == "x500_depth"]
    agents = [a for a in raw if perform_substitutions(context, a.cmd[0]) == "MicroXRCEAgent"]
    assert len(px4) == 2 and len(agents) == 1
    expected = f"{tmp_path / 'rel_models'}:/px4/models:/px4/worlds"
    for a in px4:
        assert _env_of(a, context)["GZ_SIM_RESOURCE_PATH"] == expected
    assert "GZ_SIM_RESOURCE_PATH" not in _env_of(agents[0], context)


def test_models_dir_default_is_the_repo_models_dir():
    pytest.importorskip("launch")
    pytest.importorskip("launch_ros")
    from launch.actions import DeclareLaunchArgument
    from launch.launch_context import LaunchContext
    from launch.utilities import perform_substitutions

    module = _load_launch_module("aether_n_drones_full.launch.py", "c10_n_drones_launch_default")
    context = LaunchContext()
    defaults = {
        e.name: perform_substitutions(context, e.default_value)
        for e in module.generate_launch_description().entities
        if isinstance(e, DeclareLaunchArgument) and e.default_value is not None
    }
    ws = os.environ.get("AETHER_WS", os.path.expanduser("~/aether_ws"))
    assert defaults["models_dir"] == os.path.join(ws, "models")
