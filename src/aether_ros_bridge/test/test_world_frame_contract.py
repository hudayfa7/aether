# SPDX-License-Identifier: Apache-2.0
"""Tests that the N-drone launch hangs each drone's map frame under a shared world frame."""
import importlib.util
import os
import sys
import tempfile

import pytest

pytest.importorskip("launch", reason="C11 launch tests need the ROS `launch` package")
pytest.importorskip("launch_ros", reason="C11 launch tests need the ROS `launch_ros` package")

from launch.actions import DeclareLaunchArgument, OpaqueFunction  # noqa: E402
from launch.launch_context import LaunchContext  # noqa: E402
from launch.substitutions import TextSubstitution  # noqa: E402
from launch.utilities import perform_substitutions  # noqa: E402
from launch_ros.actions import Node  # noqa: E402
from launch_ros.utilities import evaluate_parameters  # noqa: E402

from n_drone_layout import (  # noqa: E402
    WORLD_FRAME,
    compute_ring_poses,
    format_spawn_pose,
    map_frame_for,
    world_anchor_tf_args,
)

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.normpath(os.path.join(_PKG_ROOT, os.pardir, os.pardir))
_LAUNCH_DIR = os.path.join(_PKG_ROOT, "launch")
_SCRIPTS_DIR = os.path.join(_REPO_ROOT, "scripts")


def _load_launch_module(filename, module_name):
    spec = importlib.util.spec_from_file_location(module_name, os.path.join(_LAUNCH_DIR, filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def n_drones_mod():
    return _load_launch_module("aether_n_drones_full.launch.py", "c11_n_drones_launch")


@pytest.fixture(scope="module")
def world_sdf(tmp_path_factory):
    path = tmp_path_factory.mktemp("c11_world") / "c11.sdf"
    path.write_text('<sdf version="1.9"><world name="c11_world"></world></sdf>\n')
    return str(path)


@pytest.fixture(autouse=True)
def _redirect_tempfile_litter(tmp_path, monkeypatch):
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))


def _resolve(module, overrides):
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


def _resolve_n(module, world, n, **overrides):
    seed = {"world": world, "px4_owned": "false", "rviz": "false", "num_drones": str(n)}
    seed.update(overrides)
    return _resolve(module, seed)


def _text_argv(node, context):
    argv = []
    for part in node.cmd:
        if part and all(isinstance(sub, TextSubstitution) for sub in part):
            argv.append(perform_substitutions(context, part))
    return argv


def _flag_value(argv, flag):
    assert flag in argv, f"{flag} missing from {argv}"
    idx = argv.index(flag)
    return argv[idx + 1]


def _static_tfs(actions, context):
    out = []
    for a in actions:
        if isinstance(a, Node) and a.node_package == "tf2_ros":
            out.append((_text_argv(a, context), a))
    return out


def _world_anchors(actions, context):
    return [(argv, n) for argv, n in _static_tfs(actions, context)
            if "--frame-id" in argv and _flag_value(argv, "--frame-id") == WORLD_FRAME]


def _camera_tfs(actions, context):
    return [(argv, n) for argv, n in _static_tfs(actions, context)
            if "--frame-id" in argv and _flag_value(argv, "--frame-id") != WORLD_FRAME]


def _exploration_nodes(actions):
    return [a for a in actions if isinstance(a, Node) and a.node_package == "aether_ros_bridge"]


def _pilot_nodes(actions):
    return [a for a in actions if isinstance(a, Node) and a.node_package == "aether_pilot"]


def _merged_dict_params(node, context):
    merged = {}
    for entry in evaluate_parameters(context, node._Node__parameters):
        assert isinstance(entry, dict)
        merged.update(entry)
    return merged


def _node_namespace(node, context):
    ns = node._Node__node_namespace
    return ns if isinstance(ns, str) else perform_substitutions(context, ns)


def test_one_world_anchor_per_drone_with_distinct_map_children(n_drones_mod, world_sdf):
    actions, context = _resolve_n(n_drones_mod, world_sdf, 3)
    anchors = _world_anchors(actions, context)
    assert len(anchors) == 3
    children = [_flag_value(argv, "--child-frame-id") for argv, _ in anchors]
    assert children == [map_frame_for(1), map_frame_for(2), map_frame_for(3)]
    assert children == ["drone_1/map", "drone_2/map", "drone_3/map"]
    assert len(set(children)) == 3
    for argv, _ in _static_tfs(actions, context):
        assert "map" not in argv, f"bare `map` frame in static TF argv {argv}"


def test_anchor_translation_is_the_declared_spawn_pose_identity_rotation(n_drones_mod, world_sdf):
    """Identity rotation: the EKF's ENU axes coincide with the gz world axes."""
    actions, context = _resolve_n(n_drones_mod, world_sdf, 4)
    poses = compute_ring_poses(4, 2.5, 0.1)
    anchors = _world_anchors(actions, context)
    pilots = _pilot_nodes(actions)
    assert len(anchors) == len(pilots) == 4
    for k, ((argv, _), pilot) in enumerate(zip(anchors, pilots), start=1):
        xyz = ",".join(_flag_value(argv, f) for f in ("--x", "--y", "--z"))
        assert xyz == format_spawn_pose(poses[k - 1])
        assert xyz == _flag_value(_text_argv(pilot, context), "--expected-spawn-gz")
        for rot in ("--roll", "--pitch", "--yaw", "--qx", "--qy", "--qz", "--qw"):
            assert rot not in argv
        # launch appends its own --ros-args tail, so the anchor args are an exact prefix.
        expected = world_anchor_tf_args(k, poses[k - 1])
        assert argv[:len(expected)] == expected
    x1 = float(_flag_value(anchors[0][0], "--x"))
    x3 = float(_flag_value(anchors[2][0], "--x"))
    assert x1 == -2.5 and x3 == 2.5


def test_every_exploration_node_targets_its_own_map_frame(n_drones_mod, world_sdf):
    actions, context = _resolve_n(n_drones_mod, world_sdf, 3)
    nodes = _exploration_nodes(actions)
    assert len(nodes) == 3
    seen = set()
    for node in nodes:
        ns = _node_namespace(node, context)
        k = int(ns.rsplit("_", 1)[1])
        params = _merged_dict_params(node, context)
        assert params["target_frame"] == map_frame_for(k) == f"{ns}/map"
        seen.add(params["target_frame"])
    assert len(seen) == 3


def test_tf_chain_world_map_base_camera_is_connected_with_the_shim(n_drones_mod, world_sdf):
    pytest.importorskip("rclpy", reason="px4_odom_shim imports rclpy at module scope")
    if _SCRIPTS_DIR not in sys.path:
        sys.path.insert(0, _SCRIPTS_DIR)
    import px4_odom_shim as shim

    actions, context = _resolve_n(n_drones_mod, world_sdf, 2)
    anchors = _world_anchors(actions, context)
    cams = _camera_tfs(actions, context)
    assert len(anchors) == len(cams) == 2
    for k, ((anchor_argv, _), (cam_argv, _)) in enumerate(zip(anchors, cams), start=1):
        ns = f"drone_{k}"
        assert _flag_value(anchor_argv, "--child-frame-id") == shim.map_frame_for(ns)
        assert shim.base_frame_for(ns) == _flag_value(cam_argv, "--frame-id")
        assert _flag_value(cam_argv, "--child-frame-id").startswith(f"x500_depth_{k}/")


def test_generated_rviz_fixed_frame_is_world(n_drones_mod):
    cfg = n_drones_mod._build_rviz_config(3)
    fixed = cfg["Visualization Manager"]["Global Options"]["Fixed Frame"]
    assert fixed == WORLD_FRAME == "world"
    assert fixed not in {map_frame_for(k) for k in (1, 2, 3)}


def test_radius_override_moves_the_world_anchors(n_drones_mod, world_sdf):
    for radius, expect_x in (("2.5", "-2.500000"), ("4.0", "-4.000000")):
        actions, context = _resolve_n(n_drones_mod, world_sdf, 2, radius=radius)
        argv, _ = _world_anchors(actions, context)[0]
        assert _flag_value(argv, "--x") == expect_x
        assert _flag_value(argv, "--z") == "0.100000"


@pytest.mark.parametrize("angle", ["90", "37.5", "-120"])
def test_spawn_angle_rotates_the_world_anchor_with_the_commanded_spawn(n_drones_mod, world_sdf, angle):
    from launch.actions import ExecuteProcess

    expect = [format_spawn_pose(p) for p in compute_ring_poses(2, 2.5, 0.1, float(angle))]
    assert expect[0] != format_spawn_pose(compute_ring_poses(2, 2.5, 0.1)[0])
    actions, context = _resolve_n(n_drones_mod, world_sdf, 2, spawn_angle=angle)
    anchors = _world_anchors(actions, context)
    pilots = _pilot_nodes(actions)
    assert len(anchors) == len(pilots) == 2
    for k, ((argv, _), pilot) in enumerate(zip(anchors, pilots), start=1):
        xyz = ",".join(_flag_value(argv, f) for f in ("--x", "--y", "--z"))
        assert xyz == expect[k - 1]
        assert xyz == _flag_value(_text_argv(pilot, context), "--expected-spawn-gz")
        assert _flag_value(argv, "--child-frame-id") == map_frame_for(k)
        for rot in ("--roll", "--pitch", "--yaw", "--qx", "--qy", "--qz", "--qw"):
            assert rot not in argv
    # Owned mode defers the anchor; the eager PX4 env must carry the same pose string.
    owned, ctx2 = _resolve(n_drones_mod, {"world": world_sdf, "px4_owned": "true", "rviz": "false", "num_drones": "2", "spawn_angle": angle})
    commanded = {}
    for a in owned:
        if isinstance(a, ExecuteProcess) and not isinstance(a, Node):
            env = {perform_substitutions(ctx2, key): perform_substitutions(ctx2, val) for key, val in (a.additional_env or [])}
            if env.get("PX4_GZ_MODEL") == "x500_depth":
                commanded[env["PX4_UXRCE_DDS_NS"]] = env["PX4_GZ_MODEL_POSE"]
    assert commanded == {"drone_1": expect[0], "drone_2": expect[1]}
