# SPDX-License-Identifier: Apache-2.0
"""Tests the launch hook that runs the indoor EKF helper before each drone's ROS side."""
import os

import pytest

pytest.importorskip("launch", reason="P0 launch tests need the ROS `launch` package")
pytest.importorskip("launch_ros", reason="P0 launch tests need the ROS `launch_ros` package")

from launch.actions import EmitEvent, ExecuteProcess, LogInfo, RegisterEventHandler  # noqa: E402
from launch.event_handlers import OnProcessExit, OnProcessIO  # noqa: E402
from launch.events import Shutdown  # noqa: E402
from launch.events.process import ProcessExited, ProcessIO  # noqa: E402
from launch.substitutions import TextSubstitution  # noqa: E402
from launch.utilities import perform_substitutions  # noqa: E402
from launch_ros.actions import Node  # noqa: E402

from n_drone_layout import PX4_READY_TOKEN, ekf_hook_count, indoor_ekf_cmd, sim_action_count  # noqa: E402
from test_launch_band_contract import (  # noqa: E402,F401  (fixtures re-exported on purpose)
    _merged_dict_params,
    _redirect_tempfile_litter,
    _resolve,
    _text_argv,
    n_drones_mod,
    world_sdf,
)

PX4_BIN = "./build/px4_sitl_default/bin/px4"
DRONE_SIDE_PACKAGES = {"tf2_ros", "aether_pilot", "aether_ros_bridge"}
ODOM_SHIM = "px4_odom_shim.py"


def _is_drone_side(entity, context):
    if isinstance(entity, Node):
        return entity.node_package in DRONE_SIDE_PACKAGES
    if isinstance(entity, ExecuteProcess):
        return any(tok.endswith(ODOM_SHIM) for tok in _argv(entity, context))
    return False


def _fingerprint(entity, context):
    if isinstance(entity, Node):
        params = tuple(sorted((k, repr(v)) for k, v in _merged_dict_params(entity, context).items()))
        return ("Node", entity.node_package, entity.node_executable, entity._Node__node_name, entity._Node__node_namespace, tuple(_text_argv(entity, context)), params)
    return ("ExecuteProcess", tuple(_argv(entity, context)))


def _drone_side_fingerprints(entities, context):
    return [_fingerprint(e, context) for e in entities if _is_drone_side(e, context)]


def _argv(action, context):
    assert not isinstance(action, Node)
    assert all(isinstance(sub, TextSubstitution) for part in action.cmd for sub in part)
    return [perform_substitutions(context, part) for part in action.cmd]


def _resolve_owned(module, world, num_drones):
    return _resolve(module, {"world": world, "px4_owned": "true", "rviz": "false", "num_drones": str(num_drones)})


def _plain_processes(actions):
    return [a for a in actions if isinstance(a, ExecuteProcess) and not isinstance(a, Node)]


def _px4_actions(actions, context):
    out = {}
    for a in _plain_processes(actions):
        argv = _argv(a, context)
        if argv[:1] == [PX4_BIN]:
            out[int(argv[argv.index("-i") + 1])] = a
    return out


def _handlers(actions, cls):
    return [a.event_handler for a in actions if isinstance(a, RegisterEventHandler) and isinstance(a.event_handler, cls)]


def _io_event(action, text: bytes, fd: int = 1):
    return ProcessIO(action=action, name="px4", cmd=[PX4_BIN], cwd=None, env=None, pid=4242, text=text, fd=fd)


def _exit_event(action, rc: int):
    return ProcessExited(action=action, name="helper", cmd=["python3"], cwd=None, env=None, pid=4243, returncode=rc)


def _fire(handler, action, context, text=b"INFO  [commander] Ready for takeoff!\n"):
    ev = _io_event(action, text)
    assert handler.matches(ev)
    res = handler.handle(ev, context)
    if not res:
        return None
    procs = [r for r in res if isinstance(r, ExecuteProcess)]
    assert len(procs) <= 1
    return procs[0] if procs else None


def test_owned_mode_first_ready_line_spawns_the_helper_for_that_instance(n_drones_mod, world_sdf):
    actions, context = _resolve_owned(n_drones_mod, world_sdf, 2)
    px4 = _px4_actions(actions, context)
    assert sorted(px4) == [1, 2]
    hooks = _handlers(actions, OnProcessIO)
    assert len(hooks) == ekf_hook_count(True, 2) == 2
    px4_dir = os.path.expanduser("~/PX4-Autopilot")
    spawned = {}
    for h in hooks:
        owners = [k for k, a in px4.items() if h.matches(_io_event(a, b"x"))]
        assert len(owners) == 1, "a hook must be bound to exactly one PX4 instance"
        k = owners[0]
        helper = _fire(h, px4[k], context)
        assert helper is not None, f"drone {k}: 'Ready for takeoff!' did not spawn the helper"
        argv = _argv(helper, context)
        assert argv == indoor_ekf_cmd(n_drones_mod.SHIM_DIR, k, px4_dir)
        assert argv[argv.index("--instance") + 1] == str(k)
        assert argv[1].endswith("px4_indoor_ekf.py") and os.path.exists(argv[1]), "the helper must be the tracked scripts/px4_indoor_ekf.py"
        spawned[k] = helper
    assert sorted(spawned) == [1, 2]


def test_hook_fires_once_and_only_on_the_token(n_drones_mod, world_sdf):
    actions, context = _resolve_owned(n_drones_mod, world_sdf, 1)
    px4 = _px4_actions(actions, context)[1]
    (hook,) = _handlers(actions, OnProcessIO)
    assert _fire(hook, px4, context, b"INFO  [init] PX4_GZ_MODEL_POSE set, spawning at: -2.5,0,0.1\n") is None
    assert _fire(hook, px4, context, b"INFO  [gz_bridge] world: aether_gen_seed_42, model name: x500_depth_1\n") is None
    assert _fire(hook, px4, context) is not None
    assert _fire(hook, px4, context) is None
    assert _fire(hook, px4, context, b"pxh> \x1b[1;32mINFO  [commander] Ready for takeoff!\x1b[0m\n") is None
    fresh_actions, fresh_context = _resolve_owned(n_drones_mod, world_sdf, 1)
    (fresh_hook,) = _handlers(fresh_actions, OnProcessIO)
    fresh_px4 = _px4_actions(fresh_actions, fresh_context)[1]
    assert fresh_hook.handle(_io_event(fresh_px4, PX4_READY_TOKEN.encode(), fd=2), fresh_context) is None


def test_hook_tolerates_the_token_split_across_two_stdout_chunks(n_drones_mod, world_sdf):
    actions, context = _resolve_owned(n_drones_mod, world_sdf, 1)
    px4 = _px4_actions(actions, context)[1]
    (hook,) = _handlers(actions, OnProcessIO)
    assert _fire(hook, px4, context, b"INFO  [commander] Ready for ta") is None
    assert _fire(hook, px4, context, b"keoff!\n") is not None
    assert _fire(hook, px4, context) is None


def _helper_and_exit_handler(actions, context, px4, hooks, exits, k):
    h = next(h for h in hooks if h.matches(_io_event(px4[k], b"x")))
    helper = _fire(h, px4[k], context)
    bound = [e for e in exits if e.matches(_exit_event(helper, 1))]
    assert len(bound) == 1, f"drone {k}: exactly one exit handler must be bound to its helper"
    (eh,) = bound
    assert not eh.matches(_exit_event(px4[k], 1)), "the exit handler must not watch the PX4 process"
    return helper, eh


def test_helper_nonzero_exit_emits_shutdown_and_no_ros_side(n_drones_mod, world_sdf):
    actions, context = _resolve_owned(n_drones_mod, world_sdf, 2)
    px4 = _px4_actions(actions, context)
    hooks, exits = _handlers(actions, OnProcessIO), _handlers(actions, OnProcessExit)
    assert len(exits) == 2
    for k in (1, 2):
        helper, eh = _helper_and_exit_handler(actions, context, px4, hooks, exits, k)
        for rc in (1, 2, 124):
            res = eh.handle(_exit_event(helper, rc), context)
            emits = [r for r in res if isinstance(r, EmitEvent)]
            assert len(emits) == 1 and isinstance(emits[0].event, Shutdown)
            reason = emits[0].event.reason
            assert f"drone_{k}" in reason and "indoor EKF" in reason and f"rc={rc}" in reason
            assert _drone_side_fingerprints(res, context) == [], f"drone {k}: rc={rc} must start no ROS side"
            assert len(res) == 1


def test_owned_mode_ros_side_is_deferred_until_the_helper_exits_zero(n_drones_mod, world_sdf):
    owned, ctx_o = _resolve_owned(n_drones_mod, world_sdf, 2)
    assert _drone_side_fingerprints(owned, ctx_o) == [], "owned mode must not start the ROS side at t=0"
    assert [n for n in owned if isinstance(n, Node) and n.node_package == "ros_gz_bridge"], "the gz bridge stays eager"
    unowned, ctx_u = _resolve(n_drones_mod, {"world": world_sdf, "px4_owned": "false", "rviz": "false", "num_drones": "2"})
    expected_all = _drone_side_fingerprints(unowned, ctx_u)
    assert expected_all, "un-owned mode starts the ROS side eagerly"
    per_drone_n = len(expected_all) // 2
    assert per_drone_n * 2 == len(expected_all) and per_drone_n >= 4  # cam TF + shim + pilot + AETHER node per drone
    expected = {1: expected_all[:per_drone_n], 2: expected_all[per_drone_n:]}
    assert expected[1] != expected[2]

    px4 = _px4_actions(owned, ctx_o)
    hooks, exits = _handlers(owned, OnProcessIO), _handlers(owned, OnProcessExit)
    returned = {}
    for k in (1, 2):
        helper, eh = _helper_and_exit_handler(owned, ctx_o, px4, hooks, exits, k)
        res = eh.handle(_exit_event(helper, 0), ctx_o)
        assert res, f"drone {k}: rc=0 must return the ROS side"
        assert not [r for r in res if isinstance(r, EmitEvent)], "rc=0 never shuts down"
        assert isinstance(res[0], LogInfo)
        banner = perform_substitutions(ctx_o, res[0].msg)
        assert f"[P0] drone_{k}" in banner and "indoor EKF applied" in banner and "safe to arm" in banner
        got = _drone_side_fingerprints(res, ctx_o)
        assert got == expected[k], f"drone {k}: the deferred set must be exactly the un-owned per-drone set"
        assert len(res) == 1 + len(got), "nothing but the banner and the per-drone set"
        returned[k] = got
    assert returned[1] + returned[2] == expected_all
    # The pilot for drone K (the process that arms) is among the deferred entities.
    for k in (1, 2):
        assert any(fp[0] == "Node" and fp[1] == "aether_pilot" and str(k) == fp[5][fp[5].index("--drone-id") + 1] for fp in returned[k])


def test_unowned_mode_has_no_hook_and_no_helper_and_an_eager_ros_side(n_drones_mod, world_sdf):
    actions, context = _resolve(n_drones_mod, {"world": world_sdf, "px4_owned": "false", "rviz": "false", "num_drones": "2"})
    assert not [a for a in actions if isinstance(a, RegisterEventHandler)]
    assert not [a for a in _plain_processes(actions) if any("px4_indoor_ekf" in tok for tok in _argv(a, context))]
    assert not _px4_actions(actions, context)
    assert sim_action_count(False, 2) == 0 and ekf_hook_count(False, 2) == 0
    eager = _drone_side_fingerprints(actions, context)
    assert len([fp for fp in eager if fp[0] == "Node" and fp[1] == "aether_pilot"]) == 2
    assert len([fp for fp in eager if fp[0] == "Node" and fp[1] == "aether_ros_bridge"]) == 2
    assert len([fp for fp in eager if fp[0] == "ExecuteProcess"]) == 2  # the two odom shims
    from launch.actions import DeclareLaunchArgument
    desc = next(e.description for e in n_drones_mod.generate_launch_description().entities if isinstance(e, DeclareLaunchArgument) and e.name == "px4_owned")
    assert "px4_indoor_ekf.py --instance K" in desc and "Ready for takeoff!" in desc
    assert "safe to arm" in desc and "ONLY after that helper" in desc
    for token in ("EKF2_HGT_REF=0", "EKF2_GPS_CTRL=5", "EKF2_MAG_TYPE=1", "SENS_MAG_RATE=50"):
        assert token in desc, token
