# SPDX-License-Identifier: Apache-2.0
"""Tests for process-group reaping, preflight helpers, the manifest reader and shim readiness."""
import inspect
import json
import os
import signal
import subprocess
import time

import pytest

from aether_harness import orchestrator, preflight, procs
from aether_harness.verdict.__main__ import manifest_fields


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


def _child_pid_of(leader_pid: int, timeout: float = 5.0) -> int:
    t0 = time.time()
    while time.time() - t0 < timeout:
        members = [pid for pid, _ in procs.pids_in_groups({leader_pid}) if pid != leader_pid]
        if members:
            return members[0]
        time.sleep(0.05)
    raise AssertionError("no child appeared in the group")


def test_PR1_child_that_outlives_its_leader_is_reaped(tmp_path):
    reg = procs.ProcessRegistry(str(tmp_path), log=lambda *_: None)
    p = reg.start("leader", ["bash", "-c", "trap '' INT; sleep 300 & exit 0"])
    child = _child_pid_of(p.pid)
    p.popen.wait(timeout=5)
    assert not p.alive() and _alive(child)
    assert procs.proc_pgid(child) == p.pgid == p.pid
    reg.stop("leader", sig=signal.SIGINT, timeout=1.0, group=True)
    time.sleep(0.2)
    assert not _alive(child), "straggler survived stop() of an already-dead leader"
    assert procs.pids_in_groups({p.pgid}) == []


def test_PR2_int_immune_child_is_killed_by_escalation(tmp_path):
    reg = procs.ProcessRegistry(str(tmp_path), log=lambda *_: None)
    p = reg.start("leader", ["bash", "-c", "(trap '' INT TERM; sleep 300) & wait"])
    child = _child_pid_of(p.pid)
    reg.stop("leader", sig=signal.SIGINT, timeout=1.0, group=True)
    time.sleep(0.2)
    assert not _alive(child)
    assert reg.sweep() == []


def test_PR3_force_kill_all_and_sweep(tmp_path):
    reg = procs.ProcessRegistry(str(tmp_path), log=lambda *_: None)
    pa = reg.start("a", ["bash", "-c", "trap '' INT TERM; sleep 300"])
    pb = reg.start("b", ["bash", "-c", "trap '' INT TERM; sleep 300 & wait"])
    cb = _child_pid_of(pb.pid)
    time.sleep(0.3)
    reg.force_kill_all()
    t0 = time.time()
    while time.time() - t0 < 3.0 and (pa.alive() or pb.alive() or _alive(cb)):
        pa.popen.poll()
        pb.popen.poll()
        time.sleep(0.05)
    assert not pa.alive() and not pb.alive() and not _alive(cb)
    assert reg.sweep() == []
    assert (tmp_path / "pids" / "a.pgid").read_text().strip() == str(pa.pid)


def test_PF1_free_space_floor(tmp_path):
    ok, free = preflight.check_free_space(str(tmp_path), floor_gb=0.0)
    assert ok and free > 0
    ok, _ = preflight.check_free_space(str(tmp_path), floor_gb=1e9)
    assert not ok


def test_PF2_udp_port_probe_names_the_owner(tmp_path):
    import socket
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    try:
        hit = preflight.udp_port_in_use(port)
        assert hit is not None and hit["pid"] == os.getpid()
        assert preflight.udp_port_in_use(1) is None
    finally:
        s.close()
    fake = tmp_path / "udp"
    fake.write_text("  sl  local_address rem_address   st tx_queue rx_queue tr tm->when retrnsmt   uid  timeout inode ref pointer drops\n"
                    "   0: 00000000:22B8 00000000:0000 07 00000000:00000000 00:00000000 00000000  1000        0 424242 2 0000000000000000 0\n")
    hit = preflight.udp_port_in_use(8888, proc_net_udp=str(fake))
    assert hit is not None and hit["inode"] == "424242"


def test_PF3_agent_log_problem():
    assert preflight.agent_log_problem("bind error | port: 8888, errno: 98\nError while starting IPvX agent!\n") is not None
    assert preflight.agent_log_problem("[1234] info | UDPv4AgentLinux.cpp | init | running...\n") is None


def test_PF4_px4_param_allowlist():
    text = ("Symbols: x = used, + = saved, * = unsaved\n"
            "x + CAL_ACC0_ID [16,62] : 1310988\n"
            "x + COM_FLIGHT_UUID [259,461] : 1\n"
            "x + EKF2_MAG_DECL [371,573] : 3.2287\n"
            "x + SENS_DPRES_OFF [813,1291] : 0.0010\n"
            "x + UXRCE_DDS_DOM_ID [940,1675] : 0\n"
            "x * COM_ARM_WO_GPS [250,450] : 1\n"
            "\n 946/1718 parameters used.\n")
    params = preflight.parse_param_show(text)
    assert params["CAL_ACC0_ID"] == "1310988" and params["COM_ARM_WO_GPS"] == "1" and len(params) == 6
    assert preflight.px4_params_not_allowed(params) == {}
    params["MPC_XY_VEL_MAX"] = "3.0"
    # The harness sets EKF2_HGT_REF and EKF2_GPS_CTRL; any other EKF2_* change is foreign.
    params["EKF2_HGT_REF"] = "0"
    params["EKF2_BARO_CTRL"] = "0"
    assert preflight.px4_params_not_allowed(params) == {"MPC_XY_VEL_MAX": "3.0", "EKF2_BARO_CTRL": "0"}


def test_PF5_px4_msgs_shape_pin():
    good = {"VehicleOdometry": 13, "VehicleStatus": 37, "TrajectorySetpoint": 7, "VehicleCommand": 15}
    assert preflight.px4_msgs_shape_mismatch(good) == {}
    wrong = dict(good, VehicleStatus=39)
    assert preflight.px4_msgs_shape_mismatch(wrong) == {"VehicleStatus": (39, 37)}
    assert preflight.px4_msgs_shape_mismatch({}) == {k: (None, v) for k, v in good.items()}


def test_PF6_foreign_pattern_and_self_markers():
    table = [
        (100, 1, "ros2 run tf2_ros static_transform_publisher 0 0 0 0 0 0 map odom"),
        (101, 1, "/usr/bin/python3 /opt/ros/humble/bin/ros2 launch aether_ros_bridge aether_n_drones_full.launch.py"),
        (102, 1, "bash -c grep gz sim /tmp/x"),  # a shell whose cmdline contains 'grep ' is NOT self-marked
        (200, 1, "bash scripts/sim_headless.sh"),
        (300, 200, "python3 -m aether_harness"),
    ]
    hits = preflight.find_foreign(table, own_pids={300})
    assert [p for p, _ in hits] == [100, 101, 102]


def test_CLI_manifest_fields(tmp_path):
    m = {"end": {"t": 1790665939.78, "reason": "settled", "detail": "net displacement", "px4_log_bytes": {"px4_1": 12345}},
         "arm": {"drone_1": {"t": 1790665481.07}}, "rendering": "headless-rendering (EGL)"}
    p = tmp_path / "manifest.json"
    p.write_text(json.dumps(m))
    f = manifest_fields(str(p), "drone_1")
    assert f == {"end_t": 1790665939.78, "arm_t": 1790665481.07, "pxh_log_end_offset": 12345, "end_reason": "settled", "end_detail": "net displacement", "rendering": "headless-rendering (EGL)",
                 "cloud_count": None, "spawn_angle_deg": None}
    (tmp_path / "m2.json").write_text(json.dumps({"end": {}, "arm": {}}))
    f2 = manifest_fields(str(tmp_path / "m2.json"), "drone_1")
    assert f2["end_t"] is None and f2["pxh_log_end_offset"] is None
    m["end"]["cloud_count"] = {"drone_1": 6961}
    m["config"] = {"spawn_angle_deg": 90.0}
    p.write_text(json.dumps(m))
    f3 = manifest_fields(str(p), "drone_1")
    assert f3["cloud_count"] == 6961 and f3["spawn_angle_deg"] == 90.0


def _str_literals(code) -> set:
    out = set()
    for c in code.co_consts:
        if isinstance(c, str):
            out.add(c)
        elif inspect.iscode(c):
            out |= _str_literals(c)
    return out


def test_S5_shim_readiness_token_is_what_the_shim_logs_on_its_first_message():
    shim = pytest.importorskip("px4_odom_shim", reason="px4_odom_shim imports rclpy at module scope")
    # Literals, not source text, so comments cannot satisfy or trip this check.
    literals = _str_literals(orchestrator.Harness.s5_launch.__code__)
    assert "stamp skew:" in literals
    assert not any("stamp anchor" in lit for lit in literals)
    assert shim.skew_report([40_000_000], 0, 1).startswith("stamp skew:")
    # The wait is shorter than the report period, so the first observation must report.
    first = shim.SkewWindow().observe(40_000_000, 10_000_000_000)
    assert first is not None and first.startswith("stamp skew:")
    assert shim.SKEW_REPORT_PERIOD_NS > 15_000_000_000


def test_WS1_ros_setup_sources_the_given_workspace_install_last():
    files = procs.ros_setup_files("/some/where/ws")
    assert files[0] == "/opt/ros/humble/setup.bash"
    assert files[1] == os.path.expanduser("~/px4_ros_com_ws/install/setup.bash")
    assert files[-1] == "/some/where/ws/install/setup.bash"
    assert "aether_ws" not in files[-1]
    expected_ws = os.environ.get("AETHER_WS", os.path.expanduser("~/aether_ws"))
    assert procs.ROS_SETUP == procs.ros_setup_files(expected_ws)
    assert procs.ROS_SETUP_BUILD == files[:2] == procs.ROS_SETUP[:2]
    cmd = procs.ros_wrap(["ros2", "launch"], setup=files)
    assert cmd[:2] == ["bash", "-c"] and cmd[-2:] == ["ros2", "launch"]
    assert cmd[2].index("humble") < cmd[2].index("px4_ros_com_ws") < cmd[2].index("/some/where/ws/install")


def test_WS2_git_info_uses_baked_sha_only_without_a_git_tree(tmp_path, monkeypatch):
    from aether_harness import manifest as mf

    nogit = tmp_path / "nogit"
    nogit.mkdir()
    monkeypatch.setenv("AETHER_GIT_SHA", "0123456789abcdef0123456789abcdef01234567")
    info = mf.git_info(str(nogit))
    assert info["sha"] == "0123456789abcdef0123456789abcdef01234567" and info["short"] == "0123456"
    assert info["dirty"] is None and "AETHER_GIT_SHA" in info["source"]
    monkeypatch.setenv("AETHER_GIT_SHA", "not-a-sha")
    assert mf.git_info(str(nogit))["sha"] == ""
    repo = tmp_path / "repo"
    repo.mkdir()
    env = {"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t", "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(tmp_path), "PATH": os.environ["PATH"]}
    subprocess.run(["git", "init", "-q", str(repo)], check=True, env=env)
    (repo / "f").write_text("x")
    subprocess.run(["git", "-C", str(repo), "add", "f"], check=True, env=env)
    subprocess.run(["git", "-C", str(repo), "commit", "-q", "-m", "c"], check=True, env=env)
    monkeypatch.setenv("AETHER_GIT_SHA", "0123456789abcdef0123456789abcdef01234567")
    real = mf.git_info(str(repo))
    assert real["sha"] != "0123456789abcdef0123456789abcdef01234567" and len(real["sha"]) == 40
    assert real["dirty"] is False and "source" not in real
    (repo / "g").write_text("y")
    assert mf.git_info(str(repo))["dirty"] is True
