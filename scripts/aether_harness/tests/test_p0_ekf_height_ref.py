# SPDX-License-Identifier: Apache-2.0
"""Indoor EKF helper and harness-binding tests; hermetic, no PX4 or ROS."""
import json
import os
import re
import subprocess

import pytest

import px4_indoor_ekf as ekf
from aether_harness import orchestrator, preflight
from aether_harness.orchestrator import Harness, InfraError
from aether_harness.verdict.verdict import BAND_ALIGN_DZ_MAX_M, BAND_ALIGN_TIGHT_DZ_M, compute_verdict

from test_verdict_assembly import _pass_shaped_run

HERE = os.path.dirname(os.path.abspath(__file__))


def _lpos(ts: int, age_s: float, z: float, xy_valid: bool = True, z_valid: bool = True) -> str:
    """PX4 v1.14.3 listener text, with z look-alike fields a parser must ignore."""
    return (
        "\nTOPIC: vehicle_local_position\n vehicle_local_position\n"
        f"    timestamp: {ts}  ({age_s:.6f} seconds ago)\n"
        f"    timestamp_sample: {ts - 400}\n"
        "    ref_timestamp: 8540000\n"
        "    ref_lat: 47.397742\n"
        "    ref_lon: 8.545594\n"
        "    x: 0.012300\n"
        "    y: -0.004500\n"
        f"    z: {z:.6f}\n"
        "    delta_xy: [0.000000, 0.000000]\n"
        "    delta_z: 0.548000\n"
        "    vx: 0.001000\n"
        "    vy: -0.002000\n"
        "    vz: -0.900000\n"
        "    z_deriv: -0.870000\n"
        "    delta_vxy: [0.000000, 0.000000]\n"
        "    delta_vz: 0.000000\n"
        "    ax: 0.000000\n    ay: 0.000000\n    az: 0.000000\n"
        "    heading: 0.020000\n"
        "    ref_alt: 488.210000\n"
        "    dist_bottom: 0.230000\n"
        "    eph: 0.500000\n    epv: 0.100000\n    evh: 0.100000\n    evv: 0.100000\n"
        "    vxy_max: inf\n    vz_max: inf\n    hagl_min: inf\n    hagl_max: inf\n"
        "    xy_reset_counter: 1\n    z_reset_counter: 2\n"
        f"    xy_valid: {'True' if xy_valid else 'False'}\n"
        f"    z_valid: {'True' if z_valid else 'False'}\n"
        "    v_xy_valid: True\n    v_z_valid: True\n"
        "    xy_global: True\n    z_global: True\n"
        "    dist_bottom_valid: False\n    dead_reckoning: False\n"
    )


BEFORE = _lpos(1_000_000, 0.004, -0.549)
STALE = _lpos(1_000_000, 3.2, -0.549)
FRESH = _lpos(5_000_000, 0.008, -0.002)


def _vstatus(arming_state: int) -> str:
    """PX4 listener text, with arming look-alike fields a parser must ignore."""
    return (
        "\nTOPIC: vehicle_status\n vehicle_status\n"
        "    timestamp: 12345678  (0.010000 seconds ago)\n"
        "    armed_time: 0\n    takeoff_time: 0\n"
        f"    arming_state: {arming_state}\n"
        "    latest_arming_reason: 0\n    latest_disarming_reason: 3\n"
        "    nav_state_timestamp: 12345000\n    nav_state_user_intention: 14\n    nav_state: 14\n"
        "    failure_detector_status: 0\n    hil_state: 0\n    vehicle_type: 1\n"
        "    failsafe: False\n    pre_flight_checks_pass: True\n"
    )


VSTATUS_STANDBY = _vstatus(1)
VSTATUS_ARMED = _vstatus(ekf.ARMING_STATE_ARMED)


class FakeClient:
    def __init__(self, fail_at=None, after=(FRESH,), locked_polls=0, armed=False, timeout_at=None):
        self.calls = []
        self.fail_at = fail_at
        self.timeout_at = timeout_at
        self.after = list(after)
        self.started = False
        self.locked_polls = locked_polls
        self.armed = armed

    def __call__(self, tool, *args, timeout=ekf.CLIENT_TIMEOUT_S):
        self.calls.append((tool, args, timeout))
        if self.timeout_at == (tool, args):
            raise subprocess.TimeoutExpired(cmd=[tool, *args], timeout=timeout)
        if self.fail_at == (tool, args):
            return 1, "ERROR [param] mocked failure"
        if tool == "px4-ekf2" and args == ("status",):
            if self.locked_polls > 0:
                self.locked_polls -= 1
                return 0, STATUS_LOCKED
            return 0, STATUS_FREE
        if tool == "px4-listener" and args == ("vehicle_status",):
            return 0, VSTATUS_ARMED if self.armed else VSTATUS_STANDBY
        if tool == "px4-listener":
            if not self.started:
                return 0, BEFORE
            text = self.after.pop(0) if len(self.after) > 1 else self.after[0]
            return 0, text
        if tool == "px4-ekf2" and args == ("start",):
            self.started = True
        return 0, ""


# Spelled out so a dropped or reordered parameter fails here.
EXPECTED_ORDER = [
    ("px4-listener", ("vehicle_local_position",)),
    ("px4-param", ("set", "EKF2_HGT_REF", "0")),
    ("px4-param", ("set", "EKF2_GPS_CTRL", "5")),
    ("px4-param", ("set", "EKF2_MAG_TYPE", "1")),
    ("px4-param", ("set", "SENS_MAG_RATE", "50")),
    ("px4-param", ("compare", "EKF2_HGT_REF", "0")),
    ("px4-param", ("compare", "EKF2_GPS_CTRL", "5")),
    ("px4-param", ("compare", "EKF2_MAG_TYPE", "1")),
    ("px4-param", ("compare", "SENS_MAG_RATE", "50")),
    ("px4-ekf2", ("status",)),  # the boot-time `ekf2 start &` holds the module lock up to 30 s
    ("px4-listener", ("vehicle_status",)),  # armed guard: EKF2's `stop` has no armed check of its own
    ("px4-ekf2", ("stop",)),
    ("px4-ekf2", ("start",)),
    ("px4-listener", ("vehicle_local_position",)),
]
STEP_NAMES = ["listener_before", "set_EKF2_HGT_REF", "set_EKF2_GPS_CTRL", "set_EKF2_MAG_TYPE", "set_SENS_MAG_RATE",
              "compare_EKF2_HGT_REF", "compare_EKF2_GPS_CTRL", "compare_EKF2_MAG_TYPE", "compare_SENS_MAG_RATE",
              "ekf2_unlock_wait", "armed_check", "ekf2_stop", "ekf2_start", "listener_after"]
N_PRE = len(EXPECTED_ORDER) - 1
I_ARMED = EXPECTED_ORDER.index(("px4-listener", ("vehicle_status",)))
I_STOP = EXPECTED_ORDER.index(("px4-ekf2", ("stop",)))
FATAL_STEPS = [EXPECTED_ORDER[i] for i in (1, 2, 3, 4, 5, 6, 7, 8, I_ARMED, I_STOP, I_STOP + 1)]
PARAM_PAIRS = [["EKF2_HGT_REF", "0"], ["EKF2_GPS_CTRL", "5"], ["EKF2_MAG_TYPE", "1"], ["SENS_MAG_RATE", "50"]]
STATUS_LOCKED = "WARN  [ekf2] module locked, try again later"
STATUS_FREE = "INFO  [ekf2] available instances: 1\n  selected instance: 0\n\nINFO  [ekf2] ekf2 instance 0 ... running"


def _clock():
    state = {"t": 0.0}

    def clock():
        return state["t"]

    def sleep(s):
        state["t"] += s

    return clock, sleep


def test_E1_helper_issues_set_compare_restart_in_order_then_waits_for_fresh_lpos():
    c = FakeClient(after=(STALE, FRESH))
    clock, sleep = _clock()
    rec = ekf.apply_indoor_ekf(c, wait_s=10.0, poll_s=0.5, clock=clock, sleep=sleep)
    issued = [(t, a) for t, a, _ in c.calls]
    assert issued[:N_PRE] == EXPECTED_ORDER[:N_PRE]
    assert issued[N_PRE:] == [EXPECTED_ORDER[N_PRE]] * 2
    assert rec["before"]["timestamp"] == 1_000_000 and rec["before"]["z"] == pytest.approx(-0.549)
    assert rec["after"]["timestamp"] == 5_000_000 and rec["after"]["z"] == pytest.approx(-0.002)
    assert rec["params"] == PARAM_PAIRS
    assert rec["polls"] == 2
    for cmd in (("stop",), ("start",)):
        assert next(to for t, a, to in c.calls if t == "px4-ekf2" and a == cmd) >= 45.0
    assert [s["step"] for s in rec["steps"]] == STEP_NAMES
    assert rec["lock_wait_s"] == 0.0
    assert rec["arming_state"] == 1


def test_E1b_stop_waits_for_the_ekf2_module_lock_and_gives_up_after_lock_wait_s():
    c = FakeClient(locked_polls=2)
    clock, sleep = _clock()
    rec = ekf.apply_indoor_ekf(c, wait_s=10.0, poll_s=0.5, clock=clock, sleep=sleep, lock_wait_s=60.0, lock_poll_s=1.0)
    ekf2_calls = [a for t, a, _ in c.calls if t == "px4-ekf2"]
    assert ekf2_calls == [("status",), ("status",), ("status",), ("stop",), ("start",)]
    assert rec["lock_wait_s"] == pytest.approx(2.0)
    assert [s["step"] for s in rec["steps"]].count("ekf2_unlock_wait") == 1
    c2 = FakeClient(locked_polls=10**6)
    clock2, sleep2 = _clock()
    with pytest.raises(ekf.StepError, match="module lock not released within 5 s") as ei:
        ekf.apply_indoor_ekf(c2, wait_s=10.0, clock=clock2, sleep=sleep2, lock_wait_s=5.0, lock_poll_s=1.0)
    assert not any(a in (("stop",), ("start",)) for t, a, _ in c2.calls if t == "px4-ekf2")
    assert ei.value.record["lock_wait_s"] is None and ei.value.record["after"] is None
    assert ekf.ekf2_module_locked(1, "") and ekf.ekf2_module_locked(0, STATUS_LOCKED) and not ekf.ekf2_module_locked(0, STATUS_FREE)


@pytest.mark.parametrize("fail_at", FATAL_STEPS)
def test_E2_any_failed_fatal_step_stops_the_sequence(fail_at):
    c = FakeClient(fail_at=fail_at)
    with pytest.raises(ekf.StepError) as ei:
        ekf.apply_indoor_ekf(c, wait_s=1.0, clock=lambda: 0.0, sleep=lambda s: None)
    issued = [(t, a) for t, a, _ in c.calls]
    assert issued[-1] == fail_at
    assert len(issued) == EXPECTED_ORDER.index(fail_at) + 1
    assert fail_at[1][-2 if fail_at[0] == "px4-param" else -1] in str(ei.value) or fail_at[1][0] in str(ei.value)
    assert ei.value.record["steps"][-1]["rc"] == 1
    assert ei.value.record["after"] is None


def test_E2b_listener_before_failure_is_not_fatal_but_after_is_still_required():
    calls = []

    def client(tool, *args, timeout=ekf.CLIENT_TIMEOUT_S):
        calls.append((tool, args))
        if tool == "px4-listener" and args == ("vehicle_status",):
            return 0, VSTATUS_STANDBY
        if tool == "px4-listener":
            started = any(t == "px4-ekf2" and a == ("start",) for t, a in calls)
            return (0, FRESH) if started else (1, "ERROR [listener] mocked failure")
        return 0, ""

    rec = ekf.apply_indoor_ekf(client, wait_s=1.0, clock=lambda: 0.0, sleep=lambda s: None)
    assert rec["before"] is None and rec["after"]["timestamp"] == 5_000_000
    assert rec["steps"][0] == {"step": "listener_before", "tool": "px4-listener", "args": ["vehicle_local_position"], "rc": 1, "out": "ERROR [listener] mocked failure"}
    assert [a for t, a in calls if t == "px4-param"] == [a for t, a in EXPECTED_ORDER if t == "px4-param"]


def test_E3_fresh_wait_rejects_stale_invalid_and_old_samples_and_times_out():
    newer_invalid = _lpos(5_000_000, 0.01, -0.002, xy_valid=False)
    newer_old = _lpos(5_000_000, 4.0, -0.002)
    c = FakeClient(after=(STALE, newer_invalid, newer_old, FRESH))
    clock, sleep = _clock()
    rec = ekf.apply_indoor_ekf(c, wait_s=10.0, poll_s=0.5, clock=clock, sleep=sleep)
    assert rec["polls"] == 4
    c2 = FakeClient(after=(STALE,))
    clock2, sleep2 = _clock()
    with pytest.raises(ekf.StepError, match="no fresh valid vehicle_local_position") as ei:
        ekf.apply_indoor_ekf(c2, wait_s=5.0, poll_s=1.0, clock=clock2, sleep=sleep2)
    assert clock2() >= 5.0
    assert [s["step"] for s in ei.value.record["steps"]][-3:] == ["ekf2_stop", "ekf2_start", "listener_after"]
    assert ei.value.record["after"] is None and ei.value.record["before"]["timestamp"] == 1_000_000


def test_E3b_is_fresh_valid_predicate_boundaries():
    assert ekf.is_fresh_valid({"timestamp": 5, "age_s": 1.0, "xy_valid": True, "z_valid": True}, 4)
    assert not ekf.is_fresh_valid({"timestamp": 5, "age_s": 1.01, "xy_valid": True, "z_valid": True}, 4)
    assert not ekf.is_fresh_valid({"timestamp": 4, "age_s": 0.0, "xy_valid": True, "z_valid": True}, 4)
    assert not ekf.is_fresh_valid({"timestamp": 5, "age_s": None, "xy_valid": True, "z_valid": True}, 4)
    assert not ekf.is_fresh_valid({"timestamp": 5, "age_s": 0.0, "xy_valid": True, "z_valid": False}, 4)
    assert ekf.is_fresh_valid({"timestamp": 5, "age_s": 0.0, "xy_valid": True, "z_valid": True}, None)
    assert not ekf.is_fresh_valid(None, None)


def test_E4_listener_parse_reads_the_bare_z_and_flags_not_lookalikes():
    s = ekf.parse_local_position(BEFORE)
    assert s == {"timestamp": 1_000_000, "age_s": pytest.approx(0.004), "z": pytest.approx(-0.549), "xy_valid": True, "z_valid": True}
    s2 = ekf.parse_local_position(_lpos(7, 0.5, 0.123, xy_valid=False, z_valid=False))
    assert s2["z"] == pytest.approx(0.123) and s2["xy_valid"] is False and s2["z_valid"] is False
    assert ekf.parse_local_position("never published\n") is None
    assert ekf.parse_local_position("") is None
    s3 = ekf.parse_local_position("timestamp: 42\nz: 1.0\nxy_valid: True\nz_valid: True\n")
    assert s3["timestamp"] == 42 and s3["age_s"] is None and not ekf.is_fresh_valid(s3, 1)


def _harness_stub(fake_client):
    h = Harness.__new__(Harness)
    h.manifest = {"px4_rootfs": {"px4_1": {}}}
    h.timeline = {}
    h.logs = []
    h.log = lambda m: h.logs.append(m)
    h._write_manifest = lambda **kw: None
    h._px4_client = lambda k, tool, *args, timeout=20.0: fake_client(k, tool, *args, timeout=timeout)
    return h


def test_E5_harness_S3b_binds_the_helper_to_the_instance_and_records_the_manifest():
    seen = []
    inner = FakeClient()

    def fake(k, tool, *args, timeout=20.0):
        seen.append(k)
        return inner(tool, *args, timeout=timeout)

    h = _harness_stub(fake)
    rec = h._apply_indoor_ekf(1)
    assert set(seen) == {1}
    assert h.manifest["px4_rootfs"]["px4_1"]["indoor_ekf"] is rec
    assert rec["after"]["timestamp"] == 5_000_000
    assert any(k.startswith("S3b PX4 1 indoor EKF") for k in h.timeline)
    assert next(to for t, a, to in inner.calls if a == ("start",)) == ekf.EKF2_CMD_TIMEOUT_S
    assert next(to for t, a, to in inner.calls if a == ("stop",)) == ekf.EKF2_CMD_TIMEOUT_S


def test_E5b_harness_S3b_failed_step_is_InfraError_with_partial_record():
    inner = FakeClient(fail_at=("px4-param", ("compare", "EKF2_GPS_CTRL", "5")))
    h = _harness_stub(lambda k, tool, *args, timeout=20.0: inner(tool, *args, timeout=timeout))
    with pytest.raises(InfraError, match="indoor EKF height reference failed"):
        h._apply_indoor_ekf(1)
    steps = h.manifest["px4_rootfs"]["px4_1"]["indoor_ekf"]["steps"]
    assert [s["step"] for s in steps] == STEP_NAMES[:STEP_NAMES.index("compare_EKF2_GPS_CTRL") + 1]
    assert steps[-1]["rc"] == 1
    assert not any(t == "px4-ekf2" for t, _, _ in inner.calls)


def test_E5c_harness_S3b_client_timeout_is_a_failed_step_not_a_crash():
    inner = FakeClient(timeout_at=("px4-ekf2", ("stop",)))
    h = _harness_stub(lambda k, tool, *args, timeout=20.0: inner(tool, *args, timeout=timeout))
    with pytest.raises(InfraError, match=r"ekf2_stop: px4-ekf2 stop rc=124: timeout after 60 s") as ei:
        h._apply_indoor_ekf(1)
    assert not isinstance(ei.value.__cause__, subprocess.TimeoutExpired)
    steps = h.manifest["px4_rootfs"]["px4_1"]["indoor_ekf"]["steps"]
    assert steps[-1]["step"] == "ekf2_stop" and steps[-1]["rc"] == 124 and "timeout after 60 s" in steps[-1]["out"]
    assert [s["step"] for s in steps] == STEP_NAMES[:STEP_NAMES.index("ekf2_stop") + 1]
    assert not any(t == "px4-ekf2" and a == ("start",) for t, a, _ in inner.calls)
    assert any("rc=124" in m and "timeout after 60 s" in m for m in h.logs)


def test_E6_allowlist_accepts_the_P0_pair_and_still_rejects_a_foreign_key():
    params = {"EKF2_HGT_REF": "0", "EKF2_GPS_CTRL": "5", "COM_ARM_WO_GPS": "1", "CAL_ACC0_ID": "1310988"}
    assert preflight.px4_params_not_allowed(params) == {}
    params["MPC_XY_VEL_MAX"] = "3.0"
    params["EKF2_BARO_CTRL"] = "0"
    assert preflight.px4_params_not_allowed(params) == {"MPC_XY_VEL_MAX": "3.0", "EKF2_BARO_CTRL": "0"}
    for name, _ in ekf.INDOOR_EKF_PARAMS:
        assert name in preflight.PX4_PARAM_ALLOWLIST


def _gate_stub(odom_z: float, truth_z: float):
    h = Harness.__new__(Harness)
    h.poses = [(-2.5, 0.0, 0.1)]

    class Ros:
        @staticmethod
        def latest_odom(ns):
            return (0.0, 0.0, 0.0, odom_z)

    h.ros = Ros()
    h._truth_latest = lambda model: [0.0, -2.5, 0.0, truth_z, 0.0, 0.0, 0.0, 1.0]
    return h


def test_E7_ekf_gate_rejects_dz_0p2_and_accepts_0p1(monkeypatch):
    monkeypatch.setattr(orchestrator, "EKF_GATE_POLL_S", 0.0)
    monkeypatch.setattr(orchestrator.time, "sleep", lambda s: None)
    assert orchestrator.EKF_GATE_Z_M == 0.15
    assert BAND_ALIGN_DZ_MAX_M == 0.3
    bad = _gate_stub(odom_z=0.0, truth_z=0.2)._ekf_gate(1, "drone_1")
    assert bad["ok"] is False and bad["dz"] == pytest.approx(0.2)
    worse = _gate_stub(odom_z=0.0, truth_z=-0.2)._ekf_gate(1, "drone_1")
    assert worse["ok"] is False
    good = _gate_stub(odom_z=0.0, truth_z=0.1)._ekf_gate(1, "drone_1")
    assert good["ok"] is True and good["frame_offset"] == [-2.5, 0.0, pytest.approx(0.1)]


@pytest.mark.parametrize("dz,align,tight,exit_code", [(0.05, "PASS", "INFO", 0), (0.2, "PASS", "WARN", 0), (-0.2, "PASS", "WARN", 0), (0.4, "VOID", "WARN", 2)])
def test_E8_band_align_tight_row_is_informational(tmp_path, dz, align, tight, exit_code):
    inp = _pass_shaped_run(tmp_path)
    inp.frame_offset = (-2.4, 0.5, dz)
    v = compute_verdict(inp)
    rows = {r["id"]: r for r in v["rows"]}
    assert rows["M3.band_align"]["status"] == align
    assert rows["M3.band_align_tight"]["status"] == tight
    assert rows["M3.band_align_tight"]["value"] == f"dz={round(dz, 2)}"
    assert str(BAND_ALIGN_TIGHT_DZ_M) in rows["M3.band_align_tight"]["threshold"]
    assert v["exit_code"] == exit_code
    if tight == "WARN":
        assert any("band_align_tight" in w for w in v["warnings"])
        assert "verdict unaffected" in rows["M3.band_align_tight"]["detail"]
    else:
        assert not any("band_align_tight" in w for w in v["warnings"])
    assert BAND_ALIGN_TIGHT_DZ_M == 0.15


def test_E10_cli_exit_codes_and_json_record(tmp_path, monkeypatch):
    fake_px4 = tmp_path / "px4"
    assert ekf.main(["--instance", "3", "--px4-dir", str(fake_px4)]) == 2
    os.makedirs(fake_px4 / "build" / "px4_sitl_default" / "bin")
    (fake_px4 / "build" / "px4_sitl_default" / "bin" / "px4").write_text("")
    out = tmp_path / "rec.json"
    monkeypatch.setattr(ekf, "make_subprocess_client", lambda px4_dir, instance, log: FakeClient(fail_at=("px4-ekf2", ("stop",))))
    assert ekf.main(["--instance", "3", "--px4-dir", str(fake_px4), "--json", str(out)]) == 1
    rec = json.load(open(out))
    assert rec["steps"][-1]["step"] == "ekf2_stop" and rec["after"] is None
    monkeypatch.setattr(ekf, "make_subprocess_client", lambda px4_dir, instance, log: FakeClient())
    assert ekf.main(["--instance", "3", "--px4-dir", str(fake_px4), "--json", str(out), "--wait-s", "5"]) == 0
    rec = json.load(open(out))
    assert rec["after"]["z"] == pytest.approx(-0.002) and rec["before"]["z"] == pytest.approx(-0.549)


def test_E11_helper_refuses_ekf2_stop_on_an_armed_vehicle_and_on_an_unreadable_state():
    armed = FakeClient(armed=True)
    with pytest.raises(ekf.StepError, match=r"armed_check: vehicle is ARMED \(arming_state=2\)") as ei:
        ekf.apply_indoor_ekf(armed, wait_s=1.0, clock=lambda: 0.0, sleep=lambda s: None)
    issued = [(t, a) for t, a, _ in armed.calls]
    assert issued[-1] == ("px4-listener", ("vehicle_status",))
    assert not any(t == "px4-ekf2" and a in (("stop",), ("start",)) for t, a in issued)
    assert ei.value.record["arming_state"] == 2 and ei.value.record["after"] is None
    assert [s["step"] for s in ei.value.record["steps"]] == STEP_NAMES[:STEP_NAMES.index("armed_check") + 1]
    ok = FakeClient(armed=False)
    rec = ekf.apply_indoor_ekf(ok, wait_s=1.0, clock=lambda: 0.0, sleep=lambda s: None)
    assert rec["arming_state"] == 1 and rec["after"]["timestamp"] == 5_000_000
    calls = []

    def no_field(tool, *args, timeout=ekf.CLIENT_TIMEOUT_S):
        calls.append((tool, args))
        if tool == "px4-listener" and args == ("vehicle_status",):
            return 0, "    latest_arming_reason: 0\n    latest_disarming_reason: 3\n    pre_flight_checks_pass: True\n"
        return (0, BEFORE) if tool == "px4-listener" else (0, STATUS_FREE if args == ("status",) else "")

    with pytest.raises(ekf.StepError, match="carries no arming_state field"):
        ekf.apply_indoor_ekf(no_field, wait_s=1.0, clock=lambda: 0.0, sleep=lambda s: None)
    assert not any(t == "px4-ekf2" and a == ("stop",) for t, a in calls)
    failing = FakeClient(fail_at=("px4-listener", ("vehicle_status",)))
    with pytest.raises(ekf.StepError, match="armed_check: px4-listener vehicle_status rc=1"):
        ekf.apply_indoor_ekf(failing, wait_s=1.0, clock=lambda: 0.0, sleep=lambda s: None)
    assert not any(t == "px4-ekf2" and a == ("stop",) for t, a, _ in failing.calls)
    assert ekf.parse_arming_state(VSTATUS_ARMED) == 2 and ekf.parse_arming_state(VSTATUS_STANDBY) == 1
    assert ekf.parse_arming_state("latest_arming_reason: 2\n") is None
    assert ekf.parse_arming_state("") is None and ekf.parse_arming_state("never published\n") is None
    assert ekf.ARMING_STATE_ARMED == 2
