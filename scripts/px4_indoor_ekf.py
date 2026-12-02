#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Set PX4 SITL's EKF for indoor flight, restart it and wait for a valid local position.

Height: EKF2_HGT_REF=0 (barometer) and EKF2_GPS_CTRL=5, so z = 0 is the floor. With the GNSS
default the z origin is one noisy simulated-GPS sample and can be more than 0.3 m off.
Heading: EKF2_MAG_TYPE=1 and SENS_MAG_RATE=50, so the yaw reset PX4 makes 1.5 m above takeoff
is small and corrected within a second instead of staying about 20 degrees wrong.
The parameters are read when the EKF starts, hence `ekf2 stop` and `ekf2 start` after setting them.
The EKF of an armed vehicle is never restarted.

CLI: px4_indoor_ekf.py --instance K [--px4-dir DIR] [--wait-s 60] [--json PATH]
Exit 0 = applied and a fresh valid local position seen; 1 = a step failed; 2 = usage or px4 client missing.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from typing import Callable, Dict, List, Optional, Tuple

# EKF2_MAG_TYPE 1, not 0 (latches a lagged in-air yaw reset) or 5 (cannot yaw-align).
INDOOR_EKF_PARAMS: Tuple[Tuple[str, str], ...] = (("EKF2_HGT_REF", "0"), ("EKF2_GPS_CTRL", "5"), ("EKF2_MAG_TYPE", "1"), ("SENS_MAG_RATE", "50"))
CLIENT_TIMEOUT_S = 20.0
EKF2_CMD_TIMEOUT_S = 60.0
EKF2_START_TIMEOUT_S = EKF2_CMD_TIMEOUT_S
LOCK_WAIT_S = 60.0
LOCK_POLL_S = 1.0
LOCKED_TOKEN = "module locked"
FRESH_WAIT_S = 60.0
POLL_S = 0.5
FRESH_MAX_AGE_S = 1.0
LOCAL_POSITION_TOPIC = "vehicle_local_position"
VEHICLE_STATUS_TOPIC = "vehicle_status"
ARMING_STATE_ARMED = 2

Client = Callable[..., Tuple[int, str]]

_TS_RE = re.compile(r"^\s*timestamp:\s*(\d+)(?:\s*\(\s*([-+0-9.eE]+)\s*seconds ago\))?")
_Z_RE = re.compile(r"^\s*z:\s*([-+0-9.eEinfa]+)")
_XY_VALID_RE = re.compile(r"^\s*xy_valid:\s*(True|False)")
_Z_VALID_RE = re.compile(r"^\s*z_valid:\s*(True|False)")
_ARMING_RE = re.compile(r"^\s*arming_state:\s*(\d+)")


class StepError(RuntimeError):
    def __init__(self, msg: str, record: Dict) -> None:
        super().__init__(msg)
        self.record = record


def parse_local_position(text: str) -> Optional[Dict]:
    out: Dict = {"timestamp": None, "age_s": None, "z": None, "xy_valid": None, "z_valid": None}
    for raw in text.splitlines():
        ln = raw.rstrip("\r")
        m = _TS_RE.match(ln)
        if m and out["timestamp"] is None:
            out["timestamp"] = int(m.group(1))
            out["age_s"] = float(m.group(2)) if m.group(2) is not None else None
            continue
        m = _Z_RE.match(ln)
        if m and out["z"] is None:
            try:
                out["z"] = float(m.group(1))
            except ValueError:
                out["z"] = None
            continue
        m = _XY_VALID_RE.match(ln)
        if m:
            out["xy_valid"] = m.group(1) == "True"
            continue
        m = _Z_VALID_RE.match(ln)
        if m:
            out["z_valid"] = m.group(1) == "True"
    if out["timestamp"] is None:
        return None
    return out


def is_fresh_valid(sample: Optional[Dict], before_timestamp: Optional[int], max_age_s: float = FRESH_MAX_AGE_S) -> bool:
    if sample is None or sample.get("timestamp") is None:
        return False
    if before_timestamp is not None and sample["timestamp"] <= before_timestamp:
        return False
    if sample.get("age_s") is None or sample["age_s"] > max_age_s:
        return False
    return bool(sample.get("xy_valid")) and bool(sample.get("z_valid"))


def parse_arming_state(text: str) -> Optional[int]:
    for raw in (text or "").splitlines():
        m = _ARMING_RE.match(raw.rstrip("\r"))
        if m:
            return int(m.group(1))
    return None


def ekf2_module_locked(rc: int, out: str) -> bool:
    return rc != 0 or LOCKED_TOKEN in (out or "")


def apply_indoor_ekf(client: Client, log: Optional[Callable[[str], None]] = None, wait_s: float = FRESH_WAIT_S,
                     poll_s: float = POLL_S, clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep,
                     lock_wait_s: float = LOCK_WAIT_S, lock_poll_s: float = LOCK_POLL_S) -> Dict:
    say = log or (lambda _m: None)
    record: Dict = {"params": [list(p) for p in INDOOR_EKF_PARAMS], "steps": [], "before": None, "after": None, "lock_wait_s": None, "arming_state": None, "fresh_after_s": None}
    steps: List[Dict] = record["steps"]

    def run(step: str, tool: str, *args: str, timeout: float = CLIENT_TIMEOUT_S, fatal: bool = True) -> Tuple[int, str]:
        rc, out = client(tool, *args, timeout=timeout)
        steps.append({"step": step, "tool": tool, "args": list(args), "rc": rc, "out": (out or "")[:400]})
        if fatal and rc != 0:
            raise StepError(f"{step}: {tool} {' '.join(args)} rc={rc}: {(out or '')[:200]}", record)
        return rc, out

    def collapse(step: str) -> None:
        last = next((s for s in reversed(steps) if s["step"] == step), None)
        steps[:] = [s for s in steps if s["step"] != step] + ([last] if last else [])

    rc, out = run("listener_before", "px4-listener", LOCAL_POSITION_TOPIC, fatal=False)
    before = parse_local_position(out) if rc == 0 else None
    record["before"] = before
    say(f"indoor EKF: before restart {LOCAL_POSITION_TOPIC} = {before}")
    for name, value in INDOOR_EKF_PARAMS:
        run(f"set_{name}", "px4-param", "set", name, value)
    for name, value in INDOOR_EKF_PARAMS:
        run(f"compare_{name}", "px4-param", "compare", name, value)
    # The boot-time `ekf2 start &` holds the module lock up to 30 s; a stop meanwhile blocks.
    t_lock = clock()
    while True:
        rc, out = run("ekf2_unlock_wait", "px4-ekf2", "status", fatal=False)
        if not ekf2_module_locked(rc, out):
            record["lock_wait_s"] = round(clock() - t_lock, 2)
            collapse("ekf2_unlock_wait")
            break
        if clock() - t_lock > lock_wait_s:
            collapse("ekf2_unlock_wait")
            raise StepError(f"ekf2 module lock not released within {lock_wait_s:.0f} s (boot-time `ekf2 start` still allocating?): {(out or '')[:120]}", record)
        sleep(lock_poll_s)
    say(f"indoor EKF: ekf2 module lock free after {record['lock_wait_s']} s")
    # `ekf2 stop` has no armed check of its own; refuse if armed or arming_state unreadable.
    rc, out = run("armed_check", "px4-listener", VEHICLE_STATUS_TOPIC)
    arming_state = parse_arming_state(out)
    record["arming_state"] = arming_state
    if arming_state is None:
        raise StepError(f"armed_check: {VEHICLE_STATUS_TOPIC} carries no arming_state field -- cannot verify the vehicle is disarmed, refusing `ekf2 stop`: {(out or '')[:120]}", record)
    if arming_state == ARMING_STATE_ARMED:
        raise StepError(f"armed_check: vehicle is ARMED (arming_state={arming_state}) -- refusing `ekf2 stop` on an armed vehicle; disarm, then re-run the helper", record)
    run("ekf2_stop", "px4-ekf2", "stop", timeout=EKF2_CMD_TIMEOUT_S)
    t_start = clock()
    run("ekf2_start", "px4-ekf2", "start", timeout=EKF2_CMD_TIMEOUT_S)
    before_ts = before["timestamp"] if before else None
    t0 = clock()
    polls = 0
    while True:
        rc, out = run("listener_after", "px4-listener", LOCAL_POSITION_TOPIC, fatal=False)
        polls += 1
        sample = parse_local_position(out) if rc == 0 else None
        if is_fresh_valid(sample, before_ts):
            record["after"] = sample
            record["fresh_after_s"] = round(clock() - t_start, 2)
            record["polls"] = polls
            collapse("listener_after")
            say(f"indoor EKF applied: {LOCAL_POSITION_TOPIC} fresh+valid after {record['fresh_after_s']} s: z={sample['z']} (before z={before['z'] if before else None})")
            return record
        if clock() - t0 > wait_s:
            collapse("listener_after")
            raise StepError(f"no fresh valid {LOCAL_POSITION_TOPIC} within {wait_s:.0f} s after ekf2 restart (last={sample}, anchor_ts={before_ts})", record)
        sleep(poll_s)


def make_subprocess_client(px4_dir: str, instance: int, log: Callable[[str], None]) -> Client:
    bin_dir = os.path.join(px4_dir, "build", "px4_sitl_default", "bin")

    def client(tool: str, *args: str, timeout: float = CLIENT_TIMEOUT_S) -> Tuple[int, str]:
        cmd = [os.path.join(bin_dir, tool), "--instance", str(instance), *args]
        try:
            res = subprocess.run(cmd, cwd=px4_dir, capture_output=True, text=True, timeout=timeout)
            rc, out = res.returncode, (res.stdout + res.stderr).strip()
        except subprocess.TimeoutExpired:
            rc, out = 124, f"timeout after {timeout:.0f} s"
        except OSError as exc:
            rc, out = 127, repr(exc)
        log(f"px4 client {' '.join(cmd[1:])} -> rc={rc}: {out[:200]}")
        return rc, out

    return client


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="px4_indoor_ekf", description="PX4 SITL indoor EKF: height reference (EKF2_HGT_REF=0, EKF2_GPS_CTRL=5) + heading (EKF2_MAG_TYPE=1, SENS_MAG_RATE=50) via set + compare + ekf2 restart + fresh-local-position wait")
    ap.add_argument("--instance", type=int, required=True, help="PX4 SITL instance K (px4 -i K; drone_K)")
    ap.add_argument("--px4-dir", default=os.path.expanduser("~/PX4-Autopilot"))
    ap.add_argument("--wait-s", type=float, default=FRESH_WAIT_S, help="max wait for a fresh valid vehicle_local_position after the restart")
    ap.add_argument("--json", default=None, help="write the step record here")
    args = ap.parse_args(argv)
    px4_dir = os.path.expanduser(args.px4_dir)

    def log(msg: str) -> None:
        print(f"[px4_indoor_ekf {args.instance}] {msg}", flush=True)

    if not os.path.exists(os.path.join(px4_dir, "build", "px4_sitl_default", "bin", "px4")):
        log(f"px4 client binary missing under {px4_dir}/build/px4_sitl_default/bin")
        return 2
    client = make_subprocess_client(px4_dir, args.instance, log)
    code = 0
    try:
        record = apply_indoor_ekf(client, log=log, wait_s=args.wait_s)
    except StepError as exc:
        record = exc.record
        log(f"indoor EKF FAILED: {exc}")
        code = 1
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(record, fh, indent=2)
    return code


if __name__ == "__main__":
    sys.exit(main())
