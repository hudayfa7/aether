#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""PX4 SITL indoor EKF height reference -- the ONE workspace-owned helper
(PATH_TO_BAR P0, orchestrator ruling 1) consumed by BOTH the headless
harness (S3b, in-process via `apply_indoor_ekf`) and the launcher's
`px4_owned:=true` path (an ExecuteProcess fired by each PX4 instance's
'Ready for takeoff!' line; `px4_owned:=false` operators run the CLI by hand
after their manual PX4 prints that line).

Why. With PX4's default EKF2_HGT_REF=1 (GNSS) the EKF-local z origin is the
altitude of ONE simulated-GPS sample (white noise, sigma 0.5 m), latched at
boot+~3 s and never re-estimated: ~55 % of boots put odom z=0 more than
0.3 m off the floor (flight 2: -0.93 m, run 5: +0.60 m) and the absolute-z
flight band flies on the wrong slab. With EKF2_HGT_REF=0 the baro is the
reference: the EKF (re)starts with z = 0 exactly at the resting pose and a
later GNSS height start only sets a bias (the gz baro has 0.01 Pa white
noise and no drift, so z=0 stays the floor for the mission). EKF2_GPS_CTRL=5
(lon/lat + 3D velocity, NO altitude) also removes the +-0.13 m GNSS-height
wander. Both parameters are read at EKF init only -- a runtime `param set`
after GNSS height has started only reaches checkHeightSensorRefFallback and
keeps the wrong z -- hence `ekf2 stop` / `ekf2 start` AFTER the set, then a
wait for a FRESH, valid vehicle_local_position from the new instance.

Why, P0b (the in-air heading-reset draw). PX4 v1.14.3 requests ONE
in-flight yaw realignment per flight the moment the vehicle climbs 1.5 m
above its takeoff point (mag_control.cpp haglYawResetReq():
mag_anomalies_max_hagl = 1.5 m, "recover from ground-level magnetic
interference"; not parameter-selectable, fires on every flight that
reaches the band). magReset() takes the new heading from `_mag_lpf`
(ekf.h: AlphaFilter alpha 0.1 = a BODY-frame exponential average of the
last ~10 magnetometer samples; the EKF-GSF branch is never taken in SITL
because the GPS sim reports sacc 0.5 == EKF2_REQ_SACC, so the yaw
estimator is never fed), and vehicle_magnetometer is published at
SENS_MAG_RATE (default 15 Hz), so the filter's time constant is ~0.6 s and
its vector LAGS the current body-frame field by yaw_rate x 0.6 s. A
vehicle yawing at 0.5 rad/s through the 1.5 m crossing has its heading
reset ~17 deg wrong (5/5 flights to date: -17.4 / +20.5 / +14.9 / -8.5 /
-0.9 deg, each reproduced by replaying the LPF from the .ulg; the heading
BEFORE the reset was within 0.7 deg of truth every time). With
EKF2_MAG_TYPE=0 (AUTO) the EKF then switches to 3-axis fusion 70 ms later
with the earth-field state mag_I initialised from the SAME lagged vector,
so the wrong yaw is self-consistent (the declination constraint is
atan2 of mag_I itself) and only GPS-velocity fusion under horizontal
acceleration can pull it back (H0 run 1: -17 -> -5.6 deg, then stuck in
hover). The fix keeps the magnetometer as the honest heading source
(no ground truth, no disabled estimator) and makes the realignment a
bounded, self-correcting event:
  EKF2_MAG_TYPE=1   magnetic HEADING fusion at all times (MagFuseType::
                    HEADING, common.h): the heading innovation keeps using
                    the RAW sample against the WMM declination, so the
                    one-instant reset is undone by the following samples
                    (error e0/(n+1) after n fusions) instead of being
                    latched into the earth-field state. This is the mode
                    the EKF already runs on the ground and PX4's documented
                    choice for multicopters in disturbed fields.
  SENS_MAG_RATE=50  Hz (the gz magnetometer sim samples at 50 Hz,
                    SensorMagSim.cpp ScheduleOnInterval(20_ms); real
                    magnetometers run 50-100 Hz; default 15 is a
                    publication cap): the LPF time constant drops from
                    0.6 s to 0.18 s, so the reset itself is 3.3x smaller
                    and the post-reset correction 3.3x faster.
The reset counter still steps once per flight (unavoidable in v1.14.3);
what changes is its size and its persistence. Live, stack-free (gz
headless + PX4 -d + pymavlink OFFBOARD, climb at 0.5 m/s yawing 0.7 rad/s
through the crossing, 40 s hover; logs_local/path_to_bar/p0b_live): the
parent helper drew -22.8 / -23.2 / -23.5 deg and held -20..-21.5 deg for
the whole hover on 3/3 boots; with both parameters the reset is -5.8 /
-5.0 / -5.1 deg, the heading is back under 2 deg within 0.2-0.7 s and the
hover |error| maxes at 0.47-0.79 deg on 3/3. Attribution: EKF2_MAG_TYPE=1
alone still draws -23.7 deg but recovers within seconds (hover max
3.8 deg); SENS_MAG_RATE=50 alone draws -8.2 deg and keeps it (AUTO latch).
Both are set BEFORE the ekf2 restart (EKF2_MAG_TYPE is @reboot_required =
read at EKF init; SENS_MAG_RATE is applied by the sensors module on
parameter_update).

Order (each px4 client call; any rc != 0 aborts, later steps are not run):
  1. listener vehicle_local_position   (freshness anchor; non-fatal)
  2. param set EKF2_HGT_REF 0
  3. param set EKF2_GPS_CTRL 5
  3b. param set EKF2_MAG_TYPE 1         (P0b)
  3c. param set SENS_MAG_RATE 50        (P0b)
  4. param compare EKF2_HGT_REF 0
  5. param compare EKF2_GPS_CTRL 5
  5b. param compare EKF2_MAG_TYPE 1
  5c. param compare SENS_MAG_RATE 50
  6. poll `ekf2 status` (trylock) until the EKF2 module lock is free: the
     boot-time `ekf2 start &` holds it for up to 30 s while its multi-IMU
     allocation loop (SITL EKF2_MULTI_IMU 3, SENS_IMU_MODE 0) waits for IMU
     instances gz never provides; a `stop` issued during that window
     blocks on the lock (measured live: a 20 s client timeout expired).
  7. listener vehicle_status           (armed guard: arming_state must be
                                         readable and != ARMED (2) -- EKF2's
                                         `stop` has no armed check of its own,
                                         only its start loop does; stopping
                                         the estimator under an armed vehicle
                                         is refused, fatal)
  8. ekf2 stop                          (all instances + the selector)
  9. ekf2 start                         (the same <= 30 s loop runs INSIDE
                                         the client call -> 60 s timeout)
 10. poll listener vehicle_local_position until a sample NEWER than the
     step-1 anchor, < 1 s old, with xy_valid and z_valid, or --wait-s.

CLI:  px4_indoor_ekf.py --instance K [--px4-dir DIR] [--wait-s 60] [--json PATH]
Exit 0 = applied + fresh valid local position seen; 1 = a step failed or no
fresh valid local position within --wait-s; 2 = usage / px4 client missing.
Stdlib only; no ROS. The px4-* clients talk to /tmp/px4-sock-K, which the
PX4 server opens with or without `-d` (main.cpp: the daemon socket server
always starts; -d only suppresses the pxh shell).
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
