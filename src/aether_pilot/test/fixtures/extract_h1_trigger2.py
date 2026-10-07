#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(WS, "scripts"))
sys.path.insert(0, os.path.join(WS, "src", "aether_pilot"))

from aether_harness.verdict import launchlog as LL  # noqa: E402
from aether_pilot import safety  # noqa: E402
from aether_pilot.grid_parse import parse_occupied_cells  # noqa: E402

from rclpy.serialization import deserialize_message  # noqa: E402
from rosbag2_py import ConverterOptions, SequentialReader, StorageFilter, StorageOptions  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402

SCHEMA = "aether-pilot-h1-trigger2/1"
RUNS = {1: "h1_df922c9_1", 2: "h1_df922c9_2"}
NS = "drone_1"
RES = safety.VOXEL_RESOLUTION
R_CELLS = 2
K_CELLS = 2.0
A_MAX = 2.0
V_MAX = 2.0
OUT = os.path.join(HERE, "h1_trigger2_hits.json")


def q6(v: float) -> float:
    return round(float(v), 6)


def reader(run_dir: str, topic: str) -> SequentialReader:
    r = SequentialReader()
    r.open(StorageOptions(uri=os.path.join(run_dir, "bag"), storage_id=""), ConverterOptions("cdr", "cdr"))
    r.set_filter(StorageFilter(topics=[topic]))
    return r


def last_before(run_dir: str, topic: str, t: float, lookback: float, cls):
    r = reader(run_dir, topic)
    r.seek(int((t - lookback) * 1e9))
    best = None
    while r.has_next():
        _, raw, ts = r.read_next()
        ts *= 1e-9
        if ts > t:
            break
        best = (ts, raw)
    if best is None:
        raise RuntimeError(f"no {topic} message in [{t - lookback}, {t}]")
    return best[0], deserialize_message(best[1], cls)


def grid_cells(msg) -> set:
    offs = {f.name: f.offset for f in msg.fields}
    return parse_occupied_cells(bytes(msg.data), msg.point_step, offs["x"], offs["y"], offs["z"], offs["rgb"],
                                msg.width * msg.height, RES)


def epoch(run_dir: str, t: float):
    to, od = last_before(run_dir, f"/{NS}/odom", t, 0.5, Odometry)
    tg, gm = last_before(run_dir, f"/{NS}/aether/viz/voxel_grid", t, 2.0, PointCloud2)
    p = od.pose.pose.position
    v = od.twist.twist.linear
    pose = (q6(p.x), q6(p.y), q6(p.z))
    vel = (q6(v.x), q6(v.y), q6(v.z))
    return {"odom_dt": round(t - to, 4), "grid_age": round(t - tg, 4), "pose": pose, "vel": vel}, grid_cells(gm)


def shell_of(cells, r):
    out = set()
    for c in cells:
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                for dz in range(-r, r + 1):
                    out.add((c[0] + dx, c[1] + dy, c[2] + dz))
    return out


def roi_for(segments, extra_points):
    cells = set()
    for a, b in segments:
        cells |= safety.segment_supercover_cells(a, b, RES)
    for p in extra_points:
        cells.add(safety.world_to_voxel_cell(p, RES))
    return shell_of(cells, R_CELLS + 1)


def verdicts(pose, T, cmd_vel, act_vel, occ):
    tgt_ok = safety.is_target_safe(T, RES, occ, True, 0.0)
    path_ok = safety.is_path_safe(pose, T, RES, occ, True, 0.0, r_cells=R_CELLS, k_cells=K_CELLS)
    cmd_ok, act_ok = safety.braking_arms_ok(pose, cmd_vel, act_vel, A_MAX, RES, occ, True, 0.0,
                                            r_cells=R_CELLS, k_cells=K_CELLS)
    if not tgt_ok:
        klass, cell = "geometry", safety.world_to_voxel_cell(T, RES)
    elif not path_ok:
        klass, cell = "geometry", safety.first_blocking_cell(pose, T, RES, occ, r_cells=R_CELLS, k_cells=K_CELLS)
    elif not cmd_ok:
        end = safety.braking_probe_end(pose, cmd_vel, A_MAX)
        klass, cell = "braking-commanded", safety.first_blocking_cell(pose, end, RES, occ, r_cells=R_CELLS, k_cells=K_CELLS)
    elif not act_ok:
        end = safety.braking_probe_end(pose, act_vel, A_MAX)
        klass, cell = "braking-actual", safety.first_blocking_cell(pose, end, RES, occ, r_cells=R_CELLS, k_cells=K_CELLS)
    else:
        klass, cell = None, None
    return {"target_ok": tgt_ok, "path_ok": path_ok, "cmd_ok": cmd_ok, "actual_ok": act_ok,
            "fires": klass, "cell": None if cell is None else list(cell)}


def commanded_proxy(pose, T, act_vel, occ, logged_cell):
    centre = tuple((logged_cell[k] + 0.5) * RES for k in range(3))
    d = tuple(centre[k] - pose[k] for k in range(3))
    n = math.sqrt(sum(x * x for x in d))
    u = tuple(x / n for x in d)
    speed = safety.BRAKE_V_FLOOR_M_S
    while speed <= V_MAX + 1e-9:
        v = tuple(q6(u[k] * speed) for k in range(3))
        if not safety.is_braking_path_safe(pose, v, A_MAX, RES, occ, True, 0.0, r_cells=R_CELLS, k_cells=K_CELLS):
            return v, round(speed, 2)
        speed += 0.05
    raise RuntimeError(f"no commanded proxy reproduces a fire toward {logged_cell}")


PRE_XY_CELLS = 8
PRE_Z_MAX = 3


def preliftoff_cases():
    cases = []
    runs = {}
    for run, rid in RUNS.items():
        run_dir = os.path.join(WS, "logs_local", "runs", rid)
        verdict = json.load(open(os.path.join(run_dir, "verdict.json")))
        lift = verdict["lifecycle"]["liftoff_t"]
        t0 = verdict["t0"]
        a = LL.analyze_launch_log(os.path.join(run_dir, "launch.log"), drone_ns=NS)
        r = reader(run_dir, f"/{NS}/odom")
        r.seek(int(t0 * 1e9))
        first = None
        zs = []
        while r.has_next():
            _, raw, ts = r.read_next()
            ts *= 1e-9
            if ts > lift - 2.0:
                break
            p = deserialize_message(raw, Odometry).pose.pose.position
            if first is None:
                first = (q6(p.x), q6(p.y), q6(p.z))
            zs.append(p.z)
        runs[str(run)] = {"first_odom": list(first), "ground_z_min": q6(min(zs)), "ground_z_max": q6(max(zs)),
                          "liftoff_rel_t0": round(lift - t0, 3)}
        for inv in a.invalidations:
            if inv.t >= lift:
                break
            try:
                e, occ = epoch(run_dir, inv.t)
            except RuntimeError:
                continue
            pose, vel = e["pose"], e["vel"]
            held = tuple(inv.data["enu"])
            pc = safety.world_to_voxel_cell(pose, RES)
            crop = {c for c in occ if c[2] <= PRE_Z_MAX and max(abs(c[0] - pc[0]), abs(c[1] - pc[1])) <= PRE_XY_CELLS}
            cause = inv.data["cause"]
            logged = list(inv.data["cell"])
            if cause == "commanded":
                cmd_vel, sp = commanded_proxy(pose, held, vel, occ, logged)
                src = f"proxy: {sp:.2f} m/s toward the logged cell (commanded velocity not bagged)"
            else:
                cmd_vel, src = (0.0, 0.0, 0.0), "zero"
            full = verdicts(pose, held, cmd_vel, vel, occ)
            assert full == verdicts(pose, held, cmd_vel, vel, crop), (run, inv.line, "pre-liftoff crop parity")
            cases.append({"run": run, "line": inv.line, "t_rel_liftoff": round(inv.t - lift, 3), "held": list(held),
                          "u1_class": inv.data["class"], "cause": cause, "logged_cell": logged,
                          "pose": list(pose), "vel": list(vel), "cmd_vel": list(cmd_vel), "cmd_vel_source": src,
                          "occ": sorted(list(c) for c in crop), "expected": full})
            print(f"pre-liftoff run {run} L{inv.line} lift{inv.t - lift:+.2f} held {held} {inv.data['class']}/{cause} logged {logged} "
                  f"-> fires {full['fires']} {full['cell']} | crop {len(crop)} | cmd {src}")
    return {"crop": {"xy_cells": PRE_XY_CELLS, "z_max": PRE_Z_MAX}, "runs": runs, "cases": cases}


def main() -> None:
    records = []
    for run, rid in RUNS.items():
        run_dir = os.path.join(WS, "logs_local", "runs", rid)
        verdict = json.load(open(os.path.join(run_dir, "verdict.json")))
        lift = verdict["lifecycle"]["liftoff_t"]
        a = LL.analyze_launch_log(os.path.join(run_dir, "launch.log"), drone_ns=NS)
        c = LL.trigger2_classified(a, liftoff_t=lift)
        recs = sorted(c["hits"] + c["watch"] + c["governed"], key=lambda r: r["line"])
        invs = {e.line: e for e in a.invalidations}
        for rec in recs:
            inv = invs[rec["line"]]
            T = tuple(rec["enu"])
            later = [acc for acc in a.accepts if acc.line > inv.line and all(abs(acc.data["enu"][k] - T[k]) < 0.005 for k in range(3))]
            first = later[0]
            reemitted = any(p.line > inv.line and p.line < first.line and all(abs(p.target[k] - T[k]) < 0.005 for k in range(3))
                            for p in a.plans)
            e_inv, occ_inv = epoch(run_dir, inv.t)
            e_rea, occ_rea = epoch(run_dir, first.t)
            pose_i, vel_i = e_inv["pose"], e_inv["vel"]
            pose_r, vel_r = e_rea["pose"], e_rea["vel"]
            logged_cell = list(inv.data["cell"])
            cause = inv.data["cause"]
            if cause == "commanded":
                cmd_vel, proxy_speed = commanded_proxy(pose_i, T, vel_i, occ_inv, logged_cell)
                cmd_src = f"proxy: {proxy_speed:.2f} m/s toward the logged cell (commanded velocity not bagged)"
            else:
                cmd_vel, cmd_src = (0.0, 0.0, 0.0), "zero (the logged fire is a parent conjunct or the EKF-actual arm)"
            zero = (0.0, 0.0, 0.0)
            segs_i = [(pose_i, T)]
            for v in (cmd_vel, vel_i):
                end = safety.braking_probe_end(pose_i, v, A_MAX)
                if end is not None:
                    segs_i.append((pose_i, end))
            segs_r = [(pose_r, T), (pose_r, pose_i)]
            end = safety.braking_probe_end(pose_r, vel_r, A_MAX)
            if end is not None:
                segs_r.append((pose_r, end))
            roi = roi_for(segs_i + segs_r, [T])
            crop_i = occ_inv & roi
            crop_r = occ_rea & roi
            full_i = verdicts(pose_i, T, cmd_vel, vel_i, occ_inv)
            full_r = verdicts(pose_r, T, zero, vel_r, occ_rea)
            hold_full = safety.is_held_target_valid(pose_i, pose_r, RES, occ_rea, True, 0.0, r_cells=R_CELLS, k_cells=K_CELLS)
            assert full_i == verdicts(pose_i, T, cmd_vel, vel_i, crop_i), (run, rec["line"], "inv crop parity")
            assert full_r == verdicts(pose_r, T, zero, vel_r, crop_r), (run, rec["line"], "reacc crop parity")
            assert hold_full == safety.is_held_target_valid(pose_i, pose_r, RES, crop_r, True, 0.0, r_cells=R_CELLS, k_cells=K_CELLS)
            records.append({
                "run": run,
                "inval_line": inv.line,
                "t_inval_rel_liftoff": round(inv.t - lift, 3),
                "tuple": list(T),
                "u1_class": rec["class"],
                "cause": cause,
                "judge_list": next(k for k in ("hits", "watch", "governed") if any(r["line"] == rec["line"] for r in c[k])),
                "logged_cell": logged_cell,
                "reaccept_line": first.line,
                "reaccept_dt": round(first.t - inv.t, 4),
                "reemitted": reemitted,
                "inv": {**e_inv, "cmd_vel": list(cmd_vel), "cmd_vel_source": cmd_src,
                        "occ": sorted(list(cc) for cc in crop_i)},
                "reacc": {**e_rea, "occ": sorted(list(cc) for cc in crop_r)},
                "expected": {"inv": full_i, "reacc": full_r, "reacc_hover_hold_valid": hold_full},
            })
            print(f"run {run} L{inv.line} {T} {rec['class']}/{cause} -> {records[-1]['judge_list']} reacc L{first.line} +{first.t - inv.t:.3f} s "
                  f"{'re-emitted' if reemitted else 'same message'} | inv fires {full_i['fires']} cell {full_i['cell']} (logged {logged_cell}) | "
                  f"reacc fires {full_r['fires']} | crop {len(crop_i)}/{len(occ_inv)} + {len(crop_r)}/{len(occ_rea)} cells | cmd {cmd_src}")
    pre = preliftoff_cases()
    canon = json.dumps({"records": records, "preliftoff": pre}, sort_keys=True, separators=(",", ":"))
    out = {
        "schema": SCHEMA,
        "source": "logs_local/runs/h1_df922c9_{1,2}: the frozen judge's trigger2_classified (hits + watch + governed) "
                  "+ the bag's voxel_grid / odom at each decisive epoch",
        "r_cells": R_CELLS,
        "k_cells": K_CELLS,
        "a_max": A_MAX,
        "resolution": RES,
        "content_sha256": hashlib.sha256(canon.encode()).hexdigest(),
        "records": records,
        "preliftoff": pre,
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=None, separators=(",", ":"), sort_keys=True)
        fh.write("\n")
    print(f"wrote {OUT}: {len(records)} records + {len(pre['cases'])} pre-liftoff cases, sha256 {out['content_sha256'][:16]}")


if __name__ == "__main__":
    main()
