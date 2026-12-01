#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
import hashlib
import json
import math
import os
import re
import sqlite3
import sys

import numpy as np
from pyulog import ULog
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(WS, "src", "aether_pilot"))
from aether_pilot.grid_parse import parse_occupied_cells  # noqa: E402

RUN = os.path.join(WS, "logs_local", "runs", "p1c_7bc8d30_s43b")
WORLD = os.path.join(WS, "worlds", "demo", "seed_43_rooms.sdf")
OUT = os.path.join(HERE, "p1c_s43b_pillar.json")
SCHEMA = "aether-pilot-p1b-pillar/1"
RES = 0.2
T0 = 1796057755.1221135
W_NOMINAL = T0 + 264.58
T_END = T0 + 269.0
CROP = ((-63, -25), (22, 87))
CROP_Z = (-2, 26)


def align(lp, odom):
    t = lp["timestamp"] * 1e-6

    def err(off):
        tq = odom[:, 0] - off
        e = np.interp(tq, t, lp["y"]) - odom[:, 1]
        n = np.interp(tq, t, lp["x"]) - odom[:, 2]
        u = -np.interp(tq, t, lp["z"]) - odom[:, 3]
        return float(np.sqrt(np.mean(e * e + n * n + u * u)))

    coarse = min(np.arange(T0 - 120.0, T0 + 1.0, 0.1), key=err)
    best = min(((err(o), float(o)) for o in np.arange(coarse - 0.1, coarse + 0.1, 0.002)))
    assert best[0] < 0.02, best
    return best


def main():
    db = sqlite3.connect(f"file:{os.path.join(RUN, 'bag', 'bag_0.db3')}?mode=ro", uri=True)
    topics = {name: tid for tid, name in db.execute("select id, name from topics")}
    lo, hi = int((W_NOMINAL - 1.0) * 1e9), int(T_END * 1e9)

    def rows(topic, kind, a=lo, b=hi):
        cls = get_message(kind)
        q = "select timestamp, data from messages where topic_id=? and timestamp between ? and ? order by timestamp"
        for ts, data in db.execute(q, (topics[topic], a, b)):
            yield ts * 1e-9, deserialize_message(data, cls)

    targets = []
    for t, m in rows("/drone_1/aether/target", "geometry_msgs/msg/PoseStamped"):
        q = m.pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
        p = m.pose.position
        targets.append([t, p.x, p.y, p.z, yaw])
    grids = []
    for t, m in rows("/drone_1/aether/viz/voxel_grid", "sensor_msgs/msg/PointCloud2"):
        f = {x.name: x.offset for x in m.fields}
        cells = parse_occupied_cells(m.data, m.point_step, f["x"], f["y"], f["z"], f["rgb"], m.width * m.height, RES)
        grids.append((t, {
            c for c in cells
            if CROP[0][0] <= c[0] <= CROP[0][1] and CROP[1][0] <= c[1] <= CROP[1][1]
            and CROP_Z[0] <= c[2] <= CROP_Z[1]
        }))
    odom = np.array([
        [t, m.pose.pose.position.x, m.pose.pose.position.y, m.pose.pose.position.z]
        for t, m in rows("/drone_1/odom", "nav_msgs/msg/Odometry", int((W_NOMINAL - 3.0) * 1e9), hi)
    ])

    u = ULog(os.path.join(RUN, "px4_1.ulg"), ["vehicle_local_position", "trajectory_setpoint"])
    d = {x.name: x.data for x in u.data_list}
    lp, ts = d["vehicle_local_position"], d["trajectory_setpoint"]
    err, off = align(lp, odom)
    tl = lp["timestamp"] * 1e-6 + off
    tt = ts["timestamp"] * 1e-6 + off
    i = int(np.argmin(np.abs(tt - W_NOMINAL)))
    assert abs(tt[i] - W_NOMINAL) < 0.1
    W = float(tt[i])
    veh = [float(np.interp(W, tl, lp[k])) for k in ("y", "x")] + [-float(np.interp(W, tl, lp["z"]))]
    vel = [float(np.interp(W, tl, lp[k])) for k in ("vy", "vx")] + [-float(np.interp(W, tl, lp["vz"]))]
    dt = tt[i] - tt[i - 1]
    sp_ned = [float(ts[f"position[{k}]"][i]) for k in range(3)]
    sp_vel_ned = [float((ts[f"position[{k}]"][i] - ts[f"position[{k}]"][i - 1]) / dt) for k in range(3)]

    with open(os.path.join(RUN, "verdict.json"), "r", encoding="utf-8") as fh:
        map_to_world = json.load(fh)["offset_prearm"]["offset"]
    with open(WORLD, "r", encoding="utf-8") as fh:
        m = re.search(
            r"<model name='obstacle_11'>.*?<pose>(\S+) (\S+) \S+ .*?<radius>(\S+)</radius>", fh.read()
        )
    pillar = [float(m.group(1)) - map_to_world[0], float(m.group(2)) - map_to_world[1], float(m.group(3))]

    base_i = max(k for k, g in enumerate(grids) if g[0] <= W)
    base = grids[base_i][1]
    deltas, prev = [], base
    for t, s in grids[base_i + 1:]:
        deltas.append({"t": t, "add": sorted(s - prev), "remove": sorted(prev - s)})
        prev = s
    cases = {
        "W": W,
        "t_end": T_END,
        "vehicle_enu": veh,
        "vehicle_vel_enu": vel,
        "setpoint_ned": sp_ned,
        "setpoint_vel_ned": sp_vel_ned,
        "setpoint_yaw_ned": float(ts["yaw"][i]),
        "targets": targets,
        "grid_base": {"t": grids[base_i][0], "cells": sorted(base)},
        "grid_deltas": deltas,
        "pillar_map": pillar,
    }
    canon = json.dumps({"cases": cases}, sort_keys=True, separators=(",", ":"))
    out = {
        "schema": SCHEMA,
        "resolution": RES,
        "source": "logs_local/runs/p1c_7bc8d30_s43b (bag, px4_1.ulg, verdict.json) + worlds/demo/seed_43_rooms.sdf",
        "t0": T0,
        "ulog_alignment": {"offset_s": off, "rms_m": err},
        "map_to_world": map_to_world,
        "cases": cases,
        "content_sha256": hashlib.sha256(canon.encode()).hexdigest(),
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, separators=(",", ":"))
    print(f"wrote {OUT}: {len(targets)} targets, {len(grids) - base_i} grids, base {len(base)} cells, "
          f"alignment rms {err:.4f} m, {os.path.getsize(OUT)} bytes")


if __name__ == "__main__":
    main()
