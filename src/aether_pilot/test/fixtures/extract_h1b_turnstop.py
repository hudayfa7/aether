#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import math
import os
import re

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
DUMPS = os.path.join(WS, "logs_local", "path_to_bar", "stage3bpp", "turnstop", "dumps")
RUNS = os.path.join(WS, "logs_local", "runs")
RUST_FX = os.path.join(WS, "src", "aether_core", "tests", "fixtures", "h1")
OUT = os.path.join(HERE, "h1b_turnstop.json")
SCHEMA = "aether-pilot-h1b-turnstop/1"
RES = 0.2

CASES = {
    "node8": dict(run="h1b_20c1dc0_1", lp=(DUMPS, "h1b_r1"), grids=os.path.join(DUMPS, "grids_h1b_r1.json"),
                  tg=os.path.join(DUMPS, "tg_h1b_r1.json"), rust="h1b_r1_turnstop", W=1790834972.595,
                  lines=(1112, 1160), first_cycle_line=1132, invalidation_line=1136),
    "node6": dict(run="h1bp_960092b_2", lp=(DUMPS, "h1bp_r2"), grids=os.path.join(DUMPS, "grids_h1bp_r2.json"),
                  tg=os.path.join(DUMPS, "tg_h1bp_r2.json"), rust="h1bp_r2_turnstop", W=1790904247.30,
                  lines=(1255, 1300), first_cycle_line=1269, invalidation_line=1278),
}

N = r"(-?[\d.]+)"
STAMP_RE = re.compile(r"\[(\d{10}\.\d+)\]")
PLAN_RE = re.compile(r"\[AETHER\] Plan\[(\w+)\]: pos=\(" + N + ", " + N + ", " + N + r"\) → target=\(" + N + ", " + N + ", " + N + r"\)")
ACCEPT_RE = re.compile(r"\[(\d{10}\.\d+)\] \[aether_pilot_drone_1\]: target accepted: ENU=\(" + N + "," + N + "," + N + r"\) yaw_ned=" + N)
INVAL_RE = re.compile(r"\[(\d{10}\.\d+)\] \[aether_pilot_drone_1\]: held target invalidated: ENU=\(" + N + "," + N + "," + N
                      + r"\) blocking OCCUPIED cell=\((-?\d+), (-?\d+), (-?\d+)\)")


def yaw_enu(yaw_ned: float) -> float:
    return math.remainder(math.pi / 2 - yaw_ned, 2 * math.pi)


def initial_state(case: dict) -> dict:
    d, tag = case["lp"]
    lp = np.load(os.path.join(d, f"lp_{tag}.npy"))
    ts = np.load(os.path.join(d, f"ts_{tag}.npy"))
    al = np.load(os.path.join(d, f"align_{tag}.npy"))
    toff, poff = float(al[0]), [float(v) for v in al[1:]]
    lpt, tst = lp[:, 0] * 1e-6, ts[:, 0] * 1e-6
    W = case["W"]
    i = int(np.searchsorted(lpt, W + toff))
    j = int(np.searchsorted(tst, W + toff))
    sa, sb = ts[j - 1], ts[j]
    spa = [float(sa[2]) + poff[0], float(sa[1]) + poff[1], -float(sa[3]) + poff[2]]
    spb = [float(sb[2]) + poff[0], float(sb[1]) + poff[1], -float(sb[3]) + poff[2]]
    dts = float(sb[0] - sa[0]) * 1e-6
    fr = (W + toff - float(sa[0]) * 1e-6) / dts
    return {
        "pos": [float(lp[i, 2]) + poff[0], float(lp[i, 1]) + poff[1], -float(lp[i, 3]) + poff[2]],
        "vel": [float(lp[i, 5]), float(lp[i, 4]), -float(lp[i, 6])],
        "yaw": yaw_enu(float(lp[i, 7])),
        "setpoint": [spa[k] + fr * (spb[k] - spa[k]) for k in range(3)],
        "setpoint_vel": [(spb[k] - spa[k]) / dts for k in range(3)],
        "setpoint_yaw": yaw_enu(float(sb[4])),
        "ulog_vehicle": [[float(lp[k, 0]) * 1e-6 - toff, float(lp[k, 2]) + poff[0], float(lp[k, 1]) + poff[1], -float(lp[k, 3]) + poff[2],
                          yaw_enu(float(lp[k, 7]))]
                         for k in range(int(np.searchsorted(lpt, W + toff - 1.0)), int(np.searchsorted(lpt, W + toff + 12.0)), 5)],
    }


def log_facts(case: dict):
    lo, hi = case["lines"]
    plans, accepts, inval = [], [], None
    with open(os.path.join(RUNS, case["run"], "launch.log"), "r", errors="replace") as fh:
        for n, ln in enumerate(fh, 1):
            if n > hi:
                break
            m = ACCEPT_RE.search(ln)
            if m and n >= lo - 40:
                accepts.append([float(m.group(1)), [float(m.group(k)) for k in (2, 3, 4)], yaw_enu(float(m.group(5)))])
                continue
            m = INVAL_RE.search(ln)
            if m and n == case["invalidation_line"]:
                inval = {"t": float(m.group(1)), "target": [float(m.group(k)) for k in (2, 3, 4)],
                         "cell": [int(m.group(k)) for k in (5, 6, 7)], "line": n}
                continue
            m = PLAN_RE.search(ln)
            if m and n >= lo:
                plans.append((n, [float(m.group(k)) for k in (2, 3, 4)], [float(m.group(k)) for k in (5, 6, 7)]))
    assert inval is not None, case["run"]
    return plans, accepts, inval


def plan_cycles(case: dict, plans, tg, rust):
    first = case["first_cycle_line"]
    before = max(p[0] for p in plans if p[0] < first)
    first_target = next(p[2] for p in plans if p[0] == first)
    k1 = next(k for k, r in enumerate(tg) if r[0] >= case["W"] - 0.05 and all(abs(r[2 + a] - first_target[a]) < 0.006 for a in range(3)))
    rows = tg[k1 - 1:]
    cyc = [p for p in plans if p[0] >= before]
    out, k = [], 0
    for line, pose, target in cyc:
        while k < len(rows) and not all(abs(rows[k][2 + a] - target[a]) < 0.006 for a in range(3)):
            k += 1
        if k >= len(rows):
            break
        stamp = rust["facts"]["stamps"].get(f"L{line}")
        out.append({"line": line, "t": rows[k][0], "t_sim": rows[k][1], "pose": pose, "target": target, "yaw": rows[k][5],
                    "stamp": stamp, "lag": None if stamp is None else rows[k][1] - stamp})
        k += 1
    assert len(out) > 1 and out[0]["line"] == before and out[1]["line"] == first, (case["run"], out[:2])
    assert out[0]["t"] < case["W"] <= out[1]["t"], "the seed cycle precedes W, the first named one follows it"
    return out


def grid_chain(case: dict) -> dict:
    with open(case["grids"]) as fh:
        grids = json.load(fh)
    k0 = max(k for k, g in enumerate(grids) if g["t"] <= case["W"] - 0.3)
    keep = grids[k0:]
    base = sorted(tuple(x) for x in keep[0]["cells"])
    out = {"t": [g["t"] for g in keep], "base": [v for cell in base for v in cell], "deltas": []}
    prev = set(base)
    for g in keep[1:]:
        cur = set(tuple(x) for x in g["cells"])
        out["deltas"].append({"add": [v for c in sorted(cur - prev) for v in c], "rem": [v for c in sorted(prev - cur) for v in c]})
        prev = cur
    return out


def main() -> None:
    cases = {}
    for tag, c in CASES.items():
        with open(c["tg"]) as fh:
            tg = json.load(fh)
        with open(os.path.join(RUST_FX, f"{c['rust']}.json")) as fh:
            rust = json.load(fh)
        plans, accepts, inval = log_facts(c)
        cycles = plan_cycles(c, plans, tg, rust)
        pos = {n["id"]: n["pos"] for n in rust["graph"]["nodes"]}
        hist = [a for a in accepts if a[0] <= c["W"]]
        assert hist, tag
        out = {"run": c["run"], "W": c["W"], "init": initial_state(c), "accepts_before_W": hist[-12:], "held_at_W": hist[-1][1],
               "held_yaw_at_W": hist[-1][2], "cycles": cycles, "invalidation": inval, "grids": grid_chain(c),
               "schedule": [[r[0], r[2], r[3], r[4], r[5]] for r in tg if r[0] >= c["W"] - 1.5]}
        if tag == "node8":
            route = rust["facts"]["pop"]["held_route"]
            out["route"] = {"ids": route, "pos": [pos[i] for i in route], "goal": rust["facts"]["cut"]["goal"]}
        else:
            cut = rust["facts"]["cut"]
            out["route"] = {"ids": cut["route"], "pos": [pos[i] for i in cut["route"]], "goal": cut["goal"],
                            "ranked_start": rust["facts"]["rstart"]["ranked_start"],
                            "ranked_start_pos": pos[rust["facts"]["rstart"]["ranked_start"]]}
        cases[tag] = out
    canon = json.dumps({"cases": cases}, sort_keys=True, separators=(",", ":"))
    fx = {"schema": SCHEMA, "resolution": RES, "content_sha256": hashlib.sha256(canon.encode()).hexdigest(), "cases": cases,
          "source": "logs_local/runs/h1b_20c1dc0_1 + h1bp_960092b_2 (launch.log), the dumps in "
                    "logs_local/path_to_bar/stage3bpp/turnstop/dumps + stage3bp/h1bp_read, and the Rust replay "
                    "fixtures h1b_r1_turnstop / h1bp_r2_turnstop"}
    with open(OUT, "w") as fh:
        json.dump(fx, fh, indent=None, separators=(",", ":"), sort_keys=True)
        fh.write("\n")
    print(f"wrote {OUT}: sha256 {fx['content_sha256'][:16]}, {os.path.getsize(OUT)} bytes")
    for tag, c in cases.items():
        lags = [x["lag"] for x in c["cycles"] if x["lag"] is not None]
        print(f"  {tag}: {len(c['cycles'])} cycles, lags {[round(v, 3) for v in lags]}, invalidation {c['invalidation']}")


if __name__ == "__main__":
    main()
