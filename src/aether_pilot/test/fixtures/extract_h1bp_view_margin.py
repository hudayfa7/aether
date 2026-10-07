#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(HERE, "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(WS, "scripts"))
sys.path.insert(0, os.path.join(WS, "src", "aether_pilot"))
sys.path.insert(0, os.path.join(WS, "src", "aether_pilot", "test"))

from aether_harness.verdict import world as WD  # noqa: E402

SCHEMA = "aether-pilot-h1bp-view-margin/2"
READ = os.path.join(WS, "logs_local", "path_to_bar", "stage3bp", "h1bp_read")
RUNS = os.path.join(WS, "logs_local", "runs")
OUT = os.path.join(HERE, "h1bp_view_margin.json")
RES = 0.2
WINDOW_DIMS_M = (20.0, 20.0, 10.0)

CASES = {
    "r1": dict(run="h1bp_960092b_1", W=1790903519.0, T_SW=1790903522.20, T_GRID=1790903522.273,
               goal=(17.30, -17.10, 2.30), c_old=(15.42, -7.79, 2.27), c_new=(16.70, -14.26, 2.29)),
    "r2": dict(run="h1bp_960092b_2", W=1790904324.6, T_SW=1790904327.00, T_GRID=1790904327.075,
               goal=(19.90, -14.70, 2.30), c_old=(9.91, -13.64, 3.24), c_new=(16.69, -14.10, 1.91)),
}
CONTACT_SOLID = {"r1": "wall_south", "r2": "wall_east"}
READ_TABLE = {
    "r1": {"P": 0.000, "K": 0.063, "R6": 1.433, "KR6": 0.898},
    "r2": {"P": 0.153, "K": 0.000, "R6": 2.970, "KR6": 0.844},
}

PLAN_RE = re.compile(
    r"\[AETHER\] Plan\[\w+\]: pos=\((-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\) → "
    r"target=\((-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\)"
)
RECENTER_RE = re.compile(r"\[AETHER\] Grid recentered on \((-?[\d.]+), (-?[\d.]+), (-?[\d.]+)\)")
SKIP_RE = re.compile(r"\[AETHER\] (WARN: sampler found no valid candidates|ERROR: CUDA raycast failed)")


def yaw_enu(yaw_ned: float) -> float:
    return math.remainder(math.pi / 2 - yaw_ned, 2 * math.pi)


def window_origin(c) -> list:
    out = []
    for i, dim in enumerate(WINDOW_DIMS_M):
        v = c[i] / RES
        assert abs(v - math.floor(v) - 0.5) > 1e-6, "a .5 tie would need the f32 rule"
        out.append(round(v) * RES - dim / 2.0)
    return out


def plan_lines(run: str):
    plans, recs, skips = [], [], []
    with open(os.path.join(RUNS, run, "launch.log"), "r", errors="replace") as fh:
        for n, ln in enumerate(fh, 1):
            m = PLAN_RE.search(ln)
            if m:
                v = [float(m.group(i)) for i in range(1, 7)]
                plans.append((n, tuple(v[:3]), tuple(v[3:])))
                continue
            m = RECENTER_RE.search(ln)
            if m:
                recs.append((n, tuple(float(m.group(i)) for i in range(1, 4))))
                continue
            if SKIP_RE.search(ln):
                skips.append(n)
    return plans, recs, skips


def pair_schedule(tag: str, tg: list):
    c = CASES[tag]
    plans, recs, skips = plan_lines(c["run"])
    n = len(tg)
    hits = []
    for j in range(len(plans) - n + 1):
        if all(all(abs(plans[j + i][2][k] - tg[i][2 + k]) < 0.006 for k in range(3)) for i in range(n)):
            hits.append(j)
    assert len(hits) == 1, f"{tag}: {len(hits)} schedule alignments"
    j = hits[0]
    rec = [r for r in recs if all(abs(r[1][k] - c["c_new"][k]) < 0.006 for k in range(3))]
    old = [r for r in recs if all(abs(r[1][k] - c["c_old"][k]) < 0.006 for k in range(3))]
    assert len(rec) == 1 and len(old) == 1, f"{tag}: recenter lines {rec} / {old}"
    assert not [r for r in recs if old[0][0] < r[0] < rec[0][0]], f"{tag}: an intermediate recenter"
    i_sw = next(i for i, row in enumerate(tg) if row[0] >= c["T_SW"])
    line_sw = plans[j + i_sw][0]
    prev_plan = max(p[0] for p in plans if p[0] < line_sw)
    assert prev_plan < rec[0][0] < line_sw, f"{tag}: the flown switch is not the recenter cycle"
    assert plans[j + i_sw][1] == tuple(round(v, 2) for v in c["c_new"]), f"{tag}: recenter pose"
    first = plans[j][0]
    assert first > old[0][0], f"{tag}: the schedule starts before the old window"
    epoch = [p for p in plans if old[0][0] < p[0] < first]
    assert epoch and epoch[0][1] == tuple(round(v, 2) for v in c["c_old"]), (
        f"{tag}: the epoch's first cycle is not the one that centred the old window"
    )
    last = plans[j + n - 1][0]
    assert not [s for s in skips if old[0][0] < s <= last], f"{tag}: a skipped cycle in the epoch"
    return [list(plans[j + i][1]) for i in range(n)], [list(p[1]) for p in epoch]


def initial_state(tag: str) -> dict:
    c = CASES[tag]
    lp = np.load(os.path.join(READ, f"lp_{tag}.npy"))
    ts = np.load(os.path.join(READ, f"ts_{tag}.npy"))
    al = np.load(os.path.join(READ, f"align_{tag}.npy"))
    toff, poff = float(al[0]), [float(v) for v in al[1:]]
    lpt = lp[:, 0] * 1e-6
    tst = ts[:, 0] * 1e-6
    W = c["W"]
    i = int(np.searchsorted(lpt, W + toff))
    pos = [float(lp[i, 2]) + poff[0], float(lp[i, 1]) + poff[1], -float(lp[i, 3]) + poff[2]]
    vel = [float(lp[i, 5]), float(lp[i, 4]), -float(lp[i, 6])]
    j = int(np.searchsorted(tst, W + toff))
    sa, sb = ts[j - 1], ts[j]
    spa = [float(sa[2]) + poff[0], float(sa[1]) + poff[1], -float(sa[3]) + poff[2]]
    spb = [float(sb[2]) + poff[0], float(sb[1]) + poff[1], -float(sb[3]) + poff[2]]
    dts = float(sb[0] - sa[0]) * 1e-6
    fr = (W + toff - float(sa[0]) * 1e-6) / dts
    return {
        "pos": pos,
        "vel": vel,
        "yaw": yaw_enu(float(lp[i, 7])),
        "setpoint": [spa[k] + fr * (spb[k] - spa[k]) for k in range(3)],
        "setpoint_vel": [(spb[k] - spa[k]) / dts for k in range(3)],
        "setpoint_yaw": yaw_enu(float(sb[4])),
    }


def grid_chain(tag: str) -> dict:
    c = CASES[tag]
    with open(os.path.join(READ, f"grids_{tag}.json")) as fh:
        grids = json.load(fh)
    k0 = max(k for k, g in enumerate(grids) if g["t"] <= c["W"])
    keep = grids[k0:]
    base = sorted(tuple(x) for x in keep[0]["cells"])
    out = {"t": [g["t"] for g in keep], "base": [v for cell in base for v in cell], "deltas": []}
    prev = set(base)
    for g in keep[1:]:
        cur = set(tuple(x) for x in g["cells"])
        out["deltas"].append({
            "add": [v for cell in sorted(cur - prev) for v in cell],
            "rem": [v for cell in sorted(prev - cur) for v in cell],
        })
        prev = cur
    return out


def main() -> None:
    cases = {}
    solids = None
    for tag, c in CASES.items():
        with open(os.path.join(READ, f"tg_{tag}.json")) as fh:
            tg = json.load(fh)
        rd = os.path.join(RUNS, c["run"])
        with open(os.path.join(rd, "verdict.json")) as fh:
            woff = json.load(fh)["coverage"]["offset"]
        with open(os.path.join(rd, "manifest.json")) as fh:
            world = json.load(fh)["world"]["path"]
        s = [[x.name, x.kind, x.cx, x.cy, x.cz, x.hx, x.hy, x.hz] for x in WD.parse_sdf_solids(world)]
        assert solids is None or s == solids, "both flights fly the same world"
        solids = s
        assert CONTACT_SOLID[tag] in [x[0] for x in s], f"{tag}: the contact solid"
        plan_poses, epoch_poses = pair_schedule(tag, tg)
        cases[tag] = {
            "run": c["run"],
            "W": c["W"],
            "T_SW": c["T_SW"],
            "T_GRID": c["T_GRID"],
            "goal": list(c["goal"]),
            "c_old": list(c["c_old"]),
            "c_new": list(c["c_new"]),
            "window_old_origin": window_origin(c["c_old"]),
            "init": initial_state(tag),
            "schedule": [[r[0], r[2], r[3], r[4], r[5]] for r in tg],
            "plan_poses": plan_poses,
            "epoch_poses": epoch_poses,
            "contact_solid": CONTACT_SOLID[tag],
            "grids": grid_chain(tag),
            "world_offset": list(woff),
            "read_table": READ_TABLE[tag],
        }
    canon = json.dumps({"cases": cases, "solids": solids}, sort_keys=True, separators=(",", ":"))
    out = {
        "schema": SCHEMA,
        "source": "the H1b' read's dumps (logs_local/path_to_bar/stage3bp/h1bp_read) of "
                  "logs_local/runs/h1bp_960092b_{1,2} + their launch.log / verdict.json / world",
        "resolution": RES,
        "window_dims_m": list(WINDOW_DIMS_M),
        "content_sha256": hashlib.sha256(canon.encode()).hexdigest(),
        "cases": cases,
        "solids": solids,
    }
    with open(OUT, "w") as fh:
        json.dump(out, fh, indent=None, separators=(",", ":"), sort_keys=True)
        fh.write("\n")
    print(f"wrote {OUT}: sha256 {out['content_sha256'][:16]}, {os.path.getsize(OUT)} bytes")

    import test_view_margin_replay as T  # noqa: E402

    fx = T.load_fixture()
    for tag in CASES:
        for keep, key in ((False, "P"), (True, "K")):
            r = T.replay(fx, tag, T.FLOWN_RECENTER_MARGIN, T.FLOWN_RECENTER_MARGIN, keep_goal=keep)
            print(f"  {tag} {key}: dmin {r.dmin:.4f} m ({r.dmin_solid}), recenter shift {r.shift_s:+.3f} s "
                  f"(read {READ_TABLE[tag][key]:.3f})")
            assert abs(r.shift_s) < 1e-9
            assert abs(r.dmin - READ_TABLE[tag][key]) < 0.001, (tag, key, r.dmin)
        for xy in (T.FLOWN_RECENTER_MARGIN, 0.30):
            e = T.replay_vs_epoch(fx, tag, xy, T.FLOWN_RECENTER_MARGIN)
            print(f"  {tag} epoch at xy {xy:.2f}: {e.kind}, replay recentres at {e.k_replay}, "
                  f"epoch recentres {e.fired}, contact face held from {e.k_held}")


if __name__ == "__main__":
    main()
