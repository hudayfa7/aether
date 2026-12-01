#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import bisect
import json
import math
import os
import re
import sqlite3
import struct
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
sys.path.insert(0, os.path.join(WS, "scripts"))
sys.path.insert(0, os.path.join(WS, "src", "aether_pilot"))

from aether_harness.verdict import launchlog as LL  # noqa: E402
from aether_pilot import safety  # noqa: E402

from rclpy.serialization import deserialize_message  # noqa: E402
from geometry_msgs.msg import PoseStamped  # noqa: E402
from nav_msgs.msg import Odometry  # noqa: E402
from sensor_msgs.msg import PointCloud2  # noqa: E402
from visualization_msgs.msg import MarkerArray  # noqa: E402

SCHEMA = "aether-h1-fixture/2"
RES = 0.2
RES32 = np.float32(0.2)
DIMS = (100, 100, 50)
INIT_ORIGIN_VOXEL = (-50, -50, -25)
NODE_SPACING = 5.0
EDGE_MAX = 15.0
BAND = (1.0, 3.5)
RUNS = os.path.join(WS, "logs_local", "runs")
N = r"(-?[\d.]+)"
L2G_RE = re.compile(r"\[AETHER\] LOCAL \S+ GLOBAL: streak (\d+) \S+ \d+, routing to cluster (\d+) \((\d+) hops, approach \(" + N + ", " + N + ", " + N + r"\)\)")
REROUTE_RE = re.compile(r"\[AETHER\] GLOBAL: route invalidated \S+ re-routed to cluster (\d+) \((\d+) hops, approach \(" + N + ", " + N + ", " + N + r"\)\)")
RECENTER_RE = re.compile(r"\[AETHER\] Grid recentered on \(" + N + ", " + N + ", " + N + r"\)")
RETIRED_RE = re.compile(r"\[AETHER\] cluster retired: (\S+) (\d+) consecutive ranks at \(" + N + ", " + N + ", " + N + r"\) \S+ cluster (\d+)")
COMMIT_RE = re.compile(r"committed=([-\d.]+|none)")
REFPUB_RE = re.compile(r"target refusal published: ENU=\(" + N + "," + N + "," + N + r"\) cause=(\S+)")
RELEASE_RE = re.compile(r"\[AETHER\] LOCAL: commit released \(([^)]+)\) target=\(" + N + ", " + N + ", " + N + r"\)")
RELEASE_AGE_RE = re.compile(r"\[AETHER\] LOCAL: commit released \(([^)]+)\) target=\(" + N + ", " + N + ", " + N + r"\) after " + N + " s at " + N + " m")
STAY_LOCAL_RE = re.compile(r"\[AETHER\] WARN: low-gain streak (\d+) \S+ (\d+) but routing unroutable \(clusters live, no route\) \S+ staying LOCAL")
FALLBACK_RE = re.compile(r"\[AETHER\] WARN: GLOBAL re-route unroutable \(clusters live, no route\) \S+ falling back to LOCAL")


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def rle(chars: str) -> str:
    out = []
    i = 0
    n = len(chars)
    while i < n:
        j = i
        while j < n and chars[j] == chars[i]:
            j += 1
        out.append(f"{chars[i]}{j - i}")
        i = j
    return "".join(out)


def rle_array(codes: np.ndarray, alphabet: str) -> str:
    flat = codes.ravel()
    if flat.size == 0:
        return ""
    b = np.flatnonzero(np.diff(flat)) + 1
    starts = np.concatenate(([0], b))
    ends = np.concatenate((b, [flat.size]))
    return "".join(f"{alphabet[flat[s]]}{e - s}" for s, e in zip(starts, ends))


def grid_checksum(origin, roi_lo, roi_hi, states: np.ndarray) -> str:
    head = b"G" + struct.pack("<9i", *origin, *roi_lo, *roi_hi)
    return f"{fnv1a64(head + states.astype(np.uint8).tobytes()):016x}"


def f32(v) -> bytes:
    return struct.pack("<f", float(v))


def q4(v) -> bytes:
    return struct.pack("<q", math.floor(float(v) * 1e4 + 0.5))


def s_(x: str) -> bytes:
    b = x.encode("utf-8")
    return struct.pack("<I", len(b)) + b


def opt_q4(v) -> bytes:
    return b"\x00" if v is None else b"\x01" + q4(v)


def canonical(v) -> bytes:
    if v is None:
        return b"n"
    if isinstance(v, bool):
        return b"t" if v else b"f"
    if isinstance(v, (int, float)):
        return b"d" + q4(v)
    if isinstance(v, str):
        return b"s" + s_(v)
    if isinstance(v, (list, tuple)):
        return b"a" + struct.pack("<I", len(v)) + b"".join(canonical(x) for x in v)
    if isinstance(v, dict):
        keys = sorted(v, key=lambda k: k.encode("utf-8"))
        return b"o" + struct.pack("<I", len(keys)) + b"".join(s_(k) + canonical(v[k]) for k in keys)
    raise TypeError(f"not a JSON value: {type(v)}")


def fixture_checksum(fx: dict) -> str:
    buf = bytearray(b"F")
    buf += s_(fx["name"]) + s_(fx["run"]) + q4(fx["resolution"]) + struct.pack("<3I", *fx["window_dims"])
    for v in fx["world_offset"]:
        buf += q4(v)
    buf += q4(fx["t0"]) + q4(fx["liftoff_rel"])
    for g in fx["grids"]:
        buf += s_(g["label"]) + struct.pack("<I", g["bag_index"]) + q4(g["t_rel"]) + struct.pack("<Q", int(g["fnv1a64"], 16))
    for c in fx["cycles"]:
        buf += struct.pack("<I", c["line"]) + c["mode"][0].encode()
        for v in c["pos"] + c["target"]:
            buf += f32(v)
        buf += struct.pack("<II", c["gain"], c["streak"])
        buf += q4(c["yaw"]) + q4(c["t_rel"]) + opt_q4(c.get("committed")) + opt_q4(c.get("pub_rel")) + opt_q4(c.get("t_sim"))
        buf += opt_q4(c.get("odom_yaw"))
        op = c.get("odom_pos")
        buf += b"\x00" if op is None else b"\x01" + b"".join(q4(v) for v in op)
    gr = fx.get("graph")
    if not gr:
        buf += b"-"
    else:
        buf += b"g" + q4(gr["node_spacing"]) + q4(gr["edge_max_length"]) + q4(gr["flight_band"][0]) + q4(gr["flight_band"][1])
        for nd in gr["nodes"]:
            buf += struct.pack("<I", nd["id"])
            for v in nd["pos"]:
                buf += f32(v)
            buf += struct.pack("<I", nd["line"]) + q4(nd["t_rel"]) + s_(nd["grid"])
        for a, b in gr["edges"]:
            buf += struct.pack("<II", a, b)
    for cl in fx["clusters"]:
        buf += struct.pack("<Q", cl["id"])
        for v in cl["approach"]:
            buf += f32(v)
        buf += s_(cl.get("source", ""))
        buf += b"\x00" if cl.get("grid") is None else b"\x01" + s_(cl["grid"])
    buf += struct.pack("<I", len(fx["odom"]))
    for row in fx["odom"]:
        for v in row:
            buf += q4(v)
    for raw in (fx["events"], fx["markers"]):
        buf += canonical(raw)
    buf += canonical(fx["facts"])
    return f"{fnv1a64(bytes(buf)):016x}"


def quat_yaw(q) -> float:
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class Run:
    def __init__(self, rid: str):
        self.rid = rid
        self.dir = os.path.join(RUNS, rid)
        self.v = json.load(open(os.path.join(self.dir, "verdict.json")))
        self.t0 = float(self.v["t0"])
        self.lift = float(self.v["lifecycle"]["liftoff_t"])
        self.offset = [float(x) for x in self.v["coverage"]["offset"]]
        self.lines = open(os.path.join(self.dir, "launch.log"), encoding="utf-8", errors="replace").read().splitlines()
        self.a = LL.analyze_launch_lines(self.lines)
        self.stamps = self._stamps()
        self.db = sqlite3.connect(f"file:{os.path.join(self.dir, 'bag', 'bag_0.db3')}?mode=ro", uri=True)
        self.tid = {n: i for i, n in self.db.execute("select id, name from topics").fetchall()}
        self.grid_ns = [r[0] for r in self.db.execute("select timestamp from messages where topic_id=? order by timestamp", (self.tid["/drone_1/aether/viz/voxel_grid"],))]
        self.grid_ts = [n * 1e-9 for n in self.grid_ns]
        self._targets()
        self._odom_index()
        self._grid_cache = {}
        self._origins = self._origin_replay()

    def _stamps(self):
        out, last, first = [], None, None
        for ln in self.lines:
            m = re.search(r"\[(\d{10})\.(\d+)\]", ln)
            if m:
                last = float(m.group(1)) + float("0." + m.group(2))
                first = first if first is not None else last
            out.append(last)
        return [s if s is not None else first for s in out]

    def rel(self, t):
        return round(t - self.t0, 3)

    def _targets(self):
        rows = self.db.execute("select timestamp, data from messages where topic_id=? order by timestamp", (self.tid["/drone_1/aether/target"],)).fetchall()
        tg = []
        for ts, raw in rows:
            m = deserialize_message(raw, PoseStamped)
            p = m.pose.position
            tg.append((ts * 1e-9, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, (p.x, p.y, p.z)))
        plans = self.a.plans
        best = None
        for d in range(0, 30):
            ok = sum(1 for i in range(min(300, len(tg))) if i + d < len(plans) and all(abs(round(tg[i][2][k], 2) - plans[i + d].target[k]) < 0.0051 for k in range(3)))
            if best is None or ok > best[1]:
                best = (d, ok)
        d = best[0]
        self.plan_target = {}
        bad = 0
        for i, t in enumerate(tg):
            if i + d >= len(plans):
                break
            p = plans[i + d]
            if not all(abs(round(t[2][k], 2) - p.target[k]) < 0.0051 for k in range(3)):
                bad += 1
            self.plan_target[p.line] = t
        self.plan_target_offset, self.plan_target_mismatch = d, bad
        print(f"[{self.rid}] plans {len(plans)} targets {len(tg)} offset {d} target mismatches {bad}")

    def _odom_index(self):
        self.odom_ns = [r[0] for r in self.db.execute("select timestamp from messages where topic_id=? order by timestamp", (self.tid["/drone_1/odom"],))]
        self.odom_ts = [n * 1e-9 for n in self.odom_ns]

    def odom_near(self, t):
        i = bisect.bisect_left(self.odom_ts, t)
        cand = [j for j in (i - 1, i) if 0 <= j < len(self.odom_ts)]
        j = min(cand, key=lambda k: abs(self.odom_ts[k] - t))
        ts, raw = self.db.execute("select timestamp, data from messages where topic_id=? and timestamp=?", (self.tid["/drone_1/odom"], self.odom_ns[j])).fetchone()
        return ts * 1e-9, deserialize_message(raw, Odometry)

    def odom_between(self, ta, tb, every=6):
        rows = self.db.execute("select timestamp, data from messages where topic_id=? and timestamp>=? and timestamp<=? order by timestamp",
                               (self.tid["/drone_1/odom"], int(ta * 1e9), int(tb * 1e9))).fetchall()
        out = []
        for k, (ts, raw) in enumerate(rows):
            if k % every:
                continue
            m = deserialize_message(raw, Odometry)
            p, q, v = m.pose.pose.position, m.pose.pose.orientation, m.twist.twist.linear
            out.append([self.rel(ts * 1e-9), round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 4), round(p.x, 4), round(p.y, 4), round(p.z, 4),
                        round(v.x, 4), round(v.y, 4), round(v.z, 4), round(quat_yaw(q), 4)])
        return out

    def _origin_replay(self):
        ov = list(INIT_ORIGIN_VOXEL)
        seq = [(0.0, tuple(ov))]
        for i, ln in enumerate(self.lines):
            m = RECENTER_RE.search(ln)
            if m:
                c = [float(m.group(k)) for k in (1, 2, 3)]
                sh = [int(round(((c[a] - DIMS[a] * RES / 2.0) - ov[a] * RES) / RES)) for a in range(3)]
                ov = [ov[a] + sh[a] for a in range(3)]
                seq.append((self.stamps[i], tuple(ov)))
        return seq

    def grid_raw(self, k):
        ts, raw = self.db.execute("select timestamp, data from messages where topic_id=? and timestamp=?", (self.tid["/drone_1/aether/viz/voxel_grid"], self.grid_ns[k])).fetchone()
        return ts * 1e-9, raw

    def grid(self, k):
        if k in self._grid_cache:
            return self._grid_cache[k]
        ts, raw = self.grid_raw(k)
        m = deserialize_message(raw, PointCloud2)
        n = m.width * m.height
        offs = {f.name: f.offset for f in m.fields}
        buf = np.frombuffer(bytes(m.data), dtype=np.uint8).reshape(n, m.point_step)
        xyz = np.stack([buf[:, offs[a]:offs[a] + 4].copy().view("<f4").ravel() for a in "xyz"], axis=1)
        rgb = buf[:, offs["rgb"]:offs["rgb"] + 4].copy().view("<u4").ravel()
        assert np.all((rgb == 0x00FF0000) | (rgb == 0x0000C800)), "palette drift"
        e = max(i for i, (t, _) in enumerate(self._origins) if t <= ts)
        guesses = [self._origins[j][1] for j in (e, e + 1, e - 1) if 0 <= j < len(self._origins)]
        ov, err = None, None
        for guess in guesses:
            try:
                ov = origin_voxel_of(xyz, guess)
                break
            except AssertionError as x:
                err = err or x
        if ov is None:
            raise err
        loc = np.rint(xyz.astype(np.float64) / RES - 0.5).astype(np.int64) - np.asarray(ov)[None, :]
        assert loc.min() >= 0 and np.all(loc.max(axis=0) < np.asarray(DIMS)), (k, ov, loc.min(0), loc.max(0))
        st = np.zeros((DIMS[2], DIMS[1], DIMS[0]), dtype=np.uint8)
        st[loc[:, 2], loc[:, 1], loc[:, 0]] = np.where(rgb == 0x00FF0000, 2, 1)
        self._grid_cache[k] = (ts, tuple(int(v) for v in ov), st)
        if len(self._grid_cache) > 24:
            self._grid_cache.pop(next(iter(self._grid_cache)))
        return self._grid_cache[k]

    def grid_index_after(self, t):
        return bisect.bisect_right(self.grid_ts, t)

    def grid_index_before(self, t):
        return bisect.bisect_left(self.grid_ts, t) - 1

    def global_path_at(self, t):
        rows = self.db.execute("select timestamp, data from messages where topic_id=? and timestamp>=? and timestamp<=? order by timestamp",
                               (self.tid["/drone_1/aether/viz/global_path"], int((t - 0.1) * 1e9), int((t + 0.1) * 1e9))).fetchall()
        if not rows:
            return None
        ts, raw = min(rows, key=lambda r: abs(r[0] * 1e-9 - t))
        m = deserialize_message(raw, MarkerArray)
        for mk in m.markers:
            if mk.action == 0 and mk.type == 4:
                return [[round(p.x, 4), round(p.y, 4), round(p.z, 4)] for p in mk.points]
        return []

    def markers_at(self, t):
        rows = self.db.execute("select timestamp, data from messages where topic_id=? and timestamp>=? and timestamp<=? order by timestamp",
                               (self.tid["/drone_1/aether/viz/frontiers"], int((t - 0.1) * 1e9), int((t + 0.1) * 1e9))).fetchall()
        if not rows:
            return None
        ts, raw = min(rows, key=lambda r: abs(r[0] * 1e-9 - t))
        m = deserialize_message(raw, MarkerArray)
        out = []
        for mk in m.markers:
            if mk.action == 3:
                continue
            d = mk.scale.x
            n = (d / 0.15) ** 3
            out.append([round(mk.pose.position.x, 4), round(mk.pose.position.y, 4), round(mk.pose.position.z, 4), round(n, 1) if 0.3 < d < 1.5 else None])
        return {"t_rel": self.rel(ts * 1e-9), "clusters": out}

    def cycles(self, ln_lo, ln_hi, with_odom=True):
        out = []
        for p in self.a.plans:
            if not (ln_lo <= p.line <= ln_hi):
                continue
            m = COMMIT_RE.search(self.lines[p.line - 1])
            age = None if (m is None or m.group(1) == "none") else float(m.group(1))
            c = {"line": p.line, "t_rel": self.rel(p.t), "mode": p.mode, "pos": list(p.pos), "target": list(p.target), "yaw": p.yaw,
                 "gain": p.gain, "streak": p.streak, "committed": age}
            tg = self.plan_target.get(p.line)
            if tg is not None:
                c["pub_rel"] = self.rel(tg[0])
                c["t_sim"] = round(tg[1], 4)
                if with_odom:
                    ots, om = self.odom_near(tg[0])
                    c["odom_yaw"] = round(quat_yaw(om.pose.pose.orientation), 4)
                    c["odom_pos"] = [round(om.pose.pose.position.x, 4), round(om.pose.pose.position.y, 4), round(om.pose.pose.position.z, 4)]
            out.append(c)
        return out

    def cycle_grid_after(self, line):
        tg = self.plan_target[line]
        k = self.grid_index_after(tg[0])
        nxt = [t for t in self.plan_target.values() if t[0] > tg[0]]
        clean = (not nxt) or self.grid_ts[k] < min(t[0] for t in nxt)
        return k, clean

    def cycle_grid_before(self, line):
        tg = self.plan_target[line]
        return self.grid_index_before(tg[0])

    def events(self, ln_lo, ln_hi):
        ev = []
        for i in range(ln_lo - 1, min(ln_hi, len(self.lines))):
            ln = self.lines[i]
            t = self.rel(self.stamps[i])
            m = L2G_RE.search(ln)
            if m:
                ev.append({"line": i + 1, "t_rel": t, "kind": "l2g", "cluster": int(m.group(2)), "hops": int(m.group(3)), "approach": [float(m.group(k)) for k in (4, 5, 6)]})
                continue
            m = REROUTE_RE.search(ln)
            if m:
                ev.append({"line": i + 1, "t_rel": t, "kind": "reroute", "cluster": int(m.group(1)), "hops": int(m.group(2)), "approach": [float(m.group(k)) for k in (3, 4, 5)]})
                continue
            m = RECENTER_RE.search(ln)
            if m:
                ev.append({"line": i + 1, "t_rel": t, "kind": "recenter", "c": [float(m.group(k)) for k in (1, 2, 3)]})
                continue
            m = RETIRED_RE.search(ln)
            if m:
                ev.append({"line": i + 1, "t_rel": t, "kind": "retired", "reason": m.group(1), "ranks": int(m.group(2)), "approach": [float(m.group(k)) for k in (3, 4, 5)], "cluster": int(m.group(6))})
                continue
            m = LL.INVAL_RE.search(ln)
            if m:
                ev.append({"line": i + 1, "t_rel": t, "kind": "invalidated", "enu": [float(m.group(k)) for k in (1, 2, 3)], "cell": [int(m.group(k)) for k in (4, 5, 6)],
                           "braking": (m.group(7) or "").strip() or None})
                continue
            m = LL.BLOCK_RE.search(ln)
            if m:
                ev.append({"line": i + 1, "t_rel": t, "kind": "path_blocked", "start": [float(m.group(k)) for k in (1, 2, 3)], "target": [float(m.group(k)) for k in (4, 5, 6)],
                           "cell": [int(m.group(k)) for k in (7, 8, 9)]})
                continue
            m = REFPUB_RE.search(ln)
            if m:
                ev.append({"line": i + 1, "t_rel": t, "kind": "refusal", "enu": [float(m.group(k)) for k in (1, 2, 3)], "cause": m.group(4)})
                continue
            m = RELEASE_RE.search(ln)
            if m:
                ev.append({"line": i + 1, "t_rel": t, "kind": "commit_released", "reason": m.group(1), "target": [float(m.group(k)) for k in (2, 3, 4)]})
                continue
            m = LL.ACCEPT_RE.search(ln)
            if m:
                ev.append({"line": i + 1, "t_rel": t, "kind": "accepted", "enu": [float(m.group(k)) for k in (1, 2, 3)]})
        return ev


def origin_voxel_of(xyz: np.ndarray, guess):
    out = []
    for a in range(3):
        vals = np.unique(xyz[:, a])
        hits = []
        for cand in range(guess[a] - 2, guess[a] + 3):
            org = np.float32(np.float32(cand) * RES32)
            ix = np.rint(vals.astype(np.float64) / RES - 0.5).astype(np.int64) - cand
            if ix.min() < 0 or ix.max() >= DIMS[a]:
                continue
            rebuilt = (org + (ix.astype(np.float32) + np.float32(0.5)) * RES32).astype(np.float32)
            if np.array_equal(rebuilt, vals.astype(np.float32)):
                hits.append(cand)
        if len(hits) != 1:
            raise AssertionError(f"axis {a}: origin candidates {hits} (guess {guess[a]})")
        out.append(hits[0])
    return tuple(out)


def line_of_sight(st: np.ndarray, ov, a, b) -> bool:
    org = [np.float32(np.float32(ov[i]) * RES32) for i in range(3)]

    def g(p):
        return [int(math.floor(float((np.float32(p[i]) - org[i]) / RES32))) for i in range(3)]

    def occ(x, y, z):
        if x < 0 or y < 0 or z < 0 or x >= DIMS[0] or y >= DIMS[1] or z >= DIMS[2]:
            return False
        return st[z, y, x] == 2

    x0, y0, z0 = g(a)
    x1, y1, z1 = g(b)
    dx, dy, dz = abs(x1 - x0), abs(y1 - y0), abs(z1 - z0)
    if dx == 0 and dy == 0 and dz == 0:
        return True
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    sz = 1 if z0 < z1 else -1
    x, y, z = x0, y0, z0
    if dx >= dy and dx >= dz:
        ey, ez = 2 * dy - dx, 2 * dz - dx
        for _ in range(dx):
            if occ(x, y, z):
                return False
            if ey > 0:
                y += sy
                ey -= 2 * dx
            if ez > 0:
                z += sz
                ez -= 2 * dx
            ey += 2 * dy
            ez += 2 * dz
            x += sx
    elif dy >= dx and dy >= dz:
        ex, ez = 2 * dx - dy, 2 * dz - dy
        for _ in range(dy):
            if occ(x, y, z):
                return False
            if ex > 0:
                x += sx
                ex -= 2 * dy
            if ez > 0:
                z += sz
                ez -= 2 * dy
            ex += 2 * dx
            ez += 2 * dz
            y += sy
    else:
        ex, ey = 2 * dx - dz, 2 * dy - dz
        for _ in range(dz):
            if occ(x, y, z):
                return False
            if ex > 0:
                x += sx
                ex -= 2 * dz
            if ey > 0:
                y += sy
                ey -= 2 * dz
            ex += 2 * dx
            ey += 2 * dy
            z += sz
    return not occ(x1, y1, z1)


def rebuild_graph(run: Run, ln_hi: int):
    nodes, edges, grids = [], [], []
    for p in run.a.plans:
        if p.line > ln_hi:
            break
        z = p.pos[2]
        if not (BAND[0] <= z <= BAND[1]):
            continue
        if any(math.dist(p.pos, n["pos"]) <= NODE_SPACING for n in nodes):
            continue
        if p.line not in run.plan_target:
            continue
        k, clean = run.cycle_grid_after(p.line)
        ts, ov, st = run.grid(k)
        gi = [int(math.floor(float((np.float32(p.pos[i]) - np.float32(np.float32(ov[i]) * RES32)) / RES32))) for i in range(3)]
        if not (0 <= gi[0] < DIMS[0] and 0 <= gi[1] < DIMS[1] and 0 <= gi[2] < DIMS[2]) or st[gi[2], gi[1], gi[0]] != 1:
            continue
        nid = len(nodes)
        for n in nodes:
            if math.dist(p.pos, n["pos"]) <= EDGE_MAX and line_of_sight(st, ov, p.pos, n["pos"]):
                edges.append([n["id"], nid])
        nodes.append({"id": nid, "pos": list(p.pos), "line": p.line, "t_rel": run.rel(p.t), "grid": f"ins{nid}"})
        grids.append((f"ins{nid}", k, clean))
    return nodes, edges, grids


def grid_entry(run: Run, label: str, k: int, roi=None, base=None, clean=None, note=None):
    ts, ov, st = run.grid(k)
    if roi is None:
        lo = list(ov)
        hi = [ov[a] + DIMS[a] - 1 for a in range(3)]
    else:
        lo, hi = [int(v) for v in roi[0]], [int(v) for v in roi[1]]
    roi_states = roi_view(st, ov, lo, hi)
    e = {"label": label, "bag_index": k, "t_rel": run.rel(ts), "origin_voxel": list(ov), "roi_lo": lo, "roi_hi": hi}
    if clean is not None:
        e["post_cycle_clean"] = bool(clean)
    if note:
        e["note"] = note
    if base is None:
        e["rle"] = rle_array(roi_states, "UFO")
    else:
        base_states = base
        codes = np.where(roi_states == base_states, 3, roi_states)
        e["base"] = True
        e["rle"] = rle_array(codes, "UFO.")
    e["fnv1a64"] = grid_checksum(ov, lo, hi, roi_states)
    return e, roi_states


def roi_view(st: np.ndarray, ov, lo, hi) -> np.ndarray:
    shape = (hi[2] - lo[2] + 1, hi[1] - lo[1] + 1, hi[0] - lo[0] + 1)
    out = np.zeros(shape, dtype=np.uint8)
    wlo = [max(lo[a], ov[a]) for a in range(3)]
    whi = [min(hi[a], ov[a] + DIMS[a] - 1) for a in range(3)]
    if all(wlo[a] <= whi[a] for a in range(3)):
        out[wlo[2] - lo[2]:whi[2] - lo[2] + 1, wlo[1] - lo[1]:whi[1] - lo[1] + 1, wlo[0] - lo[0]:whi[0] - lo[0] + 1] = \
            st[wlo[2] - ov[2]:whi[2] - ov[2] + 1, wlo[1] - ov[1]:whi[1] - ov[1] + 1, wlo[0] - ov[0]:whi[0] - ov[0] + 1]
    return out


def map_cell(p):
    return [int(math.floor(p[i] / RES)) for i in range(3)]


def base_fixture(run: Run, name: str, brief: str):
    return {"schema": SCHEMA, "name": name, "run": run.rid, "brief": brief, "resolution": RES, "window_dims": list(DIMS),
            "world_offset": run.offset, "t0": run.t0, "liftoff_rel": run.rel(run.lift), "grids": [], "cycles": [], "graph": None,
            "clusters": [], "events": [], "markers": [], "odom": [], "facts": {}}


def pilot_block(start, target, occ_cells):
    c = safety.first_blocking_cell(tuple(start), tuple(target), RES, occ_cells, r_cells=2, k_cells=2.0)
    return None if c is None else [int(v) for v in c]


def occ_set(st, ov):
    z, y, x = np.nonzero(st == 2)
    return set(zip((x + ov[0]).tolist(), (y + ov[1]).tolist(), (z + ov[2]).tolist()))


def plan_at(run: Run, line):
    return next(p for p in run.a.plans if p.line == line)


def finish(fx, path):
    fx["fnv1a64"] = fixture_checksum(fx)
    with open(path, "w") as fh:
        json.dump(fx, fh, separators=(",", ":"))
        fh.write("\n")
    print(f"wrote {os.path.basename(path)} ({os.path.getsize(path) / 1024:.0f} KiB, {len(fx['grids'])} grids, {len(fx['cycles'])} cycles)")


def graph_fixture_part(run: Run, fx, ln_hi):
    nodes, edges, grids = rebuild_graph(run, ln_hi)
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND), "nodes": nodes, "edges": edges}
    for label, k, clean in grids:
        e, _ = grid_entry(run, label, k, clean=clean, note="node insertion cycle's post-insert grid")
        fx["grids"].append(e)
    return nodes, edges


def build_r1_graph(run):
    fx = base_fixture(run, "r1_graph", "Run 1 graph: the 5 graph nodes rebuilt from the Plan poses with their insertion-cycle grids (full windows) and Bresenham edges; n0-n2 is the EAST-jamb-grazing edge behind the 181-long path-blocked train.")
    graph_fixture_part(run, fx, 10 ** 9)
    finish(fx, os.path.join(HERE, "r1_graph.json"))


def build_r1_r003(run):
    fx = base_fixture(run, "r1_r003", "Run 1 R003 re-route (L1261 recenter, L1262 re-route to cluster 272 via node N=(8.72,-2.66,1.29), L1263 first emission of N): the pre-recenter grid and the post grid #320, the GLOBAL cycles from before the arm (t+85) to the end (the t+106.5 blip and the t+120-300 hub-park gain trace), the route events and the pilot's first blocks.")
    first_n = next(p for p in run.a.plans if p.line >= 1263 and p.mode == "Global")
    k_post, clean = run.cycle_grid_after(first_n.line)
    k_pre = run.cycle_grid_before(first_n.line)
    pre, _ = grid_entry(run, "pre", k_pre, note="last grid before the L1263 cycle (old window)")
    post, _ = grid_entry(run, "post", k_post, clean=clean, note="first grid after the L1263 cycle (new window, recenter fill + cloud)")
    fx["grids"] += [pre, post]
    lo = next(p.line for p in run.a.plans if p.t - run.t0 >= 85.0)
    fx["cycles"] = run.cycles(lo, 10 ** 9)
    fx["events"] = [e for e in run.events(lo, 10 ** 9) if e["kind"] != "accepted"]
    fx["clusters"] = [{"id": e["cluster"], "approach": e["approach"], "source": f"line {e['line']} ({e['kind']})"} for e in fx["events"] if e["kind"] in ("l2g", "reroute")]
    fx["markers"] = [dict(run.markers_at(run.grid_ts[k]) or {}, grid=lab) for lab, k in (("pre", k_pre), ("post", k_post))]
    ts, ov, st = run.grid(k_post)
    occ = occ_set(st, ov)
    pos, n_pos = list(first_n.pos), list(first_n.target)
    fx["facts"] = {"first_n_line": first_n.line, "drone_pos": pos, "node_n": n_pos, "grid": "post",
                   "bresenham_leg_clear": line_of_sight(st, ov, pos, n_pos),
                   "pilot_leg_first_block_r2k2": pilot_block(pos, n_pos, occ),
                   "jamb_cell": [36, -11, 6], "jamb_cell_occupied": (36, -11, 6) in occ}
    finish(fx, os.path.join(HERE, "r1_r003.json"))


def build_r2_n0_track(run):
    fx = base_fixture(run, "r2_n0_track", "Run 2 n0 isolation: the Plan track from liftoff (t+39) to t+130 (covers the HUB gain trace t+86.8-96.4 after the t+77.6 arm), the 5 graph nodes with their insertion grids (full windows; the last one at t+108.5 carries part_v_n as mapped) and Bresenham edges: n0 (HUB) has no edge to n1-n4 (WEST).")
    graph_fixture_part(run, fx, 10 ** 9)
    lo = next(p.line for p in run.a.plans if p.t >= run.lift)
    hi = max(p.line for p in run.a.plans if p.t - run.t0 <= 130.0)
    fx["cycles"] = run.cycles(lo, hi)
    fx["events"] = [e for e in run.events(lo, hi) if e["kind"] != "accepted"]
    fx["clusters"] = [{"id": e["cluster"], "approach": e["approach"], "source": f"line {e['line']} ({e['kind']})"} for e in fx["events"] if e["kind"] in ("l2g", "reroute")]
    finish(fx, os.path.join(HERE, "r2_n0_track.json"))


def build_r2_flips(run):
    fx = base_fixture(run, "r2_flips", "Run 2 recenter flips: flip A (L3962 recenter / L3963 re-route to 326) with its PRE/POST windows, the n2-pop epoch L4014-4020 (new head n4 invalidated on obstacle_8, K4), flip A' (L4097/4098 re-route to 286) PRE/POST; flip B (L6501/6502 re-route to 286) PRE/POST and the K1 reversal-brake invalidation at L6515 with odom at 20 Hz (position, velocity, yaw).")
    specs = [("A", 3963), ("A2", 4098), ("B", 6502)]
    for tag, reroute_line in specs:
        cyc = next(p for p in run.a.plans if p.line > reroute_line)
        k_pre = run.cycle_grid_before(cyc.line)
        k_post, clean = run.cycle_grid_after(cyc.line)
        e1, _ = grid_entry(run, f"{tag}_pre", k_pre, note=f"last grid before the flip cycle (Plan L{cyc.line})")
        e2, _ = grid_entry(run, f"{tag}_post", k_post, clean=clean, note=f"first grid after the flip cycle (Plan L{cyc.line})")
        fx["grids"] += [e1, e2]
        fx["markers"] += [dict(run.markers_at(run.grid_ts[k_pre]) or {}, grid=e1["label"]), dict(run.markers_at(run.grid_ts[k_post]) or {}, grid=e2["label"])]
    pop = next(p for p in run.a.plans if p.line >= 4015)
    k_pop, clean = run.cycle_grid_after(pop.line)
    e, _ = grid_entry(run, "A_pop", k_pop, clean=clean, note=f"grid after the Plan L{pop.line} cycle (first emission of n4 after the n2 pop)")
    fx["grids"].append(e)
    fx["markers"].append(dict(run.markers_at(run.grid_ts[k_pop]) or {}, grid="A_pop"))
    fx["cycles"] = run.cycles(3940, 4110) + run.cycles(6480, 6530)
    fx["events"] = [x for x in run.events(3940, 4110) + run.events(6480, 6530) if x["kind"] != "accepted"]
    fx["clusters"] = [{"id": x["cluster"], "approach": x["approach"], "source": f"line {x['line']} ({x['kind']})"} for x in fx["events"] if x["kind"] in ("l2g", "reroute")]
    tb0 = run.t0 + next(p.t for p in run.a.plans if p.line >= 6480) - run.t0
    tb1 = run.t0 + next(p.t for p in run.a.plans if p.line >= 6530) - run.t0
    fx["odom"] = run.odom_between(tb0, tb1)
    facts = {}
    for tag, reroute_line in specs:
        prev_route = [x for x in run.events(1, reroute_line - 1) if x["kind"] in ("l2g", "reroute")][-1]
        g_pre = next(x for x in fx["grids"] if x["label"] == f"{tag}_pre")
        strip = run.global_path_at(run.grid_ts[g_pre["bag_index"]]) or []
        old_plans = [p for p in run.a.plans if prev_route["line"] < p.line < reroute_line and p.mode == "Global"]
        anchor = strip[-1] if len(strip) >= 2 else list(old_plans[-1].target)
        goal = prev_route["approach"]
        f = {"old_cluster": prev_route["cluster"], "old_selected_line": prev_route["line"], "pre_strip": strip,
             "old_last_emission": list(old_plans[-1].target), "final_hop": [anchor, goal]}
        for side in ("pre", "post"):
            g = next(x for x in fx["grids"] if x["label"] == f"{tag}_{side}")
            ts, ov, st = run.grid(g["bag_index"])
            f[f"final_hop_block_{side}"] = pilot_block(anchor, goal, occ_set(st, ov))
        facts[tag] = f
    fx["facts"] = facts
    finish(fx, os.path.join(HERE, "r2_flips.json"))


def build_r2_retired(run):
    fx = base_fixture(run, "r2_retired", "Run 2 retirements: the 8 'cluster retired: shell-blocked' lines (clusters 276, 295, 300, 302, 316, 323, 324, 40) with the planner window of each retirement cycle (full) and the frontier markers of that frame.")
    ev = [e for e in run.events(1, 10 ** 9) if e["kind"] == "retired"]
    seen = {}
    for e in ev:
        cyc = next(p for p in run.a.plans if p.line > e["line"])
        k, clean = run.cycle_grid_after(cyc.line)
        if k not in seen:
            g, _ = grid_entry(run, f"ret_L{cyc.line}", k, clean=clean, note=f"grid after the retirement cycle (Plan L{cyc.line})")
            fx["grids"].append(g)
            fx["markers"].append(dict(run.markers_at(run.grid_ts[k]) or {}, grid=g["label"]))
            seen[k] = g["label"]
        e["grid"] = seen[k]
        fx["clusters"].append({"id": e["cluster"], "approach": e["approach"], "source": f"line {e['line']} (retired {e['reason']})", "grid": seen[k]})
    fx["events"] = ev
    finish(fx, os.path.join(HERE, "r2_retired.json"))


def build_r2_hub_west_seq(run):
    lo = [map_cell((-8.0, -13.4, 0.6))[a] for a in range(3)]
    hi = [map_cell((1.6 - 1e-6, 6.0 - 1e-6, 3.8 - 1e-6))[a] for a in range(3)]
    fx = base_fixture(run, "r2_hub_west_seq", "Run 2 HUB<->WEST doorway: EVERY published planner grid from liftoff (t+39) to t+300, restricted to the ROI map x [-8.0, 1.6), y [-13.4, 6.0), z [0.6, 3.8) (world voxels roi_lo..roi_hi), delta-encoded against the previous grid; each grid keeps its own window origin (ROI cells outside it read UNKNOWN). The S3-1 edge-hysteresis proof runs on this sequence (STAGE-3 RULING S1). EVIDENCE: the bag holds cell states only, never C-OPT-A evidence, so every evidence-keyed proof on this sequence must state its loader EvidencePolicy -- None (no cell ever evidenced: vacuous), AllSolid (every published OCCUPIED at EVIDENCE_SOLID: the CONSERVATIVE mode a proof must hold in) or ConsecutiveOcc(n) (OCCUPIED on n bag-consecutive grids: a proxy).")
    k0 = run.grid_index_before(run.lift)
    k1 = run.grid_index_before(run.t0 + 300.0 + 1e-6)
    prev = None
    for k in range(max(k0, 0), k1 + 1):
        e, states = grid_entry(run, f"s{k}", k, roi=(lo, hi), base=prev)
        fx["grids"].append(e)
        prev = states
    fx["facts"] = {"roi_map_m": {"x": [-8.0, 1.6], "y": [-13.4, 6.0], "z": [0.6, 3.8]},
                   "crumb_link_rf_flicker": {"a": [-2.7, 3.89, 2.37], "b": [-5.21, -0.9, 2.66], "window_rel": [180.0, 300.0],
                                             "jamb_end_cell": [-14, 12, 10]}}
    finish(fx, os.path.join(HERE, "r2_hub_west_seq.json"))


def build_r1_hub_east_seq(run):
    lo = [map_cell((-4.0, -8.0, 0.2))[a] for a in range(3)]
    hi = [map_cell((22.0 - 1e-6, 7.0 - 1e-6, 4.4 - 1e-6))[a] for a in range(3)]
    fx = base_fixture(run, "r1_hub_east_seq", "Run 1 HUB<->EAST doorway (S3-1's run-1 pin): the Plan track from liftoff (t+44.7) to the settled end (t+301) -- every published cycle with its /aether/target receive time -- and EVERY published planner grid over the same span, restricted to the ROI map x [-4.0, 22.0), y [-8.0, 7.0), z [0.2, 4.4) (world voxels roi_lo..roi_hi), delta-encoded against the previous grid; each grid keeps its own window origin (ROI cells outside it read UNKNOWN). The parent's only HUB<->EAST edge n0-n2 (r1_graph) grazes the part_v_s south jamb. EVIDENCE: states only (see r2_hub_west_seq).")
    first = next(p.line for p in run.a.plans if p.t >= run.lift)
    fx["cycles"] = run.cycles(first, 10 ** 9, with_odom=False)
    k0 = run.grid_index_before(run.lift)
    prev = None
    for k in range(max(k0, 0), len(run.grid_ts)):
        e, states = grid_entry(run, f"s{k}", k, roi=(lo, hi), base=prev)
        fx["grids"].append(e)
        prev = states
    fx["facts"] = {"roi_map_m": {"x": [-4.0, 22.0], "y": [-8.0, 7.0], "z": [0.2, 4.4]}}
    finish(fx, os.path.join(HERE, "r1_hub_east_seq.json"))


def build_h1b_r1_gmin_tail(run):
    lo, hi = 1820, 2499
    fallback = [i + 1 for i in range(lo - 6, lo - 1) if FALLBACK_RE.search(run.lines[i])]
    assert fallback, "the tail starts on the GLOBAL -> LOCAL Unroutable fallback"
    fx = base_fixture(run, "h1b_r1_gmin_tail", f"H1b run 1 ({run.rid}) Unroutable-LOCAL tail, launch.log L{lo}-L{hi} (the H1b read's 'run-1 tail L1824-L2499' plus its first cycle, L{lo}, the Plan line right after the L{fallback[-1]} 'GLOBAL re-route unroutable ... falling back to LOCAL'): every cycle LOCAL at a gain below G_min (50), the streak climbing from 0 under 'routing unroutable ... staying LOCAL', and R5C6 as flown (20c1dc0) COMMITTING to every cycle's F4 winner ('committed=0.00') and releasing it on the very next cycle ('gain collapsed', or 'arrived' within 1.0 m). No grids (the commitment rule is keyed on gain; every logged winner was F4-feasible on the flight grid).")
    fx["cycles"] = run.cycles(lo, hi)
    fx["events"] = [e for e in run.events(lo, hi) if e["kind"] != "accepted"]
    releases, stays = [], []
    for i in range(lo - 1, min(hi, len(run.lines))):
        m = RELEASE_AGE_RE.search(run.lines[i])
        if m:
            releases.append({"line": i + 1, "reason": m.group(1), "target": [float(m.group(k)) for k in (2, 3, 4)],
                             "age_s": float(m.group(5)), "dist_m": float(m.group(6))})
        m = STAY_LOCAL_RE.search(run.lines[i])
        if m:
            stays.append([i + 1, int(m.group(1))])
    fx["facts"] = {"g_min": 50, "hysteresis_k": 3, "line_range": [lo, hi], "fallback_line": fallback[-1],
                   "releases": releases, "staying_local": stays}
    finish(fx, os.path.join(HERE, "h1b_r1_gmin_tail.json"))


GM_INVAL_RE = re.compile(r"held target invalidated: ENU=\(" + N + "," + N + "," + N + r"\) blocking OCCUPIED cell=\((-?\d+), (-?\d+), (-?\d+)\)(.*?)\. Hover")
GM_REFPUB_RE = re.compile(r"target refusal published: ENU=\(" + N + "," + N + "," + N + r"\) cause=(\S+) class=(\S+)")
GM_BANNED_RE = re.compile(r"\[AETHER\] GLOBAL emission banned: ENU=\(" + N + ", " + N + ", " + N + r"\)")
GM_HOLD_RE = re.compile(r"\[AETHER\] GLOBAL: holding node (\d+) at \(" + N + ", " + N + ", " + N + r"\)")
GM_RELEASED_RE = re.compile(r"\[AETHER\] GLOBAL: hold on node (\d+) released after (\d+) cycles")
GM_PATHBLOCK_RE = re.compile(r"path blocked: start ENU=\(" + N + "," + N + "," + N + r"\) -> target ENU=\(" + N + "," + N + "," + N + r"\) first OCCUPIED cell=\((-?\d+), (-?\d+), (-?\d+)\)")


def gm_events(run: Run, lo: int, hi: int):
    ev = []
    for i in range(lo - 1, min(hi, len(run.lines))):
        ln, t = run.lines[i], run.rel(run.stamps[i])
        m = GM_INVAL_RE.search(ln)
        if m:
            ev.append({"line": i + 1, "t_rel": t, "kind": "invalidated", "enu": [float(m.group(k)) for k in (1, 2, 3)],
                       "cell": [int(m.group(k)) for k in (4, 5, 6)], "braking": m.group(7).strip() or None})
            continue
        m = GM_REFPUB_RE.search(ln)
        if m:
            ev.append({"line": i + 1, "t_rel": t, "kind": "refusal", "enu": [float(m.group(k)) for k in (1, 2, 3)],
                       "cause": m.group(4), "class": m.group(5)})
            continue
        m = GM_PATHBLOCK_RE.search(ln)
        if m:
            ev.append({"line": i + 1, "t_rel": t, "kind": "path_blocked", "start": [float(m.group(k)) for k in (1, 2, 3)],
                       "target": [float(m.group(k)) for k in (4, 5, 6)], "cell": [int(m.group(k)) for k in (7, 8, 9)]})
            continue
        m = GM_BANNED_RE.search(ln)
        if m:
            ev.append({"line": i + 1, "t_rel": t, "kind": "banned", "enu": [float(m.group(k)) for k in (1, 2, 3)]})
            continue
        m = GM_HOLD_RE.search(ln)
        if m:
            ev.append({"line": i + 1, "t_rel": t, "kind": "hold", "node": int(m.group(1)), "at": [float(m.group(k)) for k in (2, 3, 4)]})
            continue
        m = GM_RELEASED_RE.search(ln)
        if m:
            ev.append({"line": i + 1, "t_rel": t, "kind": "hold_released", "node": int(m.group(1)), "cycles": int(m.group(2))})
    return ev


def pilot_block_r(start, target, occ_cells, r):
    c = safety.first_blocking_cell(tuple(start), tuple(target), RES, occ_cells, r_cells=r, k_cells=2.0)
    return None if c is None else [int(v) for v in c]


def gm_roi(lo_m, hi_m):
    return ([map_cell(lo_m)[a] for a in range(3)], [map_cell(tuple(v - 1e-6 for v in hi_m))[a] for a in range(3)])


def gm_grids(run: Run, fx, roi, labelled):
    prev, occs = None, {}
    for label, k in labelled:
        e, states = grid_entry(run, label, k, roi=roi, base=prev)
        fx["grids"].append(e)
        prev = states
        ts, ov, st = run.grid(k)
        occs[label] = occ_set(st, ov)
    return occs


def gm_leg_facts(occ, a, b):
    return {"a": list(a), "b": list(b), "r2": pilot_block_r(a, b, occ, 2), "r3": pilot_block_r(a, b, occ, 3)}


def build_h1b_r1_node2_leg(run):
    lo, hi = 1690, 1775
    n7, n2, n5 = (-4.88, 12.20, 1.78), (5.91, 5.01, 2.21), (0.05, 8.61, 2.57)
    roi = gm_roi((-6.6, 3.8, 0.6), (7.6, 14.6, 3.8))
    fx = base_fixture(run, "h1b_r1_node2_leg", f"H1b run 1 ({run.rid}) node-2 leg, launch.log L{lo}-L{hi}: the S3-2 pop of node 7 at Plan L1698 hands the pilot node 2 (the NORTH doorway node) over a leg R2-clear / R3-blocked at part_h_e's jamb end (20,25,7) from the planner's pose; still R2-clear / R3-blocked from the three planner poses t+130.2-131.3 (L1758/L1761/L1764); the pilot's 20 Hz re-vet invalidates it at L1769 from (2.68,7.10) and S3-3 bans node 2 (L1771). ROI grids (map x [-6.6, 7.6), y [3.8, 14.6), z [0.6, 3.8)) of the L1698 pop cycle and the three pose cycles; node 2 lies 0.11 m beyond the L1698 window's east edge (it is transparent there, as in the pilot's published-window view).")
    pop, poses = 1698, (1758, 1761, 1764)
    labelled = [("pop_L1698", run.cycle_grid_after(pop)[0])] + [(f"pose_L{ln}", run.cycle_grid_after(ln)[0]) for ln in poses]
    occs = gm_grids(run, fx, roi, labelled)
    fx["cycles"] = run.cycles(lo, hi)
    fx["events"] = gm_events(run, lo, hi)
    legs = {}
    p = plan_at(run, pop)
    legs["pop_L1698"] = {"drone_n2": gm_leg_facts(occs["pop_L1698"], p.pos, n2), "n7_n2": gm_leg_facts(occs["pop_L1698"], n7, n2),
                         "drone_n7": gm_leg_facts(occs["pop_L1698"], p.pos, n7)}
    for ln in poses:
        q = plan_at(run, ln)
        legs[f"pose_L{ln}"] = {"drone_n2": gm_leg_facts(occs[f"pose_L{ln}"], q.pos, n2)}
    fx["facts"] = {"nodes": {"n7": list(n7), "n2": list(n2), "n5": list(n5)}, "node_ids": {"n7": 7, "n2": 2, "n5": 5},
                   "pop_line": pop, "pose_lines": list(poses), "invalidation_line": 1769, "ban_line": 1771,
                   "jamb_end_cell_r3": [20, 25, 7], "legs": legs, "roi_map_m": {"x": [-6.6, 7.6], "y": [3.8, 14.6], "z": [0.6, 3.8]}}
    finish(fx, os.path.join(HERE, "h1b_r1_node2_leg.json"))


def build_h1b_r2_goal_leg(run):
    lo, hi = 2640, 2680
    n18, goal, approach = (-9.70, -6.90, 2.18), (-4.90, -14.70, 1.70), (-5.10, -14.70, 1.70)
    roi = gm_roi((-12.4, -16.4, 0.6), (-3.0, -4.6, 3.8))
    fx = base_fixture(run, "h1b_r2_goal_leg", f"H1b run 2 ({run.rid}) post-pop goal leg, launch.log L{lo}-L{hi}: S3-2 holds node 18 (L2660: its leg to cluster 590's goal refused at R from (-9.48,-7.71)), then pops it at L2665 from (-9.65,-7.04) over a goal leg R2-clear / R3-blocked at obstacle_8 (-40,-42,7); the pilot invalidates the goal at L2668 (cell (-40,-42,8), the drone overshooting north) and S3-3 bans it (L2671). ROI grids (map x [-12.4, -3.0), y [-16.4, -4.6), z [0.6, 3.8)) of the hold cycle L2661 and the pop cycle L2666.")
    hold, pop = 2661, 2666
    labelled = [(f"hold_L{hold}", run.cycle_grid_after(hold)[0]), (f"pop_L{pop}", run.cycle_grid_after(pop)[0])]
    occs = gm_grids(run, fx, roi, labelled)
    fx["cycles"] = run.cycles(lo, hi)
    fx["events"] = gm_events(run, lo, hi)
    ph, pp = plan_at(run, hold), plan_at(run, pop)
    legs = {f"hold_L{hold}": {"drone_goal": gm_leg_facts(occs[f"hold_L{hold}"], ph.pos, goal), "n18_goal": gm_leg_facts(occs[f"hold_L{hold}"], n18, goal)},
            f"pop_L{pop}": {"drone_goal": gm_leg_facts(occs[f"pop_L{pop}"], pp.pos, goal), "n18_goal": gm_leg_facts(occs[f"pop_L{pop}"], n18, goal),
                            "drone_n18": gm_leg_facts(occs[f"pop_L{pop}"], pp.pos, n18)}}
    fx["facts"] = {"n18": list(n18), "node_id": 18, "goal": list(goal), "cluster": 590, "approach": list(approach), "hold_line": hold, "pop_line": pop,
                   "invalidation_line": 2668, "ban_line": 2671, "obstacle_8_cell_r3": [-40, -42, 7], "legs": legs,
                   "roi_map_m": {"x": [-12.4, -3.0], "y": [-16.4, -4.6], "z": [0.6, 3.8]}}
    finish(fx, os.path.join(HERE, "h1b_r2_goal_leg.json"))


def build_h1b_r2_obstacle18_train(run):
    lo, hi = 720, 830
    roi = gm_roi((-3.0, -17.6, 0.6), (10.6, -5.4, 4.0))
    fx = base_fixture(run, "h1b_r2_obstacle18_train", f"H1b run 2 ({run.rid}) t+30-36 obstacle_18 train, launch.log L{lo}-L{hi}: nine consecutive LOCAL F4 winners committed and refused by the pilot (L736-L808), five R2-clear / R3-blocked from the planner's own pose. ROI grids (map x [-3.0, 10.6), y [-17.6, -5.4), z [0.6, 4.0)) of each refused winner's cycle.")
    train = [736, 750, 756, 760, 766, 769, 775, 803, 808]
    labelled = [(f"L{ln}", run.cycle_grid_after(ln)[0]) for ln in train]
    occs = gm_grids(run, fx, roi, labelled)
    fx["cycles"] = run.cycles(lo, hi)
    fx["events"] = gm_events(run, lo, hi)
    targets = []
    for p in run.a.plans:
        if lo <= p.line <= hi and p.mode == "Local" and not any(t["target"] == list(p.target) for t in targets):
            targets.append({"target": list(p.target), "gain": p.gain, "first_line": p.line})
    rows = []
    for ln in train:
        p = plan_at(run, ln)
        occ = occs[f"L{ln}"]
        ref = next(e for e in fx["events"] if e["kind"] == "refusal" and e["line"] > ln and all(abs(e["enu"][k] - p.target[k]) < 0.006 for k in range(3)))
        rows.append({"line": ln, "grid": f"L{ln}", "pos": list(p.pos), "winner": list(p.target), "gain": p.gain,
                     "refusal": {"line": ref["line"], "cause": ref["cause"], "class": ref["class"]},
                     "legs": [{"target": t["target"], "r2": pilot_block_r(p.pos, t["target"], occ, 2), "r3": pilot_block_r(p.pos, t["target"], occ, 3)} for t in targets]})
    fx["facts"] = {"train": rows, "targets": targets, "g_min": 50, "ring_radius_m": 1.0, "ring_ttl_s": 10.0,
                   "r3_blocked_winner_lines": [r["line"] for r in rows if r["legs"][[t["target"] for t in targets].index(r["winner"])]["r3"] is not None],
                   "roi_map_m": {"x": [-3.0, 10.6], "y": [-17.6, -5.4], "z": [0.6, 4.0]}}
    finish(fx, os.path.join(HERE, "h1b_r2_obstacle18_train.json"))


RS_SEL_RE = re.compile(r"\[AETHER\] (?:LOCAL \S+ GLOBAL: streak \d+ \S+ \d+, routing to|GLOBAL: route invalidated \S+ re-routed to) cluster (\d+) "
                       r"\((\d+) hops, approach \(" + N + ", " + N + ", " + N + r"\)\)")
RS_CRUMB_RE = re.compile(r"\[AETHER\] graph crumb minted: node (\d+) at \(" + N + ", " + N + ", " + N + r"\) joined to node (\d+)")
RS_BAN_RE = re.compile(r"\[AETHER\] GLOBAL emission (banned|suppressed 10 s): ENU=\(" + N + ", " + N + ", " + N + r"\)")
RS_EXAMINED = 8


def rs_graph_nodes(run: Run, hi: int | None = None):
    plans = {p.line: p for p in run.a.plans}
    nodes, nid = [], 0
    for i, ln in enumerate(run.lines if hi is None else run.lines[:hi - 1]):
        m = RS_CRUMB_RE.search(ln)
        if m:
            assert int(m.group(1)) == nid, (run.rid, i + 1, int(m.group(1)), nid)
            nodes.append({"id": nid, "pos": [float(m.group(k)) for k in (2, 3, 4)], "line": i + 1,
                          "t_rel": run.rel(run.stamps[i]), "grid": "log:crumb", "joined": int(m.group(5))})
            nid += 1
            continue
        p = plans.get(i + 1)
        if p is None or not (BAND[0] <= p.pos[2] <= BAND[1]):
            continue
        if all(math.dist(p.pos, n["pos"]) > NODE_SPACING for n in nodes):
            nodes.append({"id": nid, "pos": list(p.pos), "line": i + 1, "t_rel": run.rel(p.t), "grid": "log:5m", "joined": None})
            nid += 1
    return nodes


def rs_bans_at(run: Run, line: int):
    t = run.stamps[line - 1]
    out = []
    for i in range(line - 1):
        m = RS_BAN_RE.search(run.lines[i])
        if not m:
            continue
        final = m.group(1) == "banned"
        if final or t < run.stamps[i] + 10.0:
            out.append({"enu": [float(m.group(k)) for k in (2, 3, 4)], "final": final, "line": i + 1, "t_rel": run.rel(run.stamps[i])})
    return out


def rs_cut(run: Run, sel: int, nodes):
    m = RS_SEL_RE.search(run.lines[sel - 1])
    assert m, (run.rid, sel)
    cluster, hops = int(m.group(1)), int(m.group(2))
    goal = [float(m.group(k)) for k in (3, 4, 5)]
    p = next(q for q in run.a.plans if q.line > sel)
    tg = run.plan_target[p.line]
    k, clean = run.cycle_grid_after(p.line)
    present = [n for n in nodes if n["line"] < sel]
    assert not any(sel < n["line"] <= p.line for n in nodes), "no node mints in the cut's own cycle"
    best = None
    for ts, om in ((t, run.odom_near(t)[1]) for t in [tg[0] - 0.6 + 0.02 * j for j in range(31)]):
        q = om.pose.pose.position
        d = math.dist((q.x, q.y, q.z), p.pos)
        if best is None or d < best[0]:
            best = (d, ts, quat_yaw(om.pose.pose.orientation))
    pts = run.global_path_at(tg[0] + 0.02) or []
    if not pts:
        pts = [list(p.target)]
    route = []
    for q in pts:
        hit = [n for n in present if all(abs(n["pos"][a] - q[a]) < 0.006 for a in range(3))]
        assert len(hit) == 1, (sel, q, hit)
        route.append(hit[0]["id"])
    assert len(route) == hops, (sel, route, hops)
    assert all(abs(p.target[a] - present[route[0]]["pos"][a]) < 0.006 for a in range(3)), "the emission is the route's start"
    bans = rs_bans_at(run, sel)
    banned = [n["id"] for n in present if any(all(abs(n["pos"][a] - b["enu"][a]) < 0.006 for a in range(3)) for b in bans)]
    eligible = sorted((n for n in present if n["id"] not in banned), key=lambda n: (math.dist(p.pos, n["pos"]), n["id"]))
    examined = [n["id"] for n in eligible[:RS_EXAMINED]]
    return {"sel_line": sel, "plan_line": p.line, "kind": "l2g" if "routing to" in run.lines[sel - 1] else "reroute",
            "cluster": cluster, "hops": hops, "goal": goal, "drone": list(p.pos), "emitted": list(p.target),
            "yaw": round(best[2], 4), "yaw_odom_t_rel": run.rel(best[1]), "yaw_match_m": round(best[0], 4),
            "route": route, "route_edges": [[a, b] for a, b in zip(route, route[1:])], "bans": bans, "banned_nodes": banned,
            "examined": examined, "grid_index": k, "post_cycle_clean": bool(clean)}


def rs_build(run: Run, name: str, cuts, brief: str):
    nodes = rs_graph_nodes(run)
    fx = base_fixture(run, name, brief)
    info = {f"L{sel}": rs_cut(run, sel, nodes) for sel in cuts}
    pts = []
    for c in info.values():
        pts.append(c["drone"])
        pts += [next(n["pos"] for n in nodes if n["id"] == i) for i in c["examined"]]
    lo = (min(q[0] for q in pts) - 0.8, min(q[1] for q in pts) - 0.8, 0.6)
    hi = (max(q[0] for q in pts) + 0.8, max(q[1] for q in pts) + 0.8, 3.8)
    roi = gm_roi(lo, hi)
    occs = gm_grids(run, fx, roi, [(label, c["grid_index"]) for label, c in info.items()])
    last = max(cuts)
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND),
                   "nodes": [{k: n[k] for k in ("id", "pos", "line", "t_rel", "grid")} for n in nodes if n["line"] < last],
                   "edges": [[n["joined"], n["id"]] for n in nodes if n["joined"] is not None and n["line"] < last]}
    lo_line, hi_line = min(cuts) - 4, max(c["plan_line"] for c in info.values()) + 2
    keep = set()
    for x in info.values():
        keep.add(x["plan_line"])
        keep.add(max(q.line for q in run.a.plans if q.line < x["sel_line"]))
    fx["cycles"] = [c for c in run.cycles(min(keep), max(keep)) if c["line"] in keep]
    fx["events"] = [e for e in gm_events(run, lo_line, hi_line) if any(abs(e["line"] - x["sel_line"]) <= 20 for x in info.values())]
    legs = {}
    for label, c in info.items():
        legs[label] = {f"drone_n{i}": gm_leg_facts(occs[label], c["drone"], next(n["pos"] for n in nodes if n["id"] == i)) for i in c["examined"]}
    fx["facts"] = {"cuts": info, "legs": legs, "examined_cap": RS_EXAMINED,
                   "roi_map_m": {"x": [round(lo[0], 2), round(hi[0], 2)], "y": [round(lo[1], 2), round(hi[1], 2)], "z": [lo[2], hi[2]]}}
    finish(fx, os.path.join(HERE, f"{name}.json"))


def build_h1b_r1_rstart(run):
    rs_build(run, "h1b_r1_rstart", [1515, 1590, 1778],
             f"H1b run 1 ({run.rid}) F3 re-routes with the route start behind the drone: L1515 (cluster 300, route [6, 5], start node 6 1.7 m behind, node 5 ahead), L1590 (cluster 108, route [5, 6, 2, 1], start node 5 3.0 m behind, node 2 reachable over the drone's own margin-clear leg) and L1778 (cluster 241, route [3, 13], start node 3 1.4 m behind). Per cut: the selection cycle's ROI grid, the vehicle yaw, the ranked route, the live bans (L1515: node 8 FINAL, node 7's 10 s ring), the examined nodes and the pilot's R2 / R3 walk of every drone leg to them; the graph nodes replayed from the log (crumbs exact, 5 m nodes by the 5 m rule on the Plan poses) with their crumb joins.")


def build_h1b_r2_rstart(run):
    rs_build(run, "h1b_r2_rstart", [1288, 1749],
             f"H1b run 2 ({run.rid}) F3 re-routes: L1749 (cluster 357, route [1, 0], start node 1 1.1 m behind, node 0 ahead) and the RESIDUAL L1288 (cluster 303, the one-node route [2]: its anchor 4.5 m behind the drone flying away at 2.1 m/s). Per cut: the selection cycle's ROI grid, the vehicle yaw, the ranked route, the examined nodes and the pilot's R2 / R3 walk of every drone leg to them; the graph nodes replayed from the log with their crumb joins.")


GB_STALE_RE = re.compile(r"\[AETHER\] GLOBAL emission banned \S+ re-routing: ENU=\(" + N + ", " + N + ", " + N
                         + r"\) \S+ the route is stale because banned node (\d+) cannot be passed through")
GB_BAN_BLOCKED_RE = re.compile(r"\[AETHER\] GLOBAL: cluster (\d+) ban-blocked at \(" + N + ", " + N + ", " + N + r"\)")
GB_RING_REROUTE_RE = re.compile(r"\[AETHER\] GLOBAL emission suppressed 10 s: ENU=\(" + N + ", " + N + ", " + N
                                + r"\) \S+ the pilot refused this (?:node (\d+)|goal) \(transient; never a ban\).* \S+ re-routing$")
GB_BACKSTOP_RE = re.compile(r"\[AETHER\] WARN: backstop \S+ cluster (\d+) re-selected (\d+)x without arrival")


def gb_route_at(run: Run, plan_line: int, present):
    tg = run.plan_target[plan_line]
    pts = run.global_path_at(tg[0] + 0.02)
    lone = not pts
    route = []
    for q in pts or [list(plan_at(run, plan_line).target)]:
        hit = [n for n in present if all(abs(n["pos"][a] - q[a]) < 0.006 for a in range(3))]
        if lone and not hit:
            return []
        assert len(hit) == 1, (plan_line, q, hit)
        route.append(hit[0]["id"])
    return route


def gb_selections(run: Run, hi: int):
    out = []
    for i in range(hi - 1):
        m = RS_SEL_RE.search(run.lines[i])
        if m:
            out.append((i + 1, int(m.group(1)), int(m.group(2)), [float(m.group(k)) for k in (3, 4, 5)],
                        "l2g" if "routing to" in run.lines[i] else "reroute"))
    return out


def gb_route_points_at(run: Run, plan_line: int, present):
    tg = run.plan_target[plan_line]
    pts = run.global_path_at(tg[0] + 0.02)
    if not pts:
        return []
    out = []
    for q in pts:
        hit = [n for n in present if all(abs(n["pos"][a] - q[a]) < 0.006 for a in range(3))]
        assert len(hit) <= 1, (plan_line, q, hit)
        out.append(hit[0]["id"] if hit else None)
    return out


def gb_route_edges(run: Run, nodes, hi: int):
    edges = set()
    for line, *_ in gb_selections(run, hi):
        p = next(q for q in run.a.plans if q.line > line)
        if p.mode != "Global" or p.line not in run.plan_target:
            continue
        route = gb_route_points_at(run, p.line, [n for n in nodes if n["line"] < line])
        edges.update(tuple(sorted(e)) for e in zip(route, route[1:]) if None not in e)
    return sorted(edges)


def gb_cut(run: Run, ban_line: int, sel: int, nodes):
    before = max(p.line for p in run.a.plans if p.line < ban_line)
    plan = min(p.line for p in run.a.plans if p.line > sel)
    present = [n for n in nodes if n["line"] < ban_line]
    route = gb_route_at(run, before, present)
    sel_line, cluster, hops, goal, kind = gb_selections(run, ban_line)[-1]
    stale = next(i + 1 for i in range(ban_line, sel) if GB_STALE_RE.search(run.lines[i]))
    banned = int(GB_STALE_RE.search(run.lines[stale - 1]).group(4))
    assert route[0] == banned, (ban_line, route, banned)
    blocked = []
    for i in range(stale, sel - 1):
        m = GB_BAN_BLOCKED_RE.search(run.lines[i])
        if m:
            blocked.append({"line": i + 1, "cluster": int(m.group(1)), "approach": [float(m.group(k)) for k in (2, 3, 4)]})
    m = RS_SEL_RE.search(run.lines[sel - 1])
    p = plan_at(run, plan)
    k, clean = run.cycle_grid_after(plan)
    assert not any(ban_line < n["line"] <= plan for n in nodes), "no node mints in the cut's cycle"
    return {"ban_line": ban_line, "stale_line": stale, "sel_line": sel, "plan_line": plan, "plan_before": before,
            "banned_node": banned, "route_before": route, "route_cluster": cluster, "route_goal": goal, "route_sel_line": sel_line,
            "drone": list(p.pos), "parent_reroute": {"cluster": int(m.group(1)), "hops": int(m.group(2))}, "ban_blocked": blocked,
            "bans": rs_bans_at(run, sel), "grid_index": k, "post_cycle_clean": bool(clean)}


def gb_reselect(run: Run, cluster: int, backstop: int):
    m = GB_BACKSTOP_RE.search(run.lines[backstop - 1])
    assert m and int(m.group(1)) == cluster, (cluster, backstop)
    sels = [s for s in gb_selections(run, backstop + 1)]
    rows, prev_cluster = [], None
    for idx, (line, c, hops, goal, kind) in enumerate(sels):
        lo = sels[idx - 1][0] if idx else 0
        cyc = max([q.line for q in run.a.plans if q.line < line] + [lo])
        window = run.lines[cyc:line - 1]
        if kind == "l2g":
            forced = "gate"
        elif any(GB_RING_REROUTE_RE.search(x) for x in window):
            forced = "ring"
        elif any(GB_STALE_RE.search(x) for x in window):
            forced = "ban"
        else:
            forced = "other"
        if c == cluster:
            rows.append({"line": line, "kind": kind, "forced": forced, "previous_cluster": prev_cluster})
        prev_cluster = c if kind in ("l2g", "reroute") else None
    cyc = max(q.line for q in run.a.plans if q.line < backstop)
    window = run.lines[cyc:backstop - 1]
    forced = "ring" if any(GB_RING_REROUTE_RE.search(x) for x in window) else ("ban" if any(GB_STALE_RE.search(x) for x in window) else "other")
    rows.append({"line": backstop, "kind": "backstop", "forced": forced, "previous_cluster": prev_cluster})
    return rows


def build_h1b_r1_grefb(run):
    nodes = rs_graph_nodes(run)
    cuts = {"L1148": gb_cut(run, 1138, 1148, nodes), "L1778": gb_cut(run, 1771, 1778, nodes)}
    last = max(c["plan_line"] for c in cuts.values())
    fx = base_fixture(run, "h1b_r1_grefb", f"H1b run 1 ({run.rid}) GREF-b cuts: L1148 (node 8 banned at L1138 as the head of [8, 7, 5] to cluster 263; the drone's pass-through leg to node 7 refused past obstacle_4; 7 clusters ban-blocked; re-routed to cluster 284) and L1778 (node 2, the NORTH doorway node, banned at L1771 as the head of [2, 1] to cluster 108; the drone's leg to node 1 refused through part_h_e; clusters 85/105/108 ban-blocked; re-routed to cluster 241). Per cut: the validation cycle's grid (one ROI over both cuts: map x [-13.0, 8.6), y [0.0, 18.0), z [0.6, 3.8)), the route held before the ban, its goal, the live bans, the parent's re-route and ban-blocked lines, and the pilot's R2 / R3 walks of the drone's legs to the banned node and past it. The graph: the log's nodes with the crumb joins and every edge a route installed before the cut used. Facts.reselect: the RESELECT_CAP sequences of clusters 95 and 241, each selection with what forced it.")
    roi_m = ((-13.0, 0.0, 0.6), (8.6, 18.0, 3.8))
    roi = gm_roi(*roi_m)
    occs = gm_grids(run, fx, roi, [(label, c["grid_index"]) for label, c in cuts.items()])
    edges = [[n["joined"], n["id"]] for n in nodes if n["joined"] is not None and n["line"] < last]
    for e in gb_route_edges(run, nodes, last):
        if list(e) not in edges and [e[1], e[0]] not in edges:
            edges.append(list(e))
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND),
                   "nodes": [{k: n[k] for k in ("id", "pos", "line", "t_rel", "grid")} for n in nodes if n["line"] < last],
                   "edges": edges}
    keep = set()
    for c in cuts.values():
        keep.update((c["plan_before"], c["plan_line"]))
    fx["cycles"] = [c for c in run.cycles(min(keep), max(keep)) if c["line"] in keep]
    fx["events"] = [e for c in cuts.values() for e in gm_events(run, c["ban_line"] - 4, c["plan_line"])]
    legs = {}
    for label, c in cuts.items():
        pos = {n["id"]: n["pos"] for n in nodes}
        route = c["route_before"]
        nxt = pos[route[1]] if len(route) > 1 else c["route_goal"]
        legs[label] = {"drone_banned": gm_leg_facts(occs[label], c["drone"], pos[c["banned_node"]]),
                       "drone_next": gm_leg_facts(occs[label], c["drone"], nxt),
                       "banned_next": gm_leg_facts(occs[label], pos[c["banned_node"]], nxt)}
    fx["facts"] = {"cuts": cuts, "legs": legs, "reselect": {"95": gb_reselect(run, 95, 1514), "241": gb_reselect(run, 241, 1818)},
                   "doorway_north_map": {"y": [4.92, 5.12], "x": [4.4, 7.4], "source": "seed_42_rooms.sdf part_h_e east end / part_v_s west face"},
                   "roi_map_m": {"x": [roi_m[0][0], roi_m[1][0]], "y": [roi_m[0][1], roi_m[1][1]], "z": [roi_m[0][2], roi_m[1][2]]}}
    finish(fx, os.path.join(HERE, "h1b_r1_grefb.json"))


AD_FALLBACK_RE = re.compile(r"\[AETHER\] GLOBAL: cluster (\d+) approach unflyable under the corridor rule \S+ routing to the shell-clear "
                            r"fallback \(" + N + ", " + N + ", " + N + r"\), " + N + r" m from the approach")
AD_CYCLES = (2598, 2603, 2606, 2611, 2616, 2621)
AD_CHAIN = (2602, 2610, 2615, 2620)


def build_h1b_r2_adopt(run):
    nodes = rs_graph_nodes(run)
    first = AD_CHAIN[0]
    present = [n for n in nodes if n["line"] < first]
    assert not any(first <= n["line"] <= AD_CYCLES[-1] for n in nodes), "no node mints inside the chain"
    pos = {n["id"]: n["pos"] for n in present}
    fx = base_fixture(run, "h1b_r2_adopt", f"H1b run 2 ({run.rid}) re-mint chain L2602-L2620 (H1b read F6): the route [21, 20] to cluster 578 (selected L2571, goal (-3.90, -14.70, 1.70)) re-routed by a full select_route each time its target re-minted under a new id (578 -> 586 -> 588 -> 589 -> 590; anchors 20, 20, 18, 16, 18); at L2616 the emission moved 5.06 m from node 21 to node 18 -- the drone 0.53 m from node 21, the S3-2 pop onto the route's next node. FULL-window grids (the window does not move over the chain) of the cycle before it (L2598) and of each chain cycle (L2603 / L2606 / L2611 / L2616 / L2621); the graph nodes minted before the chain with the crumb joins and every edge a route of the flight used before L2625; facts: the chain, the route held before it, the flight's frontier markers near the target, and the pilot's R2 / R3 walks of every hop from nodes 18 / 20 / 21 to each logged goal.")
    labelled = [(f"L{ln}", run.cycle_grid_after(ln)[0]) for ln in AD_CYCLES]
    prev, occs = None, {}
    for label, k in labelled:
        e, states = grid_entry(run, label, k, base=prev, clean=run.cycle_grid_after(int(label[1:]))[1])
        fx["grids"].append(e)
        prev = states
        ts, ov, st = run.grid(k)
        occs[label] = occ_set(st, ov)
    edges = [[n["joined"], n["id"]] for n in present if n["joined"] is not None]
    for e in gb_route_edges(run, nodes, 2625):
        if all(i in pos for i in e) and list(e) not in edges and [e[1], e[0]] not in edges:
            edges.append(list(e))
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND),
                   "nodes": [{k: n[k] for k in ("id", "pos", "line", "t_rel", "grid")} for n in present], "edges": edges}
    fx["cycles"] = [c for c in run.cycles(AD_CYCLES[0], AD_CYCLES[-1]) if c["line"] in AD_CYCLES]
    sels = {line: (c, hops, goal) for line, c, hops, goal, _ in gb_selections(run, AD_CHAIN[-1] + 1)}
    sel0 = max(line for line in sels if line < first)
    before = max(p.line for p in run.a.plans if p.line < first)
    chain = []
    for sel in AD_CHAIN:
        c, hops, goal = sels[sel]
        fb = AD_FALLBACK_RE.search(run.lines[sel - 2])
        assert fb and int(fb.group(1)) == c, (sel, run.lines[sel - 2])
        plan = min(p.line for p in run.a.plans if p.line > sel)
        p = plan_at(run, plan)
        chain.append({"sel_line": sel, "cluster": c, "hops": hops, "goal": goal, "fallback_from_approach_m": float(fb.group(5)),
                      "plan_line": plan, "drone": list(p.pos), "emitted": list(p.target),
                      "route_published": gb_route_at(run, plan, present), "cluster_before": sels[max(x for x in sels if x < sel)][0]})
    markers = []
    for ln in AD_CYCLES:
        mk = run.markers_at(run.plan_target[ln][0])
        near = [c for c in mk["clusters"] if math.hypot(c[0] + 4.7, c[1] + 14.4) < 3.0]
        markers.append({"line": ln, "t_rel": mk["t_rel"], "clusters": near})
    fx["markers"] = markers
    jump_plan, before_jump = AD_CHAIN[2] + 1, max(p.line for p in run.a.plans if p.line < AD_CHAIN[2])
    pj, pb = plan_at(run, jump_plan), plan_at(run, before_jump)
    assert all(abs(pb.target[a] - pos[21][a]) < 0.006 for a in range(3)) and all(abs(pj.target[a] - pos[18][a]) < 0.006 for a in range(3))
    legs = {}
    for x in chain:
        lab = f"L{x['plan_line']}"
        legs[f"sel_L{x['sel_line']}"] = {f"n{i}_goal": gm_leg_facts(occs[lab], pos[i], x["goal"]) for i in (18, 20, 21)}
    l0 = f"L{before}"
    legs["route_L2571"] = {f"n{i}_goal": gm_leg_facts(occs[l0], pos[i], sels[sel0][2]) for i in (18, 20, 21)}
    fx["facts"] = {"route_before": {"sel_line": sel0, "cluster": sels[sel0][0], "hops": sels[sel0][1], "goal": sels[sel0][2],
                                    "plan_line": before, "route_published": gb_route_at(run, before, present)},
                   "chain": chain,
                   "jump": {"plan_before": before_jump, "plan_line": jump_plan, "from_node": 21, "to_node": 18,
                            "metres": round(math.dist(pos[21], pos[18]), 4), "drone": list(pj.pos),
                            "drone_to_node21_m": round(math.dist(pj.pos, pos[21]), 4)},
                   "legs": legs}
    finish(fx, os.path.join(HERE, "h1b_r2_adopt.json"))


ADF_CYCLES = (1174, 1178, 1184)
ADF_CHAIN = (1177, 1183)


def build_h1b_r2_adopt_final_hop(run):
    nodes = rs_graph_nodes(run)
    first = ADF_CHAIN[0]
    present = [n for n in nodes if n["line"] < first]
    assert not any(first <= n["line"] <= ADF_CYCLES[-1] for n in nodes), "no node mints inside the chain"
    pos = {n["id"]: n["pos"] for n in present}
    fx = base_fixture(run, "h1b_r2_adopt_final_hop", f"H1b run 2 ({run.rid}) final-hop re-mints L1177 / L1183 (the ADOPT review's minor 1 -- the re-mint subclass of RSTART's one-node residual): the route to cluster 261 (selected L1060, goal (9.30, -8.10, 2.30)) in its final-hop phase when its target re-minted twice (261 -> 292 -> 294, approach 0.20 m each); each full select_route re-ranked to the one-node route [2] and emitted node 2 (1.18, -9.71, 2.75) 116 / 128 deg off the vehicle yaw -- node 2 stayed the emission until L1229 (5.6 s), the drone overran east to x = 4.97 (L1206) and stood back where it had been at L1178 only at L1271 (10.1 s). FULL-window grids (no recenter L950-L1286) of the cycle before the chain (L1174) and of each chain cycle (L1178 / L1184); the graph nodes minted before the chain with the crumb joins and every edge a route of the flight used before L1190; facts: the route held before the chain, the chain, node 2, the overrun, the flight's frontier markers near the goal, and the pilot's R2 / R3 walks of the drone's legs to the goal and to node 2 at every cycle.")
    labelled = [(f"L{ln}", run.cycle_grid_after(ln)[0]) for ln in ADF_CYCLES]
    prev, occs, ovs = None, {}, set()
    for label, k in labelled:
        e, states = grid_entry(run, label, k, base=prev, clean=run.cycle_grid_after(int(label[1:]))[1])
        fx["grids"].append(e)
        prev = states
        ts, ov, st = run.grid(k)
        occs[label] = occ_set(st, ov)
        ovs.add(ov)
    assert len(ovs) == 1, f"the window moved over the chain: {ovs}"
    edges = [[n["joined"], n["id"]] for n in present if n["joined"] is not None]
    for e in gb_route_edges(run, nodes, 1190):
        if all(i in pos for i in e) and list(e) not in edges and [e[1], e[0]] not in edges:
            edges.append(list(e))
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND),
                   "nodes": [{k: n[k] for k in ("id", "pos", "line", "t_rel", "grid")} for n in present], "edges": edges}
    fx["cycles"] = [c for c in run.cycles(ADF_CYCLES[0], ADF_CYCLES[-1]) if c["line"] in ADF_CYCLES]
    sels = {line: (c, hops, goal) for line, c, hops, goal, _ in gb_selections(run, ADF_CHAIN[-1] + 1)}
    sel0 = max(line for line in sels if line < first)
    assert all(abs(pos[2][a] - (1.18, -9.71, 2.75)[a]) < 0.006 for a in range(3)), pos[2]
    chain = []
    for sel in ADF_CHAIN:
        c, hops, goal = sels[sel]
        plan = min(p.line for p in run.a.plans if p.line > sel)
        p = plan_at(run, plan)
        node = [n["id"] for n in present if all(abs(n["pos"][a] - p.target[a]) < 0.006 for a in range(3))]
        assert node == [2], (sel, p.target, node)
        chain.append({"sel_line": sel, "cluster": c, "hops": hops, "goal": goal, "plan_line": plan,
                      "drone": list(p.pos), "emitted": list(p.target), "emitted_node": node[0]})
    last_goal = chain[-1]["goal"]
    retarget = min(p.line for p in run.a.plans if p.line > ADF_CHAIN[-1] and all(abs(p.target[a] - last_goal[a]) < 0.006 for a in range(3)))
    overrun = max((p for p in run.a.plans if ADF_CHAIN[-1] < p.line < retarget), key=lambda p: p.pos[0])
    markers = []
    for ln in ADF_CYCLES:
        mk = run.markers_at(run.plan_target[ln][0])
        near = [c for c in mk["clusters"] if math.hypot(c[0] - 9.3, c[1] + 7.9) < 3.0]
        markers.append({"line": ln, "t_rel": mk["t_rel"], "clusters": near})
    fx["markers"] = markers
    legs = {}
    for ln in ADF_CYCLES:
        lab = f"L{ln}"
        drone = list(plan_at(run, ln).pos)
        goal = sels[max(x for x in sels if x < ln)][2]
        legs[lab] = {"drone_goal": gm_leg_facts(occs[lab], drone, goal), "drone_node2": gm_leg_facts(occs[lab], drone, pos[2])}
    fx["facts"] = {"route_before": {"sel_line": sel0, "cluster": sels[sel0][0], "hops": sels[sel0][1], "goal": sels[sel0][2]},
                   "chain": chain, "node2": pos[2],
                   "overrun": {"plan_line": overrun.line, "drone": list(overrun.pos), "retarget_line": retarget},
                   "legs": legs}
    finish(fx, os.path.join(HERE, "h1b_r2_adopt_final_hop.json"))


TS_DECEL = 2.0
TS_LATENCY = 0.41
TS_TRAIL = 0.95
TS_RELEASE = 0.3
TS_RSTART_RE = re.compile(r"\[AETHER\] GLOBAL: route start by total cost \S+ node (\d+) at " + N + r" m \(" + N + r" m of flight, turns "
                          + N + r" deg\) over the ranking's start node (\d+) at " + N + r" m \(" + N + r" m of flight, turns " + N
                          + r" deg, (\d+) hops\)")


def ts_cloud_stamp(run: Run, line: int, after=None):
    p = plan_at(run, line)
    t_pub = run.plan_target[line][0]
    rows = run.db.execute("select timestamp, data from messages where topic_id=? and timestamp>=? and timestamp<=? order by timestamp",
                          (run.tid["/drone_1/odom"], int((t_pub - 1.0) * 1e9), int(t_pub * 1e9))).fetchall()
    best = None
    for ts, raw in rows:
        m = deserialize_message(raw, Odometry)
        stamp = round(m.header.stamp.sec + m.header.stamp.nanosec * 1e-9, 6)
        if after is not None and stamp <= after:
            continue
        q = m.pose.pose.position
        d = math.dist((q.x, q.y, q.z), p.pos)
        if best is None or d < best[1]:
            best = (stamp, round(d, 4))
    return best


def ts_stop(pos, prev_pos, dt):
    v = [(pos[a] - prev_pos[a]) / dt for a in range(3)]
    s = math.sqrt(sum(x * x for x in v))
    off = s * (TS_LATENCY + TS_TRAIL) + s * s / (2.0 * TS_DECEL)
    if s <= TS_RELEASE:
        return None, v, s, off
    return [pos[a] + v[a] / s * off for a in range(3)], v, s, off


def ts_build(run: Run, name: str, brief: str, lo: int, hi: int, sel: int, grid_lines, leg_ends, extra_lines=()):
    nodes = rs_graph_nodes(run, hi + 1)
    pos = {n["id"]: n["pos"] for n in nodes}
    cut = rs_cut(run, sel, nodes)
    present = [n for n in nodes if n["line"] < sel]
    edges = [[n["joined"], n["id"]] for n in present if n["joined"] is not None]
    for e in gb_route_edges(run, nodes, sel) + [tuple(e) for e in cut["route_edges"]]:
        if all(i in pos and any(n["id"] == i for n in present) for i in e) and list(e) not in edges and [e[1], e[0]] not in edges:
            edges.append(list(e))
    fx = base_fixture(run, name, brief)
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND),
                   "nodes": [{k: n[k] for k in ("id", "pos", "line", "t_rel", "grid")} for n in present], "edges": edges}
    lines = sorted(p.line for p in run.a.plans if lo <= p.line <= hi and p.line in run.plan_target)
    stamps = {f"L{ln}": ts_cloud_stamp(run, ln) for ln in lines}
    assert all(m < 0.03 for _, m in stamps.values()), stamps
    assert all(stamps[f"L{a}"][0] < stamps[f"L{b}"][0] for a, b in zip(lines, lines[1:])), "cloud stamps increase"
    pts = [list(plan_at(run, ln).pos) for ln in lines] + [pos[i] for i in leg_ends] + [pos[i] for i in cut["examined"]]
    roi_lo = (min(q[0] for q in pts) - 1.0, min(q[1] for q in pts) - 1.0, 0.6)
    roi_hi = (max(q[0] for q in pts) + 1.0, max(q[1] for q in pts) + 1.0, 3.8)
    roi = gm_roi(roi_lo, roi_hi)
    labelled = [(f"L{ln}", run.cycle_grid_after(ln)[0]) for ln in grid_lines]
    assert all(run.cycle_grid_after(ln)[1] for ln in grid_lines), "each grid is its cycle's post-insert state"
    occs = gm_grids(run, fx, roi, labelled)
    fx["cycles"] = run.cycles(lo, hi)
    fx["events"] = gm_events(run, lo, hi)
    fx["odom"] = run.odom_between(run.plan_target[lines[0]][0] - 1.0, run.plan_target[lines[-1]][0], every=6)
    legs, stops = {}, {}
    for ln in grid_lines:
        lab = f"L{ln}"
        prev = max(x for x in lines if x < ln)
        p, q = plan_at(run, ln), plan_at(run, prev)
        dt = stamps[lab][0] - stamps[f"L{prev}"][0]
        stop, v, s, off = ts_stop(p.pos, q.pos, dt)
        stops[lab] = {"prev_line": prev, "dt": round(dt, 6), "velocity": [round(x, 4) for x in v], "speed": round(s, 4),
                      "offset": round(off, 4), "stop": None if stop is None else [round(x, 4) for x in stop]}
        legs[lab] = {}
        for i in leg_ends:
            legs[lab][f"drone_n{i}"] = gm_leg_facts(occs[lab], p.pos, pos[i])
            if stop is not None:
                legs[lab][f"stop_n{i}"] = gm_leg_facts(occs[lab], stop, pos[i])
    fx["facts"] = {"cut": cut, "stamps": {k: v[0] for k, v in stamps.items()}, "stamp_match_m": {k: v[1] for k, v in stamps.items()},
                   "stop_model": {"decel_mps2": TS_DECEL, "latency_s": TS_LATENCY, "trail_s": TS_TRAIL, "release_mps": TS_RELEASE},
                   "stop": stops,
                   "legs": legs, "node_pos": {f"n{i}": pos[i] for i in sorted(set(leg_ends) | set(cut["route"]))},
                   "roi_map_m": {"x": [round(roi_lo[0], 2), round(roi_hi[0], 2)], "y": [round(roi_lo[1], 2), round(roi_hi[1], 2)], "z": [roi_lo[2], roi_hi[2]]}}
    for k, v in extra_lines:
        fx["facts"][k] = v
    return fx


def build_h1b_r1_turnstop(run):
    fx = ts_build(run, "h1b_r1_turnstop",
                  f"H1b run 1 ({run.rid}) node-8 turn-at-speed event, launch.log L1112-L1149 (F1's class; the TURNGATE review's option (b) case): the gate's selection L1124 routes to cluster 263 over [9, 8, 7, 5]; the S3-2 pop of node 9 (-12.00, 14.29, 1.87) at Plan L1132 hands the pilot node 8 (-8.22, 14.38, 2.02) at 1.85 m/s ~47 deg off the motion; the pilot invalidates node 8 0.2 s after the accept (L1136, cell (-50, 75, 9)) and S3-3 bans it (L1138). ROI grids of the selection cycle (L1125), the cycle before the pop (L1129) and the pop cycle (L1132); every Plan cycle L1112-L1149 with its cloud stamp (the /odom sample the Plan pose logs); the odom; the graph nodes replayed from the log; per grid cycle the pilot's R2 / R3 walks from the planner pose and from the ruled stop point to nodes 7 and 8.",
                  1112, 1149, 1124, (1125, 1129, 1132), (7, 8))
    inval = next(e for e in fx["events"] if e["kind"] == "invalidated")
    assert inval["line"] == 1136 and inval["cell"] == [-50, 75, 9], inval
    assert fx["facts"]["cut"]["route"] == [9, 8, 7, 5] and fx["facts"]["node_pos"]["n9"] == [-12.0, 14.29, 1.87], fx["facts"]["cut"]["route"]
    fx["facts"]["pop"] = {"plan_line": 1132, "held_route": fx["facts"]["cut"]["route"], "invalidation_line": 1136, "ban_line": 1138,
                          "invalidation_cell": inval["cell"]}
    finish(fx, os.path.join(HERE, "h1b_r1_turnstop.json"))


def build_h1bp_r2_turnstop(run):
    m = TS_RSTART_RE.search(run.lines[1267 - 1])
    assert m, run.lines[1267 - 1]
    rstart = {"line": 1267, "moved_to": int(m.group(1)), "moved_cost": float(m.group(2)), "moved_flight_m": float(m.group(3)),
              "moved_turns_deg": float(m.group(4)), "ranked_start": int(m.group(5)), "ranked_cost": float(m.group(6)),
              "ranked_flight_m": float(m.group(7)), "ranked_turns_deg": float(m.group(8)), "ranked_hops": int(m.group(9))}
    fx = ts_build(run, "h1bp_r2_turnstop",
                  f"H1b' run 2 ({run.rid}) node-6 event, launch.log L1255-L1287 (the H1b' read's N4): the lift+80.4 recenter cycle (L1266) re-routes to cluster 108 (L1268, 6 hops) and RSTART moves the route's start from the ranking's node 13 (12 hops) to node 6 (-4.61, 1.52, 2.58) (L1267) -- an 11 m leg ~50 deg off the motion at ~1.95 m/s; obstacle_17's cells are in the selection cycle's grid; the pilot invalidates node 6 from its drifted pose (L1278, cell (-51, -15, 11)) and S3-3 bans it (L1281). ROI grids of the selection cycle (L1269) and the next (L1276); every Plan cycle L1255-L1287 with its cloud stamp; the odom; the graph nodes replayed from the log with the crumb joins and every edge a route of the flight used before L1268; per grid cycle the pilot's R2 / R3 walks from the planner pose and from the ruled stop point to node 6 and to the ranking's start node 13.",
                  1255, 1287, 1268, (1269, 1276), (6, 13), extra_lines=(("rstart", rstart),))
    inval = next(e for e in fx["events"] if e["kind"] == "invalidated")
    assert inval["line"] == 1278 and inval["cell"] == [-51, -15, 11], inval
    assert fx["facts"]["cut"]["route"][0] == 6 and rstart["moved_to"] == 6 and rstart["ranked_start"] == 13
    fx["facts"]["invalidation"] = {"line": 1278, "cell": inval["cell"], "ban_line": 1281}
    finish(fx, os.path.join(HERE, "h1bp_r2_turnstop.json"))


VW_REPLACED_RE = re.compile(r"\[AETHER\] GLOBAL: banned node (\d+) replaced by node (\d+) at \(" + N + ", " + N + ", " + N
                            + r"\) \(minted")
VW_ROI_Z = (0, 22)


def vw_graph_nodes(run: Run, hi: int, gaps=None):
    plans = {p.line: p for p in run.a.plans}
    nodes, nid = [], 0
    for i, ln in enumerate(run.lines[:hi - 1]):
        m = RS_CRUMB_RE.search(ln) or VW_REPLACED_RE.search(ln)
        if m and gaps is not None:
            logged = int(m.group(1) if m.re is RS_CRUMB_RE else m.group(2))
            if logged > nid:
                gaps.append([logged, nid, i + 1])
                nid = logged
        m = RS_CRUMB_RE.search(ln)
        if m:
            assert int(m.group(1)) == nid, (run.rid, i + 1, int(m.group(1)), nid)
            nodes.append({"id": nid, "pos": [float(m.group(k)) for k in (2, 3, 4)], "line": i + 1,
                          "t_rel": run.rel(run.stamps[i]), "grid": "log:crumb", "joined": int(m.group(5))})
            nid += 1
            continue
        m = VW_REPLACED_RE.search(ln)
        if m:
            assert int(m.group(2)) == nid, (run.rid, i + 1, int(m.group(2)), nid)
            nodes.append({"id": nid, "pos": [float(m.group(k)) for k in (3, 4, 5)], "line": i + 1,
                          "t_rel": run.rel(run.stamps[i]), "grid": "log:replacement", "joined": None})
            nid += 1
            continue
        p = plans.get(i + 1)
        if p is None or not (BAND[0] <= p.pos[2] <= BAND[1]):
            continue
        if all(math.dist(p.pos, n["pos"]) > NODE_SPACING for n in nodes if n["grid"] != "log:replacement"):
            nodes.append({"id": nid, "pos": list(p.pos), "line": i + 1, "t_rel": run.rel(p.t), "grid": "log:5m", "joined": None})
            nid += 1
    return nodes


class Composite:
    def __init__(self, run: Run, roi):
        self.run, self.lo, self.hi = run, [int(v) for v in roi[0]], [int(v) for v in roi[1]]
        self.st = np.zeros((self.hi[2] - self.lo[2] + 1, self.hi[1] - self.lo[1] + 1, self.hi[0] - self.lo[0] + 1), dtype=np.uint8)
        self.done = -1
        self.departures = sorted({run.grid_index_before(run.stamps[i]) for i, ln in enumerate(run.lines) if RECENTER_RE.search(ln)})

    def _apply(self, k):
        ts, ov, st = self.run.grid(k)
        lo, hi = self.lo, self.hi
        wlo = [max(lo[a], ov[a]) for a in range(3)]
        whi = [min(hi[a], ov[a] + DIMS[a] - 1) for a in range(3)]
        if all(wlo[a] <= whi[a] for a in range(3)):
            self.st[wlo[2] - lo[2]:whi[2] - lo[2] + 1, wlo[1] - lo[1]:whi[1] - lo[1] + 1, wlo[0] - lo[0]:whi[0] - lo[0] + 1] = \
                st[wlo[2] - ov[2]:whi[2] - ov[2] + 1, wlo[1] - ov[1]:whi[1] - ov[1] + 1, wlo[0] - ov[0]:whi[0] - ov[0] + 1]

    def advance(self, k):
        for kb in self.departures:
            if self.done < kb < k:
                self._apply(kb)
        self._apply(k)
        self.done = k
        return self.st.copy()


def vw_entry(label, k, run, lo, hi, states, base):
    e = {"label": label, "bag_index": k, "t_rel": run.rel(run.grid_ts[k]), "origin_voxel": list(lo), "roi_lo": list(lo), "roi_hi": list(hi),
         "note": "composite: the last-known map (window + world memory) after this bag grid"}
    if base is None:
        e["rle"] = rle_array(states, "UFO")
    else:
        e["base"] = True
        e["rle"] = rle_array(np.where(states == base, 3, states), "UFO.")
    e["fnv1a64"] = grid_checksum(lo, lo, hi, states)
    return e


VW_REGION_RE = re.compile(r"\[AETHER\] cluster retired: region-visits (\d+) arrivals at \(" + N + ", " + N + ", " + N + r"\) \S+ cluster (\d+)")


def vw_retirements(run: Run, hi: int):
    out = {}
    for i, ln in enumerate(run.lines[:hi]):
        m = RETIRED_RE.search(ln)
        if m:
            out[int(m.group(6))] = {"line": i + 1, "t_rel": run.rel(run.stamps[i]), "reason": m.group(1),
                                    "approach": [float(m.group(k)) for k in (3, 4, 5)]}
            continue
        m = VW_REGION_RE.search(ln)
        if m:
            out[int(m.group(5))] = {"line": i + 1, "t_rel": run.rel(run.stamps[i]), "reason": "region-visits",
                                    "approach": [float(m.group(k)) for k in (2, 3, 4)]}
    return out


def vw_build(run: Run, name: str, brief: str, roi_m, cuts, facts_hi=None):
    lo, hi = gm_roi((roi_m[0][0], roi_m[0][1], VW_ROI_Z[0] * RES), (roi_m[1][0], roi_m[1][1], (VW_ROI_Z[1] + 1) * RES))
    comp = Composite(run, (lo, hi))
    fx = base_fixture(run, name, brief)
    last = max(c[1] for c in cuts)
    nodes = vw_graph_nodes(run, last + 1)
    pos = {n["id"]: n["pos"] for n in nodes}
    edges = [[n["joined"], n["id"]] for n in nodes if n["joined"] is not None]
    for e in gb_route_edges(run, nodes, last):
        if all(i in pos for i in e) and list(e) not in edges and [e[1], e[0]] not in edges:
            edges.append(list(e))
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND),
                   "nodes": [{k: n[k] for k in ("id", "pos", "line", "t_rel", "grid")} for n in nodes], "edges": edges}
    ret = vw_retirements(run, (last + 1) if facts_hi is None else facts_hi)
    facts, prev = {"cuts": {}, "roi_cells": {"lo": lo, "hi": hi}}, None
    for label, plan_line, ids in cuts:
        k, clean = run.cycle_grid_after(plan_line)
        states = comp.advance(k)
        fx["grids"].append(vw_entry(label, k, run, lo, hi, states, prev))
        prev = states
        p = plan_at(run, plan_line)
        tg = run.plan_target[plan_line]
        mk = run.markers_at(tg[0])
        fx["markers"].append({"cut": label, **(mk or {"t_rel": None, "clusters": []})})
        named = {}
        for cid in ids:
            if isinstance(cid, tuple):
                cid, logged = cid
                r = {"line": plan_line, "t_rel": run.rel(run.stamps[plan_line - 1]), "reason": "selected",
                     "approach": list(logged)}
            else:
                r = ret[cid]
            near = None
            for x, y, z, n in (mk or {"clusters": []})["clusters"]:
                d = math.dist((x, y, z), r["approach"])
                if d <= 2.0 and (near is None or d < near[0]):
                    near = (round(d, 3), [x, y, z], n)
            named[str(cid)] = {**r, "marker": None if near is None else {"d": near[0], "centroid": near[1], "cells": near[2]}}
        facts["cuts"][label] = {"plan_line": plan_line, "grid_index": k, "post_cycle_clean": bool(clean), "drone": list(p.pos),
                                "mode": p.mode, "nodes_present": len([n for n in nodes if n["line"] < plan_line]), "named": named}
        print(f"  cut {label}: L{plan_line} grid {k} drone {p.pos} named {list(named)}")
    fx["facts"] = facts
    fx["cycles"] = [c for c in run.cycles(min(c[1] for c in cuts), last) if c["line"] in {c2[1] for c2 in cuts}]
    finish(fx, os.path.join(HERE, f"{name}.json"))


def vw_plan_after(run: Run, line: int):
    return min(p.line for p in run.a.plans if p.line > line)


VW_WORLD_M = ((-24.0, -24.0), (24.0, 24.0))


def build_h1bpp_r2_view(run):
    vw_build(run, "h1bpp_r2_view",
             f"S3-8 VIEW, H1b'' run 2 ({run.rid}): composite last-known maps (window + world memory) at the ranking that retired the WEST door clusters 100 / 105 / 109 (and SOUTH 131) shell-blocked in one select_route (L1806-L1809, lift+135.4 -- WEST was never entered), at 457's retirement (L2736), and at the DONE entry (L3678: the 11 residue clusters, 355 the U3 slot between part_v_s and obstacle_10); the graph replayed from the log.",
             VW_WORLD_M,
             [("west_doors", vw_plan_after(run, 1809), [100, 105, 109, 131]),
              ("c457", vw_plan_after(run, 2736), [457]),
              ("done", vw_plan_after(run, 3678), [100, 105, 109, 457, 355, 371, 705, 703, 479, 494, 693])])


def build_h1bpp_r1_view(run):
    vw_build(run, "h1bpp_r1_view",
             f"S3-8 VIEW, H1b'' run 1 ({run.rid}): the composite last-known map at the last DONE entry (L5123): the 10 residue clusters retired shell-blocked in rooms already >= 99.7 % covered (347, 349, 504, 525, 533, 536, 798, 799, 800, 801; 349 on the NORTH side of part_v_s -- not the U3 slot); the graph replayed from the log.",
             VW_WORLD_M,
             [("done", vw_plan_after(run, 5123), [347, 349, 504, 525, 533, 536, 798, 799, 800, 801])])


def build_h1bp_r1_view(run):
    vw_build(run, "h1bp_r1_view",
             f"S3-8 VIEW, H1b' run 1 ({run.rid}): the composite last-known map at the ranking that retired the EAST door cluster 148 shell-blocked before any approach (L2035, lift+168.2; with 134, 135, 362, 375 in one select_route) -- EAST was never entered (2.58 % covered).",
             VW_WORLD_M,
             [("east_door", vw_plan_after(run, 2037), [134, 135, 148, 362, 375])])


def build_h1bp_r2_view(run):
    vw_build(run, "h1bp_r2_view",
             f"S3-8 VIEW, H1b' run 2 ({run.rid}): the composite last-known map at the ranking that retired cluster 351 shell-blocked (L2056) -- the 0.22 m wall_west / obstacle_20 slot the desk check flags EXEMPT-PATH RISK (13-cell columns, below cluster_min).",
             VW_WORLD_M,
             [("slot", vw_plan_after(run, 2056), [351])])


def build_h1b_r2_view(run):
    vw_build(run, "h1b_r2_view",
             f"S3-8 VIEW, H1b run 2 ({run.rid}): the composite last-known map at the ranking that retired cluster 60 (the EAST door) shell-blocked with 95, 102, 114 (L1731-L1734).",
             VW_WORLD_M,
             [("c60", vw_plan_after(run, 1734), [60, 95, 102, 114])])


def build_h2r1_gridpath(run):
    vw_build(run, "h2r1_gridpath",
             f"C-OPT-C GRIDPATH, H2 run 1 ({run.rid}): composite last-known maps (window + world memory) at the ranking that retired the EAST door cluster 56 and the SOUTH door cluster 104 shell-blocked with 115 / 132 / 133 (L1564-L1568, lift+110.5 -- 56 lies 5.1 m beyond the window: the remembered map held corridor-clear paths), at 418's (L2168, lift+169.1) and 420's (L2173, lift+169.5) retirements, and at the third selection of pocket 600 (L3436, lift+294.3: its goal a viewpoint south-west of obstacle_4, its approach in the 1.49 m obstacle_4 / wall_north gap; retired region-visits at L3475); the graph replayed from the log.",
             VW_WORLD_M,
             [("c56_104", vw_plan_after(run, 1568), [56, 104, 115, 132, 133]),
              ("c418", vw_plan_after(run, 2168), [418]),
              ("c420", vw_plan_after(run, 2173), [420]),
              ("c600", vw_plan_after(run, 3436), [600])],
             facts_hi=len(run.lines))


def build_h2r2_gridpath(run):
    vw_build(run, "h2r2_gridpath",
             f"C-OPT-C GRIDPATH, H2 run 2 ({run.rid}): composite last-known maps at the selection L3918 (lift+344.4) of cluster 709 -- the obstacle_16 gap pocket (its approach (19.70, 12.30, 2.10) in the 1.02 m gap to wall_east; re-minted to 713 by L3942) routed to the viewpoint (18.30, 11.30, 2.10) outside the gap -- and at the re-rank L5992 (lift+544.3) that dropped the route to 713's gap fallback (19.90, 12.10, 2.10) when its straight final hop from node 25 was segment-blocked at cell (71, 18, 9); 713 was later backstop-skipped and retired at L7283; the graph replayed from the log.",
             VW_WORLD_M,
             [("c709", vw_plan_after(run, 3918), [(709, (19.70, 12.30, 2.10))]),
              ("c713", vw_plan_after(run, 5992), [713])],
             facts_hi=len(run.lines))


def build_h2b_r1_vis(run):
    vw_build(run, "h2b_r1_vis",
             f"S3-8 VIS, H2 #2 run 1 ({run.rid}): composite last-known maps (window + world memory) at cluster 467's first arrival (L7037, lift+648.33: the goal the shell-clear fallback (-11.50, -1.90, 2.70) 0.80 m straight above the approach (-11.50, -1.90, 1.90) -- three dwells there saw 0 of 36 members, the region retired region-visits at L7125) and at the adoption 1088 -> 1093 (L8902, lift+839.35: the goal the NORTH-side fallback (6.90, 11.90, 2.30) 0.49 m west of part_v_s while the slot lies in EAST; 1093 later backstop-skipped (L9491) and retired (L10339)); the graph replayed from the log.",
             VW_WORLD_M,
             [("c467", vw_plan_after(run, 7037), [467]),
              ("c1093", vw_plan_after(run, 8902), [1093])],
             facts_hi=len(run.lines))


def build_h2b_r1_vis_dwell(run):
    vw_seq_build(run, "h2b_r1_vis_dwell",
                 f"S3-8 VIS dwell replay, H2 #2 run 1 ({run.rid}): every Plan cycle with its cloud stamp and composite last-known map (window + world memory over an ROI round obstacle_17) of L7035-L7092 -- cluster 467's first dwell (arrived L7037, lift+648.33, at the fallback (-11.50, -1.90, 2.70) above the box; the parent completed it at L7058 after 2.11 s facing the cluster -- visit 1 of 3 -- while the camera saw 0 of its 36 members: elevation -46 to -86 deg) and its second, at its selection (L7074, complete L7089 -- visit 2 of 3), the drone holding above the box throughout.",
                 [("p467", 7035, 7092, ((-18.5, -9.0), (-4.5, 5.0)))])


def build_h2b_r2_vis_dwell(run):
    vw_seq_build(run, "h2b_r2_vis_dwell",
                 f"S3-8 VIS dwell replays, H2 #2 run 2 ({run.rid}): every Plan cycle with its cloud stamp and composite last-known map (window + world memory over an ROI round obstacle_4) of L2244-L2372 (to the 550 -> 551 adoption) -- the obstacle_4 band-top pocket: 547's dwell at its selection (L2251, lift+178.66, the goal (-10.30, 17.50, 2.50); continued on 549, complete at L2274 -- visit 1 of 3) and 550's (L2292, lift+181.82, the goal (-10.10, 17.50, 2.90) refused by the pilot's rule: the dwell held the pose (-10.54, 17.24, 2.21); complete at L2322 -- visit 2 of 3); the camera saw 0 of the pocket's 51 band-top members (z >= 3.2) over either dwell.",
                 [("p547", 2244, 2372, ((-17.0, 10.0), (-3.0, 24.0)))])


RX_SEL_RE = re.compile(r"\[AETHER\] (?:LOCAL \S+ GLOBAL: streak \d+ \S+ \d+, routing to|GLOBAL: route invalidated \S+ re-routed to) cluster (\d+) "
                       r"\((\d+) hops, approach \(" + N + ", " + N + ", " + N + r"\)\)(?:; cause: (.*))?$")
RX_ADOPT_RE = re.compile(r"\[AETHER\] GLOBAL: successor adopted: cluster (\d+) \S+ cluster (\d+) .*re-selection count (\d+) of \d+ carried")
RX_DWELL_REMINT_RE = re.compile(r"\[AETHER\] GLOBAL: dwell continues on cluster (\d+) after [\d.]+ s \S+ cluster (\d+) re-minted .*re-selection count (\d+) of \d+ carried")
RX_COUNT_SITE_RE = re.compile(r"\[AETHER\] (?:GLOBAL: (?:(?:brake |final-approach )?re-selection of cluster (\d+) (?:not )?counted toward "
                              r"RESELECT_CAP|leave of cluster (\d+) refunded )|"
                              r"WARN: backstop \S+ cluster (\d+) re-selected \d+x without arrival)")
RX_UNROUTABLE_RE = re.compile(r"\[AETHER\] WARN: GLOBAL re-route unroutable .*; cause: (.*)$")
RX_DONE_CAUSE_RE = re.compile(r"\[AETHER\] GLOBAL \S+ DONE: .*; cause: (.*)$")
RX_VISIT_RE = re.compile(r"\[AETHER\] GLOBAL: dwell at cluster (\d+) complete after .* visit recorded \(")
RX_UNSEEN_RE = re.compile(r"\[AETHER\] GLOBAL: dwell at cluster (\d+) unseen after ")
RX_DWELL_ENDED_RE = re.compile(r"\[AETHER\] GLOBAL: dwell at cluster (\d+) ended after ")
RX_GAIN_EXIT_RE = re.compile(r"\[AETHER\] GLOBAL \S+ LOCAL: gain recovered .*; route to cluster (\d+) dropped")
RX_CLOSE_RE = re.compile(r"\[AETHER\] (?:GLOBAL: route invalidated \S+ re-routed to cluster \d+ .*|WARN: GLOBAL re-route unroutable .*|GLOBAL \S+ DONE: .*); cause: (.*)$")
RX_ROUTE_OFF_RE = re.compile(r"\[AETHER\] (?:.*switching to LOCAL|WARN: GLOBAL re-route unroutable|GLOBAL \S+ DONE:|GLOBAL \S+ LOCAL:)")


def rx_text(ln: str) -> str:
    return ln[ln.index("[AETHER]"):]


def rx_route_cluster(run: Run, line: int):
    for i in range(line - 2, -1, -1):
        ln = run.lines[i]
        m = RX_SEL_RE.search(ln)
        if m:
            return int(m.group(1))
        m = RX_ADOPT_RE.search(ln) or RX_DWELL_REMINT_RE.search(ln)
        if m:
            return int(m.group(2)) if RX_ADOPT_RE.search(ln) else int(m.group(1))
        if RX_ROUTE_OFF_RE.search(ln):
            return None
    return None


def rx_lineage(run: Run, lineage, backstop: int, leaves: bool = False):
    ids = set(lineage)
    m = GB_BACKSTOP_RE.search(run.lines[backstop - 1])
    assert m and int(m.group(1)) == lineage[-1], (lineage, backstop)
    first = min(i + 1 for i, ln in enumerate(run.lines[:backstop])
                if (RX_SEL_RE.search(ln) and int(RX_SEL_RE.search(ln).group(1)) in ids))
    rows, last_plan = [], first

    def site_lines(lo, hi):
        out = []
        for i in range(lo, hi - 1):
            mm = RX_COUNT_SITE_RE.search(run.lines[i])
            if mm and int(next(g for g in mm.groups() if g)) in ids:
                out.append(rx_text(run.lines[i]))
        return out

    for i in range(first - 1, backstop):
        ln, line = run.lines[i], i + 1
        if LL.PLAN_RE.search(ln):
            last_plan = line
            continue
        t = round(run.stamps[i] - run.lift, 3)
        m = sel = RX_SEL_RE.search(ln)
        if m and int(m.group(1)) in ids:
            rows.append({"line": line, "lift_rel": t, "kind": "l2g" if "routing to" in ln else "reroute", "cluster": int(m.group(1)),
                         "route_cluster": rx_route_cluster(run, line), "cause": m.group(6), "logged": site_lines(last_plan, line)})
            continue
        m = RX_ADOPT_RE.search(ln) or RX_DWELL_REMINT_RE.search(ln)
        if m:
            adopt = RX_ADOPT_RE.search(ln) is not None
            frm, to = (int(m.group(1)), int(m.group(2))) if adopt else (int(m.group(2)), int(m.group(1)))
            if to in ids:
                assert frm in ids, (line, frm, to)
                rows.append({"line": line, "lift_rel": t, "kind": "adopt" if adopt else "dwell_remint", "from": frm, "cluster": to,
                             "carried": int(m.group(3))})
            continue
        if not leaves:
            continue
        mu = RX_UNROUTABLE_RE.search(ln) or RX_DONE_CAUSE_RE.search(ln)
        if (sel or mu) and rx_route_cluster(run, line) in ids:
            outcome = "route" if sel else ("unroutable" if RX_UNROUTABLE_RE.search(ln) else "done")
            rows.append({"line": line, "lift_rel": t, "kind": "leave", "outcome": outcome,
                         "cluster": int(sel.group(1)) if sel else None, "route_cluster": rx_route_cluster(run, line),
                         "cause": sel.group(6) if sel else mu.group(1), "logged": site_lines(last_plan, line)})
            continue
        for kind, rx in (("visit", RX_VISIT_RE), ("unseen", RX_UNSEEN_RE), ("dwell_dissolved", RX_DWELL_ENDED_RE),
                         ("gain_exit", RX_GAIN_EXIT_RE)):
            mm = rx.search(ln)
            if mm and int(mm.group(1)) in ids:
                rows.append({"line": line, "lift_rel": t, "kind": kind, "cluster": int(mm.group(1))})
    close = next(i + 1 for i in range(backstop, len(run.lines)) if RX_CLOSE_RE.search(run.lines[i]))
    assert not any(LL.PLAN_RE.search(run.lines[i]) for i in range(backstop, close - 1)), "the closing line is the backstop's call"
    rows.append({"line": backstop, "lift_rel": round(run.stamps[backstop - 1] - run.lift, 3), "kind": "backstop", "cluster": lineage[-1],
                 "route_cluster": rx_route_cluster(run, backstop), "cause": RX_CLOSE_RE.search(run.lines[close - 1]).group(1),
                 "close_line": close, "logged": site_lines(last_plan, backstop + 1)})
    return {"lineage": list(lineage), "backstop_line": backstop, "rows": rows}


def rx_build(run: Run, name: str, brief: str, lineages, leaves: bool = False):
    fx = base_fixture(run, name, brief)
    fx["facts"] = {"reselect": {str(lin[-1]): rx_lineage(run, lin, bs, leaves) for lin, bs in lineages}}
    finish(fx, os.path.join(HERE, f"{name}.json"))


def build_h2b_r1_reselect(run):
    rx_build(run, "h2b_r1_reselect",
             f"RESELECT-EXIT, H2 #2 run 1 ({run.rid}): the RESELECT_CAP sequence of the slot lineage 1088 -> 1093 from 1088's first selection (L8800) to 1093's 'WARN: backstop' (L9491, lift+898.5) -- each selection with the route cluster it replaced, the cause the planner logged (RCAUSE) and the count-site lines it printed (GREF-b's / the brake's 'not counted', the backstop WARN); the adoption L8902 with its carried count. The re-selection at L9290 (lift+877.5, 'segment blocked ... on the final hop from node 15 to the goal') was counted: the second of the three that lifetime-skipped 1093 (retired backstop-skipped at L10339). Log-only (no grids).",
             [((1088, 1093), 9491)])


def build_h2b_r2_reselect(run):
    rx_build(run, "h2b_r2_reselect",
             f"RESELECT-EXIT, H2 #2 run 2 ({run.rid}): the RESELECT_CAP sequence of cluster 1015 (the obstacle_14 straddle) from its first selection (L8179, lift+741.9, 'target cluster 1017 dissolved or re-minted') to its 'WARN: backstop' (L8434, lift+765.6, the brake release of the route to 776 the FINAL ban of 1015's goal (19.70, -0.50, 2.30) re-ranked to) -- each selection with the route cluster it replaced, the cause the planner logged (RCAUSE) and the count-site lines it printed. The re-selection at L8296 ('segment blocked at cell (98, 0, 9) on the final hop from node 22 to the goal') was counted: the second of the three that lifetime-skipped 1015 (retired backstop-skipped at L9021). Log-only (no grids).",
             [((1015,), 8434)])


def build_h2c_r1_reselect(run):
    rx_build(run, "h2c_r1_reselect",
             f"RESELECT-LEAVE, H2 #3 run 1 ({run.rid}): the RESELECT_CAP sequences of 485 (L5285 -> 'WARN: backstop' L5516, lift+465.7), 750 (L6008 -> L7111, lift+617.5), 509 (L6867 -> L7201) and the lineage 119 -> 508 (L3947 -> L6492) -- every selection of the lineage with the route cluster it replaced, the cause the planner logged (RCAUSE) and the count-site lines it printed, every carry with its count, and every line that ENDED one of its routes: a LEAVE (a re-route to another cluster, Unroutable or DONE -- with its cause), a dwell's visit / unseen / dissolved end, a gain exit. The read (stage3e_result.json result.h2Read, N1): 485's two counted attempts were left by ring-only re-routes (L5350 Unroutable, L5441 to 119), 750's by TURNSTOP brake releases that chose other clusters (L6068 to 752, L6167 to 760); 509's L7114 and 119's L4043 leaves were blocked segments. Log-only (no grids).",
             [((485,), 5516), ((750,), 7111), ((509,), 7201), ((119, 508), 6492)], leaves=True)


def build_h2c_r2_reselect(run):
    rx_build(run, "h2c_r2_reselect",
             f"RESELECT-LEAVE, H2 #3 run 2 ({run.rid}): the RESELECT_CAP sequences of 783 (L5704 -> 'WARN: backstop' L7242, lift+654.1) and the lineage 823 -> 1043 -> 1044 (L5384 -> L7241, lift+654.1) -- every selection of the lineage with the route cluster it replaced, the cause the planner logged (RCAUSE) and the count-site lines it printed, every carry with its count, and every line that ENDED one of its routes: a LEAVE (a re-route to another cluster, Unroutable or DONE -- with its cause), a dwell's visit / unseen / dissolved end, a gain exit. The read (N1): 783's attempts L5734 / L5949 were left by TURNSTOP brake releases choosing 823 (L5801) and 433 (L6012); 823's L5384 attempt by a brake release choosing 819 (L5612), its L5801 attempt (adopted by 1043 at L5856, re-minted 1044 at L5918) ended UNSEEN (L5936). Both lifetime-skipped at lift+654.08 as flown. Log-only (no grids).",
             [((783,), 7242), ((823, 1043, 1044), 7241)], leaves=True)


GX_K = 3
GX_EXIT_RE = re.compile(r"\[AETHER\] GLOBAL \S+ LOCAL: gain recovered \S+ best feasible gain (\d+) \S+ (\d+) on (\d+) consecutive GLOBAL cycles "
                        r"\(\S+ (\d+)\), " + N + r" m from where this GLOBAL episode armed at \(" + N + ", " + N + ", " + N + r"\) \(\S+ " + N
                        + r" m\); route to cluster (\d+|none) dropped")
GX_BRAKE_RE = re.compile(r"\[AETHER\] GLOBAL: braking before turn \(v=" + N + r" m/s, head (\d+) at \(" + N + ", " + N + ", " + N + r"\), ([^,]+), ")
GX_RELEASE_RE = re.compile(r"\[AETHER\] GLOBAL: brake released after (\d+) cycles \(" + N + r" s\) \S+ (?:the [\d.]+ s bound \()?v=" + N + r" m/s")


def gx_plan_after(run: Run, line: int):
    return next(p for p in run.a.plans if p.line > line)


def gx_episode(run: Run, arm_line: int):
    assert L2G_RE.search(run.lines[arm_line - 1]), arm_line
    arm = gx_plan_after(run, arm_line)
    assert arm.mode == "Global" and arm.streak == GX_K, (arm_line, arm)
    lead = [p for p in run.a.plans if p.line < arm_line][-(GX_K - 1):]
    assert [p.mode for p in lead] == ["Local"] * (GX_K - 1), lead
    assert [p.streak for p in lead] == list(range(1, GX_K)), lead
    exit_line = next(i + 1 for i in range(arm_line, len(run.lines)) if GX_EXIT_RE.search(run.lines[i]))
    for i in range(arm_line, exit_line - 1):
        assert not (L2G_RE.search(run.lines[i]) or RX_ROUTE_OFF_RE.search(run.lines[i])), f"one episode: L{i + 1}"
    m = GX_EXIT_RE.search(run.lines[exit_line - 1])
    ex = gx_plan_after(run, exit_line)
    assert ex.mode == "Local", ex
    brakes = []
    for i in range(arm_line - 1, exit_line):
        b = GX_BRAKE_RE.search(run.lines[i])
        if not b:
            continue
        rel = next(j + 1 for j in range(i + 1, exit_line) if GX_RELEASE_RE.search(run.lines[j]))
        r = GX_RELEASE_RE.search(run.lines[rel - 1])
        brakes.append({"line": i + 1, "v": float(b.group(1)), "head": int(b.group(2)), "source": b.group(6),
                       "first_plan_line": gx_plan_after(run, i + 1).line, "release_line": rel, "release_cycles": int(r.group(1)),
                       "release_v": float(r.group(3)), "release_plan_line": gx_plan_after(run, rel).line})
    return {"arm_line": arm_line, "arm_plan_line": arm.line, "lead_lines": [p.line for p in lead], "exit_line": exit_line,
            "exit_plan_line": ex.line, "arm_lift_rel": round(run.stamps[arm_line - 1] - run.lift, 3),
            "exit_lift_rel": round(run.stamps[exit_line - 1] - run.lift, 3),
            "cluster": None if m.group(10) == "none" else int(m.group(10)),
            "logged": {"gain": int(m.group(1)), "threshold": int(m.group(2)), "run": int(m.group(3)), "k_exit": int(m.group(4)),
                       "displacement": float(m.group(5)), "armed_at": [float(m.group(k)) for k in (6, 7, 8)], "min_m": float(m.group(9))},
            "exit_text": rx_text(run.lines[exit_line - 1]), "brakes": brakes}


def gx_build(run: Run, name: str, brief: str, arm_lines):
    fx = base_fixture(run, name, brief)
    eps = [gx_episode(run, a) for a in arm_lines]
    for ep in eps:
        fx["cycles"] += run.cycles(ep["lead_lines"][0], ep["exit_plan_line"], with_odom=False)
    fx["facts"] = {"gexit": eps}
    finish(fx, os.path.join(HERE, f"{name}.json"))
    for ep in eps:
        print(f"  episode L{ep['arm_line']} -> exit L{ep['exit_line']} ({ep['logged']['displacement']} m, run {ep['logged']['run']}), "
              f"brakes {[(b['line'], b['release_line'], b['release_cycles']) for b in ep['brakes']]}")


def build_h2c_r1_gexit(run):
    gx_build(run, "h2c_r1_gexit",
             f"GEXIT-5M, H2 #3 run 1 ({run.rid}): the two S3-7 gain exits SHORT of 5 m the read's table names -- L1043 -> 'GLOBAL -> LOCAL: gain recovered' L1094 (2.52 m from where the episode armed; a TURNSTOP route-start brake L1044 held 6 cycles, released L1066) and L4686 -> L4723 (3.28 m; no brake) -- each episode's Plan cycles from the K - 1 LOCAL cycles that built the gate's streak to the exit cycle's Plan line, the gate line, the exit line's logged evidence (gain, run, displacement, arming pose, minimum) and every brake inside it (first cycle, release line / count / speed, release cycle). Log-only + cycles (no grids, no graph).",
             [1043, 4686])


def build_h2c_r2_gexit(run):
    gx_build(run, "h2c_r2_gexit",
             f"GEXIT-5M, H2 #3 run 2 ({run.rid}): the three S3-7 gain exits SHORT of 5 m the read's table names -- L2987 -> 'GLOBAL -> LOCAL: gain recovered' L3045 (2.77 m from where the episode armed; a TURNSTOP route-start brake L2988 held 7 cycles, released L3013), L3806 -> L3862 (3.57 m; a new-head brake L3826 after node 28's FINAL ban, 4 cycles, released L3842) and L4105 -> L4144 (2.57 m; no brake) -- each episode's Plan cycles from the K - 1 LOCAL cycles that built the gate's streak to the exit cycle's Plan line, the gate line, the exit line's logged evidence (gain, run, displacement, arming pose, minimum) and every brake inside it (first cycle, release line / count / speed, release cycle). Log-only + cycles (no grids, no graph).",
             [2987, 3806, 4105])


def build_h1b_r1_unobs(run):
    vw_build(run, "h1b_r1_unobs",
             f"UNOBS NEGATIVE, H1b run 1 ({run.rid}): the composite last-known map at the LOCAL -> GLOBAL ranking L1124 (lift+68.9) -- the UNOBS review's PHANTOM: a 26-cell cluster on the north wall at world (-17.60, 18.18) (map x -77..-76, y 90: the wall's skin at y 89 OCCUPIED, the room at y 88 FREE, the wall behind UNKNOWN), labelled residue by the reviewed rule outside every census-flagged region; the graph replayed from the log.",
             VW_WORLD_M,
             [("phantom", vw_plan_after(run, 1124), [])])


def build_h1bp_r1_unobs(run):
    vw_build(run, "h1bp_r1_unobs",
             f"UNOBS NEGATIVE, H1b' run 1 ({run.rid}): the composite last-known map at the LOCAL -> GLOBAL ranking L2737 (lift+245.0) -- the UNOBS review's PHANTOM: a 39-cell cluster on obstacle_18's east face at world (0.73, -11.17) (map x 16, y -56..-54: the face's skin at x 17 OCCUPIED, the room at x 18 FREE, the box behind UNKNOWN), labelled residue by the reviewed rule outside every census-flagged region; the graph replayed from the log.",
             VW_WORLD_M,
             [("phantom", vw_plan_after(run, 2737), [])])


VW_ARRIVED_RE = re.compile(r"\[AETHER\] GLOBAL: arrived at cluster (\d+)")
VW_DONE_RE = re.compile(r"\[AETHER\] (?:GLOBAL|LOCAL) \S+ DONE: ")
VW_ADOPT_RE = re.compile(r"\[AETHER\] GLOBAL: successor adopted: cluster (\d+) \S+ cluster (\d+)")
VW_BRAKE_RE = re.compile(r"\[AETHER\] GLOBAL: braking before turn")


def vw_seq_build(run: Run, name: str, brief: str, windows):
    fx = base_fixture(run, name, brief)
    last = max(w[2] for w in windows)
    nodes = vw_graph_nodes(run, last + 1)
    pos = {n["id"]: n["pos"] for n in nodes}
    edges = [[n["joined"], n["id"]] for n in nodes if n["joined"] is not None]
    for e in gb_route_edges(run, nodes, last):
        if all(i in pos for i in e) and list(e) not in edges and [e[1], e[0]] not in edges:
            edges.append(list(e))
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND),
                   "nodes": [{k: n[k] for k in ("id", "pos", "line", "t_rel", "grid")} for n in nodes], "edges": edges}
    facts = {"windows": {}}
    for prefix, lo_line, hi_line, roi_m in windows:
        lo, hi = gm_roi((roi_m[0][0], roi_m[0][1], VW_ROI_Z[0] * RES), (roi_m[1][0], roi_m[1][1], (VW_ROI_Z[1] + 1) * RES))
        comp = Composite(run, (lo, hi))
        lines = sorted(p.line for p in run.a.plans if lo_line <= p.line <= hi_line and p.line in run.plan_target)
        prev = None
        stamps = {}
        for ln in lines:
            k, clean = run.cycle_grid_after(ln)
            states = comp.advance(k)
            fx["grids"].append(vw_entry(f"{prefix}_L{ln}", k, run, lo, hi, states, prev))
            prev = states
            st = ts_cloud_stamp(run, ln)
            stamps[f"L{ln}"] = st[0]
        fx["cycles"] += run.cycles(lo_line, hi_line)
        ev = []
        for i in range(lo_line - 1, hi_line):
            ln, t = run.lines[i], run.rel(run.stamps[i])
            for kind, rx in (("arrived", VW_ARRIVED_RE), ("selection", RS_SEL_RE), ("adopted", VW_ADOPT_RE), ("brake", VW_BRAKE_RE),
                             ("banned", GM_BANNED_RE), ("retired", RETIRED_RE), ("done", VW_DONE_RE)):
                m = rx.search(ln)
                if m:
                    ev.append({"line": i + 1, "t_rel": t, "kind": kind, "text": ln.split("[AETHER] ", 1)[-1][:160]})
                    break
        fx["events"] += ev
        flips = sum(1 for a, b in zip(lines, lines[1:]) if plan_at(run, a).mode != plan_at(run, b).mode)
        facts["windows"][prefix] = {"lo": lo_line, "hi": hi_line, "lines": lines, "stamps": stamps, "roi_cells": {"lo": lo, "hi": hi},
                                    "flight": {"arrivals": sum(1 for e in ev if e["kind"] == "arrived"), "mode_flips": flips,
                                               "selections": sum(1 for e in ev if e["kind"] == "selection"),
                                               "bans": sum(1 for e in ev if e["kind"] == "banned"),
                                               "brakes": sum(1 for e in ev if e["kind"] == "brake")}}
        print(f"  window {prefix}: {len(lines)} cycles, flight {facts['windows'][prefix]['flight']}")
    fx["facts"] = facts
    finish(fx, os.path.join(HERE, f"{name}.json"))


def build_h1bpp_r1_dwell(run):
    vw_seq_build(run, "h1bpp_r1_dwell",
                 f"S3-8 dwell replays, H1b'' run 1 ({run.rid}): every Plan cycle with its cloud stamp and composite last-known map (window + world memory over an ROI round the pocket) of L4870-L5025 -- cluster 985's pocket re-minting 985 -> 988 while the parent ARRIVES 6 times and flips 12 times in 9.3 s (each arrival a selection whose goal the drone already stood within arrival_radius of; a 3-hop GMARGIN detour to node 37, banned FINAL) until DONE at L5022 -- and of L3030-L3075 (754 -> 761, two trivial arrivals).",
                 [("p985", 4864, 5025, ((1.5, -25.0), (19.5, -9.0))),
                  ("p754", 3030, 3075, ((-14.0, -24.0), (2.0, -8.0)))])


HD_HALF_M = 21.0
HD_WALL_M = 18.3
HD_UNOBS_LABEL_RE = re.compile(r"\[AETHER\] UNOBS: cluster (\d+) is unobservable residue \S+ (\d+) cells, centroid \(" + N + ", " + N + ", " + N
                               + r"\), box \(" + N + ", " + N + ", " + N + r"\)\.\.\(" + N + ", " + N + ", " + N + r"\)")
HD_UNOBS_RELEASE_RE = re.compile(r"\[AETHER\] UNOBS: residue cluster (\d+) released \S+ its search box changed: (.*?) \S+ back in the live set")
HD_DONE_RE = re.compile(r"\[AETHER\] \S+ \S+ DONE: ")
HD_RANK_RE = re.compile(r"\[AETHER\] (?:LOCAL \S+ GLOBAL: streak|GLOBAL: route invalidated \S+ re-routed|WARN: low-gain streak|"
                        r"WARN: GLOBAL re-route unroutable|\S+ \S+ DONE: |GLOBAL: brake re-selection|GLOBAL: arrived at cluster \d+ at its "
                        r"selection|cluster retired: |UNOBS: |GLOBAL: cluster \d+ (?:ring|ban)-blocked|GLOBAL: cluster \d+ approach and "
                        r"fallbacks shell-blocked|GLOBAL: route start by total cost)")


def hd_events(run: Run, lo: int, hi: int, extra=()):
    ev = []
    for i in sorted(set(range(lo - 1, hi)) | {x - 1 for x in extra}):
        ln, t = run.lines[i], run.rel(run.stamps[i])
        for kind, rx in (("unobs_label", HD_UNOBS_LABEL_RE), ("unobs_release", HD_UNOBS_RELEASE_RE), ("recenter", RECENTER_RE),
                         ("retired", RETIRED_RE), ("done", HD_DONE_RE)):
            if rx.search(ln):
                ev.append({"line": i + 1, "t_rel": t, "kind": kind, "text": ln.split("[AETHER] ", 1)[-1][:240]})
                break
    return ev


def hd_build(run: Run, name: str, brief: str, cluster: int, lo_line: int, hi_line: int, done_line=None, node_gaps=False):
    label = next((i + 1, HD_UNOBS_LABEL_RE.search(ln)) for i, ln in enumerate(run.lines)
                 if HD_UNOBS_LABEL_RE.search(ln) and int(HD_UNOBS_LABEL_RE.search(ln).group(1)) == cluster)
    lab_line, m = label
    centroid = [float(m.group(k)) for k in (3, 4, 5)]
    box = [[float(m.group(k)) for k in (6, 7, 8)], [float(m.group(k)) for k in (9, 10, 11)]]
    release = next(((i + 1, HD_UNOBS_RELEASE_RE.search(ln).group(2)) for i, ln in enumerate(run.lines)
                    if HD_UNOBS_RELEASE_RE.search(ln) and int(HD_UNOBS_RELEASE_RE.search(ln).group(1)) == cluster), None)
    retired = next(((i + 1, RETIRED_RE.search(ln).group(1)) for i, ln in enumerate(run.lines)
                    if RETIRED_RE.search(ln) and int(RETIRED_RE.search(ln).group(6)) == cluster), None)
    wall = [[-HD_WALL_M - run.offset[a] - 1.0 for a in range(2)], [HD_WALL_M - run.offset[a] + 1.0 for a in range(2)]]
    roi_lo_m = [max(centroid[a] - HD_HALF_M, wall[0][a]) for a in range(2)]
    roi_hi_m = [min(centroid[a] + HD_HALF_M, wall[1][a]) for a in range(2)]
    lo, hi = gm_roi((roi_lo_m[0], roi_lo_m[1], VW_ROI_Z[0] * RES), (roi_hi_m[0], roi_hi_m[1], (VW_ROI_Z[1] + 1) * RES))
    comp = Composite(run, (lo, hi))
    lines = sorted(p.line for p in run.a.plans if lo_line <= p.line <= hi_line and p.line in run.plan_target)
    assert all(run.cycle_grid_after(ln)[1] for ln in lines), "each grid is its cycle's post-insert state"
    prev_line = max(p.line for p in run.a.plans if p.line < lines[0] and p.line in run.plan_target)
    k_prev = run.cycle_grid_after(prev_line)[0]
    fx = base_fixture(run, name, brief)
    start = comp.advance(k_prev)
    fx["grids"].append(vw_entry("start", k_prev, run, lo, hi, start, None))
    prev = start
    stamps, windows = {}, {}
    for ln in lines:
        k = run.cycle_grid_after(ln)[0]
        e, states = grid_entry(run, f"L{ln}", k, roi=(lo, hi), base=prev)
        fx["grids"].append(e)
        prev = states
        comp.advance(k)
        st = ts_cloud_stamp(run, ln)
        if stamps and st[0] <= max(stamps.values()):
            st = ts_cloud_stamp(run, ln, after=max(stamps.values()))
        assert st is not None and st[1] < 0.03, (ln, st)
        stamps[f"L{ln}"] = st[0]
        windows[f"L{ln}"] = e["origin_voxel"]
    assert all(stamps[f"L{a}"] < stamps[f"L{b}"] for a, b in zip(lines, lines[1:])), "cloud stamps increase"
    ranked = set()
    for i in range(prev_line, lines[-1]):
        if HD_RANK_RE.search(run.lines[i]):
            ranked.add(vw_plan_after(run, i + 1))
    ranked |= {ln for ln in lines if plan_at(run, ln).mode == "Done"}
    facts = {"cluster": cluster, "label": {"line": lab_line, "t_rel": run.rel(run.stamps[lab_line - 1]), "lift_rel": round(run.stamps[lab_line - 1] - run.lift, 2),
                                           "centroid": centroid, "box": box},
             "release": None if release is None else {"line": release[0], "t_rel": run.rel(run.stamps[release[0] - 1]),
                                                       "lift_rel": round(run.stamps[release[0] - 1] - run.lift, 2), "why": release[1]},
             "retired": None if retired is None else {"line": retired[0], "lift_rel": round(run.stamps[retired[0] - 1] - run.lift, 2), "reason": retired[1]},
             "lines": lines, "rank_lines": sorted(x for x in ranked if x in set(lines)), "stamps": stamps, "start_window": list(run.grid(k_prev)[1]), "start_line": prev_line,
             "drone": {f"L{ln}": list(plan_at(run, ln).pos) for ln in lines}, "roi_cells": {"lo": lo, "hi": hi},
             "roi_map_m": {"lo": [round(v, 2) for v in roi_lo_m], "hi": [round(v, 2) for v in roi_hi_m]}}
    extra = [lab_line] + ([release[0]] if release else []) + ([retired[0]] if retired else [])
    if done_line is not None:
        dplan = vw_plan_after(run, done_line)
        kd = run.cycle_grid_after(dplan)[0]
        dstates = comp.advance(kd)
        fx["grids"].append(vw_entry("done", kd, run, lo, hi, dstates, prev))
        dst = ts_cloud_stamp(run, dplan)
        facts["done"] = {"line": done_line, "plan_line": dplan, "window": list(run.grid(kd)[1]), "stamp": dst[0],
                         "drone": list(plan_at(run, dplan).pos), "lift_rel": round(run.stamps[done_line - 1] - run.lift, 2),
                         "text": run.lines[done_line - 1].split("[AETHER] ", 1)[-1][:240]}
        extra.append(done_line)
    last = max([hi_line] + ([done_line] if done_line else []))
    gaps = [] if node_gaps else None
    nodes = vw_graph_nodes(run, last + 1, gaps)
    if gaps:
        facts["node_gaps"] = gaps
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND),
                   "nodes": [{k: n[k] for k in ("id", "pos", "line", "t_rel", "grid")} for n in nodes], "edges": []}
    fx["cycles"] = run.cycles(lo_line, hi_line, with_odom=False)
    fx["events"] = hd_events(run, lo_line, hi_line, extra)
    fx["facts"] = facts
    print(f"  {name}: cluster {cluster} label L{lab_line} release {release} retired {retired}; {len(lines)} cycles; ROI {lo}..{hi}")
    finish(fx, os.path.join(HERE, f"{name}.json"))


def build_h2r2_hold_324(run):
    hd_build(run, "h2r2_hold_324",
             f"UNOBS-HOLD, H2 run 2 ({run.rid}): cluster 324 (a hole in obstacle_11's east face; 26 cells) labelled residue at L1441 (lift+97.9) and released at L1968 (lift+151.4) ONLY because a member left the window (MemberOutOfWindow) -- the last-known map (window + world memory) over a 21 m ROI round it before L1429, then every Plan cycle L1429-L2095 as its published window (delta-encoded) with its cloud stamp (past L2019 / L2072, where the obstacle_11 / part_v_n gap reopens: a pose in it images the hole's face); the graph nodes replayed from the log.",
             324, 1429, 2095)


def build_h2r2_hold_679(run):
    hd_build(run, "h2r2_hold_679",
             f"UNOBS-HOLD, H2 run 2 ({run.rid}): cluster 679 (the 0.549 m part_v_s / obstacle_10 slot, the census's flagged (5.7, 11.9) region; 52 cells) labelled residue at L3739 (lift+327.5), released at L4151 (lift+368.5) ONLY because a member left the window (the recentre on (11.18, -0.94) at L4128: MemberOutOfWindow), retired shell-blocked at L5071 (lift+453.2) and counted retired at the DONE entry L7749 -- the last-known map over a 21 m ROI round it before L3728, then every Plan cycle L3728-L4170 as its published window (delta-encoded) with its cloud stamp, and the last-known map at the DONE entry (\"done\", its window in facts.done); the graph nodes replayed from the log.",
             679, 3728, 4170, done_line=7749)


def build_h2b_r2_slice(run):
    hd_build(run, "h2b_r2_slice",
             f"UNOBS-SLICE, H2 #2 run 2 ({run.rid}): the slot clusters 1012 (13 cells) and 1014 (39 cells; the 0.549 m part_v_s / obstacle_10 slot, the census's flagged (5.7, 11.9) region) labelled residue at L7992 / L7993 (lift+722.7) and HELD through the DONE entries (L9022, L9176) -- re-proved about every 2 s (RESIDUE_RECHECK_NS) while the slot's search box kept weakening: the flight's 26 planning cycles over 100 ms (lift+722.95 .. +872.68, 255-283 ms each: diagnostics cycle_time_ms) -- the last-known map over a 21 m ROI round 1014 before L7982, then every Plan cycle L7982-L9425 as its published window (delta-encoded) with its cloud stamp; the graph nodes replayed from the log.",
             1014, 7982, 9425, node_gaps=True)


SK_DWELL_RE = re.compile(r"\[AETHER\] GLOBAL: arrived at cluster (\d+) \S+ dwelling [\d.]+ s at the goal \(" + N + ", " + N + ", " + N
                         + r"\) facing the cluster \(centroid \(" + N + ", " + N + ", " + N + r"\)\)")
SK_UNSEEN_RE = re.compile(r"\[AETHER\] GLOBAL: dwell at cluster (\d+) unseen after ([\d.]+) s \((\d+) cycles\)")
SK_TRAIL_RE = re.compile(r"\[AETHER\] UNOBS: cluster (\d+) (observable|in doubt) \S+ (.*?) \S+ stays a cluster")
SK_WITNESS_RE = re.compile(r"a pose at \(" + N + ", " + N + ", " + N + r"\) images its UNKNOWN face \((-?\d+), (-?\d+), (-?\d+)\)->\((-?\d+), "
                           r"(-?\d+), (-?\d+)\)(?: through its OCCUPIED front voxel \((-?\d+), (-?\d+), (-?\d+)\))?")
SK_DONE_RE = re.compile(r"\[AETHER\] \S+ \S+ DONE: .*?\(live=(\d+) retired=(\d+)\)")
SK_STALL_RE = re.compile(r"\[AETHER\] LEDGER: region at \(" + N + ", " + N + ", " + N + r"\) \S+ stall (\d+) of (\d+) since its last arrival \(cluster (\d+)")


def sk_line(run: Run, rx, lo: int, hi: int, cluster=None, group=1):
    for i in range(lo - 1, min(hi, len(run.lines))):
        m = rx.search(run.lines[i])
        if m and (cluster is None or int(m.group(group)) == cluster):
            return i + 1, m
    return None


def sk_build(run: Run, name: str, brief: str, cluster: int, lo_line: int, hi_line: int, done_line=None, arrival=None,
             verdict_required=True):
    arr = sk_line(run, SK_DWELL_RE, lo_line, hi_line, cluster if arrival is None else arrival)
    assert arr is not None, (name, "no arrival")
    arr_line, am = arr
    goal = [float(am.group(k)) for k in (2, 3, 4)]
    centroid = [float(am.group(k)) for k in (5, 6, 7)]
    un = sk_line(run, SK_UNSEEN_RE, arr_line, hi_line, cluster)
    assert un is not None, (name, "no unseen end")
    un_line, um = un
    stall = sk_line(run, SK_STALL_RE, un_line, hi_line, cluster, group=6)
    tr = sk_line(run, SK_TRAIL_RE, un_line, hi_line, cluster)
    assert tr is not None or not verdict_required, (name, "no trail verdict after the dwell")
    member = None
    if tr is None:
        tr_line, verdict = None, None
    else:
        tr_line, tm = tr
        verdict = {"line": tr_line, "kind": tm.group(2), "text": run.lines[tr_line - 1].split("[AETHER] ", 1)[-1][:300],
                   "plan_line": vw_plan_after(run, tr_line)}
        if tm.group(2) == "observable":
            w = SK_WITNESS_RE.search(tm.group(3))
            assert w is not None, tm.group(3)
            verdict["pose"] = [float(w.group(k)) for k in (1, 2, 3)]
            verdict["f"] = [int(w.group(k)) for k in (4, 5, 6)]
            verdict["u"] = [int(w.group(k)) for k in (7, 8, 9)]
            verdict["front"] = None if w.group(10) is None else [int(w.group(k)) for k in (10, 11, 12)]
            member = verdict["f"] if arrival is None else None
        else:
            verdict["reason"] = tm.group(3)
    retired = sk_line(run, RETIRED_RE, un_line, hi_line, cluster, group=6)
    wall = [[-HD_WALL_M - run.offset[a] - 1.0 for a in range(2)], [HD_WALL_M - run.offset[a] + 1.0 for a in range(2)]]
    roi_lo_m = [max(centroid[a] - HD_HALF_M, wall[0][a]) for a in range(2)]
    roi_hi_m = [min(centroid[a] + HD_HALF_M, wall[1][a]) for a in range(2)]
    lo, hi = gm_roi((roi_lo_m[0], roi_lo_m[1], VW_ROI_Z[0] * RES), (roi_hi_m[0], roi_hi_m[1], (VW_ROI_Z[1] + 1) * RES))
    comp = Composite(run, (lo, hi))
    lines = sorted(p.line for p in run.a.plans if lo_line <= p.line <= hi_line and p.line in run.plan_target)
    assert all(run.cycle_grid_after(ln)[1] for ln in lines), "each grid is its cycle's post-insert state"
    prev_line = max(p.line for p in run.a.plans if p.line < lines[0] and p.line in run.plan_target)
    k_prev = run.cycle_grid_after(prev_line)[0]
    fx = base_fixture(run, name, brief)
    start = comp.advance(k_prev)
    fx["grids"].append(vw_entry("start", k_prev, run, lo, hi, start, None))
    prev = start
    stamps = {}
    for ln in lines:
        k = run.cycle_grid_after(ln)[0]
        e, states = grid_entry(run, f"L{ln}", k, roi=(lo, hi), base=prev)
        fx["grids"].append(e)
        prev = states
        comp.advance(k)
        st = ts_cloud_stamp(run, ln)
        if stamps and st[0] <= max(stamps.values()):
            st = ts_cloud_stamp(run, ln, after=max(stamps.values()))
        assert st is not None and st[1] < 0.03, (ln, st)
        stamps[f"L{ln}"] = st[0]
    assert all(stamps[f"L{a}"] < stamps[f"L{b}"] for a, b in zip(lines, lines[1:])), "cloud stamps increase"
    ranked = set()
    for i in range(prev_line, lines[-1]):
        if HD_RANK_RE.search(run.lines[i]):
            ranked.add(vw_plan_after(run, i + 1))
    ranked |= {ln for ln in lines if plan_at(run, ln).mode == "Done"}
    lift = lambda ln: round(run.stamps[ln - 1] - run.lift, 2)  # noqa: E731
    facts = {"cluster": cluster, "centroid": centroid, "member": member,
             "dwell": {"line": arr_line, "plan_line": vw_plan_after(run, arr_line), "lift_rel": lift(arr_line), "goal": goal,
                       "centroid": centroid, "at_selection": False},
             "unseen": {"line": un_line, "plan_line": vw_plan_after(run, un_line), "lift_rel": lift(un_line),
                        "waited_s": float(um.group(2)), "cycles": int(um.group(3)),
                        "text": run.lines[un_line - 1].split("[AETHER] ", 1)[-1][:300],
                        "stall_line": None if stall is None else stall[0],
                        "stall_anchor": None if stall is None else [float(stall[1].group(k)) for k in (1, 2, 3)]},
             "verdict": verdict,
             "retired": None if retired is None else {"line": retired[0], "plan_line": vw_plan_after(run, retired[0]),
                                                      "lift_rel": lift(retired[0]), "reason": retired[1].group(1)},
             "lines": lines, "rank_lines": sorted(x for x in ranked if x in set(lines)), "stamps": stamps,
             "start_window": list(run.grid(k_prev)[1]), "start_line": prev_line,
             "drone": {f"L{ln}": list(plan_at(run, ln).pos) for ln in lines}, "roi_cells": {"lo": lo, "hi": hi},
             "roi_map_m": {"lo": [round(v, 2) for v in roi_lo_m], "hi": [round(v, 2) for v in roi_hi_m]}}
    if arrival is not None:
        facts["dwell"]["cluster"] = arrival
    extra = [arr_line, un_line] + ([tr_line] if tr_line else []) + ([stall[0]] if stall else []) + ([retired[0]] if retired else [])
    if done_line is not None:
        dm = SK_DONE_RE.search(run.lines[done_line - 1])
        assert dm is not None, run.lines[done_line - 1]
        dplan = vw_plan_after(run, done_line)
        assert dplan in lines, (dplan, lines[-1])
        facts["done"] = {"line": done_line, "plan_line": dplan, "live": int(dm.group(1)), "retired": int(dm.group(2)),
                         "lift_rel": lift(done_line), "text": run.lines[done_line - 1].split("[AETHER] ", 1)[-1][:300]}
        extra.append(done_line)
    nodes = vw_graph_nodes(run, lines[-1] + 1)
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND),
                   "nodes": [{k: n[k] for k in ("id", "pos", "line", "t_rel", "grid")} for n in nodes], "edges": []}
    fx["cycles"] = run.cycles(lo_line, hi_line, with_odom=True)
    ev = hd_events(run, lo_line, hi_line, extra)
    known = {e["line"] for e in ev}
    for ln in sorted(set(extra)):
        if ln not in known:
            ev.append({"line": ln, "t_rel": run.rel(run.stamps[ln - 1]), "kind": "skin", "text": run.lines[ln - 1].split("[AETHER] ", 1)[-1][:240]})
    fx["events"] = sorted(ev, key=lambda e: e["line"])
    fx["facts"] = facts
    print(f"  {name}: cluster {cluster} dwell L{arr_line} unseen L{un_line} verdict L{tr_line} ({verdict and verdict['kind']}) retired "
          f"{facts['retired']}; {len(lines)} cycles; ROI {lo}..{hi}")
    finish(fx, os.path.join(HERE, f"{name}.json"))


def build_h2d_r1_skin(run):
    sk_build(run, "h2d_r1_skin",
             f"SKIN, H2 #4 run 1 ({run.rid}): cluster 993 (the obstacle_12 SLAB -- 39 FREE members 0.105 m inside the solid's south face) from its arrival (L8268, lift+765.9) through its dwell, UNSEEN at its bound (L8307, lift+771.1: a member in the camera's view on 0 of 15 cycles), the first refresh after it (L8320, lift+772.3: its only witness through its OCCUPIED front voxel (81, -9, 8) -- THE RAY (b)), its out-of-view retirement (L8363, lift+775.6) and the DONE entry (L8398, live 1 retired 1) -- the last-known map (window + world memory) over a 21 m ROI round it before L8262, then every Plan cycle L8262-L8401 as its published window (delta-encoded) with its cloud stamp and odom yaw; the graph nodes replayed from the log.",
             993, 8262, 8401, done_line=8398)


def build_h2d_r1_skin986(run):
    sk_build(run, "h2d_r1_skin986",
             f"SKIN negative pin, H2 #4 run 1 ({run.rid}): cluster 986 from its arrival (L7033) through its dwell, UNSEEN at its bound (L7075, lift+643.9), to the first refresh after it (L7087: observable by a DIRECT witness at (-6.10, 4.50, 1.10), face (-31, 19, 5)->(-31, 18, 5) -- no front voxel) -- the last-known map over a 21 m ROI round it before L7027, then every Plan cycle L7027-L7091 as its published window with its cloud stamp and odom yaw; the graph nodes replayed from the log.",
             986, 7027, 7091)


def build_h2c_r2_skin1044(run):
    sk_build(run, "h2c_r2_skin1044",
             f"SKIN-V negative pin, H2 #3 run 2 ({run.rid}): the lineage 1043 -> 1044 (H2 #3's A-failing RESELECT_CAP site) from the arrival at 1043 (L5896) through the dwell, carried onto 1044 at the re-mint (L5918) and UNSEEN at its bound (L5936), to the first refresh after it (L5947: observable by a DIRECT witness at (19.70, 13.70, 1.10), face (97, 64, 5)->(96, 64, 5)) -- the last-known map over a 21 m ROI round it before L5890, then every Plan cycle L5890-L5950 as its published window with its cloud stamp and odom yaw; the graph nodes replayed from the log.",
             1044, 5890, 5950, arrival=1043)


def build_h2c_r2_skin1045(run):
    sk_build(run, "h2c_r2_skin1045",
             f"SKIN-V negative pin, H2 #3 run 2 ({run.rid}): cluster 1045 from its arrival at the VIS viewpoint (-7.10, -0.10, 2.50) (L6336) through its dwell, UNSEEN at its bound (L6375), to L6390 (its next trail line, L6567, lies beyond the cut) -- the last-known map over a 21 m ROI round it before L6330, then every Plan cycle L6330-L6390 as its published window with its cloud stamp and odom yaw; the graph nodes replayed from the log.",
             1045, 6330, 6390, verdict_required=False)


CB_GRAPH_LINE_RE = re.compile(r"\[AETHER\] graph ")


def build_h2d_r2_chain(run):
    lo_line, hi_line = 3780, 4047
    lines = sorted(p.line for p in run.a.plans if lo_line <= p.line <= hi_line and p.line in run.plan_target)
    assert all(run.cycle_grid_after(ln)[1] for ln in lines), "each grid is its cycle's post-insert state"
    prev_line = max(p.line for p in run.a.plans if p.line < lines[0] and p.line in run.plan_target)
    ks = [run.cycle_grid_after(ln)[0] for ln in lines]
    ovs = [run.grid(k)[1] for k in ks]
    lo = [min(o[0] for o in ovs), min(o[1] for o in ovs), VW_ROI_Z[0]]
    hi = [max(o[0] for o in ovs) + DIMS[0] - 1, max(o[1] for o in ovs) + DIMS[1] - 1, VW_ROI_Z[1]]
    fx = base_fixture(run, "h2d_r2_chain",
                      f"CHAIN-BRIDGE, H2 #4 run 2 ({run.rid}): the S3-1 flown chain's break inside SOUTH -- node 31 minted at L3785 with "
                      "its attachment 18 (HUB) visible (the flown edge 18-31), crumbs 32 (L3823) / 33 (L3833) / 34 (L3922), the waits on "
                      "33 (L3839, 9 cycles) and on 34 (L3927, 10 cycles; crumb 34 minted already out of the drone's sight round "
                      "obstacle_18's north-east corner), node 35 minted DURING that wait out of 34's sight (L3969: '34-35 blocked' at "
                      "once, the silent chain break) and node 36 (L4047: '31-36 blocked') -- every Plan cycle L3780-L4047 as its "
                      "published window (one ROI: the cut's windows' union, z 0-4.6 m; delta-encoded) with the graph nodes 0-30 "
                      "replayed from the log, their crumb joins, the attachment at the cut's start and every planner 'graph' line "
                      "the cut's cycles printed.")
    prev = None
    windows = {}
    for ln, k in zip(lines, ks):
        e, states = grid_entry(run, f"L{ln}", k, roi=(lo, hi), base=prev)
        fx["grids"].append(e)
        prev = states
        windows[f"L{ln}"] = e["origin_voxel"]
    nodes = vw_graph_nodes(run, lo_line)
    assert [n["id"] for n in nodes] == list(range(len(nodes))), "ids 0..n-1"
    fx["graph"] = {"node_spacing": NODE_SPACING, "edge_max_length": EDGE_MAX, "flight_band": list(BAND),
                   "nodes": [{k: n[k] for k in ("id", "pos", "line", "t_rel", "grid")} for n in nodes],
                   "edges": [[n["joined"], n["id"]] for n in nodes if n["joined"] is not None]}
    later = [n for n in vw_graph_nodes(run, hi_line + 1) if n["id"] >= len(nodes)]
    plan_set = set(lines)
    glines = []
    for i in range(prev_line, hi_line):
        ln = run.lines[i]
        if CB_GRAPH_LINE_RE.search(ln):
            plan = next(p for p in lines if p > i + 1)
            assert plan in plan_set
            glines.append({"line": i + 1, "plan_line": plan, "text": "[AETHER] " + ln.split("[AETHER] ", 1)[1]})
    start = plan_at(run, prev_line)
    lift = lambda ln: round(run.stamps[ln - 1] - run.lift, 2)  # noqa: E731
    fx["cycles"] = run.cycles(lo_line, hi_line, with_odom=False)
    fx["facts"] = {
        "lines": lines, "start_line": prev_line,
        "attach": {"node": 18, "last_visible": list(start.pos), "last_clear": list(start.pos), "line": prev_line,
                   "basis": "the H2 #4 read's track_pose replay (stage3f/h2_read/graph_replay_r2.out, from crumb 30 at "
                            "L3454): re-attached to node 18 at L3698, then 18 visible and clear from every Plan pose "
                            "L3703-L3780"},
        "nodes_after": [{k: n[k] for k in ("id", "pos", "line", "grid")} for n in later],
        "graph_lines": glines,
        "gap": {"node": 35, "attached": 34, "plan_line": 3969, "lift_rel": lift(3969)},
        "bridge_probe": {"grid_line": 3969, "one_waypoint_bridges": 224, "example": [4.2, -10.3, 1.6],
                         "basis": "the H2 #4 read's bridge_probe.py (stage3f/h2_read): cell-centre waypoints FREE, in "
                                  "band, no non-FREE within Chebyshev 2, >= 1 m from both nodes, each leg the crumb-join "
                                  "predicate both ways (the pilot's rule, every cell it reads observed FREE)"},
        "windows": windows, "roi_cells": {"lo": lo, "hi": hi}}
    print(f"  h2d_r2_chain: {len(lines)} cycles L{lines[0]}-L{lines[-1]}; nodes 0-{len(nodes) - 1} + later "
          f"{[(n['id'], n['line']) for n in later]}; {len(glines)} graph lines; ROI {lo}..{hi}")
    finish(fx, os.path.join(HERE, "h2d_r2_chain.json"))


def build_p1e_s43b_done_gate(run):
    vw_build(run, "p1e_s43b_done_gate",
             f"JOIN-SPLIT, {run.rid}: the composite last-known map (window + world memory) at the DONE entry "
             "(L4586, 310 s after liftoff, 35 %: live = retired = 7, every one retired shell-blocked from crumb 15 "
             "of the SOUTH chain 11-15, split from the hub's component at node 11 (L3807) -- 378, 392 in SOUTH, "
             "81 and 108 in EAST, 91 in WEST, 106 in NORTH, 116 in the HUB); the graph replayed from the log.",
             VW_WORLD_M,
             [("done", vw_plan_after(run, 4586), [378, 392, 81, 91, 106, 108, 116])])


H1_BUILDERS = {"r1_graph": ("h1_df922c9_1", build_r1_graph), "r1_r003": ("h1_df922c9_1", build_r1_r003),
               "r1_hub_east_seq": ("h1_df922c9_1", build_r1_hub_east_seq), "r2_n0_track": ("h1_df922c9_2", build_r2_n0_track),
               "r2_flips": ("h1_df922c9_2", build_r2_flips), "r2_retired": ("h1_df922c9_2", build_r2_retired),
               "r2_hub_west_seq": ("h1_df922c9_2", build_r2_hub_west_seq),
               "h1b_r1_gmin_tail": ("h1b_20c1dc0_1", build_h1b_r1_gmin_tail),
               "h1b_r1_node2_leg": ("h1b_20c1dc0_1", build_h1b_r1_node2_leg),
               "h1b_r2_goal_leg": ("h1b_20c1dc0_2", build_h1b_r2_goal_leg),
               "h1b_r2_obstacle18_train": ("h1b_20c1dc0_2", build_h1b_r2_obstacle18_train),
               "h1b_r1_rstart": ("h1b_20c1dc0_1", build_h1b_r1_rstart),
               "h1b_r2_rstart": ("h1b_20c1dc0_2", build_h1b_r2_rstart),
               "h1b_r1_grefb": ("h1b_20c1dc0_1", build_h1b_r1_grefb),
               "h1b_r2_adopt": ("h1b_20c1dc0_2", build_h1b_r2_adopt),
               "h1b_r2_adopt_final_hop": ("h1b_20c1dc0_2", build_h1b_r2_adopt_final_hop),
               "h1b_r1_turnstop": ("h1b_20c1dc0_1", build_h1b_r1_turnstop),
               "h1bp_r2_turnstop": ("h1bp_960092b_2", build_h1bp_r2_turnstop),
               "h1bpp_r2_view": ("h1bpp_7876177_2", build_h1bpp_r2_view),
               "h1bpp_r1_view": ("h1bpp_7876177_1", build_h1bpp_r1_view),
               "h1bp_r1_view": ("h1bp_960092b_1", build_h1bp_r1_view),
               "h1bp_r2_view": ("h1bp_960092b_2", build_h1bp_r2_view),
               "h1b_r2_view": ("h1b_20c1dc0_2", build_h1b_r2_view),
               "h1bpp_r1_dwell": ("h1bpp_7876177_1", build_h1bpp_r1_dwell),
               "h1b_r1_unobs": ("h1b_20c1dc0_1", build_h1b_r1_unobs),
               "h1bp_r1_unobs": ("h1bp_960092b_1", build_h1bp_r1_unobs),
               "h2r2_hold_324": ("h2_a7e1f40_2", build_h2r2_hold_324),
               "h2r2_hold_679": ("h2_a7e1f40_2", build_h2r2_hold_679),
               "h2r1_gridpath": ("h2_a7e1f40_1", build_h2r1_gridpath),
               "h2r2_gridpath": ("h2_a7e1f40_2", build_h2r2_gridpath),
               "h2b_r1_vis": ("h2_7349fde_1", build_h2b_r1_vis),
               "h2b_r1_vis_dwell": ("h2_7349fde_1", build_h2b_r1_vis_dwell),
               "h2b_r2_vis_dwell": ("h2_7349fde_2", build_h2b_r2_vis_dwell),
               "h2b_r1_reselect": ("h2_7349fde_1", build_h2b_r1_reselect),
               "h2b_r2_reselect": ("h2_7349fde_2", build_h2b_r2_reselect),
               "h2b_r2_slice": ("h2_7349fde_2", build_h2b_r2_slice),
               "h2c_r1_reselect": ("h2_e248c18_1", build_h2c_r1_reselect),
               "h2c_r2_reselect": ("h2_e248c18_2", build_h2c_r2_reselect),
               "h2c_r1_gexit": ("h2_e248c18_1", build_h2c_r1_gexit),
               "h2c_r2_gexit": ("h2_e248c18_2", build_h2c_r2_gexit),
               "h2d_r1_skin": ("h2_7be5ed2_1", build_h2d_r1_skin),
               "h2d_r1_skin986": ("h2_7be5ed2_1", build_h2d_r1_skin986),
               "h2c_r2_skin1044": ("h2_e248c18_2", build_h2c_r2_skin1044),
               "h2c_r2_skin1045": ("h2_e248c18_2", build_h2c_r2_skin1045),
               "h2d_r2_chain": ("h2_7be5ed2_2", build_h2d_r2_chain),
               "p1e_s43b_done_gate": ("p1e_e493001_s43b", build_p1e_s43b_done_gate)}


def main(names=None):
    names = list(H1_BUILDERS) if not names else names
    unknown = [n for n in names if n not in H1_BUILDERS]
    if unknown:
        raise SystemExit(f"unknown fixture(s) {unknown}; known: {list(H1_BUILDERS)}")
    runs = {}
    for name in H1_BUILDERS:
        if name in names:
            rid, build = H1_BUILDERS[name]
            if rid not in runs:
                runs[rid] = Run(rid)
            build(runs[rid])


if __name__ == "__main__":
    main(sys.argv[1:])
