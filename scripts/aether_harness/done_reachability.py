# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

RES = 0.2
CLUSTER_MIN = 25
SPLIT_XY_M = 3.0
CORRIDOR_R_CELLS = 2
CAM_FWD_M = 0.13233
CAM_UP_M = 0.26078
VFOV_HALF_DEG = math.degrees(math.atan(math.tan(1.274 / 2.0) * 480.0 / 640.0))
PITCH_DEG = 10.0
NEAR_M = 0.2
FAR_M = 19.1
ROBUST_RANGE_M = 8.0
CLEARANCE_M = 0.02
MIN_INCIDENCE_DEG = 10.0
STAGE1_Z_LEVELS = (1.3, 2.3, 3.3)
STAGE1_ROUNDS = 60
HALF_WINDOW_M = 10.0

_FACES = ((-1, 0, 0), (1, 0, 0), (0, -1, 0), (0, 1, 0), (0, 0, -1), (0, 0, 1))
_ELEV_MAX_DEG = VFOV_HALF_DEG + PITCH_DEG


@dataclass
class Solids:
    boxes: np.ndarray
    cylinders: np.ndarray
    floor_z: float = 0.0

    def inflated(self, margin: float) -> "Solids":
        b = self.boxes.copy()
        b[:, 0::2] -= margin
        b[:, 1::2] += margin
        c = self.cylinders.copy()
        c[:, 2] += margin
        c[:, 3] -= margin
        c[:, 4] += margin
        return Solids(b, c, self.floor_z + margin)


def solids_from_model(model) -> Solids:
    half = model.room_side / 2.0
    t = model.wall_thickness
    h = model.ceiling_height
    outer = half + t / 2.0
    inner = half - t / 2.0
    boxes = [
        (-outer, outer, -outer, outer, h - t, h),
        (-outer, outer, inner, outer, 0.0, h),
        (-outer, outer, -outer, -inner, 0.0, h),
        (inner, outer, -outer, outer, 0.0, h),
        (-outer, -inner, -outer, outer, 0.0, h),
    ]
    for p in model.partitions:
        boxes.append((p.cx - p.size_x / 2.0, p.cx + p.size_x / 2.0, p.cy - p.size_y / 2.0, p.cy + p.size_y / 2.0, 0.0, h))
    cyl = []
    for o in model.obstacles:
        if o.kind == "cylinder":
            cyl.append((o.x, o.y, o.radius, 0.0, o.height))
        else:
            boxes.append((o.x - o.half_x, o.x + o.half_x, o.y - o.half_y, o.y + o.half_y, 0.0, o.height))
    return Solids(np.asarray(boxes, dtype=np.float64).reshape(-1, 6), np.asarray(cyl, dtype=np.float64).reshape(-1, 5))


KIND_NONE, KIND_BOX, KIND_CYL, KIND_FLOOR = 0, 1, 2, 3


def _entry_params(P: np.ndarray, D: np.ndarray, solids: Solids) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n = len(P)
    tb = np.full((n, len(solids.boxes)), np.inf)
    if len(solids.boxes):
        B = solids.boxes
        tmin = np.zeros((n, len(B)))
        tmax = np.ones((n, len(B)))
        valid = np.ones((n, len(B)), dtype=bool)
        for ax in range(3):
            lo = B[None, :, 2 * ax]
            hi = B[None, :, 2 * ax + 1]
            p = P[:, ax:ax + 1]
            d = D[:, ax:ax + 1]
            par = np.abs(d) < 1e-15
            with np.errstate(divide="ignore", invalid="ignore"):
                t1 = (lo - p) / d
                t2 = (hi - p) / d
            a = np.where(par, -np.inf, np.minimum(t1, t2))
            b = np.where(par, np.inf, np.maximum(t1, t2))
            valid &= ~(par & ((p < lo) | (p > hi)))
            tmin = np.maximum(tmin, a)
            tmax = np.minimum(tmax, b)
        hit = valid & (tmin <= tmax)
        tb = np.where(hit, tmin, np.inf)
    tc = np.full((n, len(solids.cylinders)), np.inf)
    if len(solids.cylinders):
        C = solids.cylinders
        px = P[:, 0:1] - C[None, :, 0]
        py = P[:, 1:2] - C[None, :, 1]
        dx = D[:, 0:1]
        dy = D[:, 1:2]
        a = dx * dx + dy * dy
        b = 2.0 * (px * dx + py * dy)
        c = px * px + py * py - C[None, :, 2] ** 2
        disc = b * b - 4.0 * a * c
        vert = a < 1e-15
        with np.errstate(divide="ignore", invalid="ignore"):
            sq = np.sqrt(np.maximum(disc, 0.0))
            s0 = np.where(vert, np.where(c <= 0, -np.inf, np.inf), (-b - sq) / (2.0 * a))
            s1 = np.where(vert, np.where(c <= 0, np.inf, -np.inf), (-b + sq) / (2.0 * a))
        s0 = np.where(~vert & (disc < 0), np.inf, s0)
        s1 = np.where(~vert & (disc < 0), -np.inf, s1)
        pz = P[:, 2:3]
        dz = D[:, 2:3]
        parz = np.abs(dz) < 1e-15
        with np.errstate(divide="ignore", invalid="ignore"):
            z1 = (C[None, :, 3] - pz) / dz
            z2 = (C[None, :, 4] - pz) / dz
        zin = (pz >= C[None, :, 3]) & (pz <= C[None, :, 4])
        za = np.where(parz, np.where(zin, -np.inf, np.inf), np.minimum(z1, z2))
        zb = np.where(parz, np.where(zin, np.inf, -np.inf), np.maximum(z1, z2))
        lo = np.maximum(np.maximum(s0, za), 0.0)
        hi = np.minimum(np.minimum(s1, zb), 1.0)
        tc = np.where(lo <= hi, lo, np.inf)
    with np.errstate(divide="ignore", invalid="ignore"):
        tf = np.where(D[:, 2] < 0, (solids.floor_z - P[:, 2]) / D[:, 2], np.inf)
    tf = np.where((tf >= 0) & (tf <= 1), tf, np.inf)
    return tb, tc, tf


def _apply_exclude(tb: np.ndarray, tc: np.ndarray, exclude: Optional[np.ndarray]) -> None:
    if exclude is None:
        return
    rows = np.arange(len(exclude))
    kb = (exclude[:, 0] == KIND_BOX) & (exclude[:, 1] >= 0)
    if kb.any() and tb.shape[1]:
        tb[rows[kb], exclude[kb, 1]] = np.inf
    kc = (exclude[:, 0] == KIND_CYL) & (exclude[:, 1] >= 0)
    if kc.any() and tc.shape[1]:
        tc[rows[kc], exclude[kc, 1]] = np.inf


def first_entry(P: np.ndarray, D: np.ndarray, solids: Solids, exclude: Optional[np.ndarray] = None) -> np.ndarray:
    tb, tc, tf = _entry_params(P, D, solids)
    _apply_exclude(tb, tc, exclude)
    best = tf.copy()
    if tb.shape[1]:
        best = np.minimum(best, tb.min(axis=1))
    if tc.shape[1]:
        best = np.minimum(best, tc.min(axis=1))
    return best


def first_entry_hit(P: np.ndarray, D: np.ndarray, solids: Solids) -> Tuple[np.ndarray, np.ndarray]:
    tb, tc, tf = _entry_params(P, D, solids)
    n = len(P)
    s = tf.copy()
    kind = np.where(np.isfinite(tf), KIND_FLOOR, KIND_NONE)
    idx = np.full(n, -1)
    if tb.shape[1]:
        jb = tb.argmin(axis=1)
        vb = tb[np.arange(n), jb]
        better = vb < s
        s = np.where(better, vb, s)
        kind = np.where(better, KIND_BOX, kind)
        idx = np.where(better, jb, idx)
    if tc.shape[1]:
        jc = tc.argmin(axis=1)
        vc = tc[np.arange(n), jc]
        better = vc < s
        s = np.where(better, vc, s)
        kind = np.where(better, KIND_CYL, kind)
        idx = np.where(better, jc, idx)
    return s, np.column_stack([kind, idx])


def box_entry(P: np.ndarray, D: np.ndarray, centre: np.ndarray, half: float) -> np.ndarray:
    lo = centre - half
    hi = centre + half
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = (lo - P) / D
        t2 = (hi - P) / D
    par = np.abs(D) < 1e-15
    inside = (P >= lo) & (P <= hi)
    a = np.where(par, np.where(inside, -np.inf, np.inf), np.minimum(t1, t2))
    b = np.where(par, np.where(inside, np.inf, -np.inf), np.maximum(t1, t2))
    t_in = np.maximum(a.max(axis=1), 0.0)
    t_out = np.minimum(b.min(axis=1), 1.0)
    return np.where(t_in <= t_out, t_in, np.inf)


def observable(cam: np.ndarray, cell: np.ndarray, solids: Solids, max_range: float, far: float = FAR_M,
               near: float = NEAR_M, elev_max_deg: float = _ELEV_MAX_DEG, chunk: int = 32768,
               margin: float = CLEARANCE_M, res: float = RES) -> np.ndarray:
    inflated = solids.inflated(margin) if margin > 0 else None
    out = np.zeros(len(cam), dtype=bool)
    for s in range(0, len(cam), chunk):
        out[s:s + chunk] = _observable(cam[s:s + chunk], cell[s:s + chunk], solids, inflated, max_range, far, near, elev_max_deg, res)
    return out


def _observable(cam, cell, solids, inflated, max_range, far, near, elev_max_deg, res) -> np.ndarray:
    v = cell - cam
    dist = np.linalg.norm(v, axis=1)
    horiz = np.hypot(v[:, 0], v[:, 1])
    elev = np.degrees(np.arctan2(np.abs(v[:, 2]), np.maximum(horiz, 1e-12)))
    ok = (dist <= max_range) & (dist > 1e-6) & (elev <= elev_max_deg)
    out = np.zeros(len(cam), dtype=bool)
    if not ok.any():
        return out
    idx = np.flatnonzero(ok)
    u = v[idx] / dist[idx, None]
    s_hit = first_entry(cam[idx], u * far, solids) * far
    d = dist[idx]
    good = np.isfinite(s_hit) & (s_hit > d + 1e-9) & (s_hit >= near)
    if inflated is not None and good.any():
        j = idx[good]
        t_in = box_entry(cam[j], v[j], cell[j], res / 2.0)
        s_inf = first_entry(cam[j], v[j], inflated)
        good[good] = s_inf >= t_in - 1e-9
    out[idx] = good
    return out


def camera_at(p: np.ndarray, c: np.ndarray, fwd: float = CAM_FWD_M, up: float = CAM_UP_M) -> np.ndarray:
    dxy = c[:, :2] - p[:, :2]
    n = np.hypot(dxy[:, 0], dxy[:, 1])
    u = np.where(n[:, None] > 1e-9, dxy / np.maximum(n, 1e-12)[:, None], 0.0)
    return np.column_stack([p[:, 0] + fwd * u[:, 0], p[:, 1] + fwd * u[:, 1], p[:, 2] + up])


@dataclass
class Lattice:
    lo: np.ndarray
    free: np.ndarray
    den: np.ndarray
    flyable: np.ndarray
    band: Tuple[float, float]
    res: float = RES

    def centres(self, idx: np.ndarray) -> np.ndarray:
        return (idx + self.lo[None, :] + 0.5) * self.res


def _dilate(mask: np.ndarray, r: int) -> np.ndarray:
    out = mask.copy()
    for ax in range(3):
        acc = out.copy()
        for sh in range(1, r + 1):
            a = [slice(None)] * 3
            b = [slice(None)] * 3
            a[ax], b[ax] = slice(sh, None), slice(None, -sh)
            acc[tuple(a)] |= out[tuple(b)]
            acc[tuple(b)] |= out[tuple(a)]
        out = acc
    return out


def _flood26(mask: np.ndarray, seed: Tuple[int, int, int]) -> np.ndarray:
    if not mask[seed]:
        raise ValueError(f"flood seed {seed} is not in the mask")
    reach = np.zeros_like(mask)
    reach[seed] = True
    frontier = reach.copy()
    while frontier.any():
        grow = _dilate(frontier, 1)
        frontier = grow & mask & ~reach
        reach |= frontier
    return reach


def build_lattice(model, band: Tuple[float, float] = (1.0, 3.5), takeoff_alt: float = 2.0, r_cells: int = CORRIDOR_R_CELLS,
                  res: float = RES) -> Lattice:
    _ensure_src_paths()
    from aether_scenario_gen.coverage_eval.ground_truth import build_ground_truth

    truth = build_ground_truth(model, res, seed_point=(0.0, 0.0, takeoff_alt))
    fr = np.array(sorted(truth.free), dtype=np.int64)
    lo = fr.min(axis=0) - (r_cells + 1)
    hi = fr.max(axis=0) + (r_cells + 1)
    shape = tuple(int(x) for x in (hi - lo + 1))
    free = np.zeros(shape, dtype=bool)
    free[tuple((fr - lo).T)] = True
    reach = np.zeros(shape, dtype=bool)
    rc = np.array(sorted(truth.reachable), dtype=np.int64)
    reach[tuple((rc - lo).T)] = True
    kz = (np.arange(shape[2]) + lo[2] + 0.5) * res
    inband = (kz >= band[0]) & (kz <= band[1])
    den = reach & inband[None, None, :]
    fly = free & ~_dilate(~free, r_cells) & inband[None, None, :]
    seed = tuple(int(v) for v in (np.array(truth.seed_cell) - lo))
    if not fly[seed]:
        col = np.flatnonzero(fly[seed[0], seed[1], :])
        if col.size == 0:
            raise ValueError("no flyable cell above the reachability seed")
        seed = (seed[0], seed[1], int(col[np.argmin(np.abs(col - seed[2]))]))
    flyable = _flood26(fly, seed)
    return Lattice(lo=lo, free=free, den=den, flyable=flyable, band=band, res=res)


def _ensure_src_paths() -> None:
    ws = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    for sub in ("src/aether_scenario_gen", "src/aether_pilot"):
        p = os.path.join(ws, sub)
        if p not in sys.path:
            sys.path.insert(0, p)


TargetTest = Callable[[np.ndarray, np.ndarray], np.ndarray]


def _stage1_targets(lat: Lattice, targets: np.ndarray, test: TargetTest, rounds: int) -> np.ndarray:
    res = lat.res
    zk = [int(math.floor(z / res)) - int(lat.lo[2]) for z in STAGE1_Z_LEVELS]
    cols: Dict[Tuple[int, int], List[bool]] = {}
    for q, k in enumerate(zk):
        if not (0 <= k < lat.flyable.shape[2]):
            continue
        ii, jj = np.nonzero(lat.flyable[:, :, k])
        keep = ((ii + int(lat.lo[0])) % 2 == 0) & ((jj + int(lat.lo[1])) % 2 == 0)
        for i, j in zip(ii[keep], jj[keep]):
            cols.setdefault((int(i), int(j)), [False] * len(zk))[q] = True
    seen = np.zeros(len(targets), dtype=bool)
    if not cols or len(targets) == 0:
        return seen
    keys = np.array(sorted(cols), dtype=np.int64)
    has = np.array([cols[tuple(k)] for k in keys], dtype=bool)
    col_xy = (keys + lat.lo[None, :2] + 0.5) * res
    zlev = np.array([(k + int(lat.lo[2]) + 0.5) * res for k in zk])
    K = min(rounds, len(keys))
    tcol = np.floor(targets[:, :2] / (2 * res)).astype(np.int64)
    ucol, inv = np.unique(tcol, axis=0, return_inverse=True)
    inv = inv.ravel()
    ucol_xy = (ucol * 2 + 1.0) * res
    uorder = np.zeros((len(ucol), K), dtype=np.int64)
    for s in range(0, len(ucol), 1024):
        d2 = ((ucol_xy[s:s + 1024, None, :] - col_xy[None, :, :]) ** 2).sum(-1)
        d2 = np.where(d2 < 0.9 ** 2, d2 + 1e6, d2)
        part = np.argpartition(d2, K - 1, axis=1)[:, :K] if K < len(keys) else np.tile(np.arange(len(keys)), (len(d2), 1))
        dd = np.take_along_axis(d2, part, axis=1)
        uorder[s:s + 1024] = np.take_along_axis(part, np.argsort(dd, axis=1), axis=1)
    for r in range(K):
        todo = np.flatnonzero(~seen)
        if todo.size == 0:
            break
        vc = uorder[inv[todo], r]
        dz = np.abs(zlev[None, :] - targets[todo, 2:3])
        dz = np.where(has[vc], dz, np.inf)
        lev = np.argmin(dz, axis=1)
        p = np.column_stack([col_xy[vc, 0], col_xy[vc, 1], zlev[lev]])
        seen[todo] = test(p, todo)
    return seen


def _stage2_targets(lat: Lattice, targets: np.ndarray, which: np.ndarray, test: TargetTest, reach_m: float) -> np.ndarray:
    vp = lat.centres(np.argwhere(lat.flyable))
    out = np.zeros(len(which), dtype=bool)
    for n, ti in enumerate(which):
        c = targets[ti]
        d = np.linalg.norm(vp - c[None, :], axis=1)
        cand = np.flatnonzero(d <= reach_m)
        if cand.size == 0:
            continue
        cand = cand[np.argsort(d[cand])]
        for s in range(0, cand.size, 4096):
            p = vp[cand[s:s + 4096]]
            if test(p, np.full(len(p), ti)).any():
                out[n] = True
                break
    return out


def _search(lat: Lattice, targets: np.ndarray, test: TargetTest, max_range: float, rounds: int) -> np.ndarray:
    seen = _stage1_targets(lat, targets, test, rounds)
    left = np.flatnonzero(~seen)
    if left.size:
        seen[left] = _stage2_targets(lat, targets, left, test, max_range + CAM_FWD_M + CAM_UP_M)
    return seen


def observability(lat: Lattice, solids: Solids, max_range: float, rounds: int = STAGE1_ROUNDS, cells: Optional[np.ndarray] = None,
                  margin: float = CLEARANCE_M) -> Tuple[np.ndarray, np.ndarray]:
    idx = np.argwhere(lat.den) if cells is None else cells
    targets = lat.centres(idx)

    def test(p: np.ndarray, ti: np.ndarray) -> np.ndarray:
        c = targets[ti]
        return observable(camera_at(p, c), c, solids, max_range, margin=margin, res=lat.res)

    return idx, _search(lat, targets, test, max_range, rounds)


@dataclass
class SurfacePairs:
    n: np.ndarray
    s: np.ndarray
    q: np.ndarray
    normal: np.ndarray
    own: np.ndarray
    in_s: np.ndarray

    def voxel(self) -> np.ndarray:
        return np.where(self.in_s[:, None], self.s, self.n)


def surface_pairs(lat: Lattice, solids: Solids, flight_band: Tuple[float, float], gain_band: Tuple[float, float]) -> SurfacePairs:
    res = lat.res
    lo = lat.lo.astype(np.int64)
    den = np.argwhere(lat.den)
    zc = (den[:, 2] + lo[2] + 0.5) * res
    den = den[(zc >= flight_band[0]) & (zc <= flight_band[1])]
    ns, ss = [], []
    shape = np.array(lat.free.shape)
    for d in _FACES:
        nb = den + np.array(d)
        inb = np.all((nb >= 0) & (nb < shape[None, :]), axis=1)
        solid = np.ones(len(nb), dtype=bool)
        solid[inb] = ~lat.free[tuple(nb[inb].T)]
        nz = (nb[:, 2] + lo[2] + 0.5) * res
        keep = solid & (nz >= gain_band[0]) & (nz <= gain_band[1])
        ns.append(den[keep])
        ss.append(nb[keep])
    n_arr = np.concatenate(ns) + lo[None, :] if ns else np.zeros((0, 3), dtype=np.int64)
    s_arr = np.concatenate(ss) + lo[None, :] if ss else np.zeros((0, 3), dtype=np.int64)
    nc = (n_arr + 0.5) * res
    sc = (s_arr + 0.5) * res
    D = sc - nc
    t, own = first_entry_hit(nc, D, solids)
    ok = np.isfinite(t)
    n_arr, s_arr, nc, D, t, own = n_arr[ok], s_arr[ok], nc[ok], D[ok], t[ok], own[ok]
    q = nc + t[:, None] * D
    axis = np.argmax(np.abs(D), axis=1)
    normal = np.zeros_like(D)
    normal[np.arange(len(D)), axis] = -np.sign(D[np.arange(len(D)), axis])
    cyl_side = (own[:, 0] == KIND_CYL) & (axis != 2)
    if cyl_side.any():
        C = solids.cylinders[own[cyl_side, 1]]
        rv = q[cyl_side, :2] - C[:, :2]
        rn = np.linalg.norm(rv, axis=1)
        normal[cyl_side] = np.column_stack([rv / np.maximum(rn, 1e-12)[:, None], np.zeros(len(rv))])
    return SurfacePairs(n=n_arr, s=s_arr, q=q, normal=normal, own=own, in_s=t >= 0.5)


def surface_imaged(lat: Lattice, pairs: SurfacePairs, solids: Solids, max_range: float, rounds: int = STAGE1_ROUNDS,
                   margin: float = CLEARANCE_M, min_incidence_deg: float = MIN_INCIDENCE_DEG) -> np.ndarray:
    inflated = solids.inflated(margin) if margin > 0 else None
    sin_min = math.sin(math.radians(min_incidence_deg))
    vox_c = (pairs.voxel() + 0.5) * lat.res

    def test(p: np.ndarray, ti: np.ndarray) -> np.ndarray:
        q = pairs.q[ti]
        cam = camera_at(p, q)
        v = q - cam
        d = np.linalg.norm(v, axis=1)
        u = v / np.maximum(d, 1e-12)[:, None]
        elev = np.degrees(np.arctan2(np.abs(v[:, 2]), np.maximum(np.hypot(v[:, 0], v[:, 1]), 1e-12)))
        inc = -(u * pairs.normal[ti]).sum(axis=1)
        ok = (d <= max_range) & (d >= NEAR_M) & (elev <= _ELEV_MAX_DEG) & (inc >= sin_min)
        out = np.zeros(len(p), dtype=bool)
        if not ok.any():
            return out
        j = np.flatnonzero(ok)
        own = pairs.own[ti[j]]
        good = first_entry(cam[j], v[j], solids, exclude=own) >= 1.0 - 1e-6
        if inflated is not None and good.any():
            k = j[good]
            t_in = box_entry(cam[k], v[k], vox_c[ti[k]], lat.res / 2.0)
            good[good] = first_entry(cam[k], v[k], inflated, exclude=pairs.own[ti[k]]) >= t_in - 1e-9
        out[j] = good
        return out

    return _search(lat, pairs.q, test, max_range, rounds)


@dataclass
class SurfaceStates:
    occ_den: set
    unk_solid: set
    unimaged_voxels: List[Tuple[int, int, int]] = field(default_factory=list)


def surface_states(pairs: SurfacePairs, imaged: np.ndarray) -> SurfaceStates:
    vox = [tuple(int(x) for x in v) for v in pairs.voxel()]
    occ_den = {v for v, im, ins in zip(vox, imaged, pairs.in_s) if im and not ins}
    imaged_solid = {v for v, im, ins in zip(vox, imaged, pairs.in_s) if im and ins}
    unk_solid = {tuple(int(x) for x in s) for s in pairs.s} - imaged_solid
    unimaged = sorted({v for v, im in zip(vox, imaged) if not im})
    return SurfaceStates(occ_den=occ_den, unk_solid=unk_solid, unimaged_voxels=unimaged)


def _components26(cells: Sequence[Tuple[int, int, int]]) -> List[List[Tuple[int, int, int]]]:
    pool = set(cells)
    seen = set()
    comps = []
    for c0 in sorted(pool):
        if c0 in seen:
            continue
        stack = [c0]
        seen.add(c0)
        comp = []
        while stack:
            c = stack.pop()
            comp.append(c)
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    for dz in (-1, 0, 1):
                        nb = (c[0] + dx, c[1] + dy, c[2] + dz)
                        if nb in pool and nb not in seen:
                            seen.add(nb)
                            stack.append(nb)
        comps.append(sorted(comp))
    return comps


def split_parts(cells: List[Tuple[int, int, int]], split_xy: float = SPLIT_XY_M, res: float = RES) -> List[List[Tuple[int, int, int]]]:
    ctr = (np.array(cells, dtype=np.float64) + 0.5) * res
    mx, my = ctr[:, 0].mean(), ctr[:, 1].mean()
    ex, ey = ctr[:, 0] - mx, ctr[:, 1] - my
    if not (np.sqrt(ex * ex + ey * ey) > split_xy).any():
        return [cells]
    vx, vy, cv = (ex * ex).sum(), (ey * ey).sum(), (ex * ey).sum()
    if cv == 0.0:
        e = (1.0, 0.0) if vx >= vy else (0.0, 1.0)
    else:
        ht, hd = (vx + vy) * 0.5, (vx - vy) * 0.5
        e = (ht + math.sqrt(hd * hd + cv * cv) - vy, cv)
    proj = ex * e[0] + ey * e[1]
    neg = [c for c, p in zip(cells, proj) if p < 0.0]
    pos = [c for c, p in zip(cells, proj) if p >= 0.0]
    if not neg or not pos:
        return [cells]
    return split_parts(neg, split_xy, res) + split_parts(pos, split_xy, res)


@dataclass
class Census:
    residue: List[Tuple[int, int, int]]
    frontier_components: List[Dict] = field(default_factory=list)

    @property
    def blocking(self) -> List[Dict]:
        return [c for c in self.frontier_components if c["class"] == "BLOCKING"]

    @property
    def exempt_path_risk(self) -> List[Dict]:
        return [c for c in self.frontier_components if c["class"] == "EXEMPT-PATH RISK"]


def _box_of(cells: Sequence[Tuple[int, int, int]], res: float) -> Dict:
    ctr = (np.array(cells, dtype=np.float64) + 0.5) * res
    return {"centroid": [round(float(v), 3) for v in ctr.mean(axis=0)], "bbox_lo": [round(float(v), 2) for v in ctr.min(axis=0)],
            "bbox_hi": [round(float(v), 2) for v in ctr.max(axis=0)]}


def frontier_census(lat: Lattice, den_idx: np.ndarray, seen: np.ndarray, flight_band: Tuple[float, float], gain_band: Tuple[float, float],
                    cluster_min: int = CLUSTER_MIN, split_xy: float = SPLIT_XY_M, surface: Optional[SurfaceStates] = None) -> Census:
    res = lat.res
    lo = tuple(int(v) for v in lat.lo)
    occ_den = surface.occ_den if surface is not None else set()
    unk_solid = surface.unk_solid if surface is not None else set()
    residue = {tuple(int(v) + lo[a] for a, v in enumerate(c)) for c in den_idx[~seen]}
    unk = (residue - occ_den) | unk_solid
    obs = {tuple(int(v) + lo[a] for a, v in enumerate(c)) for c in den_idx[seen]} - occ_den
    fcells = []
    for c in obs:
        if not (flight_band[0] <= (c[2] + 0.5) * res <= flight_band[1]):
            continue
        for d in _FACES:
            n = (c[0] + d[0], c[1] + d[1], c[2] + d[2])
            if n in unk and gain_band[0] <= (n[2] + 0.5) * res <= gain_band[1]:
                fcells.append(c)
                break
    comps = []
    for comp in _components26(fcells):
        if len(comp) >= cluster_min:
            parts = split_parts(comp, split_xy, res)
            klass = "BLOCKING"
            note = f"region-grow mints it (>= cluster_min {cluster_min}); no flyable pose dissolves it"
        else:
            parts = [comp]
            klass = "EXEMPT-PATH RISK"
            note = (f"below cluster_min {cluster_min}: region-grow never mints it; it can persist only as a PCA split part "
                    "or an out-of-window remnant of a larger cluster (frontier.rs cluster_min exemptions)")
        row = {"cells": len(comp)}
        row.update(_box_of(comp, res))
        n_surf = sum(1 for c in comp if any((c[0] + d[0], c[1] + d[1], c[2] + d[2]) in unk_solid for d in _FACES))
        row.update({"evidence": {"unobserved_neighbour": len(comp) - n_surf, "unimaged_surface_neighbour": n_surf},
                    "parts": [len(p) for p in parts], "class": klass, "note": note})
        comps.append(row)
    comps.sort(key=lambda c: (-c["cells"], c["centroid"]))
    return Census(residue=sorted(residue), frontier_components=comps)


def residue_components(residue: Sequence[Tuple[int, int, int]], res: float = RES) -> List[Dict]:
    out = []
    for comp in _components26(residue):
        row = {"cells": len(comp)}
        row.update(_box_of(comp, res))
        row["xy_columns"] = sorted({(round((c[0] + 0.5) * res, 2), round((c[1] + 0.5) * res, 2)) for c in comp})
        out.append(row)
    out.sort(key=lambda c: (-c["cells"], c["centroid"]))
    return out


def _overlap_xy(a: Dict, b: Dict, pad: float) -> bool:
    return all(a["bbox_lo"][k] - pad <= b["bbox_hi"][k] and b["bbox_lo"][k] - pad <= a["bbox_hi"][k] for k in range(2))


def flagged_regions(tiers: Dict[str, Dict], pad_m: float = RES) -> List[Dict]:
    regions: List[Dict] = []
    for tier, t in tiers.items():
        for c in t["frontier_components"]:
            hit = next((r for r in regions if _overlap_xy(r, c, pad_m)), None)
            if hit is None:
                hit = {"bbox_lo": list(c["bbox_lo"]), "bbox_hi": list(c["bbox_hi"]), "class": c["class"], "max_cells": 0, "tiers": []}
                regions.append(hit)
            hit["bbox_lo"] = [min(hit["bbox_lo"][k], c["bbox_lo"][k]) for k in range(3)]
            hit["bbox_hi"] = [max(hit["bbox_hi"][k], c["bbox_hi"][k]) for k in range(3)]
            if c["class"] == "BLOCKING":
                hit["class"] = "BLOCKING"
            hit["max_cells"] = max(hit["max_cells"], c["cells"])
            if tier not in hit["tiers"]:
                hit["tiers"].append(tier)
    for r in regions:
        cx = (r["bbox_lo"][0] + r["bbox_hi"][0]) / 2.0
        cy = (r["bbox_lo"][1] + r["bbox_hi"][1]) / 2.0
        r["name"] = f"({cx:.1f},{cy:.1f})"
    regions.sort(key=lambda r: (r["class"] != "BLOCKING", -r["max_cells"], r["name"]))
    return regions


def desk_check(model, band: Tuple[float, float] = (1.0, 3.5), takeoff_alt: float = 2.0, ranges: Sequence[float] = (FAR_M, ROBUST_RANGE_M),
               rounds: int = STAGE1_ROUNDS, margin: float = CLEARANCE_M, min_incidence_deg: float = MIN_INCIDENCE_DEG) -> Dict:
    solids = solids_from_model(model)
    lat = build_lattice(model, band=band, takeoff_alt=takeoff_alt)
    pairs = surface_pairs(lat, solids, band, band)
    out: Dict = {"world": getattr(model, "world_name", "?"), "denominator": int(lat.den.sum()), "flyable_viewpoints": int(lat.flyable.sum()),
                 "camera": {"fwd_m": CAM_FWD_M, "up_m": CAM_UP_M, "vfov_half_deg": round(VFOV_HALF_DEG, 2), "pitch_deg": PITCH_DEG,
                            "near_m": NEAR_M, "far_m": FAR_M},
                 "rules": {"clearance_m": margin, "min_incidence_deg": min_incidence_deg}, "surface_pairs": int(len(pairs.q)), "tiers": {}}
    for rng in ranges:
        idx, seen = observability(lat, solids, rng, rounds, margin=margin)
        imaged = surface_imaged(lat, pairs, solids, rng, rounds, margin=margin, min_incidence_deg=min_incidence_deg)
        st = surface_states(pairs, imaged)
        census = frontier_census(lat, idx, seen, band, band, surface=st)
        out["tiers"][f"{rng:g} m"] = {
            "max_range_m": rng,
            "residue_cells": len(census.residue),
            "residue_components": residue_components(census.residue),
            "unimaged_surface_voxels": len(st.unimaged_voxels),
            "unimaged_surface_components": [dict({"cells": len(c)}, **_box_of(c, RES)) for c in _components26(st.unimaged_voxels)],
            "frontier_components": census.frontier_components,
            "blocking_clusters": len(census.blocking),
            "exempt_path_risks": len(census.exempt_path_risk),
        }
    out["flagged_regions"] = flagged_regions(out["tiers"])
    return out


def partition_footprints(solids) -> List[Tuple[float, float, float, float]]:
    return [(s.cx - s.hx, s.cx + s.hx, s.cy - s.hy, s.cy + s.hy) for s in solids if s.name.startswith("part_")]


def _segment_hits_box(p: Sequence[float], q: Sequence[float], b: Sequence[float]) -> bool:
    t0, t1 = 0.0, 1.0
    for k, (lo, hi) in enumerate(((b[0], b[1]), (b[2], b[3]))):
        d = q[k] - p[k]
        if abs(d) < 1e-12:
            if p[k] < lo or p[k] > hi:
                return False
            continue
        a, c = (lo - p[k]) / d, (hi - p[k]) / d
        if a > c:
            a, c = c, a
        t0, t1 = max(t0, a), min(t1, c)
        if t0 > t1:
            return False
    return True


def separated_by_partition(p: Sequence[float], lo: Sequence[float], hi: Sequence[float],
                           partitions: Sequence[Sequence[float]]) -> bool:
    q = [min(max(p[k], lo[k]), hi[k]) for k in range(2)]
    if q[0] == p[0] and q[1] == p[1]:
        return False
    return any(_segment_hits_box(p[:2], q, b) for b in partitions)


def world_partitions(world_path: Optional[str]) -> Optional[List[Tuple[float, float, float, float]]]:
    if not world_path or not os.path.exists(world_path):
        return None
    from aether_harness.verdict import world as W

    return partition_footprints(W.parse_sdf_solids(world_path))


def horizon_gaps(never_idx: np.ndarray, cluster_xy_world: Sequence[Tuple[float, float]], res: float = RES, reach_m: float = HALF_WINDOW_M) -> List[Dict]:
    comps = _components26([tuple(int(v) for v in c) for c in never_idx])
    cl = np.asarray(cluster_xy_world, dtype=np.float64).reshape(-1, 2)
    out = []
    for comp in comps:
        ctr = (np.array(comp, dtype=np.float64) + 0.5) * res
        if len(cl):
            dmin = float(np.min(np.max(np.abs(ctr[:, None, :2] - cl[None, :, :]), axis=2)))
        else:
            dmin = math.inf
        out.append({"cells": len(comp), "centroid": [round(float(v), 2) for v in ctr.mean(axis=0)],
                    "nearest_cluster_chebyshev_xy_m": None if not math.isfinite(dmin) else round(dmin, 2), "gap": not (dmin < reach_m)})
    out.sort(key=lambda c: -c["cells"])
    return out


def clusters_in_regions(frames: Sequence[Tuple[float, Sequence[Tuple[float, float, float, Optional[float]]]]], regions: Sequence[Dict],
                        offset: Sequence[float], partitions: Optional[Sequence[Sequence[float]]], near_m: float = 1.0) -> List[Dict]:
    out = []
    for r in regions:
        hits = []
        for t, clusters in frames:
            for x, y, z, n in clusters:
                wx, wy = x + offset[0], y + offset[1]
                if not (r["bbox_lo"][0] - near_m <= wx <= r["bbox_hi"][0] + near_m and r["bbox_lo"][1] - near_m <= wy <= r["bbox_hi"][1] + near_m):
                    continue
                if partitions is not None and separated_by_partition((wx, wy), r["bbox_lo"], r["bbox_hi"], partitions):
                    continue
                hits.append((t, n, (round(wx, 2), round(wy, 2), round(z, 2))))
                break
        out.append({"region": r["name"], "class": r["class"], "frames_with_cluster": len(hits), "frames": len(frames),
                    "first_t_rel": hits[0][0] if hits else None, "last_t_rel": hits[-1][0] if hits else None,
                    "max_cells": max((h[1] for h in hits if h[1] is not None), default=None), "at": hits[-1][2] if hits else None,
                    "partition_side": "unknown" if partitions is None else "tested"})
    return out


def frontier_frames(bag_dir: str, ns: str, t0: float, every: int = 1) -> List[Tuple[float, List[Tuple[float, float, float, Optional[float]]]]]:
    from rclpy.serialization import deserialize_message
    from visualization_msgs.msg import MarkerArray

    from aether_harness.program_gates import BagDB

    out = []
    for k, (ts, raw) in enumerate(BagDB(bag_dir).rows(f"/{ns}/aether/viz/frontiers")):
        if k % every:
            continue
        cl = []
        for mk in deserialize_message(raw, MarkerArray).markers:
            if mk.action == 3:
                continue
            d = mk.scale.x
            cl.append((mk.pose.position.x, mk.pose.position.y, mk.pose.position.z, round((d / 0.15) ** 3, 1) if 0.3 < d < 1.5 else None))
        out.append((round(ts - t0, 2), cl))
    return out


def live_clusters_at_end(bag_dir: str, ns: str, t_end: Optional[float] = None) -> List[Tuple[float, float, float]]:
    from rclpy.serialization import deserialize_message
    from visualization_msgs.msg import MarkerArray

    from aether_harness.program_gates import BagDB

    last = None
    for _, raw in BagDB(bag_dir).rows(f"/{ns}/aether/viz/frontiers", t_hi=t_end):
        last = raw
    if last is None:
        return []
    m = deserialize_message(last, MarkerArray)
    return [(mk.pose.position.x, mk.pose.position.y, mk.pose.position.z) for mk in m.markers if mk.action != 3]


def run_horizon(run_dir: str, ns: str = "drone_1", flagged: Optional[Sequence[Dict]] = None) -> Dict:
    from aether_harness import program_gates as PG

    v = json.load(open(os.path.join(run_dir, "verdict.json")))
    world = v.get("world") or {}
    off = (v.get("coverage") or {}).get("offset")
    view = PG.LogView.from_lines(PG.read_lines(os.path.join(run_dir, "launch.log")), ns=ns)
    den, _ = PG.judge_denominator(int(world["seed"]), world.get("layout") or "rooms")
    recs = PG.recenter_centres(view)
    bag = os.path.join(run_dir, "bag")
    try:
        origins, prov = PG.window_origins_from_bag(bag, ns, recs)
    except (ImportError, FileNotFoundError) as exc:
        origins, prov = PG.window_origin_voxels([c for _, _, c in recs]), {"source": f"replay-2dp ({exc})"}
    never = PG.never_in_window_mask(den, off, origins)
    ca = v.get("criterion_a") or {}
    t_end = ca.get("last_entry_t") or v.get("end_t")
    clusters = live_clusters_at_end(bag, ns, t_end)
    cl_world = [(x + off[0], y + off[1]) for x, y, _ in clusters]
    gaps = horizon_gaps(den[never], cl_world)
    out = {"run": os.path.basename(os.path.normpath(run_dir)), "windows": len(origins), "window_origins": prov.get("source"),
           "never_in_window": int(never.sum()), "live_clusters_at_end": len(clusters), "components": gaps,
           "gaps": sum(1 for g in gaps if g["gap"]), "at": "DONE entry" if ca.get("last_entry_t") else "flight end"}
    if flagged:
        out["flagged_region_evidence"] = clusters_in_regions(frontier_frames(bag, ns, float(v["t0"])), flagged, off,
                                                             world_partitions(world.get("path")))
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="PATH_TO_BAR S3-0 DONE-reachability desk check")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--layout", default="rooms")
    ap.add_argument("--ranges", default=f"{FAR_M:g},{ROBUST_RANGE_M:g}", help="comma list of max observation ranges (m)")
    ap.add_argument("--run", action="append", default=[], help="flight run dir(s) for the window-horizon check (+ flagged-region evidence)")
    ap.add_argument("--no-census", action="store_true")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    out: Dict = {}
    if not args.no_census:
        _ensure_src_paths()
        from aether_scenario_gen.world_model import build_world_model

        model = build_world_model(seed=args.seed, layout=args.layout)
        out["census"] = desk_check(model, ranges=[float(r) for r in args.ranges.split(",") if r])
        for tier, t in out["census"]["tiers"].items():
            print(f"[{tier}] residue {t['residue_cells']} cells in {len(t['residue_components'])} component(s); "
                  f"un-imaged surface voxels {t['unimaged_surface_voxels']}; blocking clusters {t['blocking_clusters']}; "
                  f"exempt-path risks {t['exempt_path_risks']}")
            for rc in t["residue_components"][:10]:
                print(f"    residue {rc['cells']} cells at {rc['centroid']} columns {rc['xy_columns'][:6]}")
            for fc in t["frontier_components"][:10]:
                print(f"    frontier {fc['cells']} cells at {fc['centroid']} parts {fc['parts']} evidence {fc['evidence']} -> {fc['class']}")
        for r in out["census"]["flagged_regions"]:
            print(f"FLAGGED {r['name']} {r['class']} max {r['max_cells']} cells, box {r['bbox_lo']}..{r['bbox_hi']} (tiers {r['tiers']})")
    flagged = (out.get("census") or {}).get("flagged_regions")
    out["runs"] = [run_horizon(d, flagged=flagged) for d in args.run]
    for r in out["runs"]:
        print(f"[{r['run']}] never-in-window {r['never_in_window']} cells ({r['window_origins']}), {len(r['components'])} component(s), "
              f"live clusters at {r['at']} {r['live_clusters_at_end']}, horizon gaps {r['gaps']}")
        for e in r.get("flagged_region_evidence", []):
            print(f"    region {e['region']} {e['class']}: a cluster in {e['frames_with_cluster']} of {e['frames']} frontier frames "
                  f"(t+{e['first_t_rel']}..t+{e['last_t_rel']}, max {e['max_cells']} cells, last at {e['at']})")
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(out, fh, indent=1, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
