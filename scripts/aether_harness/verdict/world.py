# SPDX-License-Identifier: Apache-2.0
"""World geometry from the flown SDF: solids, distances, rooms, doorways."""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

EXCLUDED_MODELS = ("ground_plane", "roof", "sun")
ROOMS = ("WEST", "NORTH", "EAST", "SOUTH")

EXPECTED_SOLIDS = {(42, "rooms"): 28, (43, "rooms"): 28}

_WORLD_SEED_RE = re.compile(r"^aether_gen_seed_(\d+)$")


def seed_from_world_name(world_name: str) -> Optional[int]:
    m = _WORLD_SEED_RE.match(world_name.strip())
    return int(m.group(1)) if m else None


def layout_from_solids(solids: Sequence["Solid"]) -> str:
    names = {s.name for s in solids}
    return "rooms" if {"part_v_n", "part_v_s", "part_h_e", "part_h_w"} <= names else "single"


@dataclass(frozen=True)
class Solid:
    name: str
    kind: str
    cx: float
    cy: float
    cz: float
    hx: float
    hy: float
    hz: float

    @property
    def zmin(self) -> float:
        return self.cz - self.hz

    @property
    def zmax(self) -> float:
        return self.cz + self.hz

    @property
    def xmin(self) -> float:
        return self.cx - self.hx

    @property
    def xmax(self) -> float:
        return self.cx + self.hx

    @property
    def ymin(self) -> float:
        return self.cy - self.hy

    @property
    def ymax(self) -> float:
        return self.cy + self.hy


_MODEL_RE = re.compile(r"<model\s+name=['\"]([^'\"]+)['\"]>(.*?)</model>", re.S)
_POSE_RE = re.compile(r"<pose>\s*([^<]+?)\s*</pose>")
_BOX_RE = re.compile(r"<box>\s*<size>\s*([^<]+?)\s*</size>\s*</box>")
_CYL_BLOCK_RE = re.compile(r"<cylinder>(.*?)</cylinder>", re.S)
_RADIUS_RE = re.compile(r"<radius>\s*([^<]+?)\s*</radius>")
_LENGTH_RE = re.compile(r"<length>\s*([^<]+?)\s*</length>")
_WORLD_RE = re.compile(r"<world\b[^>]*\bname\s*=\s*[\"']([^\"']+)[\"']")


def world_name_from_sdf_text(text: str) -> str:
    m = _WORLD_RE.search(text)
    if m is None:
        raise ValueError("SDF has no <world name=...>")
    return m.group(1)


def parse_sdf_solids(path: str) -> List[Solid]:
    with open(path, "r", encoding="utf-8") as fh:
        text = fh.read()
    solids: List[Solid] = []
    for m in _MODEL_RE.finditer(text):
        name, body = m.group(1), m.group(2)
        if name in EXCLUDED_MODELS:
            continue
        pm = _POSE_RE.search(body)
        if pm is None:
            raise ValueError(f"{path}: model '{name}' has no <pose>")
        pose = [float(v) for v in pm.group(1).split()]
        if len(pose) < 3:
            raise ValueError(f"{path}: model '{name}' pose has {len(pose)} numbers (need >= 3)")
        cx, cy, cz = pose[0], pose[1], pose[2]
        bm = _BOX_RE.search(body)
        cm = _CYL_BLOCK_RE.search(body)
        if bm is not None:
            sx, sy, sz = (float(v) for v in bm.group(1).split()[:3])
            solids.append(Solid(name, "box", cx, cy, cz, sx / 2, sy / 2, sz / 2))
        elif cm is not None:
            rm_ = _RADIUS_RE.search(cm.group(1))
            lm = _LENGTH_RE.search(cm.group(1))
            if rm_ is None or lm is None:
                raise ValueError(f"{path}: model '{name}' cylinder lacks radius/length")
            r = float(rm_.group(1))
            length = float(lm.group(1))
            solids.append(Solid(name, "cylinder", cx, cy, cz, r, r, length / 2))
        else:
            raise ValueError(f"{path}: model '{name}' has no box/cylinder geometry (unsupported solid would be invisible)")
    if not solids:
        raise ValueError(f"no solids parsed from {path}")
    return solids


def distance_to_solid(s: Solid, x: float, y: float, z: float) -> float:
    dz = max(abs(z - s.cz) - s.hz, 0.0)
    if s.kind == "box":
        dx = max(abs(x - s.cx) - s.hx, 0.0)
        dy = max(abs(y - s.cy) - s.hy, 0.0)
        return math.sqrt(dx * dx + dy * dy + dz * dz)
    dr = max(math.hypot(x - s.cx, y - s.cy) - s.hx, 0.0)
    return math.hypot(dr, dz)


def min_distance_array(
    solids: Sequence[Solid], xyz: np.ndarray
) -> Tuple[np.ndarray, np.ndarray]:
    n = xyz.shape[0]
    best = np.full(n, np.inf)
    best_idx = np.full(n, -1, dtype=int)
    for i, s in enumerate(solids):
        dz = np.maximum(np.abs(xyz[:, 2] - s.cz) - s.hz, 0.0)
        if s.kind == "box":
            dx = np.maximum(np.abs(xyz[:, 0] - s.cx) - s.hx, 0.0)
            dy = np.maximum(np.abs(xyz[:, 1] - s.cy) - s.hy, 0.0)
            d = np.sqrt(dx * dx + dy * dy + dz * dz)
        else:
            dr = np.maximum(np.hypot(xyz[:, 0] - s.cx, xyz[:, 1] - s.cy) - s.hx, 0.0)
            d = np.hypot(dr, dz)
        closer = d < best
        best[closer] = d[closer]
        best_idx[closer] = i
    return best, best_idx


def segment_intersects_box(
    p0: Sequence[float], p1: Sequence[float], s: Solid, inflate: float = 0.0
) -> bool:
    lo = (s.xmin - inflate, s.ymin - inflate, s.zmin - inflate)
    hi = (s.xmax + inflate, s.ymax + inflate, s.zmax + inflate)
    tmin, tmax = 0.0, 1.0
    for a in range(3):
        d = p1[a] - p0[a]
        if abs(d) < 1e-12:
            if p0[a] < lo[a] or p0[a] > hi[a]:
                return False
            continue
        t1 = (lo[a] - p0[a]) / d
        t2 = (hi[a] - p0[a]) / d
        if t1 > t2:
            t1, t2 = t2, t1
        tmin = max(tmin, t1)
        tmax = min(tmax, t2)
        if tmin > tmax:
            return False
    return True


def wall_like(solids: Iterable[Solid]) -> List[Solid]:
    return [s for s in solids if s.name.startswith(("wall_", "part_"))]


@dataclass(frozen=True)
class Regions:
    c: float
    H: float
    D: float  # doorway width
    interior_half: float

    def room_of(self, x: float, y: float, margin: float = 0.0) -> str:
        c, m = self.c, margin
        if abs(x) < c and abs(y) < c:
            return "HUB"
        if x < -c - m and y < c - m:
            return "WEST"
        if y > c + m and x < c - m:
            return "NORTH"
        if x > c + m and y > -c + m:
            return "EAST"
        if y < -c - m and x > -c + m:
            return "SOUTH"
        return "SEAM"

    def room_of_array(self, x: np.ndarray, y: np.ndarray, margin: float = 0.0) -> np.ndarray:
        c, m = self.c, margin
        out = np.full(x.shape, "SEAM", dtype=object)
        out[(x < -c - m) & (y < c - m)] = "WEST"
        out[(y > c + m) & (x < c - m)] = "NORTH"
        out[(x > c + m) & (y > -c + m)] = "EAST"
        out[(y < -c - m) & (x > -c + m)] = "SOUTH"
        out[(np.abs(x) < c) & (np.abs(y) < c)] = "HUB"
        return out

    def doorways(self) -> Dict[str, Tuple[str, float, float, float]]:
        """room -> (axis, plane, gap_lo, gap_hi); the gap lies on the other axis."""
        c, H, D = self.c, self.H, self.D
        return {
            "WEST": ("x", -c, H - D, H),
            "NORTH": ("y", c, H - D, H),
            "EAST": ("x", c, -H, -H + D),
            "SOUTH": ("y", -c, -H, -H + D),
        }


def regions_from_solids(solids: Sequence[Solid]) -> Regions:
    by = {s.name: s for s in solids}
    for need in ("part_v_n", "part_h_e", "part_v_s", "part_h_w", "wall_west"):
        if need not in by:
            raise ValueError(f"SDF lacks {need}; not a rooms-layout world")
    pvn = by["part_v_n"]
    t = 2.0 * pvn.hx
    c = abs(pvn.cx)
    H = c - t / 2.0
    D = H - pvn.ymax
    interior_half = abs(by["wall_west"].cx) - by["wall_west"].hx
    return Regions(c=c, H=H, D=D, interior_half=interior_half)


def doorway_crossings(
    regions: Regions, t: np.ndarray, x: np.ndarray, y: np.ndarray
) -> List[Tuple[float, str, str]]:
    out: List[Tuple[float, str, str]] = []
    if len(t) < 2:
        return out
    for room, (axis, plane, lo, hi) in regions.doorways().items():
        a = x if axis == "x" else y
        b = y if axis == "x" else x
        s0 = a[:-1] - plane
        s1 = a[1:] - plane
        # Half-open sign test so a sample exactly ON the plane counts once.
        cross = ((s0 >= 0) & (s1 < 0)) | ((s0 < 0) & (s1 >= 0))
        idx = np.nonzero(cross)[0]
        for i in idx:
            denom = s0[i] - s1[i]
            frac = s0[i] / denom if denom != 0 else 0.0
            bc = b[i] + frac * (b[i + 1] - b[i])
            if not (lo < bc < hi):
                continue
            outward = (a[i + 1] - a[i]) * (1.0 if plane > 0 else -1.0) > 0
            tc = float(t[i] + frac * (t[i + 1] - t[i]))
            if outward:
                out.append((tc, "HUB", room))
            else:
                out.append((tc, room, "HUB"))
    out.sort(key=lambda e: e[0])
    return out
