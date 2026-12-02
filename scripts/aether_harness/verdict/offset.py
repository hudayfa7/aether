# SPDX-License-Identifier: Apache-2.0
"""Odom to gz frame offset (world = odom + offset): median of wall-clock pairs while airborne."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from .truth import Track

PAIR_TOL_S = 0.03
AIRBORNE_Z = 0.3
TAIL_EXCLUDE_S = 10.0
XY_CONSISTENCY_M = 0.15


@dataclass
class OffsetEstimate:
    offset: Optional[Tuple[float, float, float]]
    n_pairs_airborne: int
    prearm: Optional[Tuple[float, float, float]]
    n_pairs_prearm: int
    xy_consistency_m: Optional[float]
    consistent: Optional[bool]
    method: str

    def as_dict(self):
        return asdict(self)


def _pair(odom_t: np.ndarray, gz: Track, tol: float) -> Tuple[np.ndarray, np.ndarray]:
    if len(gz) == 0 or odom_t.size == 0:
        return np.zeros(0, dtype=int), np.zeros(0, dtype=bool)
    j = np.searchsorted(gz.t, odom_t)
    j0 = np.clip(j - 1, 0, len(gz) - 1)
    j1 = np.clip(j, 0, len(gz) - 1)
    d0 = np.abs(gz.t[j0] - odom_t)
    d1 = np.abs(gz.t[j1] - odom_t)
    best = np.where(d0 <= d1, j0, j1)
    ok = np.minimum(d0, d1) <= tol
    return best, ok


def estimate_offset(
    odom_t: np.ndarray,
    odom_xyz: np.ndarray,
    gz: Track,
    exclude_windows: Sequence[Tuple[float, float]] = (),
    airborne_z: float = AIRBORNE_Z,
    tail_s: float = TAIL_EXCLUDE_S,
    tol: float = PAIR_TOL_S,
    liftoff_t: Optional[float] = None,
) -> OffsetEstimate:
    odom_t = np.asarray(odom_t, dtype=float)
    odom_xyz = np.asarray(odom_xyz, dtype=float).reshape(-1, 3)
    idx, ok = _pair(odom_t, gz, tol)
    if ok.sum() == 0:
        return OffsetEstimate(None, 0, None, 0, None, None, "no wall-clock pairs within tolerance")
    diff = gz.xyz[idx] - odom_xyz
    gz_z = gz.z[idx]
    t_end = float(odom_t[ok].max())
    air = ok & (gz_z > airborne_z) & (odom_t < t_end - tail_s)
    for (w0, w1) in exclude_windows:
        air &= ~((odom_t >= w0) & (odom_t <= w1))
    pre = ok & (gz_z <= airborne_z)
    if liftoff_t is not None:
        pre &= odom_t < liftoff_t
    off = tuple(float(round(v, 2)) for v in np.median(diff[air], axis=0)) if air.sum() > 0 else None
    prearm = tuple(float(round(v, 2)) for v in np.median(diff[pre], axis=0)) if pre.sum() > 0 else None
    cons = None
    consistent = None
    if off is not None and prearm is not None:
        cons = float(np.hypot(off[0] - prearm[0], off[1] - prearm[1]))
        consistent = cons <= XY_CONSISTENCY_M
    method = "airborne median" if off is not None else ("prearm median (never airborne)" if prearm is not None else "none")
    if off is None and prearm is not None:
        off = prearm
    return OffsetEstimate(off, int(air.sum()), prearm, int(pre.sum()), cons, consistent, method)


def offset_from_plan_lines(plan_pos: List[Tuple[float, Tuple[float, float, float]]], gz: Track, **kw) -> OffsetEstimate:
    """Fallback without a bag: Plan pos lines (odom frame) as a coarse odom track."""
    if not plan_pos:
        return OffsetEstimate(None, 0, None, 0, None, None, "no plan lines")
    t = np.array([p[0] for p in plan_pos])
    xyz = np.array([p[1] for p in plan_pos])
    kw.setdefault("tol", 0.5)
    return estimate_offset(t, xyz, gz, **kw)
