# SPDX-License-Identifier: Apache-2.0
"""Rooms entered: a sustained dwell well inside the room plus a doorway crossing into it."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .truth import Track
from .world import ROOMS, Regions, doorway_crossings

MARGIN_M = 2.0
DWELL_S = 5.0
DWELL_GAP_S = 0.5
LOOSE_MARGIN_M = 0.5
LOOSE_DWELL_S = 1.0
AIRBORNE_Z = 0.3
Z_MIN_QUALIFY = 0.7
TILT_MAX_DEG = 25.0


@dataclass
class QuadrantReport:
    entered: List[str] = field(default_factory=list)
    entered_strict: List[str] = field(default_factory=list)
    entered_loose: List[str] = field(default_factory=list)
    entered_by_dwell: List[str] = field(default_factory=list)
    entered_by_door: List[str] = field(default_factory=list)
    dwell_s: Dict[str, float] = field(default_factory=dict)
    dwell_loose_s: Dict[str, float] = field(default_factory=dict)
    census_pct: Dict[str, float] = field(default_factory=dict)
    transits: List[Tuple[float, str, str]] = field(default_factory=list)
    airborne_samples: int = 0
    observed_free_cells: Optional[Dict[str, int]] = None

    @property
    def count(self) -> int:
        return len(self.entered)

    def as_dict(self) -> Dict:
        return {
            "entered": self.entered,
            "entered_count": self.count,
            "entered_strict": self.entered_strict,
            "entered_loose": self.entered_loose,
            "entered_by_dwell": self.entered_by_dwell,
            "entered_by_door": self.entered_by_door,
            "dwell_s": self.dwell_s,
            "dwell_loose_s": self.dwell_loose_s,
            "census_pct": self.census_pct,
            "transits": [list(t) for t in self.transits],
            "airborne_samples": self.airborne_samples,
            "observed_free_cells": self.observed_free_cells,
            "rule": f"contiguous dwell >= {DWELL_S:.0f} s, {MARGIN_M:.1f} m inside the partition centreline, z >= {Z_MIN_QUALIFY}, tilt < {TILT_MAX_DEG:.0f} deg, AND a doorway crossing into the room",
        }


def _longest_run_s(mask: np.ndarray, t: np.ndarray, gap_s: float) -> float:
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return 0.0
    best = 0.0
    start = idx[0]
    prev = idx[0]
    for i in idx[1:]:
        if t[i] - t[prev] > gap_s:
            best = max(best, float(t[prev] - t[start]))
            start = i
        prev = i
    best = max(best, float(t[prev] - t[start]))
    return best


def quadrant_census(
    track: Track,
    regions: Regions,
    margin_m: float = MARGIN_M,
    dwell_s: float = DWELL_S,
    airborne_z: float = AIRBORNE_Z,
    z_min: float = Z_MIN_QUALIFY,
    tilt_max_deg: float = TILT_MAX_DEG,
) -> QuadrantReport:
    rep = QuadrantReport()
    n = len(track)
    if n == 0:
        return rep
    airborne = track.z > airborne_z
    rep.airborne_samples = int(airborne.sum())
    if rep.airborne_samples == 0:
        return rep
    dt = float(np.median(np.diff(track.t))) if n > 1 else 0.02
    tilt = track.tilt_deg()

    rooms_plain = regions.room_of_array(track.x, track.y, 0.0)
    for r in ("HUB",) + ROOMS + ("SEAM",):
        rep.census_pct[r] = float(100.0 * np.sum(airborne & (rooms_plain == r)) / rep.airborne_samples)

    qual = airborne & (track.z >= z_min) & (tilt < tilt_max_deg)
    rooms_m = regions.room_of_array(track.x, track.y, margin_m)
    rooms_loose = regions.room_of_array(track.x, track.y, LOOSE_MARGIN_M)
    for r in ROOMS:
        rep.dwell_s[r] = _longest_run_s(qual & (rooms_m == r), track.t, DWELL_GAP_S)
        rep.dwell_loose_s[r] = float(np.sum(qual & (rooms_loose == r)) * dt)
    rep.entered_by_dwell = [r for r in ROOMS if rep.dwell_s[r] >= dwell_s]
    rep.entered_loose = [r for r in ROOMS if rep.dwell_loose_s[r] >= LOOSE_DWELL_S]

    ta = track.t[airborne]
    rep.transits = doorway_crossings(regions, ta, track.x[airborne], track.y[airborne])
    by_door = {to for (_, frm, to) in rep.transits if to in ROOMS}
    rep.entered_by_door = [r for r in ROOMS if r in by_door]
    rep.entered = [r for r in rep.entered_by_dwell if r in by_door]
    rep.entered_strict = list(rep.entered)
    return rep


def room_observed_census(snapshot_path: str, offset: Sequence[float], regions: Regions, band: Tuple[float, float] = (1.0, 3.5)) -> Dict[str, int]:
    xs: List[float] = []
    ys: List[float] = []
    zs: List[float] = []
    with open(snapshot_path, "r") as fh:
        for ln in fh:
            if not ln or ln[0] == "#":
                continue
            parts = ln.rstrip("\n").split(",")
            if len(parts) != 4 or parts[3] != "FREE":
                continue
            xs.append(float(parts[0]))
            ys.append(float(parts[1]))
            zs.append(float(parts[2]))
    if not xs:
        return {r: 0 for r in ("HUB",) + ROOMS + ("SEAM",)}
    x = np.asarray(xs) + float(offset[0])
    y = np.asarray(ys) + float(offset[1])
    z = np.asarray(zs) + float(offset[2])
    inband = (z >= band[0]) & (z <= band[1])
    rooms = regions.room_of_array(x[inband], y[inband], 0.0)
    return {r: int(np.sum(rooms == r)) for r in ("HUB",) + ROOMS + ("SEAM",)}
