# SPDX-License-Identifier: Apache-2.0
"""Wall-contact detection from simulator ground truth against the world's solids."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence

import numpy as np

from .truth import Track
from .world import Solid, min_distance_array

PROXIMITY_M = 0.45
STANDOFF_M = PROXIMITY_M
CALIBRATED_STANDOFF_M = 0.35
BODY_CERTAIN_M = 0.25
ACCEL_EXCURSION_DMIN_M = 0.6
AIRBORNE_Z = 0.3
EPISODE_GAP_S = 2.0
TILT_CORROBORATE_DEG = 25.0
ACCEL_CORROBORATE_MS2 = 4.0
CORROBORATION_WINDOW_S = 5.0
APPROACH_WINDOW_S = 1.0


@dataclass
class Episode:
    idx: int
    t_start: float
    t_end: float
    model: str
    dmin: float
    z_min: float
    z_max: float
    v_in: float
    v_in_max: float
    tilt_pk: float
    t_tilt_pk: float
    accel_pk: float
    corroborated: bool
    reason: str
    n_samples: int
    models_touched: List[str] = field(default_factory=list)
    certain: bool = False
    via_accel_excursion: bool = False

    def as_dict(self) -> Dict:
        return asdict(self)


@dataclass
class ContactReport:
    episodes: List[Episode] = field(default_factory=list)
    proximity_samples: int = 0
    proximity_samples_calibrated_0p35: int = 0
    accel_excursion_samples: int = 0
    tilt_excursions: List[Dict] = field(default_factory=list)
    accel_excursions: List[Dict] = field(default_factory=list)
    max_tilt_deg: float = 0.0
    t_max_tilt: Optional[float] = None
    standoff_m: float = PROXIMITY_M
    liftoff_t: Optional[float] = None
    flight_end_t: Optional[float] = None
    derivative_basis: str = "wall"

    @property
    def contacts(self) -> List[Episode]:
        return [e for e in self.episodes if e.corroborated]

    @property
    def near_misses(self) -> List[Episode]:
        return [e for e in self.episodes if not e.corroborated]

    def as_dict(self) -> Dict:
        return {
            "standoff_m": self.standoff_m,
            "body_certain_m": BODY_CERTAIN_M,
            "accel_excursion_dmin_m": ACCEL_EXCURSION_DMIN_M,
            "proximity_samples": self.proximity_samples,
            "proximity_samples_at_0p35": self.proximity_samples_calibrated_0p35,
            "accel_excursion_samples": self.accel_excursion_samples,
            "episodes": [e.as_dict() for e in self.episodes],
            "contacts": len(self.contacts),
            "near_misses": len(self.near_misses),
            "tilt_excursions": self.tilt_excursions,
            "accel_excursions": self.accel_excursions,
            "max_tilt_deg": self.max_tilt_deg,
            "t_max_tilt": self.t_max_tilt,
            "liftoff_t": self.liftoff_t,
            "flight_end_t": self.flight_end_t,
            "derivative_basis": self.derivative_basis,
            "conventions": "v_in=speed at first proximity sample; v_in_max=max speed in the 1 s before; tilt/accel window=[t_start,t_end+5s] in-flight; model=solid at dmin; z over episode samples",
        }


def _group_runs(mask: np.ndarray, t: np.ndarray, gap_s: float) -> List[np.ndarray]:
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return []
    groups: List[List[int]] = [[int(idx[0])]]
    for i in idx[1:]:
        if t[i] - t[groups[-1][-1]] <= gap_s:
            groups[-1].append(int(i))
        else:
            groups.append([int(i)])
    return [np.asarray(g) for g in groups]


def _excursion_rows(track: Track, mask: np.ndarray, metric: np.ndarray, dmin: np.ndarray, which: np.ndarray, solids: Sequence[Solid], gap_s: float, key: str) -> List[Dict]:
    rows: List[Dict] = []
    for g in _group_runs(mask, track.t, gap_s):
        j = int(g[np.argmax(metric[g])])
        rows.append({
            "t_start": float(track.t[g[0]]),
            "t_end": float(track.t[g[-1]]),
            key: float(metric[j]),
            "dmin_at": float(dmin[j]),
            "model_at": solids[which[j]].name if which[j] >= 0 else "?",
            "z_min": float(track.z[g].min()),
            "z_max": float(track.z[g].max()),
        })
    return rows


def find_contacts(
    track: Track,
    solids: Sequence[Solid],
    standoff_m: float = PROXIMITY_M,
    airborne_z: float = AIRBORNE_Z,
    gap_s: float = EPISODE_GAP_S,
    tilt_deg: float = TILT_CORROBORATE_DEG,
    accel_ms2: float = ACCEL_CORROBORATE_MS2,
    window_s: float = CORROBORATION_WINDOW_S,
    liftoff_t: Optional[float] = None,
    flight_end_t: Optional[float] = None,
    body_certain_m: float = BODY_CERTAIN_M,
    excursion_dmin_m: float = ACCEL_EXCURSION_DMIN_M,
) -> ContactReport:
    rep = ContactReport(standoff_m=standoff_m, derivative_basis=track.derivative_basis())
    n = len(track)
    if n == 0:
        return rep
    dmin, which = min_distance_array(solids, track.xyz)
    tilt = track.tilt_deg()
    speed = track.speed()
    accel = track.accel_mag()
    if liftoff_t is None:
        air_idx = np.nonzero(track.z > airborne_z)[0]
        liftoff_t = float(track.t[air_idx[0]]) if air_idx.size else None
    rep.liftoff_t = liftoff_t
    rep.flight_end_t = flight_end_t
    if liftoff_t is None:
        return rep
    inflight = track.t >= liftoff_t
    if flight_end_t is not None:
        inflight &= track.t <= flight_end_t
    airborne = inflight & (track.z > airborne_z)
    if airborne.any():
        ia = int(np.argmax(np.where(airborne, tilt, -1.0)))
        rep.max_tilt_deg = float(tilt[ia])
        rep.t_max_tilt = float(track.t[ia])

    prox = inflight & (dmin < standoff_m)
    exc = inflight & (accel > accel_ms2) & (dmin < excursion_dmin_m)
    rep.proximity_samples = int(prox.sum())
    rep.proximity_samples_calibrated_0p35 = int((inflight & (dmin < CALIBRATED_STANDOFF_M)).sum())
    rep.accel_excursion_samples = int(exc.sum())

    dt_med = float(np.median(np.diff(track.t))) if n > 1 else 0.02
    k_app = max(1, int(round(APPROACH_WINDOW_S / max(dt_med, 1e-6))))
    for k, g in enumerate(_group_runs(prox | exc, track.t, gap_s), start=1):
        t0, t1 = float(track.t[g[0]]), float(track.t[g[-1]])
        j = int(g[np.argmin(dmin[g])])
        model = solids[which[j]].name if which[j] >= 0 else "?"
        win = (track.t >= t0) & (track.t <= t1 + window_s) & inflight
        tilt_pk = float(tilt[win].max()) if win.any() else 0.0
        t_tilt_pk = float(track.t[win][np.argmax(tilt[win])]) if win.any() else t0
        accel_pk = float(accel[win].max()) if win.any() else 0.0
        certain = bool(dmin[g].min() < body_certain_m)
        by_tilt = tilt_pk >= tilt_deg
        by_accel = accel_pk > accel_ms2
        parts = [name for ok, name in ((certain, "certain<%.2fm" % body_certain_m), (by_tilt, "tilt"), (by_accel, "accel")) if ok]
        touched = sorted({solids[which[i]].name for i in g if which[i] >= 0 and dmin[i] < standoff_m})
        a0 = max(0, int(g[0]) - k_app)
        rep.episodes.append(
            Episode(
                idx=k,
                t_start=t0,
                t_end=t1,
                model=model,
                dmin=float(dmin[j]),
                z_min=float(track.z[g].min()),
                z_max=float(track.z[g].max()),
                v_in=float(speed[g[0]]),
                v_in_max=float(speed[a0:int(g[0]) + 1].max()),
                tilt_pk=tilt_pk,
                t_tilt_pk=t_tilt_pk,
                accel_pk=accel_pk,
                corroborated=bool(certain or by_tilt or by_accel),
                reason="+".join(parts),
                n_samples=int(g.size),
                models_touched=touched,
                certain=certain,
                via_accel_excursion=bool(not prox[g].any()),
            )
        )

    rep.tilt_excursions = _excursion_rows(track, airborne & (tilt >= tilt_deg), tilt, dmin, which, solids, gap_s, "tilt_max")
    rep.accel_excursions = _excursion_rows(track, exc, accel, dmin, which, solids, gap_s, "accel_max")
    return rep


def contact_windows(rep: ContactReport, pad_s: float = 0.0) -> List[tuple]:
    return [(e.t_start - pad_s, e.t_end + pad_s) for e in rep.episodes]
