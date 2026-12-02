# SPDX-License-Identifier: Apache-2.0
"""Flight lifecycle from gz truth: liftoff, mission loss, tilt crash, capture integrity, z stats."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .truth import Track

AIRBORNE_Z = 0.3
# The pilot never lands, so grounded longer than this after liftoff is a mission loss.
GROUNDED_LOSS_S = 2.0
TILT_CRASH_DEG = 90.0
TILT_SUSTAIN_S = 1.0

TRUTH_END_SLACK_S = 1.0
TRUTH_MAX_GAP_S = 0.5

Z_STATS_SKIP_AFTER_LIFTOFF_S = 10.0
Z_STATS_SKIP_BEFORE_END_S = 5.0
Z_STATS_MIN_WINDOW_S = 5.0


@dataclass
class Lifecycle:
    liftoff_t: Optional[float]
    last_airborne_t: Optional[float]
    airborne_s: float
    grounded_stretches: List[Tuple[float, float]]
    grounded_max_s: float
    mission_loss_t: Optional[float]
    tilt_crash: Optional[Tuple[float, float]]  # (t_start, duration)
    max_tilt_deg: float
    net_displacement_60s_m: Optional[float]
    truth_rate_hz: float

    def as_dict(self):
        return asdict(self)


def _runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    if mask.size == 0:
        return out
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    starts = np.nonzero(d == 1)[0]
    ends = np.nonzero(d == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def lifecycle(track: Track, end_t: Optional[float] = None, airborne_z: float = AIRBORNE_Z, grounded_loss_s: float = GROUNDED_LOSS_S) -> Lifecycle:
    n = len(track)
    if n == 0:
        return Lifecycle(None, None, 0.0, [], 0.0, None, None, 0.0, None, 0.0)
    if end_t is None:
        end_t = float(track.t[-1])
    air = track.z > airborne_z
    tilt = track.tilt_deg()
    max_tilt = float(tilt[air].max()) if air.any() else 0.0
    if not air.any():
        return Lifecycle(None, None, 0.0, [], 0.0, None, None, max_tilt, None, track.rate_hz())
    ia = np.nonzero(air)[0]
    liftoff = float(track.t[ia[0]])
    last_air = float(track.t[ia[-1]])
    dt = float(np.median(np.diff(track.t)))
    airborne_s = float(air.sum() * dt)

    grounded: List[Tuple[float, float]] = []
    after = (track.t > liftoff) & (track.t <= end_t)
    for s, e in _runs((~air) & after):
        dur = float(track.t[e] - track.t[s])
        if dur > grounded_loss_s:
            grounded.append((float(track.t[s]), dur))
    gmax = max((d for _, d in grounded), default=0.0)
    loss_t = grounded[0][0] if grounded else None

    crash = None
    for s, e in _runs(tilt >= TILT_CRASH_DEG):
        dur = float(track.t[e] - track.t[s])
        if dur >= TILT_SUSTAIN_S:
            crash = (float(track.t[s]), dur)
            break

    disp60 = None
    w = (track.t >= liftoff) & (track.t <= liftoff + 60.0)
    if w.any():
        p0 = track.xyz[ia[0]]
        disp60 = float(np.max(np.linalg.norm(track.xyz[w][:, :2] - p0[:2], axis=1)))
    return Lifecycle(liftoff, last_air, airborne_s, grounded, gmax, loss_t, crash, max_tilt, disp60, track.rate_hz())


def truth_state_at(track: Track, t: float, tol_s: float = 1.0) -> Optional[Tuple[float, float]]:
    if len(track) == 0:
        return None
    j = int(np.argmin(np.abs(track.t - t)))
    if abs(track.t[j] - t) > tol_s:
        return None
    return float(track.z[j]), float(track.tilt_deg()[j])


def truth_integrity(track: Track, arm_t: Optional[float], end_t: Optional[float], liftoff_t: Optional[float],
                    end_slack_s: float = TRUTH_END_SLACK_S, max_gap_s: float = TRUTH_MAX_GAP_S) -> Dict:
    out: Dict = {"n": len(track), "t_first": None, "t_last": None, "covers_arm": None, "covers_end": None,
                 "max_gap_after_liftoff_s": None, "max_gap_at": None, "gap_basis": None, "reasons": []}
    if len(track) == 0:
        out["reasons"].append("no truth samples")
        return out
    out["t_first"] = float(track.t[0])
    out["t_last"] = float(track.t[-1])
    if arm_t is not None:
        out["covers_arm"] = bool(track.t[0] <= arm_t)
        if not out["covers_arm"]:
            out["reasons"].append(f"truth capture starts {track.t[0] - arm_t:.1f} s after arming")
    if end_t is not None:
        out["covers_end"] = bool(track.t[-1] >= end_t - end_slack_s)
        if not out["covers_end"]:
            out["reasons"].append(f"truth capture ends {end_t - track.t[-1]:.1f} s before the end mark (> {end_slack_s:.0f} s)")
    if liftoff_t is not None:
        g = track.gap_stats(t_from=liftoff_t, t_to=end_t)
        out["max_gap_after_liftoff_s"] = g["max_gap_s"]
        out["max_gap_at"] = g["t_at"]
        out["gap_basis"] = g["basis"]
        if g["max_gap_s"] is not None and g["max_gap_s"] > max_gap_s:
            out["reasons"].append(f"truth sample gap {g['max_gap_s']:.2f} s ({g['basis']} time) after liftoff > {max_gap_s:.1f} s")
    return out


def airborne_z_stats(track: Track, life: Lifecycle, band: Tuple[float, float], tol_m: float = 0.2, level_tilt_deg: float = 25.0) -> Dict:
    """Level cruise z percentiles; crashes are cut so they read as FAIL, not out-of-band VOID."""
    out: Dict = {"window": None, "n": 0, "p5": None, "p50": None, "p95": None, "in_band_fraction": None, "band_tol": [band[0] - tol_m, band[1] + tol_m]}
    if life.liftoff_t is None or life.last_airborne_t is None:
        return out
    w0 = life.liftoff_t + Z_STATS_SKIP_AFTER_LIFTOFF_S
    w1 = life.last_airborne_t - Z_STATS_SKIP_BEFORE_END_S
    if life.mission_loss_t is not None:
        w1 = min(w1, life.mission_loss_t)
    if life.tilt_crash is not None:
        w1 = min(w1, life.tilt_crash[0])
    if w1 - w0 < Z_STATS_MIN_WINDOW_S:
        return out
    m = (track.t >= w0) & (track.t <= w1) & (track.z > AIRBORNE_Z) & (track.tilt_deg() < level_tilt_deg)
    if m.sum() < 10:
        return out
    z = track.z[m]
    out.update({"window": [w0, w1], "n": int(m.sum()), "p5": float(np.percentile(z, 5)), "p50": float(np.percentile(z, 50)), "p95": float(np.percentile(z, 95)),
                "in_band_fraction": float(np.mean((z >= band[0] - tol_m) & (z <= band[1] + tol_m)))})
    return out
