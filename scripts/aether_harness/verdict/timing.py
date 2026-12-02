# SPDX-License-Identifier: Apache-2.0
"""Timing and registration verdict rows (pure numpy); a threshold change bumps JUDGE_VERSION."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

STAMP_BIAS_P50_MAX_S = 0.05
STAMP_BIAS_TAIL_MAX_S = 0.10
PAIRING_PASS_MS = 12.0
PAIRING_WARN_MS = 50.0
CLOUD_AGE_PASS_MS = 250.0
CYCLE_DEV_BUDGET_MS = 50.0
CYCLE_JETSON_BUDGET_MS = 100.0
RING_FEED_STARVED_P50 = 2.0
MAP_INTEGRITY_WARN_FRACTION = 0.01

STAMP_BIAS_VOID_TEXT = "odom stamps not on the planning clock: registration invalid, not a planner measurement"


@dataclass
class Percentiles:
    n: int
    p5: float
    p50: float
    p95: float
    max: float

    def as_dict(self) -> Dict:
        return asdict(self)


def percentiles(values: Sequence[float]) -> Optional[Percentiles]:
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None
    p5, p50, p95 = (float(v) for v in np.percentile(a, (5, 50, 95)))
    return Percentiles(int(a.size), p5, p50, p95, float(a.max()))


def flight_window(arm_t: Optional[float], liftoff_t: Optional[float], end_t: Optional[float]) -> Tuple[Optional[float], Optional[float], str]:
    if arm_t is not None:
        return float(arm_t), (None if end_t is None else float(end_t)), "arm..end" if end_t is not None else "arm..open"
    if liftoff_t is not None:
        return float(liftoff_t), (None if end_t is None else float(end_t)), "liftoff..end" if end_t is not None else "liftoff..open"
    return None, (None if end_t is None else float(end_t)), "whole run (no arm/liftoff reference)"


def window_mask(t: np.ndarray, t_from: Optional[float], t_to: Optional[float]) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    m = np.ones(t.shape, dtype=bool)
    if t_from is not None:
        m &= t >= t_from
    if t_to is not None:
        m &= t <= t_to
    return m


def percentiles_in_window(t: np.ndarray, values: np.ndarray, t_from: Optional[float], t_to: Optional[float]) -> Optional[Percentiles]:
    v = np.asarray(values, dtype=float)
    m = window_mask(t, t_from, t_to) & np.isfinite(v)
    return percentiles(v[m]) if m.any() else None


def counter_increment_in_window(t: np.ndarray, counter: np.ndarray, t_from: Optional[float], t_to: Optional[float]) -> Optional[int]:
    """Counter is cumulative; baseline is 0 with no pre-window sample, so no drop is hidden."""
    t = np.asarray(t, dtype=float)
    c = np.asarray(counter, dtype=float)
    fin = np.isfinite(c)
    inwin = window_mask(t, t_from, t_to) & fin
    if not inwin.any():
        return None
    baseline = 0.0
    if t_from is not None:
        before = fin & (t < t_from)
        if before.any():
            baseline = float(c[before][np.argmax(t[before])])
    return int(round(float(np.max(c[inwin])) - baseline))


def stamp_bias(odom_t: np.ndarray, odom_stamp: np.ndarray, tgt_t: np.ndarray, tgt_stamp: np.ndarray) -> Optional[Percentiles]:
    """Signed odom stamp bias in s; odom outside the target span is skipped to avoid false bias."""
    ot = np.asarray(odom_t, dtype=float)
    os_ = np.asarray(odom_stamp, dtype=float)
    tt = np.asarray(tgt_t, dtype=float)
    ts = np.asarray(tgt_stamp, dtype=float)
    if tt.size < 2 or ot.size == 0:
        return None
    order = np.argsort(tt)
    tt, ts = tt[order], ts[order]
    in_span = (ot >= tt[0]) & (ot <= tt[-1])
    if not in_span.any():
        return None
    do = ot[in_span] - os_[in_span]
    dt = np.interp(ot[in_span], tt, tt - ts)
    return percentiles(do - dt)


def stamp_bias_read(p: Optional[Percentiles]) -> Tuple[str, List[str]]:
    if p is None:
        return "VOID", ["stamp bias unmeasured (no /odom + /aether/target overlap in the bag)"]
    reasons: List[str] = []
    if abs(p.p50) > STAMP_BIAS_P50_MAX_S:
        reasons.append(f"|p50| {abs(p.p50):.3f} s > {STAMP_BIAS_P50_MAX_S} s")
    tail = max(abs(p.p5), abs(p.p95))
    if tail > STAMP_BIAS_TAIL_MAX_S:
        reasons.append(f"tail |p5/p95| {tail:.3f} s > {STAMP_BIAS_TAIL_MAX_S} s")
    if reasons:
        return "VOID", [STAMP_BIAS_VOID_TEXT + " (" + "; ".join(reasons) + ")"]
    return "PASS", []


def pairing_read(p95_ms: Optional[float]) -> Tuple[str, str]:
    if p95_ms is None:
        return "VOID", "odom_pair_dt_ms unmeasured (no /aether/diagnostics with the P2 bridge timing keys in the bag, or none inside the flight window)"
    if p95_ms <= PAIRING_PASS_MS:
        return "PASS", ""
    if p95_ms <= PAIRING_WARN_MS:
        return "WARN", f"p95 {p95_ms:.1f} ms > {PAIRING_PASS_MS:.0f} ms (one odom period): pairing degraded; verdict unaffected"
    return "VOID", f"p95 {p95_ms:.1f} ms > {PAIRING_WARN_MS:.0f} ms: clouds registered against a stale pose (ring starvation or stamp domain); registration invalid, not a planner measurement"


def cloud_age_read(p95_ms: Optional[float]) -> Tuple[str, str]:
    if p95_ms is None:
        return "WARN", "cloud_age_ms unmeasured (no /aether/diagnostics with the P2 bridge timing keys in the bag)"
    if p95_ms <= CLOUD_AGE_PASS_MS:
        return "PASS", ""
    return "WARN", f"p95 {p95_ms:.0f} ms > {CLOUD_AGE_PASS_MS:.0f} ms: the planner consumes old frames (gz render / bridge lag, not the planner); verdict unaffected"


def cycle_time_read(p95_ms: Optional[float]) -> Tuple[str, str]:
    if p95_ms is None:
        return "WARN", "cycle_time_ms unmeasured (no /aether/diagnostics in the bag)"
    if p95_ms <= CYCLE_DEV_BUDGET_MS:
        return "PASS", ""
    if p95_ms <= CYCLE_JETSON_BUDGET_MS:
        return "WARN", f"p95 {p95_ms:.1f} ms > {CYCLE_DEV_BUDGET_MS:.0f} ms dev-GPU budget (within the {CYCLE_JETSON_BUDGET_MS:.0f} ms Jetson/spec budget); verdict unaffected"
    return "WARN", f"p95 {p95_ms:.1f} ms > {CYCLE_JETSON_BUDGET_MS:.0f} ms Jetson/spec budget (and the {CYCLE_DEV_BUDGET_MS:.0f} ms dev budget); verdict unaffected"


def cloud_drops_read(stale: Optional[int], tf_drops: Optional[int], cloud_count: Optional[int]) -> Tuple[str, str]:
    if stale is None and tf_drops is None:
        return "WARN", "drop counters unmeasured (no /aether/diagnostics with the P2 bridge timing keys in the bag, or none inside the flight window)"
    stale_i = int(stale or 0)
    tf_i = int(tf_drops or 0)
    if stale_i == 0 and tf_i == 0:
        return "PASS", ""
    frac = f" = {100.0 * tf_i / cloud_count:.2f} % of {cloud_count} clouds" if cloud_count else ""
    return "WARN", f"in flight: clouds_dropped_stale={stale_i} tf_drops={tf_i}{frac} (H0 gate: stale == 0, tf_drops < 1 % of clouds); verdict unaffected"


def ring_feed_read(p50_count: Optional[float]) -> Tuple[str, str]:
    if p50_count is None:
        return "WARN", "ring_count unmeasured (no /aether/diagnostics with the P2 bridge timing keys in the bag)"
    if p50_count < RING_FEED_STARVED_P50:
        return "WARN", f"ring_count p50 {p50_count:.1f} < {RING_FEED_STARVED_P50:.0f}: executor starvation (~1 odom sample per plan cycle regardless of QoS depth, ruling 2); verdict unaffected"
    return "PASS", ""


def map_integrity_read(fraction: Optional[float]) -> Tuple[str, str]:
    if fraction is None:
        return "WARN", "observed-FREE-in-solid fraction unmeasured (no coverage read)"
    if fraction <= MAP_INTEGRITY_WARN_FRACTION:
        return "PASS", ""
    return "WARN", f"observed-FREE-in-solid {100.0 * fraction:.2f} % > {100.0 * MAP_INTEGRITY_WARN_FRACTION:.0f} % (registration residual; VOID gate stays 3 %); verdict unaffected"


def time_to_done(done_entry_t: Optional[float], liftoff_t: Optional[float], arm_t: Optional[float]) -> Dict[str, Optional[float]]:
    def _d(ref: Optional[float]) -> Optional[float]:
        if done_entry_t is None or ref is None:
            return None
        return round(done_entry_t - ref, 1)

    return {"done_entry_t": done_entry_t, "from_liftoff_s": _d(liftoff_t), "from_arm_s": _d(arm_t)}
