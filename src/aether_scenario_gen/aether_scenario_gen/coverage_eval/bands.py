# SPDX-License-Identifier: Apache-2.0
"""Flight and gain bands for coverage evaluation."""
import math
from dataclasses import dataclass
from typing import Optional, Tuple

# Metres; must match the launch default of gain_band_margin_z.
DEFAULT_GAIN_MARGIN = 0.0

FALLBACK_FLIGHT_MIN_M = 1.0
FALLBACK_FLIGHT_MAX_M = 3.5
FALLBACK_TAKEOFF_ALT_M = 2.0

BAND_SOURCE_IMPORTED = "imported"
BAND_SOURCE_FALLBACK = "fallback"
BAND_SOURCE_OVERRIDE = "override"


@dataclass(frozen=True)
class BandSource:
    """Flight band and takeoff altitude (metres, ENU z up) and where they came from."""

    flight_min: float
    flight_max: float
    takeoff_alt: float
    source: str


def flight_band_source() -> BandSource:
    try:
        from aether_pilot import altitude
    except ImportError:
        return BandSource(
            flight_min=FALLBACK_FLIGHT_MIN_M,
            flight_max=FALLBACK_FLIGHT_MAX_M,
            takeoff_alt=FALLBACK_TAKEOFF_ALT_M,
            source=BAND_SOURCE_FALLBACK,
        )
    return BandSource(
        flight_min=altitude.MIN_ALT_M_ENU,
        flight_max=altitude.MAX_ALT_M_ENU,
        takeoff_alt=altitude.TAKEOFF_ALT_M_ENU,
        source=BAND_SOURCE_IMPORTED,
    )


def resolve_band_source(
    flight_band_override: Optional[Tuple[float, float]] = None,
) -> BandSource:
    resolved = flight_band_source()
    if flight_band_override is None:
        return resolved
    lo, hi = flight_band_override
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise ValueError(
            f"--flight-band values must be finite, got ({lo!r}, {hi!r})"
        )
    if hi <= lo:
        raise ValueError(
            f"--flight-band is degenerate: MAX ({hi!r}) must be strictly "
            f"greater than MIN ({lo!r})"
        )
    return BandSource(
        flight_min=lo,
        flight_max=hi,
        takeoff_alt=resolved.takeoff_alt,
        source=BAND_SOURCE_OVERRIDE,
    )


def gain_band(
    flight_min: float, flight_max: float, margin: float
) -> Tuple[float, float]:
    if not (
        math.isfinite(flight_min)
        and math.isfinite(flight_max)
        and math.isfinite(margin)
    ):
        raise ValueError(
            f"gain band inputs must be finite, got flight=({flight_min!r}, "
            f"{flight_max!r}), margin={margin!r}"
        )
    if flight_max <= flight_min:
        raise ValueError(
            f"flight band is degenerate: flight_max ({flight_max!r}) must be "
            f"strictly greater than flight_min ({flight_min!r})"
        )
    if margin < 0.0:
        raise ValueError(f"gain-band margin must be >= 0, got {margin!r}")
    return (flight_min - margin, flight_max + margin)
