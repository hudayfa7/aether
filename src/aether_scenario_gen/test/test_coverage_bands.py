# SPDX-License-Identifier: Apache-2.0
"""Tests for the flight and gain band sources and their validation."""
import os
import sys

import pytest

from aether_scenario_gen.coverage_eval import bands

_PILOT_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "..", "aether_pilot")
)


def test_fallback_band_equals_pilot_altitude_constants():
    assert os.path.isdir(_PILOT_ROOT), f"monorepo layout changed? {_PILOT_ROOT}"
    injected = _PILOT_ROOT not in sys.path
    if injected:
        sys.path.insert(0, _PILOT_ROOT)
    try:
        from aether_pilot import altitude

        assert bands.FALLBACK_FLIGHT_MIN_M == altitude.MIN_ALT_M_ENU
        assert bands.FALLBACK_FLIGHT_MAX_M == altitude.MAX_ALT_M_ENU
        assert bands.FALLBACK_TAKEOFF_ALT_M == altitude.TAKEOFF_ALT_M_ENU
        src = bands.flight_band_source()
        assert src.source == bands.BAND_SOURCE_IMPORTED
        assert src.flight_min == altitude.MIN_ALT_M_ENU
        assert src.flight_max == altitude.MAX_ALT_M_ENU
        assert src.takeoff_alt == altitude.TAKEOFF_ALT_M_ENU
    finally:
        if injected:
            sys.path.remove(_PILOT_ROOT)
            sys.modules.pop("aether_pilot.altitude", None)
            sys.modules.pop("aether_pilot", None)


def test_gain_band_derivation_exact():
    assert bands.gain_band(1.0, 3.5, 1.0) == (0.0, 4.5)
    assert bands.gain_band(1.0, 3.5, 0.0) == (1.0, 3.5)


def test_band_rejects_degenerate():
    with pytest.raises(ValueError):
        bands.gain_band(3.5, 1.0, 1.0)
    with pytest.raises(ValueError):
        bands.gain_band(2.0, 2.0, 1.0)
    with pytest.raises(ValueError):
        bands.gain_band(1.0, 3.5, -0.5)
    with pytest.raises(ValueError):
        bands.resolve_band_source((3.0, 1.0))
