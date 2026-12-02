# SPDX-License-Identifier: Apache-2.0
import math

from aether_pilot.altitude import (
    ASCENT_RELEASE_EPSILON_M,
    MAX_ALT_M_ENU,
    MIN_ALT_M_ENU,
    TAKEOFF_ALT_M_ENU,
    ascent_gate_active,
    clamp_altitude,
    validate_altitude_band,
)
from aether_pilot.smoothing import low_pass


def test_clamp_altitude_below_floor_returns_min():
    out = clamp_altitude(0.2, 1.0, 3.0)
    assert out == 1.0
    assert out >= 1.0


def test_clamp_altitude_above_ceiling_returns_max():
    out = clamp_altitude(9.5, 1.0, 3.0)
    assert out == 3.0
    assert out <= 3.0


def test_clamp_altitude_in_band_is_identity_and_idempotent():
    assert clamp_altitude(2.0, 1.0, 3.0) == 2.0
    for z in (-5.0, 0.2, 1.0, 2.0, 3.0, 9.5, 100.0):
        once = clamp_altitude(z, 1.0, 3.0)
        twice = clamp_altitude(once, 1.0, 3.0)
        assert twice == once, f"not idempotent at z={z}: {once} -> {twice}"


def test_clamp_altitude_boundaries_are_inclusive():
    assert clamp_altitude(1.0, 1.0, 3.0) == 1.0
    assert clamp_altitude(3.0, 1.0, 3.0) == 3.0


def test_validate_altitude_band_rejects_degenerate_and_inverted():
    validate_altitude_band(1.0, 3.0)

    equal_raised = False
    try:
        validate_altitude_band(1.0, 1.0)
    except ValueError:
        equal_raised = True
    assert equal_raised, "equal-bounds band should raise ValueError"

    inverted_raised = False
    try:
        validate_altitude_band(1.0, 0.5)
    except ValueError:
        inverted_raised = True
    assert inverted_raised, "inverted-bounds band should raise ValueError"


def test_ascent_gate_active_below_takeoff_is_true():
    assert ascent_gate_active(0.5, 2.0, already_released=False) is True
    just_outside = 2.0 - 2.0 * ASCENT_RELEASE_EPSILON_M
    assert ascent_gate_active(just_outside, 2.0, already_released=False) is True


def test_ascent_gate_releases_at_takeoff_within_epsilon():
    assert ascent_gate_active(2.0, 2.0, already_released=False) is False
    # Guard the test's own premise: 1.999 must be inside the epsilon band.
    assert 2.0 - 1.999 < ASCENT_RELEASE_EPSILON_M
    assert ascent_gate_active(1.999, 2.0, already_released=False) is False


def test_ascent_gate_latch_dominates_altitude_dip():
    assert ascent_gate_active(0.5, 2.0, already_released=True) is False


def test_clamp_before_smooth_reference_stays_in_band_and_converges():
    """Checks the low_pass reference; the accel-clamped position output may briefly overshoot."""
    min_alt, max_alt = 1.0, 3.0
    aether_z = 8.0
    raw_target_z = clamp_altitude(aether_z, min_alt, max_alt)
    assert raw_target_z == 3.0

    reference_z = min_alt
    tau, dt = 0.2, 1.0 / 20.0

    references = []
    for _ in range(400):
        reference_z = low_pass(
            (0.0, 0.0, reference_z), (0.0, 0.0, raw_target_z), tau, dt
        )[2]
        references.append(reference_z)

    for z in references:
        assert min_alt <= z <= max_alt, f"reference {z} escaped [{min_alt}, {max_alt}]"
    for i in range(len(references) - 1):
        assert references[i] <= references[i + 1]
    assert math.isclose(references[-1], 3.0, abs_tol=1e-3)

    unclamped_ref = min_alt
    for _ in range(400):
        unclamped_ref = low_pass(
            (0.0, 0.0, unclamped_ref), (0.0, 0.0, aether_z), tau, dt
        )[2]
    assert unclamped_ref > max_alt, (
        "smooth-then-clamp sanity: low_pass fed 8.0 must exceed the ceiling, "
        "proving clamp-BEFORE-smooth is what keeps the reference in-band"
    )


def test_shipped_band_constants_are_coherent():
    assert MIN_ALT_M_ENU == 1.0

    validate_altitude_band(MIN_ALT_M_ENU, MAX_ALT_M_ENU)

    assert (
        clamp_altitude(TAKEOFF_ALT_M_ENU, MIN_ALT_M_ENU, MAX_ALT_M_ENU)
        == TAKEOFF_ALT_M_ENU
    )

    assert clamp_altitude(MIN_ALT_M_ENU, MIN_ALT_M_ENU, MAX_ALT_M_ENU) == MIN_ALT_M_ENU
