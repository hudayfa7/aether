# SPDX-License-Identifier: Apache-2.0


MIN_ALT_M_ENU = 1.0

MAX_ALT_M_ENU = 3.5

TAKEOFF_ALT_M_ENU = 2.0

ASCENT_RELEASE_EPSILON_M = 0.05


def validate_altitude_band(min_alt: float, max_alt: float) -> None:
    if max_alt <= min_alt:
        raise ValueError(
            f"altitude band invalid: max_alt ({max_alt}) must be strictly "
            f"greater than min_alt ({min_alt})"
        )


def clamp_altitude(z: float, min_alt: float, max_alt: float) -> float:
    if z < min_alt:
        return min_alt
    if z > max_alt:
        return max_alt
    return z


def ascent_gate_active(
    current_alt: float,
    takeoff_alt: float,
    already_released: bool,
) -> bool:
    if already_released:
        return False
    return current_alt < takeoff_alt - ASCENT_RELEASE_EPSILON_M
