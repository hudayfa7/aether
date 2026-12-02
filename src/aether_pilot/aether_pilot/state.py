# SPDX-License-Identifier: Apache-2.0
"""Pure pilot decisions: stale target, OFFBOARD request retry and slow-tick detection."""
from typing import Optional


STALE_TARGET_TIMEOUT_SEC = 2.0
OFFBOARD_RETRY_INTERVAL_SEC = 1.0

TICK_SLOW_FACTOR = 2.0
TICK_SLOW_STREAK_TICKS = 3


def is_target_stale(
    target_age_sec: float,
    stale_target_timeout_sec: float,
) -> bool:
    return target_age_sec >= stale_target_timeout_sec


def update_slow_tick_streak(
    raw_dt_sec: float,
    nominal_dt_sec: float,
    streak: int,
) -> int:
    """raw_dt_sec must be pre-clamp: the clamped delta would hide the starvation this detects."""
    if raw_dt_sec >= TICK_SLOW_FACTOR * nominal_dt_sec:
        return streak + 1
    return 0


def is_tick_slow(streak: int) -> bool:
    return streak >= TICK_SLOW_STREAK_TICKS


def should_send_offboard_request(
    have_warmup_elapsed: bool,
    have_vehicle_status: bool,
    current_nav_state: Optional[int],
    last_attempt_age_sec: Optional[float],
    retry_interval_sec: float,
    offboard_state: int = 14,  # NAVIGATION_STATE_OFFBOARD
) -> bool:
    if not have_warmup_elapsed:
        return False
    if have_vehicle_status and current_nav_state == offboard_state:
        return False
    if last_attempt_age_sec is None:
        return True
    return last_attempt_age_sec >= retry_interval_sec
