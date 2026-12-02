# SPDX-License-Identifier: Apache-2.0
from aether_pilot.state import (
    OFFBOARD_RETRY_INTERVAL_SEC,
    STALE_TARGET_TIMEOUT_SEC,
    TICK_SLOW_STREAK_TICKS,
    is_target_stale,
    is_tick_slow,
    should_send_offboard_request,
    update_slow_tick_streak,
)


# Literal nav_state ints (mirrors VehicleStatus without importing px4_msgs).
NAV_OFFBOARD = 14
NAV_MANUAL = 0


def test_is_target_stale_false_below_timeout():
    assert is_target_stale(1.5, STALE_TARGET_TIMEOUT_SEC) is False


def test_is_target_stale_true_above_timeout():
    assert is_target_stale(2.5, STALE_TARGET_TIMEOUT_SEC) is True


def test_is_target_stale_at_boundary_is_stale():
    assert is_target_stale(2.0, 2.0) is True


def test_is_target_stale_zero_age_is_fresh():
    assert is_target_stale(0.0, STALE_TARGET_TIMEOUT_SEC) is False


def test_should_send_offboard_pre_warmup_never_sends():
    assert should_send_offboard_request(
        have_warmup_elapsed=False,
        have_vehicle_status=False,
        current_nav_state=None,
        last_attempt_age_sec=None,
        retry_interval_sec=OFFBOARD_RETRY_INTERVAL_SEC,
    ) is False


def test_should_send_offboard_warmup_first_attempt_sends():
    assert should_send_offboard_request(
        have_warmup_elapsed=True,
        have_vehicle_status=False,
        current_nav_state=None,
        last_attempt_age_sec=None,
        retry_interval_sec=OFFBOARD_RETRY_INTERVAL_SEC,
    ) is True


def test_should_send_offboard_already_offboard_stops_even_if_interval_elapsed():
    assert should_send_offboard_request(
        have_warmup_elapsed=True,
        have_vehicle_status=True,
        current_nav_state=NAV_OFFBOARD,
        last_attempt_age_sec=1.5,
        retry_interval_sec=OFFBOARD_RETRY_INTERVAL_SEC,
    ) is False


def test_should_send_offboard_not_offboard_retry_not_due():
    assert should_send_offboard_request(
        have_warmup_elapsed=True,
        have_vehicle_status=True,
        current_nav_state=NAV_MANUAL,
        last_attempt_age_sec=0.3,
        retry_interval_sec=OFFBOARD_RETRY_INTERVAL_SEC,
    ) is False


def test_should_send_offboard_not_offboard_retry_due():
    assert should_send_offboard_request(
        have_warmup_elapsed=True,
        have_vehicle_status=True,
        current_nav_state=NAV_MANUAL,
        last_attempt_age_sec=1.5,
        retry_interval_sec=OFFBOARD_RETRY_INTERVAL_SEC,
    ) is True


def test_should_send_offboard_no_vehicle_status_retry_due():
    assert should_send_offboard_request(
        have_warmup_elapsed=True,
        have_vehicle_status=False,
        current_nav_state=None,
        last_attempt_age_sec=1.5,
        retry_interval_sec=OFFBOARD_RETRY_INTERVAL_SEC,
    ) is True


def test_should_send_offboard_retry_interval_boundary_is_due():
    assert should_send_offboard_request(
        have_warmup_elapsed=True,
        have_vehicle_status=True,
        current_nav_state=NAV_MANUAL,
        last_attempt_age_sec=1.0,
        retry_interval_sec=1.0,
    ) is True


def test_slow_tick_streak_reset_increment_boundary():
    assert update_slow_tick_streak(0.049, 0.05, 7) == 0
    assert update_slow_tick_streak(0.11, 0.05, 2) == 3
    assert update_slow_tick_streak(0.10, 0.05, 0) == 1


def test_tick_slow_arms_at_exactly_n_consecutive():
    assert TICK_SLOW_STREAK_TICKS == 3
    samples = [0.12, 0.12, 0.05, 0.12, 0.12, 0.12]
    streak = 0
    armed = []
    for raw_dt in samples:
        streak = update_slow_tick_streak(raw_dt, 0.05, streak)
        armed.append(is_tick_slow(streak))
    assert armed == [False, False, False, False, False, True]
    # The fast tick reset the streak FULLY, not by one.
    assert streak == 3


def test_tick_slow_silent_at_healthy_cadence():
    streak = 0
    jitter = (0.04, 0.05, 0.06)
    for i in range(1000):
        streak = update_slow_tick_streak(jitter[i % 3], 0.05, streak)
        assert streak == 0
        assert is_tick_slow(streak) is False
