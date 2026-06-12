# SPDX-License-Identifier: Apache-2.0
from aether_pilot.state import (
    OFFBOARD_RETRY_INTERVAL_SEC,
    STALE_TARGET_TIMEOUT_SEC,
    is_target_stale,
    should_send_offboard_request,
)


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
