# SPDX-License-Identifier: Apache-2.0

import pytest

pytest.importorskip("rclpy", reason="px4_odom_shim imports rclpy at module scope")

from px4_odom_shim import stamp_from_sample


def test_stamp_deltas_track_px4_samples_not_arrival():
    now1 = 500_000_000_000
    stamp1, anchor = stamp_from_sample(1_000_000, now1, None)
    assert anchor is not None

    now2 = now1 + 40_000_000
    stamp2, _ = stamp_from_sample(1_008_000, now2, anchor)

    assert stamp2 - stamp1 == 8_000_000
    assert now2 - now1 == 40_000_000
    assert stamp2 - stamp1 != now2 - now1


def test_anchor_immutable_under_arrival_jitter():
    now0 = 500_000_000_000
    _, anchor = stamp_from_sample(1_000_000, now0, None)
    assert anchor is not None

    samples_us = (1_008_000, 1_016_000, 1_024_000)
    jitters_ns = (-500_000_000, 500_000_000, 40_000_000)
    for sample_us, jitter_ns in zip(samples_us, jitters_ns):
        nominal_ns = anchor + sample_us * 1000
        stamp, anchor_out = stamp_from_sample(sample_us, nominal_ns + jitter_ns, anchor)
        assert anchor_out == anchor
        assert stamp == sample_us * 1000 + anchor


def test_first_stamp_equals_anchor_now():
    now = 123_456_789_012
    sample_us = 2_500_000
    stamp, anchor = stamp_from_sample(sample_us, now, None)
    assert stamp == now
    assert anchor == now - sample_us * 1000


def test_no_anchor_on_zero_clock_fail_open():
    stamp, anchor = stamp_from_sample(1_000_000, 0, None)
    assert stamp == 0
    assert anchor is None
    now = 42_000_000_000
    stamp2, anchor2 = stamp_from_sample(1_500_000, now, None)
    assert stamp2 == now
    assert anchor2 == now - 1_500_000 * 1000


def test_no_anchor_on_zero_sample_fail_open():
    now = 42_000_000_000
    stamp, anchor = stamp_from_sample(0, now, None)
    assert stamp == now
    assert anchor is None


def test_stamp_arithmetic_integer_exact():
    now = 1_780_000_000_000_000_001
    sample1_us = 1_000_000
    stamp1, anchor = stamp_from_sample(sample1_us, now, None)
    assert stamp1 == now
    assert anchor == now - sample1_us * 1000
    assert anchor % 10 == 1

    sample2_us = 1_008_000
    stamp2, anchor2 = stamp_from_sample(sample2_us, now + 999, anchor)
    assert stamp2 == 1_780_000_000_008_000_001
    assert anchor2 == anchor
