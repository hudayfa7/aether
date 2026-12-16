# SPDX-License-Identifier: Apache-2.0
"""px4_qos() must match the PX4 bridge: a QoS mismatch drops messages silently."""
import pytest

pytest.importorskip("rclpy", reason="px4_qos needs rclpy")

from rclpy.qos import DurabilityPolicy, HistoryPolicy, ReliabilityPolicy  # noqa: E402

from aether_pilot.qos import px4_qos  # noqa: E402


def test_px4_qos_reliability_is_best_effort():
    assert px4_qos().reliability == ReliabilityPolicy.BEST_EFFORT


def test_px4_qos_history_is_keep_last():
    assert px4_qos().history == HistoryPolicy.KEEP_LAST


def test_px4_qos_durability_is_volatile():
    assert px4_qos().durability == DurabilityPolicy.VOLATILE


def test_px4_qos_depth_is_five():
    assert px4_qos().depth == 5
