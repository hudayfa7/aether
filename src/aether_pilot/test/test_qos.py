# SPDX-License-Identifier: Apache-2.0
from rclpy.qos import DurabilityPolicy, HistoryPolicy, ReliabilityPolicy

from aether_pilot.qos import px4_qos


def test_px4_qos_reliability_is_best_effort():
    assert px4_qos().reliability == ReliabilityPolicy.BEST_EFFORT


def test_px4_qos_history_is_keep_last():
    assert px4_qos().history == HistoryPolicy.KEEP_LAST


def test_px4_qos_durability_is_volatile():
    assert px4_qos().durability == DurabilityPolicy.VOLATILE


def test_px4_qos_depth_is_five():
    assert px4_qos().depth == 5
