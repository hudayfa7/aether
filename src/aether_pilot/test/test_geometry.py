# SPDX-License-Identifier: Apache-2.0
import math

from aether_pilot.geometry import (
    enu_to_ned_position,
    enu_yaw_to_ned_yaw,
    yaw_from_quat_xyzw,
)


def test_yaw_from_identity_quat_is_zero():
    assert yaw_from_quat_xyzw(0.0, 0.0, 0.0, 1.0) == 0.0


def test_yaw_from_plus_half_pi_z_rotation():
    qz = math.sin(math.pi / 4.0)
    qw = math.cos(math.pi / 4.0)
    yaw = yaw_from_quat_xyzw(0.0, 0.0, qz, qw)
    assert abs(yaw - math.pi / 2.0) < 1e-6


def test_yaw_from_minus_half_pi_z_rotation():
    qz = -math.sin(math.pi / 4.0)
    qw = math.cos(math.pi / 4.0)
    yaw = yaw_from_quat_xyzw(0.0, 0.0, qz, qw)
    assert abs(yaw - (-math.pi / 2.0)) < 1e-6


def test_enu_yaw_to_ned_yaw_is_involution():
    for theta in (
        -math.pi + 1e-6,
        -math.pi / 2.0,
        -math.pi / 4.0,
        0.0,
        math.pi / 4.0,
        math.pi / 2.0,
        math.pi - 1e-6,
    ):
        result = enu_yaw_to_ned_yaw(enu_yaw_to_ned_yaw(theta))
        assert abs(result - theta) < 1e-6, f"involution failed at theta={theta}, got {result}"


def test_enu_yaw_to_ned_yaw_normalises_to_minus_pi_plus_pi():
    for theta in (-10.0, -5.0, -math.pi, -math.pi / 2.0, 0.0,
                  math.pi / 2.0, math.pi, 5.0, 10.0):
        result = enu_yaw_to_ned_yaw(theta)
        assert -math.pi <= result <= math.pi, \
            f"output out of range at theta={theta}, got {result}"


def test_enu_to_ned_position_is_involution():
    for xyz in ((0.0, 0.0, 0.0), (1.0, 2.0, 3.0), (-1.5, 0.5, -2.0),
                (0.1, -0.2, 0.3), (100.0, -200.0, 50.0)):
        result = enu_to_ned_position(*enu_to_ned_position(*xyz))
        assert result == xyz, f"involution failed at xyz={xyz}, got {result}"


def test_enu_to_ned_position_negates_only_z():
    assert enu_to_ned_position(1.0, 2.0, 3.0) == (2.0, 1.0, -3.0)
    assert enu_to_ned_position(0.0, 0.0, 5.0) == (0.0, 0.0, -5.0)
