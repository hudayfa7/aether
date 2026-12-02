# SPDX-License-Identifier: Apache-2.0
import math
from typing import Tuple


def yaw_from_quat_xyzw(qx: float, qy: float, qz: float, qw: float) -> float:
    siny_cosp = 2.0 * (qw * qz + qx * qy)
    cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
    return math.atan2(siny_cosp, cosy_cosp)


def enu_yaw_to_ned_yaw(enu_yaw: float) -> float:
    """ENU yaw (CCW from East) to NED yaw (CW from North), wrapped to [-pi, pi]."""
    ned = math.pi / 2.0 - enu_yaw
    while ned > math.pi:
        ned -= 2.0 * math.pi
    while ned < -math.pi:
        ned += 2.0 * math.pi
    return ned


def enu_to_ned_position(x: float, y: float, z: float) -> Tuple[float, float, float]:
    return (y, x, -z)
