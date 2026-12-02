# SPDX-License-Identifier: Apache-2.0
"""Pure crash-guard triggers (sustained tilt, odometry jumps); no ROS or PX4 imports."""
import math
from typing import Optional, Sequence


TILT_CRASH_RAD = math.radians(90.0)

TILT_SUSTAIN_SEC = 1.0

ODOM_JUMP_FLOOR_M = 5.0

ODOM_SPEED_MARGIN = 5.0

QUAT_NORM_EPS = 1e-6


def tilt_angle_rad(
    qw: float,
    qx: float,
    qy: float,
    qz: float,
) -> Optional[float]:
    """Tilt from world-up in [0, pi] for a w-first quaternion; None if non-finite or zero."""
    if not (
        math.isfinite(qw)
        and math.isfinite(qx)
        and math.isfinite(qy)
        and math.isfinite(qz)
    ):
        return None
    norm_sq = qw * qw + qx * qx + qy * qy + qz * qz
    if norm_sq < QUAT_NORM_EPS * QUAT_NORM_EPS:
        return None
    cos_tilt = 1.0 - 2.0 * (qx * qx + qy * qy) / norm_sq
    return math.acos(min(1.0, max(-1.0, cos_tilt)))


def update_tilt_streak(
    tilt_rad: float,
    streak: int,
    threshold_rad: float = TILT_CRASH_RAD,
) -> int:
    if tilt_rad >= threshold_rad:
        return streak + 1
    return 0


def is_tilt_crash(streak: int, sustain_ticks: int) -> bool:
    return streak >= sustain_ticks


def is_odom_insane(
    prev_pos: Sequence[float],
    new_pos: Sequence[float],
    dt_sec: float,
    max_velocity: float,
    jump_floor_m: float = ODOM_JUMP_FLOOR_M,
    speed_margin: float = ODOM_SPEED_MARGIN,
) -> bool:
    if not all(math.isfinite(c) for c in new_pos):
        return True
    allowance_m = max(
        jump_floor_m, speed_margin * max_velocity * max(dt_sec, 0.0)
    )
    return math.dist(new_pos, prev_pos) >= allowance_m
