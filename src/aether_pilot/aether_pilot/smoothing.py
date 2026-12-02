# SPDX-License-Identifier: Apache-2.0
"""Pure kinematic smoothing functions that turn planner targets into bounded setpoints."""
import math
from typing import Optional, Tuple


Vec3 = Tuple[float, float, float]

# Default pilot acceleration clamp; the planner's stop model uses the same deceleration.
MAX_ACCEL_MPS2 = 2.0


# Floor keeps dt positive (tick() divides by it); ceiling bounds catch-up after a stall.
MEASURED_DT_FLOOR_FACTOR = 0.5
MEASURED_DT_MAX_SEC = 0.25


def measured_dt(
    now_sec: float,
    prev_tick_sec: Optional[float],
    nominal_dt: float,
) -> float:
    if prev_tick_sec is None:
        return nominal_dt
    raw_dt = now_sec - prev_tick_sec
    return min(max(raw_dt, MEASURED_DT_FLOOR_FACTOR * nominal_dt), MEASURED_DT_MAX_SEC)


def low_pass(current: Vec3, target: Vec3, tau: float, dt: float) -> Vec3:
    if tau <= 0.0:
        return target
    alpha = 1.0 - math.exp(-dt / tau)
    return (
        current[0] + alpha * (target[0] - current[0]),
        current[1] + alpha * (target[1] - current[1]),
        current[2] + alpha * (target[2] - current[2]),
    )


def clamp_yaw_rate(
    current_yaw: float, target_yaw: float, max_rate: float, dt: float
) -> float:
    delta = target_yaw - current_yaw
    while delta > math.pi:
        delta -= 2.0 * math.pi
    while delta < -math.pi:
        delta += 2.0 * math.pi
    max_step = max_rate * dt
    step = max(-max_step, min(max_step, delta))
    out = current_yaw + step
    while out > math.pi:
        out -= 2.0 * math.pi
    while out < -math.pi:
        out += 2.0 * math.pi
    return out


def clamp_velocity(
    prev_pos: Vec3, target_pos: Vec3, max_velocity: float, dt: float
) -> Vec3:
    delta = (
        target_pos[0] - prev_pos[0],
        target_pos[1] - prev_pos[1],
        target_pos[2] - prev_pos[2],
    )
    distance = math.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2)
    max_step = max_velocity * dt
    if distance <= max_step:
        return target_pos
    factor = max_step / distance
    return (
        prev_pos[0] + delta[0] * factor,
        prev_pos[1] + delta[1] * factor,
        prev_pos[2] + delta[2] * factor,
    )


def cap_speed(velocity: Vec3, max_speed: float) -> Vec3:
    if not (
        math.isfinite(velocity[0])
        and math.isfinite(velocity[1])
        and math.isfinite(velocity[2])
    ):
        return velocity
    speed = math.sqrt(
        velocity[0] ** 2 + velocity[1] ** 2 + velocity[2] ** 2
    )
    if speed > max_speed:
        factor = max_speed / speed
        return (
            velocity[0] * factor,
            velocity[1] * factor,
            velocity[2] * factor,
        )
    return velocity


def clamp_acceleration(
    prev_velocity: Vec3,
    requested_velocity: Vec3,
    max_accel: float,
    dt: float,
) -> Vec3:
    delta = (
        requested_velocity[0] - prev_velocity[0],
        requested_velocity[1] - prev_velocity[1],
        requested_velocity[2] - prev_velocity[2],
    )
    delta_mag = math.sqrt(delta[0] ** 2 + delta[1] ** 2 + delta[2] ** 2)
    max_delta = max_accel * dt
    if delta_mag <= max_delta:
        return requested_velocity
    factor = max_delta / delta_mag
    return (
        prev_velocity[0] + delta[0] * factor,
        prev_velocity[1] + delta[1] * factor,
        prev_velocity[2] + delta[2] * factor,
    )
