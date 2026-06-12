# SPDX-License-Identifier: Apache-2.0
import math
from typing import Tuple


Vec3 = Tuple[float, float, float]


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
