# SPDX-License-Identifier: Apache-2.0
import math

from aether_pilot.smoothing import (
    clamp_acceleration,
    clamp_velocity,
    clamp_yaw_rate,
    low_pass,
)


def _angular_distance(a: float, b: float) -> float:
    d = b - a
    while d > math.pi:
        d -= 2.0 * math.pi
    while d < -math.pi:
        d += 2.0 * math.pi
    return abs(d)


def test_low_pass_step_response_is_monotonic_and_converges():
    current = (0.0, 0.0, 0.0)
    target = (10.0, 0.0, 0.0)
    tau = 0.1
    dt = 0.05
    samples = [current]
    for _ in range(200):
        current = low_pass(current, target, tau, dt)
        samples.append(current)
    for i in range(len(samples) - 1):
        assert samples[i][0] <= samples[i + 1][0]
    for s in samples[1:-1]:
        assert 0.0 < s[0] < 10.0
    assert abs(samples[-1][0] - 10.0) < 1e-3


def test_low_pass_with_tau_zero_is_passthrough():
    current = (1.0, 2.0, 3.0)
    target = (5.0, 6.0, 7.0)
    assert low_pass(current, target, 0.0, 0.05) == target


def test_low_pass_output_bounded_between_current_and_target():
    for current_x in (-5.0, 0.0, 10.0):
        for target_x in (-5.0, 0.0, 10.0):
            current = (current_x, 0.0, 0.0)
            target = (target_x, 0.0, 0.0)
            out = low_pass(current, target, tau=0.1, dt=0.05)
            lo = min(current_x, target_x)
            hi = max(current_x, target_x)
            assert lo <= out[0] <= hi


def test_clamp_yaw_rate_limits_per_tick_step():
    out = clamp_yaw_rate(current_yaw=0.0, target_yaw=math.pi, max_rate=1.0, dt=0.1)
    assert abs(out - 0.1) < 1e-9


def test_clamp_yaw_rate_reaches_target_after_enough_ticks():
    yaw = 0.0
    target = math.pi / 2.0
    max_rate = 1.0
    dt = 0.1
    n_ticks = int(math.ceil(target / (max_rate * dt)))
    for _ in range(n_ticks):
        yaw = clamp_yaw_rate(yaw, target, max_rate, dt)
    assert abs(yaw - target) < 1e-9


def test_clamp_yaw_rate_handles_pi_wrap_short_way():
    eps = 0.01
    current = -math.pi + eps
    target = math.pi - eps
    out = clamp_yaw_rate(current, target, max_rate=1.0, dt=0.1)
    step_taken = _angular_distance(current, out)
    assert step_taken <= 2.0 * eps + 1e-9, f"step took the long way: {step_taken}"
    assert -math.pi <= out <= math.pi


def test_clamp_velocity_bounds_per_tick_displacement():
    prev = (0.0, 0.0, 0.0)
    target = (100.0, 0.0, 0.0)
    out = clamp_velocity(prev, target, max_velocity=2.0, dt=0.05)
    displacement = math.sqrt(sum((o - p) ** 2 for o, p in zip(out, prev)))
    assert abs(displacement - 0.1) < 1e-9


def test_clamp_velocity_lies_on_line_to_target():
    prev = (0.0, 0.0, 0.0)
    target = (10.0, 10.0, 10.0)
    out = clamp_velocity(prev, target, max_velocity=2.0, dt=0.05)
    factors = [out[i] / target[i] for i in range(3)]
    assert abs(factors[0] - factors[1]) < 1e-9
    assert abs(factors[1] - factors[2]) < 1e-9


def test_clamp_velocity_returns_target_if_reachable():
    prev = (0.0, 0.0, 0.0)
    target = (0.05, 0.0, 0.0)
    out = clamp_velocity(prev, target, max_velocity=2.0, dt=0.05)
    assert out == target


def test_clamp_velocity_is_euclidean_not_per_axis():
    prev = (0.0, 0.0, 0.0)
    target = (1.0, 1.0, 1.0)
    out = clamp_velocity(prev, target, max_velocity=2.0, dt=0.05)
    displacement = math.sqrt(sum(o ** 2 for o in out))
    assert abs(displacement - 0.1) < 1e-9


def test_clamp_acceleration_bounds_per_tick_velocity_change():
    prev_v = (0.0, 0.0, 0.0)
    requested_v = (10.0, 0.0, 0.0)
    out = clamp_acceleration(prev_v, requested_v, max_accel=2.0, dt=0.05)
    delta_mag = math.sqrt(sum((o - p) ** 2 for o, p in zip(out, prev_v)))
    assert abs(delta_mag - 0.1) < 1e-9


def test_clamp_acceleration_returns_requested_if_within_limit():
    prev_v = (0.0, 0.0, 0.0)
    requested_v = (0.05, 0.0, 0.0)
    out = clamp_acceleration(prev_v, requested_v, max_accel=2.0, dt=0.05)
    assert out == requested_v
