# SPDX-License-Identifier: Apache-2.0
import math

from aether_pilot.crash_guard import (
    TILT_CRASH_RAD,
    TILT_SUSTAIN_SEC,
    is_odom_insane,
    is_tilt_crash,
    tilt_angle_rad,
    update_crash_latch,
    update_tilt_streak,
)


def _quat_from_euler_zyx(roll: float, pitch: float, yaw: float):
    cr, sr = math.cos(roll / 2.0), math.sin(roll / 2.0)
    cp, sp = math.cos(pitch / 2.0), math.sin(pitch / 2.0)
    cy, sy = math.cos(yaw / 2.0), math.sin(yaw / 2.0)
    return (
        cy * cp * cr + sy * sp * sr,
        cy * cp * sr - sy * sp * cr,
        cy * sp * cr + sy * cp * sr,
        sy * cp * cr - cy * sp * sr,
    )


def _float32_trunc(v: float) -> float:
    if v == 0.0:
        return 0.0
    m, e = math.frexp(v)
    return math.ldexp(round(m * (1 << 24)) / (1 << 24), e)


def test_tilt_level_and_pure_yaw_is_zero():
    assert tilt_angle_rad(1.0, 0.0, 0.0, 0.0) is not None
    assert abs(tilt_angle_rad(1.0, 0.0, 0.0, 0.0)) <= 1e-9
    for yaw_deg in (30.0, 90.0, 179.0):
        half = math.radians(yaw_deg) / 2.0
        tilt = tilt_angle_rad(math.cos(half), 0.0, 0.0, math.sin(half))
        assert tilt is not None
        assert abs(tilt) <= 1e-9, f"yaw {yaw_deg} deg leaked into tilt: {tilt}"


def test_tilt_inversion_reads_pi_roll_and_pitch():
    roll_180 = tilt_angle_rad(0.0, 1.0, 0.0, 0.0)
    pitch_180 = tilt_angle_rad(0.0, 0.0, 1.0, 0.0)
    assert roll_180 is not None and pitch_180 is not None
    assert math.isclose(roll_180, math.pi, abs_tol=1e-9)
    assert math.isclose(pitch_180, math.pi, abs_tol=1e-9)


def test_tilt_pure_roll_equals_roll_angle():
    results = []
    for phi_deg in (0.0, 30.0, 60.0, 90.0, 120.0, 180.0):
        phi = math.radians(phi_deg)
        tilt = tilt_angle_rad(math.cos(phi / 2.0), math.sin(phi / 2.0), 0.0, 0.0)
        assert tilt is not None
        assert math.isclose(tilt, phi, abs_tol=1e-9), (
            f"pure roll {phi_deg} deg read {math.degrees(tilt)} deg"
        )
        results.append(tilt)
    for lo, hi in zip(results, results[1:]):
        assert lo < hi, "tilt is not strictly increasing with roll"


def test_tilt_combined_roll_pitch_45_45_is_60deg():
    q = _quat_from_euler_zyx(math.radians(45.0), math.radians(45.0), 0.0)
    tilt = tilt_angle_rad(*q)
    assert tilt is not None
    assert math.isclose(tilt, math.radians(60.0), abs_tol=1e-9)


def test_tilt_scale_invariant_unnormalised_quats():
    phi = math.radians(120.0)
    q = (math.cos(phi / 2.0), math.sin(phi / 2.0), 0.0, 0.0)
    variants = (
        q,
        tuple(2.0 * c for c in q),
        tuple(0.5 * c for c in q),
        tuple(_float32_trunc(c) for c in q),
    )
    tilts = [tilt_angle_rad(*v) for v in variants]
    for tilt in tilts:
        assert tilt is not None
        assert math.isclose(tilt, tilts[0], abs_tol=1e-6)
    assert math.isclose(tilts[0], phi, abs_tol=1e-9)


def test_tilt_unusable_quaternion_returns_none():
    nan = float("nan")
    inf = float("inf")
    cases = (
        (nan, 0.0, 0.0, 0.0),
        (1.0, nan, 0.0, 0.0),
        (1.0, 0.0, nan, 0.0),
        (1.0, 0.0, 0.0, nan),
        (inf, 0.0, 0.0, 0.0),
        (0.0, 0.0, 0.0, 0.0),
    )
    for case in cases:
        assert tilt_angle_rad(*case) is None, f"q={case} must be unusable"


def test_tilt_streak_fires_at_exact_sustain_boundary():
    sustain_ticks = 20
    streak = 0
    for i in range(1, 21):
        streak = update_tilt_streak(math.pi, streak)
        if i <= 19:
            assert is_tilt_crash(streak, sustain_ticks) is False, (
                f"fired early at sample {i}"
            )
    assert streak == 20
    assert is_tilt_crash(streak, sustain_ticks) is True


def test_tilt_streak_flight_a_transients_never_fire():
    sustain_ticks = 20
    upset = math.radians(120.0)
    nominal = math.radians(10.0)
    streak = 0
    for episode in range(3):
        for _ in range(8):
            streak = update_tilt_streak(upset, streak)
            assert is_tilt_crash(streak, sustain_ticks) is False, (
                f"fired during recovered upset episode {episode}"
            )
        for _ in range(40):
            streak = update_tilt_streak(nominal, streak)
            assert streak == 0, "streak must FULLY reset on recovery"
            assert is_tilt_crash(streak, sustain_ticks) is False


def test_tilt_streak_reset_is_full_not_decay():
    sustain_ticks = 20
    above = math.radians(135.0)
    below = math.radians(45.0)
    streak = 0
    for _ in range(19):
        streak = update_tilt_streak(above, streak)
        assert is_tilt_crash(streak, sustain_ticks) is False
    assert streak == 19
    streak = update_tilt_streak(below, streak)
    assert streak == 0, "one below-threshold sample must zero the streak"
    for _ in range(19):
        streak = update_tilt_streak(above, streak)
        assert is_tilt_crash(streak, sustain_ticks) is False
    assert streak == 19


def test_tilt_streak_boundary_inclusive_at_threshold():
    assert math.isclose(TILT_CRASH_RAD, math.radians(90.0))
    streak = update_tilt_streak(TILT_CRASH_RAD, 0)
    assert streak == 1, "exactly-at-threshold must count (inclusive >=)"
    streak = update_tilt_streak(TILT_CRASH_RAD - 0.01, streak)
    assert streak == 0, "below-threshold must fully reset"


def test_odom_teleport_fires():
    prev = (0.0, 0.0, 0.0)
    assert is_odom_insane(prev, (50.0, 0.0, 0.0), 0.01, 2.0) is True
    assert is_odom_insane(prev, (90.0, 0.0, 0.0), 0.01, 2.0) is True


def test_odom_nominal_full_speed_never_fires():
    max_velocity = 2.0
    dt = 0.01
    step = max_velocity * dt
    prev = (0.0, 0.0, 0.0)
    for i in range(1, 12000):
        new = (i * step, 0.0, 0.0)
        assert is_odom_insane(prev, new, dt, max_velocity) is False, (
            f"fired on nominal full-speed motion at sample {i}"
        )
        prev = new


def test_odom_gap_allowance_scales_with_dt():
    prev = (0.0, 0.0, 0.0)
    max_velocity = 2.0
    gap_sec = 5.0
    assert is_odom_insane(prev, (9.9, 0.0, 0.0), gap_sec, max_velocity) is False
    assert is_odom_insane(prev, (51.0, 0.0, 0.0), gap_sec, max_velocity) is True


def test_odom_floor_boundary_and_monotone():
    prev = (0.0, 0.0, 0.0)
    dt = 0.01
    max_velocity = 2.0
    assert is_odom_insane(prev, (4.99, 0.0, 0.0), dt, max_velocity) is False
    assert is_odom_insane(prev, (5.00, 0.0, 0.0), dt, max_velocity) is True
    assert is_odom_insane(prev, (5.01, 0.0, 0.0), dt, max_velocity) is True
    fired = [
        is_odom_insane(prev, (0.05 * k, 0.0, 0.0), dt, max_velocity)
        for k in range(201)
    ]
    for earlier, later in zip(fired, fired[1:]):
        assert later or not earlier, "firing must be monotone in displacement"
    assert fired[0] is False and fired[-1] is True


def test_odom_nonfinite_position_fires():
    prev = (0.0, 0.0, 0.0)
    nan = float("nan")
    inf = float("inf")
    cases = (
        (nan, 0.0, 0.0),
        (0.0, nan, 0.0),
        (0.0, 0.0, nan),
        (inf, 0.0, 0.0),
        (-inf, 0.0, 0.0),
    )
    for dt in (0.01, 1.0):
        for new in cases:
            assert is_odom_insane(prev, new, dt, 2.0) is True, (
                f"non-finite {new} at dt={dt} must fire"
            )


def test_odom_pathological_dt_safe():
    prev = (0.0, 0.0, 0.0)
    for dt in (0.0, -1.0):
        assert is_odom_insane(prev, (4.0, 0.0, 0.0), dt, 2.0) is False, (
            f"floor must govern at dt={dt}"
        )
        assert is_odom_insane(prev, (6.0, 0.0, 0.0), dt, 2.0) is True, (
            f"6 m > floor must still fire at dt={dt}"
        )


def test_crash_latch_is_absorbing():
    assert update_crash_latch(False, False, False) is False
    assert update_crash_latch(False, True, False) is True
    assert update_crash_latch(False, False, True) is True
    latch = update_crash_latch(False, True, False)
    for i in range(1000):
        latch = update_crash_latch(latch, False, False)
        assert latch is True, f"latch released at recovered tick {i}"


def _mission_pos(t: float):
    if t <= 4.5:
        return (0.0, 0.0, 0.5 * t)
    z = 2.25 + 1.25 * math.sin(2.0 * math.pi * (t - 4.5) / 60.0)
    cruise = t - 4.5
    n_complete, leg_t = int(cruise // 40.0), cruise % 40.0
    x = 80.0 * ((n_complete + 1) // 2)
    y = 80.0 * (n_complete // 2)
    if n_complete % 2 == 0:
        x += 2.0 * leg_t
    else:
        y += 2.0 * leg_t
    return (x, y, z)


def test_nominal_mission_profile_never_latches():
    duration_sec = 180.0
    max_velocity = 2.0
    sustain_ticks = int(round(TILT_SUSTAIN_SEC * 20.0))
    assert sustain_ticks == 20

    odom_fired = False
    pair_count = 0
    max_dt_seen = 0.0
    prev_t = None
    prev_pos = None
    for i in range(int(duration_sec * 100.0)):
        t = i / 100.0
        if 100.0 < t < 102.0:
            continue
        pos = _mission_pos(t)
        if prev_pos is not None:
            dt = t - prev_t
            max_dt_seen = max(max_dt_seen, dt)
            fired = is_odom_insane(prev_pos, pos, dt, max_velocity)
            assert fired is False, f"odometry trigger fired at t={t:.2f}s"
            odom_fired = odom_fired or fired
            pair_count += 1
        prev_t, prev_pos = t, pos
    assert pair_count > 17000
    assert math.isclose(max_dt_seen, 2.0)
    gap_jump = math.dist(_mission_pos(100.0), _mission_pos(102.0))
    assert 3.9 < gap_jump < 4.1

    tilt_fired = False
    max_streak = 0
    streak = 0
    for k in range(int(duration_sec * 20.0)):
        t = k / 20.0
        if 120.0 <= t < 120.4:
            roll = math.radians(120.0)
        else:
            roll = math.radians(30.0) * math.sin(0.3 * t)
        q = _quat_from_euler_zyx(roll, 0.0, 0.5 * t)
        tilt = tilt_angle_rad(*q)
        assert tilt is not None
        streak = update_tilt_streak(tilt, streak)
        max_streak = max(max_streak, streak)
        crashed = is_tilt_crash(streak, sustain_ticks)
        assert crashed is False, f"tilt trigger fired at t={t:.2f}s"
        tilt_fired = tilt_fired or crashed
    assert max_streak == 8

    assert update_crash_latch(False, tilt_fired, odom_fired) is False


def test_odom_first_garbage_jump_latches_immediately():
    max_velocity = 2.0
    dt = 0.01
    pos_a = (0.0, 0.0, 0.0)
    pos_b = (90.0, 0.0, 0.0)

    first_fired = is_odom_insane(pos_a, pos_b, dt, max_velocity)
    assert first_fired is True, "the A->B jump must fire at A->B"
    latch = update_crash_latch(False, False, first_fired)
    assert latch is True

    prev = pos_b
    for i in range(1, 101):
        new = (90.0 + 0.02 * i, 0.0, 0.0)
        fired = is_odom_insane(prev, new, dt, max_velocity)
        assert fired is False, "post-jump small deltas must read sane"
        latch = update_crash_latch(latch, False, fired)
        prev = new
    assert latch is True
