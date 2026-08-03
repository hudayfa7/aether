# SPDX-License-Identifier: Apache-2.0
import math
import random

from aether_pilot.safety import (
    BRAKE_PROBE_CAP_M,
    BRAKE_STANDOFF_M,
    BRAKE_T_REACT_S,
    BRAKE_V_FLOOR_M_S,
    GOV_LOOKAHEAD_M,
    STALE_GRID_TIMEOUT_SEC,
    V_GOV_FLOOR_M_S,
    braking_probe_end,
    free_distance_along,
    governed_speed_limit,
    is_braking_path_safe,
    is_path_safe,
    is_target_safe,
)
from aether_pilot.smoothing import (
    cap_speed,
    clamp_acceleration,
    clamp_velocity,
    low_pass,
)


RES = 0.2
A_MAX = 2.0

ENV_FLOOR = (
    V_GOV_FLOOR_M_S * V_GOV_FLOOR_M_S / (2.0 * A_MAX)
    + V_GOV_FLOOR_M_S * BRAKE_T_REACT_S
    + BRAKE_STANDOFF_M
)


def _envelope(speed, a_max=A_MAX):
    return (
        speed * speed / (2.0 * a_max)
        + speed * BRAKE_T_REACT_S
        + BRAKE_STANDOFF_M
    )


def _mag(v):
    return math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])


START = (0.09, 0.05, 2.05)


def _frev_wall():
    return {
        (ix, iy, iz)
        for ix in (7, 8)
        for iy in range(-12, 13)
        for iz in range(0, 18)
    }


def _read(start, direction, occupied, have_grid=True, age=0.0):
    return free_distance_along(
        start,
        direction,
        GOV_LOOKAHEAD_M,
        RES,
        occupied,
        have_grid,
        age,
        STALE_GRID_TIMEOUT_SEC,
    )


def test_free_distance_full_room_cap_blindness_and_entry():
    r = _read(START, (1.0, 0.0, 0.0), set())
    assert r is not None
    assert r == GOV_LOOKAHEAD_M == 2.5
    far = {(16, iy, iz) for iy in range(-4, 5) for iz in range(6, 15)}
    assert _read(START, (1.0, 0.0, 0.0), far) == 2.5
    assert abs(_read(START, (1.0, 0.0, 0.0), _frev_wall()) - 1.31) <= 1e-3


def test_free_distance_monotone_in_wall_distance():
    readings = []
    for k in range(13, 0, -1):
        wall = {(k, iy, iz) for iy in range(-4, 5) for iz in range(6, 15)}
        readings.append(_read(START, (1.0, 0.0, 0.0), wall))
    for prev, nxt in zip(readings, readings[1:]):
        assert nxt <= prev + 1e-12
    in_cap = [r for r in readings if r < GOV_LOOKAHEAD_M]
    for prev, nxt in zip(in_cap, in_cap[1:]):
        assert abs((prev - nxt) - RES) <= 1e-3
    assert abs(in_cap[0] - 2.31) <= 1e-3
    assert abs(in_cap[-1] - 0.11) <= 1e-3


def test_free_distance_direction_sensitive_behind_and_lateral():
    wall = _frev_wall()
    assert abs(_read(START, (1.0, 0.0, 0.0), wall) - 1.31) <= 1e-3
    assert _read(START, (-1.0, 0.0, 0.0), wall) == 2.5
    assert _read(START, (0.0, 1.0, 0.0), wall) == 2.5
    assert _read(START, (0.0, -1.0, 0.0), wall) == 2.5
    assert _read(START, (0.0, 0.0, 1.0), wall) == 2.5
    assert _read(START, (0.0, 0.0, -1.0), wall) == 2.5


def test_free_distance_start_cell_excluded_and_liftoff_ungoverned():
    start_cell = (0, 0, 10)
    wall = _frev_wall() | {start_cell}
    assert _read(START, (-1.0, 0.0, 0.0), wall) == 2.5
    assert abs(_read(START, (1.0, 0.0, 0.0), wall) - 1.31) <= 1e-3
    near = _frev_wall() | {(1, 0, 10)}
    assert abs(_read(START, (1.0, 0.0, 0.0), near) - 0.11) <= 1e-3
    ground = (0.09, 0.05, 0.25)
    slab = {(ix, iy, 0) for ix in range(-6, 7) for iy in range(-6, 7)}
    assert _read(ground, (0.0, 0.0, 1.0), slab) == 2.5
    assert abs(_read(ground, (0.0, 0.0, -1.0), slab) - 0.05) <= 1e-3


def test_free_distance_content_only_never_consults_shell():
    shell_only = {
        (5, 1, 10),
        (9, 0, 12),
        (3, -2, 10),
    }
    assert _read(START, (1.0, 0.0, 0.0), shell_only) == 2.5
    end = (START[0] + 2.5, START[1], START[2])
    assert is_path_safe(
        START, end, RES, shell_only, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False


def test_free_distance_fail_open_parity_none_classes():
    wall = _frev_wall()
    inside_wall = (1.45, 0.05, 2.05)
    assert _read(START, (1.0, 0.0, 0.0), wall, have_grid=False) is None
    stale = STALE_GRID_TIMEOUT_SEC
    assert _read(START, (1.0, 0.0, 0.0), wall, age=stale) is None
    assert is_target_safe(
        inside_wall, RES, wall, True, stale, STALE_GRID_TIMEOUT_SEC
    ) is True
    fresh = stale - 1e-6
    r = _read(START, (1.0, 0.0, 0.0), wall, age=fresh)
    assert abs(r - 1.31) <= 1e-3
    assert is_target_safe(
        inside_wall, RES, wall, True, fresh, STALE_GRID_TIMEOUT_SEC
    ) is False
    assert _read(START, (0.0, 0.0, 0.0), wall) is None
    for bad in (math.nan, math.inf, -math.inf):
        for i in range(3):
            s = list(START)
            s[i] = bad
            assert _read(tuple(s), (1.0, 0.0, 0.0), wall) is None
            d = [1.0, 0.0, 0.0]
            d[i] = bad
            assert _read(START, tuple(d), wall) is None
    assert _read(START, (1.0, 0.0, 0.0), set()) == 2.5


def test_free_distance_range_obliques_and_determinism():
    wall = _frev_wall()
    r45 = _read(START, (1.0, 1.0, 0.0), wall)
    assert abs(r45 - 1.31 * math.sqrt(2.0)) <= 2e-3
    rng = random.Random(0xC4)
    tuples = []
    for _ in range(30):
        s = (
            rng.uniform(-1.5, 1.2),
            rng.uniform(-1.5, 1.5),
            rng.uniform(0.3, 3.2),
        )
        d = (
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
        )
        if d == (0.0, 0.0, 0.0):  # pragma: no cover -- p ~ 0
            d = (1.0, 0.0, 0.0)
        tuples.append((s, d))
    readings = [_read(s, d, wall) for s, d in tuples]
    for r in readings:
        assert r is None or 0.0 <= r <= GOV_LOOKAHEAD_M
    assert readings == [_read(s, d, wall) for s, d in tuples]


def test_governed_speed_envelope_inversion_tight_property():
    ds = [2.5 * i / 2000.0 for i in range(2001)]
    ds += [0.0, 0.2, 0.35, ENV_FLOOR, 0.42, 0.66, 0.90, 0.96, 1.31,
           1.95, 2.5]
    rng = random.Random(0x8E)
    ds += [rng.uniform(0.0, 2.5) for _ in range(300)]
    assert len(ds) >= 2000
    prev_d, prev_v = None, None
    for d in sorted(ds):
        v = governed_speed_limit(d, A_MAX)
        assert v >= V_GOV_FLOOR_M_S
        if d >= ENV_FLOOR:
            assert abs(_envelope(v) - d) <= 1e-9
        else:
            assert v == V_GOV_FLOOR_M_S
            assert _envelope(V_GOV_FLOOR_M_S) > d
        if prev_d is not None:
            assert v >= prev_v - 1e-12
        prev_d, prev_v = d, v


def test_governed_speed_pinned_values():
    table = [
        (0.0, 0.15),
        (0.2, 0.15),
        (0.35, 0.15),
        (ENV_FLOOR, 0.15),
        (0.42, 0.20),
        (0.66, 0.6649110641),
        (0.90, 1.0),
        (0.96, 1.0733200531),
        (1.31, 1.4493901531),
        (1.95, 2.0),
        (2.5, 2.3933259094),
    ]
    for d, want in table:
        assert abs(governed_speed_limit(d, A_MAX) - want) <= 1e-9, d
    assert governed_speed_limit(1.95, A_MAX) == 2.0
    assert abs(governed_speed_limit(0.536, A_MAX) - 0.450) <= 1e-3


def test_governed_speed_degenerate_inputs_floor_no_exception():
    d_samples = [0.0, 0.38, 0.96, 2.5, math.nan, math.inf, -math.inf]
    for a in (0.0, -1.0, math.nan, math.inf, -math.inf):
        for d in d_samples:
            v = governed_speed_limit(d, a)
            assert v == V_GOV_FLOOR_M_S
            assert not math.isnan(v)
    for d in (math.nan, math.inf):
        assert governed_speed_limit(d, A_MAX) == V_GOV_FLOOR_M_S


def test_cap_speed_scale_down_identity_boundary_floor():
    v = (1.6, -1.2, 0.0)
    capped = cap_speed(v, 0.6649)
    assert abs(_mag(capped) - 0.6649) <= 1e-9
    assert abs(capped[0] * v[1] - capped[1] * v[0]) <= 1e-12
    assert capped[2] == 0.0
    assert capped[0] * v[0] + capped[1] * v[1] > 0.0
    assert cap_speed(v, 2.0) == v
    assert cap_speed(v, 2.5) == v
    assert cap_speed((0.0, 0.0, 0.0), 0.15) == (0.0, 0.0, 0.0)
    floored = cap_speed(v, V_GOV_FLOOR_M_S)
    assert abs(_mag(floored) - V_GOV_FLOOR_M_S) <= 1e-9
    assert _mag(floored) > 0.0


def test_cap_speed_nonfinite_untouched_never_raises():
    for bad in (math.nan, math.inf, -math.inf):
        for i in range(3):
            v = [1.0, -0.5, 0.25]
            v[i] = bad
            v = tuple(v)
            assert cap_speed(v, 0.5) is v
            assert cap_speed(v, math.nan) is v


GOV_A_DT = 0.05
GOV_A_TAU = 0.2
GOV_A_VMAX = 2.0
GOV_A_TARGET = (6.0, 0.05, 2.05)
GOV_A_WALL = frozenset(
    (ix, iy, iz)
    for ix in (17, 18)
    for iy in range(-4, 5)
    for iz in range(6, 15)
)


def _gov_a_fold(governed, n_ticks):
    pub = START
    smoothed = START
    vel = (0.0, 0.0, 0.0)
    hist = []
    for _ in range(n_ticks):
        smoothed = low_pass(smoothed, GOV_A_TARGET, GOV_A_TAU, GOV_A_DT)
        bounded = clamp_velocity(pub, smoothed, GOV_A_VMAX, GOV_A_DT)
        req = (
            (bounded[0] - pub[0]) / GOV_A_DT,
            (bounded[1] - pub[1]) / GOV_A_DT,
            (bounded[2] - pub[2]) / GOV_A_DT,
        )
        reading = _read(pub, req, GOV_A_WALL)
        if governed and reading is not None:
            req = cap_speed(req, governed_speed_limit(reading, A_MAX))
        vel = clamp_acceleration(vel, req, A_MAX, GOV_A_DT)
        pub = (
            pub[0] + vel[0] * GOV_A_DT,
            pub[1] + vel[1] * GOV_A_DT,
            pub[2] + vel[2] * GOV_A_DT,
        )
        hist.append((reading, req, vel, pub))
    return hist


def test_governor_fold_red_on_parent_approach_at_0p96_free_room():
    parent = _gov_a_fold(False, 80)
    parent_red = [
        (reading, _mag(vel))
        for reading, req, vel, pub in parent
        if reading is not None and 0.9 <= reading <= 1.0
    ]
    assert parent_red, "parent fold never crossed the 0.9-1.0 m band"
    for reading, speed in parent_red:
        assert speed >= 1.9
        assert _envelope(speed) > reading
    gov = _gov_a_fold(True, 80)
    pre_pub = START
    for reading, req, vel, pub in gov:
        assert reading is not None
        v_allow = governed_speed_limit(reading, A_MAX)
        assert _mag(req) <= v_allow + 1e-9
        if reading >= ENV_FLOOR:
            assert _envelope(_mag(req)) <= reading + 1e-9
        else:
            assert _mag(req) == V_GOV_FLOOR_M_S
            assert is_braking_path_safe(
                pre_pub, req, A_MAX, RES, set(GOV_A_WALL), True, 0.0,
                STALE_GRID_TIMEOUT_SEC,
            ) is False
        assert _mag(vel) <= v_allow + A_MAX * GOV_A_DT + 1e-9
        assert abs(vel[1]) <= 1e-9 and abs(vel[2]) <= 1e-9
        pre_pub = pub
    band = [
        _mag(vel)
        for reading, req, vel, pub in gov
        if 0.9 <= reading <= 1.0
    ]
    assert band, "governed fold skipped the 0.9-1.0 m band"
    bound = governed_speed_limit(1.0, A_MAX) + A_MAX * GOV_A_DT
    assert abs(bound - 1.2205) <= 1e-4
    for speed in band:
        assert speed <= bound
    first_sub = next(
        (i for i, (reading, *_rest) in enumerate(gov)
         if reading < ENV_FLOOR),
        len(gov),
    )
    assert min(r for r, *_rest in gov[:first_sub]) > BRAKE_STANDOFF_M
    assert _gov_a_fold(True, 80) == gov


def test_governor_ordering_accel_feasible_on_sudden_wall():
    dt, tau, vmax = 0.05, 0.2, 2.0
    pub = (0.1, 0.05, 2.05)
    tgt = (20.0, 0.05, 2.05)
    smoothed = tgt
    vel = (2.0, 0.0, 0.0)
    occupied = set()
    appearance = 3
    hist = []
    for k in range(30):
        if k == appearance:
            occupied = {
                (10 + dx, iy, iz)
                for dx in (0, 1)
                for iy in range(-4, 5)
                for iz in range(6, 15)
            }
        smoothed = low_pass(smoothed, tgt, tau, dt)
        bounded = clamp_velocity(pub, smoothed, vmax, dt)
        req_raw = (
            (bounded[0] - pub[0]) / dt,
            (bounded[1] - pub[1]) / dt,
            (bounded[2] - pub[2]) / dt,
        )
        reading = _read(pub, req_raw, occupied)
        req = req_raw
        if reading is not None:
            req = cap_speed(req_raw, governed_speed_limit(reading, A_MAX))
        vel = clamp_acceleration(vel, req, A_MAX, dt)
        pub = (
            pub[0] + vel[0] * dt,
            pub[1] + vel[1] * dt,
            pub[2] + vel[2] * dt,
        )
        hist.append((reading, req_raw, req, vel))
    for reading, req_raw, req, vel in hist[:appearance]:
        assert reading == GOV_LOOKAHEAD_M
        assert req == req_raw
        assert abs(_mag(vel) - 2.0) <= 1e-9
    assert governed_speed_limit(2.5, A_MAX) > 2.0
    reading, req_raw, req, vel = hist[appearance]
    assert abs(reading - 1.6) <= 1e-6
    assert abs(_mag(req) - governed_speed_limit(reading, A_MAX)) <= 1e-9
    assert abs(_mag(req) - 1.7151673806) <= 1e-6
    assert abs(governed_speed_limit(1.6, A_MAX) - 1.7151673806) <= 1e-9
    assert abs(_mag(vel) - 1.9) <= 1e-9
    prev = 2.0
    for reading, req_raw, req, vel in hist:
        assert abs(_mag(vel) - prev) <= A_MAX * dt + 1e-9
        prev = _mag(vel)
    kstar = appearance + 9
    for j, (reading, req_raw, req, vel) in enumerate(hist):
        if j >= kstar and reading is not None:
            assert _mag(vel) <= governed_speed_limit(reading, A_MAX) + 1e-9
    reading8 = hist[appearance + 8][0]
    emitted8 = _mag(hist[appearance + 8][3])
    assert emitted8 > governed_speed_limit(reading8, A_MAX) + 1e-9


def test_governor_doorway_full_speed_jamb_governed():
    wall = {
        (4, iy, iz)
        for iy in range(-20, 21)
        for iz in range(0, 16)
        if not (0 <= iy <= 14)
    } | {(0, -1, iz) for iz in range(0, 16)}
    cruise = (2.0, 0.0, 0.0)
    for start in ((0.1, 1.5, 1.1), (0.1, 0.45, 1.1)):
        r = _read(start, cruise, wall)
        assert r == GOV_LOOKAHEAD_M
        assert governed_speed_limit(r, A_MAX) > 2.0
        assert cap_speed(cruise, governed_speed_limit(r, A_MAX)) == cruise
    assert is_path_safe(
        (0.1, 0.45, 1.1), (1.9, 0.45, 1.1), RES, wall, True, 0.0,
        STALE_GRID_TIMEOUT_SEC,
    ) is True
    jamb_reading = _read((0.1, 0.5, 2.05), (0.0, -1.0, 0.0), wall)
    assert abs(jamb_reading - 0.5) <= 1e-6
    v_allow = governed_speed_limit(jamb_reading, A_MAX)
    assert abs(v_allow - governed_speed_limit(0.5, A_MAX)) <= 1e-6
    assert abs(governed_speed_limit(0.5, A_MAX) - 0.3797958971) <= 1e-9
    governed = cap_speed((0.0, -2.0, 0.0), v_allow)
    assert abs(_mag(governed) - v_allow) <= 1e-9
    assert governed[1] < 0.0
    assert _mag(governed) < 2.0 / 5.0 + 0.02


def test_governor_floor_handoff_probe_owns_sub_crossover_band():
    start = (0.02, 0.05, 2.05)
    occ = {(2, iy, iz) for iy in range(-4, 5) for iz in range(6, 15)}
    assert 0.38 < ENV_FLOOR
    v = governed_speed_limit(0.38, A_MAX)
    assert v == V_GOV_FLOOR_M_S
    capped = cap_speed((2.0, 0.0, 0.0), v)
    assert capped == (V_GOV_FLOOR_M_S, 0.0, 0.0)
    assert is_braking_path_safe(
        start, capped, A_MAX, RES, occ, True, 0.0,
        STALE_GRID_TIMEOUT_SEC,
    ) is False
    end = braking_probe_end(start, capped, A_MAX)
    assert end is not None
    assert abs((end[0] - start[0]) - ENV_FLOOR) <= 1e-12
    assert GOV_LOOKAHEAD_M == BRAKE_PROBE_CAP_M
    assert V_GOV_FLOOR_M_S == BRAKE_V_FLOOR_M_S


def test_governed_probe_length_identity_shared_constants():
    origin = (0.0, 0.0, 0.0)
    ds = [
        ENV_FLOOR + i * (2.5 - ENV_FLOOR) / 500.0 for i in range(501)
    ] + [2.6, 3.0]
    for d in ds:
        v_allow = governed_speed_limit(d, A_MAX)
        end = braking_probe_end(origin, (v_allow, 0.0, 0.0), A_MAX)
        assert end is not None, d
        length = _mag(end)
        assert abs(length - min(BRAKE_PROBE_CAP_M, d)) <= 1e-9, d
    for d in (2.5, 2.6, 3.0):
        v_allow = governed_speed_limit(d, A_MAX)
        end = braking_probe_end(origin, (v_allow, 0.0, 0.0), A_MAX)
        assert abs(_mag(end) - BRAKE_PROBE_CAP_M) <= 1e-9
