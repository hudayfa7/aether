# SPDX-License-Identifier: Apache-2.0
"""Tests for the clearance-speed governor, its pipeline folds and the heading gate."""
import math
import random

import pytest

from aether_pilot.safety import (
    BRAKE_PROBE_CAP_M,
    BRAKE_STANDOFF_M,
    BRAKE_T_REACT_S,
    BRAKE_V_FLOOR_M_S,
    GOV_LOOKAHEAD_M,
    GOV_MARGIN_CELLS,
    HEADING_GATE_FLOOR_DEG,
    HEADING_GATE_FULL_DEG,
    HEADING_GATE_MIN_XY_M,
    R_DILATION_CELLS,
    STALE_GRID_TIMEOUT_SEC,
    V_GOV_FLOOR_M_S,
    V_HEADING_FLOOR_M_S,
    _entry_parameter,
    braking_arms_ok,
    braking_probe_end,
    free_distance_along,
    governed_speed_limit,
    governor_horizon,
    heading_gate_cap,
    heading_speed_limit,
    is_braking_path_safe,
    is_held_target_valid,
    is_path_safe,
    is_target_safe,
    segment_supercover_cells,
    travel_heading_error,
    validate_heading_gate_params,
    world_to_voxel_cell,
)
from aether_pilot.altitude import MIN_ALT_M_ENU
from aether_pilot.geometry import enu_to_ned_position, enu_yaw_to_ned_yaw
from aether_pilot.smoothing import (
    cap_speed,
    clamp_acceleration,
    clamp_velocity,
    clamp_yaw_rate,
    low_pass,
)


RES = 0.2
A_MAX = 2.0

# Reading offset from a facing wall: clearance-shell cells plus margin cells, in metres.
SHIFT = (R_DILATION_CELLS + GOV_MARGIN_CELLS) * RES

# Braking envelope at the floor speed; shorter readings get the floor speed.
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


# Wall at ix 7-8 whose near face is 1.31 m ahead of START along +x.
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
    frev = _read(START, (1.0, 0.0, 0.0), _frev_wall())
    assert abs(frev - (1.31 - SHIFT)) <= 1e-3


def test_free_distance_monotone_in_wall_distance():
    readings = []
    ds = []
    for k in range(16, 0, -1):
        wall = {(k, iy, iz) for iy in range(-4, 5) for iz in range(6, 15)}
        readings.append(_read(START, (1.0, 0.0, 0.0), wall))
        ds.append(k * RES - START[0])
    assert readings[0] == GOV_LOOKAHEAD_M
    for prev, nxt in zip(readings, readings[1:]):
        assert nxt <= prev + 1e-12
    for r, d in zip(readings[1:], ds[1:]):
        assert abs(r - max(0.0, d - SHIFT)) <= 1e-6, (r, d)
    in_cap = [r for r in readings if 0.0 < r < GOV_LOOKAHEAD_M]
    for prev, nxt in zip(in_cap, in_cap[1:]):
        assert abs((prev - nxt) - RES) <= 1e-3
    assert abs(in_cap[0] - 2.31) <= 1e-3
    assert abs(in_cap[-1] - 0.11) <= 1e-3
    assert readings[-3:] == [0.0, 0.0, 0.0]


def test_free_distance_direction_sensitive_behind_and_lateral():
    wall = _frev_wall()
    assert abs(_read(START, (1.0, 0.0, 0.0), wall) - (1.31 - SHIFT)) <= 1e-3
    assert _read(START, (-1.0, 0.0, 0.0), wall) == 2.5
    assert _read(START, (0.0, 1.0, 0.0), wall) == 2.5
    assert _read(START, (0.0, -1.0, 0.0), wall) == 2.5
    assert _read(START, (0.0, 0.0, 1.0), wall) == 2.5
    assert _read(START, (0.0, 0.0, -1.0), wall) == 2.5


def test_free_distance_start_cell_excluded_and_liftoff_ungoverned():
    start_cell = (0, 0, 10)  # the cell holding START
    wall = _frev_wall() | {start_cell}
    assert _read(START, (-1.0, 0.0, 0.0), wall) == 2.5
    v = governed_speed_limit(2.5, A_MAX)
    assert is_braking_path_safe(
        START, (-v, 0.0, 0.0), A_MAX, RES, wall, True, 0.0,
        STALE_GRID_TIMEOUT_SEC,
    ) is True
    assert abs(_read(START, (1.0, 0.0, 0.0), wall) - (1.31 - SHIFT)) <= 1e-3
    near = _frev_wall() | {(1, 0, 10)}
    assert _read(START, (1.0, 0.0, 0.0), near) == 0.0
    ground = (0.09, 0.05, 0.25)
    slab = {(ix, iy, 0) for ix in range(-6, 7) for iy in range(-6, 7)}
    assert _read(ground, (0.0, 0.0, 1.0), slab) == 2.5
    assert _read(ground, (0.0, 0.0, -1.0), slab) == 0.0


def test_free_distance_shell_only_content_governs_where_the_guard_refuses():
    single = {
        (5, 1, 10): 0.51 - GOV_MARGIN_CELLS * RES,
        (9, 0, 12): 1.31 - GOV_MARGIN_CELLS * RES,
        (3, -2, 10): 0.0,
    }
    for cell, want in single.items():
        r = _read(START, (1.0, 0.0, 0.0), {cell})
        assert abs(r - want) <= 1e-6, (cell, r, want)
        end = (START[0] + 2.5, START[1], START[2])
        assert is_path_safe(
            START, end, RES, {cell}, True, 0.0, STALE_GRID_TIMEOUT_SEC
        ) is False
    shell_only = set(single)
    assert _read(START, (1.0, 0.0, 0.0), shell_only) == 0.0
    assert free_distance_along(
        START, (1.0, 0.0, 0.0), GOV_LOOKAHEAD_M, RES, shell_only, True,
        0.0, STALE_GRID_TIMEOUT_SEC, r_cells=0,
    ) == GOV_LOOKAHEAD_M


def test_free_distance_fail_open_parity_none_classes():
    wall = _frev_wall()
    inside_wall = (1.45, 0.05, 2.05)
    assert _read(START, (1.0, 0.0, 0.0), wall, have_grid=False) is None
    # The stale boundary is inclusive and shared with is_target_safe.
    stale = STALE_GRID_TIMEOUT_SEC
    assert _read(START, (1.0, 0.0, 0.0), wall, age=stale) is None
    assert is_target_safe(
        inside_wall, RES, wall, True, stale, STALE_GRID_TIMEOUT_SEC
    ) is True
    fresh = stale - 1e-6
    r = _read(START, (1.0, 0.0, 0.0), wall, age=fresh)
    assert abs(r - (1.31 - SHIFT)) <= 1e-3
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
    assert abs(r45 - (0.91 * math.sqrt(2.0) - GOV_MARGIN_CELLS * RES)) <= 2e-3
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
    v = (1.6, -1.2, 0.0)  # |v| = 2.0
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
            # NaN != NaN, so tuple equality cannot show unchanged; identity can.
            assert cap_speed(v, 0.5) is v
            assert cap_speed(v, math.nan) is v


# Fold fixture: fixed dt, wall 3.31 m ahead (beyond the lookahead), target behind it.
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
    """Fold the pipeline with or without the governor; per tick (reading, req, vel, pub)."""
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
    floor_clear_ticks = 0
    floor_fire_ticks = 0
    for reading, req, vel, pub in gov:
        assert reading is not None
        v_allow = governed_speed_limit(reading, A_MAX)
        assert _mag(req) <= v_allow + 1e-9
        if reading >= ENV_FLOOR:
            assert _envelope(_mag(req)) <= reading + 1e-9
        else:
            assert _mag(req) == V_GOV_FLOOR_M_S
            floor_ok = is_braking_path_safe(
                pre_pub, req, A_MAX, RES, set(GOV_A_WALL), True, 0.0,
                STALE_GRID_TIMEOUT_SEC,
            )
            refusing_at = reading + GOV_MARGIN_CELLS * RES
            assert floor_ok is (refusing_at > ENV_FLOOR), (
                reading, floor_ok,
            )
            floor_clear_ticks += int(floor_ok)
            floor_fire_ticks += int(not floor_ok)
        assert _mag(vel) <= v_allow + A_MAX * GOV_A_DT + 1e-9
        assert abs(vel[1]) <= 1e-9 and abs(vel[2]) <= 1e-9
        pre_pub = pub
    assert floor_clear_ticks > 0 and floor_fire_ticks > 0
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
    # Standoff holds before the first floor-band tick; the guard owns the rest.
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
    appearance = 3          # pub_x = 0.4 -> content x = 2.0 (ix=10)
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
    # The reading has a deliberate 2e-7 m conservative epsilon, so checks on clean d use 1e-6.
    assert abs(reading - (1.6 - SHIFT)) <= 1e-6
    assert abs(_mag(req) - governed_speed_limit(reading, A_MAX)) <= 1e-9
    assert abs(_mag(req) - 1.1204650534) <= 1e-6
    assert abs(governed_speed_limit(1.0, A_MAX) - 1.1204650534) <= 1e-9
    assert abs(_mag(vel) - 1.9) <= 1e-9  # 2.0 - a*dt
    prev = 2.0
    for reading, req_raw, req, vel in hist:
        assert abs(_mag(vel) - prev) <= A_MAX * dt + 1e-9
        prev = _mag(vel)
    kstar = appearance + 18
    for j, (reading, req_raw, req, vel) in enumerate(hist):
        if j >= kstar and reading is not None:
            assert _mag(vel) <= governed_speed_limit(reading, A_MAX) + 1e-9
    reading17 = hist[appearance + 17][0]
    emitted17 = _mag(hist[appearance + 17][3])
    assert emitted17 > governed_speed_limit(reading17, A_MAX) + 1e-9
    assert abs(emitted17 - 0.2) <= 1e-9
    assert governed_speed_limit(reading17, A_MAX) == V_GOV_FLOOR_M_S


def test_governor_doorway_full_speed_jamb_governed():
    # The jamb strip at ix=0, iy=-1 stays Chebyshev >= 3 from both transit tracks.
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
    assert 0.5 - SHIFT < 0.0
    assert jamb_reading == 0.0
    v_allow = governed_speed_limit(jamb_reading, A_MAX)
    assert v_allow == V_GOV_FLOOR_M_S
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
    # Aliased constants: a one-sided retune fails here.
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


GOV_DT = 0.05  # the node's 20 Hz tick (STREAM_HZ)


def _content_only_reading(start, direction, occupied):
    """Nearest occupied cell along the track (start excluded); ignores the shell and margin."""
    norm = _mag(direction)
    end = tuple(
        start[i] + direction[i] / norm * GOV_LOOKAHEAD_M for i in range(3)
    )
    cells = segment_supercover_cells(start, end, RES)
    cells.discard(world_to_voxel_cell(start, RES))
    hits = cells & occupied
    if not hits:
        return GOV_LOOKAHEAD_M
    a = tuple(start[i] / RES for i in range(3))
    d = tuple(end[i] / RES - a[i] for i in range(3))
    return min(_entry_parameter(c, a, d) for c in hits) * GOV_LOOKAHEAD_M


def _random_geometry(rng):
    occ = set()
    kind = rng.choice(
        ("plane", "box", "scatter", "parallel", "floor", "mixed")
    )

    def plane(axis, idx):
        others = [i for i in range(3) if i != axis]
        for u in range(-15, 16):
            for v in range(-15, 16):
                c = [0, 0, 0]
                c[axis] = idx
                c[others[0]] = u
                c[others[1]] = v
                occ.add(tuple(c))

    if kind in ("plane", "mixed"):
        plane(rng.randrange(3), rng.randint(-10, 10))
    if kind in ("box", "mixed"):
        for _ in range(rng.randint(1, 4)):
            c0 = [rng.randint(-10, 10) for _ in range(3)]
            sz = [rng.randint(1, 4) for _ in range(3)]
            for x in range(c0[0], c0[0] + sz[0]):
                for y in range(c0[1], c0[1] + sz[1]):
                    for z in range(c0[2], c0[2] + sz[2]):
                        occ.add((x, y, z))
    if kind in ("scatter", "mixed"):
        for _ in range(rng.randint(5, 60)):
            occ.add(tuple(rng.randint(-12, 12) for _ in range(3)))
    if kind == "parallel":
        plane(rng.randrange(3), rng.choice((-3, -2, 2, 3)))
    if kind == "floor":
        plane(2, rng.randint(-8, -1))
    return kind, occ


def _random_unit(rng):
    if rng.random() < 0.2:  # axis-aligned tracks: exact-tie geometry
        return rng.choice(
            ((1, 0, 0), (0, 1, 0), (0, 0, 1),
             (-1, 0, 0), (0, -1, 0), (0, 0, -1))
        )
    while True:
        v = tuple(rng.uniform(-1.0, 1.0) for _ in range(3))
        n = _mag(v)
        if 0.1 < n <= 1.0:
            return tuple(c / n for c in v)


def test_gov_property_probe_clear_at_the_governed_speed_any_geometry():
    rng = random.Random(0x60F5A)
    governed = 0
    parent_fires = 0
    floor_cases = 0
    for _ in range(1000):
        kind, occ = _random_geometry(rng)
        start = tuple(rng.uniform(-0.6, 0.6) for _ in range(3))
        if rng.random() < 0.3:
            start = tuple(
                round(x / RES) * RES + rng.choice((0.0, 1e-9, -1e-9, 0.1))
                for x in start
            )
        u = _random_unit(rng)
        r_cells = rng.choice((0, 1, 2, 3))
        k_cells = rng.choice((0.0, 1.0, 2.0, 3.0))
        h = free_distance_along(
            start, u, GOV_LOOKAHEAD_M, RES, occ, True, 0.0,
            STALE_GRID_TIMEOUT_SEC, r_cells=r_cells, k_cells=k_cells,
        )
        assert h is not None and 0.0 <= h <= GOV_LOOKAHEAD_M
        v = governed_speed_limit(h, A_MAX)
        vel = tuple(v * c for c in u)
        if v > V_GOV_FLOOR_M_S:
            if h < GOV_LOOKAHEAD_M:
                governed += 1
            assert is_braking_path_safe(
                start, vel, A_MAX, RES, occ, True, 0.0,
                STALE_GRID_TIMEOUT_SEC, r_cells=r_cells, k_cells=k_cells,
            ), ("probe refuses the governed speed", kind, start, u,
                r_cells, k_cells, h, v)
            nxt = tuple(start[i] + vel[i] * GOV_DT for i in range(3))
            assert is_braking_path_safe(
                nxt, vel, A_MAX, RES, occ, True, 0.0,
                STALE_GRID_TIMEOUT_SEC, r_cells=r_cells, k_cells=k_cells,
            ), ("next-tick probe refuses", kind, start, u, r_cells,
                k_cells, h, v)
        else:
            floor_cases += 1
        hp = _content_only_reading(start, u, occ)
        vp = governed_speed_limit(hp, A_MAX)
        if vp > V_GOV_FLOOR_M_S and not is_braking_path_safe(
            start, tuple(vp * c for c in u), A_MAX, RES, occ, True, 0.0,
            STALE_GRID_TIMEOUT_SEC,
        ):
            parent_fires += 1
    assert governed >= 100, governed
    assert floor_cases > 0
    assert parent_fires >= 150, parent_fires


def test_gov_face_on_wall_reads_the_stop_formula_for_each_r():
    for r_cells in (0, 1, 2, 3):
        for k in range(4, 14):
            wall = {
                (k, iy, iz) for iy in range(-5, 6) for iz in range(5, 16)
            }
            d = k * RES - START[0]
            h = free_distance_along(
                START, (1.0, 0.0, 0.0), GOV_LOOKAHEAD_M, RES, wall, True,
                0.0, STALE_GRID_TIMEOUT_SEC, r_cells=r_cells,
            )
            want = min(
                GOV_LOOKAHEAD_M,
                max(0.0, d - (r_cells + GOV_MARGIN_CELLS) * RES),
            )
            assert abs(h - want) <= 1e-6, (r_cells, k, h, want)
            v = governed_speed_limit(h, A_MAX)
            if 0.0 < h < GOV_LOOKAHEAD_M:
                margin = d - BRAKE_STANDOFF_M - (r_cells + 1) * RES
                v_formula = max(
                    V_GOV_FLOOR_M_S,
                    A_MAX * (-BRAKE_T_REACT_S + math.sqrt(
                        BRAKE_T_REACT_S ** 2 + 2.0 * max(0.0, margin) / A_MAX
                    )),
                )
                assert abs(v - v_formula) <= 1e-5, (r_cells, k)
            if v > V_GOV_FLOOR_M_S:
                assert is_braking_path_safe(
                    START, (v, 0.0, 0.0), A_MAX, RES, wall, True, 0.0,
                    STALE_GRID_TIMEOUT_SEC, r_cells=r_cells,
                ) is True


def test_gov_lateral_content_within_r_governs_beyond_r_does_not():
    for lateral, governs in ((R_DILATION_CELLS, True),
                             (R_DILATION_CELLS + 1, False)):
        wall = {
            (ix, lateral, iz) for ix in range(-5, 20) for iz in range(5, 16)
        }
        h = _read(START, (1.0, 0.0, 0.0), wall)
        assert _content_only_reading(START, (1.0, 0.0, 0.0), wall) == 2.5
        v = governed_speed_limit(h, A_MAX)
        full = governed_speed_limit(GOV_LOOKAHEAD_M, A_MAX)
        probe_at_full = is_braking_path_safe(
            START, (full, 0.0, 0.0), A_MAX, RES, wall, True, 0.0,
            STALE_GRID_TIMEOUT_SEC,
        )
        if governs:
            assert h == 0.0
            assert v == V_GOV_FLOOR_M_S
            assert probe_at_full is False
        else:
            assert h == GOV_LOOKAHEAD_M
            assert v == full
            assert probe_at_full is True


def test_gov_exempt_span_keeps_the_probe_end_out_of_an_exempt_hot_cell():
    start = (0.01, 0.199, 0.1)
    u = (1.0, 0.0015, 0.0)
    occ = {(0, 2, 0), (3, 3, 0)}
    h = _read(start, u, occ)
    assert h == 0.0
    assert governed_speed_limit(h, A_MAX) == V_GOV_FLOOR_M_S
    n = _mag(u)
    unit = tuple(c / n for c in u)
    t_block = (0.2 - start[1]) / unit[1]
    assert 0.6 < unit[0] * t_block + start[0] < 0.8
    h_no_spans = t_block - GOV_MARGIN_CELLS * RES
    assert ENV_FLOOR < h_no_spans < 0.59
    v_bad = governed_speed_limit(h_no_spans, A_MAX)
    assert v_bad > V_GOV_FLOOR_M_S
    end = braking_probe_end(start, tuple(v_bad * c for c in unit), A_MAX)
    assert world_to_voxel_cell(end, RES) == (2, 0, 0)
    assert is_braking_path_safe(
        start, tuple(v_bad * c for c in unit), A_MAX, RES, occ, True, 0.0,
        STALE_GRID_TIMEOUT_SEC,
    ) is False


def _probe_fold(reader, start, target, occupied, n_ticks):
    """Node tick order under perfect tracking; rows are (pose, probing speed, probe ok, reading)."""
    pub = start
    smoothed = start
    vel = (0.0, 0.0, 0.0)
    rows = []
    for _ in range(n_ticks):
        ok = is_braking_path_safe(
            pub, vel, A_MAX, RES, occupied, True, 0.0,
            STALE_GRID_TIMEOUT_SEC,
        )
        probing = _mag(vel)
        smoothed = low_pass(smoothed, target, GOV_A_TAU, GOV_A_DT)
        bounded = clamp_velocity(pub, smoothed, GOV_A_VMAX, GOV_A_DT)
        req = tuple((bounded[i] - pub[i]) / GOV_A_DT for i in range(3))
        reading = reader(pub, req, occupied) if _mag(req) > 0.0 else None
        if reading is not None:
            req = cap_speed(req, governed_speed_limit(reading, A_MAX))
        vel = clamp_acceleration(vel, req, A_MAX, GOV_A_DT)
        rows.append((pub, probing, ok, reading))
        pub = tuple(pub[i] + vel[i] * GOV_A_DT for i in range(3))
    return rows


def test_gov_closed_loop_approach_never_fires_above_the_floor():
    rows = _probe_fold(_read, START, GOV_A_TARGET, set(GOV_A_WALL), 120)
    above = [r for r in rows if r[1] > V_GOV_FLOOR_M_S + 1e-12]
    assert len(above) > 40
    assert all(ok for _p, _s, ok, _r in above)
    fires = [r for r in rows if not r[2]]
    assert fires, "the floor-band handoff must still fire (U-16)"
    first = fires[0]
    assert first[1] == V_GOV_FLOOR_M_S
    content_x = 17 * RES
    assert abs((content_x - first[0][0]) - 0.80) <= 0.01
    parent = _probe_fold(
        _content_only_reading, START, GOV_A_TARGET, set(GOV_A_WALL), 120
    )
    parent_above = [
        r for r in parent if not r[2] and r[1] > V_GOV_FLOOR_M_S + 1e-12
    ]
    assert len(parent_above) >= 30, len(parent_above)
    assert max(r[1] for r in parent_above) >= 1.99


# Occupied cells in odom ENU: face row iy=-28, ledge iy=-27, floor strip iz=-1.
RUN2_TARGET = (16.89, -4.98, 1.05)
RUN2_START = (17.17, -3.51, 3.60)
RUN2_OCC = frozenset(
    {(ix, -28, iz) for ix in range(78, 93) for iz in range(-1, 25)}
    | {(ix, -27, iz) for ix in range(84, 89) for iz in (11, 12)}
    | {(ix, iy, -1) for ix in range(78, 93) for iy in range(-27, -14)}
)
RUN2_CLEAR = ((17.012, -4.122, 1.921), (-0.158, -0.918, -1.462))
RUN2_FIRE = ((17.007, -4.159, 1.863), (-0.158, -0.934, -1.458))


def test_gov_vertical_band_floor_descent_run2_is_governed():
    occ = set(RUN2_OCC)
    tcell = world_to_voxel_cell(RUN2_TARGET, RES)
    assert min(
        max(abs(c[i] - tcell[i]) for i in range(3)) for c in occ
    ) == R_DILATION_CELLS + 1
    assert is_path_safe(RUN2_START, RUN2_TARGET, RES, occ, True, 0.0)
    for (pose, vel), fired in ((RUN2_CLEAR, False), (RUN2_FIRE, True)):
        assert is_braking_path_safe(
            pose, vel, A_MAX, RES, occ, True, 0.0
        ) is (not fired)
    track = tuple(RUN2_TARGET[i] - RUN2_START[i] for i in range(3))
    assert abs(track[2]) > math.hypot(track[0], track[1])
    pose, vel = RUN2_FIRE
    flown = _mag(vel)
    hp = _content_only_reading(pose, vel, occ)
    assert abs(hp - 2.22) <= 0.01
    assert governed_speed_limit(hp, A_MAX) > flown
    h = _read(pose, vel, occ)
    assert governed_speed_limit(h, A_MAX) < flown - 0.2
    rows = _probe_fold(_read, RUN2_START, RUN2_TARGET, occ, 160)
    above = [r for r in rows if r[1] > V_GOV_FLOOR_M_S + 1e-12]
    assert len(above) > 40
    assert all(ok for _p, _s, ok, _r in above)
    fires = [r for r in rows if not r[2]]
    assert fires and fires[0][1] == V_GOV_FLOOR_M_S
    fire_pose = fires[0][0]
    assert _mag(tuple(fire_pose[i] - RUN2_TARGET[i] for i in range(3))) >= 0.3
    face_y = -28 * RES + RES
    assert fire_pose[1] - face_y > RUN2_TARGET[1] - face_y
    assert fire_pose[1] - face_y >= BRAKE_STANDOFF_M + RES
    parent = _probe_fold(
        _content_only_reading, RUN2_START, RUN2_TARGET, occ, 160
    )
    parent_above = [
        r for r in parent if not r[2] and r[1] > V_GOV_FLOOR_M_S + 1e-12
    ]
    assert len(parent_above) >= 30
    assert parent_above[0][1] >= 1.99 and parent_above[0][0][2] > 2.5


def test_gov_node_threads_corridor_params_and_the_3d_velocity():
    """Inspects pilot_node source, since importing it needs rclpy and px4_msgs."""
    import ast
    import os

    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "aether_pilot",
        "pilot_node.py",
    )
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read())

    def _named_calls(root, name):
        return [
            node for node in ast.walk(root)
            if isinstance(node, ast.Call)
            and (
                getattr(node.func, "id", None) == name
                or getattr(node.func, "attr", None) == name
            )
        ]

    def _is_self_attr(node, attr):
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr == attr
        )

    def _is_conv_of(node, pred):
        if not (
            isinstance(node, ast.Call)
            and getattr(node.func, "id", None) == "enu_to_ned_position"
            and len(node.args) == 1
            and isinstance(node.args[0], ast.Starred)
        ):
            return False
        return pred(node.args[0].value)

    assert _named_calls(tree, "free_distance_along") == []
    calls = _named_calls(tree, "governor_horizon")
    assert len(calls) == 1
    call = calls[0]
    kws = {kw.arg: kw.value for kw in call.keywords}
    for kw, attr in (("r_cells", "corridor_r_cells"),
                     ("k_cells", "corridor_k_cells")):
        assert _is_self_attr(kws.get(kw), attr), kw
    pose_arg, setpoint_arg, direction_arg = call.args[:3]
    assert isinstance(pose_arg, ast.Name) and pose_arg.id == "gov_start_enu"
    binds = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(t, ast.Name) and t.id == "gov_start_enu"
            for t in node.targets
        )
    ]
    assert len(binds) == 1
    assert _is_conv_of(
        binds[0].value, lambda v: _is_self_attr(v, "current_ned")
    )
    assert _is_conv_of(
        setpoint_arg, lambda v: _is_self_attr(v, "last_published_pos")
    )
    assert _is_conv_of(
        direction_arg,
        lambda v: isinstance(v, ast.Name) and v.id == "requested_velocity",
    )
    # The read must precede every write of self.last_published_pos in tick().
    (tick,) = [
        node for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "tick"
    ]
    assert call in list(ast.walk(tick))
    writes = [
        node.lineno for node in ast.walk(tick)
        if isinstance(node, ast.Assign)
        and any(_is_self_attr(t, "last_published_pos") for t in node.targets)
    ]
    assert writes and all(call.lineno < w for w in writes)


def test_gov_reading_is_deterministic_and_order_free():
    rng = random.Random(0x60F58)
    for _ in range(50):
        _kind, occ = _random_geometry(rng)
        start = tuple(rng.uniform(-0.6, 0.6) for _ in range(3))
        u = _random_unit(rng)
        h1 = _read(start, u, occ)
        shuffled = list(occ)
        rng.shuffle(shuffled)
        h2 = _read(start, u, set(shuffled))
        assert h1 == h2 == _read(start, u, occ)


def _random_setpoint(rng, pose, unit):
    draw = rng.random()
    if draw < 0.2:
        return pose
    if draw < 0.85:
        along = rng.uniform(0.0, 2.0)
    else:
        along = -rng.uniform(0.0, 1.0)
    return tuple(
        pose[i] + unit[i] * along + rng.uniform(-0.15, 0.15)
        for i in range(3)
    )


def test_gov_horizon_setpoint_ceiling_property_any_geometry():
    rng = random.Random(0x60F5B)
    governed = 0
    binding = 0
    identity = 0
    for _ in range(1000):
        kind, occ = _random_geometry(rng)
        pose = tuple(rng.uniform(-0.6, 0.6) for _ in range(3))
        u = _random_unit(rng)
        sp = _random_setpoint(rng, pose, u)
        kw = dict(
            r_cells=rng.choice((0, 1, 2, 3)),
            k_cells=rng.choice((0.0, 1.0, 2.0, 3.0)),
        )
        args = (GOV_LOOKAHEAD_M, RES, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC)
        hp = free_distance_along(pose, u, *args, **kw)
        hs = free_distance_along(sp, u, *args, **kw)
        h = governor_horizon(pose, sp, u, *args, **kw)
        case = (kind, pose, sp, u, kw, hp, hs, h)
        assert h is not None and 0.0 <= h <= hp and h <= hs, case
        if hs >= hp:
            assert h == hp, case
            identity += 1
        else:
            binding += 1
        v = governed_speed_limit(h, A_MAX)
        if v <= V_GOV_FLOOR_M_S:
            continue
        if h < GOV_LOOKAHEAD_M:
            governed += 1
        vel = tuple(v * c for c in u)
        assert is_braking_path_safe(
            pose, vel, A_MAX, RES, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC,
            **kw,
        ), ("pose probe refuses the governed speed",) + case
        nxt = tuple(pose[i] + vel[i] * GOV_DT for i in range(3))
        assert is_braking_path_safe(
            nxt, vel, A_MAX, RES, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC,
            **kw,
        ), ("next-tick pose probe refuses",) + case
        assert _envelope(v) <= hs + 1e-9, case
    assert governed >= 100, governed
    assert binding >= 100, binding
    assert identity >= 100, identity


def test_gov_horizon_ceiling_keeps_the_pose_probe_end_out_of_exempt_cells():
    pose = (0.01, 0.199, 0.1)
    u = (1.0, 0.0015, 0.0)
    unit = tuple(c / _mag(u) for c in u)
    occ = {(0, 2, 0)} | {
        (13, iy, iz) for iy in range(-6, 7) for iz in range(-6, 7)
    }
    sp = tuple(pose[i] + unit[i] * 1.5 for i in range(3))
    hp = _read(pose, u, occ)
    hs = _read(sp, u, occ)
    assert abs(hp - 1.99) <= 1e-3
    assert abs(hs - 0.49) <= 1e-3
    v_bare = governed_speed_limit(min(hp, hs), A_MAX)
    assert v_bare > V_GOV_FLOOR_M_S + 0.1
    bare_vel = tuple(v_bare * c for c in unit)
    end = braking_probe_end(pose, bare_vel, A_MAX)
    assert world_to_voxel_cell(end, RES) == (2, 0, 0)
    assert is_braking_path_safe(
        pose, bare_vel, A_MAX, RES, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False
    args = (GOV_LOOKAHEAD_M, RES, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC)
    h = governor_horizon(pose, sp, u, *args)
    assert h == 0.0
    assert governed_speed_limit(h, A_MAX) == V_GOV_FLOOR_M_S
    nan = float("nan")
    assert governor_horizon((nan, 0.199, 0.1), sp, u, *args) is None
    assert governor_horizon(pose, (nan, nan, nan), u, *args) == hp
    assert governor_horizon(pose, sp, (0.0, 0.0, 0.0), *args) is None
    assert governor_horizon(pose, sp, (nan, 1.0, 0.0), *args) is None
    for have_grid, age in ((False, 0.0), (True, STALE_GRID_TIMEOUT_SEC)):
        assert governor_horizon(
            pose, sp, u, GOV_LOOKAHEAD_M, RES, occ, have_grid, age,
            STALE_GRID_TIMEOUT_SEC,
        ) is None


class _Px4TrackingStub:
    """Model of PX4 position control tracking position-only setpoints; ENU, z up."""

    KP = (0.95, 0.95, 1.0)
    KV = (1.8, 1.8, 4.0)
    KI = (0.4, 0.4, 2.0)
    VZ_DN = 1.5
    VZ_UP = 3.0
    A_TILT = 9.81 * math.tan(math.radians(45.0))
    SUBSTEPS = 10  # per 20 Hz pilot tick (5 ms)

    def __init__(self, pos):
        self.pos = list(pos)
        self.vel = [0.0, 0.0, 0.0]
        self.integ = [0.0, 0.0, 0.0]

    def track(self, setpoint, dt):
        h = dt / self.SUBSTEPS
        for _ in range(self.SUBSTEPS):
            vsp = [self.KP[i] * (setpoint[i] - self.pos[i]) for i in range(3)]
            vsp[2] = max(-self.VZ_DN, min(self.VZ_UP, vsp[2]))
            acc = [0.0, 0.0, 0.0]
            for i in range(3):
                err = vsp[i] - self.vel[i]
                self.integ[i] += err * h
                acc[i] = self.KV[i] * err + self.KI[i] * self.integ[i]
            ah = math.hypot(acc[0], acc[1])
            if ah > self.A_TILT:
                acc[0] *= self.A_TILT / ah
                acc[1] *= self.A_TILT / ah
            for i in range(3):
                self.vel[i] += acc[i] * h
                self.pos[i] += self.vel[i] * h


def _clearance(point, occupied):
    """Distance to the nearest occupied cell box; beyond 4 cells it reads 0.8 m."""
    ci = world_to_voxel_cell(point, RES)
    best = None
    for dx in range(-4, 5):
        for dy in range(-4, 5):
            for dz in range(-4, 5):
                c = (ci[0] + dx, ci[1] + dy, ci[2] + dz)
                if c not in occupied:
                    continue
                d2 = 0.0
                for i in range(3):
                    lo, hi = c[i] * RES, (c[i] + 1) * RES
                    q = min(max(point[i], lo), hi)
                    d2 += (point[i] - q) ** 2
                if best is None or d2 < best:
                    best = d2
    return 4 * RES if best is None else math.sqrt(best)


def _node_reading(pose, setpoint, direction, occupied):
    return governor_horizon(
        pose, setpoint, direction, GOV_LOOKAHEAD_M, RES, occupied, True,
        0.0, STALE_GRID_TIMEOUT_SEC,
    )


def _pose_only_reading(pose, setpoint, direction, occupied):
    return _read(pose, direction, occupied)


def _content_only_parent_reading(pose, setpoint, direction, occupied):
    return _content_only_reading(pose, direction, occupied)


def _node_fold_px4(reader, start, target, occupied, n_ticks, ladder=True):
    """Closed-loop mirror of the node's tick with the PX4 stub as the vehicle; ENU, dt 0.05."""
    target = tuple(target)
    veh = _Px4TrackingStub(start)
    pub = tuple(start)
    smoothed = tuple(start)
    last_vel = (0.0, 0.0, 0.0)
    held = tuple(start)
    invals = []
    min_clear = float("inf")
    min_sp_clear = float("inf")
    min_sp_z = float("inf")
    for k in range(n_ticks):
        pos = tuple(veh.pos)
        act = tuple(veh.vel)
        cmd_ok, act_ok = braking_arms_ok(
            pos, last_vel, act, A_MAX, RES, occupied, True, 0.0,
            STALE_GRID_TIMEOUT_SEC,
        )
        brake_ok = cmd_ok and act_ok
        raw = target
        if ladder:
            valid = is_held_target_valid(
                held, pos, RES, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC,
            )
            fired = not (valid and brake_ok)
            if fired:
                held = pos
            if not is_target_safe(raw, RES, occupied, True, 0.0):
                raw = held
            elif not is_path_safe(
                pos, raw, RES, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC,
            ):
                raw = held
            elif not brake_ok:
                raw = held
            else:
                held = raw
        else:
            valid = True
            fired = not cmd_ok
        if fired:
            invals.append(dict(
                tick=k,
                parent=not valid,
                cmd=not cmd_ok,
                actual_only=cmd_ok and not act_ok,
                v_cmd=_mag(last_vel),
                v_act=_mag(act),
                dist=_mag(tuple(pos[i] - target[i] for i in range(3))),
            ))
        smoothed = low_pass(smoothed, raw, GOV_A_TAU, GOV_A_DT)
        bounded = clamp_velocity(pub, smoothed, GOV_A_VMAX, GOV_A_DT)
        req = tuple((bounded[i] - pub[i]) / GOV_A_DT for i in range(3))
        reading = reader(pos, pub, req, occupied) if _mag(req) > 0.0 else None
        if reading is not None:
            req = cap_speed(req, governed_speed_limit(reading, A_MAX))
        last_vel = clamp_acceleration(last_vel, req, A_MAX, GOV_A_DT)
        pub = tuple(pub[i] + last_vel[i] * GOV_A_DT for i in range(3))
        veh.track(pub, GOV_A_DT)
        min_clear = min(min_clear, _clearance(tuple(veh.pos), occupied))
        min_sp_clear = min(min_sp_clear, _clearance(pub, occupied))
        min_sp_z = min(min_sp_z, pub[2])
    return dict(
        min_clear=min_clear,
        min_sp_clear=min_sp_clear,
        min_sp_z=min_sp_z,
        invals=invals,
        end=tuple(veh.pos),
    )


def _cmd_fires_above_floor(fold):
    return [
        e for e in fold["invals"]
        if e["cmd"] and e["v_cmd"] > V_GOV_FLOOR_M_S + 1e-9
    ]


def test_gov_closed_loop_px4_lag_run2_descent_clears_the_face():
    occ = set(RUN2_OCC)
    n = 200
    face_y = -28 * RES + RES
    pose_only = _node_fold_px4(
        _pose_only_reading, RUN2_START, RUN2_TARGET, occ, n
    )
    assert pose_only["min_sp_z"] < MIN_ALT_M_ENU
    assert pose_only["min_sp_clear"] < RES
    first = pose_only["invals"][0]
    assert first["actual_only"] and not first["parent"]
    assert abs(first["v_act"] - 1.74) <= 0.1
    assert 1.1 <= first["dist"] <= 1.4
    assert pose_only["min_clear"] < BRAKE_STANDOFF_M
    assert any(e["dist"] > 1.0 for e in pose_only["invals"])
    parent = _node_fold_px4(
        _content_only_parent_reading, RUN2_START, RUN2_TARGET, occ, n
    )
    assert parent["min_clear"] < BRAKE_STANDOFF_M
    fixed = _node_fold_px4(_node_reading, RUN2_START, RUN2_TARGET, occ, n)
    assert fixed["min_clear"] > BRAKE_STANDOFF_M, fixed["min_clear"]
    assert fixed["min_sp_z"] > MIN_ALT_M_ENU - RES
    assert fixed["invals"], "the near-target actual arm still fires"
    assert all(e["dist"] <= 1.0 for e in fixed["invals"]), max(
        e["dist"] for e in fixed["invals"]
    )
    assert _cmd_fires_above_floor(fixed) == []
    end = fixed["end"]
    assert _mag(tuple(end[i] - RUN2_TARGET[i] for i in range(3))) <= 0.1
    assert end[1] - face_y > BRAKE_STANDOFF_M


def test_gov_closed_loop_px4_lag_gov_a_no_commanded_fire_above_floor():
    occ = set(GOV_A_WALL)
    fixed = _node_fold_px4(
        _node_reading, START, GOV_A_TARGET, occ, 160, ladder=False
    )
    assert _cmd_fires_above_floor(fixed) == []
    assert fixed["invals"], "the floor-band handoff still fires (U-16)"
    pose_only = _node_fold_px4(
        _pose_only_reading, START, GOV_A_TARGET, occ, 160, ladder=False
    )
    assert len(_cmd_fires_above_floor(pose_only)) >= 3
    parent = _node_fold_px4(
        _content_only_parent_reading, START, GOV_A_TARGET, occ, 160,
        ladder=False,
    )
    parent_fires = _cmd_fires_above_floor(parent)
    assert len(parent_fires) >= 20
    assert max(e["v_cmd"] for e in parent_fires) >= 1.99


def _near_wall_cases(seed, n):
    rng = random.Random(seed)
    occ = frozenset(
        {(ix, iy, iz) for ix in (10, 11) for iy in range(-20, 21)
         for iz in range(-1, 20)}
        | {(ix, iy, -1) for ix in range(-25, 12) for iy in range(-20, 21)}
    )
    cases = []
    while len(cases) < n:
        tx = (10 - rng.randint(3, 6)) * RES + rng.uniform(0.02, 0.18)
        tgt = (tx, rng.uniform(-2.0, 2.0), rng.uniform(1.0, 3.3))
        tc = world_to_voxel_cell(tgt, RES)
        if min(
            (
                max(abs(c[i] - tc[i]) for i in range(3)) for c in occ
                if abs(c[0] - tc[0]) <= 3 and abs(c[1] - tc[1]) <= 3
                and abs(c[2] - tc[2]) <= 3
            ),
            default=R_DILATION_CELLS + 1,
        ) <= R_DILATION_CELLS:
            continue  # the planner never emits a shell-hot target
        ang = rng.uniform(-1.2, 1.2)
        el = rng.uniform(-0.9, 0.9)
        dist = rng.uniform(3.0, 6.0)
        st = (
            tgt[0] - dist * math.cos(el) * math.cos(ang),
            tgt[1] - dist * math.cos(el) * math.sin(ang),
            min(3.4, max(1.0, tgt[2] - dist * math.sin(el))),
        )
        if not is_path_safe(st, tgt, RES, occ, True, 0.0):
            continue
        cases.append((st, tgt))
    return occ, cases


def test_gov_closed_loop_px4_lag_near_wall_targets_sweep():
    occ, cases = _near_wall_cases(0x60F5C, 10)
    occ = set(occ)
    pose_only_strikes = 0
    for st, tgt in cases:
        fixed = _node_fold_px4(_node_reading, st, tgt, occ, 180)
        assert fixed["min_clear"] > BRAKE_STANDOFF_M, (st, tgt)
        assert all(e["dist"] <= 1.0 for e in fixed["invals"]), (st, tgt)
        assert _cmd_fires_above_floor(fixed) == [], (st, tgt)
        end = fixed["end"]
        assert _mag(tuple(end[i] - tgt[i] for i in range(3))) <= 0.2, (
            st, tgt,
        )
        pose_only = _node_fold_px4(_pose_only_reading, st, tgt, occ, 180)
        pose_only_strikes += pose_only["min_clear"] < BRAKE_STANDOFF_M
    assert pose_only_strikes >= len(cases) // 2, pose_only_strikes


FULL_RAD = math.radians(HEADING_GATE_FULL_DEG)
FLOOR_RAD = math.radians(HEADING_GATE_FLOOR_DEG)
VMAX = GOV_A_VMAX
HFOV_HALF_RAD = math.radians(73.0 / 2.0)
PLAN_EVERY = 6  # ticks per planner emission (~3.3 Hz at 20 Hz)


class _HeadingStub(_Px4TrackingStub):
    K_YAW = 2.78

    def __init__(self, pos, yaw):
        super().__init__(pos)
        self.yaw = yaw

    def track_yaw(self, yaw_sp, dt):
        h = dt / self.SUBSTEPS
        for _ in range(self.SUBSTEPS):
            err = math.remainder(yaw_sp - self.yaw, 2.0 * math.pi)
            self.yaw = math.remainder(
                self.yaw + self.K_YAW * err * h, 2.0 * math.pi
            )


def _heading_fold(
    start,
    target,
    occupied,
    n_ticks,
    gate=True,
    origin="vehicle",
    yaw0=0.0,
    fixed_planner_yaw=None,
    appear_tick=0,
):
    target = tuple(target)
    veh = _HeadingStub(start, yaw0)
    pub = tuple(start)
    smoothed = tuple(start)
    last_vel = (0.0, 0.0, 0.0)
    held = tuple(start)
    pub_yaw = yaw0
    held_yaw = yaw0
    planner_yaw = (
        fixed_planner_yaw
        if fixed_planner_yaw is not None
        else math.atan2(target[1] - start[1], target[0] - start[0])
    )
    ticks = []
    invals = []
    min_clear = float("inf")
    for k in range(n_ticks):
        occ = occupied if k >= appear_tick else frozenset()
        pos = tuple(veh.pos)
        act = tuple(veh.vel)
        if fixed_planner_yaw is None and k % PLAN_EVERY == 0:
            planner_yaw = math.atan2(target[1] - pos[1], target[0] - pos[0])
        cmd_ok, act_ok = braking_arms_ok(
            pos, last_vel, act, A_MAX, RES, occ, True, 0.0,
            STALE_GRID_TIMEOUT_SEC,
        )
        brake_ok = cmd_ok and act_ok
        valid = is_held_target_valid(
            held, pos, RES, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC,
        )
        fired = not (valid and brake_ok)
        if fired:
            held = pos
            held_yaw = pub_yaw
        raw, raw_yaw = target, planner_yaw
        if not is_target_safe(raw, RES, occ, True, 0.0):
            raw, raw_yaw = held, held_yaw
        elif not is_path_safe(
            pos, raw, RES, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC,
        ):
            raw, raw_yaw = held, held_yaw
        elif not brake_ok:
            raw, raw_yaw = held, held_yaw
        else:
            held, held_yaw = raw, raw_yaw
        if fired:
            invals.append(dict(
                tick=k,
                parent=not valid,
                cmd=not cmd_ok,
                actual_only=cmd_ok and not act_ok,
                v_cmd=_mag(last_vel),
                v_act=_mag(act),
                dist=_mag(tuple(pos[i] - target[i] for i in range(3))),
            ))
        smoothed = low_pass(smoothed, raw, GOV_A_TAU, GOV_A_DT)
        bounded = clamp_velocity(pub, smoothed, GOV_A_VMAX, GOV_A_DT)
        req = tuple((bounded[i] - pub[i]) / GOV_A_DT for i in range(3))
        reading = _node_reading(pos, pub, req, occ) if _mag(req) > 0.0 else None
        v_clear = None if reading is None else governed_speed_limit(reading, A_MAX)
        v_head = None
        if gate:
            v_head = heading_gate_cap(
                pos if origin == "vehicle" else pub,
                raw, pub_yaw, VMAX, FULL_RAD, FLOOR_RAD,
            )
        caps = [c for c in (v_clear, v_head) if c is not None]
        capped = cap_speed(req, min(caps)) if caps else req
        gate_err = travel_heading_error(pos, raw, pub_yaw)
        last_vel = clamp_acceleration(last_vel, capped, A_MAX, GOV_A_DT)
        pub = tuple(pub[i] + last_vel[i] * GOV_A_DT for i in range(3))
        pub_yaw = clamp_yaw_rate(pub_yaw, raw_yaw, 1.0, GOV_A_DT)
        veh.track(pub, GOV_A_DT)
        veh.track_yaw(pub_yaw, GOV_A_DT)
        vpos = tuple(veh.pos)
        cam_err = travel_heading_error(vpos, target, veh.yaw)
        if occ:
            min_clear = min(min_clear, _clearance(vpos, occ))
        ticks.append(dict(
            k=k,
            gate_err=gate_err,
            v_clear=v_clear,
            v_head=v_head,
            req=req,
            capped=capped,
            emitted=_mag(last_vel),
            speed_xy=math.hypot(veh.vel[0], veh.vel[1]),
            cam_err=cam_err,
            dist=_mag(tuple(vpos[i] - target[i] for i in range(3))),
            pos=vpos,
        ))
    return dict(ticks=ticks, invals=invals, min_clear=min_clear,
                end=tuple(veh.pos))


def _arrival_tick(fold, radius=0.3):
    return next((t["k"] for t in fold["ticks"] if t["dist"] < radius), None)


def _creep_ticks(fold):
    n = 0
    for t in fold["ticks"]:
        if t["v_head"] is not None and t["v_head"] == min(
            V_HEADING_FLOOR_M_S, VMAX
        ):
            n += 1
        else:
            break
    return n


def test_heading_law_band_values_monotone_symmetric_periodic():
    f = heading_speed_limit
    assert f(0.0, VMAX, FULL_RAD, FLOOR_RAD) == VMAX
    assert f(FULL_RAD, VMAX, FULL_RAD, FLOOR_RAD) == VMAX
    assert f(FLOOR_RAD, VMAX, FULL_RAD, FLOOR_RAD) == V_HEADING_FLOOR_M_S
    assert f(math.pi, VMAX, FULL_RAD, FLOOR_RAD) == V_HEADING_FLOOR_M_S
    mid = f(math.radians(40.0), VMAX, FULL_RAD, FLOOR_RAD)
    assert abs(mid - (VMAX + V_HEADING_FLOOR_M_S) / 2.0) <= 1e-12
    prev = None
    for i in range(3601):
        a = math.pi * i / 3600.0
        v = f(a, VMAX, FULL_RAD, FLOOR_RAD)
        assert V_HEADING_FLOOR_M_S <= v <= VMAX
        assert f(-a, VMAX, FULL_RAD, FLOOR_RAD) == v
        for turns in (-2, -1, 1, 3):
            assert abs(
                f(a + 2.0 * math.pi * turns, VMAX, FULL_RAD, FLOOR_RAD) - v
            ) <= 1e-9
        if prev is not None:
            assert v <= prev
        prev = v
    for a in (0.0, math.radians(45.0), math.pi):
        assert f(a, 0.05, FULL_RAD, FLOOR_RAD) == 0.05


def test_heading_law_nan_quiet_off_and_step():
    f = heading_speed_limit
    for bad in (math.nan, math.inf, -math.inf):
        assert f(bad, VMAX, FULL_RAD, FLOOR_RAD) == VMAX
        assert f(math.pi, VMAX, bad, FLOOR_RAD) == VMAX
        assert f(math.pi, VMAX, FULL_RAD, bad) == VMAX
    assert math.isnan(f(math.pi, math.nan, FULL_RAD, FLOOR_RAD))
    for a in (0.0, 1.0, math.pi, -2.5):
        assert f(a, VMAX, 0.0, 0.0) == VMAX
    step = math.radians(45.0)
    assert f(step, VMAX, step, step) == VMAX
    assert f(step + 1e-9, VMAX, step, step) == V_HEADING_FLOOR_M_S
    ramp0 = f(math.radians(30.0), VMAX, 0.0, math.radians(60.0))
    assert abs(ramp0 - (VMAX + V_HEADING_FLOOR_M_S) / 2.0) <= 1e-12
    assert f(1e-6, VMAX, 0.0, math.radians(60.0)) < VMAX


def test_heading_floor_strictly_below_the_probe_floor_quiet_commanded_arm():
    assert V_HEADING_FLOOR_M_S < BRAKE_V_FLOOR_M_S
    assert V_HEADING_FLOOR_M_S == 0.10
    assert (HEADING_GATE_FULL_DEG, HEADING_GATE_FLOOR_DEG) == (20.0, 60.0)
    assert HEADING_GATE_MIN_XY_M == 0.3
    wall = {(2, iy, iz) for iy in range(-5, 6) for iz in range(5, 16)}
    start = (0.1, 0.1, 2.05)
    rng = random.Random(0x5FD)
    for _ in range(50):
        u = _random_unit(rng)
        creep = tuple(V_HEADING_FLOOR_M_S * c for c in u)
        assert braking_probe_end(start, creep, A_MAX) is None
    toward = (1.0, 0.0, 0.0)
    assert is_braking_path_safe(
        start, tuple(V_HEADING_FLOOR_M_S * c for c in toward), A_MAX, RES,
        wall, True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True
    assert is_braking_path_safe(
        start, tuple(BRAKE_V_FLOOR_M_S * c for c in toward), A_MAX, RES,
        wall, True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False


def test_travel_heading_error_bearing_threshold_and_frames():
    assert abs(abs(travel_heading_error((0, 0, 2), (-4, 0, 2), 0.0))
               - math.pi) <= 1e-12
    assert travel_heading_error((0, 0, 2), (0, 3, 2), math.pi / 2) == 0.0
    wrapped = travel_heading_error((0, 0, 0), (-1.0, -0.1425, 0), 3.0)
    assert abs(wrapped - math.remainder(
        math.atan2(-0.1425, -1.0) - 3.0, 2 * math.pi)) <= 1e-12
    assert -math.pi <= wrapped <= math.pi and abs(wrapped) < 0.5
    assert travel_heading_error((0, 0, 0), (0.2999, 0, 0), 1.0) is None
    assert travel_heading_error((0, 0, 0), (0.3, 0, 0), 1.0) is not None
    assert travel_heading_error((1, 1, 3.6), (1.1, 1.1, 1.0), 0.0) is None
    assert travel_heading_error((0, 0, 3.6), (2, 1, 1.0), 0.3) == \
        travel_heading_error((0, 0, 0.0), (2, 1, 0.0), 0.3)
    for bad in (math.nan, math.inf):
        assert travel_heading_error((bad, 0, 0), (2, 0, 0), 0.0) is None
        assert travel_heading_error((0, 0, 0), (2, bad, 0), 0.0) is None
        assert travel_heading_error((0, 0, 0), (2, 0, 0), bad) is None
    rng = random.Random(0x5FE)
    for _ in range(500):
        o = tuple(rng.uniform(-5, 5) for _ in range(3))
        t = tuple(rng.uniform(-5, 5) for _ in range(3))
        y = rng.uniform(-math.pi, math.pi)
        e_enu = travel_heading_error(o, t, y)
        e_ned = travel_heading_error(
            enu_to_ned_position(*o), enu_to_ned_position(*t),
            enu_yaw_to_ned_yaw(y),
        )
        if e_enu is None:
            assert e_ned is None
            continue
        assert abs(abs(e_enu) - abs(e_ned)) <= 1e-9
        c_enu = heading_gate_cap(o, t, y, VMAX, FULL_RAD, FLOOR_RAD)
        c_ned = heading_gate_cap(
            enu_to_ned_position(*o), enu_to_ned_position(*t),
            enu_yaw_to_ned_yaw(y), VMAX, FULL_RAD, FLOOR_RAD,
        )
        if c_enu is None or c_ned is None:
            # Only an fp hair at the release boundary may differ.
            assert c_enu == c_ned or abs(abs(e_enu) - FULL_RAD) <= 1e-9
        else:
            assert abs(c_enu - c_ned) <= 1e-9


def test_heading_gate_cap_binds_only_below_vmax_pure_delegation():
    rng = random.Random(0x5FF)
    binding = released = undefined = 0
    for _ in range(2000):
        o = tuple(rng.uniform(-3, 3) for _ in range(3))
        t = tuple(o[i] + rng.uniform(-1.5, 1.5) for i in range(3))
        y = rng.uniform(-4, 4)
        cap = heading_gate_cap(o, t, y, VMAX, FULL_RAD, FLOOR_RAD)
        e = travel_heading_error(o, t, y)
        if e is None:
            undefined += 1
            assert cap is None
            continue
        law = heading_speed_limit(e, VMAX, FULL_RAD, FLOOR_RAD)
        if law < VMAX:
            binding += 1
            assert cap == law
        else:
            released += 1
            assert cap is None
            assert abs(e) <= FULL_RAD
        assert heading_gate_cap(o, t, y, VMAX, 0.0, 0.0) is None
        assert heading_gate_cap(o, t, y, math.nan, FULL_RAD, FLOOR_RAD) is None
    assert binding >= 500 and released >= 100 and undefined >= 20
    assert heading_gate_cap(
        (0, 0, 2), (0, 2, 2), 0.0, VMAX, FULL_RAD, FLOOR_RAD
    ) == V_HEADING_FLOOR_M_S


def test_validate_heading_gate_params_accepts_and_rejects():
    for full, floor in ((20.0, 60.0), (0, 0), (0.0, 0.0), (60, 60),
                        (180.0, 180.0), (20.5, 59.5), (1e-6, 60.0)):
        validate_heading_gate_params(full, floor)
    for full, floor in ((60.0, 20.0), (-1.0, 60.0), (20.0, 181.0),
                        (math.nan, 60.0), (20.0, math.inf), (True, 60.0),
                        (20.0, "60"), (None, 60.0), (20.0, 0.0)):
        with pytest.raises(ValueError):
            validate_heading_gate_params(full, floor)
    for floor in (HEADING_GATE_FLOOR_DEG, 0.5, 180.0):
        for full in (0, 0.0, -0.0):
            with pytest.raises(ValueError, match="NOT off"):
                validate_heading_gate_params(full, floor)


def test_heading_pivot_180_floor_speed_until_the_yaw_converges():
    start, target = (0.1, 0.1, 2.05), (-3.9, 0.1, 2.05)
    fold = _heading_fold(start, target, frozenset(), 200, yaw0=0.0)
    arrive = _arrival_tick(fold)
    assert arrive is not None
    pre = fold["ticks"][:arrive]
    creeping = [
        t for t in pre
        if t["gate_err"] is not None and abs(t["gate_err"]) >= FLOOR_RAD
    ]
    assert len(creeping) >= 40
    for t in creeping:
        assert t["emitted"] <= V_HEADING_FLOOR_M_S + 1e-12, t
    for t in pre:
        if t["v_head"] is not None:
            assert t["emitted"] <= t["v_head"] + 1e-12, t
    full = next(t for t in pre if t["emitted"] >= 0.95 * VMAX)
    assert abs(full["gate_err"]) <= FULL_RAD
    parent = _heading_fold(start, target, frozenset(), 200, gate=False, yaw0=0.0)
    blind = [
        t["emitted"] for t in parent["ticks"]
        if t["gate_err"] is not None and abs(t["gate_err"]) >= FLOOR_RAD
    ]
    assert max(blind) >= 1.9
    assert _arrival_tick(parent) + 30 <= arrive


def _blind_travel(fold):
    """Metres and top speed moved in xy with the target outside the camera HFOV, beyond 1 m."""
    dist = 0.0
    top = 0.0
    for t in fold["ticks"]:
        if (
            t["dist"] > 1.0
            and t["cam_err"] is not None
            and abs(t["cam_err"]) > HFOV_HALF_RAD
        ):
            dist += t["speed_xy"] * GOV_A_DT
            top = max(top, t["speed_xy"])
    return dist, top


def test_heading_camera_forward_under_the_fitted_px4_yaw_lag():
    start = (0.1, 0.1, 2.05)
    for deg, parent_floor in ((90, None), (120, None), (150, 1.5), (180, 2.0)):
        a = math.radians(deg)
        target = (start[0] + 5.0 * math.cos(a), start[1] + 5.0 * math.sin(a), 2.05)
        gated = _heading_fold(start, target, frozenset(), 260, yaw0=0.0)
        dist, top = _blind_travel(gated)
        assert dist <= 0.25 and top <= 0.30, (deg, dist, top)
        parent = _heading_fold(
            start, target, frozenset(), 260, gate=False, yaw0=0.0
        )
        p_dist, p_top = _blind_travel(parent)
        assert p_dist > dist
        if parent_floor is not None:
            assert p_dist >= parent_floor, (deg, p_dist)
        if deg == 180:
            assert p_top >= 1.9
            assert _arrival_tick(gated) - _arrival_tick(parent) <= 50


def test_heading_bearing_from_the_vehicle_not_the_setpoint_hold_with_lag():
    wall = frozenset((33, iy, iz) for iy in range(-12, 13) for iz in range(0, 18))
    start, target = (0.09, 0.05, 2.05), (14.0, 0.05, 2.05)
    kw = dict(yaw0=0.0, appear_tick=60)
    parent = _heading_fold(start, target, wall, 240, gate=False, **kw)
    gated = _heading_fold(start, target, wall, 240, **kw)
    oracle = _heading_fold(start, target, wall, 240, origin="setpoint", **kw)
    assert parent["min_clear"] > BRAKE_STANDOFF_M
    assert [t["pos"] for t in gated["ticks"]] == [t["pos"] for t in parent["ticks"]]
    assert gated["invals"] == parent["invals"]
    assert oracle["min_clear"] <= parent["min_clear"] - 0.1
    assert len(oracle["invals"]) >= len(parent["invals"]) + 10
    assert sum(t["v_head"] is not None for t in oracle["ticks"]) >= 20


_PIVOT_Z = range(0, 18)


def _pivot_shape(kind, a, b):
    if kind == "jamb":
        return frozenset((0, iy, iz) for iy in range(0, a) for iz in _PIVOT_Z)
    if kind == "pillar":
        return frozenset(
            (ix, iy, iz) for ix in range(0, a) for iy in range(0, b)
            for iz in _PIVOT_Z
        )
    return frozenset(
        {(0, iy, iz) for iy in range(0, a) for iz in _PIVOT_Z}
        | {(ix, 0, iz) for ix in range(0, b) for iz in _PIVOT_Z}
    )


# (shape, a, b, vehicle position, yaw in deg): content ~0.6 m away, target 3.5 m behind.
_PIVOT_FIXTURES = (
    ("pillar", 3, 1, (-0.08, -0.62, 2.05), -41),
    ("jamb", 8, 7, (0.05, -0.61, 2.05), -37),
    ("jamb", 6, 9, (0.72, -0.27, 2.05), 16),
    ("pillar", 1, 1, (0.77, 0.07, 2.05), 64),
    ("corner", 11, 8, (-0.57, -0.09, 2.05), 133),
    ("jamb", 14, 3, (0.47, -0.53, 2.05), -106),
    ("corner", 6, 6, (1.19, -0.61, 2.05), -141),
    ("corner", 15, 10, (-0.62, 0.03, 2.05), 130),
    ("pillar", 1, 3, (-0.57, 0.59, 2.05), -130),
)


def _behind(p, yaw_deg, d):
    y = math.radians(yaw_deg) + math.pi
    return (round(p[0] + d * math.cos(y), 3), round(p[1] + d * math.sin(y), 3), p[2])


def test_heading_pivot_0p6m_from_a_wall_never_invalidates(monkeypatch):
    for occ, p in (
        (frozenset((0, iy, iz) for iy in range(-25, 26) for iz in _PIVOT_Z),
         (-0.6, 0.1, 2.05)),
        (frozenset((ix, 3, iz) for ix in range(-25, 26) for iz in _PIVOT_Z),
         (0.1, 0.0, 2.05)),
    ):
        assert abs(_clearance(p, occ) - 0.6) <= 1e-9
        target = _behind(p, 0.0, 4.0)
        fold = _heading_fold(p, target, occ, 220, yaw0=0.0)
        assert fold["invals"] == []
        assert _arrival_tick(fold) is not None
        parent = _heading_fold(p, target, occ, 220, gate=False, yaw0=0.0)
        assert parent["invals"] == []
        with monkeypatch.context() as m:
            m.setattr(
                "aether_pilot.safety.V_HEADING_FLOOR_M_S", BRAKE_V_FLOOR_M_S
            )
            at_probe_floor = _heading_fold(p, target, occ, 220, yaw0=0.0)
        assert at_probe_floor["invals"] == []
    gated_fires = parent_fires = 0
    for kind, a, b, p, yaw_deg in _PIVOT_FIXTURES:
        occ = _pivot_shape(kind, a, b)
        target = _behind(p, yaw_deg, 3.5)
        assert 0.57 <= _clearance(p, occ) <= 0.63, kind
        assert is_target_safe(target, RES, occ, True, 0.0)
        assert is_path_safe(p, target, RES, occ, True, 0.0)
        tcell = world_to_voxel_cell(target, RES)
        assert min(
            max(abs(c[i] - tcell[i]) for i in range(3)) for c in occ
        ) > R_DILATION_CELLS
        n = math.hypot(target[0] - p[0], target[1] - p[1])
        creep_015 = (
            BRAKE_V_FLOOR_M_S * (target[0] - p[0]) / n,
            BRAKE_V_FLOOR_M_S * (target[1] - p[1]) / n,
            0.0,
        )
        assert is_braking_path_safe(
            p, creep_015, A_MAX, RES, occ, True, 0.0, STALE_GRID_TIMEOUT_SEC,
        ) is False
        yaw0 = math.radians(yaw_deg)
        gated = _heading_fold(p, target, occ, 200, yaw0=yaw0)
        creep = _creep_ticks(gated)
        assert creep >= 40, (kind, creep)
        assert [e for e in gated["invals"] if e["tick"] <= creep] == [], kind
        parent = _heading_fold(p, target, occ, 200, gate=False, yaw0=yaw0)
        assert parent["invals"], kind
        assert len(gated["invals"]) <= len(parent["invals"]), kind
        assert gated["min_clear"] > BRAKE_STANDOFF_M
        g_fires = _cmd_fires_above_floor(gated)
        p_fires = _cmd_fires_above_floor(parent)
        assert len(g_fires) <= len(p_fires), kind
        assert all(e["tick"] > creep for e in g_fires), kind
        gated_fires += len(g_fires)
        parent_fires += len(p_fires)
        with monkeypatch.context() as m:
            m.setattr(
                "aether_pilot.safety.V_HEADING_FLOOR_M_S", BRAKE_V_FLOOR_M_S
            )
            oracle = _heading_fold(p, target, occ, 200, yaw0=yaw0)
        assert oracle["invals"] and oracle["invals"][0]["tick"] <= 5, kind
    assert gated_fires <= 2, gated_fires
    assert parent_fires >= 20 and parent_fires > gated_fires, parent_fires


def test_heading_doorway_transit_at_speed_unchanged():
    wall = frozenset(
        (4, iy, iz)
        for iy in range(-20, 21)
        for iz in range(0, 16)
        if not (0 <= iy <= 14)
    )
    start, target = (-3.0, 1.5, 1.1), (4.5, 1.5, 1.1)
    for yaw0 in (0.0, math.radians(15.0)):
        gated = _heading_fold(start, target, wall, 160, yaw0=yaw0)
        parent = _heading_fold(start, target, wall, 160, gate=False, yaw0=yaw0)
        arrive = _arrival_tick(parent)
        assert arrive is not None and _arrival_tick(gated) == arrive
        transit = gated["ticks"][:arrive]
        assert [t["pos"] for t in transit] == [
            t["pos"] for t in parent["ticks"][:arrive]
        ]
        assert all(t["v_head"] is None for t in transit)
        crossing = [t for t in transit if 0.7 <= t["pos"][0] <= 1.1]
        assert crossing and min(t["speed_xy"] for t in crossing) >= 1.9
        assert [e for e in gated["invals"] if e["tick"] < arrive] == []
    turned = _heading_fold(start, target, wall, 160, yaw0=math.radians(90.0))
    assert any(t["v_head"] is not None for t in turned["ticks"])


def test_heading_composed_governor_min_wins():
    wall = frozenset(
        (ix, iy, iz) for ix in (7, 8) for iy in range(-12, 13) for iz in range(0, 18)
    )
    start, target = (-4.0, 0.05, 2.05), (0.85, 0.05, 2.05)
    assert is_path_safe(start, target, RES, wall, True, 0.0)
    off = math.radians(40.0)
    fold = _heading_fold(
        start, target, wall, 200, yaw0=off, fixed_planner_yaw=off
    )
    heading_binds = clearance_binds = 0
    for t in fold["ticks"]:
        req = _mag(t["req"])
        caps = [c for c in (t["v_clear"], t["v_head"]) if c is not None]
        want = min([req] + caps)
        assert abs(_mag(t["capped"]) - want) <= 1e-12
        if req > 0.0 and _mag(t["capped"]) > 0.0:
            dot = sum(t["req"][i] * t["capped"][i] for i in range(3))
            assert abs(dot - req * _mag(t["capped"])) <= 1e-9
        if t["v_head"] is not None and req > t["v_head"] and (
            t["v_clear"] is None or t["v_head"] < t["v_clear"]
        ):
            heading_binds += 1
        if t["v_clear"] is not None and req > t["v_clear"] and (
            t["v_head"] is None or t["v_clear"] < t["v_head"]
        ):
            clearance_binds += 1
    assert heading_binds >= 20 and clearance_binds >= 20
    assert abs(
        heading_speed_limit(off, VMAX, FULL_RAD, FLOOR_RAD)
        - (VMAX + V_HEADING_FLOOR_M_S) / 2.0
    ) <= 1e-12
    assert _cmd_fires_above_floor(fold) == []
    assert fold["min_clear"] > BRAKE_STANDOFF_M
    assert _arrival_tick(fold) is not None


def test_heading_gov_closed_loop_folds_unchanged_and_safe_with_the_gate():
    occ = frozenset(RUN2_OCC)
    yaw = math.atan2(
        RUN2_TARGET[1] - RUN2_START[1], RUN2_TARGET[0] - RUN2_START[0]
    )
    on = _heading_fold(RUN2_START, RUN2_TARGET, occ, 200, yaw0=yaw)
    off = _heading_fold(RUN2_START, RUN2_TARGET, occ, 200, gate=False, yaw0=yaw)
    assert [t["pos"] for t in on["ticks"]] == [t["pos"] for t in off["ticks"]]
    assert on["invals"] == off["invals"]
    assert on["min_clear"] > BRAKE_STANDOFF_M
    occ2, cases = _near_wall_cases(0x60F5C, 10)
    rng = random.Random(0x5A1)
    for start, target in cases:
        yaw = math.atan2(target[1] - start[1], target[0] - start[0])
        on = _heading_fold(start, target, occ2, 180, yaw0=yaw)
        off = _heading_fold(start, target, occ2, 180, gate=False, yaw0=yaw)
        assert [t["pos"] for t in on["ticks"]] == [t["pos"] for t in off["ticks"]]
        assert on["invals"] == off["invals"]
        yaw0 = rng.uniform(-math.pi, math.pi)
        on = _heading_fold(start, target, occ2, 300, yaw0=yaw0)
        off = _heading_fold(start, target, occ2, 300, gate=False, yaw0=yaw0)
        assert on["min_clear"] > BRAKE_STANDOFF_M, (start, target)
        assert _cmd_fires_above_floor(on) == [], (start, target)
        assert all(e["dist"] <= 1.0 for e in on["invals"]), (start, target)
        end = on["end"]
        assert _mag(tuple(end[i] - target[i] for i in range(3))) <= 0.2
        assert len(on["invals"]) <= len(off["invals"]), (start, target)


def test_heading_gate_run3_tumble_negative():
    from test_safety import _RUN3_TARGET, _tumble_samples

    samples = _tumble_samples()
    assert len(samples) == 12
    seen = 0
    for pose, velocity in samples:
        for step in range(36):
            yaw = math.radians(-180.0 + 10.0 * step)
            cap = heading_gate_cap(
                pose, _RUN3_TARGET, yaw, VMAX, FULL_RAD, FLOOR_RAD
            )
            if cap is None:
                continue
            seen += 1
            assert math.isfinite(cap)
            assert V_HEADING_FLOOR_M_S <= cap < VMAX
            capped = cap_speed(velocity, cap)
            assert _mag(capped) <= max(cap, 0.0) + 1e-12 or _mag(velocity) <= cap
            dot = sum(velocity[i] * capped[i] for i in range(3))
            assert dot >= 0.0
            assert abs(dot - _mag(velocity) * _mag(capped)) <= 1e-9
    assert seen >= 100


def test_heading_node_wiring_source_pins():
    import ast
    import os

    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "aether_pilot",
        "pilot_node.py",
    )
    with open(path, "r", encoding="utf-8") as fh:
        source = fh.read()
    tree = ast.parse(source)

    def _calls(root, name):
        return [
            node for node in ast.walk(root)
            if isinstance(node, ast.Call)
            and (
                getattr(node.func, "id", None) == name
                or getattr(node.func, "attr", None) == name
            )
        ]

    def _self_attr(node, attr):
        return (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id == "self"
            and node.attr == attr
        )

    (tick,) = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "tick"
    ]
    (call,) = _calls(tree, "heading_gate_cap")
    assert call in list(ast.walk(tick))
    args = call.args
    assert len(args) == 6 and not call.keywords
    assert _self_attr(args[0], "current_ned")
    assert isinstance(args[1], ast.Name) and args[1].id == "raw_pos"
    assert _self_attr(args[2], "smoothed_yaw")
    assert _self_attr(args[3], "max_velocity")
    assert _self_attr(args[4], "heading_gate_full_rad")
    assert _self_attr(args[5], "heading_gate_floor_rad")
    raw_writes = [
        n.lineno for n in ast.walk(tick)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "raw_pos" for t in n.targets)
    ]
    assert raw_writes and all(w < call.lineno for w in raw_writes)
    (low_pass_call,) = _calls(tick, "low_pass")
    assert low_pass_call.lineno < call.lineno
    (accel_call,) = _calls(tick, "clamp_acceleration")
    assert call.lineno < accel_call.lineno
    yaw_writes = [
        n.lineno for n in ast.walk(tick)
        if isinstance(n, ast.Assign)
        and any(_self_attr(t, "smoothed_yaw") for t in n.targets)
    ]
    assert yaw_writes and all(call.lineno < w for w in yaw_writes)
    (cap_call,) = _calls(tick, "cap_speed")
    cap_arg = cap_call.args[1]
    assert (
        isinstance(cap_arg, ast.Call)
        and getattr(cap_arg.func, "id", None) == "min"
        and isinstance(cap_arg.args[0], ast.Name)
        and cap_arg.args[0].id == "speed_caps"
    )
    (caps_bind,) = [
        n for n in ast.walk(tick)
        if isinstance(n, ast.Assign)
        and any(isinstance(t, ast.Name) and t.id == "speed_caps" for t in n.targets)
    ]
    names = {n.id for n in ast.walk(caps_bind.value) if isinstance(n, ast.Name)}
    assert {"v_allow", "v_heading"} <= names
    comp = caps_bind.value
    assert isinstance(comp, ast.ListComp) and len(comp.generators) == 1
    caps_iter = comp.generators[0].iter
    assert isinstance(caps_iter, ast.Tuple)
    assert [
        e.id if isinstance(e, ast.Name) else None for e in caps_iter.elts
    ] == ["v_allow", "v_heading", "v_prox"]
    heading_writes = [
        n for n in ast.walk(tick)
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign, ast.NamedExpr))
        and any(
            isinstance(t, ast.Name) and t.id == "v_heading"
            for t in (n.targets if isinstance(n, ast.Assign) else [n.target])
        )
    ]
    assert len(heading_writes) == 2, [w.lineno for w in heading_writes]
    (cap_write,) = [w for w in heading_writes if w.value is call]
    (none_write,) = [w for w in heading_writes if w is not cap_write]
    assert isinstance(none_write.value, ast.Constant)
    assert none_write.value.value is None
    assert none_write.lineno < cap_write.lineno < caps_bind.lineno
    (init,) = [
        n for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef) and n.name == "__init__"
    ]
    for edge in ("full", "floor"):
        writes = [
            n for n in ast.walk(tree)
            if isinstance(n, ast.Assign)
            and any(_self_attr(t, f"heading_gate_{edge}_rad") for t in n.targets)
        ]
        assert len(writes) == 1, edge
        (write,) = writes
        assert write in list(ast.walk(init)), edge
        value = write.value
        assert isinstance(value, ast.Call), edge
        assert (
            isinstance(value.func, ast.Attribute)
            and isinstance(value.func.value, ast.Name)
            and value.func.value.id == "math"
            and value.func.attr == "radians"
        ), edge
        assert len(value.args) == 1 and not value.keywords, edge
        assert isinstance(value.args[0], ast.Name), edge
        assert value.args[0].id == f"heading_gate_{edge}_deg", edge
    for node in ast.walk(tick):
        if isinstance(node, ast.Assign) and node.lineno > call.lineno:
            for t in node.targets:
                assert not _self_attr(t, "last_safe_target_pos")
                assert not _self_attr(t, "last_safe_target_yaw")
    assert _calls(tree, "validate_heading_gate_params")
    (ctor,) = _calls(tree, "AetherPilot")
    threaded = {kw.arg for kw in ctor.keywords}
    assert {"heading_gate_full_deg", "heading_gate_floor_deg"} <= threaded
    assert 'f"speed governed: {requested_speed:.2f} m/s -> "' in source
    assert 'f"speed governed (heading): {requested_speed:.2f} m/s "' in source


# Separate DDS domain keeps the test node's discovery off a live sim's default domain.
_NODE_LOOP_DOMAIN_ID = 77


class _FakeClock:
    def __init__(self, ns):
        self.ns = ns

    def now(self):
        from types import SimpleNamespace

        return SimpleNamespace(nanoseconds=self.ns)


def _node_heading_loop(
    pilot_node,
    start,
    target,
    occupied,
    n_ticks,
    yaw0,
    gate_deg=(HEADING_GATE_FULL_DEG, HEADING_GATE_FLOOR_DEG),
    appear_tick=0,
):
    from geometry_msgs.msg import PoseStamped
    from px4_msgs.msg import VehicleOdometry

    node = pilot_node.AetherPilot(
        "",
        1,
        2,
        max_velocity=VMAX,
        max_accel=A_MAX,
        max_yaw_rate=1.0,
        smoothing_tau=GOV_A_TAU,
        max_alt=3.5,
        takeoff_alt=2.0,
        expected_spawn_gz=None,
        heading_gate_full_deg=gate_deg[0],
        heading_gate_floor_deg=gate_deg[1],
    )
    try:
        node.timer.cancel()
        clock = _FakeClock(10 ** 12)
        node.get_clock = lambda: clock
        setpoints = []
        node.pub_setpoint.publish = setpoints.append
        node.pub_offboard.publish = lambda msg: None
        node.pub_command.publish = lambda msg: None
        veh = _HeadingStub(start, yaw0)

        def odom():
            msg = VehicleOdometry()
            msg.position = [float(c) for c in enu_to_ned_position(*veh.pos)]
            yaw_ned = enu_yaw_to_ned_yaw(veh.yaw)
            msg.q = [math.cos(yaw_ned / 2.0), 0.0, 0.0, math.sin(yaw_ned / 2.0)]
            msg.velocity = [float(c) for c in enu_to_ned_position(*veh.vel)]
            msg.velocity_frame = VehicleOdometry.VELOCITY_FRAME_NED
            node.on_odom(msg)

        odom()
        node.smoothed_yaw = enu_yaw_to_ned_yaw(yaw0)
        node.last_safe_target_yaw = enu_yaw_to_ned_yaw(yaw0)
        node.have_voxel_grid = True
        planner_yaw = math.atan2(target[1] - start[1], target[0] - start[0])
        prev_sp = tuple(start)
        records = []
        for k in range(n_ticks):
            clock.ns += 50_000_000
            node.occupied_cells = set(occupied) if k >= appear_tick else set()
            node.last_voxel_grid_time = clock.ns * 1e-9
            if k % PLAN_EVERY == 0:
                planner_yaw = math.atan2(
                    target[1] - veh.pos[1], target[0] - veh.pos[0]
                )
            goal = PoseStamped()
            goal.header.frame_id = "map"
            (
                goal.pose.position.x,
                goal.pose.position.y,
                goal.pose.position.z,
            ) = (float(c) for c in target)
            goal.pose.orientation.z = math.sin(planner_yaw / 2.0)
            goal.pose.orientation.w = math.cos(planner_yaw / 2.0)
            node.on_target(goal)
            odom()
            node.tick()
            assert len(setpoints) == k + 1
            sp = setpoints[-1]
            sp_enu = enu_to_ned_position(*(float(c) for c in sp.position))
            veh.track(sp_enu, GOV_A_DT)
            veh.track_yaw(enu_yaw_to_ned_yaw(float(sp.yaw)), GOV_A_DT)
            records.append(dict(
                pos=tuple(veh.pos),
                emitted=math.dist(sp_enu, prev_sp) / GOV_A_DT,
            ))
            prev_sp = sp_enu
        return records
    finally:
        node.destroy_node()


def _max_divergence(node_records, fold_ticks):
    return max(
        math.dist(a["pos"], b["pos"]) for a, b in zip(node_records, fold_ticks)
    )


def test_heading_node_tick_in_the_loop_is_the_fold():
    pytest.importorskip("rclpy", reason="the node loop needs rclpy")
    pytest.importorskip("px4_msgs", reason="pilot_node needs px4_msgs")
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    from aether_pilot import pilot_node

    owns_context = not rclpy.ok()
    if owns_context:
        rclpy.init(
            domain_id=_NODE_LOOP_DOMAIN_ID,
            signal_handler_options=SignalHandlerOptions.NO,
        )
    try:
        start, target = (0.1, 0.1, 2.05), (-3.9, 0.1, 2.05)
        node = _node_heading_loop(
            pilot_node, start, target, frozenset(), 200, yaw0=0.0
        )
        fold = _heading_fold(start, target, frozenset(), 200, yaw0=0.0)
        arrive = _arrival_tick(fold)
        assert arrive is not None and arrive > 60
        assert _max_divergence(node[:arrive], fold["ticks"][:arrive]) <= 1e-5
        creep = [r["emitted"] for r in node[:40]]
        assert all(v <= V_HEADING_FLOOR_M_S + 1e-4 for v in creep), creep
        first_full = next(k for k, r in enumerate(node) if r["emitted"] >= 1.9)
        fold_full = next(t["k"] for t in fold["ticks"] if t["emitted"] >= 1.9)
        assert first_full == fold_full >= 50
        parent = _heading_fold(start, target, frozenset(), 200, gate=False, yaw0=0.0)
        parent_full = next(t["k"] for t in parent["ticks"] if t["emitted"] >= 1.9)
        assert parent_full + 30 <= fold_full

        wall = frozenset(
            (33, iy, iz) for iy in range(-12, 13) for iz in range(0, 18)
        )
        start, target = (0.09, 0.05, 2.05), (14.0, 0.05, 2.05)
        node = _node_heading_loop(
            pilot_node, start, target, wall, 240, yaw0=0.0, appear_tick=60
        )
        fold = _heading_fold(start, target, wall, 240, yaw0=0.0, appear_tick=60)
        # Past a hover-hold the fold keeps the parent's setpoint chain; the node stops instead.
        first_hold = fold["invals"][0]["tick"]
        assert first_hold == 60
        assert _max_divergence(node[:first_hold], fold["ticks"][:first_hold]) <= 1e-5
        node_clear = min(_clearance(r["pos"], wall) for r in node[60:])
        assert node_clear > fold["min_clear"] + 0.1
        assert node_clear > BRAKE_STANDOFF_M

        start, target = (0.1, 0.1, 2.05), (-3.9, 0.1, 2.05)
        node = _node_heading_loop(
            pilot_node, start, target, frozenset(), 200, yaw0=0.0,
            gate_deg=(0.0, 0.0),
        )
        parent = _heading_fold(start, target, frozenset(), 200, gate=False, yaw0=0.0)
        assert _max_divergence(node, parent["ticks"]) <= 1e-5
        assert max(r["emitted"] for r in node[:40]) >= 1.9
    finally:
        if owns_context:
            rclpy.shutdown()
