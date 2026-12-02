# SPDX-License-Identifier: Apache-2.0
"""Tests for the pure-function safety checks in aether_pilot.safety."""
import inspect
import math
import random

from aether_pilot.safety import (
    BRAKE_PROBE_CAP_M,
    BRAKE_STANDOFF_M,
    BRAKE_T_REACT_S,
    BRAKE_V_FLOOR_M_S,
    K_DILATION_EXEMPT_CELLS,
    R_DILATION_CELLS,
    STALE_GRID_TIMEOUT_SEC,
    _entry_parameter,
    braking_arms_ok,
    braking_probe_end,
    first_blocking_cell,
    is_braking_path_safe,
    is_held_target_valid,
    is_occupied_rgb,
    is_path_safe,
    is_target_safe,
    segment_supercover_cells,
    should_log_accept,
    world_to_voxel_cell,
)


def test_world_to_voxel_cell_quantises_positive_coordinates():
    assert world_to_voxel_cell((1.05, 2.10, 0.30), 0.2) == (5, 10, 1)


def test_world_to_voxel_cell_handles_negative_coordinates():
    assert world_to_voxel_cell((-0.05, -0.30, -1.50), 0.2) == (-1, -2, -8)


def test_world_to_voxel_cell_at_boundary_lands_in_upper_cell():
    """Cells are half-open [k*res, (k+1)*res), matching the core voxel grid."""
    assert world_to_voxel_cell((0.2, 0.0, 0.0), 0.2) == (1, 0, 0)


def test_is_occupied_rgb_recognises_red():
    assert is_occupied_rgb(0x00FF0000) is True


def test_is_occupied_rgb_rejects_free_green():
    assert is_occupied_rgb(0x0000C800) is False


def test_is_occupied_rgb_rejects_other_red_intensities_and_colors():
    assert is_occupied_rgb(0x00800000) is False
    assert is_occupied_rgb(0x00000000) is False
    assert is_occupied_rgb(0x0000FF00) is False
    assert is_occupied_rgb(0x000000FF) is False


def test_is_target_safe_fails_open_when_no_grid_arrived():
    assert is_target_safe(
        target_pos=(1.0, 0.0, 0.0),
        resolution=0.2,
        occupied_cells=set(),
        have_grid=False,
        grid_age_sec=0.0,
        stale_timeout_sec=STALE_GRID_TIMEOUT_SEC,
    ) is True


def test_is_target_safe_fails_open_on_stale_grid():
    target = (1.0, 0.0, 0.0)
    target_cell = world_to_voxel_cell(target, 0.2)
    assert is_target_safe(
        target_pos=target,
        resolution=0.2,
        occupied_cells={target_cell},
        have_grid=True,
        grid_age_sec=6.0,
        stale_timeout_sec=5.0,
    ) is True


def test_is_target_safe_rejects_target_in_occupied_cell():
    target = (1.0, 0.0, 0.0)
    target_cell = world_to_voxel_cell(target, 0.2)
    assert is_target_safe(
        target_pos=target,
        resolution=0.2,
        occupied_cells={target_cell},
        have_grid=True,
        grid_age_sec=1.0,
        stale_timeout_sec=5.0,
    ) is False


def test_is_target_safe_accepts_target_in_non_occupied_cell():
    target = (0.5, 0.0, 0.0)
    assert is_target_safe(
        target_pos=target,
        resolution=0.2,
        occupied_cells={(5, 0, 0)},
        have_grid=True,
        grid_age_sec=1.0,
        stale_timeout_sec=5.0,
    ) is True


def test_is_target_safe_at_exact_stale_boundary_treats_grid_as_stale():
    target = (1.0, 0.0, 0.0)
    target_cell = world_to_voxel_cell(target, 0.2)
    assert is_target_safe(
        target_pos=target,
        resolution=0.2,
        occupied_cells={target_cell},
        have_grid=True,
        grid_age_sec=5.0,
        stale_timeout_sec=5.0,
    ) is True


def test_is_target_safe_accepts_when_occupied_cells_empty():
    assert is_target_safe(
        target_pos=(100.0, 100.0, 100.0),
        resolution=0.2,
        occupied_cells=set(),
        have_grid=True,
        grid_age_sec=0.5,
        stale_timeout_sec=5.0,
    ) is True


def _lerp(start, end, frac):
    return (
        start[0] + frac * (end[0] - start[0]),
        start[1] + frac * (end[1] - start[1]),
        start[2] + frac * (end[2] - start[2]),
    )


def _cell_index_deltas(start, end, resolution):
    cs = world_to_voxel_cell(start, resolution)
    ce = world_to_voxel_cell(end, resolution)
    return abs(ce[0] - cs[0]), abs(ce[1] - cs[1]), abs(ce[2] - cs[2])


def _seeded_segments(seed, count, origin_range=15.0, delta_range=7.5):
    rng = random.Random(seed)
    segments = []
    for _ in range(count):
        start = tuple(rng.uniform(-origin_range, origin_range) for _ in range(3))
        end = tuple(start[i] + rng.uniform(-delta_range, delta_range) for i in range(3))
        segments.append((start, end))
    return segments


def _u3_segments():
    return _seeded_segments(seed=20260708, count=25)


# Thin wall at x-index 4 with a one-cell hole; 0.5 m keeps corner arithmetic exact.
_DOOR_RES = 0.5
_DOOR_HOLE = (4, 2, 4)


def _doorway_wall_cells():
    return {
        (4, iy, iz)
        for iy in range(-6, 7)
        for iz in range(0, 9)
        if (4, iy, iz) != _DOOR_HOLE
    }


def _separator_slab(axis, k, start, end, resolution):
    cs = world_to_voxel_cell(start, resolution)
    ce = world_to_voxel_cell(end, resolution)
    others = [i for i in range(3) if i != axis]
    ranges = {}
    for o in others:
        ranges[o] = range(min(cs[o], ce[o]) - 2, max(cs[o], ce[o]) + 3)
    slab = set()
    for j in ranges[others[0]]:
        for m in ranges[others[1]]:
            cell = [0, 0, 0]
            cell[axis] = k
            cell[others[0]] = j
            cell[others[1]] = m
            slab.add(tuple(cell))
    return slab


_RUN2_RES = 0.2
_RUN2_START = (-5.55, -2.30, 2.50)
_RUN2_TARGET = (1.35, -2.30, 2.50)


def _part_v_n_slab():
    return {(-26, iy, iz) for iy in range(-15, -8) for iz in range(9, 16)}


def test_supercover_axis_aligned_enumerates_exact_cells():
    start = (0.5, 0.1, 0.1)
    end = (1.9, 0.1, 0.1)
    expected = {(i, 0, 0) for i in range(2, 10)}
    assert segment_supercover_cells(start, end, 0.2) == expected


def test_supercover_includes_both_endpoint_cells():
    for start, end in _seeded_segments(seed=20260710, count=50):
        cells = segment_supercover_cells(start, end, 0.2)
        assert world_to_voxel_cell(start, 0.2) in cells
        assert world_to_voxel_cell(end, 0.2) in cells


def test_supercover_covers_every_sampled_point_of_segment():
    for start, end in _u3_segments():
        cells = segment_supercover_cells(start, end, 0.2)
        for s in range(1000):
            p = _lerp(start, end, s / 999.0)
            assert world_to_voxel_cell(p, 0.2) in cells


def test_supercover_symmetric_as_set():
    for start, end in _u3_segments():
        assert segment_supercover_cells(start, end, 0.2) == (
            segment_supercover_cells(end, start, 0.2)
        )
    # Lattice-corner endpoints at 0.25 m so every tie is exact in floating point.
    corner_pairs = [
        ((0.0, 0.0, 0.0), (1.0, 1.0, 1.0)),
        ((0.0, 0.0, 0.0), (1.0, 0.5, 0.25)),
        ((-0.75, -0.5, 0.25), (0.5, 0.75, -0.25)),
        ((0.5, -1.0, 0.0), (-0.25, 0.75, 1.25)),
    ]
    for a, b in corner_pairs:
        assert segment_supercover_cells(a, b, 0.25) == (
            segment_supercover_cells(b, a, 0.25)
        )


def test_supercover_cell_count_linear_bound():
    def assert_linear_bound(start, end, resolution):
        cells = segment_supercover_cells(start, end, resolution)
        dx, dy, dz = _cell_index_deltas(start, end, resolution)
        assert len(cells) <= 8 * (dx + dy + dz + 1)
        return cells

    assert_linear_bound((0.05, 0.05, 0.05), (8.05, 0.05, 0.05), 0.2)
    diagonal = assert_linear_bound((0.0, 0.0, 0.0), (10.0, 10.0, 10.0), 0.25)
    assert len(diagonal) < 41 ** 3
    for start, end in _u3_segments():
        assert_linear_bound(start, end, 0.2)


def test_diagonal_corner_squeeze_through_thin_wall_blocked_part_v_n_class():
    wall = _doorway_wall_cells()
    for dy in (0.0, 1e-9, -1e-9):
        start = (1.0, 0.0 + dy, 2.25)
        end = (3.0, 2.0 + dy, 2.25)
        cells = segment_supercover_cells(start, end, _DOOR_RES)
        assert cells & wall, f"traversal missed the thin wall (dy={dy})"
        assert is_path_safe(
            start, end, _DOOR_RES, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
        ) is False, f"corner squeeze not blocked (dy={dy})"
    start = (1.5, 0.0, 2.25)
    end = (2.5, 2.0, 2.25)
    assert is_path_safe(
        start, end, _DOOR_RES, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False


def test_one_voxel_separator_plane_never_crossed_undetected_all_axes():
    res = 0.2
    rng = random.Random(20260709)
    k = 3
    for axis in range(3):
        for _ in range(20):
            lo_coord = rng.uniform(k * res - 4.0, k * res - 0.01)
            hi_coord = rng.uniform((k + 1) * res + 0.01, (k + 1) * res + 4.0)
            start = [rng.uniform(-4.0, 4.0) for _ in range(3)]
            end = [rng.uniform(-4.0, 4.0) for _ in range(3)]
            start[axis] = lo_coord
            end[axis] = hi_coord
            if rng.random() < 0.5:
                start, end = end, start
            start, end = tuple(start), tuple(end)
            slab = _separator_slab(axis, k, start, end, res)
            cells = segment_supercover_cells(start, end, res)
            assert any(c[axis] == k for c in cells), (
                f"axis {axis}: traversal skipped the separator column"
            )
            assert is_path_safe(
                start, end, res, slab, True, 0.0, STALE_GRID_TIMEOUT_SEC
            ) is False, f"axis {axis}: separator crossed undetected"


def test_part_v_n_run2_geometry_blocked_while_target_cell_free():
    slab = _part_v_n_slab()
    assert world_to_voxel_cell((-5.1, -2.30, 2.50), _RUN2_RES)[0] == -26
    assert world_to_voxel_cell(_RUN2_TARGET, _RUN2_RES) not in slab
    assert is_target_safe(
        _RUN2_TARGET, _RUN2_RES, slab, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert is_path_safe(
        _RUN2_START, _RUN2_TARGET, _RUN2_RES, slab,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False


def test_path_through_unimaged_space_passes():
    occupied = {(100, 100, 100), (-40, 5, 3), (7, -30, 55)}
    assert is_path_safe(
        (0.5, 0.5, 1.1), (18.3, -6.7, 2.9), 0.2, occupied,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True


def test_blocked_path_unblocks_on_grid_update():
    slab = _part_v_n_slab()
    assert is_path_safe(
        _RUN2_START, _RUN2_TARGET, _RUN2_RES, slab,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False
    assert is_path_safe(
        _RUN2_START, _RUN2_TARGET, _RUN2_RES, set(),
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True


def test_path_gating_parity_with_is_target_safe_cold_start_and_stale():
    start = (-1.05, 0.1, 0.5)
    target = (1.05, 0.1, 0.5)
    occupied = {(0, 0, 2), world_to_voxel_cell(target, 0.2)}
    assert is_path_safe(
        start, target, 0.2, occupied, False, 0.0, 5.0
    ) is True
    assert is_path_safe(
        start, target, 0.2, occupied, True, 5.0, 5.0
    ) is True
    assert is_path_safe(
        start, target, 0.2, occupied, True, 4.999, 5.0
    ) is False
    assert is_target_safe(target, 0.2, occupied, False, 0.0, 5.0) is True
    assert is_target_safe(target, 0.2, occupied, True, 5.0, 5.0) is True


def test_start_cell_exclusion_unwedges_and_is_exactly_one_cell():
    start = (0.5, 0.5, 0.5)
    target = (3.5, 0.5, 0.5)
    start_cell = world_to_voxel_cell(start, 0.2)
    assert is_path_safe(
        start, target, 0.2, {start_cell}, True, 0.0, 5.0
    ) is True
    next_cell = (start_cell[0] + 1, start_cell[1], start_cell[2])
    assert is_path_safe(
        start, target, 0.2, {next_cell}, True, 0.0, 5.0
    ) is False


def test_degenerate_same_cell_path_vacuous_and_composition_holds():
    point = (1.05, 1.05, 1.05)
    cell = world_to_voxel_cell(point, 0.2)
    occupied = {cell}
    assert segment_supercover_cells(point, point, 0.2) == {cell}
    assert is_path_safe(point, point, 0.2, occupied, True, 0.0, 5.0) is True
    assert is_target_safe(point, 0.2, occupied, True, 0.0, 5.0) is False
    start = (1.01, 1.05, 1.05)
    target = (1.15, 1.09, 1.11)
    assert world_to_voxel_cell(start, 0.2) == cell
    assert world_to_voxel_cell(target, 0.2) == cell
    assert is_path_safe(start, target, 0.2, occupied, True, 0.0, 5.0) is True
    assert is_target_safe(target, 0.2, occupied, True, 0.0, 5.0) is False


def test_occupied_target_cell_also_blocks_path():
    start = (0.5, 0.5, 0.5)
    target = (2.5, 1.3, 0.9)
    target_cell = world_to_voxel_cell(target, 0.2)
    assert target_cell != world_to_voxel_cell(start, 0.2)
    assert is_path_safe(
        start, target, 0.2, {target_cell}, True, 0.0, 5.0
    ) is False


def test_first_blocking_cell_negative_x_walk_beats_lexicographic_min():
    start = (2.25, 0.25, 0.25)
    target = (-1.75, 0.25, 0.25)
    occupied = {(1, 0, 0), (-3, 0, 0)}
    result = first_blocking_cell(start, target, 0.5, occupied)
    assert result == (1, 0, 0)
    path = segment_supercover_cells(start, target, 0.5)
    path.discard(world_to_voxel_cell(start, 0.5))
    assert min(path & occupied) == (-3, 0, 0)
    assert result != min(path & occupied)
    assert is_path_safe(
        start, target, 0.5, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False


def test_first_blocking_cell_direction_sensitive_on_reversal():
    a = (2.25, 0.25, 0.25)
    b = (-1.75, 0.25, 0.25)
    occupied = {(1, 0, 0), (-3, 0, 0)}
    forward = first_blocking_cell(a, b, 0.5, occupied)
    reverse = first_blocking_cell(b, a, 0.5, occupied)
    assert forward == (1, 0, 0)
    assert reverse == (-3, 0, 0)
    assert forward != reverse
    assert segment_supercover_cells(a, b, 0.5) == (
        segment_supercover_cells(b, a, 0.5)
    )


def test_first_blocking_cell_consistent_with_is_path_safe():
    res = 0.2
    rng = random.Random(20260722)
    blocked_count = 0
    clear_count = 0
    for start, end in _seeded_segments(seed=20260722, count=30):
        path = segment_supercover_cells(start, end, res)
        start_cell = world_to_voxel_cell(start, res)
        eligible = sorted(path - {start_cell})
        occupied = set()
        n_on_path = rng.randint(0, 3)
        if eligible and n_on_path:
            occupied |= set(
                rng.sample(eligible, min(n_on_path, len(eligible)))
            )
        for _ in range(rng.randint(0, 3)):
            cell = tuple(rng.randint(-90, 90) for _ in range(3))
            if cell not in path:
                occupied.add(cell)
        result = first_blocking_cell(start, end, res, occupied)
        safe = is_path_safe(
            start, end, res, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC
        )
        assert (result is None) == (safe is True)
        if result is None:
            clear_count += 1
        else:
            blocked_count += 1
            assert result in occupied
            assert (result in path and result != start_cell) or any(
                _chebyshev(result, c) == 1
                for c in _dilation_sponsors(start, end, res)
            )
    assert blocked_count >= 10
    assert clear_count >= 3


def test_first_blocking_cell_walk_order_minimal_vs_sampling_oracle():
    res = 0.2
    rng = random.Random(20260723)
    checked = 0
    for start, end in _seeded_segments(seed=20260723, count=20):
        first_index = {}
        for s in range(2000):
            cell = world_to_voxel_cell(_lerp(start, end, s / 1999.0), res)
            if cell not in first_index:
                first_index[cell] = s
        start_cell = world_to_voxel_cell(start, res)
        ordered = sorted(
            (idx, cell)
            for cell, idx in first_index.items()
            if cell != start_cell
        )
        if len(ordered) < 4:
            continue
        k = rng.randint(2, 4)
        chunk = len(ordered) // k
        occupied = {
            ordered[j * chunk + rng.randrange(chunk)][1] for j in range(k)
        }
        result = first_blocking_cell(start, end, res, occupied)
        assert result is not None
        assert result in occupied
        assert first_index[result] <= min(
            first_index[cell] for cell in occupied
        )
        checked += 1
    assert checked >= 15


def test_first_blocking_cell_start_cell_exclusion_parity():
    start = (0.25, 0.25, 0.25)
    target = (1.75, 0.25, 0.25)
    assert world_to_voxel_cell(start, 0.5) == (0, 0, 0)
    assert first_blocking_cell(start, target, 0.5, {(0, 0, 0)}) is None
    assert is_path_safe(
        start, target, 0.5, {(0, 0, 0)}, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert first_blocking_cell(
        start, target, 0.5, {(0, 0, 0), (1, 0, 0)}
    ) == (1, 0, 0)


def test_first_blocking_cell_corner_tie_deterministic():
    start = (0.25, 0.25, 0.25)
    target = (0.75, 0.75, 0.25)
    for occupied in ({(1, 0, 0), (0, 1, 0)}, {(0, 1, 0), (1, 0, 0)}):
        for _ in range(8):
            assert first_blocking_cell(
                start, target, 0.5, occupied
            ) == (0, 1, 0)


def test_first_blocking_cell_descent_names_upper_slab_first():
    start = (0.25, 0.25, 4.25)   # cell (0, 0, 8) at res 0.5
    target = (0.25, 0.25, 0.25)
    occupied = {(0, 0, 5), (0, 0, 2)}
    result = first_blocking_cell(start, target, 0.5, occupied)
    assert result == (0, 0, 5)
    assert min(occupied) == (0, 0, 2)
    assert result != min(occupied)


def test_should_log_accept_identical_is_silent():
    pos = (1.25, -3.5, -2.0)
    yaw = 0.75
    assert should_log_accept(pos, yaw, pos, yaw) is False
    assert should_log_accept(
        (1.25, -3.5, -2.0), 0.75, (1.25, -3.5, -2.0), 0.75
    ) is False


def test_should_log_accept_pos_only_and_yaw_only_fire():
    last_pos = (1.0, 2.0, -1.5)
    last_yaw = 0.3
    assert should_log_accept(
        (1.0, 2.1, -1.5), last_yaw, last_pos, last_yaw
    ) is True
    assert should_log_accept(last_pos, -0.3, last_pos, last_yaw) is True


def test_should_log_accept_exact_not_epsilon():
    last_pos = (1.0, 2.0, -1.5)
    last_yaw = 0.3
    bumped_pos = (math.nextafter(1.0, math.inf), 2.0, -1.5)
    assert bumped_pos != last_pos
    assert should_log_accept(bumped_pos, last_yaw, last_pos, last_yaw) is True
    bumped_yaw = math.nextafter(0.3, math.inf)
    assert bumped_yaw != last_yaw
    assert should_log_accept(last_pos, bumped_yaw, last_pos, last_yaw) is True


def _chebyshev(c1, c2):
    return max(
        abs(c1[0] - c2[0]), abs(c1[1] - c2[1]), abs(c1[2] - c2[2])
    )


_OFFSETS_26 = [
    (dx, dy, dz)
    for dx in (-1, 0, 1)
    for dy in (-1, 0, 1)
    for dz in (-1, 0, 1)
    if (dx, dy, dz) != (0, 0, 0)
]

# Not imported from safety, since testing the shell against its own table would be circular.
_OFFSETS_CHEB2 = [
    (dx, dy, dz)
    for dx in (-2, -1, 0, 1, 2)
    for dy in (-2, -1, 0, 1, 2)
    for dz in (-2, -1, 0, 1, 2)
    if (dx, dy, dz) != (0, 0, 0)
]


def _dilation_sponsors(start, end, res):
    """Cells that sponsor dilation: walk past K, or a target cell not the start's."""
    a = (start[0] / res, start[1] / res, start[2] / res)
    d = (end[0] / res - a[0], end[1] / res - a[1], end[2] / res - a[2])
    norm = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    start_cell = world_to_voxel_cell(start, res)
    target_cell = world_to_voxel_cell(end, res)
    anchored = target_cell if target_cell != start_cell else None
    return {
        c
        for c in segment_supercover_cells(start, end, res)
        if c == anchored
        or _entry_parameter(c, a, d) * norm > K_DILATION_EXEMPT_CELLS
    }


_RUN3_RES = 0.2
_RUN3_GAP = (-14, -6, 16)
_RUN3_START = (-1.90, -0.95, 3.05)
_RUN3_TARGET = (-3.24, -1.27, 3.41)


def _run3_wall_cells(include_gap_cell=False):
    return {
        (-14, iy, iz)
        for iy in range(-9, -3)
        for iz in range(14, 18)
        if include_gap_cell or (-14, iy, iz) != _RUN3_GAP
    }


# Wall patch at ix=10: world face at x = 2.0 m at 0.2 m resolution.
def _face_wall_cells():
    return {
        (10, iy, iz) for iy in range(-3, 4) for iz in range(-3, 4)
    }


def test_run3_gap_thread_accept_blocked_by_dilation():
    wall = _run3_wall_cells()
    assert world_to_voxel_cell(_RUN3_TARGET, _RUN3_RES) not in wall
    assert is_target_safe(
        _RUN3_TARGET, _RUN3_RES, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert segment_supercover_cells(
        _RUN3_START, _RUN3_TARGET, _RUN3_RES
    ).isdisjoint(wall)
    assert is_path_safe(
        _RUN3_START, _RUN3_TARGET, _RUN3_RES, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False


def test_dilation_shell_full_chebyshev2_and_no_wider():
    assert len(_OFFSETS_CHEB2) == 124
    res = 0.2
    start = (0.1, 0.1, 0.1)
    target = (1.9, 0.1, 0.1)
    probe = (7, 0, 0)         # entered at walk ~6.5 cells > K
    assert probe in _dilation_sponsors(start, target, res)
    for off in _OFFSETS_CHEB2:
        occupied = {(probe[0] + off[0], probe[1] + off[1], probe[2] + off[2])}
        assert is_path_safe(
            start, target, res, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC
        ) is False, f"shell offset {off} did not block"
    for cell in (
        (7, 3, 0), (7, -3, 0), (7, 0, 3), (7, 0, -3),
        (7, 3, 3), (7, -3, -3), (5, 3, 0), (9, -3, 0), (6, 3, -3),
    ):
        assert _chebyshev(cell, probe) == 3
        assert is_path_safe(
            start, target, res, {cell}, True, 0.0, STALE_GRID_TIMEOUT_SEC
        ) is True, f"Chebyshev-3 cell {cell} over-blocked"


def test_dilation_start_exemption_boundary_at_two_cells():
    res = 0.2
    start = (0.1, 0.1, 0.1)
    target = (1.9, 0.1, 0.1)
    sponsors = _dilation_sponsors(start, target, res)
    assert (2, 0, 0) not in sponsors
    assert (3, 0, 0) in sponsors
    assert _chebyshev((0, 1, 0), (3, 0, 0)) == 3
    assert is_path_safe(
        start, target, res, {(0, 1, 0)}, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert _chebyshev((1, 1, 0), (3, 0, 0)) == 2
    assert is_path_safe(
        start, target, res, {(1, 1, 0)}, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False


def test_escape_from_wall_adjacency_one_and_two_cells():
    res = 0.2
    wall = _face_wall_cells()
    one_cell = (1.9, 0.1, 0.1)
    two_cells = (1.7, 0.1, 0.1)
    assert world_to_voxel_cell(one_cell, res) == (9, 0, 0)
    assert world_to_voxel_cell(two_cells, res) == (8, 0, 0)
    passing = (
        (one_cell, (0.5, 0.1, 0.1)),
        (one_cell, (0.9, 0.7, 0.1)),
        (two_cells, (0.3, 0.1, 0.1)),
        (two_cells, (0.5, 1.3, 0.1)),
    )
    for start, target in passing:
        assert is_path_safe(
            start, target, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
        ) is True, f"escape {start} -> {target} deadlocked"
    # Pinned veto: the 45-degree escape grazes (8,2,0) past K, Chebyshev 2 from the wall.
    assert is_path_safe(
        one_cell, (0.7, 1.3, 0.1), res, wall, True, 0.0,
        STALE_GRID_TIMEOUT_SEC,
    ) is False, "the R=2 pinned veto (1-cell-off 45-degree escape) regressed"


def test_doorway_15_cells_passes_jamb_adjacent_blocks():
    res = 0.2
    # Wall plane ix=4 with a full-height doorway at iy 0..14 (world y 0 to 3.0 m).
    wall = {
        (4, iy, iz)
        for iy in range(-20, 21)
        for iz in range(0, 16)
        if not (0 <= iy <= 14)
    }
    passing = (
        ((0.1, 1.5, 1.1), (1.9, 1.5, 1.1)),
        ((0.1, 0.7, 0.9), (1.9, 2.3, 1.3)),
        ((0.1, 0.45, 1.1), (1.9, 0.45, 1.1)),
    )
    for start, target in passing:
        assert is_path_safe(
            start, target, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
        ) is True, f"doorway crossing {start} -> {target} over-blocked"
    start, target = (0.1, 0.3, 1.1), (1.9, 0.3, 1.1)
    assert segment_supercover_cells(start, target, res).isdisjoint(wall)
    assert is_path_safe(
        start, target, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False
    start, target = (0.1, 0.1, 1.1), (1.9, 0.1, 1.1)
    assert segment_supercover_cells(start, target, res).isdisjoint(wall)
    assert is_path_safe(
        start, target, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False


def test_dilation_strictly_monotone_never_unblocks():
    res = 0.2
    rng = random.Random(20260724)
    checked = 0
    for start, end in _seeded_segments(seed=20260724, count=25):
        path = segment_supercover_cells(start, end, res)
        start_cell = world_to_voxel_cell(start, res)
        eligible = sorted(path - {start_cell})
        if not eligible:
            continue
        occupied = set(
            rng.sample(eligible, min(rng.randint(1, 2), len(eligible)))
        )
        for _ in range(rng.randint(0, 2)):
            occupied.add(tuple(rng.randint(-90, 90) for _ in range(3)))
        old_core_cells = segment_supercover_cells(start, end, res)
        old_core_cells.discard(start_cell)
        assert not old_core_cells.isdisjoint(occupied)
        assert is_path_safe(
            start, end, res, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC
        ) is False
        checked += 1
    assert checked >= 20  # the sweep is not vacuous


def test_dilation_gating_parity_cold_start_and_stale():
    wall = _run3_wall_cells()
    args = (_RUN3_START, _RUN3_TARGET, _RUN3_RES, wall)
    assert is_path_safe(*args, False, 0.0, 5.0) is True
    assert is_path_safe(*args, True, 5.0, 5.0) is True
    assert is_path_safe(*args, True, 4.999, 5.0) is False
    assert is_path_safe(*args, True, 0.0, 5.0) is False


def test_short_segment_dilation_exempt_core_never():
    res = 0.2
    start = (0.1, 0.1, 0.1)
    target = (0.35, 0.1, 0.1)
    assert math.dist(start, target) / res < K_DILATION_EXEMPT_CELLS
    assert _dilation_sponsors(start, target, res) == {(1, 0, 0)}
    assert _chebyshev((-2, 1, 0), (1, 0, 0)) == 3
    assert is_path_safe(
        start, target, res, {(-2, 1, 0)}, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert is_path_safe(
        start, target, res, {(1, 1, 0)}, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False
    assert is_path_safe(
        start, target, res, {(1, 0, 0)}, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False


def test_dilation_asymmetry_target_end_blocks_start_end_exempt():
    res = 0.2
    wall = _face_wall_cells()
    far = (0.5, 0.1, 0.1)
    near = (1.9, 0.1, 0.1)
    assert is_target_safe(
        near, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert segment_supercover_cells(far, near, res).isdisjoint(wall)
    assert is_path_safe(
        far, near, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False
    assert is_path_safe(
        near, far, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True


# Only the first sponsor cell is kept: a veto on a subset holds on the full frame.
# Columns: tag, epoch, occupied count, start, target, sponsor cell, sponsor walk in cells.
_RUN5_CONTACT_CHAIN = (
    ("t+455.28", 1785750358.620, 22524,
     (-3.008, -6.352, 2.867), (-8.3, -9.7, 2.3), (-37, -42, 10), 22.53),
    ("t+460.10", 1785750363.436, 21237,
     (-3.332, -6.393, 2.886), (-2.95, -11.66, 1.46), (-14, -44, 9), 9.47),
    ("t+460.45", 1785750363.791, 21224,
     (-3.197, -6.347, 2.936), (-7.63, -10.28, 1.47), (-36, -46, 7), 23.43),
    ("t+478.47", 1785750381.812, 18468,
     (-6.21, -17.279, 2.445), (-12.97, -18.89, 3.27), (-55, -95, 13),
     24.35),
    ("t+479.68", 1785750383.022, 19056,
     (-8.186, -17.326, 2.41), (-12.06, -19.2, 3.45), (-52, -94, 12),
     10.32),
    ("t+491.48", 1785750394.817, 12374,
     (-14.423, -12.608, 2.275), (-15.36, -10.37, 2.73), (-73, -55, 10),
     6.66),
    ("t+494.39", 1785750397.729, 12914,
     (-13.176, -11.645, 1.189), (-15.62, -15.57, 2.7), (-81, -76, 11),
     24.12),
    ("t+498.71", 1785750402.046, 18168,
     (-14.903, -16.606, 1.897), (-15.86, -15.49, 3.42), (-79, -84, 9),
     3.29),
)


def test_run5_contact_chain_accepts_vetoed_at_r2():
    res = 0.2
    for tag, _epoch, _n_occ, start, target, occ_cell, _walk_rec in (
        _RUN5_CONTACT_CHAIN
    ):
        occupied = {occ_cell}
        assert is_path_safe(
            start, target, res, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC
        ) is False, f"{tag}: contact-chain accept survived R=2"
        assert is_target_safe(
            target, res, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC
        ) is True, f"{tag}: target cell unexpectedly occupied"
        assert segment_supercover_cells(start, target, res).isdisjoint(
            occupied
        ), f"{tag}: fixture pierced, not a dilation-only veto"
        sponsors = _dilation_sponsors(start, target, res)
        dmin = min(_chebyshev(c, occ_cell) for c in sponsors)
        assert dmin == 2, f"{tag}: min non-exempt Chebyshev {dmin} != 2"
        a = tuple(s / res for s in start)
        d = tuple(target[i] / res - a[i] for i in range(3))
        norm = math.sqrt(sum(x * x for x in d))
        walk_at_two = min(
            _entry_parameter(c, a, d) * norm
            for c in sponsors
            if _chebyshev(c, occ_cell) == 2
        )
        assert walk_at_two > K_DILATION_EXEMPT_CELLS, (
            f"{tag}: Chebyshev-2 witness sponsor inside the K exemption"
        )


# Recorded safe accepts. kind "crop": every occupied cell within Chebyshev 5 of the path;
# kind "witness": nothing lies that close, so the nearest occupied cells are embedded.
_RUN5_GREEN_FIXTURES = (
    dict(
        tag="t+369.12",
        start=(-0.092, -0.407, -0.125),
        target=(-0.14, -0.38, 2.0),
        kind="crop",
        occupied=(
            (2, -5, -3), (2, -4, -3), (2, -3, -3), (2, -2, -3),
            (2, -1, -3), (2, 0, -4), (2, 0, -3), (3, -6, -3),
            (3, -5, -3), (3, -4, -3), (3, -3, -3), (3, -2, -3),
            (3, -1, -3), (3, 0, -3), (3, 1, -4), (4, -6, -3),
            (4, -5, -3), (4, -4, -3), (4, -3, -3), (4, -2, -3),
            (4, -1, -3), (4, 0, -3),
        ),
    ),
    dict(
        tag="t+398.04",
        start=(-2.071, 3.454, 3.239),
        target=(-6.85, -0.93, 2.55),
        kind="crop",
        occupied=(
            (-29, 10, 9), (-29, 10, 10), (-29, 10, 11), (-29, 10, 12),
            (-29, 10, 13), (-29, 10, 14), (-29, 10, 15), (-29, 10, 16),
            (-29, 10, 17), (-29, 10, 18), (-29, 10, 19), (-28, 10, 9),
            (-28, 10, 10), (-28, 10, 11), (-28, 10, 12), (-28, 10, 13),
            (-28, 10, 14), (-28, 10, 15), (-28, 10, 16), (-28, 10, 17),
            (-28, 10, 18), (-28, 11, 9), (-28, 11, 10), (-28, 11, 11),
            (-28, 11, 12), (-28, 11, 13), (-28, 11, 14), (-28, 11, 15),
            (-28, 11, 16), (-28, 11, 17), (-28, 11, 18), (-28, 11, 19),
            (-27, 11, 13), (-27, 11, 14), (-27, 11, 16), (-27, 11, 17),
            (-27, 11, 19), (-27, 12, 9), (-27, 12, 10), (-27, 12, 11),
            (-27, 12, 12), (-27, 12, 13), (-27, 12, 14), (-27, 12, 15),
            (-27, 12, 16), (-27, 12, 17), (-27, 12, 18), (-27, 12, 19),
            (-14, 4, 9), (-14, 4, 10), (-14, 4, 11), (-14, 4, 12),
            (-14, 4, 13), (-14, 4, 14), (-14, 4, 15), (-14, 4, 16),
            (-14, 4, 17), (-14, 4, 18), (-14, 4, 19), (-14, 4, 20),
            (-14, 5, 9), (-14, 5, 10), (-14, 5, 11), (-14, 5, 12),
            (-14, 5, 13), (-14, 5, 14), (-14, 5, 15), (-14, 5, 16),
            (-14, 5, 17), (-14, 5, 18), (-14, 5, 19), (-14, 5, 20),
            (-14, 6, 9), (-14, 6, 10), (-14, 6, 11), (-14, 6, 12),
            (-14, 6, 13), (-14, 6, 14), (-14, 6, 15), (-14, 6, 16),
            (-14, 6, 17), (-14, 6, 18), (-14, 6, 19), (-14, 6, 20),
            (-14, 7, 10), (-14, 7, 11), (-14, 7, 12), (-14, 7, 13),
            (-14, 7, 14), (-14, 7, 15), (-14, 7, 16), (-14, 7, 17),
            (-14, 7, 18), (-14, 7, 19), (-14, 7, 20),
        ),
    ),
    dict(
        tag="t+399.99",
        start=(-3.765, 1.095, 2.863),
        target=(-4.7, -5.64, 2.19),
        kind="crop",
        occupied=(
            (-15, 7, 13), (-15, 7, 14), (-15, 7, 15), (-15, 7, 16),
            (-15, 7, 17), (-15, 7, 18), (-15, 7, 19), (-15, 8, 19),
            (-14, -1, 9), (-14, -1, 10), (-14, -1, 11), (-14, -1, 12),
            (-14, -1, 13), (-14, -1, 14), (-14, -1, 15), (-14, -1, 16),
            (-14, -1, 17), (-14, -1, 18), (-14, -1, 19), (-14, 0, 9),
            (-14, 0, 10), (-14, 0, 11), (-14, 0, 12), (-14, 0, 13),
            (-14, 0, 14), (-14, 0, 15), (-14, 0, 16), (-14, 0, 17),
            (-14, 0, 18), (-14, 0, 19), (-14, 1, 9), (-14, 1, 10),
            (-14, 1, 11), (-14, 1, 12), (-14, 1, 13), (-14, 1, 14),
            (-14, 1, 15), (-14, 1, 16), (-14, 1, 17), (-14, 1, 18),
            (-14, 1, 19), (-14, 2, 9), (-14, 2, 10), (-14, 2, 11),
            (-14, 2, 12), (-14, 2, 13), (-14, 2, 14), (-14, 2, 15),
            (-14, 2, 16), (-14, 2, 17), (-14, 2, 18), (-14, 2, 19),
            (-14, 3, 9), (-14, 3, 10), (-14, 3, 11), (-14, 3, 12),
            (-14, 3, 13), (-14, 3, 14), (-14, 3, 15), (-14, 3, 16),
            (-14, 3, 17), (-14, 3, 18), (-14, 3, 19), (-14, 4, 9),
            (-14, 4, 10), (-14, 4, 11), (-14, 4, 12), (-14, 4, 13),
            (-14, 4, 14), (-14, 4, 15), (-14, 4, 16), (-14, 4, 17),
            (-14, 4, 18), (-14, 4, 19), (-14, 5, 9), (-14, 5, 10),
            (-14, 5, 11), (-14, 5, 12), (-14, 5, 13), (-14, 5, 14),
            (-14, 5, 15), (-14, 5, 16), (-14, 5, 17), (-14, 5, 18),
            (-14, 5, 19), (-14, 6, 9), (-14, 6, 10), (-14, 6, 11),
            (-14, 6, 12), (-14, 6, 14), (-14, 6, 15), (-14, 6, 16),
            (-14, 6, 17), (-14, 6, 18), (-14, 6, 19), (-14, 7, 11),
            (-14, 7, 12), (-14, 7, 13), (-14, 7, 14), (-14, 7, 15),
            (-14, 7, 16), (-14, 7, 17), (-14, 7, 18), (-14, 7, 19),
            (-14, 8, 19),
        ),
    ),
    dict(
        tag="t+400.39",
        start=(-4.369, 0.665, 2.869),
        target=(-4.57, -5.05, 3.2),
        kind="witness",
        occupied=(
            (-29, 9, 7), (-29, 9, 9), (-29, 9, 10), (-29, 9, 11),
            (-29, 9, 12), (-29, 9, 13), (-29, 9, 14), (-29, 9, 15),
            (-29, 9, 16), (-29, 9, 17), (-29, 10, 7), (-29, 10, 8),
            (-29, 10, 9), (-29, 10, 10), (-29, 10, 11), (-29, 10, 12),
            (-29, 10, 13), (-29, 10, 14), (-29, 10, 15), (-29, 10, 16),
            (-29, 10, 17), (-29, 10, 18), (-29, 10, 19), (-28, 10, 7),
            (-28, 10, 9), (-28, 10, 10), (-28, 10, 11), (-28, 10, 12),
            (-28, 10, 13), (-28, 10, 14), (-28, 10, 15), (-28, 10, 16),
            (-15, 7, 13), (-15, 7, 14), (-15, 7, 15), (-15, 7, 16),
            (-15, 7, 17), (-15, 7, 18), (-15, 7, 19), (-15, 8, 19),
        ),
    ),
    dict(
        tag="t+400.75",
        start=(-4.803, 0.334, 2.838),
        target=(-4.32, -4.19, 2.48),
        kind="witness",
        occupied=(
            (-30, 9, 6), (-30, 9, 7), (-30, 9, 8), (-30, 9, 9),
            (-30, 9, 10), (-30, 9, 11), (-30, 9, 12), (-30, 9, 13),
            (-30, 9, 14), (-30, 9, 15), (-30, 9, 16), (-30, 9, 17),
            (-30, 9, 18), (-30, 9, 19), (-29, 9, 6), (-29, 9, 7),
            (-29, 9, 9), (-29, 9, 10), (-29, 9, 11), (-29, 9, 12),
            (-29, 9, 13), (-29, 9, 14), (-29, 9, 15), (-29, 9, 16),
            (-29, 9, 17), (-14, -15, 17), (-14, -15, 18), (-14, -14, 6),
            (-14, -14, 7), (-14, -14, 8), (-14, -14, 9), (-14, -14, 10),
            (-14, -14, 11), (-14, -14, 12), (-14, -14, 13),
            (-14, -14, 14), (-14, -14, 15), (-14, -14, 16),
            (-14, -14, 17), (-14, -14, 18), (-14, -13, 6), (-14, -13, 7),
            (-14, -13, 8), (-14, -13, 9), (-14, -13, 10), (-14, -13, 11),
            (-14, -13, 12), (-14, -13, 13), (-14, -13, 14),
            (-14, -13, 15), (-14, -13, 16), (-14, -13, 17), (-14, -12, 4),
            (-14, -12, 5), (-14, -12, 6), (-14, -12, 7), (-14, -12, 8),
            (-14, -12, 9), (-14, -12, 10), (-14, -12, 11), (-14, -12, 12),
            (-14, -12, 13), (-14, -12, 14), (-14, -12, 15),
            (-14, -12, 16), (-14, -12, 17), (-14, -12, 18),
            (-14, -12, 19), (-14, -11, 4), (-14, -11, 5), (-14, -11, 6),
            (-14, -11, 7), (-14, -11, 8), (-14, -11, 9), (-14, -11, 10),
            (-14, -11, 11), (-14, -11, 12), (-14, -11, 13),
            (-14, -11, 14), (-14, -11, 15), (-14, -11, 16),
            (-14, -11, 17), (-14, -11, 18), (-14, -11, 19), (-14, -10, 4),
            (-14, -10, 5), (-14, -10, 6), (-14, -10, 7), (-14, -10, 8),
            (-14, -10, 9), (-14, -10, 10), (-14, -10, 11), (-14, -10, 12),
            (-14, -10, 13), (-14, -10, 14), (-14, -10, 15),
            (-14, -10, 16), (-14, -10, 17), (-14, -10, 18),
            (-14, -10, 19), (-14, -10, 20),
        ),
    ),
)


def test_run5_doorway_and_liftoff_accepts_stay_accepted_at_r2():
    res = 0.2
    for fx in _RUN5_GREEN_FIXTURES:
        tag = fx["tag"]
        occupied = set(fx["occupied"])
        assert occupied, f"{tag}: embedded occupancy is empty (vacuous)"
        assert is_path_safe(
            fx["start"], fx["target"], res, occupied,
            True, 0.0, STALE_GRID_TIMEOUT_SEC,
        ) is True, f"{tag}: recorded green accept over-blocked at R=2"
        assert segment_supercover_cells(
            fx["start"], fx["target"], res
        ).isdisjoint(occupied), f"{tag}: fixture unexpectedly pierced"
        sponsors = _dilation_sponsors(fx["start"], fx["target"], res)
        assert sponsors, f"{tag}: no non-exempt cells -- oracle vacuous"
        margin = min(
            min(_chebyshev(c, o) for o in occupied) for c in sponsors
        )
        if fx["kind"] == "crop":
            assert margin >= R_DILATION_CELLS + 2, (
                f"{tag}: margin {margin} < R+2"
            )
        else:
            assert margin > 5, (
                f"{tag}: witness margin {margin} not strictly > 5"
            )


def test_ground_start_climb_clears_r2_dilation():
    res = 0.2
    z0 = 2
    start = (0.1, 0.1, 0.5)
    target = (0.1, 0.1, 2.5)
    slab = {
        (ix, iy, iz)
        for ix in range(-4, 5)
        for iy in range(-4, 5)
        for iz in range(0, z0)
    }
    assert world_to_voxel_cell(start, res) == (0, 0, z0)
    assert world_to_voxel_cell(start, res) not in slab
    assert is_path_safe(
        start, target, res, slab, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    sponsors = _dilation_sponsors(start, target, res)
    traversed = segment_supercover_cells(start, target, res)
    assert sponsors
    for c in sponsors:
        assert c[2] - (z0 - 1) >= 3, f"non-exempt cell {c} hugs the slab"
    for c in traversed:
        if min(_chebyshev(c, s) for s in slab) <= 2:
            assert c not in sponsors, f"cell {c} near slab yet non-exempt"
    # Control: a slab raised beside the column must block.
    beside = {
        (ix, iy, z0 + 1)
        for ix in range(-4, 5)
        for iy in range(-4, 5)
        if (ix, iy) != (0, 0)
    }
    assert traversed.isdisjoint(beside)  # nothing pierced -- dilation only
    assert is_path_safe(
        start, target, res, beside, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False


_START_HUG_WALL = frozenset(
    (ix, iy, iz)
    for ix in (-14, -13)
    for iy in range(-37, -27)
    for iz in range(10, 18)
)
_START_HUG_POSE = (-3.008, -6.352, 2.867)
_START_HUG_TARGET = (-2.95, -6.35, 2.87)


def test_start_hug_wall_pinned_target_anchor_vetoes():
    res = 0.2
    wall = set(_START_HUG_WALL)
    start_cell = world_to_voxel_cell(_START_HUG_POSE, res)
    target_cell = world_to_voxel_cell(_START_HUG_TARGET, res)
    assert start_cell == (-16, -32, 14)
    assert target_cell == (-15, -32, 14)
    assert min(_chebyshev(target_cell, w) for w in wall) == 1
    assert is_target_safe(
        _START_HUG_TARGET, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    traversed = segment_supercover_cells(
        _START_HUG_POSE, _START_HUG_TARGET, res
    )
    assert traversed.isdisjoint(wall)
    a = tuple(s / res for s in _START_HUG_POSE)
    d = tuple(
        _START_HUG_TARGET[i] / res - a[i] for i in range(3)
    )
    norm = math.sqrt(sum(x * x for x in d))
    for c in traversed:
        assert (
            _entry_parameter(c, a, d) * norm <= K_DILATION_EXEMPT_CELLS
        ), f"cell {c} past K -- fixture would not be radius-immune"
    assert is_path_safe(
        _START_HUG_POSE, _START_HUG_TARGET, res, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False
    named = first_blocking_cell(
        _START_HUG_POSE, _START_HUG_TARGET, res, wall
    )
    assert named is not None
    assert named in wall


def test_self_target_fixed_point_survives_target_anchor():
    res = 0.2
    wall = set(_START_HUG_WALL)
    pose = _START_HUG_POSE
    assert world_to_voxel_cell(pose, res) not in wall
    assert is_path_safe(
        pose, pose, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert is_held_target_valid(
        pose, pose, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    hover = (0.0, 0.0, 0.0)
    verdict_one, held_one = _revet_step(pose, pose, hover, wall)
    assert verdict_one is True and held_one == pose
    verdict_two, held_two = _revet_step(held_one, pose, hover, wall)
    assert verdict_two is True and held_two == held_one
    hop = (-3.01, -6.36, 2.86)
    assert world_to_voxel_cell(hop, res) == world_to_voxel_cell(pose, res)
    assert is_path_safe(
        pose, hop, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True


def test_target_anchor_strictly_narrows_seeded():
    res = 0.2

    def old_semantics_path_safe(start, end, occupied):
        cells = segment_supercover_cells(start, end, res)
        trav = frozenset(cells)
        core = set(cells)
        core.discard(world_to_voxel_cell(start, res))
        if core & occupied:
            return False
        a = (start[0] / res, start[1] / res, start[2] / res)
        d = (
            end[0] / res - a[0],
            end[1] / res - a[1],
            end[2] / res - a[2],
        )
        norm = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        for c in trav:
            if _entry_parameter(c, a, d) * norm <= K_DILATION_EXEMPT_CELLS:
                continue
            for off in _OFFSETS_CHEB2:
                if (c[0] + off[0], c[1] + off[1], c[2] + off[2]) in occupied:
                    return False
        return True

    rng = random.Random(20260803)
    tuples = []
    for start, end in _seeded_segments(seed=20260803, count=15):
        path = sorted(segment_supercover_cells(start, end, res))
        occupied = set()
        for _ in range(rng.randint(0, 3)):
            c = rng.choice(path)
            off = rng.choice([(0, 0, 0)] + _OFFSETS_26)
            occupied.add((c[0] + off[0], c[1] + off[1], c[2] + off[2]))
        tuples.append((start, end, occupied))
    # Baits: a 0.25 m hop (1.25 cells, under K) with an occupied cell beside the target cell.
    for _ in range(10):
        sx = tuple(rng.uniform(-10.0, 10.0) for _ in range(3))
        axis = rng.randrange(3)
        tx = list(sx)
        tx[axis] += 0.25
        tx = tuple(tx)
        tc = world_to_voxel_cell(tx, res)
        path = segment_supercover_cells(sx, tx, res)
        bait = None
        for off in _OFFSETS_26:
            n = (tc[0] + off[0], tc[1] + off[1], tc[2] + off[2])
            if n not in path:
                bait = n
                break
        assert bait is not None
        tuples.append((sx, tx, {bait}))

    s2_fired = 0
    both_true = 0
    for start, end, occupied in tuples:
        module = is_path_safe(
            start, end, res, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC
        )
        oracle = old_semantics_path_safe(start, end, occupied)
        if module:
            assert oracle is True
        if oracle and not module:
            s2_fired += 1
        if oracle and module:
            both_true += 1
    assert s2_fired >= 1
    assert both_true >= 5


def test_first_blocking_cell_dilation_names_occupied_neighbor():
    wall = _doorway_wall_cells()
    start = (0.25, 1.25, 2.25)
    target = (4.25, 1.25, 2.25)
    path = segment_supercover_cells(start, target, _DOOR_RES)
    assert path.isdisjoint(wall)  # dilation-only geometry
    assert is_path_safe(
        start, target, _DOOR_RES, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False
    result = first_blocking_cell(start, target, _DOOR_RES, wall)
    assert result is not None
    assert result in wall
    assert result not in path
    assert result != _DOOR_HOLE
    assert _chebyshev(result, _DOOR_HOLE) <= R_DILATION_CELLS
    assert result == (4, 0, 2)


def test_first_blocking_cell_consistency_under_dilation():
    res = 0.2
    rng = random.Random(20260725)
    core_blocked = 0
    dilation_only = 0
    clear = 0
    for start, end in _seeded_segments(seed=20260725, count=30):
        path = segment_supercover_cells(start, end, res)
        start_cell = world_to_voxel_cell(start, res)
        eligible = sorted(path - {start_cell})
        occupied = set()
        roll = rng.random()
        if roll < 0.45 and eligible:
            for _ in range(rng.randint(1, 3)):
                c = rng.choice(eligible)
                off = rng.choice(_OFFSETS_26)
                n = (c[0] + off[0], c[1] + off[1], c[2] + off[2])
                if n not in path:
                    occupied.add(n)
        elif roll < 0.75 and eligible:
            occupied |= set(
                rng.sample(eligible, min(rng.randint(1, 2), len(eligible)))
            )
        for _ in range(rng.randint(0, 2)):
            # Far noise: outside any reachable shell (cells <= ~113).
            occupied.add(tuple(rng.randint(120, 200) for _ in range(3)))
        result = first_blocking_cell(start, end, res, occupied)
        safe = is_path_safe(
            start, end, res, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC
        )
        assert (result is None) == (safe is True)
        if result is None:
            clear += 1
            continue
        assert result in occupied
        pierced = (path - {start_cell}) & occupied
        if pierced:
            core_blocked += 1
            assert result in pierced
        else:
            dilation_only += 1
            assert any(
                _chebyshev(result, c) <= R_DILATION_CELLS
                for c in _dilation_sponsors(start, end, res)
            )
    assert core_blocked >= 5
    assert dilation_only >= 5
    assert clear >= 5


def test_first_blocking_cell_core_pierce_precedence():
    res = 0.2
    start = (0.1, 0.1, 0.1)
    target = (1.9, 0.1, 0.1)
    occupied = {(4, 1, 0), (7, 0, 0)}
    path = segment_supercover_cells(start, target, res)
    assert (4, 1, 0) not in path
    assert (3, 0, 0) in _dilation_sponsors(start, target, res)
    assert (7, 0, 0) in path
    assert is_path_safe(
        start, target, res, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False
    assert first_blocking_cell(start, target, res, occupied) == (7, 0, 0)


def test_held_target_revet_is_full_check_both_halves():
    res = 0.2
    # Held cell occupied, start in the same cell: only the target half fires.
    start_a = (1.01, 1.05, 1.05)
    held_a = (1.15, 1.09, 1.11)
    assert world_to_voxel_cell(start_a, res) == world_to_voxel_cell(
        held_a, res
    )
    occ_a = {(5, 5, 5)}
    assert is_path_safe(
        start_a, held_a, res, occ_a, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert is_held_target_valid(
        held_a, start_a, res, occ_a, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False
    # Wall between, held cell free: only the path half fires.
    start_b = (0.1, 0.1, 0.1)
    held_b = (1.9, 0.1, 0.1)
    occ_b = {(5, 0, 0)}
    assert is_target_safe(
        held_b, res, occ_b, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert is_held_target_valid(
        held_b, start_b, res, occ_b, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False
    assert is_held_target_valid(
        held_b, start_b, res, {(50, 50, 50)},
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True


def test_held_target_run3_sequence_registration_returns_invalidates():
    snapshot_a = set()
    assert is_held_target_valid(
        _RUN3_TARGET, _RUN3_START, _RUN3_RES, snapshot_a,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True
    snapshot_b = _run3_wall_cells(include_gap_cell=True)
    assert is_target_safe(
        _RUN3_TARGET, _RUN3_RES, snapshot_b,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True
    assert is_held_target_valid(
        _RUN3_TARGET, _RUN3_START, _RUN3_RES, snapshot_b,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False


def test_held_target_fail_open_parity():
    res = 0.2
    start = (0.1, 0.1, 0.1)
    held = (1.9, 0.1, 0.1)
    occ = {(5, 0, 0), world_to_voxel_cell(held, res)}
    assert is_held_target_valid(
        held, start, res, occ, False, 0.0, 5.0
    ) is True
    assert is_held_target_valid(
        held, start, res, occ, True, 5.0, 5.0
    ) is True
    assert is_held_target_valid(
        held, start, res, occ, True, 4.999, 5.0
    ) is False


def test_held_target_degenerate_self_target_stable():
    res = 0.2
    pose = (1.05, 1.05, 1.05)  # cell (5, 5, 5), strictly interior
    assert is_held_target_valid(
        pose, pose, res, set(), True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert is_held_target_valid(
        pose, pose, res, {(9, 9, 9)}, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    # Own cell occupied: the path check skips the start cell, so only the target check fires.
    assert is_path_safe(
        pose, pose, res, {(5, 5, 5)}, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert is_held_target_valid(
        pose, pose, res, {(5, 5, 5)}, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is False


def test_held_target_delegation_identity():
    res = 0.2
    rng = random.Random(20260726)
    valid_count = 0
    invalid_count = 0
    for start, held in _seeded_segments(seed=20260726, count=25):
        path = sorted(segment_supercover_cells(start, held, res))
        occupied = set()
        for _ in range(rng.randint(0, 3)):
            c = rng.choice(path)
            off = rng.choice([(0, 0, 0)] + _OFFSETS_26)
            occupied.add((c[0] + off[0], c[1] + off[1], c[2] + off[2]))
        have_grid = rng.random() < 0.8
        grid_age = rng.choice((0.0, 2.5, 5.0, 7.0))
        expected = is_target_safe(
            held, res, occupied, have_grid, grid_age, 5.0
        ) and is_path_safe(
            start, held, res, occupied, have_grid, grid_age, 5.0
        )
        got = is_held_target_valid(
            held, start, res, occupied, have_grid, grid_age, 5.0
        )
        assert got is expected
        if got:
            valid_count += 1
        else:
            invalid_count += 1
    assert valid_count >= 5
    assert invalid_count >= 5


# Cylinder obstacle sampled on its surface only, since a LiDAR never sees the interior.
_OB3_RES = 0.2
_OB3_AXIS_XY = (-7.40, 3.16)
_OB3_RADIUS = 0.40
_OB3_POSE = (-7.13, 1.91, 2.32)
_OB3_HELD = (-12.96, 4.77, 2.26)
_OB3_A_MAX = 2.0
_OB3_STANDOFF_M = 0.88
# Synthetic held target moved south so the parent guard accepts its path.
_OB3_HELD_DISPLACED = (-12.96, 3.2, 2.26)


def _obstacle_3_cells(samples_per_slice=720):
    cells = set()
    for iz in range(0, 18):
        z = (iz + 0.5) * _OB3_RES
        for k in range(samples_per_slice):
            theta = 2.0 * math.pi * k / samples_per_slice
            cells.add(
                world_to_voxel_cell(
                    (
                        _OB3_AXIS_XY[0] + _OB3_RADIUS * math.cos(theta),
                        _OB3_AXIS_XY[1] + _OB3_RADIUS * math.sin(theta),
                        z,
                    ),
                    _OB3_RES,
                )
            )
    return cells


def _unit(vec):
    n = math.sqrt(vec[0] ** 2 + vec[1] ** 2 + vec[2] ** 2)
    return (vec[0] / n, vec[1] / n, vec[2] / n)


def _hazard_bearing_unit():
    return _unit(
        (
            _OB3_AXIS_XY[0] - _OB3_POSE[0],
            _OB3_AXIS_XY[1] - _OB3_POSE[1],
            0.0,
        )
    )


def _held_bearing_unit():
    return _unit(
        tuple(_OB3_HELD_DISPLACED[i] - _OB3_POSE[i] for i in range(3))
    )


def _scaled(unit_vec, speed):
    return tuple(component * speed for component in unit_vec)


def _probe_formula(speed, a_max):
    return min(
        BRAKE_PROBE_CAP_M,
        speed * speed / (2.0 * a_max)
        + speed * BRAKE_T_REACT_S
        + BRAKE_STANDOFF_M,
    )


def _uncapped_speed_ceiling(a_max):
    qa = 1.0 / (2.0 * a_max)
    qb = BRAKE_T_REACT_S
    qc = BRAKE_STANDOFF_M - BRAKE_PROBE_CAP_M
    return (-qb + math.sqrt(qb * qb - 4.0 * qa * qc)) / (2.0 * qa)


def _slab_ahead_of(start, gap_m, res=0.2):
    ix = int(round((start[0] + gap_m) / res))
    cs = world_to_voxel_cell(start, res)
    return {
        (ix, iy, iz)
        for iy in range(cs[1] - 4, cs[1] + 5)
        for iz in range(cs[2] - 4, cs[2] + 5)
    }


def test_run4_carry_through_parent_accepts_probe_blocks():
    occ = _obstacle_3_cells()
    axis_dist = math.hypot(
        _OB3_POSE[0] - _OB3_AXIS_XY[0], _OB3_POSE[1] - _OB3_AXIS_XY[1]
    )
    assert abs((axis_dist - _OB3_RADIUS) - _OB3_STANDOFF_M) < 0.01
    pose_iz = world_to_voxel_cell(_OB3_POSE, _OB3_RES)[2]
    nearest_cell_dist = min(
        math.hypot(
            (c[0] + 0.5) * _OB3_RES - _OB3_POSE[0],
            (c[1] + 0.5) * _OB3_RES - _OB3_POSE[1],
        )
        for c in occ
        if c[2] == pose_iz
    )
    assert abs(nearest_cell_dist - _OB3_STANDOFF_M) <= 0.5 * _OB3_RES

    assert is_path_safe(
        _OB3_POSE, _OB3_HELD, _OB3_RES, occ,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False
    assert segment_supercover_cells(
        _OB3_POSE, _OB3_HELD, _OB3_RES
    ).isdisjoint(occ)

    assert min(
        min(_chebyshev(c, o) for o in occ)
        for c in _dilation_sponsors(_OB3_POSE, _OB3_HELD_DISPLACED, _OB3_RES)
    ) >= 3
    assert is_target_safe(
        _OB3_HELD_DISPLACED, _OB3_RES, occ, True, 0.0,
        STALE_GRID_TIMEOUT_SEC,
    ) is True
    assert is_path_safe(
        _OB3_POSE, _OB3_HELD_DISPLACED, _OB3_RES, occ,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True
    assert is_held_target_valid(
        _OB3_HELD_DISPLACED, _OB3_POSE, _OB3_RES, occ,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True

    velocity = _scaled(_hazard_bearing_unit(), 0.55)
    end = braking_probe_end(_OB3_POSE, velocity, _OB3_A_MAX)
    assert end is not None
    length = math.dist(_OB3_POSE, end)
    assert abs(length - _probe_formula(0.55, _OB3_A_MAX)) < 1e-12
    assert is_braking_path_safe(
        _OB3_POSE, velocity, _OB3_A_MAX, _OB3_RES, occ,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False
    assert segment_supercover_cells(
        _OB3_POSE, end, _OB3_RES
    ).isdisjoint(occ)
    assert _dilation_sponsors(_OB3_POSE, end, _OB3_RES)
    named = first_blocking_cell(_OB3_POSE, end, _OB3_RES, occ)
    assert named is not None and named in occ

    drift = _hazard_bearing_unit()
    held_bearing = _held_bearing_unit()
    assert drift[1] > abs(drift[0])
    assert held_bearing[0] < 0.0
    assert abs(held_bearing[0]) > held_bearing[1]
    for i in range(3):
        assert abs((end[i] - _OB3_POSE[i]) - drift[i] * length) < 1e-12
    held_direction_end = tuple(
        _OB3_POSE[i] + held_bearing[i] * length for i in range(3)
    )
    assert is_path_safe(
        _OB3_POSE, held_direction_end, _OB3_RES, occ,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True


def test_run4_geometry_at_restored_speed_probe_blocks_with_margin():
    occ = _obstacle_3_cells()
    assert is_target_safe(
        _OB3_HELD_DISPLACED, _OB3_RES, occ, True, 0.0,
        STALE_GRID_TIMEOUT_SEC,
    ) is True
    assert is_path_safe(
        _OB3_POSE, _OB3_HELD_DISPLACED, _OB3_RES, occ,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True
    assert is_held_target_valid(
        _OB3_HELD_DISPLACED, _OB3_POSE, _OB3_RES, occ,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True

    speed = 2.0
    velocity = _scaled(_hazard_bearing_unit(), speed)
    end = braking_probe_end(_OB3_POSE, velocity, _OB3_A_MAX)
    length = math.dist(_OB3_POSE, end)
    assert abs(length - 1.95) < 1e-12
    assert length < BRAKE_PROBE_CAP_M
    assert is_braking_path_safe(
        _OB3_POSE, velocity, _OB3_A_MAX, _OB3_RES, occ,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False
    braking_plus_standoff = (
        speed * speed / (2.0 * _OB3_A_MAX) + BRAKE_STANDOFF_M
    )
    assert abs(braking_plus_standoff - 1.35) < 1e-12
    assert length >= braking_plus_standoff
    assert abs(
        (length - braking_plus_standoff) - BRAKE_T_REACT_S * speed
    ) < 1e-12
    assert speed * speed / (2.0 * _OB3_A_MAX) > _OB3_STANDOFF_M


def test_probe_length_bounds_braking_plus_standoff_below_cap():
    origin = (0.0, 0.0, 0.0)
    for a_max in (1.0, 2.0, 4.0):
        ceiling = _uncapped_speed_ceiling(a_max)
        assert abs(_probe_formula(ceiling, a_max) - BRAKE_PROBE_CAP_M) < 1e-9
        uncapped = [
            BRAKE_V_FLOOR_M_S,
            0.25,
            0.55,
            0.9 * ceiling,
            0.99 * ceiling,
        ]
        previous = None
        for speed in uncapped:
            end = braking_probe_end(origin, (speed, 0.0, 0.0), a_max)
            length = math.dist(origin, end)
            assert abs(length - _probe_formula(speed, a_max)) < 1e-12
            assert length < BRAKE_PROBE_CAP_M
            assert length > speed * speed / (2.0 * a_max) + BRAKE_STANDOFF_M
            if previous is not None:
                assert length >= previous
            previous = length
        for over in (ceiling + 0.05, ceiling + 1.0, ceiling + 10.0):
            end = braking_probe_end(origin, (over, 0.0, 0.0), a_max)
            length = math.dist(origin, end)
            assert abs(length - BRAKE_PROBE_CAP_M) < 1e-12
            assert length >= previous
            previous = length


def test_probe_end_momentum_direction_and_exact_length():
    start = (1.3, -2.7, 0.9)
    a_max = 2.0
    for velocity in (
        (1.2, 0.0, 0.0),
        (0.0, -1.7, 0.0),
        (0.0, 0.0, 0.8),
        (0.8, 0.6, 0.0),
        (0.5, -0.5, -0.5),
        (1.0, 2.0, -0.4),
    ):
        speed = math.sqrt(sum(c * c for c in velocity))
        expected = _probe_formula(speed, a_max)
        end = braking_probe_end(start, velocity, a_max)
        assert end is not None
        assert abs(math.dist(start, end) - expected) < 1e-12
        for i in range(3):
            assert abs(
                (end[i] - start[i]) - velocity[i] * expected / speed
            ) < 1e-12
    params = list(inspect.signature(braking_probe_end).parameters)
    assert len(params) == 3
    assert not [
        p
        for p in params
        if "grid" in p or "occupied" in p or "resolution" in p
    ]


def test_probe_quiet_below_velocity_floor_boundary_inclusive_above():
    res = 0.2
    start = (0.1, 0.1, 0.1)
    wall = _slab_ahead_of(start, 0.5, res)
    assert is_braking_path_safe(
        start, (1.0, 0.0, 0.0), 2.0, res, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False
    for quiet_velocity in (
        (0.10, 0.0, 0.0),
        (0.0, 0.0, 0.0),
        (0.06, -0.06, 0.06),
        (math.nextafter(BRAKE_V_FLOOR_M_S, 0.0), 0.0, 0.0),
    ):
        assert braking_probe_end(start, quiet_velocity, 2.0) is None
        assert is_braking_path_safe(
            start, quiet_velocity, 2.0, res, wall,
            True, 0.0, STALE_GRID_TIMEOUT_SEC,
        ) is True
    at_floor = braking_probe_end(
        start, (BRAKE_V_FLOOR_M_S, 0.0, 0.0), 2.0
    )
    assert at_floor is not None
    assert abs(
        math.dist(start, at_floor)
        - _probe_formula(BRAKE_V_FLOOR_M_S, 2.0)
    ) < 1e-12
    for bad in (float("nan"), float("inf"), float("-inf")):
        for axis in range(3):
            velocity = [1.0, 1.0, 1.0]
            velocity[axis] = bad
            assert braking_probe_end(start, tuple(velocity), 2.0) is None
            assert is_braking_path_safe(
                start, tuple(velocity), 2.0, res, wall,
                True, 0.0, STALE_GRID_TIMEOUT_SEC,
            ) is True


def test_probe_cap_exact_and_blind_beyond_cap():
    res = 0.2
    start = (0.1, 0.1, 0.1)
    fast = (10.0, 0.0, 0.0)
    end = braking_probe_end(start, fast, 2.0)
    assert abs(math.dist(start, end) - BRAKE_PROBE_CAP_M) < 1e-12
    assert is_braking_path_safe(
        start, fast, 2.0, res, _slab_ahead_of(start, 3.1, res),
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True
    assert is_braking_path_safe(
        start, fast, 2.0, res, _slab_ahead_of(start, 1.9, res),
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False
    # Degenerate a_max means unbounded braking distance, so the probe falls back to the CAP.
    for degenerate in (0.0, -1.0, float("nan"), float("inf")):
        end = braking_probe_end(start, (1.0, 0.0, 0.0), degenerate)
        assert end is not None
        assert abs(math.dist(start, end) - BRAKE_PROBE_CAP_M) < 1e-12


def test_probe_fail_open_parity_no_grid_and_stale_boundary():
    res = 0.2
    start = (0.1, 0.1, 0.1)
    velocity = (2.0, 0.0, 0.0)
    wall = _slab_ahead_of(start, 0.9, res)
    assert is_braking_path_safe(
        start, velocity, 2.0, res, wall, False, 0.0, 5.0
    ) is True
    assert is_braking_path_safe(
        start, velocity, 2.0, res, wall, True, 5.0, 5.0
    ) is True
    assert is_braking_path_safe(
        start, velocity, 2.0, res, wall, True, 7.5, 5.0
    ) is True
    assert is_braking_path_safe(
        start, velocity, 2.0, res, wall, True, 4.999, 5.0
    ) is False
    assert is_braking_path_safe(
        start, velocity, 2.0, res, wall, True, 0.0, 5.0
    ) is False


def _probe_corpus(seed=20260727, count=25):
    """Seeded probe cases with occupancy on and around each probe so both verdicts occur."""
    rng = random.Random(seed)
    res = 0.2
    corpus = []
    for start, aim in _seeded_segments(seed=seed, count=count):
        speed = rng.uniform(BRAKE_V_FLOOR_M_S, 3.5)
        velocity = _scaled(
            _unit(tuple(aim[i] - start[i] for i in range(3))), speed
        )
        a_max = rng.choice((0.5, 1.0, 2.0, 4.0))
        end = braking_probe_end(start, velocity, a_max)
        assert end is not None
        path = sorted(segment_supercover_cells(start, end, res))
        occupied = set()
        for _ in range(rng.randint(0, 3)):
            c = rng.choice(path)
            off = rng.choice([(0, 0, 0)] + _OFFSETS_26)
            occupied.add((c[0] + off[0], c[1] + off[1], c[2] + off[2]))
        corpus.append(
            (
                start,
                velocity,
                a_max,
                occupied,
                rng.random() < 0.8,
                rng.choice((0.0, 2.5, 5.0, 7.0)),
            )
        )
    return corpus


def test_probe_delegation_identity_with_is_path_safe():
    res = 0.2
    blocked = clear = 0
    for start, velocity, a_max, occupied, have_grid, age in _probe_corpus():
        end = braking_probe_end(start, velocity, a_max)
        expected = is_path_safe(
            start, end, res, occupied, have_grid, age, 5.0
        )
        got = is_braking_path_safe(
            start, velocity, a_max, res, occupied, have_grid, age, 5.0
        )
        assert got is expected
        if got:
            clear += 1
        else:
            blocked += 1
    assert blocked >= 5
    assert clear >= 5


def test_probe_deterministic_across_repeated_calls():
    res = 0.2
    for start, velocity, a_max, occupied, have_grid, age in _probe_corpus():
        first_end = braking_probe_end(start, velocity, a_max)
        second_end = braking_probe_end(start, velocity, a_max)
        assert first_end == second_end
        first = is_braking_path_safe(
            start, velocity, a_max, res, occupied, have_grid, age, 5.0
        )
        second = is_braking_path_safe(
            start, velocity, a_max, res, occupied, have_grid, age, 5.0
        )
        assert first is second


def test_doorway_transit_at_speed_probe_does_not_fire():
    res = 0.2
    # Wall at x in [0.8, 1.0) with a full-height doorway cut at y in [0.0, 3.0).
    wall = {
        (4, iy, iz)
        for iy in range(-25, 26)
        for iz in range(0, 16)
        if not (0 <= iy <= 14)
    }
    velocity = (2.0, 0.0, 0.0)
    centred = (-0.2, 1.5, 1.1)  # 1.0 m before the door plane, mid-gap
    end = braking_probe_end(centred, velocity, 2.0)
    assert abs(math.dist(centred, end) - 1.95) < 1e-12
    assert end[0] > 1.0
    assert is_braking_path_safe(
        centred, velocity, 2.0, res, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True
    for y in (0.5, 2.5):
        assert is_braking_path_safe(
            (-0.2, y, 1.1), velocity, 2.0, res, wall,
            True, 0.0, STALE_GRID_TIMEOUT_SEC,
        ) is True
    for y in (0.1, 0.3, 2.7, 2.9):
        assert is_braking_path_safe(
            (-0.2, y, 1.1), velocity, 2.0, res, wall,
            True, 0.0, STALE_GRID_TIMEOUT_SEC,
        ) is False


# Odometry samples (time offset s, pose m) from a real tumble next to a wall.
_TUMBLE_ROWS = (
    (0.0000, (-2.27, -3.90, 3.01)),
    (0.4015, (-2.04, -3.80, 2.97)),
    (0.8028, (-0.60, -4.43, 2.72)),
    (1.2040, (0.25, -5.36, 2.31)),
    (1.6058, (0.31, -5.89, 1.63)),
    (2.0079, (0.02, -5.65, 0.90)),
    (2.4082, (-0.51, -5.00, 0.44)),
    (2.8106, (-1.34, -3.99, 0.30)),
    (3.2124, (-2.13, -3.03, 0.45)),
    (3.6144, (-2.32, -2.47, 0.77)),
    (4.0153, (-1.39, -1.76, 0.64)),
    (4.4181, (-0.91, -1.35, 0.71)),
    (4.8198, (-1.05, -1.20, 1.07)),
)


def _tumble_samples():
    samples = []
    for i in range(len(_TUMBLE_ROWS) - 1):
        t0, p0 = _TUMBLE_ROWS[i]
        t1, p1 = _TUMBLE_ROWS[i + 1]
        dt = t1 - t0
        samples.append(
            (p0, tuple((p1[j] - p0[j]) / dt for j in range(3)))
        )
    return samples


def _part_v_n_run3_wall():
    return {
        (ix, iy, iz)
        for ix in (-16, -15)
        for iy in range(-27, -2)
        for iz in range(0, 18)
    }


def _revet_step(held, pose, velocity, occupied, res=0.2, a_max=2.0):
    """One node re-vet tick: combined verdict; on failure the pose replaces the held target."""
    verdict = is_held_target_valid(
        held, pose, res, occupied, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) and is_braking_path_safe(
        pose, velocity, a_max, res, occupied,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    )
    return verdict, (held if verdict else pose)


def test_run3_tumble_replay_probe_hold_converges_no_resurrection():
    wall = _part_v_n_run3_wall()
    samples = _tumble_samples()
    assert len(samples) == 12
    accepted_target = _RUN3_TARGET

    held = accepted_target
    visited = [accepted_target]
    parent_false = 0
    probe_only_false = 0
    speeds = []
    for pose, velocity in samples:
        speeds.append(math.sqrt(sum(c * c for c in velocity)))
        parent = is_held_target_valid(
            held, pose, 0.2, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
        )
        probe = is_braking_path_safe(
            pose, velocity, 2.0, 0.2, wall,
            True, 0.0, STALE_GRID_TIMEOUT_SEC,
        )
        verdict, new_held = _revet_step(held, pose, velocity, wall)
        if not parent:
            parent_false += 1
            assert verdict is False
        if parent and not probe:
            probe_only_false += 1
        assert verdict is (parent and probe)
        if not verdict:
            assert new_held == pose
            visited.append(pose)
        else:
            assert new_held == held
        held = new_held
        if len(visited) > 1:
            assert held != accepted_target
            assert held in visited
        _, twice = _revet_step(held, pose, velocity, wall)
        assert twice == held
    assert max(speeds) > 3.0
    assert parent_false >= 1
    assert probe_only_false >= 1
    assert held != accepted_target


# Constructed fixture: actual momentum toward the wall while the command reverses away.

_FREV_RES = 0.2
_FREV_A_MAX = 2.0
_FREV_START = (0.09, 0.05, 2.05)
_FREV_V_ACTUAL = (1.44, 0.0, 0.0)
_FREV_V_CMD = (-0.65, 0.0, 0.0)
_FREV_HELD = (0.09, 3.05, 2.05)


def _frev_wall():
    """Wall whose near face is 1.31 m ahead of the start, too wide and tall to go around."""
    return {
        (ix, iy, iz)
        for ix in (7, 8)
        for iy in range(-12, 13)
        for iz in range(0, 18)
    }


def test_run5_brake_reversal_parent_accepts_actual_arm_blocks():
    wall = _frev_wall()
    start_cell = world_to_voxel_cell(_FREV_START, _FREV_RES)
    assert start_cell == (0, 0, 10)
    assert world_to_voxel_cell(_FREV_HELD, _FREV_RES) == (0, 15, 10)
    near_face = min(c[0] for c in wall) * _FREV_RES
    assert abs((near_face - _FREV_START[0]) - 1.31) < 1e-12
    nearest_center = min(
        (c[0] + 0.5) * _FREV_RES - _FREV_START[0]
        for c in wall
        if c[1] == start_cell[1] and c[2] == start_cell[2]
    )
    assert abs(nearest_center - 1.31) <= 0.5 * _FREV_RES

    assert is_target_safe(
        _FREV_HELD, _FREV_RES, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
    ) is True
    assert is_path_safe(
        _FREV_START, _FREV_HELD, _FREV_RES, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True
    assert is_held_target_valid(
        _FREV_HELD, _FREV_START, _FREV_RES, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True
    assert is_braking_path_safe(
        _FREV_START, _FREV_V_CMD, _FREV_A_MAX, _FREV_RES, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is True

    assert is_braking_path_safe(
        _FREV_START, _FREV_V_ACTUAL, _FREV_A_MAX, _FREV_RES, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False

    pair = braking_arms_ok(
        _FREV_START, _FREV_V_CMD, _FREV_V_ACTUAL, _FREV_A_MAX,
        _FREV_RES, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC,
    )
    assert pair == (True, False)
    assert (pair[0] and pair[1]) is False

    end_actual = braking_probe_end(_FREV_START, _FREV_V_ACTUAL, _FREV_A_MAX)
    end_cmd = braking_probe_end(_FREV_START, _FREV_V_CMD, _FREV_A_MAX)
    assert end_actual is not None and end_cmd is not None
    assert end_actual[0] > _FREV_START[0]
    assert end_cmd[0] < _FREV_START[0]

    swapped = braking_arms_ok(
        _FREV_START, _FREV_V_ACTUAL, _FREV_V_CMD, _FREV_A_MAX,
        _FREV_RES, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC,
    )
    assert swapped == (False, True)


def test_run5_brake_reversal_fires_with_room_in_hand():
    wall = _frev_wall()
    end = braking_probe_end(_FREV_START, _FREV_V_ACTUAL, _FREV_A_MAX)
    assert end is not None
    length = math.dist(_FREV_START, end)
    assert abs(length - 1.3004) < 1e-12
    assert abs(length - _probe_formula(1.44, _FREV_A_MAX)) < 1e-12
    assert length < BRAKE_PROBE_CAP_M
    assert abs(end[0] - 1.3904) < 1e-12
    near_face = min(c[0] for c in wall) * _FREV_RES
    assert end[0] < 1.40
    assert end[0] < near_face
    assert world_to_voxel_cell(end, _FREV_RES) == (6, 0, 10)
    traversed = segment_supercover_cells(_FREV_START, end, _FREV_RES)
    assert (
        traversed - {world_to_voxel_cell(_FREV_START, _FREV_RES)}
    ).isdisjoint(wall)
    # Vetoed anyway by the R=2 clearance shell.
    assert is_path_safe(
        _FREV_START, end, _FREV_RES, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) is False
    free_room = (near_face - _FREV_START[0]) - BRAKE_STANDOFF_M
    assert abs(free_room - 0.96) < 1e-12
    assert free_room > 0.0


def test_actual_arm_quiet_below_floor_boundary_probes_at_floor():
    res = 0.2
    a_max = 2.0
    start = (0.05, 0.05, 2.05)
    wall = {
        (ix, iy, iz)
        for ix in (3, 4)
        for iy in range(-8, 9)
        for iz in range(0, 18)
    }
    cmd = (0.0, 0.0, 0.0)
    start_cell = world_to_voxel_cell(start, res)
    assert start_cell == (0, 0, 10)
    assert abs((min(c[0] for c in wall) * res - start[0]) - 0.55) < 1e-12
    assert BRAKE_V_FLOOR_M_S == 0.15

    below = (0.10, 0.0, 0.0)
    assert braking_probe_end(start, below, a_max) is None
    assert braking_arms_ok(
        start, cmd, below, a_max, res, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) == (True, True)

    at_floor = (BRAKE_V_FLOOR_M_S, 0.0, 0.0)
    end = braking_probe_end(start, at_floor, a_max)
    assert end is not None
    assert abs(math.dist(start, end) - 0.400625) < 1e-12
    end_cell = world_to_voxel_cell(end, res)
    assert end_cell == (2, 0, 10)
    assert end_cell != start_cell
    assert min(
        max(
            abs(end_cell[0] - c[0]),
            abs(end_cell[1] - c[1]),
            abs(end_cell[2] - c[2]),
        )
        for c in wall
    ) == 1
    assert (
        segment_supercover_cells(start, end, res) - {start_cell}
    ).isdisjoint(wall)
    assert braking_arms_ok(
        start, cmd, at_floor, a_max, res, wall,
        True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) == (True, False)


def test_actual_arm_unavailable_classes_match_commanded_only():
    wall = _frev_wall()
    unavailable = (
        None,
        (float("nan"), 0.0, 0.0),
        (0.0, float("inf"), 0.0),
        (0.0, 0.0, float("-inf")),
    )
    for v_cmd, expected_cmd in (
        ((1.44, 0.0, 0.0), False),
        ((-0.65, 0.0, 0.0), True),
    ):
        assert is_braking_path_safe(
            _FREV_START, v_cmd, _FREV_A_MAX, _FREV_RES, wall,
            True, 0.0, STALE_GRID_TIMEOUT_SEC,
        ) is expected_cmd
        for actual in unavailable:
            assert braking_arms_ok(
                _FREV_START, v_cmd, actual, _FREV_A_MAX, _FREV_RES,
                wall, True, 0.0, STALE_GRID_TIMEOUT_SEC,
            ) == (expected_cmd, True)


def test_dual_arm_fail_open_parity_no_grid_and_stale_boundary():
    wall = _frev_wall()
    assert braking_arms_ok(
        _FREV_START, _FREV_V_CMD, _FREV_V_ACTUAL, _FREV_A_MAX,
        _FREV_RES, wall, False, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) == (True, True)
    assert braking_arms_ok(
        _FREV_START, _FREV_V_CMD, _FREV_V_ACTUAL, _FREV_A_MAX,
        _FREV_RES, wall, True, STALE_GRID_TIMEOUT_SEC,
        STALE_GRID_TIMEOUT_SEC,
    ) == (True, True)
    assert braking_arms_ok(
        _FREV_START, _FREV_V_CMD, _FREV_V_ACTUAL, _FREV_A_MAX,
        _FREV_RES, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC,
    ) == (True, False)


def _dual_arm_corpus(seed=20260803):
    rng = random.Random(seed)
    walls = (
        _frev_wall(),
        set(),
        _slab_ahead_of(_FREV_START, 0.9),
        _slab_ahead_of(_FREV_START, 1.7),
    )
    speeds = (0.05, BRAKE_V_FLOOR_M_S, 0.65, 1.44, 2.0, 2.6)

    def direction():
        v = (
            rng.uniform(-1.0, 1.0),
            rng.uniform(-1.0, 1.0),
            rng.uniform(-0.8, 0.2),
        )
        n = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
        if n < 1e-6:
            return (1.0, 0.0, 0.0)
        return (v[0] / n, v[1] / n, v[2] / n)

    corpus = []
    for i in range(24):
        d_cmd = (1.0, 0.0, 0.0) if i % 4 == 0 else direction()
        d_act = (1.0, 0.0, 0.0) if i % 4 == 1 else direction()
        v_cmd = _scaled(d_cmd, speeds[i % len(speeds)])
        v_actual = (
            None
            if i % 6 == 5
            else _scaled(d_act, speeds[(i // 2) % len(speeds)])
        )
        corpus.append(
            (
                v_cmd,
                v_actual,
                walls[i % len(walls)],
                rng.random() < 0.85,
                rng.choice((0.0, 0.0, 2.5, 5.0)),
            )
        )
    return corpus


def test_braking_arms_pair_delegation_identity_and_determinism():
    corpus = _dual_arm_corpus()
    assert len(corpus) >= 20
    assert sum(1 for _, v_actual, *_ in corpus if v_actual is None) >= 4
    cmd_blocked = cmd_clear = act_blocked = act_clear = 0
    for v_cmd, v_actual, occ, have_grid, age in corpus:
        expected = (
            is_braking_path_safe(
                _FREV_START, v_cmd, _FREV_A_MAX, _FREV_RES, occ,
                have_grid, age, STALE_GRID_TIMEOUT_SEC,
            ),
            (
                True
                if v_actual is None
                else is_braking_path_safe(
                    _FREV_START, v_actual, _FREV_A_MAX, _FREV_RES, occ,
                    have_grid, age, STALE_GRID_TIMEOUT_SEC,
                )
            ),
        )
        pair = braking_arms_ok(
            _FREV_START, v_cmd, v_actual, _FREV_A_MAX, _FREV_RES, occ,
            have_grid, age, STALE_GRID_TIMEOUT_SEC,
        )
        assert pair == expected
        assert braking_arms_ok(
            _FREV_START, v_cmd, v_actual, _FREV_A_MAX, _FREV_RES, occ,
            have_grid, age, STALE_GRID_TIMEOUT_SEC,
        ) == pair
        if pair[0]:
            cmd_clear += 1
        else:
            cmd_blocked += 1
        if pair[1]:
            act_clear += 1
        else:
            act_blocked += 1
    assert cmd_blocked >= 1 and cmd_clear >= 1
    assert act_blocked >= 1 and act_clear >= 1


def test_run3_tumble_dual_arm_fold_matches_single_arm_no_double_fire():
    """Mirrors the node's fold, one velocity for both arms; node wiring is not tested."""
    wall = _part_v_n_run3_wall()
    samples = _tumble_samples()
    assert len(samples) == 12
    accepted_target = _RUN3_TARGET

    def _dual_step(held, pose, velocity):
        cmd_ok, actual_ok = braking_arms_ok(
            pose, velocity, velocity, 2.0, 0.2, wall,
            True, 0.0, STALE_GRID_TIMEOUT_SEC,
        )
        verdict = is_held_target_valid(
            held, pose, 0.2, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC
        ) and (cmd_ok and actual_ok)
        return verdict, (held if verdict else pose), (cmd_ok, actual_ok)

    held_dual = accepted_target
    held_single = accepted_target
    both_fail = 0
    for pose, velocity in samples:
        verdict_single, held_single = _revet_step(
            held_single, pose, velocity, wall
        )
        verdict_dual, held_dual, pair = _dual_step(held_dual, pose, velocity)
        assert pair[0] is pair[1]
        if pair == (False, False):
            both_fail += 1
            assert verdict_dual is False
            assert held_dual == pose
        assert verdict_dual is verdict_single
        assert held_dual == held_single
        _, twice, _ = _dual_step(held_dual, pose, velocity)
        assert twice == held_dual
    assert both_fail >= 1
    assert held_dual == held_single
    assert held_dual != accepted_target


def test_corridor_r_param_reduces_to_core_rule_at_zero_and_narrows_at_three():
    res = 0.2
    wall = {
        (4, iy, iz)
        for iy in range(-20, 21)
        for iz in range(0, 16)
        if not (0 <= iy <= 14)
    }
    one_in = ((0.1, 0.3, 1.1), (1.9, 0.3, 1.1))
    minimal = ((0.1, 0.45, 1.1), (1.9, 0.45, 1.1))
    assert segment_supercover_cells(*one_in, res).isdisjoint(wall)
    assert is_path_safe(
        *one_in, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC, r_cells=0
    ) is True
    assert first_blocking_cell(*one_in, res, wall, r_cells=0) is None
    assert is_path_safe(*one_in, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC) is False
    assert is_path_safe(
        *one_in, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC, r_cells=2
    ) is False
    assert is_path_safe(*minimal, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC) is True
    assert is_path_safe(
        *minimal, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC, r_cells=3
    ) is False
    named = first_blocking_cell(*minimal, res, wall, r_cells=3)
    assert named is not None and named in wall


def test_corridor_k_param_moves_the_exemption_boundary():
    res = 0.2
    start = (0.1, 0.1, 0.1)
    target = (1.9, 0.1, 0.1)
    for k, wall, expect in (
        (2.0, {(1, 1, 0)}, False),
        (3.0, {(1, 1, 0)}, True),
        (2.0, {(0, 1, 0)}, True),
        (0.0, {(0, 1, 0)}, False),
    ):
        verdict = is_path_safe(
            start, target, res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC, k_cells=k
        )
        assert verdict is expect, f"K={k} wall={wall}: {verdict}"
        named = first_blocking_cell(start, target, res, wall, k_cells=k)
        assert (named is None) is expect, f"K={k}: None-iff-clear parity broke"


def test_corridor_params_forward_through_every_delegate():
    res = 0.2
    wall = {
        (4, iy, iz)
        for iy in range(-20, 21)
        for iz in range(0, 16)
        if not (0 <= iy <= 14)
    }
    start, held = (0.1, 0.3, 1.1), (1.9, 0.3, 1.1)
    common = (res, wall, True, 0.0, STALE_GRID_TIMEOUT_SEC)
    assert is_held_target_valid(held, start, *common) is False
    assert is_held_target_valid(held, start, *common, r_cells=0) is True
    # The 1.0 m/s probe is 0.90 m long and ends in the doorway: only the R=2 dilation blocks it.
    velocity = (1.0, 0.0, 0.0)
    assert is_braking_path_safe(start, velocity, 2.0, *common) is False
    assert is_braking_path_safe(start, velocity, 2.0, *common, r_cells=0) is True
    assert braking_arms_ok(start, velocity, velocity, 2.0, *common) == (False, False)
    assert braking_arms_ok(
        start, velocity, velocity, 2.0, *common, r_cells=0
    ) == (True, True)


def test_validate_corridor_params_bounds_mirror_the_core():
    from aether_pilot.safety import (
        CORRIDOR_CLEARANCE_MAX_CELLS,
        validate_corridor_params,
    )

    assert CORRIDOR_CLEARANCE_MAX_CELLS == 8
    for r, k in ((0, 0.0), (8, 2.0), (2, 2.0), (2, 100.0)):
        validate_corridor_params(r, k)
    import pytest

    for r, k in (
        (-1, 2.0),
        (9, 2.0),
        (2.0, 2.0),
        (True, 2.0),
        (2, -0.5),
        (2, float("nan")),
        (2, float("inf")),
        (2, "2"),
    ):
        with pytest.raises(ValueError):
            validate_corridor_params(r, k)


def test_pilot_node_forwards_corridor_params_at_every_guard_call_site():
    """Parses pilot_node.py instead of importing it, because it needs rclpy and px4_msgs."""
    import ast
    import os

    path = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "aether_pilot",
        "pilot_node.py",
    )
    with open(path, "r", encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    guarded = {
        "is_path_safe",
        "first_blocking_cell",
        "is_held_target_valid",
        "braking_arms_ok",
    }
    seen = {name: 0 for name in guarded}
    validated = False
    threaded = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.id if isinstance(func, ast.Name) else getattr(func, "attr", None)
        if name in guarded:
            seen[name] += 1
            kws = {kw.arg: kw.value for kw in node.keywords}
            for kw, attr in (("r_cells", "corridor_r_cells"), ("k_cells", "corridor_k_cells")):
                assert kw in kws, f"{name} call at line {node.lineno} drops {kw}="
                value = kws[kw]
                assert (
                    isinstance(value, ast.Attribute)
                    and isinstance(value.value, ast.Name)
                    and value.value.id == "self"
                    and value.attr == attr
                ), f"{name} call at line {node.lineno}: {kw} is not self.{attr}"
        elif name == "validate_corridor_params":
            validated = True
        elif name == "AetherPilot":
            threaded = {kw.arg for kw in node.keywords}
    assert seen == {
        "is_path_safe": 2,
        "first_blocking_cell": 4,
        "is_held_target_valid": 1,
        "braking_arms_ok": 1,
    }, seen
    assert validated, "constructor must validate the corridor params"
    assert {"corridor_clearance_cells", "corridor_start_exempt_cells"} <= threaded
