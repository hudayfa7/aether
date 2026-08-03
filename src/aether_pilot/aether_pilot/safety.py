# SPDX-License-Identifier: Apache-2.0
import math
import struct
from typing import Optional, Set, Tuple


Vec3 = Tuple[float, float, float]
Cell = Tuple[int, int, int]


VOXEL_RESOLUTION = 0.2
STALE_GRID_TIMEOUT_SEC = 5.0
WARN_THROTTLE_SEC = 1.0
_OCCUPIED_RED_BYTE = 255


def world_to_voxel_cell(world_pos: Vec3, resolution: float) -> Cell:
    return (
        int(math.floor(world_pos[0] / resolution)),
        int(math.floor(world_pos[1] / resolution)),
        int(math.floor(world_pos[2] / resolution)),
    )


def is_occupied_rgb(rgb_uint32: int) -> bool:
    red = (rgb_uint32 >> 16) & 0xFF
    return red == _OCCUPIED_RED_BYTE


def rgb_float_to_uint32(rgb_float: float) -> int:
    return struct.unpack("I", struct.pack("f", rgb_float))[0]


def is_target_safe(
    target_pos: Vec3,
    resolution: float,
    occupied_cells: Set[Cell],
    have_grid: bool,
    grid_age_sec: float,
    stale_timeout_sec: float = STALE_GRID_TIMEOUT_SEC,
) -> bool:
    if not have_grid:
        return True
    if grid_age_sec >= stale_timeout_sec:
        return True
    cell = world_to_voxel_cell(target_pos, resolution)
    return cell not in occupied_cells


_TIE_EPS_CELLS = 1e-6


def _cells_touching(ux: float, uy: float, uz: float) -> Set[Cell]:
    per_axis = []
    for u in (ux, uy, uz):
        base = int(math.floor(u))
        candidates = [base]
        frac = u - base
        if frac < _TIE_EPS_CELLS:
            candidates.append(base - 1)
        elif frac > 1.0 - _TIE_EPS_CELLS:
            candidates.append(base + 1)
        per_axis.append(candidates)
    return {
        (cx, cy, cz)
        for cx in per_axis[0]
        for cy in per_axis[1]
        for cz in per_axis[2]
    }


def segment_supercover_cells(
    start_pos: Vec3, end_pos: Vec3, resolution: float
) -> Set[Cell]:
    if (
        start_pos[0] == end_pos[0]
        and start_pos[1] == end_pos[1]
        and start_pos[2] == end_pos[2]
    ):
        return {world_to_voxel_cell(start_pos, resolution)}

    a_world = (start_pos[0], start_pos[1], start_pos[2])
    b_world = (end_pos[0], end_pos[1], end_pos[2])
    if b_world < a_world:
        a_world, b_world = b_world, a_world

    a = (
        a_world[0] / resolution,
        a_world[1] / resolution,
        a_world[2] / resolution,
    )
    d = (
        b_world[0] / resolution - a[0],
        b_world[1] / resolution - a[1],
        b_world[2] / resolution - a[2],
    )

    events = [0.0, 1.0]
    for axis in range(3):
        if d[axis] == 0.0:
            continue
        lo = min(a[axis], a[axis] + d[axis])
        hi = max(a[axis], a[axis] + d[axis])
        k_first = math.ceil(lo - _TIE_EPS_CELLS)
        k_last = math.floor(hi + _TIE_EPS_CELLS)
        for k in range(k_first, k_last + 1):
            t = (k - a[axis]) / d[axis]
            if -_TIE_EPS_CELLS <= t <= 1.0 + _TIE_EPS_CELLS:
                events.append(min(1.0, max(0.0, t)))
    events.sort()

    cells: Set[Cell] = {
        world_to_voxel_cell(a_world, resolution),
        world_to_voxel_cell(b_world, resolution),
    }
    for i, t in enumerate(events):
        cells |= _cells_touching(
            a[0] + t * d[0], a[1] + t * d[1], a[2] + t * d[2]
        )
        if i + 1 < len(events):
            tm = 0.5 * (t + events[i + 1])
            cells |= _cells_touching(
                a[0] + tm * d[0], a[1] + tm * d[1], a[2] + tm * d[2]
            )
    return cells


K_DILATION_EXEMPT_CELLS = 2.0

R_DILATION_CELLS = 2

_DILATION_SHELL_OFFSETS = tuple(
    (dx, dy, dz)
    for dx in range(-R_DILATION_CELLS, R_DILATION_CELLS + 1)
    for dy in range(-R_DILATION_CELLS, R_DILATION_CELLS + 1)
    for dz in range(-R_DILATION_CELLS, R_DILATION_CELLS + 1)
    if (dx, dy, dz) != (0, 0, 0)
)

BRAKE_T_REACT_S = 0.3
BRAKE_STANDOFF_M = 0.35
BRAKE_PROBE_CAP_M = 2.5
BRAKE_V_FLOOR_M_S = 0.15

GOV_LOOKAHEAD_M = BRAKE_PROBE_CAP_M
V_GOV_FLOOR_M_S = BRAKE_V_FLOOR_M_S


def is_path_safe(
    start_pos: Vec3,
    target_pos: Vec3,
    resolution: float,
    occupied_cells: Set[Cell],
    have_grid: bool,
    grid_age_sec: float,
    stale_timeout_sec: float = STALE_GRID_TIMEOUT_SEC,
) -> bool:
    if not have_grid:
        return True
    if grid_age_sec >= stale_timeout_sec:
        return True
    cells = segment_supercover_cells(start_pos, target_pos, resolution)
    traversed = frozenset(cells)
    start_cell = world_to_voxel_cell(start_pos, resolution)
    cells.discard(start_cell)
    if not cells.isdisjoint(occupied_cells):
        return False
    a = (
        start_pos[0] / resolution,
        start_pos[1] / resolution,
        start_pos[2] / resolution,
    )
    d = (
        target_pos[0] / resolution - a[0],
        target_pos[1] / resolution - a[1],
        target_pos[2] / resolution - a[2],
    )
    norm_cells = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    target_cell = world_to_voxel_cell(target_pos, resolution)
    anchored_cell = target_cell if target_cell != start_cell else None
    for c in traversed:
        for off in _DILATION_SHELL_OFFSETS:
            if (c[0] + off[0], c[1] + off[1], c[2] + off[2]) in occupied_cells:
                if c == anchored_cell or (
                    _entry_parameter(c, a, d) * norm_cells
                    > K_DILATION_EXEMPT_CELLS
                ):
                    return False
                break
    return True


def _entry_parameter(cell: Cell, a: Vec3, d: Vec3) -> float:
    t_enter = 0.0
    for axis in range(3):
        if d[axis] > 0.0:
            t_axis = (cell[axis] - _TIE_EPS_CELLS - a[axis]) / d[axis]
        elif d[axis] < 0.0:
            t_axis = (cell[axis] + 1.0 + _TIE_EPS_CELLS - a[axis]) / d[axis]
        else:
            continue
        if t_axis > t_enter:
            t_enter = t_axis
    return min(t_enter, 1.0)


def first_blocking_cell(
    start_pos: Vec3,
    target_pos: Vec3,
    resolution: float,
    occupied_cells: Set[Cell],
) -> Optional[Cell]:
    path_cells = segment_supercover_cells(start_pos, target_pos, resolution)
    traversed = frozenset(path_cells)
    start_cell = world_to_voxel_cell(start_pos, resolution)
    path_cells.discard(start_cell)
    blocking = path_cells & occupied_cells
    if not blocking:
        a = (
            start_pos[0] / resolution,
            start_pos[1] / resolution,
            start_pos[2] / resolution,
        )
        d = (
            target_pos[0] / resolution - a[0],
            target_pos[1] / resolution - a[1],
            target_pos[2] / resolution - a[2],
        )
        norm_cells = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
        target_cell = world_to_voxel_cell(target_pos, resolution)
        anchored_cell = target_cell if target_cell != start_cell else None
        candidates = {}
        for c in traversed:
            t = _entry_parameter(c, a, d)
            if c != anchored_cell and (
                t * norm_cells <= K_DILATION_EXEMPT_CELLS
            ):
                continue
            for off in _DILATION_SHELL_OFFSETS:
                n = (c[0] + off[0], c[1] + off[1], c[2] + off[2])
                if n in occupied_cells and (
                    n not in candidates or t < candidates[n]
                ):
                    candidates[n] = t
        if not candidates:
            return None
        t_min = min(candidates.values())
        tie_window = _TIE_EPS_CELLS / norm_cells
        return min(
            n for n, t in candidates.items() if t <= t_min + tie_window
        )
    a = (
        start_pos[0] / resolution,
        start_pos[1] / resolution,
        start_pos[2] / resolution,
    )
    d = (
        target_pos[0] / resolution - a[0],
        target_pos[1] / resolution - a[1],
        target_pos[2] / resolution - a[2],
    )
    firsts = {cell: _entry_parameter(cell, a, d) for cell in blocking}
    t_min = min(firsts.values())
    tie_window = _TIE_EPS_CELLS / math.sqrt(
        d[0] * d[0] + d[1] * d[1] + d[2] * d[2]
    )
    return min(c for c, t in firsts.items() if t <= t_min + tie_window)


def is_held_target_valid(
    held_pos: Vec3,
    start_pos: Vec3,
    resolution: float,
    occupied_cells: Set[Cell],
    have_grid: bool,
    grid_age_sec: float,
    stale_timeout_sec: float = STALE_GRID_TIMEOUT_SEC,
) -> bool:
    return is_target_safe(
        held_pos,
        resolution,
        occupied_cells,
        have_grid,
        grid_age_sec,
        stale_timeout_sec,
    ) and is_path_safe(
        start_pos,
        held_pos,
        resolution,
        occupied_cells,
        have_grid,
        grid_age_sec,
        stale_timeout_sec,
    )


def braking_probe_end(
    start_enu: Vec3,
    velocity_enu: Vec3,
    a_max: float,
) -> Optional[Vec3]:
    if not (
        math.isfinite(velocity_enu[0])
        and math.isfinite(velocity_enu[1])
        and math.isfinite(velocity_enu[2])
    ):
        return None
    speed = math.sqrt(
        velocity_enu[0] * velocity_enu[0]
        + velocity_enu[1] * velocity_enu[1]
        + velocity_enu[2] * velocity_enu[2]
    )
    if speed < BRAKE_V_FLOOR_M_S:
        return None
    if not math.isfinite(a_max) or a_max <= 0.0:
        length = BRAKE_PROBE_CAP_M
    else:
        length = min(
            BRAKE_PROBE_CAP_M,
            speed * speed / (2.0 * a_max)
            + speed * BRAKE_T_REACT_S
            + BRAKE_STANDOFF_M,
        )
    scale = length / speed
    return (
        start_enu[0] + velocity_enu[0] * scale,
        start_enu[1] + velocity_enu[1] * scale,
        start_enu[2] + velocity_enu[2] * scale,
    )


def is_braking_path_safe(
    start_enu: Vec3,
    velocity_enu: Vec3,
    a_max: float,
    resolution: float,
    occupied_cells: Set[Cell],
    have_grid: bool,
    grid_age_sec: float,
    stale_timeout_sec: float = STALE_GRID_TIMEOUT_SEC,
) -> bool:
    end = braking_probe_end(start_enu, velocity_enu, a_max)
    if end is None:
        return True
    return is_path_safe(
        start_enu,
        end,
        resolution,
        occupied_cells,
        have_grid,
        grid_age_sec,
        stale_timeout_sec,
    )


def braking_arms_ok(
    start_enu: Vec3,
    commanded_vel_enu: Vec3,
    actual_vel_enu: Optional[Vec3],
    a_max: float,
    resolution: float,
    occupied_cells: Set[Cell],
    have_grid: bool,
    grid_age_sec: float,
    stale_timeout_sec: float = STALE_GRID_TIMEOUT_SEC,
) -> Tuple[bool, bool]:
    return (
        is_braking_path_safe(
            start_enu,
            commanded_vel_enu,
            a_max,
            resolution,
            occupied_cells,
            have_grid,
            grid_age_sec,
            stale_timeout_sec,
        ),
        (
            True
            if actual_vel_enu is None
            else is_braking_path_safe(
                start_enu,
                actual_vel_enu,
                a_max,
                resolution,
                occupied_cells,
                have_grid,
                grid_age_sec,
                stale_timeout_sec,
            )
        ),
    )


def should_log_accept(
    new_pos: Vec3,
    new_yaw: float,
    last_pos: Vec3,
    last_yaw: float,
) -> bool:
    return new_pos != last_pos or new_yaw != last_yaw


def free_distance_along(
    start_pos: Vec3,
    direction: Vec3,
    lookahead_m: float,
    resolution: float,
    occupied_cells: Set[Cell],
    have_grid: bool,
    grid_age_sec: float,
    stale_timeout_sec: float = STALE_GRID_TIMEOUT_SEC,
) -> Optional[float]:
    if not have_grid:
        return None
    if grid_age_sec >= stale_timeout_sec:
        return None
    if not (
        math.isfinite(start_pos[0])
        and math.isfinite(start_pos[1])
        and math.isfinite(start_pos[2])
        and math.isfinite(direction[0])
        and math.isfinite(direction[1])
        and math.isfinite(direction[2])
    ):
        return None
    norm = math.sqrt(
        direction[0] * direction[0]
        + direction[1] * direction[1]
        + direction[2] * direction[2]
    )
    if norm == 0.0:
        return None
    end_pos = (
        start_pos[0] + direction[0] / norm * lookahead_m,
        start_pos[1] + direction[1] / norm * lookahead_m,
        start_pos[2] + direction[2] / norm * lookahead_m,
    )
    cells = segment_supercover_cells(start_pos, end_pos, resolution)
    cells.discard(world_to_voxel_cell(start_pos, resolution))
    hits = cells & occupied_cells
    if not hits:
        return lookahead_m
    a = (
        start_pos[0] / resolution,
        start_pos[1] / resolution,
        start_pos[2] / resolution,
    )
    d = (
        end_pos[0] / resolution - a[0],
        end_pos[1] / resolution - a[1],
        end_pos[2] / resolution - a[2],
    )
    return min(_entry_parameter(c, a, d) for c in hits) * lookahead_m


def governed_speed_limit(free_dist_m: float, a_max: float) -> float:
    if (
        not math.isfinite(free_dist_m)
        or not math.isfinite(a_max)
        or a_max <= 0.0
    ):
        return V_GOV_FLOOR_M_S
    margin = free_dist_m - BRAKE_STANDOFF_M
    if margin < 0.0:
        margin = 0.0
    v_raw = a_max * (
        -BRAKE_T_REACT_S
        + math.sqrt(
            BRAKE_T_REACT_S * BRAKE_T_REACT_S + 2.0 * margin / a_max
        )
    )
    return max(V_GOV_FLOOR_M_S, v_raw)
