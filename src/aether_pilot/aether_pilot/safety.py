# SPDX-License-Identifier: Apache-2.0
"""Voxel-grid checks that vet pilot setpoints before PX4; missing or stale grids fail open."""
import functools
import math
import struct
from typing import Optional, Set, Tuple


Vec3 = Tuple[float, float, float]
Cell = Tuple[int, int, int]


VOXEL_RESOLUTION = 0.2          # metres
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
    """Cells the closed segment touches; ties include both sides so corners cannot be cut."""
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


# Walk distance from the start, in cells, inside which the dilation rule is not applied.
K_DILATION_EXEMPT_CELLS = 2.0

# Chebyshev radius in cells of the occupied-neighbour shell around traversed cells.
R_DILATION_CELLS = 2


@functools.lru_cache(maxsize=None)
def dilation_shell_offsets(r_cells: int) -> Tuple[Cell, ...]:
    r = int(r_cells)
    return tuple(
        (dx, dy, dz)
        for dx in range(-r, r + 1)
        for dy in range(-r, r + 1)
        for dz in range(-r, r + 1)
        if (dx, dy, dz) != (0, 0, 0)
    )


CORRIDOR_CLEARANCE_MAX_CELLS = 8


def validate_corridor_params(r_cells: int, k_cells: float) -> None:
    if isinstance(r_cells, bool) or not isinstance(r_cells, int):
        raise ValueError(
            f"corridor clearance radius must be an integer cell count, got {r_cells!r}"
        )
    if r_cells < 0 or r_cells > CORRIDOR_CLEARANCE_MAX_CELLS:
        raise ValueError(
            f"corridor clearance radius {r_cells} outside "
            f"[0, {CORRIDOR_CLEARANCE_MAX_CELLS}] cells"
        )
    if not isinstance(k_cells, (int, float)) or isinstance(k_cells, bool):
        raise ValueError(
            f"corridor start exemption must be a number of cells, got {k_cells!r}"
        )
    if not math.isfinite(k_cells) or k_cells < 0.0:
        raise ValueError(
            f"corridor start exemption {k_cells} must be finite and >= 0 cells"
        )

BRAKE_T_REACT_S = 0.3
BRAKE_STANDOFF_M = 0.35
BRAKE_PROBE_CAP_M = 2.5
BRAKE_V_FLOOR_M_S = 0.15
# After a safety hold, wait for speed <= BRAKE_V_FLOOR_M_S, but at most this long.
BRAKE_SHED_TIMEOUT_S = 2.0

GOV_LOOKAHEAD_M = BRAKE_PROBE_CAP_M
V_GOV_FLOOR_M_S = BRAKE_V_FLOOR_M_S

GOV_MARGIN_CELLS = 1


def is_path_safe(
    start_pos: Vec3,
    target_pos: Vec3,
    resolution: float,
    occupied_cells: Set[Cell],
    have_grid: bool,
    grid_age_sec: float,
    stale_timeout_sec: float = STALE_GRID_TIMEOUT_SEC,
    r_cells: int = R_DILATION_CELLS,
    k_cells: float = K_DILATION_EXEMPT_CELLS,
) -> bool:
    """True if the segment start -> target is clear to fly; fails open without a fresh grid."""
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
    shell = dilation_shell_offsets(r_cells)
    for c in traversed:
        for off in shell:
            if (c[0] + off[0], c[1] + off[1], c[2] + off[2]) in occupied_cells:
                if c == anchored_cell or (
                    _entry_parameter(c, a, d) * norm_cells > k_cells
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


def _exit_parameter(cell: Cell, a: Vec3, d: Vec3) -> float:
    t_leave = 1.0
    for axis in range(3):
        if d[axis] > 0.0:
            t_axis = (cell[axis] + 1.0 + _TIE_EPS_CELLS - a[axis]) / d[axis]
        elif d[axis] < 0.0:
            t_axis = (cell[axis] - _TIE_EPS_CELLS - a[axis]) / d[axis]
        else:
            continue
        if t_axis < t_leave:
            t_leave = t_axis
    return max(t_leave, 0.0)


def first_blocking_cell(
    start_pos: Vec3,
    target_pos: Vec3,
    resolution: float,
    occupied_cells: Set[Cell],
    r_cells: int = R_DILATION_CELLS,
    k_cells: float = K_DILATION_EXEMPT_CELLS,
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
        shell = dilation_shell_offsets(r_cells)
        candidates = {}
        for c in traversed:
            t = _entry_parameter(c, a, d)
            if c != anchored_cell and (t * norm_cells <= k_cells):
                continue
            for off in shell:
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
    r_cells: int = R_DILATION_CELLS,
    k_cells: float = K_DILATION_EXEMPT_CELLS,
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
        r_cells=r_cells,
        k_cells=k_cells,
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
    r_cells: int = R_DILATION_CELLS,
    k_cells: float = K_DILATION_EXEMPT_CELLS,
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
        r_cells=r_cells,
        k_cells=k_cells,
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
    r_cells: int = R_DILATION_CELLS,
    k_cells: float = K_DILATION_EXEMPT_CELLS,
) -> Tuple[bool, bool]:
    """Per-arm braking-corridor verdicts: (commanded arm, actual arm)."""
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
            r_cells=r_cells,
            k_cells=k_cells,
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
                r_cells=r_cells,
                k_cells=k_cells,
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
    r_cells: int = R_DILATION_CELLS,
    k_cells: float = K_DILATION_EXEMPT_CELLS,
    ceiling_m: Optional[float] = None,
) -> Optional[float]:
    """Clear braking horizon in metres along unit(direction), or None with no usable reading."""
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
    margin_m = GOV_MARGIN_CELLS * resolution
    scan_m = lookahead_m + margin_m
    end_pos = (
        start_pos[0] + direction[0] / norm * scan_m,
        start_pos[1] + direction[1] / norm * scan_m,
        start_pos[2] + direction[2] / norm * scan_m,
    )
    cells = segment_supercover_cells(start_pos, end_pos, resolution)
    cells.discard(world_to_voxel_cell(start_pos, resolution))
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
    norm_cells = math.sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2])
    shell = dilation_shell_offsets(r_cells)
    block_m = None
    exempt_spans = []
    for t_enter, c in sorted(
        (_entry_parameter(c, a, d), c) for c in cells
    ):
        if c in occupied_cells:
            block_m = t_enter * scan_m
            break
        hot = False
        for off in shell:
            if (c[0] + off[0], c[1] + off[1], c[2] + off[2]) in occupied_cells:
                hot = True
                break
        if not hot:
            continue
        if t_enter * norm_cells > k_cells - _TIE_EPS_CELLS:
            block_m = t_enter * scan_m
            break
        exempt_spans.append(
            (t_enter * scan_m, _exit_parameter(c, a, d) * scan_m)
        )
    if block_m is None:
        horizon = lookahead_m
    else:
        horizon = min(lookahead_m, block_m - margin_m)
    # Cap before the pull-back so a shorter probe never ends in an exempt shell-hot cell.
    if ceiling_m is not None and ceiling_m < horizon:
        horizon = ceiling_m
    moved = True
    while moved and horizon > 0.0:
        moved = False
        for enter_m, leave_m in exempt_spans:
            if enter_m - margin_m < horizon <= leave_m:
                horizon = enter_m - margin_m
                moved = True
    return max(0.0, horizon)


def governor_horizon(
    pose_enu: Vec3,
    setpoint_enu: Vec3,
    direction_enu: Vec3,
    lookahead_m: float,
    resolution: float,
    occupied_cells: Set[Cell],
    have_grid: bool,
    grid_age_sec: float,
    stale_timeout_sec: float = STALE_GRID_TIMEOUT_SEC,
    r_cells: int = R_DILATION_CELLS,
    k_cells: float = K_DILATION_EXEMPT_CELLS,
) -> Optional[float]:
    """Pose free distance, capped by the same reading from the setpoint, which PX4 trails."""
    setpoint_h = free_distance_along(
        setpoint_enu,
        direction_enu,
        lookahead_m,
        resolution,
        occupied_cells,
        have_grid,
        grid_age_sec,
        stale_timeout_sec,
        r_cells=r_cells,
        k_cells=k_cells,
    )
    return free_distance_along(
        pose_enu,
        direction_enu,
        lookahead_m,
        resolution,
        occupied_cells,
        have_grid,
        grid_age_sec,
        stale_timeout_sec,
        r_cells=r_cells,
        k_cells=k_cells,
        ceiling_m=setpoint_h,
    )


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


PROX_SLOW_DIST_M = 0.5
PROX_FREE_DIST_M = 1.0


def proximity_speed_limit(
    pos_enu: Vec3,
    v_max: float,
    resolution: float,
    occupied_cells: Set[Cell],
    have_grid: bool,
    grid_age_sec: float,
    stale_timeout_sec: float = STALE_GRID_TIMEOUT_SEC,
) -> Optional[float]:
    if not have_grid or grid_age_sec >= stale_timeout_sec:
        return None
    if not all(math.isfinite(c) for c in pos_enu):
        return None
    reach = int(math.ceil(PROX_FREE_DIST_M / resolution))
    home = world_to_voxel_cell(pos_enu, resolution)
    best_sq = None
    for dx in range(-reach, reach + 1):
        for dy in range(-reach, reach + 1):
            for dz in range(-reach, reach + 1):
                cell = (home[0] + dx, home[1] + dy, home[2] + dz)
                if cell not in occupied_cells:
                    continue
                d_sq = 0.0
                for i in range(3):
                    lo = cell[i] * resolution
                    q = min(max(pos_enu[i], lo), lo + resolution)
                    d_sq += (pos_enu[i] - q) ** 2
                if best_sq is None or d_sq < best_sq:
                    best_sq = d_sq
    if best_sq is None:
        return None
    d = math.sqrt(best_sq)
    if d >= PROX_FREE_DIST_M:
        return None
    if d <= PROX_SLOW_DIST_M:
        return V_GOV_FLOOR_M_S
    frac = (d - PROX_SLOW_DIST_M) / (PROX_FREE_DIST_M - PROX_SLOW_DIST_M)
    return V_GOV_FLOOR_M_S + (v_max - V_GOV_FLOOR_M_S) * frac


HEADING_GATE_FULL_DEG = 20.0
HEADING_GATE_FLOOR_DEG = 60.0
HEADING_GATE_MAX_DEG = 180.0

# Kept below BRAKE_V_FLOOR_M_S so the braking probe stays quiet during a pivot.
V_HEADING_FLOOR_M_S = 0.10

HEADING_GATE_MIN_XY_M = 0.3


def validate_heading_gate_params(full_deg: float, floor_deg: float) -> None:
    for name, value in (("full", full_deg), ("floor", floor_deg)):
        if not isinstance(value, (int, float)) or isinstance(value, bool):
            raise ValueError(
                f"heading gate {name} angle must be a number of degrees, got {value!r}"
            )
        if not math.isfinite(value):
            raise ValueError(f"heading gate {name} angle {value} must be finite")
    if not 0.0 <= full_deg <= floor_deg <= HEADING_GATE_MAX_DEG:
        raise ValueError(
            f"heading gate band must satisfy 0 <= full ({full_deg}) <= floor "
            f"({floor_deg}) <= {HEADING_GATE_MAX_DEG:.0f} deg; set BOTH to 0 "
            f"to disable the gate"
        )
    if full_deg == 0.0 and floor_deg > 0.0:
        raise ValueError(
            f"heading gate full angle 0 with floor {floor_deg} deg is NOT off: "
            f"it is a ramp from 0 deg that slows the vehicle at any heading "
            f"error; set BOTH to 0 to disable the gate, or full > 0"
        )


def heading_speed_limit(
    dpsi: float, v_max: float, full_rad: float, floor_rad: float
) -> float:
    if not (
        math.isfinite(dpsi)
        and math.isfinite(v_max)
        and math.isfinite(full_rad)
        and math.isfinite(floor_rad)
    ):
        return v_max
    if floor_rad <= 0.0:
        return v_max
    a = abs(dpsi)
    if a > math.pi:
        a = abs(math.remainder(dpsi, 2.0 * math.pi))
    if a <= full_rad:
        return v_max
    v_floor = min(V_HEADING_FLOOR_M_S, v_max)
    if a >= floor_rad:
        return v_floor
    return v_max + (a - full_rad) / (floor_rad - full_rad) * (v_floor - v_max)


def travel_heading_error(
    origin, target, yaw: float, min_xy_m: float = HEADING_GATE_MIN_XY_M
) -> Optional[float]:
    dx = target[0] - origin[0]
    dy = target[1] - origin[1]
    if not (math.isfinite(dx) and math.isfinite(dy) and math.isfinite(yaw)):
        return None
    if math.hypot(dx, dy) < min_xy_m:
        return None
    return math.remainder(math.atan2(dy, dx) - yaw, 2.0 * math.pi)


def heading_gate_cap(
    pose,
    target,
    yaw: float,
    v_max: float,
    full_rad: float,
    floor_rad: float,
) -> Optional[float]:
    dpsi = travel_heading_error(pose, target, yaw)
    if dpsi is None:
        return None
    v = heading_speed_limit(dpsi, v_max, full_rad, floor_rad)
    if v < v_max:
        return v
    return None
