# SPDX-License-Identifier: Apache-2.0
import math
import struct
from typing import Set, Tuple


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
