# SPDX-License-Identifier: Apache-2.0
"""Target latch and takeoff floor-slab exemption for the pilot; pure, no ROS."""
import math
from typing import FrozenSet, Iterable, Optional, Set, Tuple

from aether_pilot.safety import world_to_voxel_cell

Vec3 = Tuple[float, float, float]
Cell = Tuple[int, int, int]


def printed_triple(enu: Vec3) -> Tuple[float, float, float]:
    """Latch key: the ENU position as the logs print it ('%.2f'), parsed back to floats."""
    return (
        float(f"{enu[0]:.2f}"),
        float(f"{enu[1]:.2f}"),
        float(f"{enu[2]:.2f}"),
    )


# One cell of slack: the EKF height at rest wanders across a cell boundary.
ASCENT_FLOOR_Z_MARGIN_CELLS = 1

ASCENT_FLOOR_CAPTURE_MAX_CELL_Z = 0


def ascent_floor_takeoff_cell(capture_enu: Vec3, resolution: float) -> Optional[Cell]:
    if not (
        math.isfinite(capture_enu[0])
        and math.isfinite(capture_enu[1])
        and math.isfinite(capture_enu[2])
    ):
        return None
    cell = world_to_voxel_cell(capture_enu, resolution)
    if cell[2] > ASCENT_FLOOR_CAPTURE_MAX_CELL_Z:
        return None
    return cell


def ascent_floor_footprint_cells(
    r_cells: int, probe_cap_m: float, resolution: float
) -> int:
    return int(r_cells) + int(math.ceil(probe_cap_m / resolution - 1e-9))


def floor_slab_cells(
    occupied_cells: Iterable[Cell],
    takeoff_cell: Cell,
    footprint_cells: int,
    z_margin_cells: int = ASCENT_FLOOR_Z_MARGIN_CELLS,
) -> FrozenSet[Cell]:
    z_max = takeoff_cell[2] + z_margin_cells
    tx, ty = takeoff_cell[0], takeoff_cell[1]
    return frozenset(
        c
        for c in occupied_cells
        if c[2] <= z_max
        and abs(c[0] - tx) <= footprint_cells
        and abs(c[1] - ty) <= footprint_cells
    )


def without_ascent_floor_slab(
    occupied_cells: Set[Cell],
    takeoff_cell: Cell,
    footprint_cells: int,
    z_margin_cells: int = ASCENT_FLOOR_Z_MARGIN_CELLS,
) -> Set[Cell]:
    slab = floor_slab_cells(occupied_cells, takeoff_cell, footprint_cells, z_margin_cells)
    if not slab:
        return occupied_cells
    return set(occupied_cells) - slab
