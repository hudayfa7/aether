# SPDX-License-Identifier: Apache-2.0
"""Ground-truth free and reachable voxel cells of a generated world, for coverage scoring."""
import math
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Set, Tuple

from ..world_model import WorldModel

# Metres; matches the planner's voxel resolution.
DEFAULT_RESOLUTION = 0.2

Cell = Tuple[int, int, int]

_NEIGHBOR_OFFSETS_26: Tuple[Tuple[int, int, int], ...] = tuple(
    (di, dj, dk)
    for di in (-1, 0, 1)
    for dj in (-1, 0, 1)
    for dk in (-1, 0, 1)
    if (di, dj, dk) != (0, 0, 0)
)


@dataclass(frozen=True)
class GroundTruth:
    resolution: float
    free: FrozenSet[Cell]
    reachable: FrozenSet[Cell]
    seed_cell: Cell


def cell_of(x: float, y: float, z: float, resolution: float) -> Cell:
    return (
        math.floor(x / resolution),
        math.floor(y / resolution),
        math.floor(z / resolution),
    )


def cell_center(cell: Cell, resolution: float) -> Tuple[float, float, float]:
    return (
        (cell[0] + 0.5) * resolution,
        (cell[1] + 0.5) * resolution,
        (cell[2] + 0.5) * resolution,
    )


def point_in_interior(model: WorldModel, x: float, y: float, z: float) -> bool:
    inner = model.room_side / 2.0 - model.wall_thickness / 2.0
    underside = model.ceiling_height - model.wall_thickness
    return abs(x) < inner and abs(y) < inner and 0.0 < z < underside


def point_in_solid(model: WorldModel, x: float, y: float, z: float) -> bool:
    half = model.room_side / 2.0
    t = model.wall_thickness
    h = model.ceiling_height
    # Walls and roof extend half a thickness past the interior at the corners.
    outer = half + t / 2.0
    inner = half - t / 2.0

    if h - t <= z <= h and abs(x) <= outer and abs(y) <= outer:
        return True

    if 0.0 <= z <= h:
        if inner <= abs(y) <= outer and abs(x) <= outer:
            return True
        if inner <= abs(x) <= outer and abs(y) <= outer:
            return True

    if 0.0 <= z <= h:
        for part in model.partitions:
            if (
                abs(x - part.cx) <= part.size_x / 2.0
                and abs(y - part.cy) <= part.size_y / 2.0
            ):
                return True

    for obs in model.obstacles:
        if not (0.0 <= z <= obs.height):
            continue
        if obs.kind == "cylinder":
            dx = x - obs.x
            dy = y - obs.y
            if dx * dx + dy * dy <= obs.radius * obs.radius:
                return True
        else:
            if abs(x - obs.x) <= obs.half_x and abs(y - obs.y) <= obs.half_y:
                return True

    return False


def _interior_axis_indices(inner: float, resolution: float) -> List[int]:
    n = int(inner / resolution) + 2
    return [
        i for i in range(-n, n) if abs((i + 0.5) * resolution) < inner
    ]


def voxelize_free(model: WorldModel, resolution: float) -> FrozenSet[Cell]:
    half = model.room_side / 2.0
    t = model.wall_thickness
    inner = half - t / 2.0
    underside = model.ceiling_height - t

    axis = _interior_axis_indices(inner, resolution)
    interior_ij = [(i, j) for i in axis for j in axis]

    full_block: Set[Tuple[int, int]] = set()
    for part in model.partitions:
        hx = part.size_x / 2.0
        hy = part.size_y / 2.0
        i_lo = math.floor((part.cx - hx) / resolution) - 1
        i_hi = math.floor((part.cx + hx) / resolution) + 1
        j_lo = math.floor((part.cy - hy) / resolution) - 1
        j_hi = math.floor((part.cy + hy) / resolution) + 1
        for i in range(i_lo, i_hi + 1):
            cx = (i + 0.5) * resolution
            if abs(cx - part.cx) > hx:
                continue
            for j in range(j_lo, j_hi + 1):
                cy = (j + 0.5) * resolution
                if abs(cy - part.cy) <= hy:
                    full_block.add((i, j))

    block_height: Dict[Tuple[int, int], float] = {}
    for obs in model.obstacles:
        if obs.kind == "cylinder":
            r = obs.radius
            reach_x = reach_y = r
        else:
            reach_x = obs.half_x
            reach_y = obs.half_y
        i_lo = math.floor((obs.x - reach_x) / resolution) - 1
        i_hi = math.floor((obs.x + reach_x) / resolution) + 1
        j_lo = math.floor((obs.y - reach_y) / resolution) - 1
        j_hi = math.floor((obs.y + reach_y) / resolution) + 1
        for i in range(i_lo, i_hi + 1):
            cx = (i + 0.5) * resolution
            for j in range(j_lo, j_hi + 1):
                cy = (j + 0.5) * resolution
                if obs.kind == "cylinder":
                    dx = cx - obs.x
                    dy = cy - obs.y
                    hit = dx * dx + dy * dy <= r * r
                else:
                    hit = (
                        abs(cx - obs.x) <= obs.half_x
                        and abs(cy - obs.y) <= obs.half_y
                    )
                if hit:
                    key = (i, j)
                    prev = block_height.get(key)
                    if prev is None or obs.height > prev:
                        block_height[key] = obs.height

    k_hi = int(underside / resolution) + 2
    ks = [
        (k, (k + 0.5) * resolution)
        for k in range(0, k_hi)
        if 0.0 < (k + 0.5) * resolution < underside
    ]

    free: Set[Cell] = set()
    for (i, j) in interior_ij:
        if (i, j) in full_block:
            continue
        h_block = block_height.get((i, j))
        if h_block is None:
            for k, _zc in ks:
                free.add((i, j, k))
        else:
            for k, zc in ks:
                if zc <= h_block:
                    continue
                free.add((i, j, k))
    return frozenset(free)


def flood_fill_reachable(
    free: FrozenSet[Cell], seed_cell: Cell
) -> FrozenSet[Cell]:
    """The one-cell pad keeps neighbour offsets from wrapping onto another free cell."""
    if seed_cell not in free:
        raise ValueError(
            f"reachability seed cell {seed_cell!r} is not FREE (inside a "
            "solid, outside the interior, or off-lattice); refusing to "
            "produce a silently-empty denominator"
        )

    is_ = [c[0] for c in free]
    js_ = [c[1] for c in free]
    ks_ = [c[2] for c in free]
    x0 = min(is_) - 1
    y0 = min(js_) - 1
    z0 = min(ks_) - 1
    ny = (max(js_) + 1) - y0 + 1
    nz = (max(ks_) + 1) - z0 + 1

    def enc(c: Cell) -> int:
        return ((c[0] - x0) * ny + (c[1] - y0)) * nz + (c[2] - z0)

    free_enc = {enc(c) for c in free}
    offsets = [
        (di * ny + dj) * nz + dk for (di, dj, dk) in _NEIGHBOR_OFFSETS_26
    ]

    visited: Set[int] = set()
    frontier = {enc(seed_cell)}
    while frontier:
        visited |= frontier
        candidates = {e + o for e in frontier for o in offsets}
        frontier = (candidates & free_enc) - visited

    ny_nz = ny * nz
    return frozenset(
        (e // ny_nz + x0, (e // nz) % ny + y0, e % nz + z0) for e in visited
    )


def build_ground_truth(
    model: WorldModel,
    resolution: float = DEFAULT_RESOLUTION,
    *,
    seed_point: Tuple[float, float, float],
) -> GroundTruth:
    if not (resolution > 0.0 and math.isfinite(resolution)):
        raise ValueError(f"resolution must be finite and > 0, got {resolution!r}")
    free = voxelize_free(model, resolution)
    seed_cell = cell_of(seed_point[0], seed_point[1], seed_point[2], resolution)
    reachable = flood_fill_reachable(free, seed_cell)
    return GroundTruth(
        resolution=resolution,
        free=free,
        reachable=reachable,
        seed_cell=seed_cell,
    )
