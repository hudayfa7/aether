# SPDX-License-Identifier: Apache-2.0
"""ROS-free world model: parameter validation, seeded obstacle sampling and placement."""
import random
from dataclasses import dataclass, field
from typing import List, Tuple

# The ceiling must clear GRID_Z_EXTENT + MIN_ALT, the height a low drone perceives up to.
GRID_Z_EXTENT: float = 10.0
MIN_ALT: float = 1.0
WALL_CEILING_MIN: float = 11.0
DEFAULT_CEILING_HEIGHT: float = 12.0

# A smaller room lets the planner's 8 m sample sphere reach past the walls.
SAMPLE_RADIUS: float = 8.0
ROOM_MIN_FACTOR: float = 3.0
ROOM_MIN_SIDE: float = ROOM_MIN_FACTOR * SAMPLE_RADIUS
DEFAULT_ROOM_SIZE_RANGE: Tuple[float, float] = (30.0, 40.0)
DEFAULT_WORLD_BOUNDS: Tuple[float, float] = (50.0, 50.0)

WALL_THICKNESS: float = 0.2

DENSITY_MAX_OBSTACLES: int = 40
OBSTACLE_MIN_H: float = 2.0
OBSTACLE_RADIUS_RANGE: Tuple[float, float] = (0.3, 0.8)
OBSTACLE_BOX_HALF_RANGE: Tuple[float, float] = (0.3, 0.8)

DEFAULT_CENTER_CLEAR_RADIUS: float = 4.0

OBSTACLE_CLEARANCE: float = 0.3
MAX_PLACEMENT_ATTEMPTS: int = 200

DEFAULT_WALL_DENSITY: float = 0.5

DEFAULT_LAYOUT: str = "single"
LAYOUT_CHOICES: Tuple[str, str] = ("single", "rooms")
# Hub |x|, |y| < hub_half stays clear; the center-clear disc must fit inside it.
DEFAULT_HUB_HALF: float = 5.0
DEFAULT_DOORWAY_WIDTH: float = 3.0
DOORWAY_MIN: float = 2.0


@dataclass(frozen=True)
class Obstacle:
    """Floor-standing obstacle; for a box, radius is the circumscribed footprint radius."""

    kind: str
    x: float
    y: float
    radius: float
    half_x: float
    half_y: float
    height: float


@dataclass(frozen=True)
class Partition:
    name: str
    cx: float
    cy: float
    size_x: float
    size_y: float


@dataclass(frozen=True)
class WorldModel:
    seed: int
    world_name: str
    room_side: float
    ceiling_height: float
    world_bounds: Tuple[float, float]
    center_clear_radius: float
    wall_density: float
    wall_thickness: float
    obstacles: List[Obstacle] = field(default_factory=list)
    partitions: Tuple[Partition, ...] = ()


def world_name_for_seed(seed: int) -> str:
    """The bridge derives the gz topic path from this name, so it must stay stable."""
    return f"aether_gen_seed_{seed}"


def obstacle_count_for_density(wall_density: float) -> int:
    return round(DENSITY_MAX_OBSTACLES * wall_density)


def validate_params(
    wall_density: float,
    room_size_range: Tuple[float, float],
    ceiling_height: float,
    center_clear_radius: float,
    world_bounds: Tuple[float, float],
    layout: str = DEFAULT_LAYOUT,
    hub_half: float = DEFAULT_HUB_HALF,
    doorway_width: float = DEFAULT_DOORWAY_WIDTH,
) -> None:
    if not (0.0 <= wall_density <= 1.0):
        raise ValueError(
            f"wall_density must be in [0, 1], got {wall_density!r}"
        )

    lo, hi = room_size_range
    if lo > hi:
        raise ValueError(
            f"room_size_range LO must be <= HI, got ({lo!r}, {hi!r})"
        )
    if lo < ROOM_MIN_SIDE:
        raise ValueError(
            f"room_size_range LO ({lo!r}) is below the minimum room side "
            f"{ROOM_MIN_SIDE} (ROOM_MIN_FACTOR {ROOM_MIN_FACTOR} * "
            f"SAMPLE_RADIUS {SAMPLE_RADIUS}); a smaller room lets the 8 m "
            "sample sphere reach the walls."
        )

    if ceiling_height < WALL_CEILING_MIN:
        raise ValueError(
            f"ceiling_height ({ceiling_height!r}) is below WALL_CEILING_MIN "
            f"{WALL_CEILING_MIN}; a lower ceiling is overflyable "
            "(grid_z_extent 10 + min_alt 1)."
        )

    if center_clear_radius < 0.0:
        raise ValueError(
            f"center_clear_radius must be >= 0, got {center_clear_radius!r}"
        )

    bx, by = world_bounds
    if bx < hi or by < hi:
        raise ValueError(
            f"world_bounds {world_bounds!r} too small to contain the largest "
            f"room side {hi!r}; perimeter walls would fall outside the bounds."
        )

    if layout not in LAYOUT_CHOICES:
        raise ValueError(
            f"layout must be one of {LAYOUT_CHOICES}, got {layout!r}"
        )
    if layout == "rooms":
        if hub_half <= center_clear_radius:
            raise ValueError(
                f"hub_half ({hub_half!r}) must be > center_clear_radius "
                f"({center_clear_radius!r}): the whole spawn/keep-clear disc "
                "must fit strictly inside the open hub, else a drone spawns "
                "against a partition."
            )
        if doorway_width < DOORWAY_MIN:
            raise ValueError(
                f"doorway_width ({doorway_width!r}) is below DOORWAY_MIN "
                f"{DOORWAY_MIN}; a narrower gap is impassable for a real drone "
                "(refusing to seal a quadrant)."
            )
        if lo / 2.0 <= hub_half + WALL_THICKNESS:
            raise ValueError(
                f"hub_half ({hub_half!r}) + wall_thickness {WALL_THICKNESS} "
                f"does not fit inside the smallest legal room half-side "
                f"({lo / 2.0}) for layout 'rooms'; the partition arms would "
                "reach or cross the perimeter wall. Use a smaller hub_half or a "
                "larger room_size_range LO."
            )
        if doorway_width >= 2.0 * hub_half:
            raise ValueError(
                f"doorway_width ({doorway_width!r}) must be < 2 * hub_half "
                f"({2.0 * hub_half}) for layout 'rooms'; a wider gap consumes "
                "the whole hub edge and leaves no partition arm."
            )


def _intrudes_center_clear(
    x: float, y: float, footprint_radius: float, center_clear_radius: float
) -> bool:
    dist = (x * x + y * y) ** 0.5
    return (dist - footprint_radius) < center_clear_radius


def _overlaps_any(
    x: float,
    y: float,
    footprint_radius: float,
    placed: List[Obstacle],
) -> bool:
    for other in placed:
        dx = x - other.x
        dy = y - other.y
        dist = (dx * dx + dy * dy) ** 0.5
        if dist < (footprint_radius + other.radius + OBSTACLE_CLEARANCE):
            return True
    return False


def _build_partitions(
    room_side: float,
    hub_half: float,
    doorway_width: float,
    wall_thickness: float,
) -> Tuple[Partition, ...]:
    """Four arms on the hub edges, each leaving one doorway at a hub corner, one per quadrant."""
    half = room_side / 2.0
    h = hub_half
    t = wall_thickness
    d = doorway_width
    c = h + t / 2.0

    def _span(lo: float, hi: float) -> Tuple[float, float]:
        return (lo + hi) / 2.0, (hi - lo)

    cy_w, len_w = _span(-half, h - d)
    cx_n, len_n = _span(-half, h - d)
    cy_e, len_e = _span(-h + d, half)
    cx_s, len_s = _span(-h + d, half)

    return (
        Partition("part_v_n", -c, cy_w, t, len_w),
        Partition("part_v_s", c, cy_e, t, len_e),
        Partition("part_h_e", cx_n, c, len_n, t),
        Partition("part_h_w", cx_s, -c, len_s, t),
    )


def _intrudes_hub(
    x: float, y: float, footprint_radius: float, hub_half: float
) -> bool:
    """Square hub keep-out; the center-clear disc does not cover the hub corners."""
    if hub_half <= 0.0:
        return False
    dx = abs(x) - hub_half
    dy = abs(y) - hub_half
    dx = max(dx, 0.0)
    dy = max(dy, 0.0)
    return (dx * dx + dy * dy) < (footprint_radius * footprint_radius)


def _intersects_partition(
    x: float,
    y: float,
    footprint_radius: float,
    partitions: Tuple[Partition, ...],
) -> bool:
    for part in partitions:
        half_x = part.size_x / 2.0
        half_y = part.size_y / 2.0
        dx = abs(x - part.cx) - half_x
        dy = abs(y - part.cy) - half_y
        dx = max(dx, 0.0)
        dy = max(dy, 0.0)
        if (dx * dx + dy * dy) < (footprint_radius * footprint_radius):
            return True
    return False


def _sample_obstacle_dims(rng: random.Random, ceiling_height: float):
    # random.uniform can return its upper bound; the epsilon keeps height below the ceiling.
    height_hi = ceiling_height - 1e-6
    height = rng.uniform(OBSTACLE_MIN_H, height_hi)

    if rng.random() < 0.5:
        radius = rng.uniform(*OBSTACLE_RADIUS_RANGE)
        return ("cylinder", radius, 0.0, 0.0, height)

    half_x = rng.uniform(*OBSTACLE_BOX_HALF_RANGE)
    half_y = rng.uniform(*OBSTACLE_BOX_HALF_RANGE)
    footprint_radius = (half_x * half_x + half_y * half_y) ** 0.5
    return ("box", footprint_radius, half_x, half_y, height)


def _place_obstacles(
    rng: random.Random,
    requested: int,
    room_side: float,
    ceiling_height: float,
    center_clear_radius: float,
    partitions: Tuple[Partition, ...] = (),
    hub_half: float = 0.0,
) -> List[Obstacle]:
    placed: List[Obstacle] = []
    half_side = room_side / 2.0

    for _ in range(requested):
        kind, footprint_radius, half_x, half_y, height = _sample_obstacle_dims(
            rng, ceiling_height
        )
        margin = footprint_radius + WALL_THICKNESS / 2.0
        bound = half_side - margin
        if bound <= 0.0:
            continue

        for _attempt in range(MAX_PLACEMENT_ATTEMPTS):
            x = rng.uniform(-bound, bound)
            y = rng.uniform(-bound, bound)
            if _intrudes_center_clear(
                x, y, footprint_radius, center_clear_radius
            ):
                continue
            if _overlaps_any(x, y, footprint_radius, placed):
                continue
            if _intrudes_hub(x, y, footprint_radius, hub_half):
                continue
            if _intersects_partition(x, y, footprint_radius, partitions):
                continue
            placed.append(
                Obstacle(
                    kind=kind,
                    x=x,
                    y=y,
                    radius=footprint_radius,
                    half_x=half_x,
                    half_y=half_y,
                    height=height,
                )
            )
            break

    return placed


def build_world_model(
    seed: int,
    wall_density: float = DEFAULT_WALL_DENSITY,
    room_size_range: Tuple[float, float] = DEFAULT_ROOM_SIZE_RANGE,
    ceiling_height: float = DEFAULT_CEILING_HEIGHT,
    center_clear_radius: float = DEFAULT_CENTER_CLEAR_RADIUS,
    world_bounds: Tuple[float, float] = DEFAULT_WORLD_BOUNDS,
    layout: str = DEFAULT_LAYOUT,
    hub_half: float = DEFAULT_HUB_HALF,
    doorway_width: float = DEFAULT_DOORWAY_WIDTH,
) -> WorldModel:
    validate_params(
        wall_density,
        room_size_range,
        ceiling_height,
        center_clear_radius,
        world_bounds,
        layout,
        hub_half,
        doorway_width,
    )

    rng = random.Random(seed)

    lo, hi = room_size_range
    room_side = rng.uniform(lo, hi)

    # Partitions draw no random numbers, so the single layout's stream stays unchanged.
    partitions: Tuple[Partition, ...] = ()
    placement_hub_half = 0.0
    if layout == "rooms":
        partitions = _build_partitions(
            room_side, hub_half, doorway_width, WALL_THICKNESS
        )
        placement_hub_half = hub_half

    requested = obstacle_count_for_density(wall_density)
    obstacles = _place_obstacles(
        rng,
        requested,
        room_side,
        ceiling_height,
        center_clear_radius,
        partitions,
        placement_hub_half,
    )

    return WorldModel(
        seed=seed,
        world_name=world_name_for_seed(seed),
        room_side=room_side,
        ceiling_height=ceiling_height,
        world_bounds=world_bounds,
        center_clear_radius=center_clear_radius,
        wall_density=wall_density,
        wall_thickness=WALL_THICKNESS,
        obstacles=obstacles,
        partitions=partitions,
    )
