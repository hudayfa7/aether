# SPDX-License-Identifier: Apache-2.0
"""Build a seeded scenario world and render it as SDF, or write it to a file."""
import os
from typing import Tuple

from .sdf_writer import write_sdf
from .world_model import (
    DEFAULT_CEILING_HEIGHT,
    DEFAULT_CENTER_CLEAR_RADIUS,
    DEFAULT_DOORWAY_WIDTH,
    DEFAULT_HUB_HALF,
    DEFAULT_LAYOUT,
    DEFAULT_ROOM_SIZE_RANGE,
    DEFAULT_WALL_DENSITY,
    DEFAULT_WORLD_BOUNDS,
    build_world_model,
)


def render_sdf(
    seed: int,
    wall_density: float = DEFAULT_WALL_DENSITY,
    room_size_range: Tuple[float, float] = DEFAULT_ROOM_SIZE_RANGE,
    ceiling_height: float = DEFAULT_CEILING_HEIGHT,
    center_clear_radius: float = DEFAULT_CENTER_CLEAR_RADIUS,
    world_bounds: Tuple[float, float] = DEFAULT_WORLD_BOUNDS,
    layout: str = DEFAULT_LAYOUT,
    hub_half: float = DEFAULT_HUB_HALF,
    doorway_width: float = DEFAULT_DOORWAY_WIDTH,
) -> str:
    model = build_world_model(
        seed=seed,
        wall_density=wall_density,
        room_size_range=room_size_range,
        ceiling_height=ceiling_height,
        center_clear_radius=center_clear_radius,
        world_bounds=world_bounds,
        layout=layout,
        hub_half=hub_half,
        doorway_width=doorway_width,
    )
    return write_sdf(model)


def generate(
    seed: int,
    output: str,
    wall_density: float = DEFAULT_WALL_DENSITY,
    room_size_range: Tuple[float, float] = DEFAULT_ROOM_SIZE_RANGE,
    ceiling_height: float = DEFAULT_CEILING_HEIGHT,
    center_clear_radius: float = DEFAULT_CENTER_CLEAR_RADIUS,
    world_bounds: Tuple[float, float] = DEFAULT_WORLD_BOUNDS,
    layout: str = DEFAULT_LAYOUT,
    hub_half: float = DEFAULT_HUB_HALF,
    doorway_width: float = DEFAULT_DOORWAY_WIDTH,
) -> str:
    sdf = render_sdf(
        seed=seed,
        wall_density=wall_density,
        room_size_range=room_size_range,
        ceiling_height=ceiling_height,
        center_clear_radius=center_clear_radius,
        world_bounds=world_bounds,
        layout=layout,
        hub_half=hub_half,
        doorway_width=doorway_width,
    )
    parent = os.path.dirname(output)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(output, "w", encoding="utf-8") as fh:
        fh.write(sdf)
    return output
