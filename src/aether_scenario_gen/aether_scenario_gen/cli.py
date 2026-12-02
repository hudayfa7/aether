# SPDX-License-Identifier: Apache-2.0
import argparse
from typing import List, Optional, Tuple

from .generator import generate
from .world_model import (
    DEFAULT_CEILING_HEIGHT,
    DEFAULT_CENTER_CLEAR_RADIUS,
    DEFAULT_DOORWAY_WIDTH,
    DEFAULT_HUB_HALF,
    DEFAULT_LAYOUT,
    DEFAULT_ROOM_SIZE_RANGE,
    DEFAULT_WALL_DENSITY,
    DEFAULT_WORLD_BOUNDS,
    LAYOUT_CHOICES,
)


def _density_arg(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a float: {text!r}")
    if not (0.0 <= value <= 1.0):
        raise argparse.ArgumentTypeError(
            f"wall-density must be in [0, 1], got {value!r}"
        )
    return value


def _float_pair(text: str) -> Tuple[float, float]:
    parts = text.split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(
            f"expected exactly two comma-separated values 'A,B', got {text!r}"
        )
    try:
        a = float(parts[0])
        b = float(parts[1])
    except ValueError:
        raise argparse.ArgumentTypeError(f"both values must be floats: {text!r}")
    return (a, b)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aether_scenario_gen",
        description=(
            "Write a seeded, PX4-loadable, fully-contained (4 walls + floor + "
            "opaque roof) 2.5D cluttered-room SDF world to --output. "
            "Deterministic: same --seed + params -> byte-identical SDF."
        ),
    )
    parser.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Integer seed. Drives the single PRNG; embedded in the world name "
        "(aether_gen_seed_<seed>). Same seed + params -> identical world.",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Path to write the SDF to (parent dirs created). e.g. "
        "worlds/demo/seed_42.sdf",
    )
    parser.add_argument(
        "--wall-density",
        type=_density_arg,
        default=DEFAULT_WALL_DENSITY,
        help="Obstacle density in [0, 1]; obstacle count = round(40 * density). "
        f"Default {DEFAULT_WALL_DENSITY}.",
    )
    parser.add_argument(
        "--room-size-range",
        type=_float_pair,
        default=DEFAULT_ROOM_SIZE_RANGE,
        metavar="LO,HI",
        help="Interior square side sampled in [LO, HI] metres. LO must be >= 24 "
        f"(3 * 8 m sample radius). Default {DEFAULT_ROOM_SIZE_RANGE[0]:g},"
        f"{DEFAULT_ROOM_SIZE_RANGE[1]:g}.",
    )
    parser.add_argument(
        "--world-bounds",
        type=_float_pair,
        default=DEFAULT_WORLD_BOUNDS,
        metavar="BX,BY",
        help="Outer extent the perimeter walls fit inside, metres. Default "
        f"{DEFAULT_WORLD_BOUNDS[0]:g},{DEFAULT_WORLD_BOUNDS[1]:g}.",
    )
    parser.add_argument(
        "--ceiling-height",
        type=float,
        default=DEFAULT_CEILING_HEIGHT,
        help="Wall + roof height, metres. Rejected below 11 (grid z-extent 10 + "
        f"min alt 1) -- a lower ceiling is overflyable. Default "
        f"{DEFAULT_CEILING_HEIGHT}.",
    )
    parser.add_argument(
        "--center-clear-radius",
        type=float,
        default=DEFAULT_CENTER_CLEAR_RADIUS,
        help="Keep-clear cylinder radius about the origin, metres; no obstacle "
        f"intrudes. Default {DEFAULT_CENTER_CLEAR_RADIUS}.",
    )
    parser.add_argument(
        "--layout",
        choices=list(LAYOUT_CHOICES),
        default=DEFAULT_LAYOUT,
        help="World layout. 'single' (default) = one contained room. 'rooms' = "
        "four full-height partition arms around an open central hub (each room "
        f"reached by one doorway). Default {DEFAULT_LAYOUT}.",
    )
    parser.add_argument(
        "--hub-half",
        type=float,
        default=DEFAULT_HUB_HALF,
        help="[rooms] Half-extent of the central open hub, metres; the spawn "
        "ring + center-clear disc must fit strictly inside it. Default "
        f"{DEFAULT_HUB_HALF}.",
    )
    parser.add_argument(
        "--doorway-width",
        type=float,
        default=DEFAULT_DOORWAY_WIDTH,
        help="[rooms] Width of each quadrant's single doorway to the hub, "
        f"metres. Default {DEFAULT_DOORWAY_WIDTH}.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        path = generate(
            seed=args.seed,
            output=args.output,
            wall_density=args.wall_density,
            room_size_range=args.room_size_range,
            ceiling_height=args.ceiling_height,
            center_clear_radius=args.center_clear_radius,
            world_bounds=args.world_bounds,
            layout=args.layout,
            hub_half=args.hub_half,
            doorway_width=args.doorway_width,
        )
    except ValueError as exc:
        parser.error(str(exc))
        return 2  # parser.error exits; unreachable, kept for type-checkers.

    print(f"wrote {path}")
    return 0
