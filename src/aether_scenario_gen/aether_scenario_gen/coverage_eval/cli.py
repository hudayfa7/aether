# SPDX-License-Identifier: Apache-2.0
"""CLI for the band-sliced coverage evaluator: `evaluate` and `bag2snapshot`."""
import argparse
import math
import os
import sys
from typing import List, Optional, Tuple

from ..world_model import (
    DEFAULT_CEILING_HEIGHT,
    DEFAULT_CENTER_CLEAR_RADIUS,
    DEFAULT_DOORWAY_WIDTH,
    DEFAULT_HUB_HALF,
    DEFAULT_LAYOUT,
    DEFAULT_ROOM_SIZE_RANGE,
    DEFAULT_WALL_DENSITY,
    DEFAULT_WORLD_BOUNDS,
    LAYOUT_CHOICES,
    build_world_model,
)
from .bands import DEFAULT_GAIN_MARGIN, resolve_band_source
from .evaluate import evaluate_coverage, render_json, render_text
from .ground_truth import DEFAULT_RESOLUTION, build_ground_truth
from .snapshot import LatticeUnion, decode_cloud, parse_snapshot, serialize_snapshot

DEFAULT_TOPIC = "/drone_1/aether/viz/voxel_grid"


# _density_arg and _float_pair copy the generator CLI's parsers; keep them in sync.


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


def _float_triple(text: str) -> Tuple[float, float, float]:
    parts = text.split(",")
    if len(parts) != 3:
        raise argparse.ArgumentTypeError(
            f"expected exactly three comma-separated values 'A,B,C', got {text!r}"
        )
    try:
        values = tuple(float(p) for p in parts)
    except ValueError:
        raise argparse.ArgumentTypeError(f"all values must be floats: {text!r}")
    if not all(math.isfinite(v) for v in values):
        raise argparse.ArgumentTypeError(f"values must be finite: {text!r}")
    return values  # type: ignore[return-value]


def _band_pair(text: str) -> Tuple[float, float]:
    lo, hi = _float_pair(text)
    if not (math.isfinite(lo) and math.isfinite(hi)):
        raise argparse.ArgumentTypeError(f"band values must be finite: {text!r}")
    if hi <= lo:
        raise argparse.ArgumentTypeError(
            f"flight band is degenerate: MAX must be > MIN, got {text!r}"
        )
    return (lo, hi)


def _positive_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a float: {text!r}")
    if not (math.isfinite(value) and value > 0.0):
        raise argparse.ArgumentTypeError(
            f"must be a finite value > 0, got {value!r}"
        )
    return value


def _nonnegative_float(text: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"not a float: {text!r}")
    if not (math.isfinite(value) and value >= 0.0):
        raise argparse.ArgumentTypeError(
            f"must be a finite value >= 0, got {value!r}"
        )
    return value


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="coverage_eval",
        description=(
            "Band-sliced observed-coverage evaluation of AETHER against a "
            "generated world (OPTIONAL test/demo scaffolding; report-only -- "
            "no pass/fail verdict is ever computed)."
        ),
    )
    sub = parser.add_subparsers(dest="command", required=True)

    ev = sub.add_parser(
        "evaluate",
        help="evaluate snapshot(s) against a generated world's ground truth",
        description=(
            "Rebuild the flown world's model from its generator parameters "
            "(the generator CLI's exact vocabulary), voxelize + flood-fill "
            "the reachable-FREE ground truth, and report band-sliced "
            "observed coverage. Deterministic: identical inputs -> "
            "byte-identical output."
        ),
    )
    ev.add_argument(
        "--seed",
        type=int,
        required=True,
        help="Integer seed of the flown world (aether_gen_seed_<seed>).",
    )
    ev.add_argument(
        "--wall-density",
        type=_density_arg,
        default=DEFAULT_WALL_DENSITY,
        help="Obstacle density in [0, 1]; obstacle count = round(40 * density). "
        f"Default {DEFAULT_WALL_DENSITY}.",
    )
    ev.add_argument(
        "--room-size-range",
        type=_float_pair,
        default=DEFAULT_ROOM_SIZE_RANGE,
        metavar="LO,HI",
        help="Interior square side sampled in [LO, HI] metres. Default "
        f"{DEFAULT_ROOM_SIZE_RANGE[0]:g},{DEFAULT_ROOM_SIZE_RANGE[1]:g}.",
    )
    ev.add_argument(
        "--world-bounds",
        type=_float_pair,
        default=DEFAULT_WORLD_BOUNDS,
        metavar="BX,BY",
        help="Outer extent the perimeter walls fit inside, metres. Default "
        f"{DEFAULT_WORLD_BOUNDS[0]:g},{DEFAULT_WORLD_BOUNDS[1]:g}.",
    )
    ev.add_argument(
        "--ceiling-height",
        type=float,
        default=DEFAULT_CEILING_HEIGHT,
        help=f"Wall + roof height, metres. Default {DEFAULT_CEILING_HEIGHT}.",
    )
    ev.add_argument(
        "--center-clear-radius",
        type=float,
        default=DEFAULT_CENTER_CLEAR_RADIUS,
        help="Keep-clear cylinder radius about the origin, metres. Default "
        f"{DEFAULT_CENTER_CLEAR_RADIUS}.",
    )
    ev.add_argument(
        "--layout",
        choices=list(LAYOUT_CHOICES),
        default=DEFAULT_LAYOUT,
        help=f"World layout ('single' or 'rooms'). Default {DEFAULT_LAYOUT}.",
    )
    ev.add_argument(
        "--hub-half",
        type=float,
        default=DEFAULT_HUB_HALF,
        help="[rooms] Half-extent of the central open hub, metres. Default "
        f"{DEFAULT_HUB_HALF}.",
    )
    ev.add_argument(
        "--doorway-width",
        type=float,
        default=DEFAULT_DOORWAY_WIDTH,
        help="[rooms] Width of each quadrant's doorway, metres. Default "
        f"{DEFAULT_DOORWAY_WIDTH}.",
    )
    ev.add_argument(
        "--snapshot",
        action="append",
        required=True,
        metavar="PATH",
        help="Observed-coverage snapshot file (from bag2snapshot). Repeatable; "
        "multiple snapshots union together (e.g. one per drone). At least "
        "one is required.",
    )
    ev.add_argument(
        "--resolution",
        type=_positive_float,
        default=DEFAULT_RESOLUTION,
        help=f"Lattice resolution, metres. Default {DEFAULT_RESOLUTION}.",
    )
    ev.add_argument(
        "--gain-margin",
        type=_nonnegative_float,
        default=DEFAULT_GAIN_MARGIN,
        help="Gain-band carve margin, metres; band = [flight_min - margin, "
        f"flight_max + margin]. Default {DEFAULT_GAIN_MARGIN} (mirrors the "
        "launch's gain_band_margin_z).",
    )
    ev.add_argument(
        "--flight-band",
        type=_band_pair,
        default=None,
        metavar="MIN,MAX",
        help="Explicit flight band override, metres. Default: the band "
        "source (aether_pilot.altitude when importable, else the pinned "
        "fallback); an override is labeled band_source: override in the "
        "report. Degenerate bands are rejected.",
    )
    ev.add_argument(
        "--frame-offset",
        type=_float_triple,
        default=(0.0, 0.0, 0.0),
        metavar="DX,DY,DZ",
        help="Odom->world frame offset, metres (world = odom + offset). NOT "
        "stable run-to-run: read it from the MAP FRAME banner / gz truth "
        "log for THIS run. Default 0,0,0.",
    )
    ev.add_argument(
        "--seed-point",
        type=_float_triple,
        default=None,
        metavar="X,Y,Z",
        help="Reachability seed point, world frame. Default: "
        "(0, 0, takeoff_alt) with takeoff_alt from the band source. A seed "
        "inside a solid fails loudly.",
    )
    ev.add_argument(
        "--json",
        default=None,
        metavar="PATH",
        help="Also write the report as deterministic JSON to PATH.",
    )

    bag = sub.add_parser(
        "bag2snapshot",
        help="convert a recorded voxel-grid bag topic into a snapshot file",
        description=(
            "Read every message on --topic from a rosbag2 bag, decode the "
            "voxel-grid PointCloud2 cells, and write their union (observed "
            "= ever-present, state = last-seen-wins) as a snapshot file, "
            "keyed on the integer lattice bin so float twins of one cell "
            "across a grid recentre collapse onto the last-in-time state. "
            "Requires a sourced ROS 2 environment; all ROS imports are "
            "lazy inside this subcommand."
        ),
    )
    bag.add_argument(
        "--bag",
        required=True,
        help="Path to the rosbag2 bag directory.",
    )
    bag.add_argument(
        "--topic",
        default=DEFAULT_TOPIC,
        help=f"Voxel-grid PointCloud2 topic. Default {DEFAULT_TOPIC}.",
    )
    bag.add_argument(
        "--output",
        required=True,
        help="Path to write the snapshot file to (parent dirs created).",
    )
    bag.add_argument(
        "--resolution",
        type=_positive_float,
        default=DEFAULT_RESOLUTION,
        help="Lattice resolution recorded in the snapshot header, metres. "
        f"Must match the planner's voxel resolution. Default "
        f"{DEFAULT_RESOLUTION}.",
    )
    return parser


def _cmd_evaluate(parser: argparse.ArgumentParser, args: argparse.Namespace) -> int:
    try:
        model = build_world_model(
            seed=args.seed,
            wall_density=args.wall_density,
            room_size_range=args.room_size_range,
            ceiling_height=args.ceiling_height,
            center_clear_radius=args.center_clear_radius,
            world_bounds=args.world_bounds,
            layout=args.layout,
            hub_half=args.hub_half,
            doorway_width=args.doorway_width,
        )
        band = resolve_band_source(args.flight_band)
        seed_point = (
            args.seed_point
            if args.seed_point is not None
            else (0.0, 0.0, band.takeoff_alt)
        )
        truth = build_ground_truth(
            model, resolution=args.resolution, seed_point=seed_point
        )
        snapshots = []
        for path in args.snapshot:
            with open(path, encoding="utf-8") as fh:
                snapshots.append(
                    parse_snapshot(
                        fh.read(), expected_resolution=args.resolution
                    )
                )
        world_params = {
            "ceiling_height": args.ceiling_height,
            "center_clear_radius": args.center_clear_radius,
            "doorway_width": args.doorway_width,
            "hub_half": args.hub_half,
            "layout": args.layout,
            "room_size_range": list(args.room_size_range),
            "seed": args.seed,
            "wall_density": args.wall_density,
            "world_bounds": list(args.world_bounds),
        }
        report = evaluate_coverage(
            model=model,
            truth=truth,
            band=band,
            margin=args.gain_margin,
            snapshots=snapshots,
            snapshot_labels=args.snapshot,
            frame_offset=args.frame_offset,
            world_params=world_params,
        )
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
        return 2

    sys.stdout.write(render_text(report))
    if args.json:
        parent = os.path.dirname(args.json)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            fh.write(render_json(report))
    return 0


def _cmd_bag2snapshot(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> int:
    # ROS imports stay lazy so `evaluate` and the tests import without ROS.
    try:
        from rclpy.serialization import deserialize_message
        from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
        from sensor_msgs.msg import PointCloud2
    except ImportError as exc:
        parser.error(
            "bag2snapshot needs a sourced ROS 2 environment (rosbag2_py, "
            f"rclpy, sensor_msgs): {exc}"
        )
        return 2

    try:
        reader = SequentialReader()
        reader.open(
            StorageOptions(uri=args.bag, storage_id=""),
            ConverterOptions(
                input_serialization_format="cdr",
                output_serialization_format="cdr",
            ),
        )
        union = LatticeUnion(args.resolution)
        messages = 0
        while reader.has_next():
            topic, raw, _stamp = reader.read_next()
            if topic != args.topic:
                continue
            msg = deserialize_message(raw, PointCloud2)
            offsets = {f.name: f.offset for f in msg.fields}
            for needed in ("x", "y", "z", "rgb"):
                if needed not in offsets:
                    raise ValueError(
                        f"topic {args.topic} message lacks a {needed!r} "
                        "field; not a voxel-grid cloud"
                    )
            points = decode_cloud(
                bytes(msg.data),
                msg.point_step,
                offsets["x"],
                offsets["y"],
                offsets["z"],
                offsets["rgb"],
                msg.width * msg.height,
            )
            union.add_frame(points)
            messages += 1
        if messages == 0:
            raise ValueError(
                f"no messages found on topic {args.topic!r} in bag "
                f"{args.bag!r} (wrong --topic, or the bag list missed the "
                "viz grid?)"
            )
        snap = union.to_snapshot()
        parent = os.path.dirname(args.output)
        if parent:
            os.makedirs(parent, exist_ok=True)
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(serialize_snapshot(snap, source_topic=args.topic))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
        return 2

    # The harness parses this exact line.
    print(f"wrote {args.output} ({union.bins} cells from {messages} messages)")
    return 0


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    if args.command == "evaluate":
        return _cmd_evaluate(parser, args)
    return _cmd_bag2snapshot(parser, args)
