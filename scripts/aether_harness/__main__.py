# SPDX-License-Identifier: Apache-2.0
"""Command-line entry point: fly one headless acceptance run."""
from __future__ import annotations

import argparse
import os
import sys

from . import preflight
from .orchestrator import EXIT_INFRA, Harness, HarnessConfig, InfraError

DEFAULT_MAX_FLIGHT_S = 1200.0


def build_parser(ws: str) -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="aether_harness")
    ap.add_argument("--world", default=os.path.join(ws, "worlds", "demo", "seed_42_rooms.sdf"))
    ap.add_argument("--num-drones", type=int, default=1)
    ap.add_argument("--max-flight-s", type=float, default=DEFAULT_MAX_FLIGHT_S)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--no-build", action="store_true")
    ap.add_argument("--radius", type=float, default=2.5)
    ap.add_argument("--spawn-angle", dest="spawn_angle_deg", type=float, default=0.0,
                    help="rigid rotation of the spawn ring about the origin, degrees (0 = the default spawn)")
    ap.add_argument("--swarm-penalty", type=float, default=None)
    ap.add_argument("--px4-dir", default=os.path.expanduser("~/PX4-Autopilot"))
    ap.add_argument("--skip-verdict", action="store_true")
    ap.add_argument("--prearm-settle-s", type=float, default=30.0, help="idle after launch readiness before the EKF gate + arm (operator flights idled minutes)")
    ap.add_argument("--prune-bag", action="store_true", help="delete bag/ after the verdict (snapshot + coverage JSON are kept)")
    ap.add_argument("--free-space-floor-gb", type=float, default=preflight.FREE_SPACE_FLOOR_GB, help="refuse to start below this much free space")
    return ap


def config_from_argv(argv, ws: str) -> HarnessConfig:
    args = build_parser(ws).parse_args(argv)
    return HarnessConfig(
        world=args.world, num_drones=args.num_drones, max_flight_s=args.max_flight_s, run_id=args.run_id, build=not args.no_build,
        radius=args.radius, spawn_angle_deg=args.spawn_angle_deg, swarm_penalty=args.swarm_penalty, ws=ws, px4_dir=args.px4_dir, skip_verdict=args.skip_verdict,
        prearm_settle_s=args.prearm_settle_s, keep_bag=not args.prune_bag, free_space_floor_gb=args.free_space_floor_gb,
        argv=["python3", "-m", "aether_harness", *argv],
    )


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    ws = os.environ.get("AETHER_WS", os.path.expanduser("~/aether_ws"))
    cfg = config_from_argv(argv, ws)
    try:
        h = Harness(cfg)
    except InfraError as exc:
        print(f"INFRA ERROR: {exc}", file=sys.stderr)
        return EXIT_INFRA
    except Exception as exc:  # noqa: BLE001 - construction failures are infra, never a verdict
        print(f"INFRA ERROR (setup): {exc!r}", file=sys.stderr)
        return EXIT_INFRA
    return h.run()


if __name__ == "__main__":
    sys.exit(main())
