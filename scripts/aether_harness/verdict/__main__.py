# SPDX-License-Identifier: Apache-2.0
"""Offline verdict CLI; exits 0 on PASS, 1 on FAIL, 2 on VOID or error."""
from __future__ import annotations

import argparse
import json
import os
import sys

from .verdict import VerdictInputs, compute_verdict, write_verdict


def _triple(text: str):
    parts = [float(v) for v in text.split(",")]
    if len(parts) != 3:
        raise argparse.ArgumentTypeError("expected DX,DY,DZ")
    return tuple(parts)


def manifest_fields(path: str, ns: str) -> dict:
    with open(path) as fh:
        m = json.load(fh)
    end = m.get("end") or {}
    arm = (m.get("arm") or {}).get(ns) or {}
    marks = end.get("px4_log_bytes") or {}
    k = ns.split("_")[-1]
    cfg = m.get("config") or {}
    clouds = end.get("cloud_count") or {}
    return {
        "end_t": end.get("t"),
        "arm_t": arm.get("t"),
        "pxh_log_end_offset": marks.get(f"px4_{k}"),
        "end_reason": end.get("reason"),
        "end_detail": end.get("detail"),
        "rendering": cfg.get("rendering") or m.get("rendering"),
        "cloud_count": clouds.get(ns),
        "spawn_angle_deg": cfg.get("spawn_angle_deg"),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="aether_harness.verdict")
    ap.add_argument("--launch-log", required=True)
    ap.add_argument("--gz-truth", required=True)
    ap.add_argument("--world", required=True)
    ap.add_argument("--bag", default=None)
    ap.add_argument("--pxh-log", default=None)
    ap.add_argument("--out-dir", default=None, help="default: directory of the launch log")
    ap.add_argument("--ns", default="drone_1")
    ap.add_argument("--model", default="x500_depth_1")
    ap.add_argument("--seed", type=int, default=None, help="generator seed; default: derived from the world's <world name> (aether_gen_seed_<N>)")
    ap.add_argument("--layout", default=None, help="generator layout; default: derived from the world's solids (the four pinwheel arms present -> rooms, else single)")
    ap.add_argument("--coverage-json", default=None, help="precomputed coverage_eval JSON (skips the tool)")
    ap.add_argument("--snapshot", default=None, help="existing bag2snapshot output to reuse")
    ap.add_argument("--skip-coverage", action="store_true")
    ap.add_argument("--frame-offset", type=_triple, default=None, help="override DX,DY,DZ (default: measured)")
    ap.add_argument("--end-t", type=float, default=None)
    ap.add_argument("--arm-t", type=float, default=None)
    ap.add_argument("--no-regenerate-check", action="store_true")
    ap.add_argument("--pxh-log-end-offset", type=int, default=None, help="bytes of the PX4 log at flight end (manifest end.px4_log_bytes); lines after it are teardown")
    ap.add_argument("--end-reason", default=None, help="harness end reason (crash / done_held / settled / grounded / cap / never_lifted_off / launch_died)")
    ap.add_argument("--end-detail", default=None)
    ap.add_argument("--rendering", default=None, help="label, e.g. 'headless-rendering (EGL), unvalidated vs GUI flights'")
    ap.add_argument("--manifest", default=None, help="run manifest.json: fills end-t/arm-t/pxh-log-end-offset/end-reason/rendering/cloud-count/spawn-angle when not given explicitly")
    ap.add_argument("--cloud-count", type=int, default=None, help="/cloud messages seen in flight (manifest end.cloud_count); the tf_drops fraction")
    ap.add_argument("--spawn-angle", dest="spawn_angle_deg", type=float, default=None, help="spawn ring rotation (deg), recorded as the variant label")
    args = ap.parse_args(argv)
    out_dir = args.out_dir or os.path.dirname(os.path.abspath(args.launch_log))
    mf = manifest_fields(args.manifest, args.ns) if args.manifest else {}
    pick = lambda name: getattr(args, name) if getattr(args, name) is not None else mf.get(name)  # noqa: E731
    inp = VerdictInputs(
        launch_log=args.launch_log, gz_truth=args.gz_truth, world=args.world, out_dir=out_dir, bag=args.bag, pxh_log=args.pxh_log,
        ns=args.ns, model=args.model, seed=args.seed, layout=args.layout, coverage_json=args.coverage_json, snapshot=args.snapshot,
        skip_coverage=args.skip_coverage, frame_offset=args.frame_offset, end_t=pick("end_t"), arm_t=pick("arm_t"), check_regenerate=not args.no_regenerate_check,
        pxh_log_end_offset=pick("pxh_log_end_offset"), end_reason=pick("end_reason"), end_detail=pick("end_detail"), rendering=pick("rendering"), manifest=args.manifest,
        cloud_count=pick("cloud_count"), spawn_angle_deg=pick("spawn_angle_deg"),
    )
    v = compute_verdict(inp)
    jp, mp = write_verdict(v, out_dir)
    print(open(mp).read())
    print(f"wrote {jp} and {mp}")
    return int(v["exit_code"])


if __name__ == "__main__":
    sys.exit(main())
