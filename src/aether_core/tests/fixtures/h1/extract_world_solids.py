#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import json
import math
import os
import struct
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(HERE, "..", "..", "..", "..", ".."))
for sub in ("scripts", "src/aether_scenario_gen"):
    p = os.path.join(WS, sub)
    if p not in sys.path:
        sys.path.insert(0, p)

from aether_harness import done_reachability as DR  # noqa: E402
from aether_scenario_gen.world_model import build_world_model  # noqa: E402

SCHEMA = "aether-world-solids/1"


def fnv1a64(data: bytes) -> int:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    return h


def q4(v: float) -> bytes:
    return struct.pack("<q", int(math.floor(v * 1e4 + 0.5)))


def checksum(boxes, cylinders, floor_z) -> str:
    out = bytearray(b"S")
    for b in boxes:
        for v in b:
            out += q4(v)
    out += b"C"
    for c in cylinders:
        for v in c:
            out += q4(v)
    out += q4(floor_z)
    return f"{fnv1a64(bytes(out)):016x}"


def main() -> int:
    model = build_world_model(seed=42, layout="rooms")
    s = DR.solids_from_model(model)
    boxes = [[round(float(v), 6) for v in b] for b in s.boxes]
    cylinders = [[round(float(v), 6) for v in c] for c in s.cylinders]
    fx = {
        "schema": SCHEMA,
        "world": getattr(model, "world_name", "?"),
        "frame": "world",
        "note": ("done_reachability.solids_from_model(build_world_model(seed=42, layout='rooms')): boxes (xmin, xmax, "
                 "ymin, ymax, zmin, zmax), cylinders (cx, cy, r, zmin, zmax), floor z"),
        "boxes": boxes,
        "cylinders": cylinders,
        "floor_z": float(s.floor_z),
    }
    fx["fnv1a64"] = checksum(boxes, cylinders, fx["floor_z"])
    path = os.path.join(HERE, "seed42_solids.json")
    with open(path, "w") as fh:
        json.dump(fx, fh, indent=1)
        fh.write("\n")
    print(f"wrote {path}: {len(boxes)} boxes, {len(cylinders)} cylinders, fnv1a64 {fx['fnv1a64']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
