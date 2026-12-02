# SPDX-License-Identifier: Apache-2.0
"""Band-sliced coverage metric and its deterministic text and JSON reports."""
import json
import math
from collections import Counter
from typing import Dict, List, Optional, Sequence, Tuple

from ..world_model import WorldModel
from .bands import BandSource, gain_band
from .ground_truth import GroundTruth, cell_center, cell_of, point_in_interior, point_in_solid
from .snapshot import (
    STATE_FREE,
    STATE_OCCUPIED,
    Snapshot,
    count_lattice_twins,
    merge_snapshots,
    serialize_snapshot,
)


# Puts a point exactly on a bin boundary into the upper cell, so binning is deterministic.
BIN_TIE_BREAK_M = 1e-5


def _pct(covered: int, denominator: int) -> str:
    if denominator == 0:
        return "0.00"
    return f"{100.0 * covered / denominator:.2f}"


def _slice_k_range(band_min: float, band_max: float, resolution: float) -> Tuple[int, int]:
    """Rounds to 9 dp first so float dust (4.4/0.2 = 21.999...) cannot drop a boundary slice."""
    k_lo = math.floor(round(band_min / resolution, 9))
    k_hi = math.floor(round(band_max / resolution, 9))
    return k_lo, k_hi


def evaluate_coverage(
    model: WorldModel,
    truth: GroundTruth,
    band: BandSource,
    margin: float,
    snapshots: Sequence[Snapshot],
    snapshot_labels: Sequence[str] = (),
    frame_offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    world_params: Optional[Dict[str, object]] = None,
) -> Dict[str, object]:
    """frame_offset is (dx, dy, dz) with world = odom + offset."""
    resolution = truth.resolution
    for snap in snapshots:
        if snap.resolution != resolution:
            raise ValueError(
                f"snapshot resolution {snap.resolution!r} does not match the "
                f"ground-truth resolution {resolution!r}"
            )
    band_min, band_max = gain_band(band.flight_min, band.flight_max, margin)

    if snapshots:
        ordered = sorted(snapshots, key=serialize_snapshot)
        merged = merge_snapshots(ordered)
    else:
        merged = Snapshot(resolution=resolution, cells={})

    twins = count_lattice_twins(merged)
    if twins:
        raise ValueError(
            f"snapshot union carries {twins} row(s) sharing a lattice bin "
            "with another row (float twins across a grid recentre): the "
            "last-in-time state is unrecoverable from a coordinate-sorted "
            "file -- regenerate the snapshot with the lattice-keyed "
            "bag2snapshot"
        )

    dx, dy, dz = frame_offset
    eps = BIN_TIE_BREAK_M
    observed: Dict[Tuple[int, int, int], str] = {}
    for (x, y, z), state in sorted(merged.cells.items()):
        cell = cell_of(x + dx + eps, y + dy + eps, z + dz + eps, resolution)
        observed[cell] = state

    denominator_cells = {
        c
        for c in truth.reachable
        if band_min <= (c[2] + 0.5) * resolution <= band_max
    }
    covered_cells = denominator_cells & observed.keys()

    den_by_k = Counter(c[2] for c in denominator_cells)
    num_by_k = Counter(c[2] for c in covered_cells)

    k_lo, k_hi = _slice_k_range(band_min, band_max, resolution)
    if den_by_k:
        k_lo = min(k_lo, min(den_by_k))
        k_hi = max(k_hi, max(den_by_k))

    slices: List[Dict[str, object]] = []
    group_totals = {
        "below_flight_floor": [0, 0],
        "flight_band": [0, 0],
        "above_ceiling_margin": [0, 0],
    }
    for k in range(k_lo, k_hi + 1):
        den_k = den_by_k.get(k, 0)
        num_k = num_by_k.get(k, 0)
        center_z = (k + 0.5) * resolution
        if center_z < band.flight_min:
            group = "below_flight_floor"
        elif center_z <= band.flight_max:
            group = "flight_band"
        else:
            group = "above_ceiling_margin"
        group_totals[group][0] += den_k
        group_totals[group][1] += num_k
        slices.append(
            {
                "covered": num_k,
                "denominator": den_k,
                "group": group,
                "k": k,
                "pct": _pct(num_k, den_k),
                "z_hi": f"{(k + 1) * resolution:.3f}",
                "z_lo": f"{k * resolution:.3f}",
            }
        )

    observed_free_in_solid = 0
    observed_outside_interior = 0
    for cell, state in observed.items():
        cx, cy, cz = cell_center(cell, resolution)
        if state == STATE_FREE and point_in_solid(model, cx, cy, cz):
            observed_free_in_solid += 1
        if not point_in_interior(model, cx, cy, cz):
            observed_outside_interior += 1
    covered_but_occupied = sum(
        1 for c in covered_cells if observed[c] == STATE_OCCUPIED
    )
    covered_free_only = sum(
        1 for c in covered_cells if observed[c] == STATE_FREE
    )

    n_den = len(denominator_cells)
    n_cov = len(covered_cells)

    headline = (
        f"band-qualified coverage {_pct(n_cov, n_den)}% -- {n_cov}/{n_den} "
        f"reachable-FREE cells with cell-center z in [{band_min!r}, "
        f"{band_max!r}] (band_source: {band.source})."
    )
    boundary = (
        "this number is the volumetric half of acceptance only -- DONE with "
        "retired==0 is a separate log read, not computed here."
    )

    world: Dict[str, object] = {
        "room_side": model.room_side,
        "world_name": model.world_name,
    }
    if world_params:
        world.update(world_params)

    return {
        "aggregate": {
            "covered": n_cov,
            "denominator": n_den,
            "pct": _pct(n_cov, n_den),
        },
        "band": {
            "band_max": band_max,
            "band_min": band_min,
            "band_source": band.source,
            "flight_max": band.flight_max,
            "flight_min": band.flight_min,
            "margin": margin,
        },
        "diagnostics": {
            "covered_but_observed_occupied": covered_but_occupied,
            "observed_cell_count": len(observed),
            "observed_free_in_solid": observed_free_in_solid,
            "observed_outside_interior": observed_outside_interior,
        },
        "groups": {
            name: {
                "covered": cov,
                "denominator": den,
                "pct": _pct(cov, den),
            }
            for name, (den, cov) in group_totals.items()
        },
        "labels": {"boundary": boundary, "headline": headline},
        "offset": [dx, dy, dz],
        "resolution": resolution,
        "secondary_observed_free_only": {
            "covered": covered_free_only,
            "denominator": n_den,
            "pct": _pct(covered_free_only, n_den),
        },
        "seed_cell": list(truth.seed_cell),
        "slices": slices,
        "snapshots": sorted(snapshot_labels),
        "world": world,
    }


def render_json(report: Dict[str, object]) -> str:
    return json.dumps(report, indent=2, sort_keys=True) + "\n"


def render_text(report: Dict[str, object]) -> str:
    band = report["band"]
    diag = report["diagnostics"]
    sec = report["secondary_observed_free_only"]
    labels = report["labels"]
    offset = report["offset"]
    world = dict(report["world"])
    world_name = world.pop("world_name")

    lines: List[str] = []
    lines.append("aether coverage_eval report (band-sliced, report-only)")
    lines.append("=" * 54)
    lines.append(f"world: {world_name}")
    lines.append(
        "world params: "
        + ", ".join(f"{k}={v!r}" for k, v in sorted(world.items()))
    )
    lines.append(f"resolution: {report['resolution']!r} m")
    lines.append(
        "frame offset (world = odom + offset): "
        f"({offset[0]!r}, {offset[1]!r}, {offset[2]!r})"
    )
    lines.append("snapshots: " + (", ".join(report["snapshots"]) or "<none>"))
    lines.append(
        f"gain band: [{band['band_min']!r}, {band['band_max']!r}]  "
        f"(flight [{band['flight_min']!r}, {band['flight_max']!r}], "
        f"margin {band['margin']!r}, band_source: {band['band_source']})"
    )
    seed = report["seed_cell"]
    lines.append(f"seed cell: ({seed[0]}, {seed[1]}, {seed[2]})")
    lines.append("")
    lines.append(f"HEADLINE: {labels['headline']}")
    lines.append(f"NOTE: {labels['boundary']}")
    lines.append("")
    lines.append("per-slice coverage (one row per z slice intersecting the band):")
    for row in report["slices"]:
        lines.append(
            f"  k={row['k']} z=[{row['z_lo']},{row['z_hi']}) "
            f"den={row['denominator']} cov={row['covered']} pct={row['pct']}"
        )
    lines.append(
        "band groups (slice-center split at "
        f"flight_min={band['flight_min']!r} / flight_max={band['flight_max']!r}):"
    )
    groups = report["groups"]
    group_rows = (
        (
            "below-flight-floor",
            f"[{band['band_min']!r}, {band['flight_min']!r})",
            groups["below_flight_floor"],
        ),
        (
            "flight-band",
            f"[{band['flight_min']!r}, {band['flight_max']!r}]",
            groups["flight_band"],
        ),
        (
            "above-ceiling-margin",
            f"({band['flight_max']!r}, {band['band_max']!r}]",
            groups["above_ceiling_margin"],
        ),
    )
    for name, span, g in group_rows:
        lines.append(
            f"  {name} {span}: den={g['denominator']} cov={g['covered']} "
            f"pct={g['pct']}"
        )
    lines.append(
        f"secondary (stricter, observed-FREE-only): cov={sec['covered']} "
        f"pct={sec['pct']}"
    )
    lines.append("diagnostics:")
    lines.append(
        f"  observed cells (union, world frame): {diag['observed_cell_count']}"
    )
    lines.append(
        "  observed FREE inside GT solid (frame sanity): "
        f"{diag['observed_free_in_solid']}"
    )
    lines.append(
        f"  observed outside interior: {diag['observed_outside_interior']}"
    )
    lines.append(
        "  covered but observed OCCUPIED (misclassification): "
        f"{diag['covered_but_observed_occupied']}"
    )
    return "\n".join(lines) + "\n"
