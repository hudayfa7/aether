# SPDX-License-Identifier: Apache-2.0
"""Coverage metric tests; the hand world has 484 free cells per slice, 10 in-band slices."""
import math
import random

from aether_scenario_gen.coverage_eval.bands import BandSource
from aether_scenario_gen.coverage_eval.evaluate import (
    evaluate_coverage,
    render_json,
    render_text,
)
from aether_scenario_gen.coverage_eval.ground_truth import (
    build_ground_truth,
    cell_center,
)
from aether_scenario_gen.coverage_eval.snapshot import (
    STATE_FREE,
    Snapshot,
    parse_snapshot,
    serialize_snapshot,
)
from aether_scenario_gen.world_model import Obstacle, Partition, WorldModel

RES = 0.2
BAND = BandSource(flight_min=0.8, flight_max=1.6, takeoff_alt=1.0, source="test")
MARGIN = 0.6


def _hand_world(obstacles=(), partitions=()):
    return WorldModel(
        seed=0,
        world_name="hand",
        room_side=4.5,
        ceiling_height=2.4,
        world_bounds=(50.0, 50.0),
        center_clear_radius=0.0,
        wall_density=0.0,
        wall_thickness=0.2,
        obstacles=list(obstacles),
        partitions=tuple(partitions),
    )


def _truth(model):
    return build_ground_truth(model, RES, seed_point=(0.0, 0.0, 1.0))


def _rows(truth, ks, state=STATE_FREE, pred=None):
    cells = {}
    for c in truth.reachable:
        if c[2] in ks and (pred is None or pred(c)):
            cells[cell_center(c, RES)] = state
    return cells


def _numbers(report):
    return {
        "aggregate": report["aggregate"],
        "slices": report["slices"],
        "groups": report["groups"],
        "secondary": report["secondary_observed_free_only"],
        "diagnostics": report["diagnostics"],
    }


def test_slice_prefix_observation_yields_exact_fractions():
    model = _hand_world()
    truth = _truth(model)
    snap = Snapshot(RES, _rows(truth, {1, 2, 3, 4}))
    report = evaluate_coverage(model, truth, BAND, MARGIN, [snap], ["a"])
    assert report["aggregate"] == {
        "covered": 1936,
        "denominator": 4840,
        "pct": "40.00",
    }
    for row in report["slices"]:
        if row["k"] in (1, 2, 3, 4):
            assert (row["denominator"], row["pct"]) == (484, "100.00")
        else:
            assert row["covered"] == 0 and row["pct"] == "0.00"


def test_out_of_band_observed_never_counts():
    model = _hand_world()
    truth = _truth(model)
    base_cells = _rows(truth, {1, 2, 3, 4})
    extra_cells = dict(base_cells)
    extra_cells[(0.1, 0.1, 0.1)] = STATE_FREE  # in-interior, below band_min
    extra_cells[(0.5, 0.5, 2.5)] = STATE_FREE
    extra_cells[(0.5, 0.5, -0.3)] = STATE_FREE
    r_base = evaluate_coverage(
        model, truth, BAND, MARGIN, [Snapshot(RES, base_cells)], ["a"]
    )
    r_extra = evaluate_coverage(
        model, truth, BAND, MARGIN, [Snapshot(RES, extra_cells)], ["a"]
    )
    assert r_extra["aggregate"] == r_base["aggregate"]
    assert r_extra["slices"] == r_base["slices"]
    assert r_extra["groups"] == r_base["groups"]
    assert r_extra["diagnostics"]["observed_cell_count"] == 1936 + 3
    assert r_extra["diagnostics"]["observed_outside_interior"] == 2


def test_observed_outside_truth_excluded_and_diagnosed():
    box = Obstacle(
        kind="box",
        x=0.0,
        y=0.0,
        radius=math.hypot(0.45, 0.45),
        half_x=0.45,
        half_y=0.45,
        height=1.0,
    )
    model = _hand_world(obstacles=[box])
    truth = build_ground_truth(model, RES, seed_point=(0.0, 0.0, 1.5))
    snap = Snapshot(
        RES,
        {
            (0.1, 0.1, 0.5): STATE_FREE,  # inside the box solid (in-band z)
            (0.5, 0.5, 2.5): STATE_FREE,
        },
    )
    report = evaluate_coverage(model, truth, BAND, MARGIN, [snap], ["a"])
    assert report["aggregate"]["covered"] == 0
    assert report["diagnostics"]["observed_free_in_solid"] == 1
    assert report["diagnostics"]["observed_outside_interior"] == 1
    assert report["diagnostics"]["observed_cell_count"] == 2


def test_per_slice_and_group_partition_sums_to_aggregate():
    model = _hand_world()
    truth = _truth(model)
    snap = Snapshot(RES, _rows(truth, {1, 2, 3, 4, 5}))
    report = evaluate_coverage(model, truth, BAND, MARGIN, [snap], ["a"])
    slices = report["slices"]
    assert sum(r["denominator"] for r in slices) == report["aggregate"]["denominator"]
    assert sum(r["covered"] for r in slices) == report["aggregate"]["covered"]
    groups = report["groups"]
    assert groups["below_flight_floor"] == {
        "covered": 1452,
        "denominator": 1452,
        "pct": "100.00",
    }
    assert groups["flight_band"] == {
        "covered": 968,
        "denominator": 1936,
        "pct": "50.00",
    }
    assert groups["above_ceiling_margin"] == {
        "covered": 0,
        "denominator": 1452,
        "pct": "0.00",
    }
    assert sum(g["denominator"] for g in groups.values()) == 4840
    assert sum(g["covered"] for g in groups.values()) == 2420
    for row in slices:
        center = (row["k"] + 0.5) * RES
        if center < BAND.flight_min:
            assert row["group"] == "below_flight_floor"
        elif center <= BAND.flight_max:
            assert row["group"] == "flight_band"
        else:
            assert row["group"] == "above_ceiling_margin"


def test_unreachable_free_in_neither_denominator_nor_numerator():
    ring = (
        Partition("ring_w", 0.45, 0.95, 0.2, 1.2),
        Partition("ring_e", 1.45, 0.95, 0.2, 1.2),
        Partition("ring_s", 0.95, 0.45, 1.2, 0.2),
        Partition("ring_n", 0.95, 1.45, 1.2, 0.2),
    )
    model = _hand_world(partitions=ring)
    truth = _truth(model)
    # 448 reachable cells per in-band slice (484 - 20 ring - 16 pocket).
    base_cells = _rows(truth, {4})
    pocket_cells = dict(base_cells)
    for i in (3, 4, 5, 6):
        for j in (3, 4, 5, 6):
            pocket_cells[cell_center((i, j, 4), RES)] = STATE_FREE
    r_base = evaluate_coverage(
        model, truth, BAND, MARGIN, [Snapshot(RES, base_cells)], ["a"]
    )
    r_pocket = evaluate_coverage(
        model, truth, BAND, MARGIN, [Snapshot(RES, pocket_cells)], ["a"]
    )
    assert r_base["aggregate"]["denominator"] == 4480
    assert r_pocket["aggregate"] == r_base["aggregate"]
    assert r_pocket["slices"] == r_base["slices"]
    assert r_pocket["groups"] == r_base["groups"]


def test_multi_snapshot_union_coverage():
    model = _hand_world()
    truth = _truth(model)
    ks = set(range(1, 11))
    west = _rows(truth, ks, pred=lambda c: (c[0] + 0.5) * RES < 0.0)
    east = _rows(truth, ks, pred=lambda c: (c[0] + 0.5) * RES > 0.0)
    both = dict(west)
    both.update(east)
    r_split = evaluate_coverage(
        model,
        truth,
        BAND,
        MARGIN,
        [Snapshot(RES, west), Snapshot(RES, east)],
        ["west", "east"],
    )
    r_concat = evaluate_coverage(
        model, truth, BAND, MARGIN, [Snapshot(RES, both)], ["all"]
    )
    assert r_split["aggregate"] == {
        "covered": 4840,
        "denominator": 4840,
        "pct": "100.00",
    }
    assert _numbers(r_split) == _numbers(r_concat)


def test_frame_offset_involution():
    model = _hand_world()
    truth = _truth(model)
    world_cells = _rows(truth, {1, 2, 3, 4})
    r_base = evaluate_coverage(
        model, truth, BAND, MARGIN, [Snapshot(RES, world_cells)], ["a"]
    )
    d = (-2.4, -0.3, 0.08)
    odom_cells = {
        (x - d[0], y - d[1], z - d[2]): state
        for (x, y, z), state in world_cells.items()
    }
    r_shift = evaluate_coverage(
        model,
        truth,
        BAND,
        MARGIN,
        [Snapshot(RES, odom_cells)],
        ["a"],
        frame_offset=d,
    )
    a = dict(r_base)
    b = dict(r_shift)
    assert a.pop("offset") == [0.0, 0.0, 0.0]
    assert b.pop("offset") == list(d)
    assert a == b


def test_report_determinism_byte_identical():
    model = _hand_world()
    truth = _truth(model)
    text_a = serialize_snapshot(Snapshot(RES, _rows(truth, {1, 2, 3, 4})))
    text_b = serialize_snapshot(Snapshot(RES, _rows(truth, {3, 4, 5, 6})))

    def shuffled(text, seed):
        lines = text.splitlines()
        head = [ln for ln in lines if ln.startswith("#")]
        rows = [ln for ln in lines if ln and not ln.startswith("#")]
        random.Random(seed).shuffle(rows)
        return "\n".join(head + rows) + "\n"

    def run(texts, labels):
        snaps = [parse_snapshot(t, expected_resolution=RES) for t in texts]
        report = evaluate_coverage(model, truth, BAND, MARGIN, snaps, labels)
        return render_text(report), render_json(report)

    t1, j1 = run([text_a, text_b], ["a", "b"])
    t2, j2 = run([shuffled(text_b, 7), shuffled(text_a, 13)], ["b", "a"])
    t3, j3 = run([text_a, text_b], ["a", "b"])
    assert (t1, j1) == (t2, j2)
    assert (t1, j1) == (t3, j3)


def test_report_carries_band_qualification_and_boundary_labels():
    model = _hand_world()
    truth = _truth(model)
    snap = Snapshot(RES, _rows(truth, {1, 2, 3, 4}))
    report = evaluate_coverage(model, truth, BAND, MARGIN, [snap], ["a"])
    band = report["band"]
    band_min, band_max = band["band_min"], band["band_max"]
    assert band["band_source"] == "test"
    assert band["margin"] == MARGIN
    assert band["flight_min"] == BAND.flight_min
    assert band["flight_max"] == BAND.flight_max
    assert report["resolution"] == RES
    assert report["offset"] == [0.0, 0.0, 0.0]
    text = render_text(report)
    assert "band-qualified coverage 40.00%" in text
    assert f"cell-center z in [{band_min!r}, {band_max!r}]" in text
    assert "(band_source: test)" in text
    assert "volumetric half of acceptance only" in text
    assert "DONE with retired==0 is a separate log read, not computed here" in text
    assert "band-qualified coverage" in report["labels"]["headline"]
    assert "DONE with retired==0" in report["labels"]["boundary"]
