# SPDX-License-Identifier: Apache-2.0
"""Tests that the snapshot union and evaluator key cells on the integer lattice bin."""
import math
import struct
import sys
import types

import numpy as np
import pytest

from aether_scenario_gen.coverage_eval.bands import BandSource
from aether_scenario_gen.coverage_eval.cli import main as cli_main
from aether_scenario_gen.coverage_eval.evaluate import evaluate_coverage
from aether_scenario_gen.coverage_eval.ground_truth import build_ground_truth, cell_center
from aether_scenario_gen.coverage_eval.snapshot import (
    STATE_FREE,
    STATE_OCCUPIED,
    LatticeUnion,
    Snapshot,
    count_lattice_twins,
    lattice_center,
    lattice_index,
    parse_snapshot,
    serialize_snapshot,
)
from aether_scenario_gen.world_model import WorldModel

RES = 0.2
_RGB_OCCUPIED = 0x00FF0000
_RGB_FREE = 0x0000C800


def _f32(v: float) -> float:
    return float(np.float32(v))


def _f32_ulp_up(v: float) -> float:
    return float(np.nextafter(np.float32(v), np.float32(np.inf)))


def _viz_center(origin: float, idx: int) -> float:
    """The C++ publisher's float32 arithmetic: origin + (idx + 0.5) * res."""
    return float(np.float32(origin) + (np.float32(idx) + np.float32(0.5)) * np.float32(RES))


def test_L1_union_collapses_ulp_twins_onto_the_last_in_time_state():
    c = _f32(3.3)  # centre of bin 16 at 0.2 m
    twin = _f32_ulp_up(c)
    assert twin != c and abs(twin - c) < 1e-6
    assert lattice_index(c, c, c, RES) == lattice_index(twin, twin, twin, RES) == (16, 16, 16)
    u = LatticeUnion(RES)
    u.add_frame([(c, c, c, STATE_OCCUPIED)])
    u.add_frame([(twin, twin, twin, STATE_FREE)])
    u.add_frame([(c, c, c, STATE_OCCUPIED)])
    assert u.frames == 3 and u.bins == 1
    assert u.state_of((16, 16, 16)) == STATE_OCCUPIED
    snap = u.to_snapshot()
    assert len(snap.cells) == 1 and list(snap.cells.values()) == [STATE_OCCUPIED]
    (x, y, z), = snap.cells
    assert (x, y, z) == lattice_center((16, 16, 16), RES)
    text = serialize_snapshot(snap)
    rows = [ln for ln in text.splitlines() if ln and not ln.startswith("#")]
    assert len(rows) == 1 and rows[0].endswith(",OCCUPIED")
    v = LatticeUnion(RES)
    v.add_frame([(twin, twin, twin, STATE_OCCUPIED)])
    v.add_frame([(c, c, c, STATE_FREE)])
    assert v.bins == 1 and v.state_of((16, 16, 16)) == STATE_FREE
    v.add_frame([(_f32(3.5), c, c, STATE_OCCUPIED)])
    assert v.bins == 2
    with pytest.raises(ValueError):
        v.add_frame([(c, c, c, "MAYBE")])


def test_L2_lattice_index_is_invariant_to_the_publisher_origin_and_round_trips():
    for idx in (-133, -1, 0, 1, 7, 16, 49, 250):
        assert lattice_index(*lattice_center((idx, idx, idx), RES), RES) == (idx, idx, idx)
    origin_a, origin_b = -10.0, -7.4
    for world_idx in (-40, -3, 0, 12, 33):
        va = _viz_center(origin_a, world_idx - round(origin_a / RES))
        vb = _viz_center(origin_b, world_idx - round(origin_b / RES))
        assert lattice_index(va, 0.1, 0.1, RES)[0] == world_idx
        assert lattice_index(vb, 0.1, 0.1, RES)[0] == world_idx
    c = _f32(19.9)
    for k in range(-4, 5):
        p = float(np.float32(c) + np.float32(k) * np.spacing(np.float32(c)))
        assert lattice_index(p, p, p, RES) == (99, 99, 99)


def _hand_world():
    return WorldModel(seed=0, world_name="hand", room_side=4.5, ceiling_height=2.4, world_bounds=(50.0, 50.0),
                      center_clear_radius=0.0, wall_density=0.0, wall_thickness=0.2, obstacles=[], partitions=())


def test_L3_evaluate_refuses_ulp_twin_rows_and_scores_a_lattice_keyed_union():
    model = _hand_world()
    truth = build_ground_truth(model, RES, seed_point=(0.0, 0.0, 1.0))
    band = BandSource(flight_min=0.8, flight_max=1.6, takeoff_alt=1.0, source="test")
    cells = {cell_center(c, RES): STATE_FREE for c in truth.reachable if c[2] == 5}
    canonical = Snapshot(RES, dict(cells))
    ref = evaluate_coverage(model, truth, band, 0.6, [canonical], ["a"])
    assert ref["aggregate"]["covered"] > 0
    twins = dict(cells)
    for (x, y, z) in cells:
        twins[(_f32_ulp_up(_f32(x)), y, z)] = STATE_OCCUPIED
    twin_snap = Snapshot(RES, twins)
    assert count_lattice_twins(twin_snap) == len(cells) and count_lattice_twins(canonical) == 0
    with pytest.raises(ValueError, match="lattice bin"):
        evaluate_coverage(model, truth, band, 0.6, [twin_snap], ["a"])
    u = LatticeUnion(RES)
    u.add_frame([(x, y, z, STATE_FREE) for (x, y, z) in cells])
    u.add_frame([(_f32_ulp_up(_f32(x)), y, z, STATE_OCCUPIED) for (x, y, z) in cells])
    keyed = u.to_snapshot()
    assert len(keyed.cells) == len(cells) and set(keyed.cells.values()) == {STATE_OCCUPIED}
    rep = evaluate_coverage(model, truth, band, 0.6, [keyed], ["a"])
    assert rep["aggregate"] == ref["aggregate"]  # covered = observed in EITHER state
    assert rep["diagnostics"]["covered_but_observed_occupied"] == ref["aggregate"]["covered"]
    back = parse_snapshot(serialize_snapshot(keyed))
    assert evaluate_coverage(model, truth, band, 0.6, [back], ["a"])["aggregate"] == rep["aggregate"]


def _pack(points, point_step=16):
    data = bytearray(len(points) * point_step)
    for n, (x, y, z, rgb) in enumerate(points):
        struct.pack_into("<fffI", data, n * point_step, x, y, z, rgb)
    return bytes(data)


class _Field:
    def __init__(self, name, offset):
        self.name, self.offset = name, offset


class _Cloud:
    fields = [_Field("x", 0), _Field("y", 4), _Field("z", 8), _Field("rgb", 12)]
    point_step = 16
    height = 1

    def __init__(self, points):
        self.width = len(points)
        self.data = _pack(points)


def _install_fake_ros(monkeypatch, frames, topic):
    rclpy = types.ModuleType("rclpy")
    ser = types.ModuleType("rclpy.serialization")
    ser.deserialize_message = lambda raw, _cls: raw
    rclpy.serialization = ser
    rb = types.ModuleType("rosbag2_py")

    class SequentialReader:
        def __init__(self):
            self._i = 0

        def open(self, storage, conv):
            self.storage, self.conv = storage, conv

        def has_next(self):
            return self._i < len(frames)

        def read_next(self):
            f = frames[self._i]
            self._i += 1
            return topic, f, 1000 + self._i

    rb.SequentialReader = SequentialReader
    rb.StorageOptions = lambda uri, storage_id: (uri, storage_id)
    rb.ConverterOptions = lambda input_serialization_format, output_serialization_format: (input_serialization_format, output_serialization_format)
    sm = types.ModuleType("sensor_msgs")
    smm = types.ModuleType("sensor_msgs.msg")
    smm.PointCloud2 = object
    sm.msg = smm
    for name, mod in (("rclpy", rclpy), ("rclpy.serialization", ser), ("rosbag2_py", rb), ("sensor_msgs", sm), ("sensor_msgs.msg", smm)):
        monkeypatch.setitem(sys.modules, name, mod)


def test_L4_bag2snapshot_writes_one_row_per_bin_with_the_last_frame_state(tmp_path, monkeypatch, capsys):
    c = _f32(3.3)
    twin = _f32_ulp_up(c)
    b = _f32(-0.1)
    frames = [
        _Cloud([(c, c, c, _RGB_OCCUPIED)]),
        _Cloud([(twin, twin, twin, _RGB_FREE), (b, b, b, _RGB_FREE)]),
        _Cloud([(c, c, c, _RGB_OCCUPIED)]),
    ]
    topic = "/drone_1/aether/viz/voxel_grid"
    _install_fake_ros(monkeypatch, frames, topic)
    out = tmp_path / "snap.txt"
    rc = cli_main(["bag2snapshot", "--bag", str(tmp_path / "bag"), "--topic", topic, "--output", str(out)])
    assert rc == 0
    assert "(2 cells from 3 messages)" in capsys.readouterr().out
    snap = parse_snapshot(out.read_text(), expected_resolution=RES)
    assert count_lattice_twins(snap) == 0
    assert snap.cells == {lattice_center((16, 16, 16), RES): STATE_OCCUPIED, lattice_center((-1, -1, -1), RES): STATE_FREE}
    _install_fake_ros(monkeypatch, frames, "/other")
    with pytest.raises(SystemExit):
        cli_main(["bag2snapshot", "--bag", str(tmp_path / "bag"), "--topic", topic, "--output", str(tmp_path / "none.txt")])


@pytest.mark.parametrize("offset", [(0.0, 0.1, 0.0), (0.0, 0.0, 0.1), (0.1, 0.1, 0.1), (-2.74, 0.10, -0.00), (0.3, -0.5, 0.7), (0.09, -0.27, -0.01)])
def test_L6_half_cell_frame_offset_keeps_every_observed_cell(offset):
    model = _hand_world()
    truth = build_ground_truth(model, RES, seed_point=(0.0, 0.0, 1.0))
    band = BandSource(flight_min=0.8, flight_max=1.6, takeoff_alt=1.0, source="test")
    rows = {cell_center(c, RES): STATE_FREE for c in truth.reachable if c[2] in (4, 5, 6)}
    snap = Snapshot(RES, rows)
    assert count_lattice_twins(snap) == 0 and len(rows) == 3 * 484
    rep = evaluate_coverage(model, truth, band, 0.6, [snap], ["a"], frame_offset=offset)
    assert rep["diagnostics"]["observed_cell_count"] == len(rows)
    # A point on a cell boundary goes to the upper cell (half-open bins).
    if offset == (0.0, 0.0, 0.1):
        covered_k = {row["k"]: row["covered"] for row in rep["slices"]}
        assert covered_k[4] == 0 and covered_k[5] == 484 and covered_k[6] == 484 and covered_k[7] == 484


def test_L5_resolution_is_validated_and_centres_are_finite():
    with pytest.raises(ValueError):
        LatticeUnion(0.0)
    with pytest.raises(ValueError):
        LatticeUnion(math.inf)
    u = LatticeUnion(0.5)
    u.add_frame([(0.25, -0.25, 1.75, STATE_FREE)])
    assert u.to_snapshot().cells == {(0.25, -0.25, 1.75): STATE_FREE}
