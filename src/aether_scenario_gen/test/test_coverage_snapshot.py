# SPDX-License-Identifier: Apache-2.0
import struct

import pytest

from aether_scenario_gen.coverage_eval.snapshot import (
    STATE_FREE,
    STATE_OCCUPIED,
    Snapshot,
    decode_cloud,
    merge_snapshots,
    parse_snapshot,
    serialize_snapshot,
)

# Packed-rgb palette the C++ exploration node publishes.
_RGB_OCCUPIED = 0x00FF0000
_RGB_FREE = 0x0000C800


def _pack_points(points, point_step=20, x_off=0, y_off=4, z_off=8, rgb_off=16):
    """Pack (x, y, z, rgb) tuples; the padded 20-byte default stride catches offset bugs."""
    data = bytearray(len(points) * point_step)
    for n, (x, y, z, rgb) in enumerate(points):
        base = n * point_step
        struct.pack_into("<f", data, base + x_off, x)
        struct.pack_into("<f", data, base + y_off, y)
        struct.pack_into("<f", data, base + z_off, z)
        struct.pack_into("<I", data, base + rgb_off, rgb)
    return bytes(data)


def test_snapshot_round_trip_involution():
    snap = Snapshot(
        resolution=0.2,
        cells={
            (0.1, -2.3, 1.1): STATE_FREE,
            (-15.7, 0.30000000000000004, 4.5): STATE_OCCUPIED,
            (3.3, 3.3, 0.1): STATE_FREE,
        },
    )
    parsed = parse_snapshot(serialize_snapshot(snap))
    assert parsed.resolution == snap.resolution
    assert parsed.cells == snap.cells


def test_cloud_decoder_exact_cells_and_states():
    payload = _pack_points(
        [
            (1.5, -2.25, 0.125, _RGB_OCCUPIED),
            (-3.75, 0.5, 2.0, _RGB_FREE),
            (0.25, 100.5, -1.5, _RGB_FREE),
        ]
    )
    got = decode_cloud(payload, 20, 0, 4, 8, 16, 3)
    assert got == [
        (1.5, -2.25, 0.125, STATE_OCCUPIED),
        (-3.75, 0.5, 2.0, STATE_FREE),
        (0.25, 100.5, -1.5, STATE_FREE),
    ]


def test_cloud_decoder_rejects_unknown_rgb():
    payload = _pack_points([(1.0, 1.0, 1.0, 0x0000FF00)])
    with pytest.raises(ValueError):
        decode_cloud(payload, 20, 0, 4, 8, 16, 1)


def test_union_merge_idempotent_and_monotone():
    a = Snapshot(0.2, {(0.1, 0.1, 0.1): STATE_FREE})
    b = Snapshot(0.2, {(0.3, 0.1, 0.1): STATE_OCCUPIED})
    once = merge_snapshots([a, b])
    twice = merge_snapshots([a, b, b])
    assert once.cells == twice.cells
    grown = merge_snapshots([a, b, Snapshot(0.2, {(0.5, 0.5, 0.5): STATE_FREE})])
    assert set(once.cells) <= set(grown.cells)


def test_union_last_seen_state_wins():
    cell = (0.1, 0.1, 0.1)
    free_snap = Snapshot(0.2, {cell: STATE_FREE})
    occ_snap = Snapshot(0.2, {cell: STATE_OCCUPIED})
    assert merge_snapshots([free_snap, occ_snap]).cells[cell] == STATE_OCCUPIED
    assert merge_snapshots([occ_snap, free_snap]).cells[cell] == STATE_FREE
    assert set(merge_snapshots([free_snap, occ_snap]).cells) == {cell}


def test_snapshot_parser_rejects_unknown_version_and_resolution_mismatch():
    with pytest.raises(ValueError):
        parse_snapshot("# aether-coverage-snapshot v2\n# resolution: 0.2\n")
    good = "# aether-coverage-snapshot v1\n# resolution: 0.4\n0.2,0.2,0.2,FREE\n"
    parsed = parse_snapshot(good)
    assert parsed.resolution == 0.4
    with pytest.raises(ValueError):
        parse_snapshot(good, expected_resolution=0.2)
