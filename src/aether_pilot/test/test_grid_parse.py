# SPDX-License-Identifier: Apache-2.0
"""Tests grid_parse against a scalar reference built from the safety primitives."""
import math
import struct

import pytest

from aether_pilot.grid_parse import parse_occupied_cells
from aether_pilot.safety import (
    is_occupied_rgb,
    rgb_float_to_uint32,
    world_to_voxel_cell,
)

_RGB_OCCUPIED = 0x00FF0000
_RGB_FREE = 0x0000C800

RES = 0.2  # metres per voxel, same as safety.VOXEL_RESOLUTION


def _pack_points(points, point_step=20, x_off=0, y_off=4, z_off=8, rgb_off=16):
    """Default stride 20 pads 4 bytes at offset 12, so a dense-layout parser fails."""
    data = bytearray(len(points) * point_step)
    for n, (x, y, z, rgb) in enumerate(points):
        base = n * point_step
        struct.pack_into("<f", data, base + x_off, x)
        struct.pack_into("<f", data, base + y_off, y)
        struct.pack_into("<f", data, base + z_off, z)
        struct.pack_into("<I", data, base + rgb_off, rgb)
    return bytes(data)


def _reference_occupied_cells(
    data, point_step, x_off, y_off, z_off, rgb_off, width, resolution
):
    cells = set()
    for n in range(width):
        base = n * point_step
        x = struct.unpack_from("<f", data, base + x_off)[0]
        y = struct.unpack_from("<f", data, base + y_off)[0]
        z = struct.unpack_from("<f", data, base + z_off)[0]
        rgb_f = struct.unpack_from("<f", data, base + rgb_off)[0]
        if not is_occupied_rgb(rgb_float_to_uint32(rgb_f)):
            continue
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            continue
        cells.add(world_to_voxel_cell((x, y, z), resolution))
    return cells


def test_parse_matches_scalar_safety_reference():
    """Cells must be built-in ints: numpy scalars break the safety occupied_cells lookups."""
    points = [
        (1.5, -2.25, 0.125, _RGB_OCCUPIED),
        (-3.75, 0.5, 2.0, _RGB_FREE),
        (0.25, 100.5, -1.5, _RGB_OCCUPIED),
        (0.0, 0.0, 0.0, _RGB_OCCUPIED),
        (-0.1, -0.3, -0.5, _RGB_OCCUPIED),
        (1.0, -1.0, 2.0, _RGB_OCCUPIED),
        (0.2, -0.2, 0.6, _RGB_OCCUPIED),
        (-7.25, -7.25, 1.25, _RGB_FREE),
        (1.51, -2.26, 0.126, _RGB_OCCUPIED),
        (4.0, 4.0, 4.0, _RGB_FREE),
        (-12.5, 3.5, 3.25, _RGB_OCCUPIED),
        (9.75, -0.75, 0.75, _RGB_OCCUPIED),
    ]
    payload = _pack_points(points)
    args = (payload, 20, 0, 4, 8, 16, len(points), RES)

    got = parse_occupied_cells(*args)
    expected = _reference_occupied_cells(*args)

    assert got == expected
    assert expected
    # Points 0 and 8 are the same cell -> 9 OCCUPIED rows, 8 cells.
    assert len(got) == 8
    for cell in got:
        assert len(cell) == 3
        for component in cell:
            assert type(component) is int


def test_free_rgb_never_contributes():
    all_free = _pack_points(
        [
            (1.0, 1.0, 1.0, _RGB_FREE),
            (-2.0, 3.0, 0.5, _RGB_FREE),
            (0.0, 0.0, 0.0, _RGB_FREE),
        ]
    )
    assert parse_occupied_cells(all_free, 20, 0, 4, 8, 16, 3, RES) == set()

    mixed = _pack_points(
        [
            (1.0, 1.0, 1.0, _RGB_FREE),
            (5.0, 5.0, 5.0, _RGB_OCCUPIED),
            (-2.0, -2.0, -2.0, _RGB_FREE),
        ]
    )
    got = parse_occupied_cells(mixed, 20, 0, 4, 8, 16, 3, RES)
    assert got == {(25, 25, 25)}
    assert world_to_voxel_cell((1.0, 1.0, 1.0), RES) not in got
    assert world_to_voxel_cell((-2.0, -2.0, -2.0), RES) not in got


def test_stride_invariance_dense16_vs_padded20():
    points = [
        (1.5, -2.25, 0.125, _RGB_OCCUPIED),
        (-3.75, 0.5, 2.0, _RGB_OCCUPIED),
        (0.25, 100.5, -1.5, _RGB_FREE),
        (-0.6, -0.6, -0.6, _RGB_OCCUPIED),
    ]
    padded = parse_occupied_cells(
        _pack_points(points, 20, 0, 4, 8, 16), 20, 0, 4, 8, 16, 4, RES
    )
    dense = parse_occupied_cells(
        _pack_points(points, 16, 0, 4, 8, 12), 16, 0, 4, 8, 12, 4, RES
    )
    assert padded == dense
    assert len(padded) == 3


def test_nonfinite_coordinates_dropped_not_fatal():
    nan, inf = float("nan"), float("inf")
    points = [
        (1.0, 1.0, 1.0, _RGB_OCCUPIED),
        (nan, 2.0, 2.0, _RGB_OCCUPIED),
        (3.0, inf, 3.0, _RGB_OCCUPIED),
        (4.0, 4.0, -inf, _RGB_OCCUPIED),
        (-1.0, -1.0, -1.0, _RGB_OCCUPIED),
        (nan, nan, nan, _RGB_FREE),
        (2.0, -2.0, 0.5, _RGB_OCCUPIED),
    ]
    payload = _pack_points(points)
    got = parse_occupied_cells(payload, 20, 0, 4, 8, 16, len(points), RES)
    assert got == {(5, 5, 5), (-5, -5, -5), (10, -10, 2)}
    assert got == _reference_occupied_cells(
        payload, 20, 0, 4, 8, 16, len(points), RES
    )


def test_negative_coordinate_floor_not_truncation():
    payload = _pack_points(
        [
            (-0.1, -0.3, -0.5, _RGB_OCCUPIED),
            (-0.75, -1.9, -0.5, _RGB_OCCUPIED),
        ]
    )
    got = parse_occupied_cells(payload, 20, 0, 4, 8, 16, 2, RES)
    assert got == {(-1, -2, -3), (-4, -10, -3)}

    exact = _pack_points(
        [
            (1.0, 2.0, -1.0, _RGB_OCCUPIED),
            (-2.0, 0.0, 4.0, _RGB_OCCUPIED),
        ]
    )
    assert parse_occupied_cells(exact, 20, 0, 4, 8, 16, 2, RES) == {
        (5, 10, -5),
        (-10, 0, 20),
    }

    # float32 -0.2 floors to cell -2, so the sweep checks parity, not decimal values.
    sweep = [-2.0, -1.0, -0.6, -0.4, -0.2, -0.0, 0.0, 0.2, 0.4, 0.6, 1.0, 2.0]
    sweep_payload = _pack_points([(v, v, v, _RGB_OCCUPIED) for v in sweep])
    args = (sweep_payload, 20, 0, 4, 8, 16, len(sweep), RES)
    assert parse_occupied_cells(*args) == _reference_occupied_cells(*args)


def test_empty_cloud_yields_empty_set():
    assert parse_occupied_cells(b"", 20, 0, 4, 8, 16, 0, RES) == set()


def test_malformed_geometry_raises_never_partial():
    short = _pack_points([(1.0, 1.0, 1.0, _RGB_OCCUPIED)])[:-1]
    with pytest.raises(ValueError):
        parse_occupied_cells(short, 20, 0, 4, 8, 16, 1, RES)
    one_point = _pack_points([(1.0, 1.0, 1.0, _RGB_OCCUPIED)])
    with pytest.raises(ValueError):
        parse_occupied_cells(one_point, 20, 0, 4, 8, 16, 3, RES)

    payload = _pack_points([(1.0, 1.0, 1.0, _RGB_OCCUPIED)], 20, 0, 4, 8, 16)
    with pytest.raises(ValueError):
        parse_occupied_cells(payload, 16, 0, 4, 8, 16, 1, RES)
    with pytest.raises(ValueError):
        parse_occupied_cells(payload, 20, 0, 4, 8, 18, 1, RES)


def test_rgb_bit_semantics_parity_with_is_occupied_rgb():
    cases = [
        (_RGB_OCCUPIED, (1.0, 0.0, 0.0), (5, 0, 0)),
        (_RGB_FREE, (2.0, 0.0, 0.0), (10, 0, 0)),
        (0x00FE0000, (3.0, 0.0, 0.0), (15, 0, 0)),
        (0xFFFF0000, (4.0, 0.0, 0.0), (20, 0, 0)),
        (0x7FFF0000, (5.0, 0.0, 0.0), (25, 0, 0)),
    ]
    payload = _pack_points([(x, y, z, rgb) for rgb, (x, y, z), _ in cases])
    got = parse_occupied_cells(payload, 20, 0, 4, 8, 16, len(cases), RES)

    for rgb, _pos, cell in cases:
        assert (cell in got) is is_occupied_rgb(rgb), (
            f"rgb 0x{rgb:08X}: parser says {cell in got}, "
            f"safety.is_occupied_rgb says {is_occupied_rgb(rgb)}"
        )
    assert 0 < len(got) < len(cases)
