# SPDX-License-Identifier: Apache-2.0
"""Vectorised parsing of voxel-grid PointCloud2 payloads into occupied cells."""
from typing import Set, Tuple

import numpy as np


Cell = Tuple[int, int, int]

# Must equal the occupied red byte in safety.py.
_OCCUPIED_RED_BYTE = 255


def parse_occupied_cells(
    data,
    point_step: int,
    x_off: int,
    y_off: int,
    z_off: int,
    rgb_off: int,
    width: int,
    resolution: float,
) -> Set[Cell]:
    dtype = np.dtype(
        {
            "names": ["x", "y", "z", "rgb"],
            "formats": ["<f4", "<f4", "<f4", "<u4"],
            "offsets": [x_off, y_off, z_off, rgb_off],
            "itemsize": point_step,
        }
    )
    points = np.frombuffer(data, dtype=dtype, count=width)

    occupied = ((points["rgb"] >> 16) & 0xFF) == _OCCUPIED_RED_BYTE
    xs = points["x"][occupied]
    ys = points["y"][occupied]
    zs = points["z"][occupied]

    finite = np.isfinite(xs) & np.isfinite(ys) & np.isfinite(zs)
    # float64 before dividing, so cell boundaries match safety.world_to_voxel_cell.
    xs = xs[finite].astype(np.float64)
    ys = ys[finite].astype(np.float64)
    zs = zs[finite].astype(np.float64)

    ix = np.floor(xs / resolution).astype(np.int64)
    iy = np.floor(ys / resolution).astype(np.int64)
    iz = np.floor(zs / resolution).astype(np.int64)

    return set(zip(ix.tolist(), iy.tolist(), iz.tolist()))
