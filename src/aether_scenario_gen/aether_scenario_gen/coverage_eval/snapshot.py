# SPDX-License-Identifier: Apache-2.0
"""Observed-coverage snapshots: text format, lattice-keyed union and PointCloud2 decoding."""
import math
import struct
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

STATE_FREE = "FREE"
STATE_OCCUPIED = "OCCUPIED"
_STATES = (STATE_FREE, STATE_OCCUPIED)

SNAPSHOT_HEADER_V1 = "# aether-coverage-snapshot v1"
_RESOLUTION_PREFIX = "# resolution:"

# Exact packed rgb of the C++ viz publisher; any other value raises, never misclassifies.
_RGB_OCCUPIED = 0x00FF0000
_RGB_FREE = 0x0000C800


@dataclass
class Snapshot:
    resolution: float
    cells: Dict[Tuple[float, float, float], str] = field(default_factory=dict)


def serialize_snapshot(
    snapshot: Snapshot, source_topic: Optional[str] = None
) -> str:
    lines: List[str] = [SNAPSHOT_HEADER_V1, f"# resolution: {snapshot.resolution!r}"]
    if source_topic is not None:
        lines.append(f"# source_topic: {source_topic}")
    for (x, y, z), state in sorted(snapshot.cells.items()):
        lines.append(f"{x!r},{y!r},{z!r},{state}")
    return "\n".join(lines) + "\n"


def parse_snapshot(
    text: str, expected_resolution: Optional[float] = None
) -> Snapshot:
    lines = text.splitlines()
    if not lines or lines[0].strip() != SNAPSHOT_HEADER_V1:
        got = lines[0].strip() if lines else "<empty>"
        raise ValueError(
            f"not an aether-coverage-snapshot v1 file (first line {got!r}; "
            f"expected {SNAPSHOT_HEADER_V1!r})"
        )
    resolution: Optional[float] = None
    cells: Dict[Tuple[float, float, float], str] = {}
    for raw in lines[1:]:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("#"):
            if line.startswith(_RESOLUTION_PREFIX):
                try:
                    resolution = float(line[len(_RESOLUTION_PREFIX):].strip())
                except ValueError:
                    raise ValueError(f"malformed resolution header: {line!r}")
            continue
        parts = line.split(",")
        if len(parts) != 4:
            raise ValueError(
                f"malformed snapshot row (need x,y,z,state): {line!r}"
            )
        try:
            x = float(parts[0])
            y = float(parts[1])
            z = float(parts[2])
        except ValueError:
            raise ValueError(f"non-float coordinate in row: {line!r}")
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError(f"non-finite coordinate in row: {line!r}")
        state = parts[3]
        if state not in _STATES:
            raise ValueError(
                f"unknown state {state!r} in row {line!r} "
                f"(expected one of {_STATES})"
            )
        cells[(x, y, z)] = state
    if resolution is None:
        raise ValueError("missing mandatory '# resolution:' header")
    if expected_resolution is not None and resolution != expected_resolution:
        raise ValueError(
            f"snapshot resolution {resolution!r} does not match the "
            f"evaluation resolution {expected_resolution!r}"
        )
    return Snapshot(resolution=resolution, cells=cells)


LatticeIndex = Tuple[int, int, int]


def lattice_index(x: float, y: float, z: float, resolution: float) -> LatticeIndex:
    return (
        int(round(x / resolution - 0.5)),
        int(round(y / resolution - 0.5)),
        int(round(z / resolution - 0.5)),
    )


def lattice_center(index: LatticeIndex, resolution: float) -> Tuple[float, float, float]:
    return (
        (index[0] + 0.5) * resolution,
        (index[1] + 0.5) * resolution,
        (index[2] + 0.5) * resolution,
    )


class LatticeUnion:
    """Union keyed on lattice bin so float twins collapse; add frames in time order."""

    def __init__(self, resolution: float) -> None:
        if not (math.isfinite(resolution) and resolution > 0.0):
            raise ValueError(f"resolution must be a finite value > 0, got {resolution!r}")
        self.resolution = resolution
        self._states: Dict[LatticeIndex, str] = {}
        self.frames = 0

    def add_frame(self, points: Iterable[Tuple[float, float, float, str]]) -> None:
        res = self.resolution
        states = self._states
        for x, y, z, state in points:
            if state not in _STATES:
                raise ValueError(f"unknown state {state!r} (expected one of {_STATES})")
            states[lattice_index(x, y, z, res)] = state
        self.frames += 1

    @property
    def bins(self) -> int:
        return len(self._states)

    def state_of(self, index: LatticeIndex) -> Optional[str]:
        return self._states.get(index)

    def to_snapshot(self) -> Snapshot:
        res = self.resolution
        return Snapshot(
            resolution=res,
            cells={lattice_center(idx, res): st for idx, st in self._states.items()},
        )


LATTICE_TWIN_EPS_M = 1e-4


def count_lattice_twins(snapshot: Snapshot, eps: float = LATTICE_TWIN_EPS_M) -> int:
    seen: Dict[LatticeIndex, List[Tuple[float, float, float]]] = {}
    twins = 0
    for (x, y, z) in snapshot.cells:
        idx = lattice_index(x, y, z, snapshot.resolution)
        members = seen.setdefault(idx, [])
        if any(abs(x - mx) <= eps and abs(y - my) <= eps and abs(z - mz) <= eps for (mx, my, mz) in members):
            twins += 1
        else:
            members.append((x, y, z))
    return twins


def merge_snapshots(snapshots: Sequence[Snapshot]) -> Snapshot:
    if not snapshots:
        raise ValueError("merge_snapshots needs at least one snapshot")
    resolution = snapshots[0].resolution
    for snap in snapshots[1:]:
        if snap.resolution != resolution:
            raise ValueError(
                f"cannot merge snapshots of differing resolutions "
                f"({snap.resolution!r} vs {resolution!r})"
            )
    cells: Dict[Tuple[float, float, float], str] = {}
    for snap in snapshots:
        cells.update(snap.cells)
    return Snapshot(resolution=resolution, cells=cells)


def decode_cloud(
    data: bytes,
    point_step: int,
    x_off: int,
    y_off: int,
    z_off: int,
    rgb_off: int,
    width: int,
) -> List[Tuple[float, float, float, str]]:
    need = width * point_step
    if len(data) < need:
        raise ValueError(
            f"cloud payload too short: need {need} bytes for width {width} "
            f"at point_step {point_step}, got {len(data)}"
        )
    out: List[Tuple[float, float, float, str]] = []
    for n in range(width):
        base = n * point_step
        x = struct.unpack_from("<f", data, base + x_off)[0]
        y = struct.unpack_from("<f", data, base + y_off)[0]
        z = struct.unpack_from("<f", data, base + z_off)[0]
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z)):
            raise ValueError(
                f"non-finite point coordinates at index {n}: ({x!r}, {y!r}, "
                f"{z!r})"
            )
        rgb = struct.unpack_from("<I", data, base + rgb_off)[0]
        if rgb == _RGB_OCCUPIED:
            state = STATE_OCCUPIED
        elif rgb == _RGB_FREE:
            state = STATE_FREE
        else:
            raise ValueError(
                f"unknown rgb value 0x{rgb:08X} at index {n}: not the "
                "OCCUPIED (0x00FF0000) / FREE (0x0000C800) palette of "
                "exploration_node.cpp -- refusing to guess"
            )
        out.append((x, y, z, state))
    return out
