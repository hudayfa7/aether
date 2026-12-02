# SPDX-License-Identifier: Apache-2.0
"""Invariants of the multi-room ("rooms") world layout."""
import math
import os
import sys
from collections import deque

import pytest

from aether_scenario_gen.generator import render_sdf
from aether_scenario_gen.world_model import (
    DEFAULT_CENTER_CLEAR_RADIUS,
    DEFAULT_DOORWAY_WIDTH,
    DEFAULT_HUB_HALF,
    DOORWAY_MIN,
    ROOM_MIN_SIDE,
    WALL_THICKNESS,
    _build_partitions,
    build_world_model,
)

# Import the bridge's pure launch helper without colcon or ROS.
_BRIDGE_LAUNCH_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "aether_ros_bridge",
        "launch",
    )
)
if _BRIDGE_LAUNCH_DIR not in sys.path:
    sys.path.insert(0, _BRIDGE_LAUNCH_DIR)

from n_drone_layout import compute_ring_poses  # noqa: E402

_EPS = 1e-9

# Tunable regression ceiling on the disk fraction hidden behind partitions.
OCCLUSION_MAX_FRACTION = 0.40


def _point_in_partition(x: float, y: float, parts) -> bool:
    for p in parts:
        if (
            abs(x - p.cx) <= p.size_x / 2.0 + _EPS
            and abs(y - p.cy) <= p.size_y / 2.0 + _EPS
        ):
            return True
    return False


def _segment_crosses_partition(ox, oy, px, py, parts) -> bool:
    """Liang-Barsky clip of the segment against each axis-aligned box."""
    dx, dy = px - ox, py - oy
    for p in parts:
        x0, x1 = p.cx - p.size_x / 2.0, p.cx + p.size_x / 2.0
        y0, y1 = p.cy - p.size_y / 2.0, p.cy + p.size_y / 2.0
        tmin, tmax = 0.0, 1.0
        ok = True
        for num_p, num_q in (
            (-dx, ox - x0),
            (dx, x1 - ox),
            (-dy, oy - y0),
            (dy, y1 - oy),
        ):
            if abs(num_p) < 1e-12:
                if num_q < 0:
                    ok = False
                    break
            else:
                t = num_q / num_p
                if num_p < 0:
                    if t > tmax:
                        ok = False
                        break
                    if t > tmin:
                        tmin = t
                else:
                    if t < tmin:
                        ok = False
                        break
                    if t < tmax:
                        tmax = t
        if ok and tmin <= tmax and tmax > 1e-9 and tmin < 1.0:
            return True
    return False


def _flood_reaches_quadrants(model, res=0.2):
    """Return (all four quadrants reached from the origin, number of free components)."""
    parts = model.partitions
    half = model.room_side / 2.0
    n = int(2 * half / res) + 1
    coords = [-half + 2 * half * i / (n - 1) for i in range(n)]
    free = [
        [not _point_in_partition(x, y, parts) for y in coords] for x in coords
    ]

    def nearest(v):
        return min(range(n), key=lambda i: abs(coords[i] - v))

    ci, cj = nearest(0.0), nearest(0.0)
    assert free[ci][cj], "origin (hub centre) must be free"
    seen = [[False] * n for _ in range(n)]
    dq = deque([(ci, cj)])
    seen[ci][cj] = True
    while dq:
        i, j = dq.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < n and 0 <= b < n and free[a][b] and not seen[a][b]:
                seen[a][b] = True
                dq.append((a, b))

    deep = half * 0.6
    quad_pts = [(deep, deep), (-deep, deep), (deep, -deep), (-deep, -deep)]
    reached_all = all(seen[nearest(px)][nearest(py)] for px, py in quad_pts)

    comps = 0
    seen2 = [[False] * n for _ in range(n)]
    for i in range(n):
        for j in range(n):
            if free[i][j] and not seen2[i][j]:
                comps += 1
                dq = deque([(i, j)])
                seen2[i][j] = True
                while dq:
                    a, b = dq.popleft()
                    for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                        u, v = a + di, b + dj
                        if (
                            0 <= u < n
                            and 0 <= v < n
                            and free[u][v]
                            and not seen2[u][v]
                        ):
                            seen2[u][v] = True
                            dq.append((u, v))
    return reached_all, comps


class _ModelWith:
    def __init__(self, partitions, room_side):
        self.partitions = partitions
        self.room_side = room_side


def _interval_overlap(lo, hi, a, b):
    return max(0.0, min(hi, b) - max(lo, a))


def _doorway_widths(model, hub_half):
    """Uncovered length of each hub edge, keyed N/E/S/W."""
    parts = model.partitions
    h = hub_half
    widths = {}
    edge_axis = {
        "N": ("y", +h),
        "S": ("y", -h),
        "E": ("x", +h),
        "W": ("x", -h),
    }
    for edge, (fixed_axis, fixed_val) in edge_axis.items():
        covered = []
        for p in parts:
            if fixed_axis == "y":
                if abs(abs(p.cy) - h) < 1.0 and (p.cy > 0) == (fixed_val > 0):
                    lo = p.cx - p.size_x / 2.0
                    hi = p.cx + p.size_x / 2.0
                    covered.append((lo, hi))
            else:
                if abs(abs(p.cx) - h) < 1.0 and (p.cx > 0) == (fixed_val > 0):
                    lo = p.cy - p.size_y / 2.0
                    hi = p.cy + p.size_y / 2.0
                    covered.append((lo, hi))
        total_cov = sum(_interval_overlap(-h, h, a, b) for a, b in covered)
        widths[edge] = (2.0 * h) - total_cov
    return widths


def test_default_equals_explicit_single_and_has_no_partitions():
    default = render_sdf(seed=42)
    explicit = render_sdf(seed=42, layout="single")
    assert default == explicit
    assert default.count("name='part_") == 0
    assert explicit.count("name='part_") == 0
    assert build_world_model(seed=42).partitions == ()


def test_rooms_has_exactly_four_named_full_height_partitions():
    ceiling = 12.0
    sdf = render_sdf(seed=42, layout="rooms", ceiling_height=ceiling)
    assert sdf.count("name='wall_") == 4
    assert "name='roof'" in sdf
    assert sdf.count("name='part_") == 4

    names = {"part_v_n", "part_v_s", "part_h_e", "part_h_w"}
    for name in names:
        assert f"name='{name}'" in sdf

    expected_h = f"{ceiling + 0.0:.4f}"
    part_lines = [ln for ln in sdf.splitlines() if "name='part_" in ln]
    assert len(part_lines) == 4
    for ln in part_lines:
        assert f" {expected_h}</size>" in ln


def test_partition_count_and_names_at_value_level():
    parts = build_world_model(seed=3, layout="rooms").partitions
    assert len(parts) == 4
    assert {p.name for p in parts} == {
        "part_v_n",
        "part_v_s",
        "part_h_e",
        "part_h_w",
    }


@pytest.mark.parametrize("room_side", [ROOM_MIN_SIDE, 30.0, 36.0, 40.0])
def test_each_quadrant_has_one_doorway_at_least_doorway_width(room_side):
    hub_half = DEFAULT_HUB_HALF
    doorway = DEFAULT_DOORWAY_WIDTH
    parts = _build_partitions(room_side, hub_half, doorway, WALL_THICKNESS)
    model = _ModelWith(parts, room_side)
    widths = _doorway_widths(model, hub_half)

    assert set(widths) == {"N", "E", "S", "W"}
    for edge, w in widths.items():
        assert w >= doorway - 1e-3, f"{edge} doorway {w} < {doorway}"
        assert 0.0 < w < 2.0 * hub_half + 1e-3


@pytest.mark.parametrize("room_side", [ROOM_MIN_SIDE, 36.0])
@pytest.mark.parametrize("density", [0.0, 1.0])
def test_interior_free_space_is_single_connected_component(room_side, density):
    """Obstacles are left out: only partitions can seal off a quadrant."""
    model = build_world_model(
        seed=2,
        layout="rooms",
        wall_density=density,
        room_size_range=(room_side, room_side),
    )
    reached_all, comps = _flood_reaches_quadrants(model)
    assert reached_all, "flood-fill from origin did not reach all 4 quadrants"
    assert comps == 1, f"interior free space split into {comps} components"


def test_hub_is_clear_of_partitions():
    hub_half = DEFAULT_HUB_HALF
    parts = build_world_model(seed=42, layout="rooms").partitions
    n = 60
    for i in range(n):
        for j in range(n):
            x = -hub_half + 2 * hub_half * (i + 0.5) / n
            y = -hub_half + 2 * hub_half * (j + 0.5) / n
            if abs(x) >= hub_half or abs(y) >= hub_half:
                continue
            assert not _point_in_partition(
                x, y, parts
            ), f"partition intrudes the open hub at ({x:.3f}, {y:.3f})"


def test_hub_is_clear_of_obstacles_across_seeds_and_densities():
    hub_half = DEFAULT_HUB_HALF
    for seed in range(5):
        for density in (0.25, 0.5, 1.0):
            model = build_world_model(
                seed=seed, layout="rooms", wall_density=density
            )
            for obs in model.obstacles:
                reach_x = abs(obs.x) - obs.radius
                reach_y = abs(obs.y) - obs.radius
                assert (
                    reach_x >= hub_half - _EPS or reach_y >= hub_half - _EPS
                ), f"obstacle footprint intrudes the hub: {obs}"


def test_real_spawn_ring_and_center_clear_disc_lie_strictly_inside_hub():
    hub_half = DEFAULT_HUB_HALF
    center_clear = DEFAULT_CENTER_CLEAR_RADIUS

    poses = compute_ring_poses(4, 2.5, 0.1)
    assert len(poses) == 4
    expected = [(-2.5, 0.0), (0.0, -2.5), (2.5, 0.0), (0.0, 2.5)]
    for (x, y, _z), (ex, ey) in zip(poses, expected):
        assert abs(x - ex) < 1e-9 and abs(y - ey) < 1e-9
        assert abs(x) < hub_half and abs(y) < hub_half

    assert center_clear < hub_half
    assert center_clear < hub_half - _EPS

    ring_radius = 2.5
    assert ring_radius < hub_half


def test_validate_rejects_center_clear_not_inside_hub():
    with pytest.raises(ValueError):
        build_world_model(
            seed=1,
            layout="rooms",
            hub_half=4.0,
            center_clear_radius=4.0,
        )


def _max_occluded_area_fraction(model, radius=8.0, band=2.0):
    """Worst fraction of the radius disk hidden behind partitions over mid-quadrant observers."""
    parts = model.partitions
    half = model.room_side / 2.0
    o = DEFAULT_HUB_HALF + band

    disk = []
    nr, nang = 16, 48
    for ir in range(1, nr + 1):
        r = radius * ir / nr
        for ia in range(nang):
            th = 2 * math.pi * ia / nang
            disk.append((r * math.cos(th), r * math.sin(th)))

    obs = []
    x = -half + band
    grid = []
    while x <= half - band + 1e-9:
        grid.append(round(x, 4))
        x += 2.0
    for ox in grid:
        for oy in grid:
            if abs(ox) <= o or abs(oy) <= o:
                continue
            if _point_in_partition(ox, oy, parts):
                continue
            obs.append((ox, oy))

    worst = 0.0
    for ox, oy in obs:
        blk = sum(
            1
            for (px, py) in disk
            if _segment_crosses_partition(ox, oy, ox + px, oy + py, parts)
        )
        worst = max(worst, blk / len(disk))
    return worst


@pytest.mark.parametrize("room_side", [ROOM_MIN_SIDE, 30.0, 36.0, 40.0])
def test_partition_occlusion_is_bounded(room_side):
    model = build_world_model(
        seed=4, layout="rooms", room_size_range=(room_side, room_side)
    )
    frac = _max_occluded_area_fraction(model)
    assert frac <= OCCLUSION_MAX_FRACTION, (
        f"max occlusion fraction {frac:.3f} exceeds OCCLUSION_MAX_FRACTION "
        f"{OCCLUSION_MAX_FRACTION} at room_side={room_side}"
    )
    # Guards against a metric that is always zero.
    assert frac > 0.0


def test_validate_rejects_hub_half_le_center_clear_radius():
    with pytest.raises(ValueError):
        build_world_model(
            seed=1,
            layout="rooms",
            center_clear_radius=DEFAULT_CENTER_CLEAR_RADIUS,
            hub_half=DEFAULT_CENTER_CLEAR_RADIUS,
        )


def test_validate_rejects_doorway_below_minimum():
    with pytest.raises(ValueError):
        build_world_model(
            seed=1,
            layout="rooms",
            doorway_width=DOORWAY_MIN - 0.5,
        )


def test_validate_rejects_geometry_that_cannot_fit_at_room_lo():
    """Validation runs before room_side is drawn, so it must hold at the range's low end."""
    lo = ROOM_MIN_SIDE
    too_big_hub = lo / 2.0 - WALL_THICKNESS / 2.0
    with pytest.raises(ValueError):
        build_world_model(
            seed=1,
            layout="rooms",
            room_size_range=(lo, 40.0),
            hub_half=too_big_hub,
        )


def test_validate_rejects_unknown_layout_value():
    with pytest.raises(ValueError):
        build_world_model(seed=1, layout="bogus")
