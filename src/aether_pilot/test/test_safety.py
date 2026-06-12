# SPDX-License-Identifier: Apache-2.0
from aether_pilot.safety import (
    STALE_GRID_TIMEOUT_SEC,
    is_occupied_rgb,
    is_target_safe,
    world_to_voxel_cell,
)


def test_world_to_voxel_cell_quantises_positive_coordinates():
    assert world_to_voxel_cell((1.05, 2.10, 0.30), 0.2) == (5, 10, 1)


def test_world_to_voxel_cell_handles_negative_coordinates():
    assert world_to_voxel_cell((-0.05, -0.30, -1.50), 0.2) == (-1, -2, -8)


def test_world_to_voxel_cell_at_boundary_lands_in_upper_cell():
    assert world_to_voxel_cell((0.2, 0.0, 0.0), 0.2) == (1, 0, 0)


def test_is_occupied_rgb_recognises_red():
    assert is_occupied_rgb(0x00FF0000) is True


def test_is_occupied_rgb_rejects_free_green():
    assert is_occupied_rgb(0x0000C800) is False


def test_is_occupied_rgb_rejects_other_red_intensities_and_colors():
    assert is_occupied_rgb(0x00800000) is False
    assert is_occupied_rgb(0x00000000) is False
    assert is_occupied_rgb(0x0000FF00) is False
    assert is_occupied_rgb(0x000000FF) is False


def test_is_target_safe_fails_open_when_no_grid_arrived():
    assert is_target_safe(
        target_pos=(1.0, 0.0, 0.0),
        resolution=0.2,
        occupied_cells=set(),
        have_grid=False,
        grid_age_sec=0.0,
        stale_timeout_sec=STALE_GRID_TIMEOUT_SEC,
    ) is True


def test_is_target_safe_fails_open_on_stale_grid():
    target = (1.0, 0.0, 0.0)
    target_cell = world_to_voxel_cell(target, 0.2)
    assert is_target_safe(
        target_pos=target,
        resolution=0.2,
        occupied_cells={target_cell},
        have_grid=True,
        grid_age_sec=6.0,
        stale_timeout_sec=5.0,
    ) is True


def test_is_target_safe_rejects_target_in_occupied_cell():
    target = (1.0, 0.0, 0.0)
    target_cell = world_to_voxel_cell(target, 0.2)
    assert is_target_safe(
        target_pos=target,
        resolution=0.2,
        occupied_cells={target_cell},
        have_grid=True,
        grid_age_sec=1.0,
        stale_timeout_sec=5.0,
    ) is False


def test_is_target_safe_accepts_target_in_non_occupied_cell():
    target = (0.5, 0.0, 0.0)
    assert is_target_safe(
        target_pos=target,
        resolution=0.2,
        occupied_cells={(5, 0, 0)},
        have_grid=True,
        grid_age_sec=1.0,
        stale_timeout_sec=5.0,
    ) is True


def test_is_target_safe_at_exact_stale_boundary_treats_grid_as_stale():
    target = (1.0, 0.0, 0.0)
    target_cell = world_to_voxel_cell(target, 0.2)
    assert is_target_safe(
        target_pos=target,
        resolution=0.2,
        occupied_cells={target_cell},
        have_grid=True,
        grid_age_sec=5.0,
        stale_timeout_sec=5.0,
    ) is True


def test_is_target_safe_accepts_when_occupied_cells_empty():
    assert is_target_safe(
        target_pos=(100.0, 100.0, 100.0),
        resolution=0.2,
        occupied_cells=set(),
        have_grid=True,
        grid_age_sec=0.5,
        stale_timeout_sec=5.0,
    ) is True
