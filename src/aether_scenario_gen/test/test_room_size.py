# SPDX-License-Identifier: Apache-2.0
"""Room-size checks: the room must be big enough that the sample sphere stays inside."""
import pytest

from aether_scenario_gen.world_model import (
    ROOM_MIN_SIDE,
    build_world_model,
)


def test_room_side_within_requested_range():
    lo, hi = 30.0, 40.0
    for seed in range(8):
        model = build_world_model(seed=seed, room_size_range=(lo, hi))
        assert lo <= model.room_side <= hi


def test_room_side_meets_minimum_factor():
    for seed in range(8):
        model = build_world_model(seed=seed)
        assert model.room_side >= ROOM_MIN_SIDE


def test_sub_minimum_room_range_raises():
    with pytest.raises(ValueError):
        build_world_model(seed=42, room_size_range=(20.0, 22.0))


def test_minimum_room_range_is_accepted():
    model = build_world_model(seed=42, room_size_range=(ROOM_MIN_SIDE, ROOM_MIN_SIDE))
    assert model.room_side == ROOM_MIN_SIDE


def test_inverted_room_range_raises():
    with pytest.raises(ValueError):
        build_world_model(seed=42, room_size_range=(40.0, 30.0))


def test_room_larger_than_world_bounds_raises():
    with pytest.raises(ValueError):
        build_world_model(
            seed=42, room_size_range=(30.0, 60.0), world_bounds=(50.0, 50.0)
        )
