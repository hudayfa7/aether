# SPDX-License-Identifier: Apache-2.0
"""Determinism tests: the same seed and params give byte-identical SDF."""
import hashlib
import random

from aether_scenario_gen.generator import render_sdf

# Default-params seed 42 output; if this changes, fix the code, do not update the hash.
_SEED_42_GOLDEN_SHA256 = (
    "7dc1d2ff564e1ba081889131b1592baaadef7b525449961073d0269ff57d217e"
)


def test_same_seed_is_byte_identical():
    a = render_sdf(seed=42)
    b = render_sdf(seed=42)
    assert a == b


def test_different_seed_differs():
    assert render_sdf(seed=42) != render_sdf(seed=7)


def test_both_seeds_still_structurally_valid():
    for seed in (42, 7):
        sdf = render_sdf(seed=seed)
        assert f"name='aether_gen_seed_{seed}'" in sdf
        assert "<render_engine>ogre2</render_engine>" in sdf
        assert sdf.count("name='wall_") == 4
        assert "name='roof'" in sdf


def test_global_random_reseed_does_not_change_output():
    random.seed(11111)
    first = render_sdf(seed=5)
    random.seed(99999)
    second = render_sdf(seed=5)
    assert first == second


def test_no_negative_zero_in_output():
    sdf = render_sdf(seed=42)
    assert "-0.0000" not in sdf


def test_seed_42_matches_pinned_golden_hash():
    sdf = render_sdf(seed=42)
    digest = hashlib.sha256(sdf.encode()).hexdigest()
    assert digest == _SEED_42_GOLDEN_SHA256
    assert sdf.count("name='part_") == 0


def test_rooms_layout_is_deterministic_and_differs_from_single():
    a = render_sdf(seed=13, layout="rooms")
    b = render_sdf(seed=13, layout="rooms")
    assert a == b
    assert a != render_sdf(seed=13, layout="single")
