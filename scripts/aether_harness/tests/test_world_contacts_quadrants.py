# SPDX-License-Identifier: Apache-2.0
"""World, contact and room-census tests on synthetic 50 Hz Gazebo-frame tracks over the demo SDF."""
import math

import numpy as np
import pytest

from aether_harness.verdict import contacts, quadrants, world
from aether_harness.verdict.truth import make_track, quat_for_tilt

from synth import ROOM_LEGS, TrackBuilder, regions, solids, takeoff, tour


@pytest.fixture(scope="module")
def sol():
    return solids()


@pytest.fixture(scope="module")
def reg():
    return regions()


def test_W1_solids_parse(sol):
    names = {s.name for s in sol}
    assert len(sol) == 28
    assert sum(n.startswith("wall_") for n in names) == 4
    assert sum(n.startswith("part_") for n in names) == 4
    assert sum(n.startswith("obstacle_") for n in names) == 20
    assert not names & {"ground_plane", "roof", "sun"}
    ww = next(s for s in sol if s.name == "wall_west")
    assert ww.xmin == pytest.approx(-18.2971, abs=1e-3)
    assert ww.xmax == pytest.approx(-18.0971, abs=1e-3)
    assert ww.zmin == pytest.approx(0.0) and ww.zmax == pytest.approx(12.0)


def test_W2_distance_semantics(sol):
    pvn = next(s for s in sol if s.name == "part_v_n")
    assert world.distance_to_solid(pvn, -4.90, -8.0, 2.0) == pytest.approx(0.10, abs=1e-9)
    cyl = next(s for s in sol if s.name == "obstacle_2")
    assert world.distance_to_solid(cyl, cyl.cx + 0.2, cyl.cy, 3.0) == 0.0
    o1 = next(s for s in sol if s.name == "obstacle_1")
    assert world.distance_to_solid(o1, o1.cx, o1.cy, o1.zmax + 0.5) == pytest.approx(0.5, abs=1e-9)
    d, idx = world.min_distance_array(sol, np.array([[-4.90, -8.0, 2.0]]))
    assert d[0] == pytest.approx(0.10, abs=1e-9) and sol[idx[0]].name == "part_v_n"


def test_W3_regions_and_doorway_poke(reg):
    assert reg.c == pytest.approx(5.1) and reg.H == pytest.approx(5.0) and reg.D == pytest.approx(3.0, abs=1e-3)
    assert reg.room_of(-2.5, 0.0) == "HUB"
    assert reg.room_of(-10, -10) == "WEST"
    assert reg.room_of(-10, 10) == "NORTH"
    assert reg.room_of(10, 10) == "EAST"
    assert reg.room_of(10, -10) == "SOUTH"
    assert reg.room_of(-5.4, 3.5, margin=0.0) == "WEST"
    assert reg.room_of(-5.4, 3.5, margin=0.5) != "WEST"


def _graze_track(tilt_after_deg: float, jerk: bool = False):
    b = TrackBuilder(start=(-2.5, -8.0, 2.0))
    b.hold(1.0)
    b.move_to(-4.80, -8.0, speed=1.0)
    if jerk:
        b.jump_to(-4.20, -8.0, speed=3.0)
    b.hold(0.5, tilt_deg=tilt_after_deg)
    b.move_to(-2.5, -8.0, speed=1.0, tilt_deg=0.0)
    b.hold(6.0)
    return b.build()


def test_D1_graze_with_tilt_is_a_contact(sol):
    rep = contacts.find_contacts(_graze_track(40.0), sol)
    assert len(rep.episodes) == 1
    e = rep.episodes[0]
    assert e.model == "part_v_n" and e.dmin == pytest.approx(0.20, abs=0.02)
    assert e.corroborated and "tilt" in e.reason
    assert len(rep.contacts) == 1


def test_D2_doorway_pass_without_response_is_a_near_miss(sol):
    b = TrackBuilder(start=(-2.5, -8.0, 2.0))
    b.hold(1.0).move_to(-4.69, -8.0, speed=1.0, tilt_deg=10.0).hold(0.3, tilt_deg=10.0).move_to(-2.5, -8.0, speed=1.0).hold(6.0)
    rep = contacts.find_contacts(b.build(), sol)
    assert len(rep.episodes) == 1
    e = rep.episodes[0]
    assert e.dmin == pytest.approx(0.31, abs=0.02) and not e.corroborated and not e.certain
    assert len(rep.contacts) == 0 and len(rep.near_misses) == 1
    # At 0.20 m the body box is inside the wall: a certain contact even without a response.
    rep2 = contacts.find_contacts(_graze_track(10.0), sol)
    assert len(rep2.contacts) == 1 and rep2.contacts[0].certain and "certain" in rep2.contacts[0].reason


def test_D3_graze_corroborated_by_velocity_discontinuity(sol):
    rep = contacts.find_contacts(_graze_track(0.0, jerk=True), sol)
    assert len(rep.episodes) == 1
    assert rep.episodes[0].corroborated and "accel" in rep.episodes[0].reason


def test_D4_clean_tour_has_no_episodes(sol):
    tk = tour().build()
    d, _ = world.min_distance_array(sol, tk.xyz)
    assert d[tk.z > 0.3].min() > 1.2
    rep = contacts.find_contacts(tk, sol)
    assert rep.episodes == []
    assert rep.proximity_samples == 0 and rep.accel_excursion_samples == 0


def test_D5_episode_grouping_by_gap(sol):
    b = TrackBuilder(start=(-2.5, -8.0, 2.0))
    b.move_to(-4.80, -8.0).hold(0.2).move_to(-4.3, -8.0).hold(3.0)  # out of the 0.45 m zone for > 2 s
    b.move_to(-4.80, -8.0).hold(0.2).move_to(-4.3, -8.0).hold(0.2)  # out for ~1 s only
    b.move_to(-4.80, -8.0).hold(0.2).move_to(-2.5, -8.0).hold(6.0)
    rep = contacts.find_contacts(b.build(), sol)
    assert len(rep.episodes) == 2
    assert rep.episodes[1].n_samples > rep.episodes[0].n_samples


def test_D6_grounded_wall_touch_is_not_an_episode(sol):
    b = TrackBuilder(start=(-4.80, -8.0, 0.1))
    b.hold(3.0)
    rep = contacts.find_contacts(b.build(), sol)
    assert rep.episodes == [] and rep.proximity_samples == 0


def test_C1_three_rooms_is_not_four(reg):
    q = quadrants.quadrant_census(tour(("WEST", "NORTH", "EAST")).build(), reg)
    assert set(q.entered) == {"WEST", "NORTH", "EAST"}
    assert q.count == 3


def test_C2_all_four_rooms_with_ordered_transits(reg):
    q = quadrants.quadrant_census(tour().build(), reg)
    assert q.count == 4 and set(q.entered_strict) == set(world.ROOMS)
    into = [to for (_, frm, to) in q.transits if frm == "HUB"]
    assert into == ["WEST", "NORTH", "EAST", "SOUTH"]
    back = [frm for (_, frm, to) in q.transits if to == "HUB"]
    assert back == ["WEST", "NORTH", "EAST", "SOUTH"]
    assert all(q.dwell_s[r] >= 5.0 for r in world.ROOMS)
    assert set(q.entered_loose) == set(world.ROOMS)


def test_C3_half_second_poke_does_not_count(reg):
    b = TrackBuilder()
    takeoff(b)
    b.move_to(-3.5, 3.5).move_to(-5.1, 3.5).jump_to(-5.75, 3.5, speed=1.5)
    b.hold(0.5).jump_to(-5.1, 3.5, speed=1.5).move_to(-3.5, 3.5).hold(3.0)
    q = quadrants.quadrant_census(b.build(), reg)
    assert "WEST" not in q.entered
    assert q.dwell_s["WEST"] == 0.0 and q.dwell_loose_s["WEST"] < 1.0


def test_C4_tumbling_dwell_does_not_count(reg):
    b = TrackBuilder()
    takeoff(b)
    for (x, y) in ROOM_LEGS["WEST"]:
        b.move_to(x, y, tilt_deg=40.0)
    b.hold(6.0, tilt_deg=40.0)
    q = quadrants.quadrant_census(b.build(), reg)
    assert "WEST" not in q.entered
    b2 = TrackBuilder()
    takeoff(b2)
    for (x, y) in ROOM_LEGS["WEST"]:
        b2.move_to(x, y)
    b2.hold(6.0)
    assert "WEST" in quadrants.quadrant_census(b2.build(), reg).entered
