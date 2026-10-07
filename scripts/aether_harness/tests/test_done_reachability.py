# SPDX-License-Identifier: Apache-2.0
import math
import os

import numpy as np
import pytest

from aether_harness import done_reachability as DR

SLOW = os.environ.get("AETHER_SLOW_TESTS") == "1"


def _world(gap_m: float):
    DR._ensure_src_paths()
    from aether_scenario_gen.world_model import Obstacle, WorldModel

    inner = 5.9
    xmin = -inner + gap_m
    return WorldModel(seed=0, world_name=f"dr_fixture_gap_{gap_m}", room_side=12.0, ceiling_height=5.0, world_bounds=(-6.0, 6.0),
                      center_clear_radius=0.0, wall_density=0.0, wall_thickness=0.2,
                      obstacles=[Obstacle(kind="box", x=xmin + 0.6, y=0.0, radius=0.0, half_x=0.6, half_y=2.0, height=4.5)], partitions=())


def test_a_world_without_slots_leaves_no_residue_and_flags_nothing():
    out = DR.desk_check(_world(1.5))
    assert out["denominator"] > 40000 and out["flyable_viewpoints"] > 30000 and out["surface_pairs"] > 3000
    assert out["rules"] == {"clearance_m": DR.CLEARANCE_M, "min_incidence_deg": DR.MIN_INCIDENCE_DEG}
    for tier in out["tiers"].values():
        assert tier["residue_cells"] == 0 and tier["unimaged_surface_voxels"] == 0
        assert tier["frontier_components"] == [] and tier["blocking_clusters"] == 0
    assert out["flagged_regions"] == []


def test_a_one_cell_slot_leaves_its_interior_unobservable_and_two_exempt_mouth_fragments():
    out = DR.desk_check(_world(0.22))
    for name, tier in out["tiers"].items():
        assert len(tier["residue_components"]) == 1, name
        comp = tier["residue_components"][0]
        assert all(abs(x + 5.7) < 1e-6 and abs(y) < 2.0 for x, y in comp["xy_columns"]), name
        assert comp["cells"] == tier["residue_cells"] and comp["cells"] % 13 == 0
        assert comp["cells"] >= 13 * 15
        fr = tier["frontier_components"]
        assert sorted(c["cells"] for c in fr) == [13, 13]
        assert all(c["class"] == "EXEMPT-PATH RISK" and c["evidence"]["unobserved_neighbour"] == 13 for c in fr) and tier["blocking_clusters"] == 0
        assert sorted(round(c["centroid"][1], 1) for c in fr)[0] < -1.5 and sorted(round(c["centroid"][1], 1) for c in fr)[1] > 1.5
        assert tier["unimaged_surface_voxels"] > 0
    names = sorted(r["name"] for r in out["flagged_regions"])
    assert names == ["(-5.7,-2.1)", "(-5.7,2.1)"] and all(r["tiers"] == ["19.1 m", "8 m"] for r in out["flagged_regions"])


def test_a_half_metre_gap_is_flagged_blocking_by_its_unimaged_face():
    out = DR.desk_check(_world(0.5))
    for name, tier in out["tiers"].items():
        assert tier["residue_cells"] == 0, name
        assert tier["unimaged_surface_voxels"] == 260, name
        (surf,) = tier["unimaged_surface_components"]
        assert surf["bbox_lo"][0] == surf["bbox_hi"][0] == -5.3 and surf["bbox_lo"][1] == -1.9 and surf["bbox_hi"][1] == 1.9
        (fc,) = tier["frontier_components"]
        assert fc["cells"] == 234 and fc["class"] == "BLOCKING"
        assert fc["evidence"] == {"unobserved_neighbour": 0, "unimaged_surface_neighbour": 234}
        assert fc["bbox_lo"][0] == fc["bbox_hi"][0] == -5.5 and -2.0 < fc["bbox_lo"][1] and fc["bbox_hi"][1] < 2.0
    (region,) = out["flagged_regions"]
    assert region["class"] == "BLOCKING" and region["name"] == "(-5.5,0.0)" and region["tiers"] == ["19.1 m", "8 m"]
    model = _world(0.5)
    lat = DR.build_lattice(model)
    idx, seen = DR.observability(lat, DR.solids_from_model(model), DR.ROBUST_RANGE_M)
    assert seen.all() and DR.frontier_census(lat, idx, seen, (1.0, 3.5), (1.0, 3.5)).frontier_components == []


def test_clearance_margin_refuses_a_ray_that_passes_a_face_by_millimetres():
    solids = DR.Solids(np.array([[0.0, 1.1, 0.0, 2.0, 0.0, 5.0], [-20.0, 20.0, 9.0, 10.0, 0.0, 5.0]]), np.zeros((0, 5)))
    for delta, strict in ((0.005, False), (0.015, False), (0.05, True)):
        cam = np.array([[1.1 + delta, -3.0, 2.0]])
        cell = np.array([[1.1 + delta, 4.0, 2.0]])
        assert DR.observable(cam, cell, solids, 19.1, margin=0.0).tolist() == [True], delta
        assert DR.observable(cam, cell, solids, 19.1).tolist() == [strict], delta
    cam = np.array([[1.11, -3.0, 2.0]])
    assert DR.observable(cam, np.array([[1.11, 1.95, 2.0]]), solids, 19.1).tolist() == [False]
    assert DR.box_entry(cam, np.array([[0.0, 4.95, 0.0]]), np.array([[1.11, 1.95, 2.0]]), 0.1)[0] == pytest.approx(4.85 / 4.95)


def _one_pose_lattice(pose):
    lo = np.array([-20, -40, 0])
    shape = (40, 80, 25)
    fly = np.zeros(shape, dtype=bool)
    fly[tuple(int(math.floor(pose[k] / 0.2)) - lo[k] for k in range(3))] = True
    return DR.Lattice(lo=lo, free=np.ones(shape, dtype=bool), den=np.zeros(shape, dtype=bool), flyable=fly, band=(1.0, 3.5))


def test_a_face_is_imaged_only_above_the_minimum_incidence_and_from_its_front():
    wall = np.array([[1.0, 1.2, -10.0, 10.0, 0.0, 5.0]])
    solids = DR.Solids(wall, np.zeros((0, 5)))
    pairs = DR.SurfacePairs(n=np.array([[4, 0, 11]]), s=np.array([[5, 0, 11]]), q=np.array([[1.0, 0.1, 2.3]]),
                            normal=np.array([[-1.0, 0.0, 0.0]]), own=np.array([[DR.KIND_BOX, 0]]), in_s=np.array([True]))
    for pose, want in (((0.1, -4.9, 2.1), True), ((-0.9, -3.9, 2.1), True), ((0.5, -4.9, 2.1), False), ((0.7, -3.9, 2.1), False),
                       ((0.9, -4.9, 2.1), False)):
        lat = _one_pose_lattice(pose)
        assert DR.surface_imaged(lat, pairs, solids, 19.1).tolist() == [want], pose
        assert DR.surface_imaged(lat, pairs, solids, 19.1, min_incidence_deg=0.0).tolist() == [True], pose
    behind = _one_pose_lattice((3.1, -3.9, 2.1))
    assert DR.surface_imaged(behind, pairs, DR.Solids(np.zeros((0, 6)), np.zeros((0, 5))), 19.1, min_incidence_deg=0.0).tolist() == [False]
    blocked = DR.Solids(np.vstack([wall, [[-0.2, 0.6, -2.0, -1.8, 0.0, 5.0]]]), np.zeros((0, 5)))
    assert DR.surface_imaged(_one_pose_lattice((-0.9, -3.9, 2.1)), pairs, blocked, 19.1).tolist() == [False]
    assert DR.surface_imaged(_one_pose_lattice((-0.9, -3.9, 2.1)), pairs, blocked, 19.1, margin=0.0).tolist() == [False]


def _synthetic_lattice(n_y: int):
    shape = (8, n_y + 2, 20)
    den = np.zeros(shape, dtype=bool)
    den[4, 1:n_y + 1, 6:11] = True
    den[5, 1:n_y + 1, 6:11] = True
    lat = DR.Lattice(lo=np.array([0, 0, 0]), free=den.copy(), den=den, flyable=np.zeros(shape, dtype=bool), band=(1.0, 3.5))
    idx = np.argwhere(den)
    seen = idx[:, 0] == 4
    return lat, idx, seen


def test_census_classifies_by_cluster_min_and_splits_like_mint_with_split():
    lat, idx, seen = _synthetic_lattice(10)
    c = DR.frontier_census(lat, idx, seen, (1.0, 3.5), (1.0, 3.5))
    assert len(c.residue) == 50 and len(c.frontier_components) == 1
    comp = c.frontier_components[0]
    assert comp["cells"] == 50 and comp["class"] == "BLOCKING" and comp["parts"] == [50]
    lat, idx, seen = _synthetic_lattice(40)
    comp = DR.frontier_census(lat, idx, seen, (1.0, 3.5), (1.0, 3.5)).frontier_components[0]
    assert comp["class"] == "BLOCKING" and len(comp["parts"]) >= 2 and sum(comp["parts"]) == 200
    lat, idx, seen = _synthetic_lattice(4)
    comp = DR.frontier_census(lat, idx, seen, (1.0, 3.5), (1.0, 3.5)).frontier_components[0]
    assert comp["class"] == "EXEMPT-PATH RISK"


def test_census_reads_surface_states_imaged_faces_are_occupied_unimaged_solids_unknown():
    lat, idx, seen = _synthetic_lattice(4)
    seen = np.ones(len(idx), dtype=bool)
    assert DR.frontier_census(lat, idx, seen, (1.0, 3.5), (1.0, 3.5)).frontier_components == []
    solid_col = {(6, y, z) for y in range(1, 5) for z in range(6, 11)}
    st = DR.SurfaceStates(occ_den=set(), unk_solid=solid_col)
    (comp,) = DR.frontier_census(lat, idx, seen, (1.0, 3.5), (1.0, 3.5), surface=st).frontier_components
    assert comp["cells"] == 20 and comp["evidence"] == {"unobserved_neighbour": 0, "unimaged_surface_neighbour": 20}
    st2 = DR.SurfaceStates(occ_den={(5, y, z) for y in range(1, 5) for z in range(6, 11)}, unk_solid=solid_col)
    assert DR.frontier_census(lat, idx, seen, (1.0, 3.5), (1.0, 3.5), surface=st2).frontier_components == []
    pairs = DR.SurfacePairs(n=np.array([[5, 1, 6], [5, 2, 6], [5, 3, 6]]), s=np.array([[6, 1, 6], [6, 2, 6], [6, 2, 6]]),
                            q=np.zeros((3, 3)), normal=np.zeros((3, 3)), own=np.zeros((3, 2), dtype=int), in_s=np.array([False, False, True]))
    got = DR.surface_states(pairs, np.array([True, False, True]))
    assert got.occ_den == {(5, 1, 6)} and got.unk_solid == {(6, 1, 6)} and got.unimaged_voxels == [(5, 2, 6)]


def test_census_gates_the_evidencing_neighbour_on_the_gain_band_and_the_cell_on_the_flight_band():
    shape = (3, 3, 12)
    den = np.zeros(shape, dtype=bool)
    den[:, :, 4:6] = True
    lat = DR.Lattice(lo=np.array([0, 0, 0]), free=den.copy(), den=den, flyable=np.zeros(shape, dtype=bool), band=(1.0, 3.5))
    idx = np.argwhere(den)
    below = DR.frontier_census(lat, idx, idx[:, 2] == 5, (1.0, 3.5), (1.0, 3.5))
    assert below.frontier_components == [] and len(below.residue) == 9
    den2 = np.zeros(shape, dtype=bool)
    den2[:, :, 5:7] = True
    lat2 = DR.Lattice(lo=np.array([0, 0, 0]), free=den2.copy(), den=den2, flyable=np.zeros(shape, dtype=bool), band=(1.0, 3.5))
    idx2 = np.argwhere(den2)
    above = DR.frontier_census(lat2, idx2, idx2[:, 2] == 6, (1.0, 3.5), (1.0, 3.5))
    assert [c["cells"] for c in above.frontier_components] == [9]
    assert DR.frontier_census(lat2, idx2, idx2[:, 2] == 6, (1.5, 3.5), (1.0, 3.5)).frontier_components == []


def test_ray_primitives_block_on_closed_solids_and_need_a_return():
    solids = DR.Solids(boxes=np.array([[1.0, 2.0, -1.0, 1.0, 0.0, 3.0]]), cylinders=np.array([[5.0, 0.0, 0.5, 0.0, 3.0]]))
    P = np.array([[0.0, 0.0, 1.0], [0.0, 1.001, 1.0], [0.0, 1.0, 1.0], [3.0, 0.0, 1.0]])
    D = np.array([[10.0, 0.0, 0.0]] * 4)
    s = DR.first_entry(P, D, solids)
    assert s[0] == pytest.approx(0.1)
    assert np.isinf(s[1]) or s[1] > 0.5
    assert s[2] == pytest.approx(0.1)
    assert s[3] == pytest.approx(0.15)
    t, own = DR.first_entry_hit(P, D, solids)
    assert own.tolist() == [[DR.KIND_BOX, 0], [DR.KIND_NONE, -1], [DR.KIND_BOX, 0], [DR.KIND_CYL, 0]]
    assert np.isinf(t[1]) and t[3] == pytest.approx(0.15)
    assert DR.first_entry(P[:1], D[:1], solids, exclude=np.array([[DR.KIND_BOX, 0]]))[0] == pytest.approx(0.45)
    cam = np.array([[0.0, 0.0, 1.0], [2.5, 0.0, 1.0]])
    cell = np.array([[0.5, 0.0, 1.0], [3.5, 0.0, 1.0]])
    assert DR.observable(cam, cell, solids, max_range=19.1).tolist() == [True, True]
    assert DR.observable(np.array([[0.0, 2.0, 1.0]]), np.array([[0.0, 3.0, 1.0]]), solids, max_range=19.1).tolist() == [False]
    assert DR.observable(np.array([[0.0, 0.0, 1.0]]), np.array([[3.0, 0.0, 1.0]]), solids, max_range=19.1).tolist() == [False]


def test_camera_model_limits_elevation_and_range():
    solids = DR.Solids(np.array([[-50.0, 50.0, -50.0, 50.0, -1.0, 0.0], [10.0, 11.0, -50.0, 50.0, 0.0, 10.0]]), np.zeros((0, 5)))
    cam = np.array([[0.0, 0.0, 3.0]] * 3)
    steep = np.array([[0.5, 0.0, 1.0], [2.5, 0.0, 1.0], [2.5, 0.0, 2.9]])
    assert DR.observable(cam, steep, solids, max_range=19.1).tolist() == [False, True, True]
    assert DR.observable(cam[:1], np.array([[8.5, 0.0, 2.9]]), solids, max_range=8.0).tolist() == [False]
    assert DR.observable(cam[:1], np.array([[8.5, 0.0, 2.9]]), solids, max_range=19.1).tolist() == [True]
    c = DR.camera_at(np.array([[0.0, 0.0, 2.0]]), np.array([[0.0, 5.0, 2.0]]))
    assert c[0].tolist() == pytest.approx([0.0, DR.CAM_FWD_M, 2.0 + DR.CAM_UP_M])
    assert DR.VFOV_HALF_DEG == pytest.approx(29.03, abs=0.01)


def test_horizon_gaps_flag_never_windowed_regions_without_a_cluster_in_reach():
    never = np.array([[100, 0, 10], [101, 0, 10], [-100, 0, 10]])
    gaps = DR.horizon_gaps(never, [(12.0, 0.0)])
    by_x = {round(g["centroid"][0]): g for g in gaps}
    assert by_x[20]["gap"] is False and by_x[20]["nearest_cluster_chebyshev_xy_m"] < 10.0
    assert by_x[-20]["gap"] is True
    assert all(g["gap"] for g in DR.horizon_gaps(never, []))


def test_flagged_regions_merge_tiers_and_flight_evidence_counts_clusters_in_them():
    tiers = {"19.1 m": {"frontier_components": [{"cells": 65, "class": "BLOCKING", "bbox_lo": [5.7, 11.5, 1.1], "bbox_hi": [5.7, 12.3, 3.5]}]},
             "8 m": {"frontier_components": [{"cells": 70, "class": "BLOCKING", "bbox_lo": [5.7, 11.3, 1.1], "bbox_hi": [5.9, 12.3, 3.5]},
                                             {"cells": 13, "class": "EXEMPT-PATH RISK", "bbox_lo": [-17.9, -6.7, 1.1], "bbox_hi": [-17.9, -6.7, 3.5]}]}}
    regs = DR.flagged_regions(tiers)
    assert [(r["name"], r["class"], r["max_cells"], r["tiers"]) for r in regs] == [
        ("(5.8,11.8)", "BLOCKING", 70, ["19.1 m", "8 m"]), ("(-17.9,-6.7)", "EXEMPT-PATH RISK", 13, ["8 m"])]
    assert regs[0]["bbox_lo"] == [5.7, 11.3, 1.1] and regs[0]["bbox_hi"] == [5.9, 12.3, 3.5]
    off = (-2.33, 0.09, -0.01)
    frames = [(103.5, [(5.57 - off[0], 11.89 - off[1], 3.3, 8.0)]), (150.0, [(0.0, 0.0, 2.0, 30.0)]), (300.1, [(5.57 - off[0], 11.89 - off[1], 3.3, 8.0)])]
    ev = DR.clusters_in_regions(frames, regs, off, [])
    assert ev[0]["frames_with_cluster"] == 2 and (ev[0]["first_t_rel"], ev[0]["last_t_rel"]) == (103.5, 300.1) and ev[0]["max_cells"] == 8.0
    assert ev[1]["frames_with_cluster"] == 0
    assert ev[0]["partition_side"] == "tested" and DR.clusters_in_regions(frames, regs, off, None)[0]["partition_side"] == "unknown"
    part_v_s = (5.0, 5.2, -1.99995, 18.19715)
    north = [(400.0, [(4.77 - off[0], 10.61 - off[1], 2.06, 44.0)])]
    assert DR.clusters_in_regions(north, regs, off, [])[0]["frames_with_cluster"] == 1
    assert DR.clusters_in_regions(north, regs, off, [part_v_s])[0]["frames_with_cluster"] == 0
    assert DR.clusters_in_regions(frames + north, regs, off, [part_v_s])[0]["frames_with_cluster"] == 2


@pytest.mark.skipif(not SLOW, reason="opt-in (AETHER_SLOW_TESTS=1): the seed_42 census takes ~50 s")
def test_seed42_census_flags_the_slot_and_the_0p549_m_gap_at_both_range_tiers():
    DR._ensure_src_paths()
    from aether_scenario_gen.world_model import build_world_model

    out = DR.desk_check(build_world_model(seed=42, layout="rooms"))
    assert out["denominator"] == 410185
    for name, t in out["tiers"].items():
        (res,) = t["residue_components"]
        assert res["cells"] == 65 and {x for x, _ in res["xy_columns"]} == {-17.9} and (-17.9, -6.1) in res["xy_columns"], name
        cls = sorted((c["cells"], c["class"], round(c["centroid"][0], 1), round(c["centroid"][1], 1)) for c in t["frontier_components"])
        assert cls == [(13, "EXEMPT-PATH RISK", -17.9, -6.7), (13, "EXEMPT-PATH RISK", -17.9, -5.5), (65, "BLOCKING", 5.7, 11.9)], name
    names = [(r["name"], r["class"], r["tiers"]) for r in out["flagged_regions"]]
    assert names[0] == ("(5.7,11.9)", "BLOCKING", ["19.1 m", "8 m"])
    assert sorted(names[1:]) == [("(-17.9,-5.5)", "EXEMPT-PATH RISK", ["19.1 m", "8 m"]), ("(-17.9,-6.7)", "EXEMPT-PATH RISK", ["19.1 m", "8 m"])]
