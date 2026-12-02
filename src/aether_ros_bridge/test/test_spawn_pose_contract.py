# SPDX-License-Identifier: Apache-2.0
"""The launcher's spawn-pose formatter and the pilot's parser must agree."""
from aether_pilot.cli import parse_spawn_pose_gz
from n_drone_layout import compute_ring_poses, format_spawn_pose


def test_spawn_pose_roundtrip_ring_layout_and_runsheet_anchor():
    for n in (1, 2, 4):
        for pose in compute_ring_poses(n, 2.5, 0.1):
            parsed = parse_spawn_pose_gz(format_spawn_pose(pose))
            for parsed_c, ring_c in zip(parsed, pose):
                assert abs(parsed_c - ring_c) <= 5e-7
    drone1 = compute_ring_poses(1, 2.5, 0.1)[0]
    declared = parse_spawn_pose_gz(format_spawn_pose(drone1))
    assert declared == (-2.5, 0.0, 0.1)
    assert declared == parse_spawn_pose_gz("-2.5,0,0.1")


def test_spawn_pose_format_never_scientific():
    saw_fp_noise = False
    for n in range(1, 7):
        for pose in compute_ring_poses(n, 2.5, 0.1):
            if pose[1] != 0.0 and abs(pose[1]) < 1e-12:
                saw_fp_noise = True
            formatted = format_spawn_pose(pose)
            assert "e" not in formatted and "E" not in formatted
    assert saw_fp_noise
