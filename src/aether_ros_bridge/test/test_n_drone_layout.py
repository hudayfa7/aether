# SPDX-License-Identifier: Apache-2.0
import math

import pytest

from n_drone_layout import (
    build_bridge_entries,
    camera_frame_for,
    compute_ring_poses,
    px4_owned_str_to_bool,
    sim_action_count,
    target_sys_id_for,
    world_name_from_sdf,
)


def test_bridge_entries_cardinality_is_n_plus_one_with_single_clock():
    for n in (1, 2, 4, 10):
        entries = build_bridge_entries(n, "default")
        assert len(entries) == n + 1
        clock_entries = [e for e in entries if e["ros_topic_name"] == "/clock"]
        assert len(clock_entries) == 1


def test_bridge_entries_clouds_are_one_indexed_no_drone_zero():
    entries = build_bridge_entries(3, "default")
    ros_topics = {e["ros_topic_name"] for e in entries}
    assert "/drone_0/cloud" not in ros_topics
    assert ros_topics == {"/clock", "/drone_1/cloud", "/drone_2/cloud", "/drone_3/cloud"}


def test_bridge_entries_embed_derived_world_name_never_default():
    entries = build_bridge_entries(2, "warehouse")
    clouds = [e for e in entries if e["ros_topic_name"] != "/clock"]
    assert clouds
    for cloud in clouds:
        assert cloud["gz_topic_name"].startswith("/world/warehouse/model/x500_depth_")
        assert "/world/default/" not in cloud["gz_topic_name"]


def test_bridge_entries_oakd_lite_path_byte_for_byte_n1_default():
    entries = build_bridge_entries(1, "default")
    cloud = next(e for e in entries if e["ros_topic_name"] == "/drone_1/cloud")
    assert cloud["gz_topic_name"] == (
        "/world/default/model/x500_depth_1/link/OakD-Lite/base_link/"
        "sensor/StereoOV7251/depth_image/points"
    )


def test_bridge_entries_cloud_types_and_direction():
    entries = build_bridge_entries(4, "default")
    clouds = [e for e in entries if e["ros_topic_name"] != "/clock"]
    assert len(clouds) == 4
    for cloud in clouds:
        assert cloud["direction"] == "GZ_TO_ROS"
        assert cloud["gz_type_name"] == "gz.msgs.PointCloudPacked"
        assert cloud["ros_type_name"] == "sensor_msgs/msg/PointCloud2"


def test_camera_frame_for_drone_two_exact_string():
    assert camera_frame_for(2) == "x500_depth_2/OakD-Lite/base_link/StereoOV7251"


def test_camera_frame_for_drone_one_is_one_indexed():
    frame = camera_frame_for(1)
    assert "x500_depth_1/" in frame
    assert "x500_depth_0/" not in frame


def test_target_sys_id_is_drone_id_plus_one():
    assert [target_sys_id_for(k) for k in (1, 2, 3, 4)] == [2, 3, 4, 5]


def test_world_name_from_sdf_extracts_internal_name(tmp_path):
    sdf = tmp_path / "scene.sdf"
    sdf.write_text(
        '<?xml version="1.0"?>\n'
        '<sdf version="1.9">\n'
        '  <world name="cluttered_room">\n'
        "    <gravity>0 0 -9.8</gravity>\n"
        "  </world>\n"
        "</sdf>\n"
    )
    assert world_name_from_sdf(str(sdf)) == "cluttered_room"


def test_world_name_from_sdf_default_named_world_yields_default(tmp_path):
    sdf = tmp_path / "default.sdf"
    sdf.write_text(
        '<sdf version="1.9"><world name="default"></world></sdf>\n'
    )
    assert world_name_from_sdf(str(sdf)) == "default"


def test_world_name_from_sdf_missing_name_raises(tmp_path):
    sdf = tmp_path / "noname.sdf"
    sdf.write_text(
        '<sdf version="1.9">\n'
        "  <world>\n"
        "    <gravity>0 0 -9.8</gravity>\n"
        "  </world>\n"
        "</sdf>\n"
    )
    with pytest.raises(ValueError):
        world_name_from_sdf(str(sdf))


def test_ring_poses_n2_reproduces_ws2_spawn_poses():
    poses = compute_ring_poses(2, 2.5, 0.1)
    assert len(poses) == 2
    assert poses[0] == pytest.approx((-2.5, 0.0, 0.1), abs=1e-6)
    assert poses[1] == pytest.approx((2.5, 0.0, 0.1), abs=1e-6)


def test_ring_poses_all_lie_on_circle_of_radius():
    radius = 3.7
    for n in (1, 2, 3, 4, 6, 10):
        for x, y, _z in compute_ring_poses(n, radius, 0.1):
            assert math.hypot(x, y) == pytest.approx(radius, abs=1e-9)


def test_ring_poses_equal_angular_spacing():
    for n in (3, 4, 5, 7):
        poses = compute_ring_poses(n, 2.5, 0.1)
        angles = [math.atan2(y, x) for x, y, _z in poses]
        expected_gap = 2.0 * math.pi / n
        for k in range(n):
            gap = (angles[(k + 1) % n] - angles[k]) % (2.0 * math.pi)
            assert gap == pytest.approx(expected_gap, abs=1e-9)


def test_ring_poses_z_is_uniform_and_exact():
    z = 1.75
    for n in (1, 2, 4):
        for _x, _y, pose_z in compute_ring_poses(n, 2.5, z):
            assert pose_z == z


def test_ring_poses_n4_four_distinct_poses():
    poses = compute_ring_poses(4, 2.5, 0.1)
    assert len(poses) == 4
    dists = [
        math.hypot(poses[i][0] - poses[j][0], poses[i][1] - poses[j][1])
        for i in range(4)
        for j in range(i + 1, 4)
    ]
    assert min(dists) > 0.0


def test_ring_poses_n1_single_pose_on_ring_no_special_case():
    poses = compute_ring_poses(1, 2.5, 0.1)
    assert len(poses) == 1
    x, y, _z = poses[0]
    assert math.hypot(x, y) == pytest.approx(2.5, abs=1e-9)


def test_px4_owned_default_string_is_true():
    assert px4_owned_str_to_bool("true") is True


def test_px4_owned_str_to_bool_truthy_and_falsy_sets():
    for truthy in ("true", "True", "TRUE", "1"):
        assert px4_owned_str_to_bool(truthy) is True
    for falsy in ("false", "False", "FALSE", "0"):
        assert px4_owned_str_to_bool(falsy) is False


def test_px4_owned_str_to_bool_rejects_unknown_token():
    for bad in ("fasle", "yes", "no", "", "tru"):
        with pytest.raises(ValueError):
            px4_owned_str_to_bool(bad)


def test_sim_action_count_owned_is_n_plus_one():
    for n in (1, 2, 4):
        assert sim_action_count(True, n) == n + 1


def test_sim_action_count_unowned_is_zero():
    for n in (1, 2, 4):
        assert sim_action_count(False, n) == 0
