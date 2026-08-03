# SPDX-License-Identifier: Apache-2.0
import math
import re
from typing import Dict, List, Tuple


_CLOUD_GZ_TYPE = "gz.msgs.PointCloudPacked"
_CLOUD_ROS_TYPE = "sensor_msgs/msg/PointCloud2"
_CLOCK_GZ_TYPE = "gz.msgs.Clock"
_CLOCK_ROS_TYPE = "rosgraph_msgs/msg/Clock"
_DIRECTION_GZ_TO_ROS = "GZ_TO_ROS"


def build_bridge_entries(num_drones: int, world_name: str) -> List[Dict]:
    entries: List[Dict] = [
        {
            "ros_topic_name": "/clock",
            "gz_topic_name": "/clock",
            "ros_type_name": _CLOCK_ROS_TYPE,
            "gz_type_name": _CLOCK_GZ_TYPE,
            "direction": _DIRECTION_GZ_TO_ROS,
        }
    ]
    for k in range(1, num_drones + 1):
        gz_topic = (
            f"/world/{world_name}/model/x500_depth_{k}/link/OakD-Lite/"
            f"base_link/sensor/StereoOV7251/depth_image/points"
        )
        entries.append(
            {
                "ros_topic_name": f"/drone_{k}/cloud",
                "gz_topic_name": gz_topic,
                "ros_type_name": _CLOUD_ROS_TYPE,
                "gz_type_name": _CLOUD_GZ_TYPE,
                "direction": _DIRECTION_GZ_TO_ROS,
            }
        )
    return entries


def camera_frame_for(drone_id: int) -> str:
    return f"x500_depth_{drone_id}/OakD-Lite/base_link/StereoOV7251"


def world_name_from_sdf(sdf_path: str) -> str:
    with open(sdf_path, "r", encoding="utf-8") as fh:
        contents = fh.read()
    match = re.search(r'<world\b[^>]*\bname\s*=\s*["\']([^"\']+)["\']', contents)
    if match is None:
        raise ValueError(
            f"SDF {sdf_path!r} has no <world name=...>; refusing to default "
            "to 'default' (would silently bridge nothing)."
        )
    return match.group(1)


def target_sys_id_for(drone_id: int) -> int:
    return drone_id + 1


def px4_owned_str_to_bool(s: str) -> bool:
    token = s.strip().lower()
    if token in ("true", "1"):
        return True
    if token in ("false", "0"):
        return False
    raise ValueError(
        f"px4_owned={s!r} is not a recognised bool-like value; "
        "expected one of true/false/1/0 (case-insensitive)."
    )


def sim_action_count(px4_owned: bool, num_drones: int) -> int:
    return num_drones + 1 if px4_owned else 0


def compute_ring_poses(
    num_drones: int, radius: float, z: float
) -> List[Tuple[float, float, float]]:
    poses: List[Tuple[float, float, float]] = []
    for k in range(num_drones):
        theta = math.pi + 2.0 * math.pi * k / num_drones
        poses.append((radius * math.cos(theta), radius * math.sin(theta), z))
    return poses


def format_spawn_pose(pose: Tuple[float, float, float]) -> str:
    return f"{pose[0]:.6f},{pose[1]:.6f},{pose[2]:.6f}"
