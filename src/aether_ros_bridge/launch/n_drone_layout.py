# SPDX-License-Identifier: Apache-2.0
"""ROS-free helpers computing topics, frames and spawn poses for the N-drone launcher."""
import math
import os
import re
from typing import Dict, List, Tuple


WORLD_FRAME = "world"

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
    """PX4 SITL `-i N` sets MAV_SYS_ID to N + 1."""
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


PX4_READY_TOKEN = "Ready for takeoff!"
INDOOR_EKF_SCRIPT = "px4_indoor_ekf.py"


class ReadyOnce:
    def __init__(self, token: str = PX4_READY_TOKEN) -> None:
        if not token:
            raise ValueError("ReadyOnce needs a non-empty token")
        self._token = token
        self._tail = ""
        self.fired = False

    def feed(self, chunk: str) -> bool:
        if self.fired:
            return False
        window = self._tail + chunk
        if self._token in window:
            self.fired = True
            self._tail = ""
            return True
        keep = len(self._token) - 1
        self._tail = window[-keep:] if keep > 0 else ""
        return False


def indoor_ekf_cmd(scripts_dir: str, drone_id: int, px4_dir: str) -> List[str]:
    return [
        "python3",
        os.path.join(scripts_dir, INDOOR_EKF_SCRIPT),
        "--instance", str(drone_id),
        "--px4-dir", px4_dir,
    ]


def ekf_hook_count(px4_owned: bool, num_drones: int) -> int:
    return num_drones if px4_owned else 0


def compute_ring_poses(
    num_drones: int, radius: float, z: float, spawn_angle_deg: float = 0.0
) -> List[Tuple[float, float, float]]:
    poses: List[Tuple[float, float, float]] = []
    alpha = math.radians(spawn_angle_deg)
    for k in range(num_drones):
        theta = math.pi + alpha + 2.0 * math.pi * k / num_drones
        poses.append((radius * math.cos(theta), radius * math.sin(theta), z))
    return poses


def map_frame_for(drone_id: int) -> str:
    return f"drone_{drone_id}/map"


def world_anchor_tf_args(
    drone_id: int, pose: Tuple[float, float, float]
) -> List[str]:
    x, y, z = format_spawn_pose(pose).split(",")
    return [
        "--x", x, "--y", y, "--z", z,
        "--frame-id", WORLD_FRAME,
        "--child-frame-id", map_frame_for(drone_id),
    ]


def gz_resource_path(models_dir: str, existing: str) -> str:
    """models_dir goes first so the vendored models win over PX4's and the Fuel cache."""
    entries = [e for e in existing.split(":") if e and e != models_dir]
    return ":".join([models_dir, *entries])


def format_spawn_pose(pose: Tuple[float, float, float]) -> str:
    """Fixed-point, never scientific notation, which would break PX4's pose-string parse."""
    return f"{pose[0]:.6f},{pose[1]:.6f},{pose[2]:.6f}"
