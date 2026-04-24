#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


SHIM_DIR = os.path.expanduser("~/aether_ws/scripts")


def make_drone_entries(
    drone_id: int,
    namespace: str,
    camera_frame: str,
    config: str,
    use_sim_time: LaunchConfiguration,
    swarm_penalty: LaunchConfiguration,
):
    cam_x, cam_y, cam_z = "0.13233", "0", "0.26078"

    return [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name=f"static_cam_tf_{namespace}",
            arguments=[
                "--x", cam_x, "--y", cam_y, "--z", cam_z,
                "--frame-id", f"{namespace}/base_link",
                "--child-frame-id", camera_frame,
            ],
            parameters=[{"use_sim_time": use_sim_time}],
            output="screen",
        ),
        ExecuteProcess(
            cmd=[
                "python3", os.path.join(SHIM_DIR, "px4_odom_shim.py"),
                "--namespace", namespace,
                "--ros-args", "-p", "use_sim_time:=true",
            ],
            output="screen",
        ),
        ExecuteProcess(
            cmd=[
                "python3", os.path.join(SHIM_DIR, "aether_to_px4_pilot.py"),
                "--namespace", namespace,
                "--drone-id", str(drone_id),
                "--ros-args", "-p", "use_sim_time:=true",
            ],
            output="screen",
        ),
        Node(
            package="aether_ros_bridge",
            executable="exploration_node",
            name="aether_exploration",
            namespace=namespace,
            parameters=[
                config,
                {"use_sim_time": use_sim_time},
                {"drone_id": drone_id},
                {"swarm_penalty": swarm_penalty},
            ],
            remappings=[
                ("/tf", "/tf"),
                ("/tf_static", "/tf_static"),
            ],
            output="screen",
        ),
    ]


def generate_launch_description():
    pkg_share = get_package_share_directory("aether_ros_bridge")
    config = os.path.join(pkg_share, "config", "planner_params.yaml")
    bridge_yaml = os.path.join(pkg_share, "config", "aether_2_drones_bridge.yaml")

    use_sim_time = LaunchConfiguration("use_sim_time")
    swarm_penalty = LaunchConfiguration("swarm_penalty")
    camera_frame_1 = "x500_depth_1/OakD-Lite/base_link/StereoOV7251"
    camera_frame_2 = "x500_depth_2/OakD-Lite/base_link/StereoOV7251"

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="aether_gz_bridge",
        parameters=[
            {"use_sim_time": use_sim_time},
            {"config_file": bridge_yaml},
        ],
        output="screen",
    )

    drone_1_entries = make_drone_entries(
        drone_id=1,
        namespace="drone_1",
        camera_frame=camera_frame_1,
        config=config,
        use_sim_time=use_sim_time,
        swarm_penalty=swarm_penalty,
    )
    drone_2_entries = make_drone_entries(
        drone_id=2,
        namespace="drone_2",
        camera_frame=camera_frame_2,
        config=config,
        use_sim_time=use_sim_time,
        swarm_penalty=swarm_penalty,
    )

    return LaunchDescription([
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="true",
            description="Use Gazebo sim clock (WS2 always runs in sim)",
        ),
        DeclareLaunchArgument(
            "swarm_penalty",
            default_value="0.5",
            description=(
                "C3 gain-penalty scale. Valid range [0.0, 1.0] inclusive. "
                "WS2 A/B test: 0.0 = penalty disabled (control), "
                "0.5 = spec default (with swarm coordination). "
                "Applied to both drones symmetrically."
            ),
        ),
        bridge,
        *drone_1_entries,
        *drone_2_entries,
    ])
