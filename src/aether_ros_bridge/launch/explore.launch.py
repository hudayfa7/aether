#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# The planner node alone, for a drone that brings its own /odom and /cloud.
# The namespace arg and the drone_id param are independent; set them consistently.

import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

# Import only the ROS-free altitude module; pilot_node would need px4_msgs sourced.
from aether_pilot.altitude import MAX_ALT_M_ENU, MIN_ALT_M_ENU

# ros2 launch does not put this file's directory on sys.path.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from n_drone_layout import px4_owned_str_to_bool  # noqa: E402  (import after sys.path setup, by design)


def _launch_setup(context, *args, **kwargs):
    use_sim_time = LaunchConfiguration('use_sim_time')
    namespace = LaunchConfiguration('namespace')

    max_alt = float(LaunchConfiguration('max_alt').perform(context))
    gain_band_margin_z = float(
        LaunchConfiguration('gain_band_margin_z').perform(context)
    )
    gain_band_mode = (
        1
        if px4_owned_str_to_bool(
            LaunchConfiguration('gain_band_enabled').perform(context)
        )
        else 0
    )

    return [
        Node(
            package='aether_ros_bridge',
            executable='exploration_node',
            name='aether_exploration',
            namespace=namespace,
            output='screen',
            parameters=[
                {'use_sim_time': use_sim_time},
                {
                    'flight_band_min_z': MIN_ALT_M_ENU,
                    'flight_band_max_z': max_alt,
                    'gain_band_margin_z': gain_band_margin_z,
                    'gain_band_mode': gain_band_mode,
                },
            ],
            remappings=[
            ]
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            'use_sim_time',
            default_value='false',
            description='Use simulation (Gazebo) clock if true'
        ),
        DeclareLaunchArgument(
            'namespace',
            default_value='',
            description='ROS node namespace (empty = root; set e.g. drone_1 for multi-drone)'
        ),
        DeclareLaunchArgument(
            'max_alt',
            default_value=str(MAX_ALT_M_ENU),
            description=(
                'ENU altitude-band ceiling, metres -> node param '
                'flight_band_max_z. Default is the pilot package constant '
                'aether_pilot.altitude.MAX_ALT_M_ENU. The band floor is '
                'the non-tunable constant MIN_ALT_M_ENU (no launch arg, '
                'by design).'
            ),
        ),
        DeclareLaunchArgument(
            'gain_band_margin_z',
            default_value='0.0',
            description=(
                'Gain-band carve margin, metres (planner-only quantity). '
                'The planner derives the gain band as [flight_min - '
                'margin, flight_max + margin].'
            ),
        ),
        DeclareLaunchArgument(
            'gain_band_enabled',
            default_value='true',
            description=(
                'true (default) -> gain_band_mode 1 (gain counts only '
                'UNKNOWN voxels inside the gain band). false -> mode 0 (3D gain). '
                'Strict true/false/1/0, case-insensitive; any other value '
                'aborts the launch.'
            ),
        ),
        OpaqueFunction(function=_launch_setup),
    ])
