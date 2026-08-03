#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

import os
import sys

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from aether_pilot.altitude import MAX_ALT_M_ENU, MIN_ALT_M_ENU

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
                'The Rust core derives the gain band as [flight_min - '
                'margin, flight_max + margin]; the launch layer does NO '
                'band arithmetic. Launch-arg literal default 0.0 (DEC-5 '
                'mechanism; value amended 1.0 -> 0.0 by run-4 FIX-1).'
            ),
        ),
        DeclareLaunchArgument(
            'gain_band_enabled',
            default_value='false',
            description=(
                'DEFAULT FALSE: bare explore.launch.py keeps the legacy '
                'mode-0 planner behaviour (3D gain) as a negative '
                'control. true -> gain_band_mode 1 (band-aware UNKNOWN '
                'counting). Strict bool vocabulary true/false/1/0, '
                'case-insensitive; any other token ABORTS the launch '
                '(fail-loud).'
            ),
        ),
        OpaqueFunction(function=_launch_setup),
    ])
