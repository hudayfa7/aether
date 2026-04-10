#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

import os
from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory('aether_ros_bridge'),
        'config',
        'planner_params.yaml'
    )

    return LaunchDescription([
        Node(
            package='aether_ros_bridge',
            executable='exploration_node',
            name='aether_exploration',
            output='screen',
            parameters=[config],
            remappings=[
            ]
        ),
    ])
