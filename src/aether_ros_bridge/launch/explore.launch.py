#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

import os
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory('aether_ros_bridge'),
        'config',
        'planner_params.yaml'
    )

    use_sim_time = LaunchConfiguration('use_sim_time')
    namespace = LaunchConfiguration('namespace')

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
        Node(
            package='aether_ros_bridge',
            executable='exploration_node',
            name='aether_exploration',
            namespace=namespace,
            output='screen',
            parameters=[config, {'use_sim_time': use_sim_time}],
            remappings=[
            ]
        ),
    ])
