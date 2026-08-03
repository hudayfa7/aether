#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

import os
import sys
import tempfile

import yaml

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, ExecuteProcess, OpaqueFunction
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

from aether_pilot.altitude import (
    MAX_ALT_M_ENU,
    MIN_ALT_M_ENU,
    TAKEOFF_ALT_M_ENU,
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from n_drone_layout import (  # noqa: E402  (import after sys.path setup, by design)
    build_bridge_entries,
    camera_frame_for,
    compute_ring_poses,
    format_spawn_pose,
    px4_owned_str_to_bool,
    target_sys_id_for,
    world_name_from_sdf,
)


SHIM_DIR = os.path.expanduser("~/aether_ws/scripts")

CAM_X, CAM_Y, CAM_Z = "0.13233", "0", "0.26078"

_TARGET_POSE_COLORS = [
    "0; 255; 0",
    "255; 165; 0",
    "0; 170; 255",
    "255; 0; 255",
    "255; 255; 0",
    "0; 255; 255",
]


def _drone_rviz_group(drone_id: int) -> dict:
    ns = f"drone_{drone_id}"
    color = _TARGET_POSE_COLORS[(drone_id - 1) % len(_TARGET_POSE_COLORS)]
    return {
        "Class": "rviz_common/Group",
        "Name": f"Drone {drone_id} Group",
        "Enabled": True,
        "Displays": [
            {
                "Alpha": 1,
                "Autocompute Intensity Bounds": True,
                "Autocompute Value Bounds": {
                    "Max Value": 10,
                    "Min Value": -10,
                    "Value": True,
                },
                "Axis": "Z",
                "Channel Name": "intensity",
                "Class": "rviz_default_plugins/PointCloud2",
                "Color": "255; 255; 255",
                "Color Transformer": "RGB8",
                "Decay Time": 0,
                "Enabled": True,
                "Invert Rainbow": False,
                "Max Color": "255; 255; 255",
                "Max Intensity": 4096,
                "Min Color": "0; 0; 0",
                "Min Intensity": 0,
                "Name": f"Voxel Grid (D{drone_id})",
                "Position Transformer": "XYZ",
                "Selectable": True,
                "Size (Pixels)": 3,
                "Size (m)": 0.20000000298023224,
                "Style": "Boxes",
                "Topic": {
                    "Depth": 1,
                    "Durability Policy": "Transient Local",
                    "History Policy": "Keep Last",
                    "Reliability Policy": "Reliable",
                    "Value": f"/{ns}/aether/viz/voxel_grid",
                },
                "Use Fixed Frame": True,
                "Use rainbow": True,
                "Value": True,
            },
            {
                "Class": "rviz_default_plugins/MarkerArray",
                "Enabled": True,
                "Name": f"Candidates (D{drone_id})",
                "Namespaces": {},
                "Topic": {
                    "Depth": 1,
                    "Durability Policy": "Transient Local",
                    "History Policy": "Keep Last",
                    "Reliability Policy": "Reliable",
                    "Value": f"/{ns}/aether/viz/candidates",
                },
                "Value": True,
                "Queue Size": 1000,
            },
            {
                "Class": "rviz_default_plugins/Marker",
                "Enabled": True,
                "Name": f"Target Arrow (D{drone_id})",
                "Namespaces": {},
                "Topic": {
                    "Depth": 1,
                    "Durability Policy": "Transient Local",
                    "History Policy": "Keep Last",
                    "Reliability Policy": "Reliable",
                    "Value": f"/{ns}/aether/viz/target",
                },
                "Value": True,
            },
            {
                "Alpha": 1,
                "Axes Length": 1,
                "Axes Radius": 0.10000000149011612,
                "Class": "rviz_default_plugins/Pose",
                "Color": color,
                "Enabled": True,
                "Head Length": 0.30000001192092896,
                "Head Radius": 0.10000000149011612,
                "Name": f"Target Pose (D{drone_id})",
                "Shaft Length": 1,
                "Shaft Radius": 0.05000000074505806,
                "Shape": "Arrow",
                "Topic": {
                    "Depth": 5,
                    "Durability Policy": "Volatile",
                    "History Policy": "Keep Last",
                    "Reliability Policy": "Reliable",
                    "Value": f"/{ns}/aether/target",
                },
                "Value": True,
            },
            {
                "Class": "rviz_default_plugins/MarkerArray",
                "Enabled": True,
                "Name": f"Graph Nodes (D{drone_id})",
                "Namespaces": {},
                "Topic": {
                    "Depth": 1,
                    "Durability Policy": "Transient Local",
                    "History Policy": "Keep Last",
                    "Reliability Policy": "Reliable",
                    "Value": f"/{ns}/aether/viz/graph_nodes",
                },
                "Value": True,
                "Queue Size": 2000,
            },
            {
                "Class": "rviz_default_plugins/Marker",
                "Enabled": True,
                "Name": f"Graph Edges (D{drone_id})",
                "Namespaces": {},
                "Topic": {
                    "Depth": 1,
                    "Durability Policy": "Transient Local",
                    "History Policy": "Keep Last",
                    "Reliability Policy": "Reliable",
                    "Value": f"/{ns}/aether/viz/graph_edges",
                },
                "Value": True,
            },
            {
                "Class": "rviz_default_plugins/MarkerArray",
                "Enabled": True,
                "Name": f"Global Path (D{drone_id})",
                "Namespaces": {},
                "Topic": {
                    "Depth": 1,
                    "Durability Policy": "Transient Local",
                    "History Policy": "Keep Last",
                    "Reliability Policy": "Reliable",
                    "Value": f"/{ns}/aether/viz/global_path",
                },
                "Value": True,
            },
            {
                "Class": "rviz_default_plugins/MarkerArray",
                "Enabled": True,
                "Name": f"Frontiers (D{drone_id})",
                "Namespaces": {},
                "Topic": {
                    "Depth": 1,
                    "Durability Policy": "Transient Local",
                    "History Policy": "Keep Last",
                    "Reliability Policy": "Reliable",
                    "Value": f"/{ns}/aether/viz/frontiers",
                },
                "Value": True,
            },
        ],
    }


def _build_rviz_config(num_drones: int) -> dict:
    displays = [
        {
            "Alpha": 0.5,
            "Cell Size": 1,
            "Class": "rviz_default_plugins/Grid",
            "Color": "160; 160; 164",
            "Enabled": True,
            "Line Style": {
                "Line Width": 0.029999999329447746,
                "Value": "Lines",
            },
            "Name": "Grid",
            "Normal Cell Count": 0,
            "Offset": {"X": 0, "Y": 0, "Z": 0},
            "Plane": "XY",
            "Plane Cell Count": 40,
            "Reference Frame": "<Fixed Frame>",
            "Value": True,
        },
        {
            "Class": "rviz_default_plugins/TF",
            "Enabled": True,
            "Name": "TF",
            "Show Arrows": False,
            "Show Axes": True,
            "Show Names": True,
            "Marker Scale": 1,
            "Tree": {},
            "Value": True,
            "Update Interval": 0,
        },
    ]
    for k in range(1, num_drones + 1):
        displays.append(_drone_rviz_group(k))

    return {
        "Panels": [
            {
                "Class": "rviz_common/Displays",
                "Help Height": 78,
                "Name": "Displays",
                "Property Tree Widget": {
                    "Expanded": ["/Global Options1"],
                    "Splitter Ratio": 0.5,
                },
                "Tree Height": 700,
            },
            {
                "Class": "rviz_common/Views",
                "Expanded": ["/Current View1"],
                "Name": "Views",
                "Splitter Ratio": 0.5,
            },
        ],
        "Visualization Manager": {
            "Class": "",
            "Displays": displays,
            "Enabled": True,
            "Global Options": {
                "Background Color": "48; 48; 48",
                "Fixed Frame": "map",
                "Frame Rate": 30,
            },
            "Name": "root",
            "Tools": [
                {"Class": "rviz_default_plugins/MoveCamera"},
                {"Class": "rviz_default_plugins/Select"},
                {"Class": "rviz_default_plugins/FocusCamera"},
                {"Class": "rviz_default_plugins/Measure"},
            ],
            "Transformation": {
                "Current": {"Class": "rviz_default_plugins/TF"},
            },
            "Value": True,
            "Views": {
                "Current": {
                    "Class": "rviz_default_plugins/Orbit",
                    "Distance": 40,
                    "Enable Stereo Rendering": {
                        "Stereo Eye Separation": 0.05999999865889549,
                        "Stereo Focal Distance": 1,
                        "Swap Stereo Eyes": False,
                        "Value": False,
                    },
                    "Focal Point": {"X": 0, "Y": 0, "Z": 0},
                    "Focal Shape Fixed Size": True,
                    "Focal Shape Size": 0.05000000074505806,
                    "Invert Z Axis": False,
                    "Name": "Current View",
                    "Near Clip Distance": 0.009999999776482582,
                    "Pitch": 0.785398006439209,
                    "Target Frame": "<Fixed Frame>",
                    "Value": "Orbit (rviz)",
                    "Yaw": 0.785398006439209,
                },
                "Saved": None,
            },
        },
        "Window Geometry": {
            "Displays": {"collapsed": False},
            "Height": 900,
            "Hide Left Dock": False,
            "Hide Right Dock": False,
            "Width": 1600,
        },
    }


def _make_drone_entries(
    drone_id,
    use_sim_time,
    swarm_penalty,
    max_alt,
    takeoff_alt,
    gain_band_margin_z,
    gain_band_mode,
    spawn_pose_gz,
):
    namespace = f"drone_{drone_id}"
    camera_frame = camera_frame_for(drone_id)
    return [
        Node(
            package="tf2_ros",
            executable="static_transform_publisher",
            name=f"static_cam_tf_{namespace}",
            arguments=[
                "--x", CAM_X, "--y", CAM_Y, "--z", CAM_Z,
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
        Node(
            package="aether_pilot",
            executable="pilot_node",
            name=f"aether_pilot_{namespace}",
            arguments=[
                "--namespace", namespace,
                "--drone-id", str(drone_id),
                "--target-sys-id", str(target_sys_id_for(drone_id)),
                "--max-alt", str(max_alt),
                "--takeoff-alt", str(takeoff_alt),
                "--expected-spawn-gz", format_spawn_pose(spawn_pose_gz),
            ],
            parameters=[{"use_sim_time": use_sim_time}],
            output="screen",
        ),
        Node(
            package="aether_ros_bridge",
            executable="exploration_node",
            name="aether_exploration",
            namespace=namespace,
            parameters=[
                {"use_sim_time": use_sim_time},
                {"drone_id": drone_id},
                {"swarm_penalty": swarm_penalty},
                {
                    "flight_band_min_z": MIN_ALT_M_ENU,
                    "flight_band_max_z": max_alt,
                    "gain_band_margin_z": gain_band_margin_z,
                    "gain_band_mode": gain_band_mode,
                },
            ],
            remappings=[
                ("/tf", "/tf"),
                ("/tf_static", "/tf_static"),
            ],
            output="screen",
        ),
    ]


def _make_sim_entries(num_drones, world_name, poses, px4_dir):
    actions = [
        ExecuteProcess(
            cmd=["MicroXRCEAgent", "udp4", "-p", "8888"],
            output="screen",
        )
    ]

    for k in range(1, num_drones + 1):
        px4_env = {
            "PX4_UXRCE_DDS_NS": f"drone_{k}",
            "PX4_SYS_AUTOSTART": "4002",
            "PX4_GZ_MODEL": "x500_depth",
            "PX4_GZ_MODEL_POSE": format_spawn_pose(poses[k - 1]),
        }
        if k == 1:
            px4_env["PX4_GZ_WORLD"] = world_name
        else:
            px4_env["PX4_GZ_STANDALONE"] = "1"
        actions.append(
            ExecuteProcess(
                cmd=["./build/px4_sitl_default/bin/px4", "-i", str(k)],
                cwd=px4_dir,
                additional_env=px4_env,
                output="screen",
            )
        )
    return actions


def _launch_setup(context, *args, **kwargs):
    num_drones = int(LaunchConfiguration("num_drones").perform(context))
    world_path = LaunchConfiguration("world").perform(context)
    enable_rviz = LaunchConfiguration("rviz").perform(context).lower() == "true"
    px4_owned = px4_owned_str_to_bool(
        LaunchConfiguration("px4_owned").perform(context)
    )
    radius = float(LaunchConfiguration("radius").perform(context))
    px4_dir = os.path.expanduser(LaunchConfiguration("px4_dir").perform(context))
    use_sim_time = LaunchConfiguration("use_sim_time")
    swarm_penalty = LaunchConfiguration("swarm_penalty")

    max_alt = float(LaunchConfiguration("max_alt").perform(context))
    takeoff_alt = float(LaunchConfiguration("takeoff_alt").perform(context))
    gain_band_margin_z = float(
        LaunchConfiguration("gain_band_margin_z").perform(context)
    )
    gain_band_mode = (
        1
        if px4_owned_str_to_bool(
            LaunchConfiguration("gain_band_enabled").perform(context)
        )
        else 0
    )

    if num_drones < 1:
        raise ValueError(f"num_drones must be >= 1 (got {num_drones})")

    world_name = world_name_from_sdf(world_path)

    poses = compute_ring_poses(num_drones, radius, 0.1)

    bridge_entries = build_bridge_entries(num_drones, world_name)
    bridge_yaml = tempfile.NamedTemporaryFile(
        mode="w", suffix="_aether_bridge.yaml", delete=False
    )
    yaml.safe_dump(bridge_entries, bridge_yaml, default_flow_style=False, sort_keys=False)
    bridge_yaml.close()

    bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        name="aether_gz_bridge",
        parameters=[
            {"use_sim_time": use_sim_time},
            {"config_file": bridge_yaml.name},
        ],
        output="screen",
    )

    if px4_owned:
        actions = _make_sim_entries(num_drones, world_name, poses, px4_dir)
    else:
        actions = []
    actions.append(bridge)
    for k in range(1, num_drones + 1):
        actions.extend(
            _make_drone_entries(
                k,
                use_sim_time,
                swarm_penalty,
                max_alt,
                takeoff_alt,
                gain_band_margin_z,
                gain_band_mode,
                poses[k - 1],
            )
        )

    if enable_rviz:
        rviz_config = tempfile.NamedTemporaryFile(
            mode="w", suffix="_aether_n_drones.rviz", delete=False
        )
        yaml.safe_dump(_build_rviz_config(num_drones), rviz_config, default_flow_style=False)
        rviz_config.close()
        actions.append(
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                arguments=["-d", rviz_config.name],
                parameters=[{"use_sim_time": use_sim_time}],
                output="screen",
            )
        )

    return actions


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument(
            "num_drones",
            default_value="2",
            description="Number of drones (1-indexed; N=2 reproduces WS2).",
        ),
        DeclareLaunchArgument(
            "world",
            description=(
                "Path to the SDF world file. REQUIRED — no default. Its "
                "<world name=...> is parsed in BOTH modes to build the bridge "
                "gz topic paths. With px4_owned:=true (default) the world is "
                "loaded by drone-1 PX4 via PX4_GZ_WORLD (SA-3: <name>.sdf must "
                "be on PX4's worlds dir / GZ_SIM_RESOURCE_PATH); with "
                "px4_owned:=false the operator loads it via their manual PX4. "
                "Missing <world name=...> aborts launch (fail-loud)."
            ),
        ),
        DeclareLaunchArgument(
            "swarm_penalty",
            default_value="0.5",
            description=(
                "C3 gain-penalty scale. Valid range [0.0, 1.0] inclusive. "
                "A/B test: 0.0 = penalty disabled (control), 0.5 = spec "
                "default (with swarm coordination). Applied to all drones "
                "symmetrically (homogeneous-parameters assumption)."
            ),
        ),
        DeclareLaunchArgument(
            "max_alt",
            default_value=str(MAX_ALT_M_ENU),
            description=(
                "ENU altitude-band ceiling, metres. ONE override feeds "
                "BOTH consumers: every pilot's --max-alt argv AND every "
                "exploration node's flight_band_max_z param. Default is "
                "the pilot package constant "
                "aether_pilot.altitude.MAX_ALT_M_ENU. The band FLOOR is "
                "the non-tunable constant MIN_ALT_M_ENU (deliberately no "
                "launch arg: a planner-only floor knob would manufacture "
                "pilot/planner band divergence)."
            ),
        ),
        DeclareLaunchArgument(
            "takeoff_alt",
            default_value=str(TAKEOFF_ALT_M_ENU),
            description=(
                "ENU takeoff altitude, metres — pilot argv --takeoff-alt "
                "ONLY (the exploration node declares no takeoff "
                "parameter; shipping it one would be a silently-ignored "
                "landmine). Default is "
                "aether_pilot.altitude.TAKEOFF_ALT_M_ENU."
            ),
        ),
        DeclareLaunchArgument(
            "gain_band_margin_z",
            default_value="0.0",
            description=(
                "Gain-band carve margin, metres — exploration node param "
                "ONLY (a planner quantity; the pilot has no margin). The "
                "Rust core derives the gain band as [flight_min - margin, "
                "flight_max + margin]; the launch layer does NO band "
                "arithmetic. Launch-arg literal default 0.0 (DEC-5 "
                "mechanism; value amended 1.0 -> 0.0 by run-4 FIX-1)."
            ),
        ),
        DeclareLaunchArgument(
            "gain_band_enabled",
            default_value="true",
            description=(
                "true (default) -> gain_band_mode 1 on every exploration "
                "node: band-aware UNKNOWN counting is ARMED (the EX6 live "
                "flip). false -> mode 0 (legacy 3D gain — the negative "
                "control that reproduces the pre-fix park). Strict bool "
                "vocabulary true/false/1/0, case-insensitive; any other "
                "token ABORTS the launch (fail-loud: a typo must never "
                "silently run band-off)."
            ),
        ),
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="true",
            description="Use Gazebo sim clock (WS2 always runs in sim).",
        ),
        DeclareLaunchArgument(
            "rviz",
            default_value="true",
            description="Launch rviz2 with a generated N-group config.",
        ),
        DeclareLaunchArgument(
            "px4_owned",
            default_value="true",
            description=(
                "true (default, C6b) = launcher owns the sim layer (1 "
                "MicroXRCEAgent + N PX4 ExecuteProcess; one-command "
                "bring-up). false = launcher spawns NEITHER the agent NOR "
                "PX4; the operator runs MicroXRCEAgent + PX4 manually in N "
                "terminals for a per-drone pxh> console. The ROS side "
                "(bridge, per-drone TF/odom/pilot/AETHER, RViz) is identical "
                "in both modes; world:= stays REQUIRED and is parsed in both. "
                "Bool-like, case-insensitive (true/false/1/0); fail-loud on a "
                "typo. Spec-adjacent escape hatch."
            ),
        ),
        DeclareLaunchArgument(
            "radius",
            default_value="2.5",
            description=(
                "Ring-layout spawn radius in metres (C6b). Drones spawn on a "
                "circle of this radius; radius=2.5 with num_drones=2 reproduces "
                "the WS2 poses (-2.5,0,0.1)/(2.5,0,0.1). Tune up per world to "
                "avoid spawn-in-wall (feeds C7/C8). Spec-adjacent escape hatch."
            ),
        ),
        DeclareLaunchArgument(
            "px4_dir",
            default_value="~/PX4-Autopilot",
            description=(
                "PX4-Autopilot checkout dir (C6b); cwd for each PX4 SITL "
                "ExecuteProcess (`./build/px4_sitl_default/bin/px4 -i K`). "
                "Tilde-expanded. Spec-adjacent escape hatch."
            ),
        ),
        OpaqueFunction(function=_launch_setup),
    ])
