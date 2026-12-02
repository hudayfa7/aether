# SPDX-License-Identifier: Apache-2.0
"""Tests the RViz display group the launcher generates for each drone."""
import importlib.util
import os

import pytest

pytest.importorskip(
    "launch", reason="EX11 display tests need the ROS `launch` package"
)
pytest.importorskip(
    "launch_ros", reason="EX11 display tests need the ROS `launch_ros` package"
)

_PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_LAUNCH_DIR = os.path.join(_PKG_ROOT, "launch")


def _load_launch_module(filename, module_name):
    spec = importlib.util.spec_from_file_location(
        module_name, os.path.join(_LAUNCH_DIR, filename)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def n_drones_mod():
    return _load_launch_module(
        "aether_n_drones_full.launch.py", "ex11_n_drones_launch"
    )


def _viz_topic_values(group, drone_id):
    """A list, not a set, so duplicate displays on one topic stay visible."""
    prefix = f"/drone_{drone_id}/aether/viz/"
    return [
        d["Topic"]["Value"]
        for d in group["Displays"]
        if "Topic" in d and d["Topic"]["Value"].startswith(prefix)
    ]


def test_generated_rviz_group_has_frontier_marker_display(n_drones_mod):
    for k in (1, 3):
        group = n_drones_mod._drone_rviz_group(k)
        matches = [
            d
            for d in group["Displays"]
            if d.get("Class") == "rviz_default_plugins/MarkerArray"
            and d.get("Topic", {}).get("Value")
            == f"/drone_{k}/aether/viz/frontiers"
        ]
        assert len(matches) == 1, (
            f"expected exactly one frontiers MarkerArray display for "
            f"drone {k}, got {len(matches)}"
        )


def test_generated_rviz_group_topics_cover_all_viz_topics(n_drones_mod):
    for k in (1, 3):
        group = n_drones_mod._drone_rviz_group(k)
        values = _viz_topic_values(group, k)
        expected = {
            f"/drone_{k}/aether/viz/{topic}"
            for topic in (
                "voxel_grid",
                "candidates",
                "target",
                "graph_nodes",
                "graph_edges",
                "global_path",
                "frontiers",
            )
        }
        assert len(values) == len(expected), (
            f"drone {k}: expected {len(expected)} viz displays, got "
            f"{len(values)}: {sorted(values)}"
        )
        assert set(values) == expected, (
            f"drone {k}: generated viz displays diverge from the "
            f"publisher set — got {sorted(values)}, expected "
            f"{sorted(expected)}"
        )
