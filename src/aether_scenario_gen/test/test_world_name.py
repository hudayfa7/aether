# SPDX-License-Identifier: Apache-2.0
import os
import sys
import xml.etree.ElementTree as ET

from aether_scenario_gen.generator import generate, render_sdf

# Import the bridge's ROS-free launch helper without colcon.
_BRIDGE_LAUNCH_DIR = os.path.abspath(
    os.path.join(
        os.path.dirname(__file__),
        "..",
        "..",
        "aether_ros_bridge",
        "launch",
    )
)
if _BRIDGE_LAUNCH_DIR not in sys.path:
    sys.path.insert(0, _BRIDGE_LAUNCH_DIR)

from n_drone_layout import world_name_from_sdf  # noqa: E402


def test_sdf_parses_as_xml():
    sdf = render_sdf(seed=42)
    ET.fromstring(sdf)


def test_root_is_sdf_with_exactly_one_world():
    root = ET.fromstring(render_sdf(seed=42))
    assert root.tag == "sdf"
    assert len(root.findall("world")) == 1


def test_world_name_is_deterministic_for_seed():
    root42 = ET.fromstring(render_sdf(seed=42))
    assert root42.find("world").get("name") == "aether_gen_seed_42"
    root7 = ET.fromstring(render_sdf(seed=7))
    assert root7.find("world").get("name") == "aether_gen_seed_7"


def test_world_name_from_sdf_resolves_generated_file(tmp_path):
    out = tmp_path / "seed_42.sdf"
    generate(seed=42, output=str(out))
    assert world_name_from_sdf(str(out)) == "aether_gen_seed_42"
