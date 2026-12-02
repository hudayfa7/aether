# SPDX-License-Identifier: Apache-2.0
"""Importing aether_pilot.altitude must not pull in ROS or PX4 modules."""
import json
import os
import subprocess
import sys

import aether_pilot

_BANNED_PREFIXES = (
    "rclpy",
    "rcl",
    "px4_msgs",
    "geometry_msgs",
    "sensor_msgs",
    "nav_msgs",
    "rosidl",
    "builtin_interfaces",
)

# Runs in a fresh interpreter: other tests may already have loaded rclpy in this one.
_CHILD_SCRIPT = """\
import json
import sys

import aether_pilot.altitude  # the import under test

banned_prefixes = {banned!r}
loaded_banned = sorted(
    name for name in sys.modules
    if name.split(".")[0].startswith(banned_prefixes)
)
print(json.dumps({{
    "loaded_banned": loaded_banned,
    "pilot_node_cached": "aether_pilot.pilot_node" in sys.modules,
}}))
"""


def test_altitude_import_pulls_no_ros_or_px4_modules():
    package_parent = os.path.dirname(
        os.path.dirname(os.path.abspath(aether_pilot.__file__))
    )
    env = dict(os.environ)
    existing_pythonpath = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = (
        package_parent + os.pathsep + existing_pythonpath
        if existing_pythonpath
        else package_parent
    )

    result = subprocess.run(
        [sys.executable, "-c", _CHILD_SCRIPT.format(banned=_BANNED_PREFIXES)],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
    )

    assert result.returncode == 0, (
        "clean-interpreter `import aether_pilot.altitude` exited "
        f"{result.returncode} -- altitude.py (or something it now imports) "
        f"pulled in ROS/PX4 machinery. Child stderr:\n{result.stderr}"
    )

    report = json.loads(result.stdout)
    assert report["loaded_banned"] == [], (
        "importing aether_pilot.altitude dragged ROS/PX4 modules into "
        f"sys.modules: {report['loaded_banned']} -- altitude.py must stay "
        "import-free (the EX6 launch-time guarantee)"
    )
    assert report["pilot_node_cached"] is False, (
        "importing aether_pilot.altitude pulled in aether_pilot.pilot_node "
        "-- the exact chain that breaks launch-description generation on "
        "px4-less machines"
    )
