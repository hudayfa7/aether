# SPDX-License-Identifier: Apache-2.0
from setuptools import find_packages, setup

package_name = "aether_pilot"

setup(
    name=package_name,
    version="0.6.0",
    packages=find_packages(exclude=["test", "test.*"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="Hudayfa Sarfaraz",
    maintainer_email="221856717+hudayfa7@users.noreply.github.com",
    description=(
        "AETHER pilot: converts /aether/target (PoseStamped, ENU) into "
        "PX4 OFFBOARD TrajectorySetpoints (NED)."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "pilot_node = aether_pilot.pilot_node:main",
        ],
    },
)
