# SPDX-License-Identifier: Apache-2.0
from setuptools import find_packages, setup

package_name = "aether_scenario_gen"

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
        "AETHER scenario generator: writes a seeded, PX4-loadable, fully "
        "contained cluttered-room SDF world to disk for the launcher to load."
    ),
    license="Apache-2.0",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "generate = aether_scenario_gen.cli:main",
            "coverage_eval = aether_scenario_gen.coverage_eval.cli:main",
        ],
    },
)
