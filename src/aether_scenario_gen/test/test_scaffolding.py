# SPDX-License-Identifier: Apache-2.0
"""Checks the generated SDF carries the gz scaffolding PX4 needs to load the world."""
from aether_scenario_gen.generator import render_sdf

_REQUIRED_PLUGINS = (
    "gz::sim::systems::Physics",
    "gz::sim::systems::UserCommands",
    "gz::sim::systems::SceneBroadcaster",
    "gz::sim::systems::Contact",
    "gz::sim::systems::Imu",
    "gz::sim::systems::AirPressure",
    "gz::sim::systems::Sensors",
)


def test_all_seven_gz_plugins_present():
    sdf = render_sdf(seed=42)
    for plugin in _REQUIRED_PLUGINS:
        assert plugin in sdf
    assert sdf.count("<plugin ") == 7


def test_sensors_plugin_uses_ogre2_render_engine():
    """Without ogre2 the depth camera renders nothing."""
    sdf = render_sdf(seed=42)
    assert "<render_engine>ogre2</render_engine>" in sdf


def test_physics_gravity_atmosphere_scene_present():
    sdf = render_sdf(seed=42)
    assert '<physics type="ode">' in sdf
    assert "<gravity>0 0 -9.8</gravity>" in sdf
    assert "<magnetic_field>" in sdf
    assert "<atmosphere type='adiabatic'/>" in sdf
    assert "<scene>" in sdf


def test_ground_plane_and_sun_light_present():
    sdf = render_sdf(seed=42)
    assert "name='ground_plane'" in sdf
    assert "name='sunUTC'" in sdf
