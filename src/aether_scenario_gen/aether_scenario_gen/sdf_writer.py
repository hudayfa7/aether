# SPDX-License-Identifier: Apache-2.0
"""Serialises a WorldModel into a deterministic, PX4-loadable SDF world string."""
from typing import List

from .world_model import Obstacle, Partition, WorldModel

# PX4-loadable scaffolding; the Sensors plugin renders the depth cloud the planner needs.
SCAFFOLDING = """\
    <physics type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>
    <plugin name='gz::sim::systems::Physics' filename='gz-sim-physics-system'/>
    <plugin name='gz::sim::systems::UserCommands' filename='gz-sim-user-commands-system'/>
    <plugin name='gz::sim::systems::SceneBroadcaster' filename='gz-sim-scene-broadcaster-system'/>
    <plugin name='gz::sim::systems::Contact' filename='gz-sim-contact-system'/>
    <plugin name='gz::sim::systems::Imu' filename='gz-sim-imu-system'/>
    <plugin name='gz::sim::systems::AirPressure' filename='gz-sim-air-pressure-system'/>
    <plugin name='gz::sim::systems::Sensors' filename='gz-sim-sensors-system'>
      <render_engine>ogre2</render_engine>
    </plugin>
    <gravity>0 0 -9.8</gravity>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <atmosphere type='adiabatic'/>
    <scene>
      <grid>false</grid>
      <ambient>0.4 0.4 0.4 1</ambient>
      <background>0.7 0.7 0.7 1</background>
      <shadows>true</shadows>
    </scene>
    <model name='ground_plane'>
      <static>true</static>
      <link name='link'>
        <collision name='collision'>
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>1 1</size>
            </plane>
          </geometry>
          <surface>
            <friction>
              <ode/>
            </friction>
            <bounce/>
            <contact/>
          </surface>
        </collision>
        <visual name='visual'>
          <geometry>
            <plane>
              <normal>0 0 1</normal>
              <size>100 100</size>
            </plane>
          </geometry>
          <material>
            <ambient>0.8 0.8 0.8 1</ambient>
            <diffuse>0.8 0.8 0.8 1</diffuse>
            <specular>0.8 0.8 0.8 1</specular>
          </material>
        </visual>
        <pose>0 0 0 0 -0 0</pose>
        <inertial>
          <pose>0 0 0 0 -0 0</pose>
          <mass>1</mass>
          <inertia>
            <ixx>1</ixx>
            <ixy>0</ixy>
            <ixz>0</ixz>
            <iyy>1</iyy>
            <iyz>0</iyz>
            <izz>1</izz>
          </inertia>
        </inertial>
        <enable_wind>false</enable_wind>
      </link>
      <pose>0 0 0 0 -0 0</pose>
      <self_collide>false</self_collide>
    </model>
    <light name='sunUTC' type='directional'>
      <pose>0 0 500 0 -0 0</pose>
      <cast_shadows>true</cast_shadows>
      <intensity>1</intensity>
      <direction>0.001 0.625 -0.78</direction>
      <diffuse>0.904 0.904 0.904 1</diffuse>
      <specular>0.271 0.271 0.271 1</specular>
      <attenuation>
        <range>2000</range>
        <linear>0</linear>
        <constant>1</constant>
        <quadratic>0</quadratic>
      </attenuation>
      <spot>
        <inner_angle>0</inner_angle>
        <outer_angle>0</outer_angle>
        <falloff>0</falloff>
      </spot>
    </light>"""

_WALL_MATERIAL = "<ambient>0.6 0.4 0.3 1</ambient><diffuse>0.6 0.4 0.3 1</diffuse>"
_ROOF_MATERIAL = "<ambient>0.5 0.5 0.5 1</ambient><diffuse>0.5 0.5 0.5 1</diffuse>"
_OBSTACLE_MATERIAL = "<ambient>0.4 0.4 0.6 1</ambient><diffuse>0.4 0.4 0.6 1</diffuse>"


def _fmt(value: float) -> str:
    """Fixed 4 dp; adding 0.0 turns -0.0 into 0.0 so output bytes stay deterministic."""
    return f"{value + 0.0:.4f}"


def _box_model(
    name: str,
    cx: float,
    cy: float,
    cz: float,
    size_x: float,
    size_y: float,
    size_z: float,
    material: str,
) -> str:
    size = f"{_fmt(size_x)} {_fmt(size_y)} {_fmt(size_z)}"
    pose = f"{_fmt(cx)} {_fmt(cy)} {_fmt(cz)} 0 0 0"
    return (
        f"    <model name='{name}'><static>true</static><pose>{pose}</pose>"
        f"<link name='link'><collision name='c'><geometry><box><size>{size}"
        f"</size></box></geometry></collision><visual name='v'><geometry><box>"
        f"<size>{size}</size></box></geometry><material>{material}</material>"
        f"</visual></link></model>"
    )


def _cylinder_model(
    name: str,
    cx: float,
    cy: float,
    cz: float,
    radius: float,
    length: float,
    material: str,
) -> str:
    pose = f"{_fmt(cx)} {_fmt(cy)} {_fmt(cz)} 0 0 0"
    geom = (
        f"<cylinder><radius>{_fmt(radius)}</radius><length>{_fmt(length)}"
        f"</length></cylinder>"
    )
    return (
        f"    <model name='{name}'><static>true</static><pose>{pose}</pose>"
        f"<link name='link'><collision name='c'><geometry>{geom}</geometry>"
        f"</collision><visual name='v'><geometry>{geom}</geometry><material>"
        f"{material}</material></visual></link></model>"
    )


def _containment_models(model: WorldModel) -> List[str]:
    half = model.room_side / 2.0
    t = model.wall_thickness
    h = model.ceiling_height
    cz = h / 2.0
    # Add one wall thickness so the corners close without gaps.
    span = model.room_side + t

    walls = [
        _box_model("wall_north", 0.0, half, cz, span, t, h, _WALL_MATERIAL),
        _box_model("wall_south", 0.0, -half, cz, span, t, h, _WALL_MATERIAL),
        _box_model("wall_east", half, 0.0, cz, t, span, h, _WALL_MATERIAL),
        _box_model("wall_west", -half, 0.0, cz, t, span, h, _WALL_MATERIAL),
    ]
    roof = _box_model(
        "roof",
        0.0,
        0.0,
        h - t / 2.0,
        span,
        span,
        t,
        _ROOF_MATERIAL,
    )
    return walls + [roof]


def _partition_model(part: Partition, ceiling_height: float) -> str:
    return _box_model(
        part.name,
        part.cx,
        part.cy,
        ceiling_height / 2.0,
        part.size_x,
        part.size_y,
        ceiling_height,
        _WALL_MATERIAL,
    )


def _obstacle_model(index: int, obs: Obstacle) -> str:
    cz = obs.height / 2.0
    name = f"obstacle_{index}"
    if obs.kind == "cylinder":
        return _cylinder_model(
            name, obs.x, obs.y, cz, obs.radius, obs.height, _OBSTACLE_MATERIAL
        )
    return _box_model(
        name,
        obs.x,
        obs.y,
        cz,
        2.0 * obs.half_x,
        2.0 * obs.half_y,
        obs.height,
        _OBSTACLE_MATERIAL,
    )


def write_sdf(model: WorldModel) -> str:
    lines: List[str] = []
    lines.append("<sdf version='1.9'>")
    lines.append(f"  <world name='{model.world_name}'>")
    lines.append(SCAFFOLDING)
    lines.append("")
    lines.append(
        f"    <!-- AETHER generated room (seed {model.seed}): "
        f"{_fmt(model.room_side)}m square, opaque roof at "
        f"{_fmt(model.ceiling_height)}m, {len(model.obstacles)} obstacles -->"
    )
    for line in _containment_models(model):
        lines.append(line)
    for part in model.partitions:
        lines.append(_partition_model(part, model.ceiling_height))
    for index, obs in enumerate(model.obstacles, start=1):
        lines.append(_obstacle_model(index, obs))
    lines.append("  </world>")
    lines.append("</sdf>")
    return "\n".join(lines) + "\n"
