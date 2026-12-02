# SPDX-License-Identifier: Apache-2.0
"""Pilot refusal tests: refused planner targets are published, the pilot's own poses never."""
import math

import pytest

from aether_pilot.geometry import enu_to_ned_position, enu_yaw_to_ned_yaw
from aether_pilot.safety import VOXEL_RESOLUTION, world_to_voxel_cell

# A separate DDS domain keeps discovery traffic off a live sim's default domain.
_DOMAIN_ID = 78
_FRAME = "drone_1/map"


@pytest.fixture(scope="module")
def pilot_node():
    pytest.importorskip("rclpy", reason="the node loop needs rclpy")
    pytest.importorskip("px4_msgs", reason="pilot_node needs px4_msgs")
    import rclpy
    from rclpy.signals import SignalHandlerOptions

    from aether_pilot import pilot_node as module

    owns = not rclpy.ok()
    if owns:
        rclpy.init(domain_id=_DOMAIN_ID, signal_handler_options=SignalHandlerOptions.NO)
    try:
        yield module
    finally:
        if owns:
            rclpy.shutdown()


class _Clock:
    def __init__(self, ns):
        self.ns = ns

    def now(self):
        from types import SimpleNamespace

        return SimpleNamespace(nanoseconds=self.ns)


class _Harness:
    def __init__(self, module):
        self.node = module.AetherPilot(
            "drone_1",
            1,
            2,
            max_velocity=2.0,
            max_accel=2.0,
            max_yaw_rate=1.0,
            smoothing_tau=0.2,
            max_alt=3.5,
            takeoff_alt=2.0,
            expected_spawn_gz=None,
        )
        self.node.timer.cancel()
        self.clock = _Clock(10 ** 12)
        self.node.get_clock = lambda: self.clock
        self.refusals = []
        self.node.pub_target_refused.publish = self.refusals.append
        self.node.pub_setpoint.publish = lambda msg: None
        self.node.pub_offboard.publish = lambda msg: None
        self.node.pub_command.publish = lambda msg: None

    def odom(self, pos_enu, vel_enu=(0.0, 0.0, 0.0)):
        from px4_msgs.msg import VehicleOdometry

        msg = VehicleOdometry()
        msg.position = [float(c) for c in enu_to_ned_position(*pos_enu)]
        yaw_ned = enu_yaw_to_ned_yaw(0.0)
        msg.q = [math.cos(yaw_ned / 2.0), 0.0, 0.0, math.sin(yaw_ned / 2.0)]
        msg.velocity = [float(c) for c in enu_to_ned_position(*vel_enu)]
        msg.velocity_frame = VehicleOdometry.VELOCITY_FRAME_NED
        self.node.on_odom(msg)

    def target(self, enu):
        from geometry_msgs.msg import PoseStamped

        msg = PoseStamped()
        msg.header.frame_id = _FRAME
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (
            float(c) for c in enu
        )
        yaw = 0.0
        msg.pose.orientation.z = math.sin(yaw / 2.0)
        msg.pose.orientation.w = math.cos(yaw / 2.0)
        self.node.on_target(msg)

    def grid(self, cells):
        self.node.occupied_cells = set(cells)
        self.node.have_voxel_grid = True
        self.node.last_voxel_grid_time = self.clock.ns * 1e-9

    def tick(self):
        self.clock.ns += 50_000_000
        self.node.last_voxel_grid_time = self.clock.ns * 1e-9
        self.node.tick()

    def positions(self):
        return [
            (r.pose.position.x, r.pose.position.y, r.pose.position.z)
            for r in self.refusals
        ]


def _wall(ix_range, iy_range, iz_range):
    return {
        (ix, iy, iz) for ix in ix_range for iy in iy_range for iz in iz_range
    }


def test_held_planner_target_invalidation_is_published_once_per_emission(pilot_node):
    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        target = (4.1, 0.1, 2.05)
        h.odom(start)
        h.grid(set())
        h.target(target)
        h.tick()
        assert h.refusals == [], "accepted in open space: nothing refused"
        assert h.node.held_planner_target is not None
        wall_x = world_to_voxel_cell((2.1, 0.0, 0.0), VOXEL_RESOLUTION)[0]
        h.grid(_wall([wall_x], range(-6, 7), range(6, 15)))
        h.odom(start)
        h.tick()
        assert len(h.refusals) == 1
        assert h.positions()[0] == pytest.approx(target, abs=1e-9)
        assert h.refusals[0].header.frame_id == _FRAME
        # Geometry-class refusals are final: marker (x, y, z, w) = (1, 0, 0, 0).
        q = h.refusals[0].pose.orientation
        assert (q.x, q.y, q.z, q.w) == (1.0, 0.0, 0.0, 0.0)
        assert h.node.held_planner_target is None, "the hover-hold replaced it"
        stamp = h.refusals[0].header.stamp
        assert stamp.sec * 10 ** 9 + stamp.nanosec == h.clock.ns
        for _ in range(2):
            h.odom(start)
            h.tick()
        assert len(h.refusals) == 1, "per-tick repeats of one message are deduped"
        h.target(target)
        h.odom(start)
        h.tick()
        assert len(h.refusals) == 2, "a new emission refused again is a new refusal"
        assert h.positions()[1] == pytest.approx(target, abs=1e-9)
    finally:
        h.node.destroy_node()


def test_braking_margin_invalidation_of_a_planner_target_is_published(pilot_node):
    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        target = (0.1, 4.1, 2.05)
        h.odom(start)
        h.grid(set())
        h.target(target)
        h.tick()
        assert h.refusals == [] and h.node.held_planner_target is not None
        wall_x = world_to_voxel_cell((1.3, 0.0, 0.0), VOXEL_RESOLUTION)[0]
        h.grid(_wall([wall_x], range(-6, 7), range(6, 15)))
        h.node.last_velocity = enu_to_ned_position(2.0, 0.0, 0.0)
        h.odom(start)
        warned_before = h.node.last_warn_time
        h.tick()
        assert h.node.last_warn_time > warned_before, "premise: the probe fired"
        assert len(h.refusals) == 1
        assert h.positions()[0] == pytest.approx(target, abs=1e-9)
        # Braking-class refusals are transient: identity orientation.
        q = h.refusals[0].pose.orientation
        assert (q.x, q.y, q.z, q.w) == (0.0, 0.0, 0.0, 1.0)
    finally:
        h.node.destroy_node()


def test_the_pilots_own_poses_are_never_published_as_refusals(pilot_node):
    h = _Harness(pilot_node)
    try:
        ground = (0.1, 0.1, 0.1)
        h.odom(ground)
        roof_z = world_to_voxel_cell((0.0, 0.0, 1.1), VOXEL_RESOLUTION)[2]
        h.grid(_wall(range(-3, 4), range(-3, 4), [roof_z]))
        h.target((4.1, 0.1, 2.05))
        warned_before = h.node.last_warn_time
        h.tick()
        assert h.node.last_warn_time > warned_before, "premise: the climb is blocked"
        assert h.refusals == []
    finally:
        h.node.destroy_node()

    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        h.odom(start)
        h.node.ascent_released = True
        wall_x = world_to_voxel_cell((1.3, 0.0, 0.0), VOXEL_RESOLUTION)[0]
        h.grid(_wall([wall_x], range(-6, 7), range(6, 15)))
        h.node.last_velocity = enu_to_ned_position(2.0, 0.0, 0.0)
        warned_before = h.node.last_warn_time
        h.tick()
        assert h.node.last_warn_time > warned_before, "premise: the probe fired"
        assert h.node.target_ned is None
        assert h.refusals == []
    finally:
        h.node.destroy_node()


def test_rejected_planner_target_cell_is_published(pilot_node):
    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        target = (4.1, 0.1, 2.05)
        h.odom(start)
        h.grid({world_to_voxel_cell(target, VOXEL_RESOLUTION)})
        h.target(target)
        warned_before = h.node.last_warn_time
        h.tick()
        assert h.node.last_warn_time > warned_before, "premise: rejected"
        assert h.node.held_planner_target is None, "never accepted"
        assert len(h.refusals) == 1
        assert h.positions()[0] == pytest.approx(target, abs=1e-9)
        assert h.refusals[0].header.frame_id == _FRAME
    finally:
        h.node.destroy_node()


@pytest.mark.parametrize("planner_z", [0.5, 5.0])
def test_out_of_band_planner_target_is_refused_as_received(pilot_node, planner_z):
    target = (4.1, 0.1, planner_z)
    wall_x = world_to_voxel_cell((2.1, 0.0, 0.0), VOXEL_RESOLUTION)[0]
    slab = _wall([wall_x], range(-6, 7), range(3, 20))
    start = (0.1, 0.1, 2.05)

    h = _Harness(pilot_node)
    try:
        h.odom(start)
        h.grid(set())
        h.target(target)
        h.tick()
        assert h.refusals == [], "accepted (clamped) in open space"
        held_enu = enu_to_ned_position(*h.node.last_safe_target_pos)
        assert held_enu[2] != pytest.approx(planner_z), "premise: the pilot holds the clamped z"
        h.grid(slab)
        h.odom(start)
        h.tick()
        assert len(h.refusals) == 1
        assert h.positions()[0] == pytest.approx(target, abs=1e-12)
    finally:
        h.node.destroy_node()

    h = _Harness(pilot_node)
    try:
        h.odom(start)
        h.grid(slab)
        h.target(target)
        h.tick()
        assert h.node.held_planner_target is None, "never accepted"
        assert len(h.refusals) == 1
        assert h.positions()[0] == pytest.approx(target, abs=1e-12)
    finally:
        h.node.destroy_node()


def test_a_seed_that_replaced_an_accepted_planner_target_is_not_refused(pilot_node):
    h = _Harness(pilot_node)
    try:
        target = (0.1, 4.1, 2.05)
        h.target(target)
        h.tick()
        assert h.node.held_planner_target is not None, "premise: accepted pre-odom"
        start = (0.1, 0.1, 2.05)
        h.odom(start)
        assert h.node.last_safe_target_pos == pytest.approx(
            enu_to_ned_position(*start), abs=1e-6
        ), "premise: the first-odom seed replaced the held target"
        h.node.ascent_released = True
        wall_x = world_to_voxel_cell((1.3, 0.0, 0.0), VOXEL_RESOLUTION)[0]
        h.grid(_wall([wall_x], range(-6, 7), range(6, 15)))
        h.node.last_velocity = enu_to_ned_position(2.0, 0.0, 0.0)
        h.odom(start)
        warned_before = h.node.last_warn_time
        h.tick()
        assert h.node.last_warn_time > warned_before, "premise: the probe fired"
        assert h.refusals == []
        assert h.node.held_planner_target is None
    finally:
        h.node.destroy_node()
