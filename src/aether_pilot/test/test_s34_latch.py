# SPDX-License-Identifier: Apache-2.0
"""Tests of the target latch, run through the real AetherPilot.tick() loop."""
import hashlib
import json
import math
import os
import re

import pytest

from aether_pilot import safety
from aether_pilot.geometry import enu_to_ned_position, enu_yaw_to_ned_yaw
from aether_pilot.latch import printed_triple
from aether_pilot.safety import VOXEL_RESOLUTION, world_to_voxel_cell

_DOMAIN_ID = 79
_FRAME = "drone_1/map"
_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "h1_trigger2_hits.json")
_NUM = r"(-?[\d.]+)"
_ACCEPT_RE = re.compile(r"target accepted: ENU=\(" + _NUM + "," + _NUM + "," + _NUM + r"\)")
_INVAL_RE = re.compile(
    r"held target invalidated: ENU=\(" + _NUM + "," + _NUM + "," + _NUM
    + r"\) blocking OCCUPIED cell=\((-?\d+), (-?\d+), (-?\d+)\)(| \(braking margin\)| \(braking margin, actual\))\. "
)
_REFUSAL_RE = re.compile(
    r"target refusal published: ENU=\(" + _NUM + "," + _NUM + "," + _NUM + r"\) cause=(\S+) class=(final|transient)$"
)
_FINAL = (1.0, 0.0, 0.0, 0.0)
_TRANSIENT = (0.0, 0.0, 0.0, 1.0)
_JUDGE_LAUNCHLOG = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "scripts", "aether_harness", "verdict", "launchlog.py"
)


def _load_judge():
    path = os.path.normpath(_JUDGE_LAUNCHLOG)
    if not os.path.exists(path):
        return None
    import importlib.util
    import sys

    name = "_s34_frozen_judge_launchlog"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod  # dataclasses resolve their module by name
        spec.loader.exec_module(mod)
    return sys.modules[name]


_JUDGE = _load_judge()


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


class _Log:
    def __init__(self):
        self.lines = []

    def info(self, msg):
        self.lines.append(("INFO", msg))

    def warn(self, msg):
        self.lines.append(("WARN", msg))

    def warning(self, msg):
        self.lines.append(("WARN", msg))

    def error(self, msg):
        self.lines.append(("ERROR", msg))


class _Harness:
    def __init__(self, module, max_alt=3.5):
        self.node = module.AetherPilot(
            "drone_1",
            1,
            2,
            max_velocity=2.0,
            max_accel=2.0,
            max_yaw_rate=1.0,
            smoothing_tau=0.2,
            max_alt=max_alt,
            takeoff_alt=2.0,
            expected_spawn_gz=None,
        )
        self.node.timer.cancel()
        self.clock = _Clock(10 ** 12)
        self.node.get_clock = lambda: self.clock
        self.log = _Log()
        self.node.get_logger = lambda: self.log
        self.refusals = []
        self.node.pub_target_refused.publish = self.refusals.append
        self.node.pub_setpoint.publish = lambda msg: None
        self.node.pub_offboard.publish = lambda msg: None
        self.node.pub_command.publish = lambda msg: None
        self.parity_lines = 0

    def close(self):
        self.node.destroy_node()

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
        msg.pose.position.x, msg.pose.position.y, msg.pose.position.z = (float(c) for c in enu)
        msg.pose.orientation.w = 1.0
        self.node.on_target(msg)

    def grid(self, cells):
        self.node.occupied_cells = set(tuple(c) for c in cells)
        self.node.have_voxel_grid = True
        self.node.last_voxel_grid_time = self.clock.ns * 1e-9

    def tick(self, dt_s=0.05):
        self.clock.ns += int(round(dt_s * 1e9))
        self.node.last_voxel_grid_time = self.clock.ns * 1e-9
        latched_before = set(_latched(self))
        m = self.mark()
        self.node.tick()
        self._judge_parity(m, latched_before)

    def _judge_parity(self, mark, latched_before):
        if _JUDGE is None:
            return
        latched_after = set(_latched(self))
        held_refusals = [r for r in self.refusal_lines_since(mark) if r["cause"].startswith("held-target-invalidated")]
        gate = getattr(self.node, "gate_start_xy", None)
        climb = None if gate is None else printed_triple((gate[0], gate[1], self.node.takeoff_alt))
        for line in self.lines_since(mark, "WARN"):
            mm = _JUDGE.INVAL_RE.search(line)
            if mm is None:
                continue
            cls = _JUDGE.classify_invalidation_tail(mm.group(4))[0]
            t = tuple(float(mm.group(k)) for k in (1, 2, 3))
            if cls == _JUDGE.INVAL_CLASS_GEOMETRY:
                if t == climb:
                    assert t not in latched_after, (line, "the ascent tuple is never latched")
                else:
                    assert t in latched_after, (line, "judge: GEOMETRY -> the pilot must latch it")
            else:
                assert cls == _JUDGE.INVAL_CLASS_BRAKING, line
                assert t not in latched_after - latched_before, (line, "judge: BRAKING -> never latched (U1)")
            for r in held_refusals:
                assert r["class"] == ("final" if cls == _JUDGE.INVAL_CLASS_GEOMETRY else "transient"), (line, r)
            self.parity_lines += 1

    def advance(self, seconds):
        self.clock.ns += int(round(seconds * 1e9))

    def mark(self):
        return len(self.log.lines), len(self.refusals)

    def lines_since(self, mark, level=None):
        return [m for lv, m in self.log.lines[mark[0]:] if level is None or lv == level]

    def accepts_since(self, mark):
        out = []
        for m in self.lines_since(mark):
            a = _ACCEPT_RE.search(m)
            if a:
                out.append(tuple(float(a.group(k)) for k in (1, 2, 3)))
        return out

    def invalidations_since(self, mark):
        out = []
        for m in self.lines_since(mark):
            a = _INVAL_RE.search(m)
            if a:
                out.append({
                    "enu": tuple(float(a.group(k)) for k in (1, 2, 3)),
                    "cell": tuple(int(a.group(k)) for k in (4, 5, 6)),
                    "tail": a.group(7),
                })
        return out

    def latched_warns_since(self, mark):
        return [m for m in self.lines_since(mark, "WARN") if m.startswith("target latched: ENU=(")]

    def refusals_since(self, mark):
        out = []
        for r in self.refusals[mark[1]:]:
            q = r.pose.orientation
            out.append({
                "pos": (r.pose.position.x, r.pose.position.y, r.pose.position.z),
                "quat": (q.x, q.y, q.z, q.w),
                "frame": r.header.frame_id,
            })
        return out

    def refusal_lines_since(self, mark):
        out = []
        for m in self.lines_since(mark, "INFO"):
            a = _REFUSAL_RE.search(m)
            if a:
                out.append({"enu": tuple(float(a.group(k)) for k in (1, 2, 3)), "cause": a.group(4), "class": a.group(5)})
        return out

    def held_enu(self):
        return enu_to_ned_position(*self.node.last_safe_target_pos)


def _latched(h):
    return getattr(h.node, "latched_tuples", set())


def _takeoff_cell(h):
    return getattr(h.node, "takeoff_cell", None)


def _same(a, b, tol=0.005):
    return all(abs(a[k] - b[k]) < tol for k in range(3))


def _wall(ix_range, iy_range, iz_range):
    return {(ix, iy, iz) for ix in ix_range for iy in iy_range for iz in iz_range}


def _airborne(h, pos=(0.1, 0.1, 2.05)):
    h.odom(pos)
    h.grid(set())
    h.tick()
    assert h.node.ascent_released


def _slab_across_x(x_m):
    ix = world_to_voxel_cell((x_m, 0.0, 0.0), VOXEL_RESOLUTION)[0]
    return _wall([ix], range(-6, 7), range(6, 15))


def test_l1_geometry_invalidation_latches_the_printed_tuple_for_the_flight(pilot_node):
    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        target = (4.1, 0.1, 2.05)
        _airborne(h, start)
        h.target(target)
        m = h.mark()
        h.tick()
        assert h.accepts_since(m) == [printed_triple(target)], "premise: accepted in open space"
        h.grid(_slab_across_x(2.1))
        m = h.mark()
        h.tick()
        inv = h.invalidations_since(m)
        assert len(inv) == 1 and inv[0]["tail"] == "" and _same(inv[0]["enu"], target), inv
        assert printed_triple(target) in _latched(h)
        (ref,) = h.refusals_since(m)
        assert ref["quat"] == _FINAL and ref["frame"] == _FRAME
        assert ref["pos"] == pytest.approx(target, abs=1e-12)
        assert h.refusal_lines_since(m)[0]["cause"] == "held-target-invalidated"
        assert h.refusal_lines_since(m)[0]["class"] == "final"
        hover = h.node.last_safe_target_pos
        h.grid(set())
        h.node.last_velocity = (0.0, 0.0, 0.0)
        m = h.mark()
        for _ in range(3):
            h.tick()
        assert h.accepts_since(m) == []
        assert len(h.latched_warns_since(m)) == 1, "throttled to one line per second"
        assert h.refusals_since(m) == [], "the message already carried its FINAL refusal"
        assert h.node.last_safe_target_pos == hover, "the hover-hold is kept"
        for wait_s in (0.1, 60.0):
            h.advance(wait_s)
            h.target(target)
            m = h.mark()
            h.tick()
            assert h.accepts_since(m) == [], wait_s
            refs = h.refusals_since(m)
            assert len(refs) == 1 and refs[0]["quat"] == _FINAL, (wait_s, refs)
            assert refs[0]["pos"] == pytest.approx(target, abs=1e-12)
            line = h.refusal_lines_since(m)[0]
            assert line["cause"] == "previously-invalidated" and line["class"] == "final"
            # The WARN is throttled to one line per second; the refusal is sent once per message.
            assert len(h.latched_warns_since(m)) == (1 if wait_s >= 1.0 else 0), wait_s
        assert h.node.last_safe_target_pos == hover
    finally:
        h.close()


def test_l2_exact_printed_tuple_only(pilot_node):
    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        target = (4.1, 0.1, 2.05)
        _airborne(h, start)
        h.target(target)
        h.tick()
        h.grid(_slab_across_x(2.1))
        h.tick()
        assert printed_triple(target) in _latched(h)
        h.grid(set())
        h.node.last_velocity = (0.0, 0.0, 0.0)
        twin = (4.103, 0.1, 2.05)
        h.target(twin)
        m = h.mark()
        h.tick()
        assert h.accepts_since(m) == [] and h.refusal_lines_since(m)[0]["cause"] == "previously-invalidated"
        near = (4.11, 0.1, 2.05)
        h.target(near)
        m = h.mark()
        h.tick()
        assert h.accepts_since(m) == [printed_triple(near)]
        assert h.refusals_since(m) == []
    finally:
        h.close()


@pytest.mark.parametrize("arm", ["commanded", "actual"])
def test_l3_braking_class_invalidation_never_latches(pilot_node, arm):
    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        target = (0.1, 4.1, 2.05)
        _airborne(h, start)
        h.target(target)
        h.tick()
        wall_x = world_to_voxel_cell((1.3, 0.0, 0.0), VOXEL_RESOLUTION)[0]
        h.grid(_wall([wall_x], range(-6, 7), range(6, 15)))
        if arm == "commanded":
            h.node.last_velocity = enu_to_ned_position(2.0, 0.0, 0.0)
            h.odom(start)
        else:
            h.node.last_velocity = (0.0, 0.0, 0.0)
            h.odom(start, vel_enu=(2.0, 0.0, 0.0))
        m = h.mark()
        h.tick()
        inv = h.invalidations_since(m)
        expect_tail = " (braking margin)" if arm == "commanded" else " (braking margin, actual)"
        assert len(inv) == 1 and inv[0]["tail"] == expect_tail, inv
        assert _latched(h) == set()
        (ref,) = h.refusals_since(m)
        assert ref["quat"] == _TRANSIENT
        line = h.refusal_lines_since(m)[0]
        assert line["cause"] == "held-target-invalidated-braking" and line["class"] == "transient"
        h.node.last_velocity = (0.0, 0.0, 0.0)
        h.odom(start)
        h.advance(1.0)
        h.target(target)
        m = h.mark()
        h.tick()
        assert h.accepts_since(m) == [printed_triple(target)]
        assert h.latched_warns_since(m) == []
    finally:
        h.close()


def test_l4_an_invalidation_the_warn_throttle_hides_still_latches(pilot_node):
    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        t1 = (4.1, 0.1, 2.05)
        t2 = (4.1, 1.1, 2.05)
        _airborne(h, start)
        h.target(t1)
        h.tick()
        h.grid(_slab_across_x(2.1))
        m = h.mark()
        h.tick()
        assert len(h.invalidations_since(m)) == 1
        h.grid(set())
        h.target(t2)
        h.tick()
        assert h.held_enu() == pytest.approx(t2, abs=1e-9), "premise: T2 held"
        h.grid(_slab_across_x(2.1))
        m = h.mark()
        h.tick()
        assert h.invalidations_since(m) == [], "premise: the throttle hid T2's line"
        assert printed_triple(t2) in _latched(h)
        refs = h.refusals_since(m)
        assert refs and refs[0]["quat"] == _FINAL and refs[0]["pos"] == pytest.approx(t2, abs=1e-12)
        h.grid(set())
        h.node.last_velocity = (0.0, 0.0, 0.0)
        h.advance(2.0)
        h.target(t2)
        m = h.mark()
        h.tick()
        assert h.accepts_since(m) == []
        assert h.refusal_lines_since(m)[0]["cause"] == "previously-invalidated"
    finally:
        h.close()


def test_l5_hover_hold_tuples_latch_when_geometry_class(pilot_node):
    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        _airborne(h, start)
        h.target((4.1, 0.1, 2.05))
        h.tick()
        h.grid(_slab_across_x(2.1))
        h.tick()
        hover = h.held_enu()
        assert hover == pytest.approx(start, abs=1e-6), "premise: hover-holding at the vehicle"
        assert len(_latched(h)) == 1
        drifted = (1.1, 0.1, 2.05)
        h.odom(drifted)
        h.grid(_slab_across_x(0.7))
        m = h.mark()
        h.tick()
        inv = h.invalidations_since(m)
        if not inv:  # the shared warn throttle may hide this line
            h.advance(1.1)
            h.grid(_slab_across_x(0.7))
            m = h.mark()
            h.tick()
            inv = h.invalidations_since(m)
        assert h.refusals_since(m) == [], "a hover-hold is never published as a refusal"
        assert printed_triple(hover) in _latched(h)
        h.grid(set())
        h.odom(start)
        h.node.last_velocity = (0.0, 0.0, 0.0)
        h.target(hover)
        m = h.mark()
        h.tick()
        assert h.accepts_since(m) == []
        line = h.refusal_lines_since(m)[0]
        assert line["cause"] == "previously-invalidated" and line["class"] == "final"
    finally:
        h.close()

    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        _airborne(h, start)
        hover = h.held_enu()
        wall_x = world_to_voxel_cell((1.3, 0.0, 0.0), VOXEL_RESOLUTION)[0]
        h.grid(_wall([wall_x], range(-6, 7), range(6, 15)))
        h.node.last_velocity = enu_to_ned_position(2.0, 0.0, 0.0)
        h.advance(1.1)
        m = h.mark()
        h.tick()
        inv = h.invalidations_since(m)
        assert len(inv) == 1 and inv[0]["tail"] == " (braking margin)" and _same(inv[0]["enu"], hover)
        assert _latched(h) == set()
    finally:
        h.close()


def test_l6_a_latched_tuple_refused_by_an_earlier_branch_is_final(pilot_node):
    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        target = (4.1, 0.1, 2.05)
        _airborne(h, start)
        h.target(target)
        h.tick()
        h.grid(_slab_across_x(2.1))
        h.tick()
        assert printed_triple(target) in _latched(h)
        h.advance(1.0)
        h.target(target)
        m = h.mark()
        h.tick()
        refs, lines = h.refusals_since(m), h.refusal_lines_since(m)
        assert len(refs) == 1 and refs[0]["quat"] == _FINAL and lines[0]["cause"] == "path-blocked", lines
        h.grid({world_to_voxel_cell(target, VOXEL_RESOLUTION)})
        h.target(target)
        m = h.mark()
        h.tick()
        refs, lines = h.refusals_since(m), h.refusal_lines_since(m)
        assert len(refs) == 1 and refs[0]["quat"] == _FINAL and lines[0]["cause"] == "target-cell-rejected", lines
    finally:
        h.close()

    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        other = (4.1, -1.1, 2.05)
        _airborne(h, start)
        h.grid(_slab_across_x(2.1))
        h.target(other)
        m = h.mark()
        h.tick()
        refs, lines = h.refusals_since(m), h.refusal_lines_since(m)
        assert len(refs) == 1 and refs[0]["quat"] == _TRANSIENT and lines[0] == {
            "enu": printed_triple(other), "cause": "path-blocked", "class": "transient"}
    finally:
        h.close()

    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        target = (0.1, 4.1, 2.05)
        _airborne(h, start)
        h.target(target)
        h.tick()
        wall_x = world_to_voxel_cell((1.3, 0.0, 0.0), VOXEL_RESOLUTION)[0]
        h.grid(_wall([wall_x], range(-6, 7), range(6, 15)))
        h.node.last_velocity = enu_to_ned_position(2.0, 0.0, 0.0)
        m = h.mark()
        h.tick()
        assert [r["quat"] for r in h.refusals_since(m)] == [_TRANSIENT]
        h.grid(set())
        h.node.last_velocity = (0.0, 0.0, 0.0)
        h.odom(start)
        h.tick()
        assert h.held_enu() == pytest.approx(target, abs=1e-9), "premise: re-accepted, same message"
        y_slab = world_to_voxel_cell((0.0, 2.1, 0.0), VOXEL_RESOLUTION)[1]
        h.grid(_wall(range(-6, 7), [y_slab], range(6, 15)))
        m = h.mark()
        h.tick()
        assert [r["quat"] for r in h.refusals_since(m)] == [_FINAL]
    finally:
        h.close()


def test_l7_the_ascent_tuple_is_never_latched(pilot_node):
    h = _Harness(pilot_node)
    try:
        ground = (0.1, 0.1, 0.1)
        h.odom(ground)
        h.grid(set())
        h.target((4.1, 0.1, 2.05))
        m = h.mark()
        h.tick()
        climb = (0.1, 0.1, 2.0)
        assert not h.node.ascent_released
        assert h.accepts_since(m) == [printed_triple(climb)]
        assert _takeoff_cell(h) == (0, 0, 0)
        h.grid(_wall([2], range(-3, 4), range(0, 16)))
        m = h.mark()
        h.tick()
        inv = h.invalidations_since(m)
        assert len(inv) == 1 and inv[0]["tail"] == "" and _same(inv[0]["enu"], climb), inv
        assert _latched(h) == set()
        assert h.refusals_since(m) == []
        h.grid(set())
        h.advance(1.1)
        m = h.mark()
        h.tick()
        assert h.accepts_since(m) == [printed_triple(climb)]
        assert h.latched_warns_since(m) == []
    finally:
        h.close()

    # The pilot's own hold target is never refused, even when its printed triple is latched.
    h = _Harness(pilot_node)
    try:
        p = (0.1, 0.1, 2.05)
        _airborne(h, p)
        assert h.node.target_ned is None
        h.grid({world_to_voxel_cell(p, VOXEL_RESOLUTION)})
        h.advance(1.1)
        m = h.mark()
        h.tick()
        inv = h.invalidations_since(m)
        assert len(inv) == 1 and inv[0]["tail"] == "", inv
        assert _latched(h) == {printed_triple(p)}
        h.grid(set())
        h.advance(1.1)
        m = h.mark()
        h.tick()
        assert h.latched_warns_since(m) == [] and h.refusals_since(m) == []
        assert _same(h.held_enu(), p, tol=1e-6)
    finally:
        h.close()


def test_l7_residual_the_climb_tuple_is_never_latched_even_after_release(pilot_node):
    h = _Harness(pilot_node)
    try:
        h.odom((0.1, 0.1, 0.05))
        h.grid(set())
        h.tick()
        climb = (0.1, 0.1, 2.0)
        assert _same(h.held_enu(), climb, tol=1e-6), "premise: the gate holds the climb"
        far = (6.1, 0.1, 2.05)
        h.odom((0.1, 0.1, 1.95))
        h.target(far)
        h.grid({world_to_voxel_cell(far, VOXEL_RESOLUTION)})
        h.tick()
        assert h.node.ascent_released
        assert _same(h.held_enu(), climb, tol=1e-6), "premise: the climb tuple is still held after release"
        h.grid({world_to_voxel_cell(climb, VOXEL_RESOLUTION), world_to_voxel_cell(far, VOXEL_RESOLUTION)})
        h.advance(1.1)
        m = h.mark()
        h.tick()
        inv = h.invalidations_since(m)
        assert len(inv) == 1 and inv[0]["tail"] == "" and _same(inv[0]["enu"], climb), inv
        assert all(not r["cause"].startswith("held-target-invalidated") for r in h.refusal_lines_since(m)), (
            "the climb is the pilot's own: never published as a refusal")
        assert _latched(h) == set(), "the climb tuple is never latched, released or not"
        h.grid(set())
        h.odom((0.1, 0.1, 1.998))
        h.advance(1.0)
        h.target(climb)
        m = h.mark()
        h.tick()
        assert h.accepts_since(m) == [printed_triple(climb)], "the stated residual (b)"
        assert h.latched_warns_since(m) == []
    finally:
        h.close()


@pytest.mark.parametrize("arm", ["commanded", "actual"])
def test_l9_a_both_fail_tick_is_geometry_latched_and_final(pilot_node, arm):
    h = _Harness(pilot_node)
    try:
        start = (0.1, 0.1, 2.05)
        target = (4.1, 0.1, 2.05)
        _airborne(h, start)
        h.target(target)
        h.tick()
        assert _same(h.held_enu(), target, tol=1e-9), "premise: held"
        slab = _slab_across_x(1.3)
        still = (0.0, 0.0, 0.0)
        cmd_v, act_v = ((2.0, 0.0, 0.0), still) if arm == "commanded" else (still, (2.0, 0.0, 0.0))
        assert not safety.is_held_target_valid(target, start, VOXEL_RESOLUTION, slab, True, 0.0), "premise: parent"
        arms = safety.braking_arms_ok(start, cmd_v, act_v, 2.0, VOXEL_RESOLUTION, slab, True, 0.0)
        assert arms == ((False, True) if arm == "commanded" else (True, False)), ("premise: the named arm fails", arms)
        h.odom(start, vel_enu=act_v)
        h.grid(slab)
        h.node.last_velocity = enu_to_ned_position(*cmd_v)
        h.advance(1.1)
        m = h.mark()
        h.tick()
        inv = h.invalidations_since(m)
        assert len(inv) == 1 and inv[0]["tail"] == "" and _same(inv[0]["enu"], target), inv
        if _JUDGE is not None:
            (line,) = [x for x in h.lines_since(m, "WARN") if x.startswith("held target invalidated:")]
            tail = _JUDGE.INVAL_RE.search(line).group(4)
            assert _JUDGE.classify_invalidation_tail(tail)[0] == _JUDGE.INVAL_CLASS_GEOMETRY
            assert h.parity_lines >= 1
        assert printed_triple(target) in _latched(h)
        (ref,) = h.refusals_since(m)
        assert ref["quat"] == _FINAL and ref["pos"] == pytest.approx(target, abs=1e-12)
        assert h.refusal_lines_since(m) == [
            {"enu": printed_triple(target), "cause": "held-target-invalidated", "class": "final"}]
        h.grid(set())
        h.odom(start)
        h.node.last_velocity = (0.0, 0.0, 0.0)
        h.advance(2.0)
        h.target(target)
        m = h.mark()
        h.tick()
        assert h.accepts_since(m) == [], "a re-accept after a no-qualifier invalidation is a judge D hit"
        assert not _same(h.held_enu(), target)
        lines = h.refusal_lines_since(m)
        assert len(lines) == 1 and lines[0]["cause"] == "previously-invalidated" and lines[0]["class"] == "final"
    finally:
        h.close()


def test_the_final_marker_is_the_one_the_bridge_decodes():
    """A one-sided edit would silently turn every FINAL refusal into a TRANSIENT one."""
    hpp = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "aether_ros_bridge", "include",
                       "aether_ros_bridge", "refusal_class.hpp")
    if not os.path.exists(hpp):
        pytest.skip("the bridge source tree is not beside this package")
    src = open(hpp, "r", encoding="utf-8").read()
    marker = tuple(
        float(re.search(r"constexpr double FINAL_MARKER_" + axis + r" = (-?[\d.]+);", src).group(1))
        for axis in ("X", "Y", "Z", "W")
    )
    assert marker == _FINAL


def _load_fixture():
    with open(_FIXTURE, "r", encoding="utf-8") as fh:
        fx = json.load(fh)
    canon = json.dumps({"records": fx["records"], "preliftoff": fx["preliftoff"]}, sort_keys=True, separators=(",", ":"))
    assert hashlib.sha256(canon.encode()).hexdigest() == fx["content_sha256"], "fixture content checksum"
    assert fx["schema"] == "aether-pilot-h1-trigger2/1"
    assert (fx["r_cells"], fx["k_cells"], fx["a_max"], fx["resolution"]) == (2, 2.0, 2.0, 0.2)
    return fx


def test_h1_trigger2_fixture_is_the_judges_22_records():
    fx = _load_fixture()
    recs = fx["records"]
    assert len(recs) == 22
    assert sorted((r["judge_list"], r["u1_class"]) for r in recs).count(("hits", "geometry")) == 6
    assert sum(1 for r in recs if r["judge_list"] == "watch") == 3
    assert sum(1 for r in recs if r["judge_list"] == "governed") == 13
    exact = 0
    for r in recs:
        fires = r["expected"]["inv"]["fires"]
        assert fires is not None, r["inval_line"]
        assert (fires == "geometry") == (r["u1_class"] == "geometry"), r["inval_line"]
        if r["cause"] in ("commanded", "actual"):
            assert fires == f"braking-{r['cause']}", r["inval_line"]
        exact += r["expected"]["inv"]["cell"] == r["logged_cell"]
        assert r["expected"]["reacc"]["fires"] is None, "the judge's re-accept epoch is clear"
    assert exact == 21


def _replay(module, fx):
    groups = {}
    for r in fx["records"]:
        groups.setdefault((r["run"], tuple(r["tuple"])), []).append(r)
    out = {}
    for (run, T), recs in sorted(groups.items()):
        h = _Harness(module)
        try:
            first = recs[0]["inv"]["pose"]
            _airborne(h, tuple(first[:2]) + (2.05,))
            for r in sorted(recs, key=lambda x: x["inval_line"]):
                res = {"offer_accepted": False, "inv": None, "reaccepted": False, "offer_latched": False}
                inv, rea = r["inv"], r["reacc"]
                h.advance(5.0)
                h.odom(tuple(inv["pose"]))
                h.grid(set())
                h.node.last_velocity = (0.0, 0.0, 0.0)
                h.target(T)
                m = h.mark()
                h.tick()
                # An accept of the value already held logs no line, so check the held target.
                res["offer_accepted"] = _same(h.held_enu(), T, tol=1e-6)
                res["offer_latched"] = bool(h.latched_warns_since(m))
                if res["offer_accepted"]:
                    h.advance(1.1)  # past the shared warn bucket: the line prints
                    h.odom(tuple(inv["pose"]), vel_enu=tuple(inv["vel"]))
                    h.grid(inv["occ"])
                    h.node.last_velocity = enu_to_ned_position(*inv["cmd_vel"])
                    m = h.mark()
                    h.tick()
                    got = h.invalidations_since(m)
                    res["inv"] = got[0] if got else None
                    res["latched"] = printed_triple(T) in h.node.latched_tuples
                    h.advance(r["reaccept_dt"])
                    h.odom(tuple(rea["pose"]), vel_enu=tuple(rea["vel"]))
                    h.grid(rea["occ"])
                    h.node.last_velocity = (0.0, 0.0, 0.0)
                    if r["reemitted"]:
                        h.target(T)
                    m = h.mark()
                    h.tick()
                    res["reaccepted"] = any(_same(a, T) for a in h.accepts_since(m))
                out[(run, r["inval_line"])] = res
        finally:
            h.close()
    return out


def test_l8_h1_trigger2_replay_red_on_parent(pilot_node):
    fx = _load_fixture()
    out = _replay(pilot_node, fx)
    recs = {(r["run"], r["inval_line"]): r for r in fx["records"]}
    geometry_seen = set()
    reaccepts_after_geometry = []
    braking_only_reaccepts = []
    latched_offers = []
    for key in sorted(recs):
        r, res = recs[key], out[key]
        T = tuple(r["tuple"])
        if (r["run"], T) in geometry_seen:
            if res["offer_accepted"]:
                reaccepts_after_geometry.append(key)
            if res["offer_latched"]:
                latched_offers.append(key)
            continue
        assert res["offer_accepted"], (key, "premise: the first offer of a tuple is accepted")
        got = res["inv"]
        assert got is not None, (key, "the invalidation reproduces")
        expect_tail = {"guard": "", "commanded": " (braking margin)", "actual": " (braking margin, actual)"}[r["cause"]]
        assert got["tail"] == expect_tail, (key, got)
        assert list(got["cell"]) == r["expected"]["inv"]["cell"], (key, got)
        if r["u1_class"] == "geometry":
            geometry_seen.add((r["run"], T))
            if res["reaccepted"]:
                reaccepts_after_geometry.append(key)
        else:
            assert not res["latched"], (key, "U1: braking never latches")
            if res["reaccepted"]:
                braking_only_reaccepts.append(key)
    print(f"S3-4-L8: re-accepts after a geometry invalidation {len(reaccepts_after_geometry)}; braking-only re-accepts "
          f"{sorted(braking_only_reaccepts)}; latched offers {len(latched_offers)}")
    assert reaccepts_after_geometry == [], (
        f"{len(reaccepts_after_geometry)} re-accepts of a tuple after its geometry invalidation "
        f"(the parent: 6 judge hits + 13 governed offers): {reaccepts_after_geometry}")
    assert braking_only_reaccepts == [], "the momentum shed defers at-speed re-accepts"
    assert len(latched_offers) == 16, (
        f"{len(latched_offers)} offers refused by the latch: the 13 K1 offers of (-5.75, -7.27, 2.05) after L1068 "
        "+ 3 offers of (-6.69, -12.23, 2.33) after L4019")


def _ground_harness(module, gate_xy, capture_z):
    h = _Harness(module)
    h.odom((gate_xy[0], gate_xy[1], capture_z))
    h.grid(set())
    h.target((5.0, 5.0, 2.0))
    h.tick()
    assert not h.node.ascent_released
    # VehicleOdometry carries float32, so the gate xy matches only to float32.
    assert h.held_enu() == pytest.approx((gate_xy[0], gate_xy[1], 2.0), abs=1e-6)
    return h


def _parent_fires(pose, held, cmd_vel, act_vel, occ):
    valid = safety.is_held_target_valid(held, pose, VOXEL_RESOLUTION, occ, True, 0.0)
    cmd_ok, act_ok = safety.braking_arms_ok(pose, cmd_vel, act_vel, 2.0, VOXEL_RESOLUTION, occ, True, 0.0)
    return not (valid and cmd_ok and act_ok)


def _capture_zs(fx, run):
    meta = fx["preliftoff"]["runs"][str(run)]
    zs = {meta["first_odom"][2], meta["ground_z_min"], meta["ground_z_max"]}
    cells = {world_to_voxel_cell((0.0, 0.0, z), VOXEL_RESOLUTION)[2] for z in zs}
    assert cells == {-1, 0}, "premise: the ground EKF height spans cells -1 and 0 in both flights"
    return sorted(zs)


def test_f1_h1_preliftoff_crust_never_invalidates_before_release(pilot_node):
    fx = _load_fixture()
    cases = fx["preliftoff"]["cases"]
    assert len(cases) == 37
    parent_fired = sum(
        _parent_fires(tuple(c["pose"]), tuple(c["held"]), tuple(c["cmd_vel"]), tuple(c["vel"]),
                      {tuple(x) for x in c["occ"]})
        for c in cases
    )
    assert parent_fired == 35 == sum(1 for c in cases if c["expected"]["fires"] is not None)
    assert {tuple(c["logged_cell"])[2] for c in cases} <= {-1, 0}, "H1: all crust at z index <= 0"
    child_fired = []
    accept_side_blocks = 0
    for run in (1, 2):
        gate_xy = next(tuple(c["held"][:2]) for c in cases if c["run"] == run and c["held"][2] == 2.0)
        for capture_z in _capture_zs(fx, run):
            for c in (c for c in cases if c["run"] == run):
                h = _ground_harness(pilot_node, gate_xy, capture_z)
                try:
                    held = tuple(c["held"])
                    if held[2] != 2.0:
                        h.node.last_safe_target_pos = enu_to_ned_position(*held)
                    h.odom(tuple(c["pose"]), vel_enu=tuple(c["vel"]))
                    h.grid(c["occ"])
                    h.node.last_velocity = enu_to_ned_position(*c["cmd_vel"])
                    h.advance(1.1)
                    m = h.mark()
                    h.tick()
                    if h.invalidations_since(m):
                        child_fired.append((run, c["line"], capture_z))
                    climb = (gate_xy[0], gate_xy[1], 2.0)
                    now_held = h.held_enu()
                    assert _same(now_held, held, tol=1e-6) or _same(now_held, climb, tol=1e-6), (
                        run, c["line"], capture_z, now_held)
                    accept_side_blocks += any(x.startswith("path blocked:") for x in h.lines_since(m, "WARN"))
                finally:
                    h.close()
    print(f"S3-4-F1: parent fires {parent_fired}/37; child fires {len(child_fired)}; "
          f"accept-side 'path blocked' (full view, the letter) on {accept_side_blocks} ticks")
    assert child_fired == [], child_fired
    assert accept_side_blocks > 0, "the accept-side path guard keeps the full view"


def _run1_lift052(fx):
    (c,) = [c for c in fx["preliftoff"]["cases"] if c["run"] == 1 and c["line"] == 580]
    assert c["t_rel_liftoff"] == pytest.approx(-0.52, abs=0.01) and c["u1_class"] == "geometry"
    return c


def test_f2_crust_at_035_m_and_the_walls_that_still_fire(pilot_node):
    fx = _load_fixture()
    c = _run1_lift052(fx)
    crust = {tuple(x) for x in c["occ"]}
    gate_xy = tuple(c["held"][:2])
    pose = (c["pose"][0], c["pose"][1], 0.35)
    climb = (gate_xy[0], gate_xy[1], 2.0)
    down = (0.0, 0.0, -0.6)
    assert _parent_fires(pose, climb, down, (0.0, 0.0, 0.0), crust), "premise: the parent fires"
    for capture_z in _capture_zs(fx, 1):
        h = _ground_harness(pilot_node, gate_xy, capture_z)
        try:
            h.odom(pose)
            h.grid(crust)
            h.node.last_velocity = enu_to_ned_position(*down)
            h.advance(1.1)
            m = h.mark()
            h.tick()
            assert h.invalidations_since(m) == [], capture_z
            assert h.held_enu() == pytest.approx(climb, abs=1e-6)
        finally:
            h.close()
    pc = world_to_voxel_cell(pose, VOXEL_RESOLUTION)
    east = (1.0, 0.0, -0.3)
    wall_a = crust | _wall([pc[0] + 4], range(pc[1] - 3, pc[1] + 4), range(0, 16))
    wall_b = crust | _wall([pc[0] + 2], range(pc[1] - 3, pc[1] + 4), range(0, 16))
    capture_z = _capture_zs(fx, 1)[-1]
    slab_top = world_to_voxel_cell((0.0, 0.0, capture_z), VOXEL_RESOLUTION)[2] + 1
    for name, occ, cmd, tail in (("probe", wall_a, east, " (braking margin)"), ("column", wall_b, (0.0, 0.0, 0.0), "")):
        h = _ground_harness(pilot_node, gate_xy, capture_z)
        try:
            h.odom(pose)
            h.grid(occ)
            h.node.last_velocity = enu_to_ned_position(*cmd)
            h.advance(1.1)
            m = h.mark()
            h.tick()
            inv = h.invalidations_since(m)
            assert len(inv) == 1 and inv[0]["tail"] == tail and _same(inv[0]["enu"], climb), (name, inv)
            assert inv[0]["cell"][2] > slab_top, (name, "named a wall cell above the slab")
            assert _latched(h) == set(), (name, "the climb target is never latched")
        finally:
            h.close()


def test_f3_after_release_the_exemption_is_gone(pilot_node):
    fx = _load_fixture()
    c = _run1_lift052(fx)
    crust = {tuple(x) for x in c["occ"]}
    gate_xy = tuple(c["held"][:2])
    h = _ground_harness(pilot_node, gate_xy, _capture_zs(fx, 1)[-1])
    try:
        h.node.ascent_released = True
        h.odom(tuple(c["pose"]))
        h.grid(crust)
        h.node.last_velocity = (0.0, 0.0, 0.0)
        h.advance(1.1)
        m = h.mark()
        h.tick()
        inv = h.invalidations_since(m)
        assert len(inv) == 1 and inv[0]["tail"] == "" and list(inv[0]["cell"]) == c["logged_cell"], inv
    finally:
        h.close()


def _block_east_at_own_layer(pose):
    pc = world_to_voxel_cell(pose, VOXEL_RESOLUTION)
    return _wall([pc[0] + 4], range(pc[1] - 3, pc[1] + 4), range(0, pc[2] + 1))


@pytest.mark.parametrize("case", ["probe", "column"])
def test_f4_mid_climb_the_slab_is_still_the_floor(pilot_node, case):
    h = _ground_harness(pilot_node, (0.1, 0.1), 0.05)
    try:
        assert _takeoff_cell(h) == (0, 0, 0)
        pose = (0.1, 0.1, 1.05)
        pc = world_to_voxel_cell(pose, VOXEL_RESOLUTION)
        if case == "probe":
            occ, vel, tail = _block_east_at_own_layer(pose), (1.0, 0.0, 0.0), " (braking margin, actual)"
        else:
            occ = _wall([pc[0] + 2], range(pc[1] - 3, pc[1] + 4), range(0, pc[2] + 2))
            vel, tail = (0.0, 0.0, 0.0), ""
        assert max(c[2] for c in occ) <= pc[2] + 1, "premise: inside a slab anchored on the vehicle's layer"
        h.odom(pose, vel_enu=vel)
        h.grid(occ)
        h.node.last_velocity = (0.0, 0.0, 0.0)
        h.advance(1.1)
        m = h.mark()
        h.tick()
        assert not h.node.ascent_released
        assert _takeoff_cell(h) == (0, 0, 0), "the capture never moves with the climb"
        inv = h.invalidations_since(m)
        assert len(inv) == 1 and inv[0]["tail"] == tail and _same(inv[0]["enu"], (0.1, 0.1, 2.0)), (case, inv)
        assert inv[0]["cell"][2] > 1, (case, "named a cell above the floor slab")
        assert _latched(h) == set(), "the climb target is never latched"
    finally:
        h.close()


def test_f5_a_pilot_started_in_the_air_gets_no_exemption(pilot_node):
    pose = (0.1, 0.1, 1.05)
    climb = (0.1, 0.1, 2.0)
    for occ, vel, tail in (
        (_block_east_at_own_layer(pose), (1.0, 0.0, 0.0), " (braking margin, actual)"),
        (_wall(range(-3, 4), range(-3, 4), [0]), (0.0, 0.0, -2.0), " (braking margin, actual)"),
    ):
        assert _parent_fires(pose, climb, (0.0, 0.0, 0.0), vel, occ), "premise: the parent fires"
        h = _Harness(pilot_node)
        try:
            h.odom(pose)
            h.grid(set())
            h.tick()
            assert not h.node.ascent_released and h.node.gate_start_xy is not None
            assert _same(h.held_enu(), climb, tol=1e-6), "premise: the gate holds the climb"
            assert _takeoff_cell(h) is None, "an in-air capture is no takeoff cell"
            h.odom(pose, vel_enu=vel)
            h.grid(occ)
            h.node.last_velocity = (0.0, 0.0, 0.0)
            h.advance(1.1)
            m = h.mark()
            h.tick()
            inv = h.invalidations_since(m)
            assert len(inv) == 1 and inv[0]["tail"] == tail and _same(inv[0]["enu"], climb), (vel, inv)
        finally:
            h.close()
