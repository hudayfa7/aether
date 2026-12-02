# SPDX-License-Identifier: Apache-2.0
# Hermetic tests for px4_odom_shim: stamp conversion, skew telemetry and on_odom wiring.
# PX4 stamps samples in the host wall epoch; the node clock is sim time running at RTF.

import random
from types import SimpleNamespace

import pytest

pytest.importorskip("rclpy", reason="px4_odom_shim imports rclpy at module scope")

import px4_odom_shim  # noqa: E402
from px4_odom_shim import (  # noqa: E402
    LATENCY_MAX_NS,
    SKEW_REPORT_PERIOD_NS,
    SkewWindow,
    base_frame_for,
    map_frame_for,
    skew_report,
    stamp_from_sample,
)

# W0: wall epoch ns at the fixture origin; S0: sim clock ns at that same instant.
W0 = 1_790_000_000_000_000_000
S0 = 5_000_000_000
RTF_NUM, RTF_DEN = 99_637, 100_000


def _sim_of_wall(wall_ns: int) -> int:
    return S0 + ((wall_ns - W0) * RTF_NUM) // RTF_DEN


def test_stamp_tracks_sim_clock_under_rate_difference():
    rng = random.Random(42)
    period_ns = 8_000_000
    n = 500 * 125
    max_err_ns = 0
    parent_anchor = None
    parent_err_ns = 0
    for k in range(n):
        t_sample_wall = W0 + k * period_ns
        sample_us = t_sample_wall // 1000
        jitter_ns = rng.randint(5_000_000, 40_000_000)
        t_arrival_wall = t_sample_wall + jitter_ns
        sim_now = _sim_of_wall(t_arrival_wall)
        true_sim_sample = _sim_of_wall(t_sample_wall)

        stamp, latency = stamp_from_sample(sample_us, sim_now, t_arrival_wall)
        assert latency == jitter_ns
        max_err_ns = max(max_err_ns, abs(stamp - true_sim_sample))

        # Contrast: a one-time anchor drifts with the rate difference.
        if parent_anchor is None:
            parent_anchor = sim_now - sample_us * 1000
        parent_err_ns = sample_us * 1000 + parent_anchor - true_sim_sample

    assert max_err_ns <= 5_000_000
    assert parent_err_ns > 1_700_000_000


def test_latency_within_window_is_removed_exactly():
    sim_now = 123_456_789_012
    wall_now = W0 + 1_000_000
    sample_us = (wall_now - 41_300_000) // 1000
    stamp, latency = stamp_from_sample(sample_us, sim_now, wall_now)
    assert latency == 41_300_000
    assert stamp == sim_now - 41_300_000


def test_latency_window_boundaries_inclusive():
    assert LATENCY_MAX_NS == 250_000_000
    sim_now = 200_000_000_000
    sample_us = W0 // 1000

    stamp, latency = stamp_from_sample(sample_us, sim_now, W0)
    assert (stamp, latency) == (sim_now, 0)
    assert latency is not None

    stamp, latency = stamp_from_sample(sample_us, sim_now, W0 + LATENCY_MAX_NS)
    assert (stamp, latency) == (sim_now - LATENCY_MAX_NS, LATENCY_MAX_NS)

    stamp, latency = stamp_from_sample(sample_us, sim_now, W0 + LATENCY_MAX_NS + 1)
    assert (stamp, latency) == (sim_now, None)


def test_timesync_excursion_falls_back_to_now():
    sim_now = 200_000_000_000
    sample_us = W0 // 1000
    stamp, latency = stamp_from_sample(sample_us, sim_now, W0 + 2_100_000_000)
    assert stamp == sim_now
    assert latency is None


def test_negative_latency_falls_back():
    sim_now = 200_000_000_000
    sample_us = W0 // 1000
    for wall_now in (W0 - 1, W0 - 500_000_000):
        stamp, latency = stamp_from_sample(sample_us, sim_now, wall_now)
        assert (stamp, latency) == (sim_now, None)


def test_fail_open_on_degenerate_clocks():
    sample_us = W0 // 1000
    wall_ok = W0 + 40_000_000
    assert stamp_from_sample(sample_us, 0, wall_ok) == (0, None)
    assert stamp_from_sample(0, 200_000_000_000, wall_ok) == (200_000_000_000, None)
    assert stamp_from_sample(sample_us, 200_000_000_000, 0) == (200_000_000_000, None)
    # sim clock 30 ms old, latency 40 ms: subtracting would go negative.
    assert stamp_from_sample(sample_us, 30_000_000, wall_ok) == (30_000_000, None)
    assert stamp_from_sample(sample_us, 40_000_000, wall_ok) == (0, 40_000_000)


def test_real_vehicle_identity_sim_equals_wall():
    now = W0 + 77_777_000
    sample_us = (now - 12_345_000) // 1000
    stamp, latency = stamp_from_sample(sample_us, now, now)
    assert latency == 12_345_000
    assert stamp == sample_us * 1000


def test_stamp_arithmetic_integer_exact():
    """Epoch-scale ns exceed float64's exact range, so no float may sit in the stamp path."""
    sim_now = 1_780_000_000_000_000_001
    sample_us = 1_789_999_999_960_000
    wall_now = sample_us * 1000 + 40_000_777
    stamp, latency = stamp_from_sample(sample_us, sim_now, wall_now)
    assert latency == 40_000_777
    assert stamp == 1_779_999_999_959_999_224
    assert stamp % 1000 == 224


def test_skew_report_format_percentiles_and_token():
    lat = [ms * 1_000_000 for ms in range(100, 0, -1)]
    line = skew_report(lat, fallback_n=7, total_n=107)
    assert line == "stamp skew: latency p50=50.0ms p95=95.0ms fallback=7/107"
    assert skew_report([41_300_000], 0, 1) == "stamp skew: latency p50=41.3ms p95=41.3ms fallback=0/1"


def test_skew_report_all_fallback_prints_na():
    assert skew_report([], fallback_n=3, total_n=3) == "stamp skew: latency p50=n/a p95=n/a fallback=3/3"


def test_skew_window_reports_first_message_then_every_30s_and_resets():
    assert SKEW_REPORT_PERIOD_NS == 30_000_000_000
    t0 = 10_000_000_000
    w = SkewWindow()
    first = w.observe(40_000_000, t0)
    assert first == "stamp skew: latency p50=40.0ms p95=40.0ms fallback=0/1"

    assert w.observe(50_000_000, t0 + 1) is None
    assert w.observe(None, t0 + 15_000_000_000) is None
    assert w.observe(60_000_000, t0 + SKEW_REPORT_PERIOD_NS - 1) is None
    second = w.observe(70_000_000, t0 + SKEW_REPORT_PERIOD_NS)
    assert second == "stamp skew: latency p50=60.0ms p95=70.0ms fallback=1/4"

    assert w.observe(None, t0 + SKEW_REPORT_PERIOD_NS + 1) is None
    third = w.observe(None, t0 + 2 * SKEW_REPORT_PERIOD_NS)
    assert third == "stamp skew: latency p50=n/a p95=n/a fallback=2/2"


def _stub_shim(monkeypatch, sim_now_ns: int, wall_now_ns: int, namespace: str = ""):
    shim = px4_odom_shim.PX4OdomShim.__new__(px4_odom_shim.PX4OdomShim)
    shim.map_frame_id = map_frame_for(namespace)
    shim.child_frame_id = base_frame_for(namespace)
    shim.count = 0
    shim.skew = SkewWindow()
    published, tfs, logs = [], [], []
    shim.pub = SimpleNamespace(publish=published.append)
    shim.tf = SimpleNamespace(sendTransform=tfs.append)
    shim.get_logger = lambda: SimpleNamespace(info=logs.append, warn=logs.append)
    shim.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=sim_now_ns))
    monkeypatch.setattr(px4_odom_shim, "time", SimpleNamespace(time_ns=lambda: wall_now_ns))
    return shim, published, tfs, logs


def _msg(sample_us: int):
    return SimpleNamespace(
        timestamp_sample=sample_us,
        position=[1.0, 2.0, -3.0],
        velocity=[0.5, 0.0, 0.0],
        q=[1.0, 0.0, 0.0, 0.0],
    )


def _stamp_ns(header) -> int:
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def test_node_stamps_odom_and_tf_on_the_planning_clock(monkeypatch):
    sim_now = 200_000_000_000
    wall_now = W0 + 40_000_000
    shim, published, tfs, _ = _stub_shim(monkeypatch, sim_now, wall_now)
    shim.on_odom(_msg(W0 // 1000))
    assert len(published) == 1 and len(tfs) == 1
    assert _stamp_ns(published[0].header) == sim_now - 40_000_000
    assert _stamp_ns(tfs[0].header) == _stamp_ns(published[0].header)
    assert published[0].header.frame_id == "map"


def test_node_first_message_emits_stamp_skew_token(monkeypatch):
    shim, _, _, logs = _stub_shim(monkeypatch, 200_000_000_000, W0 + 40_000_000)
    shim.on_odom(_msg(W0 // 1000))
    skew_lines = [l for l in logs if l.startswith("stamp skew: ")]
    assert skew_lines == ["stamp skew: latency p50=40.0ms p95=40.0ms fallback=0/1"]
    assert not any("stamp anchor" in l for l in logs)


def test_node_zero_latency_is_applied_not_fallback(monkeypatch):
    shim, published, _, logs = _stub_shim(monkeypatch, 200_000_000_000, W0)
    shim.on_odom(_msg(W0 // 1000))
    assert _stamp_ns(published[0].header) == 200_000_000_000
    assert any(l.endswith("fallback=0/1") for l in logs)


def test_node_excursion_falls_back_to_node_clock(monkeypatch):
    sim_now = 200_000_000_000
    shim, published, tfs, logs = _stub_shim(monkeypatch, sim_now, W0 + 2_100_000_000)
    shim.on_odom(_msg(W0 // 1000))
    assert _stamp_ns(published[0].header) == sim_now
    assert _stamp_ns(tfs[0].header) == sim_now
    assert any(l.endswith("fallback=1/1") for l in logs)


def test_node_source_has_no_anchor_state_and_reads_the_wall_clock():
    """Samples are wall-epoch stamps, so on_odom must not use a monotonic clock."""
    import inspect

    src = inspect.getsource(px4_odom_shim)
    assert "self.anchor_ns" not in src
    assert "anchor_ns" not in inspect.signature(stamp_from_sample).parameters
    # Bytecode names, so comments cannot satisfy or trip this check.
    names = px4_odom_shim.PX4OdomShim.on_odom.__code__.co_names
    assert "time_ns" in names
    assert "monotonic_ns" not in names and "monotonic" not in names


def test_namespaced_frames_are_prefixed_and_distinct_per_drone():
    assert map_frame_for("drone_1") == "drone_1/map"
    assert base_frame_for("drone_1") == "drone_1/base_link"
    assert map_frame_for("drone_1") != "map"
    frames = {map_frame_for(f"drone_{k}") for k in (1, 2, 3, 4)}
    frames |= {base_frame_for(f"drone_{k}") for k in (1, 2, 3, 4)}
    assert len(frames) == 8


def test_root_namespace_keeps_bare_single_drone_frames():
    assert map_frame_for("") == "map"
    assert base_frame_for("") == "base_link"
    assert "/" not in map_frame_for("") and "/" not in base_frame_for("")


def test_node_namespaced_odom_and_tf_carry_the_drone_map_frame_on_the_planning_clock(monkeypatch):
    sim_now = 200_000_000_000
    shim, published, tfs, _ = _stub_shim(monkeypatch, sim_now, W0 + 40_000_000, namespace="drone_1")
    shim.on_odom(_msg(W0 // 1000))
    (odom,), (tf,) = published, tfs
    assert odom.header.frame_id == tf.header.frame_id == "drone_1/map"
    assert odom.child_frame_id == tf.child_frame_id == "drone_1/base_link"
    assert odom.header.frame_id != "map"
    assert _stamp_ns(odom.header) == _stamp_ns(tf.header) == sim_now - 40_000_000
