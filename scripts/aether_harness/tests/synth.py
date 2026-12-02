# SPDX-License-Identifier: Apache-2.0
"""Synthetic tracks (gz frame, 50 Hz), logs and bag rows for the hermetic verdict tests."""
from __future__ import annotations

import math
import os
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from aether_harness.verdict import truth as truth_mod
from aether_harness.verdict import world as world_mod

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(HERE, "..", "..", ".."))
WORLD_SDF = os.path.join(WS, "worlds", "demo", "seed_42_rooms.sdf")

HZ = 50.0
DT = 1.0 / HZ
T0 = 1_800_000_000.0
SPAWN = (-2.5, 0.0, -0.013)
CRUISE_Z = 2.0

# gz frame; each room's last point is >= 2 m inside it; legs clear solids by >= 1.2 m.
ROOM_LEGS = {
    "WEST": [(-3.5, 3.5), (-5.1, 3.5), (-6.5, 3.5), (-6.5, 0.5), (-8.0, -1.0)],
    "NORTH": [(3.5, 3.5), (3.5, 5.1), (3.5, 6.5), (0.5, 6.5), (1.0, 8.0)],
    "EAST": [(3.5, -3.5), (5.1, -3.5), (6.5, -3.5), (6.5, -0.5), (8.0, 1.0)],
    "SOUTH": [(-3.5, -3.5), (-3.5, -5.1), (-3.5, -6.5), (-0.5, -6.5), (-1.0, -8.0)],
}
DOORWAY_POKE = {
    "WEST": ((-3.5, 3.5), (-5.75, 3.5)),
    "NORTH": ((3.5, 3.5), (3.5, 5.75)),
    "EAST": ((3.5, -3.5), (5.75, -3.5)),
    "SOUTH": ((-3.5, -3.5), (-3.5, -5.75)),
}


def solids():
    return world_mod.parse_sdf_solids(WORLD_SDF)


def regions():
    return world_mod.regions_from_solids(solids())


class TrackBuilder:
    def __init__(self, t0: float = T0, start: Tuple[float, float, float] = SPAWN) -> None:
        self.t: List[float] = [t0]
        self.xyz: List[Tuple[float, float, float]] = [start]
        self.quat: List[List[float]] = [[0.0, 0.0, 0.0, 1.0]]

    @property
    def now(self) -> float:
        return self.t[-1]

    @property
    def pos(self) -> Tuple[float, float, float]:
        return self.xyz[-1]

    def hold(self, seconds: float, tilt_deg: float = 0.0) -> "TrackBuilder":
        n = int(round(seconds * HZ))
        q = truth_mod.quat_for_tilt(tilt_deg)
        for _ in range(n):
            self.t.append(self.now + DT)
            self.xyz.append(self.pos)
            self.quat.append(q)
        return self

    def move_to(self, x: float, y: float, z: Optional[float] = None, speed: float = 1.5, tilt_deg: float = 0.0, accel: float = 1.5) -> "TrackBuilder":
        """Trapezoidal speed profile, |a| <= accel, so it never trips the 4 m/s^2 jump check."""
        x0, y0, z0 = self.pos
        z = z0 if z is None else z
        d = math.dist((x0, y0, z0), (x, y, z))
        if d < 1e-9:
            return self
        q = truth_mod.quat_for_tilt(tilt_deg)
        d_ramp = speed * speed / (2.0 * accel)
        if 2.0 * d_ramp > d:
            v_peak = math.sqrt(d * accel)
            t_ramp = v_peak / accel
            t_cruise = 0.0
        else:
            v_peak = speed
            t_ramp = speed / accel
            t_cruise = (d - 2.0 * d_ramp) / speed
        total = 2.0 * t_ramp + t_cruise
        n = max(1, int(round(total * HZ)))
        for i in range(1, n + 1):
            tt = i / n * total
            if tt < t_ramp:
                s = 0.5 * accel * tt * tt
            elif tt < t_ramp + t_cruise:
                s = 0.5 * accel * t_ramp * t_ramp + v_peak * (tt - t_ramp)
            else:
                tr = total - tt
                s = d - 0.5 * accel * tr * tr
            f = min(1.0, max(0.0, s / d))
            self.t.append(self.now + DT)
            self.xyz.append((x0 + f * (x - x0), y0 + f * (y - y0), z0 + f * (z - z0)))
            self.quat.append(q)
        return self

    def jump_to(self, x: float, y: float, z: Optional[float] = None, speed: float = 3.0, tilt_deg: float = 0.0) -> "TrackBuilder":
        x0, y0, z0 = self.pos
        z = z0 if z is None else z
        d = math.dist((x0, y0, z0), (x, y, z))
        n = max(1, int(round(d / speed * HZ)))
        q = truth_mod.quat_for_tilt(tilt_deg)
        for i in range(1, n + 1):
            f = i / n
            self.t.append(self.now + DT)
            self.xyz.append((x0 + f * (x - x0), y0 + f * (y - y0), z0 + f * (z - z0)))
            self.quat.append(q)
        return self

    def build(self, name: str = "x500_depth_1") -> truth_mod.Track:
        return truth_mod.make_track(name, self.t, self.xyz, self.quat)


def takeoff(b: TrackBuilder, idle_s: float = 5.0) -> TrackBuilder:
    b.hold(idle_s)
    x, y, _ = b.pos
    return b.move_to(x, y, CRUISE_Z, speed=0.5)


def tour(rooms: Sequence[str] = ("WEST", "NORTH", "EAST", "SOUTH"), dwell_s: float = 6.0, b: Optional[TrackBuilder] = None) -> TrackBuilder:
    b = b or TrackBuilder()
    takeoff(b)
    b.move_to(0.0, 0.0)
    for r in rooms:
        for (x, y) in ROOM_LEGS[r]:
            b.move_to(x, y)
        b.hold(dwell_s)
        for (x, y) in reversed(ROOM_LEGS[r][:-1]):
            b.move_to(x, y)
        b.move_to(0.0, 0.0)
    return b


def write_truth_log(path: str, track: truth_mod.Track, wall_t=None, sim_time: bool = False, sim_t0: float = 100.0) -> None:
    wt = track.t if wall_t is None else np.asarray(wall_t, dtype=float)
    with open(path, "w") as fh:
        for i in range(len(track)):
            t = float(wt[i])
            x, y, z = (float(v) for v in track.xyz[i])
            qx, qy, qz, qw = (float(v) for v in track.quat[i])
            lines = []
            if sim_time:
                st = sim_t0 + (float(track.t[i]) - float(track.t[0]))
                sec = int(math.floor(st))
                nsec = int(round((st - sec) * 1e9))
                lines += ["header {", "  stamp {", f"    sec: {sec}", f"    nsec: {nsec}", "  }", "}", "pose {"]
            lines += [
                f'  name: "{track.name}"', "  id: 126", "  position {", f"    x: {x!r}", f"    y: {y!r}", f"    z: {z!r}", "  }",
                "  orientation {", f"    x: {qx!r}", f"    y: {qy!r}", f"    z: {qz!r}", f"    w: {qw!r}", "  }",
            ]
            lines += ["}"] if sim_time else ["--"]
            for ln in lines:
                fh.write(f"{t:.6f}|{ln}\n")


def burst_wall_stamps(t: np.ndarray, every_s: float = 5.0, stall_s: float = 0.25, burst_dt: float = 0.0001) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    out = t.copy()
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    n_back = max(1, int(round(stall_s / dt)))
    i = int(round(every_s / dt))
    while i + n_back < len(t):
        base = t[i + n_back - 1]
        for k in range(n_back):
            out[i + k] = base + k * burst_dt
        i += int(round(every_s / dt))
    return out


def _stamp(t: float) -> str:
    return f"[{t:.9f}]"


def launch_header(t0: float = T0 + 1.0, spawn=(-2.5, 0.0, 0.1)) -> List[str]:
    return [
        f"[exploration_node-5] [INFO] {_stamp(t0 - 0.3)} [drone_1.aether_exploration]: AETHER Exploration Node starting...",
        f"[exploration_node-5] [INFO] {_stamp(t0 - 0.3)} [drone_1.aether_exploration]: gain_band_mode = 1, flight_band_min_z = 1.0000, flight_band_max_z = 3.5000, gain_band_margin_z = 0.0000",
        f"[pilot_node-4] [INFO] {_stamp(t0)} [aether_pilot_drone_1]: aether_pilot up (namespace=drone_1, drone_id=1, target_sys_id=2): stream @ 20 Hz, OFFBOARD switch after 2.0s, ALT BAND [1.0, 3.5]m ENU, takeoff_alt 2.0m ENU, smoothing(max_velocity=2.00m/s, max_accel=2.00m/s^2, max_yaw_rate=1.00rad/s, tau=0.20s), stale_target_timeout=2.0s, offboard_retry=1.0s",
        f"[pilot_node-4] [INFO] {_stamp(t0)} [aether_pilot_drone_1]: MAP FRAME: pilot NED / log 'map' = PX4 EKF-local frame anchored at the vehicle power-on pose (~= gz spawn); expected spawn gz=({spawn[0]:.6f},{spawn[1]:.6f},{spawn[2]:.6f}) (declared, not sensed); gz world ~= map + expected spawn",
        f"[python3-3] [INFO] {_stamp(t0)} [px4_odom_shim_drone_1]: px4_odom_shim up: /drone_1/fmu/out/vehicle_odometry → /drone_1/odom (child_frame_id=drone_1/base_link)",
        "[exploration_node-5] [AETHER] Swarm session opened (drone_id=1)",
        "[exploration_node-5] [AETHER] Planner initialized (drone_id=1, grid: 100x100x50 @ 0.2m, swarm_penalty=0.5, pheromone_decay_sec=30)",
        "[exploration_node-5] [AETHER] ALT BAND ENU flight=[1.0,3.5] gain=[1.0,3.5] (margin 0.0)",
        f"[exploration_node-5] [INFO] {_stamp(t0 + 0.2)} [drone_1.aether_exploration]: AETHER ready. Waiting for /odom and /cloud...",
        f"[pilot_node-4] [INFO] {_stamp(t0 + 2.0)} [aether_pilot_drone_1]: sent VehicleCommand: DO_SET_MODE custom_main=OFFBOARD target_system=2",
    ]


def plan_line(mode: str, pos, target, gain: int = 300, streak: int = 0) -> str:
    return (f"[exploration_node-5] [AETHER] Plan[{mode}]: pos=({pos[0]:.2f}, {pos[1]:.2f}, {pos[2]:.2f}) → "
            f"target=({target[0]:.2f}, {target[1]:.2f}, {target[2]:.2f}) yaw=0.10 gain={gain} streak={streak} (of 500 candidates)")


def stamp_line(t: float, text: str = "odom") -> str:
    return f"[python3-3] [INFO] {_stamp(t)} [px4_odom_shim_drone_1]: {text}"


def accept_line(t: float, enu) -> str:
    return f"[pilot_node-4] [INFO] {_stamp(t)} [aether_pilot_drone_1]: target accepted: ENU=({enu[0]:.2f},{enu[1]:.2f},{enu[2]:.2f}) yaw_ned=0.50 grid_age=0.05s occupied_cells=2104"


def inval_line(t: float, enu, braking: bool = False, actual: bool = False, tail: Optional[str] = None) -> str:
    suffix = " (braking margin, actual)" if actual else (" (braking margin)" if braking else "")
    rest = tail if tail is not None else f" blocking OCCUPIED cell=(-14, 5, 13){suffix}. Hover-holding at current pose."
    return f"[pilot_node-4] [WARN] {_stamp(t)} [aether_pilot_drone_1]: held target invalidated: ENU=({enu[0]:.2f},{enu[1]:.2f},{enu[2]:.2f}){rest}"


def done_entry_line(live: int = 0, retired: int = 0, frm: str = "LOCAL") -> str:
    note = " — retired clusters remain — NOT completion evidence" if retired > 0 else ""
    return (f"[exploration_node-5] [AETHER] {frm} → DONE: streak 3 ≥ 3 and no live unretired clusters (live={live} retired={retired}) "
            f"— hovering at current pose; reversible: a new live cluster or feasible gain ≥ 50 wakes to LOCAL{note}")


def wake_line(live: int = 1, retired: int = 0) -> str:
    return f"[exploration_node-5] [AETHER] DONE → LOCAL: woken by live unretired cluster (live={live} retired={retired} best_gain=12)"


def flight_log(t0: float, plans: Sequence[Tuple[float, str, Tuple[float, float, float], Tuple[float, float, float]]], extra: Sequence[Tuple[float, str]] = ()) -> List[str]:
    """Plan lines are unstamped; a stamped shim line before each lets the parser date it."""
    lines = launch_header(t0)
    items: List[Tuple[float, str]] = []
    for (t, mode, pos, tgt) in plans:
        items.append((t, stamp_line(t)))
        items.append((t, plan_line(mode, pos, tgt)))
    items += list(extra)
    items.sort(key=lambda it: it[0])
    lines += [ln for _, ln in items]
    return lines


def done_flight_lines(t0: float, t_done: float, hold_s: float = 65.0, pos=(0.0, 0.0, 2.0), retired: int = 0, wake_at: Optional[float] = None, mismatch_hover: bool = False,
                      live: Optional[int] = None) -> List[str]:
    plans = []
    t = t0 + 10.0
    while t < t_done:
        plans.append((t, "Local", pos, (pos[0] + 3.0, pos[1] + 1.0, 2.0)))
        t += 0.4
    extra = [(t_done, stamp_line(t_done)), (t_done + 0.001, done_entry_line(retired if live is None else live, retired))]
    t = t_done + 0.4
    woke = False
    while t < t_done + hold_s:
        if wake_at is not None and not woke and t >= wake_at:
            extra.append((t, stamp_line(t)))
            extra.append((t + 0.001, wake_line()))
            woke = True
        mode = "Local" if woke else "Done"
        tgt = (pos[0] + (0.3 if mismatch_hover else 0.0), pos[1], pos[2]) if mode == "Done" else (pos[0] + 2.0, pos[1], 2.0)
        plans.append((t, mode, pos, tgt))
        t += 0.4
    return flight_log(t0, plans, extra)


PXH_RUN5_EXCERPT = (
    "\x1b[0mINFO  [px4] working directory /home/x/PX4-Autopilot/build/px4_sitl_default/rootfs/1\n"
    "INFO  [init] PX4_GZ_MODEL_POSE set, spawning at: -2.5,0,0.1\n"
    "INFO  [logger] Opened full log file: ./log/2026-08-03/09_34_02.ulg\n"
    "\x1b[1;32mINFO  [commander] Ready for takeoff!\x1b[0m\n"
    "pxh> \x1b[1;32mINFO  [commander] Armed by internal command\x1b[0m\t\n"
    "INFO  [commander] Takeoff detected\t\n"
    "\x1b[1;33mWARN  [health_and_arming_checks] Preflight Fail: Attitude failure (roll)\x1b[0m\n"
    "WARN  [failsafe] Failsafe activated\t\n"
    "WARN  [failsafe] Failsafe activated\t\n"
    "WARN  [failsafe] Failsafe activated\t\n"
    "WARN  [health_and_arming_checks] Preflight Fail: Attitude failure (roll)\n"
    "WARN  [failsafe] Failsafe activated\t\n"
)

PXH_CLEAN = (
    "INFO  [px4] working directory /home/x/PX4-Autopilot/build/px4_sitl_default/rootfs/1\n"
    "INFO  [init] gazebo already running world: aether_gen_seed_42\n"
    "INFO  [init] PX4_GZ_MODEL_POSE set, spawning at: -2.5,0,0.1\n"
    "INFO  [gz_bridge] world: aether_gen_seed_42, model name: x500_depth_1, simulation model: x500_depth\n"
    "INFO  [logger] Opened full log file: ./log/2026-09-29/08_00_00.ulg\n"
    "INFO  [commander] Ready for takeoff!\n"
    "INFO  [commander] Armed by internal command\n"
    "INFO  [commander] Takeoff detected\n"
)


RTF = 0.99637


def sim_of(t: np.ndarray, t0: float, sim0: float = 100.0, rtf: float = RTF) -> np.ndarray:
    return sim0 + (np.asarray(t, dtype=float) - t0) * rtf


def target_track(t0: float, t1: float, hz: float = 2.8, latency_s: float = 0.002, sim0: float = 100.0, rtf: float = RTF):
    from aether_harness.verdict import bagio
    pub = np.arange(t0 + 0.5, t1, 1.0 / hz)
    return bagio.TargetTrack(pub + latency_s, sim_of(pub, t0, sim0, rtf))


def odom_stamps(t_recv: np.ndarray, t0: float, mode: str = "corrected", latency_s: float = 0.04, jitter_s: float = 0.002, drift_per_s: float = 0.0034, sim0: float = 100.0, rtf: float = RTF, seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t_recv = np.asarray(t_recv, dtype=float)
    sample_wall = t_recv - latency_s
    true_sim = sim_of(sample_wall, t0, sim0, rtf)
    if mode == "corrected":
        return true_sim + rng.uniform(-jitter_s, jitter_s, size=len(t_recv))
    if mode == "anchored":
        return true_sim + (sample_wall - sample_wall[0]) * drift_per_s
    raise ValueError(mode)


def diag_track(t0: float, t1: float, hz: float = 2.8, pair_ms: float = 4.0, age_ms: float = 120.0, cycle_ms: float = 20.0, ring_count: float = 44.0, span_ms: float = 4100.0,
               points: float = 76800.0, stale: int = 0, tf_drops: int = 0, keys=None,
               t_split: Optional[float] = None, pair_ms_before: Optional[float] = None, stale_before: Optional[int] = None, tf_drops_before: Optional[int] = None):
    from aether_harness.verdict import bagio
    t = np.arange(t0 + 0.4, t1, 1.0 / hz)
    n = len(t)
    full = {"cycle_time_ms": cycle_ms, "cloud_age_ms": age_ms, "odom_pair_dt_ms": pair_ms, "ring_span_ms": span_ms, "ring_count": ring_count,
            "cloud_points_in": points, "clouds_dropped_stale": float(stale), "tf_drops": float(tf_drops)}
    keep = set(keys) if keys is not None else set(full)
    values = {k: (np.full(n, v) if k in keep else np.full(n, np.nan)) for k, v in full.items()}
    if t_split is not None:
        before = t < t_split
        for k, v in (("odom_pair_dt_ms", pair_ms_before), ("clouds_dropped_stale", stale_before), ("tf_drops", tf_drops_before)):
            if v is not None and k in keep:
                values[k] = np.where(before, float(v), values[k])
    return bagio.DiagTrack(t, values)


def coverage_json(pct: float, denominator: int = 410185, observed: int = 500000, free_in_solid: int = 5000, seed_cell=(0, 0, 10), covered: Optional[int] = None) -> Dict:
    covered = int(round(pct / 100.0 * denominator)) if covered is None else int(covered)
    return {
        "aggregate": {"covered": covered, "denominator": denominator, "pct": f"{100.0 * covered / denominator:.2f}"},
        "band": {"band_max": 3.5, "band_min": 1.0, "band_source": "imported", "flight_max": 3.5, "flight_min": 1.0, "margin": 0.0},
        "diagnostics": {"covered_but_observed_occupied": 100, "observed_cell_count": observed, "observed_free_in_solid": free_in_solid, "observed_outside_interior": 1000},
        "groups": {"flight_band": {"covered": covered, "denominator": denominator, "pct": round(100.0 * covered / denominator, 2)}},
        "labels": {"boundary": "x", "headline": "x"},
        "offset": [-2.4, 0.5, 0.6],
        "resolution": 0.2,
        "secondary_observed_free_only": {"covered": covered - 200, "denominator": denominator, "pct": round(100.0 * (covered - 200) / denominator, 2)},
        "seed_cell": list(seed_cell),
        "slices": [],
        "snapshots": ["x"],
        "world": {"world_name": "aether_gen_seed_42"},
    }
