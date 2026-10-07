# SPDX-License-Identifier: Apache-2.0
import argparse
import math
import re
from typing import Optional, Tuple

from aether_pilot.altitude import MAX_ALT_M_ENU, TAKEOFF_ALT_M_ENU
from aether_pilot.safety import (
    HEADING_GATE_FLOOR_DEG,
    HEADING_GATE_FULL_DEG,
    K_DILATION_EXEMPT_CELLS,
    R_DILATION_CELLS,
)
from aether_pilot.smoothing import MAX_ACCEL_MPS2


def parse_spawn_pose_gz(text: str) -> Tuple[float, float, float]:
    parts = text.split(",")
    if len(parts) != 3:
        raise ValueError(
            f"expected exactly 3 comma-separated components 'x,y,z', "
            f"got {len(parts)} in {text!r}"
        )
    pose = []
    for part in parts:
        value = float(part)
        if not math.isfinite(value):
            raise ValueError(
                f"non-finite spawn component {part.strip()!r} in {text!r}"
            )
        pose.append(value)
    return (pose[0], pose[1], pose[2])


def format_map_frame_line(
    expected_spawn_gz: Optional[Tuple[float, float, float]],
) -> str:
    if expected_spawn_gz is None:
        return (
            "MAP FRAME: pilot NED / log 'map' = PX4 EKF-local frame "
            "anchored at the vehicle power-on pose (~= gz spawn); "
            "expected spawn gz=UNKNOWN (none declared via "
            "--expected-spawn-gz)"
        )
    x, y, z = expected_spawn_gz
    return (
        "MAP FRAME: pilot NED / log 'map' = PX4 EKF-local frame "
        "anchored at the vehicle power-on pose (~= gz spawn); "
        f"expected spawn gz=({x:.6f},{y:.6f},{z:.6f}) (declared, not "
        f"sensed); gz world ~= map + expected spawn"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="aether_pilot",
        description=(
            "AETHER -> PX4 OFFBOARD pilot. Streams /aether/target (ENU) "
            "as TrajectorySetpoints (NED) at 20 Hz, then requests "
            "DO_SET_MODE=OFFBOARD after a 2s heartbeat warm-up."
        ),
    )
    parser.add_argument(
        "--namespace",
        default="",
        help="Drone namespace (e.g. 'drone_1' for WS2). Empty = single-drone root paths.",
    )
    parser.add_argument(
        "--drone-id",
        type=int,
        default=1,
        help=(
            "AETHER identity of this pilot. Used to construct topic "
            "namespace prefix (when --namespace is empty) and as MAVLink "
            "source_system. Independent of --target-sys-id."
        ),
    )
    parser.add_argument(
        "--target-sys-id",
        type=int,
        default=1,
        help=(
            "MAVLink target_system for VehicleCommand routing. PX4 SITL "
            "with `-i N` assigns MAV_SYS_ID = N + 1, so multi-vehicle "
            "launchers should pass --target-sys-id $((drone_id + 1)). "
            "Default 1 matches single-drone PX4 SITL (no -i flag)."
        ),
    )

    parser.add_argument(
        "--max-velocity",
        type=float,
        default=2.0,
        help="Per-tick displacement cap, m/s (Euclidean). Default 2.0 per spec Table 4.",
    )
    parser.add_argument(
        "--max-accel",
        type=float,
        default=MAX_ACCEL_MPS2,
        help=(
            "Per-tick velocity-change cap, m/s^2 (Euclidean). Default "
            f"{MAX_ACCEL_MPS2} (~1s ramp 0 to max_velocity; "
            "aether_pilot.smoothing.MAX_ACCEL_MPS2). The N-drone launch "
            "passes the SAME value to the planner's stop model."
        ),
    )
    parser.add_argument(
        "--max-yaw-rate",
        type=float,
        default=1.0,
        help="Per-tick yaw step cap, rad/s. Default 1.0 (~57 deg/s, cinematic).",
    )
    parser.add_argument(
        "--smoothing-tau",
        type=float,
        default=0.2,
        help="Low-pass time constant on target position, sec. Default 0.2 (~95%% step response in 0.6s at 20 Hz tick).",
    )

    parser.add_argument(
        "--max-alt",
        type=float,
        default=MAX_ALT_M_ENU,
        help=(
            f"ENU altitude ceiling, m (positive-up). Target z above this is "
            f"clamped down into the band [MIN_ALT_M_ENU, max_alt]. "
            f"SPEC-ADJACENT default {MAX_ALT_M_ENU} (floor 1.0 + clean "
            f"mid-room band, under the ~12 m roofed-world ceiling). Must be "
            f"strictly greater than the 1.0 m floor."
        ),
    )
    parser.add_argument(
        "--takeoff-alt",
        type=float,
        default=TAKEOFF_ALT_M_ENU,
        help=(
            f"ENU takeoff altitude, m (positive-up). The ascent gate holds "
            f"the captured spawn (x, y) and climbs to this altitude before "
            f"releasing horizontal control. SPEC-ADJACENT default "
            f"{TAKEOFF_ALT_M_ENU} (inside the band [1.0, max_alt])."
        ),
    )

    parser.add_argument(
        "--corridor-clearance-cells",
        type=int,
        default=R_DILATION_CELLS,
        help=(
            f"Path-guard clearance shell radius, Chebyshev CELLS "
            f"(0 = no dilation, core supercover rule only). SPEC-ADJACENT "
            f"default {R_DILATION_CELLS} (= 0.4 m at 0.2 m for the 0.35 m "
            f"rotor disk). Single-sourced with the planner's "
            f"corridor_clearance_cells via the launch."
        ),
    )
    parser.add_argument(
        "--corridor-start-exempt-cells",
        type=float,
        default=K_DILATION_EXEMPT_CELLS,
        help=(
            f"Path-guard start-anchored walk exemption, CELLS: traversed "
            f"cells first touched within this walk distance of the start "
            f"skip the shell rule (the target cell never borrows it). "
            f"SPEC-ADJACENT default {K_DILATION_EXEMPT_CELLS}. "
            f"Single-sourced with the planner's "
            f"corridor_start_exempt_cells via the launch."
        ),
    )

    parser.add_argument(
        "--heading-gate-full-deg",
        type=float,
        default=HEADING_GATE_FULL_DEG,
        help=(
            f"Heading gate: full speed while the travel bearing is within "
            f"this many degrees of the published yaw. SPEC-ADJACENT default "
            f"{HEADING_GATE_FULL_DEG} (73 deg HFOV depth camera). Set BOTH "
            f"heading-gate args to 0 to disable the gate (LiDAR); a lone 0 "
            f"here with a nonzero floor is rejected (it is a stricter gate, "
            f"not off). The gate assumes the upstream target's yaw faces the "
            f"target; the pilot never turns toward the bearing by itself -- "
            f"for an upstream that emits other yaws, disable the gate (both 0)."
        ),
    )
    parser.add_argument(
        "--heading-gate-floor-deg",
        type=float,
        default=HEADING_GATE_FLOOR_DEG,
        help=(
            f"Heading gate: at or beyond this many degrees of travel-heading "
            f"error the commanded speed is held at the 0.10 m/s floor (the "
            f"vehicle pivots first); linear in between. SPEC-ADJACENT "
            f"default {HEADING_GATE_FLOOR_DEG}. 0 (with the full arg 0) = "
            f"gate OFF. Must satisfy 0 <= full <= floor <= 180, and full > 0 "
            f"unless both are 0."
        ),
    )

    parser.add_argument(
        "--expected-spawn-gz",
        type=parse_spawn_pose_gz,
        default=None,
        help=(
            "Declared gz-world spawn pose 'x,y,z' of this vehicle -- the "
            "PX4_GZ_MODEL_POSE string (in px4_owned:=false bring-ups, "
            "paste the value typed in Terminal 2). Feeds the MAP FRAME "
            "banner line only. Unset -> the banner prints 'expected "
            "spawn gz=UNKNOWN' (no fabricated zeros). Malformed or "
            "non-finite -> usage error (fail-loud, SA-O4)."
        ),
    )
    parser._negative_number_matcher = re.compile(
        r"^-\d+$|^-\d*\.\d+$|^-[\d.]+(,\s*-?[\d.]+){2}$"
    )
    return parser
