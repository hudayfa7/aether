# SPDX-License-Identifier: Apache-2.0
import math
import sys

import rclpy
from geometry_msgs.msg import PoseStamped
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from sensor_msgs.msg import PointCloud2, PointField

try:
    from px4_msgs.msg import (
        OffboardControlMode,
        TrajectorySetpoint,
        VehicleCommand,
        VehicleOdometry,
        VehicleStatus,
    )
except ImportError:
    print(
        "px4_msgs not on PYTHONPATH -- source px4_ros_com_ws/install/setup.bash first",
        file=sys.stderr,
    )
    sys.exit(1)

try:
    from aether_pilot.grid_parse import parse_occupied_cells
except ImportError:
    print(
        "aether_pilot.grid_parse unavailable -- it requires numpy: "
        "install python3-numpy (and check for a user-level numpy in "
        "~/.local/lib/python3.*/site-packages shadowing the system one)",
        file=sys.stderr,
    )
    sys.exit(1)

from aether_pilot.altitude import (
    MIN_ALT_M_ENU,
    ascent_gate_active,
    clamp_altitude,
    validate_altitude_band,
)
from aether_pilot.cli import build_arg_parser, format_map_frame_line
from aether_pilot.crash_guard import (
    ODOM_JUMP_FLOOR_M,
    ODOM_SPEED_MARGIN,
    TILT_SUSTAIN_SEC,
    is_odom_insane,
    is_tilt_crash,
    tilt_angle_rad,
    update_tilt_streak,
)
from aether_pilot.geometry import (
    enu_to_ned_position,
    enu_yaw_to_ned_yaw,
    yaw_from_quat_xyzw,
)
from aether_pilot.qos import px4_qos
from aether_pilot.safety import (
    GOV_LOOKAHEAD_M,
    STALE_GRID_TIMEOUT_SEC,
    VOXEL_RESOLUTION,
    WARN_THROTTLE_SEC,
    braking_arms_ok,
    braking_probe_end,
    first_blocking_cell,
    free_distance_along,
    governed_speed_limit,
    is_held_target_valid,
    is_path_safe,
    is_target_safe,
    should_log_accept,
    world_to_voxel_cell,
)
from aether_pilot.smoothing import (
    cap_speed,
    clamp_acceleration,
    clamp_velocity,
    clamp_yaw_rate,
    low_pass,
    measured_dt,
)
from aether_pilot.state import (
    OFFBOARD_RETRY_INTERVAL_SEC,
    STALE_TARGET_TIMEOUT_SEC,
    is_target_stale,
    is_tick_slow,
    should_send_offboard_request,
    update_slow_tick_streak,
)


STREAM_HZ = 20.0
OFFBOARD_ARM_DELAY_S = 2.0


class AetherPilot(Node):
    def __init__(
        self,
        namespace: str,
        drone_id: int,
        target_sys_id: int,
        max_velocity: float,
        max_accel: float,
        max_yaw_rate: float,
        smoothing_tau: float,
        max_alt: float,
        takeoff_alt: float,
        expected_spawn_gz: "tuple | None",
    ):
        node_name = "aether_pilot" if not namespace else f"aether_pilot_{namespace}"
        super().__init__(node_name)

        validate_altitude_band(MIN_ALT_M_ENU, max_alt)

        self.drone_id = drone_id
        self.target_sys_id = target_sys_id
        self.max_velocity = max_velocity
        self.max_accel = max_accel
        self.max_yaw_rate = max_yaw_rate
        self.smoothing_tau = smoothing_tau
        self.max_alt = max_alt
        self.takeoff_alt = takeoff_alt
        prefix = f"/{namespace}" if namespace else ""

        px4_profile = px4_qos()

        self.pub_offboard = self.create_publisher(
            OffboardControlMode, f"{prefix}/fmu/in/offboard_control_mode", px4_profile
        )
        self.pub_setpoint = self.create_publisher(
            TrajectorySetpoint, f"{prefix}/fmu/in/trajectory_setpoint", px4_profile
        )
        self.pub_command = self.create_publisher(
            VehicleCommand, f"{prefix}/fmu/in/vehicle_command", px4_profile
        )
        self.sub_target = self.create_subscription(
            PoseStamped, f"{prefix}/aether/target", self.on_target, 1
        )
        self.sub_odom = self.create_subscription(
            VehicleOdometry, f"{prefix}/fmu/out/vehicle_odometry", self.on_odom, px4_profile
        )
        self.sub_vehicle_status = self.create_subscription(
            VehicleStatus,
            f"{prefix}/fmu/out/vehicle_status",
            self.on_vehicle_status,
            px4_profile,
        )

        viz_grid_qos = QoSProfile(
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        self.sub_voxel_grid = self.create_subscription(
            PointCloud2,
            f"{prefix}/aether/viz/voxel_grid",
            self.on_voxel_grid,
            viz_grid_qos,
        )

        self.current_ned = None
        self.odom_velocity_ned = None
        self.target_ned = None
        self.have_target = False
        self.have_odom = False
        self.last_target_time = 0.0

        self.have_vehicle_status = False
        self.current_nav_state = None

        self.smoothed_pos = (0.0, 0.0, 0.0)
        self.smoothed_yaw = 0.0
        self.last_published_pos = (0.0, 0.0, 0.0)
        self.last_velocity = (0.0, 0.0, 0.0)

        self.gate_start_xy = None
        self.ascent_released = False

        self.crash_latched = False
        self.current_tilt_rad = None
        self.tilt_streak = 0
        self.tilt_sustain_ticks = int(round(TILT_SUSTAIN_SEC * STREAM_HZ))
        self.guard_prev_odom_pos = None
        self.guard_prev_odom_time = None

        self.occupied_cells = set()
        self.have_voxel_grid = False
        self.last_voxel_grid_time = 0.0
        self.last_safe_target_pos = (0.0, 0.0, 0.0)
        self.last_safe_target_yaw = 0.0
        self.last_warn_time = 0.0
        self.last_grid_reject_warn_time = 0.0

        self.prev_tick_sec = None
        self.slow_tick_streak = 0
        self.last_tick_slow_warn_time = 0.0
        self.last_speed_governed_log_time = 0.0

        self.heartbeat_count = 0
        self.last_offboard_attempt_time = 0.0

        self.timer = self.create_timer(1.0 / STREAM_HZ, self.tick)
        self.get_logger().info(
            f"aether_pilot up (namespace={namespace or '<root>'}, "
            f"drone_id={self.drone_id}, target_sys_id={self.target_sys_id}): "
            f"stream @ {STREAM_HZ:.0f} Hz, "
            f"OFFBOARD switch after {OFFBOARD_ARM_DELAY_S:.1f}s, "
            f"ALT BAND [{MIN_ALT_M_ENU:.1f}, {max_alt:.1f}]m ENU, "
            f"takeoff_alt {takeoff_alt:.1f}m ENU, "
            f"smoothing(max_velocity={max_velocity:.2f}m/s, "
            f"max_accel={max_accel:.2f}m/s^2, "
            f"max_yaw_rate={max_yaw_rate:.2f}rad/s, "
            f"tau={smoothing_tau:.2f}s), "
            f"stale_target_timeout={STALE_TARGET_TIMEOUT_SEC:.1f}s, "
            f"offboard_retry={OFFBOARD_RETRY_INTERVAL_SEC:.1f}s"
        )
        self.get_logger().info(format_map_frame_line(expected_spawn_gz))

    def on_odom(self, msg: VehicleOdometry):
        self.current_ned = (
            float(msg.position[0]),
            float(msg.position[1]),
            float(msg.position[2]),
        )
        if not self.have_odom:
            self.smoothed_pos = self.current_ned
            self.last_published_pos = self.current_ned
            self.last_velocity = (0.0, 0.0, 0.0)
            self.last_safe_target_pos = self.current_ned
            self.last_safe_target_yaw = 0.0
            self.have_odom = True

        self.odom_velocity_ned = (
            (
                float(msg.velocity[0]),
                float(msg.velocity[1]),
                float(msg.velocity[2]),
            )
            if msg.velocity_frame == VehicleOdometry.VELOCITY_FRAME_NED
            else None
        )

        guard_now_sec = self.get_clock().now().nanoseconds * 1e-9
        pos = self.current_ned
        pos_finite = (
            math.isfinite(pos[0])
            and math.isfinite(pos[1])
            and math.isfinite(pos[2])
        )

        tilt = tilt_angle_rad(
            float(msg.q[0]), float(msg.q[1]), float(msg.q[2]), float(msg.q[3])
        )
        if tilt is not None:
            self.current_tilt_rad = tilt

        if self.ascent_released and not self.crash_latched:
            if not pos_finite:
                self._latch_crash(
                    f"ODOM insane: non-finite position "
                    f"({pos[0]}, {pos[1]}, {pos[2]}) NED"
                )
            elif tilt is None:
                self._latch_crash(
                    f"ODOM insane: unusable attitude quaternion "
                    f"q=[{float(msg.q[0])}, {float(msg.q[1])}, "
                    f"{float(msg.q[2])}, {float(msg.q[3])}] (w-first)"
                )
            elif self.guard_prev_odom_pos is not None:
                guard_dt_sec = guard_now_sec - self.guard_prev_odom_time
                if is_odom_insane(
                    self.guard_prev_odom_pos,
                    pos,
                    guard_dt_sec,
                    self.max_velocity,
                ):
                    jump_m = math.dist(self.guard_prev_odom_pos, pos)
                    self._latch_crash(
                        f"ODOM insane: position jump {jump_m:.2f} m over "
                        f"dt {guard_dt_sec:.3f} s (floor "
                        f"{ODOM_JUMP_FLOOR_M:.1f} m, margin "
                        f"{ODOM_SPEED_MARGIN:.0f}x max_velocity "
                        f"{self.max_velocity:.2f} m/s)"
                    )

        if pos_finite:
            self.guard_prev_odom_pos = pos
            self.guard_prev_odom_time = guard_now_sec

    def on_voxel_grid(self, msg: PointCloud2):
        fields_by_name = {f.name: f for f in msg.fields}
        reject_cause = None
        for needed in ("x", "y", "z", "rgb"):
            field = fields_by_name.get(needed)
            if field is None:
                reject_cause = f"missing {needed!r} field"
                break
            if field.datatype != PointField.FLOAT32 or field.count != 1:
                reject_cause = (
                    f"field {needed!r} is datatype={field.datatype} "
                    f"count={field.count}, expected FLOAT32 "
                    f"({PointField.FLOAT32}) count=1"
                )
                break
        if reject_cause is None and msg.is_bigendian:
            reject_cause = "is_bigendian=true (payload must be little-endian)"
        if reject_cause is not None:
            now_sec = self.get_clock().now().nanoseconds * 1e-9
            if now_sec - self.last_grid_reject_warn_time > WARN_THROTTLE_SEC:
                self.get_logger().warn(
                    f"voxel grid rejected: {reject_cause}. Keeping the "
                    f"previous grid ({len(self.occupied_cells)} occupied "
                    f"cells, have_grid={self.have_voxel_grid})."
                )
                self.last_grid_reject_warn_time = now_sec
            return

        offsets = {name: fields_by_name[name].offset for name in ("x", "y", "z", "rgb")}
        new_occupied = parse_occupied_cells(
            msg.data,
            msg.point_step,
            offsets["x"],
            offsets["y"],
            offsets["z"],
            offsets["rgb"],
            msg.width * msg.height,
            VOXEL_RESOLUTION,
        )
        self.occupied_cells = new_occupied
        self.have_voxel_grid = True
        self.last_voxel_grid_time = self.get_clock().now().nanoseconds * 1e-9

    def on_target(self, msg: PoseStamped):
        px_enu = float(msg.pose.position.x)
        py_enu = float(msg.pose.position.y)
        pz_enu = float(msg.pose.position.z)

        px_ned, py_ned, pz_ned = enu_to_ned_position(px_enu, py_enu, pz_enu)

        enu_yaw = yaw_from_quat_xyzw(
            msg.pose.orientation.x,
            msg.pose.orientation.y,
            msg.pose.orientation.z,
            msg.pose.orientation.w,
        )
        ned_yaw = enu_yaw_to_ned_yaw(enu_yaw)

        self.target_ned = (px_ned, py_ned, pz_ned, ned_yaw)
        if not self.have_target:
            self.get_logger().info(
                f"first /aether/target: ENU=({px_enu:.2f},{py_enu:.2f},{pz_enu:.2f}) "
                f"-> NED=({px_ned:.2f},{py_ned:.2f},{pz_ned:.2f}) yaw_ned={ned_yaw:.2f}"
            )
        self.have_target = True
        self.last_target_time = self.get_clock().now().nanoseconds * 1e-9

    def on_vehicle_status(self, msg: VehicleStatus):
        self.have_vehicle_status = True
        self.current_nav_state = int(msg.nav_state)

    def tick(self):
        if self.crash_latched:
            return

        if self.ascent_released and self.current_tilt_rad is not None:
            self.tilt_streak = update_tilt_streak(
                self.current_tilt_rad, self.tilt_streak
            )
            if is_tilt_crash(self.tilt_streak, self.tilt_sustain_ticks):
                self._latch_crash(
                    f"TILT crash: tilt "
                    f"{math.degrees(self.current_tilt_rad):.1f} deg "
                    f"sustained {TILT_SUSTAIN_SEC:.2f} s "
                    f"({self.tilt_streak} ticks @ {STREAM_HZ:.0f} Hz)"
                )
                return

        now_sec = self.get_clock().now().nanoseconds * 1e-9
        nominal_dt = 1.0 / STREAM_HZ
        raw_tick_dt = (
            None if self.prev_tick_sec is None else now_sec - self.prev_tick_sec
        )
        dt = measured_dt(now_sec, self.prev_tick_sec, nominal_dt)
        self.prev_tick_sec = now_sec

        if raw_tick_dt is not None:
            self.slow_tick_streak = update_slow_tick_streak(
                raw_tick_dt, nominal_dt, self.slow_tick_streak
            )
            if (
                is_tick_slow(self.slow_tick_streak)
                and now_sec - self.last_tick_slow_warn_time > WARN_THROTTLE_SEC
            ):
                self.get_logger().warn(
                    f"tick slow: {raw_tick_dt:.3f}s since previous tick vs "
                    f"nominal {nominal_dt:.3f}s "
                    f"({self.slow_tick_streak} consecutive) -- executor "
                    f"starved; setpoint cadence degraded"
                )
                self.last_tick_slow_warn_time = now_sec

        if self.target_ned is not None:
            raw_pos = (self.target_ned[0], self.target_ned[1], self.target_ned[2])
            raw_yaw = self.target_ned[3]
        elif self.current_ned is not None:
            raw_pos = self.current_ned
            raw_yaw = 0.0
        else:
            raw_pos = (0.0, 0.0, 0.0)
            raw_yaw = 0.0

        raw_enu = enu_to_ned_position(*raw_pos)

        if self.current_ned is not None:
            current_alt_enu = -self.current_ned[2]
            if ascent_gate_active(
                current_alt_enu, self.takeoff_alt, self.ascent_released
            ):
                if self.gate_start_xy is None:
                    spawn_enu = enu_to_ned_position(*self.current_ned)
                    self.gate_start_xy = (spawn_enu[0], spawn_enu[1])
                raw_enu = (
                    self.gate_start_xy[0],
                    self.gate_start_xy[1],
                    self.takeoff_alt,
                )
            elif not self.ascent_released and math.isfinite(current_alt_enu):
                self.ascent_released = True

        raw_enu = (
            raw_enu[0],
            raw_enu[1],
            clamp_altitude(raw_enu[2], MIN_ALT_M_ENU, self.max_alt),
        )

        raw_pos = enu_to_ned_position(*raw_enu)

        raw_pos_enu = enu_to_ned_position(*raw_pos)
        grid_age = now_sec - self.last_voxel_grid_time

        brake_ok = True
        cmd_ok = True
        actual_ok = True
        probe_end_enu = None
        probe_end_actual_enu = None
        if self.current_ned is not None:
            revet_start_enu = enu_to_ned_position(*self.current_ned)
            held_enu = enu_to_ned_position(*self.last_safe_target_pos)
            start_finite = (
                math.isfinite(revet_start_enu[0])
                and math.isfinite(revet_start_enu[1])
                and math.isfinite(revet_start_enu[2])
            )
            if start_finite:
                vel_enu = enu_to_ned_position(*self.last_velocity)
                actual_vel_enu = (
                    None
                    if self.odom_velocity_ned is None
                    else enu_to_ned_position(*self.odom_velocity_ned)
                )
                probe_end_enu = braking_probe_end(
                    revet_start_enu, vel_enu, self.max_accel
                )
                probe_end_actual_enu = (
                    None
                    if actual_vel_enu is None
                    else braking_probe_end(
                        revet_start_enu, actual_vel_enu, self.max_accel
                    )
                )
                cmd_ok, actual_ok = braking_arms_ok(
                    revet_start_enu,
                    vel_enu,
                    actual_vel_enu,
                    self.max_accel,
                    VOXEL_RESOLUTION,
                    self.occupied_cells,
                    self.have_voxel_grid,
                    grid_age,
                    STALE_GRID_TIMEOUT_SEC,
                )
                brake_ok = cmd_ok and actual_ok
            if (
                start_finite
                and math.isfinite(held_enu[0])
                and math.isfinite(held_enu[1])
                and math.isfinite(held_enu[2])
                and not (
                    is_held_target_valid(
                        held_enu,
                        revet_start_enu,
                        VOXEL_RESOLUTION,
                        self.occupied_cells,
                        self.have_voxel_grid,
                        grid_age,
                        STALE_GRID_TIMEOUT_SEC,
                    )
                    and brake_ok
                )
            ):
                if now_sec - self.last_warn_time > WARN_THROTTLE_SEC:
                    braking_cause = ""
                    if not is_target_safe(
                        held_enu,
                        VOXEL_RESOLUTION,
                        self.occupied_cells,
                        self.have_voxel_grid,
                        grid_age,
                        STALE_GRID_TIMEOUT_SEC,
                    ):
                        held_block_cell = world_to_voxel_cell(
                            held_enu, VOXEL_RESOLUTION
                        )
                    elif not is_path_safe(
                        revet_start_enu,
                        held_enu,
                        VOXEL_RESOLUTION,
                        self.occupied_cells,
                        self.have_voxel_grid,
                        grid_age,
                        STALE_GRID_TIMEOUT_SEC,
                    ):
                        held_block_cell = first_blocking_cell(
                            revet_start_enu, held_enu, VOXEL_RESOLUTION,
                            self.occupied_cells,
                        )
                    elif not cmd_ok:
                        held_block_cell = first_blocking_cell(
                            revet_start_enu, probe_end_enu,
                            VOXEL_RESOLUTION, self.occupied_cells,
                        )
                        braking_cause = " (braking margin)"
                    else:
                        held_block_cell = first_blocking_cell(
                            revet_start_enu, probe_end_actual_enu,
                            VOXEL_RESOLUTION, self.occupied_cells,
                        )
                        braking_cause = " (braking margin, actual)"
                    self.get_logger().warn(
                        f"held target invalidated: ENU=({held_enu[0]:.2f},"
                        f"{held_enu[1]:.2f},{held_enu[2]:.2f}) "
                        f"blocking OCCUPIED cell="
                        f"{held_block_cell}{braking_cause}. "
                        f"Hover-holding at current pose."
                    )
                    self.last_warn_time = now_sec
                self.last_safe_target_pos = self.current_ned
                self.last_safe_target_yaw = self.smoothed_yaw

        if not is_target_safe(
            raw_pos_enu,
            VOXEL_RESOLUTION,
            self.occupied_cells,
            self.have_voxel_grid,
            grid_age,
            STALE_GRID_TIMEOUT_SEC,
        ):
            if now_sec - self.last_warn_time > WARN_THROTTLE_SEC:
                rejected_cell = world_to_voxel_cell(raw_pos_enu, VOXEL_RESOLUTION)
                self.get_logger().warn(
                    f"target rejected: ENU=({raw_pos_enu[0]:.2f},"
                    f"{raw_pos_enu[1]:.2f},{raw_pos_enu[2]:.2f}) "
                    f"cell={rejected_cell} OCCUPIED. "
                    f"Holding last safe target."
                )
                self.last_warn_time = now_sec
            raw_pos = self.last_safe_target_pos
            raw_yaw = self.last_safe_target_yaw
        else:
            path_blocked = False
            start_enu = None
            if self.current_ned is not None:
                candidate_enu = enu_to_ned_position(*self.current_ned)
                if (
                    math.isfinite(candidate_enu[0])
                    and math.isfinite(candidate_enu[1])
                    and math.isfinite(candidate_enu[2])
                ):
                    start_enu = candidate_enu
                    path_blocked = not is_path_safe(
                        start_enu,
                        raw_pos_enu,
                        VOXEL_RESOLUTION,
                        self.occupied_cells,
                        self.have_voxel_grid,
                        grid_age,
                        STALE_GRID_TIMEOUT_SEC,
                    )
            if path_blocked:
                if now_sec - self.last_warn_time > WARN_THROTTLE_SEC:
                    blocking_cell = first_blocking_cell(
                        start_enu, raw_pos_enu, VOXEL_RESOLUTION,
                        self.occupied_cells,
                    )
                    self.get_logger().warn(
                        f"path blocked: start ENU=({start_enu[0]:.2f},"
                        f"{start_enu[1]:.2f},{start_enu[2]:.2f}) -> "
                        f"target ENU=({raw_pos_enu[0]:.2f},"
                        f"{raw_pos_enu[1]:.2f},{raw_pos_enu[2]:.2f}) "
                        f"first OCCUPIED cell={blocking_cell}. "
                        f"Holding last safe target."
                    )
                    self.last_warn_time = now_sec
                raw_pos = self.last_safe_target_pos
                raw_yaw = self.last_safe_target_yaw
            elif not brake_ok:
                raw_pos = self.last_safe_target_pos
                raw_yaw = self.last_safe_target_yaw
            else:
                if (
                    should_log_accept(
                        raw_pos,
                        raw_yaw,
                        self.last_safe_target_pos,
                        self.last_safe_target_yaw,
                    )
                    and self.target_ned is not None
                ):
                    grid_str = (
                        f"grid_age={grid_age:.2f}s"
                        if self.have_voxel_grid
                        else "grid=NONE"
                    )
                    self.get_logger().info(
                        f"target accepted: ENU=({raw_pos_enu[0]:.2f},"
                        f"{raw_pos_enu[1]:.2f},{raw_pos_enu[2]:.2f}) "
                        f"yaw_ned={raw_yaw:.2f} {grid_str} "
                        f"occupied_cells={len(self.occupied_cells)}"
                    )
                self.last_safe_target_pos = raw_pos
                self.last_safe_target_yaw = raw_yaw

        if self.have_target and self.current_ned is not None:
            target_age = now_sec - self.last_target_time
            if is_target_stale(target_age, STALE_TARGET_TIMEOUT_SEC):
                if now_sec - self.last_warn_time > WARN_THROTTLE_SEC:
                    self.get_logger().warn(
                        f"target stale ({target_age:.1f}s > "
                        f"{STALE_TARGET_TIMEOUT_SEC:.1f}s), "
                        f"holding current pose"
                    )
                    self.last_warn_time = now_sec
                raw_pos = self.current_ned
                raw_yaw = self.smoothed_yaw

        self.smoothed_pos = low_pass(
            self.smoothed_pos, raw_pos, self.smoothing_tau, dt
        )
        bounded_pos = clamp_velocity(
            self.last_published_pos, self.smoothed_pos, self.max_velocity, dt
        )
        requested_velocity = (
            (bounded_pos[0] - self.last_published_pos[0]) / dt,
            (bounded_pos[1] - self.last_published_pos[1]) / dt,
            (bounded_pos[2] - self.last_published_pos[2]) / dt,
        )
        gov_free_dist = None
        if self.current_ned is not None:
            gov_start_enu = enu_to_ned_position(*self.current_ned)
            if (
                math.isfinite(gov_start_enu[0])
                and math.isfinite(gov_start_enu[1])
                and math.isfinite(gov_start_enu[2])
            ):
                gov_free_dist = free_distance_along(
                    gov_start_enu,
                    enu_to_ned_position(*requested_velocity),
                    GOV_LOOKAHEAD_M,
                    VOXEL_RESOLUTION,
                    self.occupied_cells,
                    self.have_voxel_grid,
                    grid_age,
                    STALE_GRID_TIMEOUT_SEC,
                )
        if gov_free_dist is not None:
            v_allow = governed_speed_limit(gov_free_dist, self.max_accel)
            requested_speed = math.sqrt(
                requested_velocity[0] * requested_velocity[0]
                + requested_velocity[1] * requested_velocity[1]
                + requested_velocity[2] * requested_velocity[2]
            )
            requested_velocity = cap_speed(requested_velocity, v_allow)
            if (
                requested_speed > v_allow
                and now_sec - self.last_speed_governed_log_time
                > WARN_THROTTLE_SEC
            ):
                self.get_logger().info(
                    f"speed governed: {requested_speed:.2f} m/s -> "
                    f"{v_allow:.2f} m/s (v_allow={v_allow:.3f} m/s, "
                    f"free_dist={gov_free_dist:.2f} m)"
                )
                self.last_speed_governed_log_time = now_sec
        final_velocity = clamp_acceleration(
            self.last_velocity, requested_velocity, self.max_accel, dt
        )
        final_pos = (
            self.last_published_pos[0] + final_velocity[0] * dt,
            self.last_published_pos[1] + final_velocity[1] * dt,
            self.last_published_pos[2] + final_velocity[2] * dt,
        )
        self.smoothed_yaw = clamp_yaw_rate(
            self.smoothed_yaw, raw_yaw, self.max_yaw_rate, dt
        )

        now_us = self._now_us()

        ocm = OffboardControlMode()
        ocm.timestamp = now_us
        ocm.position = True
        ocm.velocity = False
        ocm.acceleration = False
        ocm.attitude = False
        ocm.body_rate = False
        self.pub_offboard.publish(ocm)

        tsp = TrajectorySetpoint()
        tsp.timestamp = now_us
        tsp.position = [float(final_pos[0]), float(final_pos[1]), float(final_pos[2])]
        tsp.yaw = float(self.smoothed_yaw)
        self.pub_setpoint.publish(tsp)

        self.last_published_pos = final_pos
        self.last_velocity = final_velocity

        self.heartbeat_count += 1
        have_warmup_elapsed = self.heartbeat_count >= int(OFFBOARD_ARM_DELAY_S * STREAM_HZ)
        last_attempt_age = (
            now_sec - self.last_offboard_attempt_time
            if self.last_offboard_attempt_time > 0.0
            else None
        )
        if should_send_offboard_request(
            have_warmup_elapsed=have_warmup_elapsed,
            have_vehicle_status=self.have_vehicle_status,
            current_nav_state=self.current_nav_state,
            last_attempt_age_sec=last_attempt_age,
            retry_interval_sec=OFFBOARD_RETRY_INTERVAL_SEC,
            offboard_state=VehicleStatus.NAVIGATION_STATE_OFFBOARD,
        ):
            self._request_offboard()
            self.last_offboard_attempt_time = now_sec

    def _latch_crash(self, cause: str):
        if self.crash_latched:
            return
        self.crash_latched = True
        self.get_logger().error(
            f"CRASH GUARD: {cause} -- streaming and OFFBOARD retries "
            f"STOPPED; PX4 offboard failsafe takes over; restart "
            f"pilot_node to resume"
        )

    def _request_offboard(self):
        cmd = VehicleCommand()
        cmd.timestamp = self._now_us()
        cmd.command = VehicleCommand.VEHICLE_CMD_DO_SET_MODE
        cmd.param1 = 1.0
        cmd.param2 = 6.0
        cmd.param3 = 0.0
        cmd.target_system = int(self.target_sys_id)
        cmd.target_component = 1
        cmd.source_system = int(self.drone_id)
        cmd.source_component = 1
        cmd.from_external = True
        self.pub_command.publish(cmd)
        self.get_logger().info(
            f"sent VehicleCommand: DO_SET_MODE custom_main=OFFBOARD "
            f"target_system={self.target_sys_id}"
        )

    def _now_us(self) -> int:
        return int(self.get_clock().now().nanoseconds // 1000)


def main():
    parser = build_arg_parser()
    args, ros_argv = parser.parse_known_args()

    rclpy.init(args=ros_argv)
    node = AetherPilot(
        namespace=args.namespace,
        drone_id=args.drone_id,
        target_sys_id=args.target_sys_id,
        max_velocity=args.max_velocity,
        max_accel=args.max_accel,
        max_yaw_rate=args.max_yaw_rate,
        smoothing_tau=args.smoothing_tau,
        max_alt=args.max_alt,
        takeoff_alt=args.takeoff_alt,
        expected_spawn_gz=args.expected_spawn_gz,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
