#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Converts PX4 odometry (NED, body FRD) to nav_msgs/Odometry and TF (ENU, body FLU).
# --namespace drone_K prefixes topics and frame ids; all TF goes to the root /tf.

import argparse
import math
import sys
import time

import rclpy
from geometry_msgs.msg import Quaternion, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from tf2_ros import TransformBroadcaster

# Soft import keeps the module importable without px4_msgs; main() exits if missing.
try:
    from px4_msgs.msg import VehicleOdometry
except ImportError:
    VehicleOdometry = None


def quat_mul(a, b):
    aw, ax, ay, az = a
    bw, bx, by, bz = b
    return (
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    )


NED_TO_ENU_Q = (0.0, math.sqrt(0.5), math.sqrt(0.5), 0.0)
FRD_TO_FLU_Q = (0.0, 1.0, 0.0, 0.0)


def map_frame_for(namespace: str) -> str:
    return f"{namespace}/map" if namespace else "map"


def base_frame_for(namespace: str) -> str:
    return f"{namespace}/base_link" if namespace else "base_link"


# Larger latencies are agent timesync jumps, not transport, so they are not corrected.
LATENCY_MAX_NS = 250_000_000
SKEW_REPORT_PERIOD_NS = 30_000_000_000


def stamp_from_sample(timestamp_sample_us: int, sim_now_ns: int, wall_now_ns: int):
    """Node time minus wall-clock transport latency; ints only, latency None on fallback."""
    if sim_now_ns <= 0 or timestamp_sample_us <= 0 or wall_now_ns <= 0:
        return sim_now_ns, None
    latency_ns = wall_now_ns - timestamp_sample_us * 1000
    if 0 <= latency_ns <= LATENCY_MAX_NS and latency_ns <= sim_now_ns:
        return sim_now_ns - latency_ns, latency_ns
    return sim_now_ns, None


def _fmt_ms(ns: int) -> str:
    return f"{ns // 1_000_000}.{(ns % 1_000_000) // 100_000}"


def _nearest_rank(sorted_vals, pct: int) -> int:
    n = len(sorted_vals)
    rank = (pct * n + 99) // 100
    return sorted_vals[max(rank, 1) - 1]


def skew_report(applied_latencies_ns, fallback_n: int, total_n: int) -> str:
    if applied_latencies_ns:
        s = sorted(applied_latencies_ns)
        p50, p95 = _fmt_ms(_nearest_rank(s, 50)) + "ms", _fmt_ms(_nearest_rank(s, 95)) + "ms"
    else:
        p50 = p95 = "n/a"
    return f"stamp skew: latency p50={p50} p95={p95} fallback={fallback_n}/{total_n}"


class SkewWindow:
    def __init__(self):
        self._applied = []
        self._fallback = 0
        self._total = 0
        self._last_report_ns = None

    def observe(self, latency_ns, sim_now_ns: int):
        self._total += 1
        if latency_ns is None:
            self._fallback += 1
        else:
            self._applied.append(latency_ns)
        if self._last_report_ns is not None and sim_now_ns - self._last_report_ns < SKEW_REPORT_PERIOD_NS:
            return None
        line = skew_report(self._applied, self._fallback, self._total)
        self._applied, self._fallback, self._total = [], 0, 0
        self._last_report_ns = sim_now_ns
        return line


class PX4OdomShim(Node):
    def __init__(self, namespace: str):
        node_name = "px4_odom_shim" if not namespace else f"px4_odom_shim_{namespace}"
        super().__init__(node_name)

        qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
            durability=DurabilityPolicy.VOLATILE,
        )

        prefix = f"/{namespace}" if namespace else ""
        in_topic = f"{prefix}/fmu/out/vehicle_odometry"
        out_topic = f"{prefix}/odom"

        self.map_frame_id = map_frame_for(namespace)
        self.child_frame_id = base_frame_for(namespace)

        self.sub = self.create_subscription(VehicleOdometry, in_topic, self.on_odom, qos)
        self.pub = self.create_publisher(Odometry, out_topic, 10)
        self.tf = TransformBroadcaster(self)
        self.count = 0
        self.skew = SkewWindow()
        self.get_logger().info(
            f"px4_odom_shim up: {in_topic} → {out_topic} "
            f"(frame_id={self.map_frame_id}, child_frame_id={self.child_frame_id})"
        )

    def on_odom(self, msg: VehicleOdometry):
        px_ned, py_ned, pz_ned = msg.position[0], msg.position[1], msg.position[2]
        px, py, pz = py_ned, px_ned, -pz_ned

        vx_ned, vy_ned, vz_ned = msg.velocity[0], msg.velocity[1], msg.velocity[2]
        vx, vy, vz = vy_ned, vx_ned, -vz_ned

        qw_n, qx_n, qy_n, qz_n = msg.q[0], msg.q[1], msg.q[2], msg.q[3]
        q_ned_frd = (qw_n, qx_n, qy_n, qz_n)
        q_mid = quat_mul(NED_TO_ENU_Q, q_ned_frd)
        qw, qx, qy, qz = quat_mul(q_mid, FRD_TO_FLU_Q)

        # time.time_ns() is the agent's clock; int() keeps the stamp maths off float64.
        out = Odometry()
        wall_now_ns = time.time_ns()
        sim_now_ns = self.get_clock().now().nanoseconds
        stamp_ns, latency_ns = stamp_from_sample(int(msg.timestamp_sample), sim_now_ns, wall_now_ns)
        skew_line = self.skew.observe(latency_ns, sim_now_ns)
        if skew_line is not None:
            self.get_logger().info(skew_line)
        stamp_sec, stamp_nanosec = divmod(stamp_ns, 1_000_000_000)
        out.header.stamp.sec = stamp_sec
        out.header.stamp.nanosec = stamp_nanosec
        out.header.frame_id = self.map_frame_id
        out.child_frame_id = self.child_frame_id
        out.pose.pose.position.x = float(px)
        out.pose.pose.position.y = float(py)
        out.pose.pose.position.z = float(pz)
        out.pose.pose.orientation = Quaternion(x=float(qx), y=float(qy), z=float(qz), w=float(qw))
        out.twist.twist.linear.x = float(vx)
        out.twist.twist.linear.y = float(vy)
        out.twist.twist.linear.z = float(vz)
        self.pub.publish(out)

        t = TransformStamped()
        t.header.stamp = out.header.stamp
        t.header.frame_id = self.map_frame_id
        t.child_frame_id = self.child_frame_id
        t.transform.translation.x = out.pose.pose.position.x
        t.transform.translation.y = out.pose.pose.position.y
        t.transform.translation.z = out.pose.pose.position.z
        t.transform.rotation = out.pose.pose.orientation
        self.tf.sendTransform(t)

        self.count += 1
        if self.count % 50 == 0:
            self.get_logger().info(
                f"odom #{self.count}: pos=({px:.2f},{py:.2f},{pz:.2f}) "
                f"quat=({qx:.2f},{qy:.2f},{qz:.2f},{qw:.2f})"
            )


def main():
    if VehicleOdometry is None:
        print("px4_msgs not on PYTHONPATH — source px4_ros_com_ws/install/setup.bash first",
              file=sys.stderr)
        sys.exit(1)

    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument(
        "--namespace",
        default="",
        help="Drone namespace (e.g. 'drone_1'). Empty = single-drone root paths.",
    )
    args, ros_argv = parser.parse_known_args()

    rclpy.init(args=ros_argv)
    node = PX4OdomShim(namespace=args.namespace)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
