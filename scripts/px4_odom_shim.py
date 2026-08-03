#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

import argparse
import math
import sys

import rclpy
from geometry_msgs.msg import Quaternion, TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from tf2_ros import TransformBroadcaster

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


def stamp_from_sample(timestamp_sample_us: int, now_ns: int, anchor_ns):
    if anchor_ns is None:
        if now_ns > 0 and timestamp_sample_us > 0:
            return now_ns, now_ns - timestamp_sample_us * 1000
        return now_ns, None
    return timestamp_sample_us * 1000 + anchor_ns, anchor_ns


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

        self.child_frame_id = f"{namespace}/base_link" if namespace else "base_link"

        self.sub = self.create_subscription(VehicleOdometry, in_topic, self.on_odom, qos)
        self.pub = self.create_publisher(Odometry, out_topic, 10)
        self.tf = TransformBroadcaster(self)
        self.count = 0
        self.anchor_ns = None
        self.get_logger().info(
            f"px4_odom_shim up: {in_topic} → {out_topic} (child_frame_id={self.child_frame_id})"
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

        out = Odometry()
        first_anchor = self.anchor_ns is None
        stamp_ns, self.anchor_ns = stamp_from_sample(
            int(msg.timestamp_sample),
            self.get_clock().now().nanoseconds,
            self.anchor_ns,
        )
        if first_anchor and self.anchor_ns is not None:
            self.get_logger().info(
                f"stamp anchor: {self.anchor_ns} ns "
                "(ROS now - timestamp_sample*1000; first-message transport "
                "latency absorbed as constant bias)"
            )
        stamp_sec, stamp_nanosec = divmod(stamp_ns, 1_000_000_000)
        out.header.stamp.sec = stamp_sec
        out.header.stamp.nanosec = stamp_nanosec
        out.header.frame_id = "map"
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
        t.header.frame_id = "map"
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
        help="Drone namespace (e.g. 'drone_1' for WS2). Empty = single-drone root paths.",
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
