# SPDX-License-Identifier: Apache-2.0
"""In-process rclpy monitor of per-drone odom, vehicle status, cloud rate and /clock."""
from __future__ import annotations

import threading
import time
from typing import Dict, Optional, Tuple


class RosMonitor:
    def __init__(self, drone_namespaces, node_name: str = "aether_harness_monitor") -> None:
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import PointCloud2
        try:
            from px4_msgs.msg import VehicleStatus
        except ImportError as exc:  # pragma: no cover - env guard
            raise RuntimeError(f"px4_msgs not importable (source order humble -> px4_ros_com_ws -> aether_ws): {exc}")

        self._rclpy = rclpy
        rclpy.init(args=None)
        self.node = rclpy.create_node(node_name)
        self._lock = threading.Lock()
        self.odom: Dict[str, Tuple] = {}
        self.status: Dict[str, Tuple] = {}
        self.cloud_count: Dict[str, int] = {}
        self.cloud_last_t: Dict[str, float] = {}
        best_effort = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=10, durability=DurabilityPolicy.VOLATILE)
        self._subs = []
        from rosgraph_msgs.msg import Clock

        self.clock: Optional[Tuple[float, float]] = None  # (wall, sim)
        self._clock_first: Optional[Tuple[float, float]] = None
        self._subs.append(self.node.create_subscription(Clock, "/clock", self._on_clock, best_effort))
        self.cloud_first_t: Dict[str, float] = {}
        for ns in drone_namespaces:
            self.cloud_count[ns] = 0
            self._subs.append(self.node.create_subscription(Odometry, f"/{ns}/odom", self._mk_odom(ns), best_effort))
            self._subs.append(self.node.create_subscription(VehicleStatus, f"/{ns}/fmu/out/vehicle_status", self._mk_status(ns), best_effort))
            # raw=True: count the large depth cloud without deserialising it in Python.
            self._subs.append(self.node.create_subscription(PointCloud2, f"/{ns}/cloud", self._mk_cloud(ns), best_effort, raw=True))
        self._exec = SingleThreadedExecutor()
        self._exec.add_node(self.node)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._spin, name="rosmon-spin", daemon=True)
        self._thread.start()

    def _spin(self) -> None:
        while not self._stop.is_set() and self._rclpy.ok():
            try:
                self._exec.spin_once(timeout_sec=0.2)
            except Exception:  # noqa: BLE001 - keep spinning through transient errors
                time.sleep(0.05)

    def _mk_odom(self, ns: str):
        def cb(msg):
            p = msg.pose.pose.position
            q = msg.pose.pose.orientation
            with self._lock:
                self.odom[ns] = (time.time(), p.x, p.y, p.z, q.x, q.y, q.z, q.w)
        return cb

    def _mk_status(self, ns: str):
        def cb(msg):
            with self._lock:
                self.status[ns] = (time.time(), int(msg.arming_state), int(msg.nav_state), bool(msg.failsafe))
        return cb

    def _mk_cloud(self, ns: str):
        def cb(_raw_bytes):
            now = time.time()
            with self._lock:
                self.cloud_count[ns] += 1
                self.cloud_last_t[ns] = now
                self.cloud_first_t.setdefault(ns, now)
        return cb

    def cloud_rate_hz(self, ns: str) -> Optional[float]:
        with self._lock:
            n = self.cloud_count.get(ns, 0)
            t0 = self.cloud_first_t.get(ns)
            t1 = self.cloud_last_t.get(ns)
        if n < 2 or t0 is None or t1 is None or t1 - t0 < 2.0:
            return None
        return (n - 1) / (t1 - t0)

    def _on_clock(self, msg) -> None:
        sim = msg.clock.sec + msg.clock.nanosec * 1e-9
        with self._lock:
            self.clock = (time.time(), sim)
            if self._clock_first is None:
                self._clock_first = self.clock

    def rtf(self) -> Optional[float]:
        """Real-time factor since the first /clock sample (None until 2 s)."""
        with self._lock:
            if self.clock is None or self._clock_first is None:
                return None
            dw = self.clock[0] - self._clock_first[0]
            if dw < 2.0:
                return None
            return (self.clock[1] - self._clock_first[1]) / dw

    def sim_time(self) -> Optional[float]:
        with self._lock:
            return None if self.clock is None else self.clock[1]

    def latest_odom(self, ns: str) -> Optional[Tuple]:
        with self._lock:
            return self.odom.get(ns)

    def latest_status(self, ns: str) -> Optional[Tuple]:
        with self._lock:
            return self.status.get(ns)

    def clouds(self, ns: str) -> Tuple[int, Optional[float]]:
        with self._lock:
            return self.cloud_count.get(ns, 0), self.cloud_last_t.get(ns)

    def count_publishers(self, topic: str) -> int:
        return self.node.count_publishers(topic)

    def shutdown(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            self._exec.remove_node(self.node)
            self.node.destroy_node()
        except Exception:  # noqa: BLE001
            pass
        try:
            self._rclpy.shutdown()
        except Exception:  # noqa: BLE001
            pass
