# SPDX-License-Identifier: Apache-2.0
"""rosbag2 reader; t is receive wall time (s), stamp is header.stamp sim time (s)."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


@dataclass
class OdomTrack:
    t: np.ndarray
    xyz: np.ndarray
    quat: np.ndarray
    stamp: np.ndarray

    def __len__(self) -> int:
        return int(self.t.shape[0])

    def rate_hz(self) -> float:
        return float((len(self) - 1) / max(self.t[-1] - self.t[0], 1e-9)) if len(self) > 1 else 0.0

    def max_gap_s(self) -> float:
        return float(np.max(np.diff(self.t))) if len(self) > 1 else 0.0

    def nan_count(self) -> int:
        return int(np.isnan(self.xyz).any(axis=1).sum())


@dataclass
class StatusTrack:
    t: np.ndarray
    arming_state: np.ndarray
    nav_state: np.ndarray
    failsafe: np.ndarray

    def __len__(self) -> int:
        return int(self.t.shape[0])


@dataclass
class TargetTrack:
    t: np.ndarray
    stamp: np.ndarray

    def __len__(self) -> int:
        return int(self.t.shape[0])


DIAG_KEYS = ("cycle_time_ms", "cloud_age_ms", "odom_pair_dt_ms", "ring_span_ms", "ring_count", "cloud_points_in", "clouds_dropped_stale", "tf_drops")


def diag_row(values: Dict[str, str], keys: tuple = DIAG_KEYS) -> List[float]:
    out: List[float] = []
    for k in keys:
        v = values.get(k)
        try:
            out.append(float(v) if v is not None else float("nan"))
        except (TypeError, ValueError):
            out.append(float("nan"))
    return out


@dataclass
class DiagTrack:
    t: np.ndarray
    values: Dict[str, np.ndarray]

    def __len__(self) -> int:
        return int(self.t.shape[0])

    def has(self, key: str) -> bool:
        col = self.values.get(key)
        return col is not None and bool(np.isfinite(col).any())

    def column(self, key: str) -> Optional[np.ndarray]:
        return self.values.get(key) if self.has(key) else None


@dataclass
class BagSummary:
    path: str
    start_t: Optional[float] = None
    duration_s: float = 0.0
    topics: Dict[str, int] = field(default_factory=dict)
    odom: Optional[OdomTrack] = None
    status: Optional[StatusTrack] = None
    frontier_counts: List = field(default_factory=list)
    voxel_grid_msgs: int = 0
    target: Optional[TargetTrack] = None
    diag: Optional[DiagTrack] = None

    def as_dict(self) -> Dict:
        return {
            "path": self.path,
            "start_t": self.start_t,
            "duration_s": self.duration_s,
            "topics": self.topics,
            "odom": None if self.odom is None else {
                "n": len(self.odom), "rate_hz": self.odom.rate_hz(), "max_gap_s": self.odom.max_gap_s(), "nan": self.odom.nan_count(),
                "t_first": float(self.odom.t[0]) if len(self.odom) else None,
            },
            "status": None if self.status is None else {"n": len(self.status)},
            "frontier_frames": len(self.frontier_counts),
            "frontier_last_count": self.frontier_counts[-1][1] if self.frontier_counts else None,
            "frontier_peak": max((c for _, c in self.frontier_counts), default=None),
            "voxel_grid_msgs": self.voxel_grid_msgs,
            "target": None if self.target is None else {"n": len(self.target)},
            "diagnostics": None if self.diag is None else {"n": len(self.diag), "keys_present": [k for k in DIAG_KEYS if self.diag.has(k)]},
        }


def read_metadata(bag_dir: str) -> Dict:
    import os
    import yaml

    path = os.path.join(bag_dir, "metadata.yaml")
    if not os.path.exists(path):
        return {}
    with open(path) as fh:
        doc = yaml.safe_load(fh)
    info = doc.get("rosbag2_bagfile_information", {})
    topics = {}
    for entry in info.get("topics_with_message_count", []):
        topics[entry["topic_metadata"]["name"]] = int(entry.get("message_count", 0))
    start = info.get("starting_time", {}).get("nanoseconds_since_epoch")
    dur = info.get("duration", {}).get("nanoseconds")
    return {
        "topics": topics,
        "start_t": start * 1e-9 if start is not None else None,
        "duration_s": dur * 1e-9 if dur is not None else 0.0,
        "message_count": info.get("message_count"),
    }


def read_bag(bag_dir: str, ns: str = "drone_1", want_status: bool = True) -> BagSummary:
    from rclpy.serialization import deserialize_message
    from rosbag2_py import ConverterOptions, SequentialReader, StorageOptions
    from diagnostic_msgs.msg import DiagnosticArray
    from geometry_msgs.msg import PoseStamped
    from nav_msgs.msg import Odometry
    from visualization_msgs.msg import MarkerArray

    status_type = None
    if want_status:
        try:
            from px4_msgs.msg import VehicleStatus as status_type  # type: ignore
        except ImportError:
            status_type = None

    odom_topic = f"/{ns}/odom"
    status_topic = f"/{ns}/fmu/out/vehicle_status"
    frontier_topic = f"/{ns}/aether/viz/frontiers"
    grid_topic = f"/{ns}/aether/viz/voxel_grid"
    target_topic = f"/{ns}/aether/target"
    diag_topic = f"/{ns}/aether/diagnostics"

    summary = BagSummary(path=bag_dir)
    # Voxel grids are GBs: count them from metadata, never stream them.
    meta = read_metadata(bag_dir)
    summary.topics = meta.get("topics", {})
    summary.voxel_grid_msgs = summary.topics.get(grid_topic, 0)
    if meta.get("start_t") is not None:
        summary.start_t = meta["start_t"]
        summary.duration_s = meta.get("duration_s", 0.0)

    reader = SequentialReader()
    reader.open(
        StorageOptions(uri=bag_dir, storage_id=""),
        ConverterOptions(input_serialization_format="cdr", output_serialization_format="cdr"),
    )
    try:
        from rosbag2_py import StorageFilter
        reader.set_filter(StorageFilter(topics=[odom_topic, status_topic, frontier_topic, target_topic, diag_topic]))
    except Exception:  # noqa: BLE001 - older rosbag2 without filters: stream all
        pass
    odom_rows: List[List[float]] = []
    st_rows: List[List[float]] = []
    tgt_rows: List[List[float]] = []
    diag_rows: List[List[float]] = []
    t_min = None
    t_max = None
    while reader.has_next():
        topic, raw, t_ns = reader.read_next()
        t = t_ns * 1e-9
        t_min = t if t_min is None else min(t_min, t)
        t_max = t if t_max is None else max(t_max, t)
        if topic == odom_topic:
            m = deserialize_message(raw, Odometry)
            p = m.pose.pose.position
            q = m.pose.pose.orientation
            odom_rows.append([t, p.x, p.y, p.z, q.x, q.y, q.z, q.w, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9])
        elif topic == status_topic and status_type is not None:
            m = deserialize_message(raw, status_type)
            st_rows.append([t, int(m.arming_state), int(m.nav_state), 1.0 if bool(m.failsafe) else 0.0])
        elif topic == frontier_topic:
            m = deserialize_message(raw, MarkerArray)
            n = sum(1 for mk in m.markers if mk.action != 3)  # 3 = DELETEALL
            summary.frontier_counts.append((t, n))
        elif topic == target_topic:
            m = deserialize_message(raw, PoseStamped)
            tgt_rows.append([t, m.header.stamp.sec + m.header.stamp.nanosec * 1e-9])
        elif topic == diag_topic:
            m = deserialize_message(raw, DiagnosticArray)
            if m.status:
                diag_rows.append([t] + diag_row({kv.key: kv.value for kv in m.status[0].values}))
    if summary.start_t is None and t_min is not None:
        summary.start_t = t_min
        summary.duration_s = (t_max or t_min) - t_min
    if odom_rows:
        a = np.asarray(odom_rows)
        summary.odom = OdomTrack(a[:, 0], a[:, 1:4], a[:, 4:8], a[:, 8])
    if st_rows:
        a = np.asarray(st_rows)
        summary.status = StatusTrack(a[:, 0], a[:, 1].astype(int), a[:, 2].astype(int), a[:, 3] > 0.5)
    if tgt_rows:
        a = np.asarray(tgt_rows)
        summary.target = TargetTrack(a[:, 0], a[:, 1])
    if diag_rows:
        a = np.asarray(diag_rows, dtype=float)
        summary.diag = DiagTrack(a[:, 0], {k: a[:, 1 + i] for i, k in enumerate(DIAG_KEYS)})
    return summary
