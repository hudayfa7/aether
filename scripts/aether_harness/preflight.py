# SPDX-License-Identifier: Apache-2.0
"""Preflight checks: foreign processes, free space, UDP port, PX4 params, px4_msgs shape."""
from __future__ import annotations

import os
import re
from typing import Dict, Iterable, List, Optional, Set, Tuple

FOREIGN_PATTERN = re.compile(
    r"gz sim|bin/px4|MicroXRCEAgent|exploration_node|pilot_node|parameter_bridge|px4_odom_shim|ros2 bag|gz topic|rviz2|static_transform_publisher|ros2 launch"
)
SELF_MARKERS = ("aether_harness", "sim_headless.sh")

FREE_SPACE_FLOOR_GB = 20.0
AGENT_UDP_PORT = 8888

# Params a fresh SITL boot or the harness itself changes; anything else is stale state.
PX4_PARAM_ALLOWLIST_PREFIXES = ("CAL_", "SENS_")
PX4_PARAM_ALLOWLIST = {"COM_FLIGHT_UUID", "EKF2_MAG_DECL", "LND_FLIGHT_T_LO", "MAV_SYS_ID", "SYS_AUTOSTART", "UXRCE_DDS_KEY", "COM_ARM_WO_GPS",
                       "UXRCE_DDS_DOM_ID", "SYS_AUTOCONFIG",
                       "EKF2_HGT_REF", "EKF2_GPS_CTRL",
                       "EKF2_MAG_TYPE", "SENS_MAG_RATE"}

# Expected px4_msgs field counts for PX4 v1.14.3; newer px4_msgs differ.
PX4_MSGS_EXPECTED_FIELDS = {"VehicleOdometry": 13, "VehicleStatus": 37, "TrajectorySetpoint": 7, "VehicleCommand": 15}


def read_proc_table() -> List[Tuple[int, int, str]]:
    out: List[Tuple[int, int, str]] = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        try:
            with open(f"/proc/{pid}/cmdline", "rb") as fh:
                cmd = fh.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            with open(f"/proc/{pid}/stat", "r") as fh:
                stat = fh.read()
            ppid = int(stat.rsplit(")", 1)[1].split()[1])
        except (OSError, ValueError, IndexError):
            continue
        if cmd:
            out.append((pid, ppid, cmd))
    return out


def ancestors(table: Iterable[Tuple[int, int, str]], pid: int) -> Set[int]:
    parent = {p: pp for p, pp, _ in table}
    seen: Set[int] = set()
    cur = pid
    while cur in parent and cur not in seen and cur > 1:
        seen.add(cur)
        cur = parent[cur]
    return seen


def find_foreign(table: Iterable[Tuple[int, int, str]], own_pids: Set[int], pattern: re.Pattern = FOREIGN_PATTERN) -> List[Tuple[int, str]]:
    table = list(table)
    excluded: Set[int] = set(own_pids)
    for p in list(own_pids):
        excluded |= ancestors(table, p)
    hits: List[Tuple[int, str]] = []
    for pid, _, cmd in table:
        if pid in excluded:
            continue
        if any(mk in cmd for mk in SELF_MARKERS):
            continue
        if pattern.search(cmd):
            hits.append((pid, cmd))
    return hits


def ros2_daemon_pids(table: Iterable[Tuple[int, int, str]]) -> List[int]:
    return [pid for pid, _, cmd in table if "_ros2_daemon" in cmd]


def free_space_gb(path: str) -> float:
    st = os.statvfs(path)
    return st.f_bavail * st.f_frsize / 1e9


def check_free_space(path: str, floor_gb: float = FREE_SPACE_FLOOR_GB) -> Tuple[bool, float]:
    free = free_space_gb(path)
    return free >= floor_gb, free


def udp_port_in_use(port: int = AGENT_UDP_PORT, proc_net_udp: str = "/proc/net/udp", table: Optional[Iterable[Tuple[int, int, str]]] = None) -> Optional[Dict]:
    try:
        with open(proc_net_udp) as fh:
            lines = fh.read().splitlines()[1:]
    except OSError:
        return None
    want = f":{port:04X}"
    hit = None
    for ln in lines:
        parts = ln.split()
        if len(parts) < 10:
            continue
        local = parts[1]
        if local.upper().endswith(want):
            hit = {"local": local, "inode": parts[9], "pid": None, "cmd": None}
            break
    if hit is None:
        return None
    inode = hit["inode"]
    try:
        for name in os.listdir("/proc"):
            if not name.isdigit():
                continue
            fd_dir = f"/proc/{name}/fd"
            try:
                for fd in os.listdir(fd_dir):
                    try:
                        if os.readlink(os.path.join(fd_dir, fd)) == f"socket:[{inode}]":
                            hit["pid"] = int(name)
                            with open(f"/proc/{name}/cmdline", "rb") as fh:
                                hit["cmd"] = fh.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
                            return hit
                    except OSError:
                        continue
            except OSError:
                continue
    except OSError:
        pass
    return hit


def agent_log_problem(text: str) -> Optional[str]:
    if "bind error" in text or "Error while starting" in text:
        return "UDP port in use (agent log: 'bind error' / 'Error while starting IPvX agent')"
    return None


_PARAM_LINE_RE = re.compile(r"^[x ] [ +*] ([A-Z0-9_]+) \[[\d,]+\] : (\S+)")


def parse_param_show(text: str) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for ln in text.splitlines():
        m = _PARAM_LINE_RE.match(ln.strip("\r"))
        if m:
            out[m.group(1)] = m.group(2)
    return out


def px4_params_not_allowed(params: Dict[str, str], allow: Set[str] = PX4_PARAM_ALLOWLIST, prefixes: Tuple[str, ...] = PX4_PARAM_ALLOWLIST_PREFIXES) -> Dict[str, str]:
    return {k: v for k, v in params.items() if k not in allow and not k.startswith(prefixes)}


def px4_msgs_shape_mismatch(counts: Dict[str, int], expected: Dict[str, int] = PX4_MSGS_EXPECTED_FIELDS) -> Dict[str, Tuple[Optional[int], int]]:
    return {k: (counts.get(k), v) for k, v in expected.items() if counts.get(k) != v}
