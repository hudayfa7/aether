# SPDX-License-Identifier: Apache-2.0
"""manifest.json inputs that bind a run to its git sha, PX4 tree, gz version and host."""
from __future__ import annotations

import hashlib
import os
import platform
import subprocess
import time
from typing import Dict, List, Optional

from .verdict.verdict import sha256_file


def _run(cmd: List[str], cwd: Optional[str] = None, timeout: float = 60) -> str:
    try:
        return subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, timeout=timeout).stdout.strip()
    except Exception as exc:  # noqa: BLE001
        return f"<error: {exc}>"


_SHA_RE = None


def git_info(ws: str) -> Dict:
    global _SHA_RE
    import re

    if _SHA_RE is None:
        _SHA_RE = re.compile(r"[0-9a-f]{7,40}")
    sha = _run(["git", "rev-parse", "HEAD"], ws)
    if not _SHA_RE.fullmatch(sha):
        baked = os.environ.get("AETHER_GIT_SHA", "").strip()
        if _SHA_RE.fullmatch(baked):
            return {
                "sha": baked,
                "short": baked[:7],
                "dirty": None,
                "status_porcelain": [],
                "diff_sha256": None,
                "describe": None,
                "source": "AETHER_GIT_SHA env (no git tree at ws; e.g. the Docker image bakes the build-time sha)",
            }
    status = _run(["git", "status", "--porcelain"], ws)
    diff = _run(["git", "diff", "HEAD"], ws)
    # Include the porcelain status so untracked files change the fingerprint.
    fingerprint = hashlib.sha256((diff + "\n" + status).encode()).hexdigest() if status or diff else None
    return {
        "sha": sha,
        "short": sha[:7],
        "dirty": bool(status),
        "status_porcelain": status.splitlines(),
        "diff_sha256": fingerprint,
        "describe": _run(["git", "describe", "--always", "--dirty", "--tags"], ws),
    }


def px4_info(px4_dir: str) -> Dict:
    return {
        "dir": px4_dir,
        "describe": _run(["git", "describe", "--always", "--dirty", "--tags"], px4_dir),
        "sha": _run(["git", "rev-parse", "HEAD"], px4_dir),
        "status_porcelain": _run(["git", "status", "--porcelain"], px4_dir).splitlines(),
    }


def gz_version() -> str:
    return _run(["gz", "sim", "--versions"])


def gpu_info() -> str:
    return _run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"])


def build_mtimes(ws: str) -> Dict[str, Optional[str]]:
    out: Dict[str, Optional[str]] = {}
    for rel in (
        "install/aether_ros_bridge/lib/aether_ros_bridge/exploration_node",
        "install/aether_pilot/lib/aether_pilot/pilot_node",
        "install/aether_scenario_gen/lib/aether_scenario_gen/coverage_eval",
    ):
        p = os.path.join(ws, rel)
        out[rel] = time.strftime("%Y-%m-%dT%H:%M:%S", time.localtime(os.path.getmtime(p))) if os.path.exists(p) else None
    return out


def px4_msgs_binding() -> Dict:
    out: Dict = {"file": None, "fields": {}, "error": None}
    try:
        import px4_msgs  # type: ignore
        import px4_msgs.msg as m  # type: ignore

        out["file"] = getattr(px4_msgs, "__file__", None)
        for n in ("VehicleOdometry", "VehicleStatus", "TrajectorySetpoint", "VehicleCommand"):
            try:
                out["fields"][n] = len(getattr(m, n).get_fields_and_field_types())
            except Exception as exc:  # noqa: BLE001
                out["fields"][n] = None
                out["error"] = f"{n}: {exc!r}"
    except Exception as exc:  # noqa: BLE001
        out["error"] = repr(exc)
    return out


def judge_record() -> Dict:
    from .verdict import judge_record as _judge

    return _judge()


def host_info() -> Dict:
    return {
        "hostname": platform.node(),
        "kernel": platform.release(),
        "python": platform.python_version(),
        "gpu": gpu_info(),
        "nproc": os.cpu_count(),
        "gz_versions": gz_version(),
        "ros_distro": os.environ.get("ROS_DISTRO"),
        "px4_msgs": px4_msgs_binding(),
    }


def pilot_constants(ws: str) -> Dict:
    import re

    want = {
        "safety.py": ["R_DILATION_CELLS", "K_DILATION_EXEMPT_CELLS", "BRAKE_STANDOFF_M", "BRAKE_T_REACT_S", "BRAKE_PROBE_CAP_M", "BRAKE_V_FLOOR_M_S"],
        "crash_guard.py": ["TILT_CRASH_RAD", "TILT_SUSTAIN_SEC", "ODOM_JUMP_FLOOR_M"],
        "altitude.py": ["MIN_ALT_M_ENU", "MAX_ALT_M_ENU", "TAKEOFF_ALT_M_ENU", "ASCENT_RELEASE_EPSILON_M"],
    }
    out: Dict[str, Dict[str, str]] = {}
    for fname, names in want.items():
        p = os.path.join(ws, "src", "aether_pilot", "aether_pilot", fname)
        out[fname] = {}
        if not os.path.exists(p):
            continue
        text = open(p).read()
        for n in names:
            m = re.search(rf"^{n}\s*=\s*([^#\n]+)", text, re.M)
            out[fname][n] = m.group(1).strip() if m else None
    return out
