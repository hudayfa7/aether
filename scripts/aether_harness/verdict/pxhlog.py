# SPDX-License-Identifier: Apache-2.0
"""PX4 console log (pxh or daemon stdout): ANSI-stripped response tokens."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Tuple

_ANSI_RE = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")
_SPAWN_RE = re.compile(r"PX4_GZ_MODEL_POSE set, spawning at: ([-\d.]+),([-\d.]+),([-\d.]+)")
_ULG_RE = re.compile(r"Opened full log file: (\S+\.ulg)")
_WORKDIR_RE = re.compile(r"working directory (\S+)")
_ALREADY_RE = re.compile(r"gazebo already running world: (\S+)")
_STARTING_RE = re.compile(r"starting gazebo with world: (\S+)")
_BRIDGE_RE = re.compile(r"\[gz_bridge\] world: (\S+), model name: (\S+),")

TOKENS = {
    "ready_for_takeoff": "Ready for takeoff!",
    "armed": "Armed by internal command",
    "takeoff_detected": "Takeoff detected",
    "landing_detected": "Landing detected",
    "disarmed": "Disarmed",
    "failsafe_activated": "Failsafe activated",
    "attitude_failure": "Preflight Fail: Attitude failure",
    "unknown_command": "unknown command",
    "service_timeout": "Service call timed out",
    "entity_factory_failed": "EntityFactory service call failed",
    "clock_timeout": "timed out waiting for clock message",
    "server_already_running": "PX4 server already running",
    "gps_drift": "Drift too high",
    "startup_ok": "Startup script returned successfully",
    "px4_exiting": "PX4 Exiting...",
}


def strip_ansi(text: str) -> str:
    return _ANSI_RE.sub("", text)


@dataclass
class PxhAnalysis:
    counts: Dict[str, int] = field(default_factory=dict)
    spawn_pose: Optional[Tuple[float, float, float]] = None
    ulg_path: Optional[str] = None
    workdir: Optional[str] = None
    world_attached: Optional[str] = None
    world_started_own: Optional[str] = None
    bridge_world: Optional[str] = None
    bridge_model: Optional[str] = None
    lines_with: Dict[str, List[int]] = field(default_factory=dict)
    # Token counts after the flight-end mark, up to the first 'Landing detected'.
    post_mark_counts: Optional[Dict[str, int]] = None

    def count(self, key: str) -> int:
        return self.counts.get(key, 0)

    def as_dict(self) -> Dict:
        d = asdict(self)
        return d


def analyze_pxh_text(text: str) -> PxhAnalysis:
    a = PxhAnalysis()
    clean = strip_ansi(text)
    for k in TOKENS:
        a.counts[k] = 0
        a.lines_with[k] = []
    for i, ln in enumerate(clean.splitlines(), start=1):
        for k, tok in TOKENS.items():
            if tok in ln:
                if k == "disarmed" and "Disarmed" not in ln.split("]")[-1]:
                    continue
                a.counts[k] += 1
                a.lines_with[k].append(i)
        m = _SPAWN_RE.search(ln)
        if m and a.spawn_pose is None:
            a.spawn_pose = (float(m.group(1)), float(m.group(2)), float(m.group(3)))
        m = _ULG_RE.search(ln)
        if m:
            a.ulg_path = m.group(1)
        m = _WORKDIR_RE.search(ln)
        if m and a.workdir is None:
            a.workdir = m.group(1)
        m = _ALREADY_RE.search(ln)
        if m:
            a.world_attached = m.group(1)
        m = _STARTING_RE.search(ln)
        if m:
            a.world_started_own = m.group(1)
        m = _BRIDGE_RE.search(ln)
        if m:
            a.bridge_world, a.bridge_model = m.group(1), m.group(2)
    return a


def analyze_pxh_log(path: str, end_offset: Optional[int] = None) -> PxhAnalysis:
    """`end_offset` (bytes) cuts the log at flight end, before PX4's teardown events."""
    with open(path, "rb") as fh:
        raw = fh.read()
    post = None
    if end_offset is not None and 0 <= end_offset < len(raw):
        tail = strip_ansi(raw[end_offset:].decode("utf-8", errors="replace"))
        cut = tail.find(TOKENS["landing_detected"])
        segment = tail if cut < 0 else tail[:cut]
        post = {k: segment.count(tok) for k, tok in TOKENS.items() if k in ("failsafe_activated", "attitude_failure", "disarmed")}
        raw = raw[:end_offset]
    a = analyze_pxh_text(raw.decode("utf-8", errors="replace"))
    a.post_mark_counts = post
    return a
