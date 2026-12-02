# SPDX-License-Identifier: Apache-2.0
"""Process registry: each child in its own process group, PIDs on disk, ordered graceful stop."""
from __future__ import annotations

import os
import signal
import subprocess
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Set, Tuple

def ros_setup_files(ws: str) -> List[str]:
    return [
        "/opt/ros/humble/setup.bash",
        os.path.expanduser("~/px4_ros_com_ws/install/setup.bash"),
        os.path.join(ws, "install", "setup.bash"),
    ]


ROS_SETUP = ros_setup_files(os.environ.get("AETHER_WS", os.path.expanduser("~/aether_ws")))
# Build without the workspace's own install, or colcon overlays the workspace on itself.
ROS_SETUP_BUILD = ROS_SETUP[:2]


def ros_wrap(cmd: Sequence[str], setup: Sequence[str] = ROS_SETUP) -> List[str]:
    """Run `cmd` under the ROS source order; exec so the PID is the command itself."""
    src = " && ".join(f"source {s}" for s in setup)
    return ["bash", "-c", f"{src} && exec \"$@\"", "ros-wrap", *cmd]


def ros_shell(script: str, setup: Sequence[str] = ROS_SETUP) -> List[str]:
    src = " && ".join(f"source {s}" for s in setup)
    return ["bash", "-o", "pipefail", "-c", f"{src} && {script}"]


def child_env(extra: Optional[Dict[str, str]] = None, drop_display: bool = True) -> Dict[str, str]:
    env = dict(os.environ)
    if drop_display:
        env.pop("DISPLAY", None)
        env.pop("WAYLAND_DISPLAY", None)
    if extra:
        env.update(extra)
    return env


def proc_pgid(pid: int) -> Optional[int]:
    try:
        with open(f"/proc/{pid}/stat", "r") as fh:
            stat = fh.read()
        fields = stat.rsplit(")", 1)[1].split()
        return int(fields[2])  # after ')' : state ppid pgrp ...
    except (OSError, ValueError, IndexError):
        return None


def pids_in_groups(pgids: Set[int]) -> List[Tuple[int, int]]:
    out: List[Tuple[int, int]] = []
    if not pgids:
        return out
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        pid = int(name)
        g = proc_pgid(pid)
        if g is not None and g in pgids:
            out.append((pid, g))
    return out


@dataclass
class Proc:
    name: str
    cmd: List[str]
    popen: subprocess.Popen
    log_path: Optional[str]
    started_t: float
    pgid: int
    stopped_t: Optional[float] = None
    exit_code: Optional[int] = None
    log_fh: Optional[object] = field(default=None, repr=False)

    @property
    def pid(self) -> int:
        return self.popen.pid

    def alive(self) -> bool:
        return self.popen.poll() is None


class ProcessRegistry:
    def __init__(self, run_dir: str, log=print) -> None:
        self.run_dir = run_dir
        self.pid_dir = os.path.join(run_dir, "pids")
        os.makedirs(self.pid_dir, exist_ok=True)
        self.procs: Dict[str, Proc] = {}
        self.order: List[str] = []
        self.log = log

    @property
    def pgids(self) -> Set[int]:
        return {p.pgid for p in self.procs.values()}

    def start(self, name: str, cmd: Sequence[str], cwd: Optional[str] = None, env: Optional[Dict[str, str]] = None, log_path: Optional[str] = None, stdin_devnull: bool = True) -> Proc:
        if name in self.procs and self.procs[name].alive():
            raise RuntimeError(f"process {name} already running")
        fh = open(log_path, "ab", buffering=0) if log_path else subprocess.DEVNULL
        popen = subprocess.Popen(
            list(cmd), cwd=cwd, env=env, stdout=fh, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL if stdin_devnull else None, start_new_session=True,
        )
        # start_new_session => setsid() in the child => pgid == sid == pid.
        pgid = popen.pid
        p = Proc(name=name, cmd=list(cmd), popen=popen, log_path=log_path, started_t=time.time(), pgid=pgid, log_fh=fh if log_path else None)
        self.procs[name] = p
        self.order.append(name)
        with open(os.path.join(self.pid_dir, f"{name}.pid"), "w") as pf:
            pf.write(f"{popen.pid}\n")
        with open(os.path.join(self.pid_dir, f"{name}.pgid"), "w") as pf:
            pf.write(f"{pgid}\n")
        self.log(f"[procs] started {name} pid={popen.pid} pgid={pgid}: {' '.join(cmd)[:200]}")
        return p

    def _signal(self, p: Proc, sig: int, group: bool) -> None:
        try:
            if group:
                os.killpg(p.pgid, sig)
            else:
                os.kill(p.pid, sig)
        except ProcessLookupError:
            pass
        except PermissionError:
            pass

    def _group_alive(self, p: Proc) -> List[int]:
        return [pid for pid, _ in pids_in_groups({p.pgid})]

    def stop(self, name: str, sig: int = signal.SIGINT, timeout: float = 10.0, group: bool = False, escalate: bool = True) -> Optional[int]:
        p = self.procs.get(name)
        if p is None:
            return None
        if p.alive():
            self.log(f"[procs] stopping {name} pid={p.pid} pgid={p.pgid} sig={sig} group={group} timeout={timeout}")
            self._signal(p, sig, group)
            if not self._wait(p, timeout) and escalate:
                self.log(f"[procs] {name} did not exit in {timeout}s; SIGTERM group {p.pgid}")
                self._signal(p, signal.SIGTERM, True)
                if not self._wait(p, 5.0):
                    self.log(f"[procs] {name} still alive; SIGKILL group {p.pgid}")
                    self._signal(p, signal.SIGKILL, True)
                    self._wait(p, 3.0)
        # Reap stragglers via the recorded pgid; a reaped leader's pgid cannot be looked up.
        left = self._group_alive(p)
        if left:
            self.log(f"[procs] {name}: {len(left)} straggler(s) in pgid {p.pgid}: {left}; SIGTERM")
            self._signal(p, signal.SIGTERM, True)
            t0 = time.time()
            while time.time() - t0 < 3.0 and self._group_alive(p):
                time.sleep(0.1)
            left = self._group_alive(p)
            if left:
                self.log(f"[procs] {name}: {len(left)} straggler(s) survived SIGTERM: {left}; SIGKILL")
                self._signal(p, signal.SIGKILL, True)
                t0 = time.time()
                while time.time() - t0 < 2.0 and self._group_alive(p):
                    time.sleep(0.1)
        p.exit_code = p.popen.returncode
        p.stopped_t = time.time()
        self._close(p)
        self.log(f"[procs] {name} exited rc={p.exit_code}; group {p.pgid} remaining={self._group_alive(p)}")
        return p.exit_code

    def _wait(self, p: Proc, timeout: float) -> bool:
        try:
            p.popen.wait(timeout=timeout)
            return True
        except subprocess.TimeoutExpired:
            return False

    def _close(self, p: Proc) -> None:
        if p.log_fh is not None:
            try:
                p.log_fh.close()
            except OSError:
                pass
            p.log_fh = None

    def stop_all(self, order: Optional[Sequence[str]] = None, sig: int = signal.SIGINT, timeout: float = 10.0) -> None:
        names = list(order) if order else list(reversed(self.order))
        for n in names:
            if n in self.procs:
                try:
                    self.stop(n, sig=sig, timeout=timeout, group=True)
                except Exception as exc:  # noqa: BLE001
                    self.log(f"[procs] stop {n} raised {exc!r}")
        for n in list(self.procs):
            if n not in names and self.procs[n].alive():
                self.stop(n, sig=signal.SIGTERM, timeout=5.0, group=True)
        self.sweep()

    def sweep(self, grace_s: float = 3.0) -> List[int]:
        groups = self.pgids
        left = pids_in_groups(groups)
        if not left:
            return []
        self.log(f"[procs] sweep: {len(left)} process(es) still in our groups {sorted(groups)}: {left}; SIGTERM")
        for g in groups:
            try:
                os.killpg(g, signal.SIGTERM)
            except (ProcessLookupError, PermissionError):
                pass
        t0 = time.time()
        while time.time() - t0 < grace_s and pids_in_groups(groups):
            time.sleep(0.1)
        left = pids_in_groups(groups)
        if left:
            self.log(f"[procs] sweep: {len(left)} survived SIGTERM: {left}; SIGKILL")
            for g in groups:
                try:
                    os.killpg(g, signal.SIGKILL)
                except (ProcessLookupError, PermissionError):
                    pass
            t0 = time.time()
            while time.time() - t0 < 2.0 and pids_in_groups(groups):
                time.sleep(0.1)
        left = [pid for pid, _ in pids_in_groups(groups)]
        if left:
            self.log(f"[procs] sweep: STILL ALIVE after SIGKILL: {left}")
        return left

    def force_kill_all(self) -> None:
        for g in self.pgids:
            try:
                os.killpg(g, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass

    def pids(self) -> Dict[str, int]:
        return {n: p.pid for n, p in self.procs.items()}
