# SPDX-License-Identifier: Apache-2.0
"""Headless flight run: start the sim stack, arm, monitor, tear down and score the flight."""
from __future__ import annotations

import glob
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import px4_indoor_ekf

from . import manifest as mf
from . import preflight
from .monitor import EndConditionTracker
from .procs import ROS_SETUP_BUILD, ProcessRegistry, child_env, ros_shell, ros_wrap
from .verdict.truth import TruthParser
from .verdict.verdict import VerdictInputs, compute_verdict, write_verdict

EXIT_PASS, EXIT_FAIL, EXIT_INFRA = 0, 1, 2
RENDERING_LABEL = "headless-rendering (EGL, gz sim -s --headless-rendering), unvalidated vs the operator's GUI flights"

# Arm gate, metres: truth-vs-odom z, and xy vs spawn (catches only gross origin errors).
EKF_GATE_Z_M = 0.15
EKF_GATE_XY_M = 0.75
EKF_GATE_POLL_S = 60.0
TRUTH_STALL_S = 3.0


class InfraError(RuntimeError):
    """A harness/infra failure: never a flight verdict."""


def ring_poses(cfg: "HarnessConfig", layout_module) -> List[Tuple[float, float, float]]:
    return layout_module.compute_ring_poses(cfg.num_drones, cfg.radius, 0.1, cfg.spawn_angle_deg)


def launch_args(cfg: "HarnessConfig", world: str) -> List[str]:
    args = [f"num_drones:={cfg.num_drones}", f"world:={world}", "px4_owned:=false", "rviz:=false", f"radius:={cfg.radius}", f"spawn_angle:={cfg.spawn_angle_deg}"]
    if cfg.swarm_penalty is not None:
        args.append(f"swarm_penalty:={cfg.swarm_penalty}")
    return args


@dataclass
class HarnessConfig:
    world: str
    num_drones: int = 1
    max_flight_s: float = 1200.0
    run_id: Optional[str] = None
    build: bool = True
    radius: float = 2.5
    spawn_angle_deg: float = 0.0
    swarm_penalty: Optional[float] = None
    ws: str = os.path.expanduser("~/aether_ws")
    px4_dir: str = os.path.expanduser("~/PX4-Autopilot")
    agent_port: int = 8888
    skip_verdict: bool = False
    prearm_settle_s: float = 30.0
    keep_bag: bool = True
    free_space_floor_gb: float = preflight.FREE_SPACE_FLOOR_GB
    rendering: str = RENDERING_LABEL
    argv: List[str] = field(default_factory=list)


class Harness:
    def __init__(self, cfg: HarnessConfig) -> None:
        self.cfg = cfg
        self.ws = os.path.abspath(cfg.ws)
        self.world = os.path.abspath(cfg.world)
        if not os.path.exists(self.world):
            raise InfraError(f"world not found: {self.world}")
        self.run_id = cfg.run_id or time.strftime("%Y%m%dT%H%M%S")
        self.run_dir = self._unique_run_dir(os.path.join(self.ws, "logs_local", "runs", self.run_id))
        os.makedirs(self.run_dir, exist_ok=True)
        self._log_fh = open(os.path.join(self.run_dir, "harness.log"), "a", buffering=1)
        self.procs = ProcessRegistry(self.run_dir, log=self.log)
        self.timeline: Dict[str, float] = {}
        self.manifest: Dict = {}
        self.ros: Optional[object] = None
        self.end_reason: Optional[Tuple[str, str]] = None
        self.arm_t: Dict[str, float] = {}
        self.ascent_release_t: Dict[str, float] = {}
        self.frame_offset_at_arm: Dict[str, List[float]] = {}
        self.namespaces = [f"drone_{k}" for k in range(1, cfg.num_drones + 1)]
        self.truth_offset = 0
        self.truth_parser = TruthParser()
        self._stopping = False
        self._force_signals = 0
        self.infra_error: Optional[str] = None
        sys.path.insert(0, os.path.join(self.ws, "install", "aether_ros_bridge", "share", "aether_ros_bridge", "launch"))
        import n_drone_layout  # single source of poses / world name  # noqa: E402

        self.layout = n_drone_layout
        self.world_name = n_drone_layout.world_name_from_sdf(self.world)
        self.poses = ring_poses(cfg, n_drone_layout)
        self.pose_strings = [n_drone_layout.format_spawn_pose(p) for p in self.poses]

    @staticmethod
    def _unique_run_dir(base: str) -> str:
        if not os.path.exists(base) or not os.listdir(base):
            return base
        k = 2
        while os.path.exists(f"{base}-{k}"):
            k += 1
        return f"{base}-{k}"

    def log(self, msg: str) -> None:
        line = f"[{time.time():.3f}] {msg}"
        try:
            print(line, flush=True)
        except (OSError, ValueError):
            pass
        try:
            self._log_fh.write(line + "\n")
        except (OSError, ValueError):
            pass

    def mark(self, step: str) -> None:
        self.timeline[step] = time.time()
        self.log(f"=== {step}")

    def _write_manifest(self, **extra) -> None:
        self.manifest.update(extra)
        self.manifest["timeline"] = self.timeline
        self.manifest["pids"] = self.procs.pids()
        self.manifest["pgids"] = sorted(self.procs.pgids)
        with open(os.path.join(self.run_dir, "manifest.json"), "w") as fh:
            json.dump(self.manifest, fh, indent=2, sort_keys=True, default=str)

    def _gz_env(self) -> Dict[str, str]:
        models = os.path.join(self.cfg.px4_dir, "Tools", "simulation", "gz", "models")
        worlds = os.path.join(self.cfg.px4_dir, "Tools", "simulation", "gz", "worlds")
        existing = os.environ.get("GZ_SIM_RESOURCE_PATH", "")
        px4_path = f"{models}:{worlds}" + (f":{existing}" if existing else "")
        # Repo models first, so they shadow PX4's own x500_depth.
        path = self.layout.gz_resource_path(os.path.join(self.ws, "models"), px4_path)
        return child_env({"GZ_SIM_RESOURCE_PATH": path, "PX4_GZ_MODELS": models, "PX4_GZ_WORLDS": worlds, "PYTHONPATH": self._pythonpath()})

    def _pythonpath(self) -> str:
        scripts = os.path.join(self.ws, "scripts")
        cur = os.environ.get("PYTHONPATH", "")
        return scripts + (os.pathsep + cur if cur else "")

    def _wait_for(self, what: str, pred, timeout: float, interval: float = 0.5) -> None:
        t0 = time.time()
        while time.time() - t0 < timeout:
            if pred():
                self.log(f"ready: {what} after {time.time() - t0:.1f}s")
                return
            time.sleep(interval)
        raise InfraError(f"timeout ({timeout:.0f}s) waiting for {what}")

    @staticmethod
    def _read(path: str) -> str:
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                return fh.read()
        except OSError:
            return ""

    @staticmethod
    def _size(path: str) -> Optional[int]:
        try:
            return os.path.getsize(path)
        except OSError:
            return None

    def _gz(self, *args: str, timeout: float = 15.0) -> str:
        try:
            return subprocess.run(["gz", *args], capture_output=True, text=True, timeout=timeout, env=self._gz_env()).stdout
        except subprocess.TimeoutExpired:
            return ""

    def _px4_bin(self, name: str) -> str:
        return os.path.join(self.cfg.px4_dir, "build", "px4_sitl_default", "bin", name)

    def _px4_rootfs(self, k: int) -> str:
        return os.path.join(self.cfg.px4_dir, "build", "px4_sitl_default", "rootfs", str(k))

    def _px4_client(self, instance: int, tool: str, *args: str, timeout: float = 20.0) -> Tuple[int, str]:
        cmd = [self._px4_bin(tool), "--instance", str(instance), *args]
        res = subprocess.run(cmd, cwd=self.cfg.px4_dir, capture_output=True, text=True, timeout=timeout, env=child_env())
        out = (res.stdout + res.stderr).strip()
        self.log(f"px4 client {' '.join(cmd[1:])} -> rc={res.returncode}: {out[:300]}")
        return res.returncode, out

    def s0_preflight(self) -> None:
        self.mark("S0 preflight")
        ok_space, free_gb = preflight.check_free_space(self.run_dir, self.cfg.free_space_floor_gb)
        self.log(f"free space {free_gb:.1f} GB (floor {self.cfg.free_space_floor_gb:.0f} GB)")
        if not ok_space:
            raise InfraError(f"free space {free_gb:.1f} GB below the {self.cfg.free_space_floor_gb:.0f} GB floor (a run writes a multi-GB bag)")
        table = preflight.read_proc_table()
        foreign = preflight.find_foreign(table, {os.getpid()})
        daemon_running = bool(preflight.ros2_daemon_pids(table))
        port = preflight.udp_port_in_use(self.cfg.agent_port)
        pre = {"foreign": [{"pid": p, "cmd": c} for p, c in foreign], "ros2_daemon_running": daemon_running, "free_space_gb": free_gb, "udp_port_owner": port}
        with open(os.path.join(self.run_dir, "preflight.json"), "w") as fh:
            json.dump(pre, fh, indent=2)
        if foreign:
            raise InfraError("foreign sim/ROS processes present (NOT killed): " + "; ".join(f"{p}:{c[:80]}" for p, c in foreign))
        if port is not None:
            raise InfraError(f"UDP {self.cfg.agent_port} already bound by pid {port.get('pid')} ({(port.get('cmd') or '?')[:80]}) (NOT killed)")
        clocks = [ln for ln in self._gz("topic", "-l").splitlines() if re.match(r"^/world/.*/clock$", ln)]
        if clocks:
            raise InfraError(f"orphan gz world(s) present (NOT killed): {clocks}")
        if os.path.exists(os.path.join(self.run_dir, "bag")):
            raise InfraError(f"{self.run_dir}/bag exists; rosbag2 refuses an existing -o dir")
        host = mf.host_info()
        mismatch = preflight.px4_msgs_shape_mismatch(host["px4_msgs"].get("fields", {}))
        self.log(f"px4_msgs: {host['px4_msgs']}")
        if host["px4_msgs"].get("error") or mismatch:
            raise InfraError(f"px4_msgs binding wrong: file={host['px4_msgs'].get('file')} mismatch={mismatch} error={host['px4_msgs'].get('error')} (expected PX4 v1.14.3 shape {preflight.PX4_MSGS_EXPECTED_FIELDS})")
        from .rosmon import RosMonitor

        self.ros = RosMonitor(self.namespaces)
        time.sleep(2.0)
        n_clock = self.ros.count_publishers("/clock")
        if n_clock:
            raise InfraError(f"/clock already has {n_clock} publisher(s) (leftover parameter_bridge?)")
        ws_git = mf.git_info(self.ws)
        world_sha = mf.sha256_file(self.world)
        px4_copy = os.path.join(self.cfg.px4_dir, "Tools", "simulation", "gz", "worlds", f"{self.world_name}.sdf")
        self.manifest = {
            "run_id": self.run_id,
            "run_dir": self.run_dir,
            "utc_start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "command_line": self.cfg.argv,
            "config": {k: v for k, v in self.cfg.__dict__.items() if k != "argv"},
            "rendering": self.cfg.rendering,
            "judge": mf.judge_record(),
            "judge_version": mf.judge_record()["version"],
            "aether_git": ws_git,
            "world": {"path": self.world, "sha256": world_sha, "name": self.world_name,
                      "px4_worlds_copy": px4_copy if os.path.exists(px4_copy) else None,
                      "px4_copy_identical": (mf.sha256_file(px4_copy) == world_sha) if os.path.exists(px4_copy) else None},
            "px4": mf.px4_info(self.cfg.px4_dir),
            "host": host,
            "build_mtimes": mf.build_mtimes(self.ws),
            "pilot_constants": mf.pilot_constants(self.ws),
            "spawn_poses": {ns: self.pose_strings[i] for i, ns in enumerate(self.namespaces)},
            "launch_args": {"num_drones": self.cfg.num_drones, "world": self.world, "px4_owned": "false", "rviz": "false", "radius": self.cfg.radius,
                            "spawn_angle": self.cfg.spawn_angle_deg, "swarm_penalty": self.cfg.swarm_penalty},
            "env": {k: os.environ.get(k) for k in ("ROS_DOMAIN_ID", "RMW_IMPLEMENTATION", "AMENT_PREFIX_PATH", "GZ_SIM_RESOURCE_PATH", "GZ_FUEL_CACHE_PATH", "DISPLAY", "PYTHONPATH")},
            "gz_sim_resource_path_effective": self._gz_env()["GZ_SIM_RESOURCE_PATH"],
            "preflight": pre,
            "status": "running",
        }
        if self.manifest["px4"]["status_porcelain"]:
            tracked_dirty = [l for l in self.manifest["px4"]["status_porcelain"] if not l.startswith("??")]
            self.manifest["px4"]["tracked_dirty"] = tracked_dirty
        self._write_manifest()
        if self.cfg.build:
            self.mark("S0b colcon build")
            log_path = os.path.join(self.run_dir, "colcon_build.log")
            res = subprocess.run(ros_shell(f"cd {self.ws} && colcon build", setup=ROS_SETUP_BUILD), capture_output=True, text=True, env=child_env(), timeout=3600)
            with open(log_path, "w") as fh:
                fh.write(res.stdout + res.stderr)
            if res.returncode != 0 or "packages finished" not in (res.stdout + res.stderr):
                raise InfraError(f"colcon build failed (see {log_path})")
            self.manifest["build_mtimes"] = mf.build_mtimes(self.ws)

    def s1_gz_server(self) -> None:
        self.mark("S1 gz server")
        log_path = os.path.join(self.run_dir, "gz_server.log")
        self.procs.start("gz_server", ["gz", "sim", "-s", "-r", "-v", "3", "--headless-rendering", self.world], env=self._gz_env(), log_path=log_path)

        def ready() -> bool:
            if "Error finding file" in self._read(log_path):
                raise InfraError("gz server cannot resolve a model file (GZ_SIM_RESOURCE_PATH)")
            if not self.procs.procs["gz_server"].alive():
                raise InfraError("gz server exited early")
            topics = self._gz("topic", "-l").splitlines()
            clocks = [t for t in topics if re.match(r"^/world/.*/clock$", t)]
            if f"/world/{self.world_name}/clock" not in clocks:
                return False
            if len(clocks) != 1:
                raise InfraError(f"expected exactly one /world/*/clock, saw {clocks}")
            services = self._gz("service", "-l").splitlines()
            return f"/world/{self.world_name}/create" in services

        self._wait_for("gz world clock + create service", ready, 60.0, 1.0)
        txt = self._read(log_path)
        self.manifest["gz_loaded_world_line"] = next((ln for ln in txt.splitlines() if "Loading SDF world file" in ln), None)

    def s2_agent(self) -> None:
        self.mark("S2 MicroXRCEAgent")
        log_path = os.path.join(self.run_dir, "agent.log")
        self.procs.start("agent", ["MicroXRCEAgent", "udp4", "-p", str(self.cfg.agent_port)], env=child_env(), log_path=log_path)

        def ready() -> bool:
            txt = self._read(log_path)
            problem = preflight.agent_log_problem(txt)
            if problem:
                owner = preflight.udp_port_in_use(self.cfg.agent_port)
                raise InfraError(f"MicroXRCEAgent: {problem}; UDP {self.cfg.agent_port} owner: {owner}")
            if not self.procs.procs["agent"].alive():
                raise InfraError(f"MicroXRCEAgent exited early (rc={self.procs.procs['agent'].popen.returncode}; see {log_path})")
            return "running..." in txt

        self._wait_for("agent running", ready, 10.0)

    def _hermetic_px4_rootfs(self, k: int) -> Dict:
        root = self._px4_rootfs(k)
        moved: Dict[str, Optional[str]] = {}
        for name in ("parameters.bson", "parameters_backup.bson", "param_import_fail.bson"):
            src = os.path.join(root, name)
            if os.path.exists(src):
                dst = os.path.join(self.run_dir, f"px4_{k}_rootfs_{name}.pre")
                shutil.move(src, dst)
                moved[name] = dst
            else:
                moved[name] = None
        dm = os.path.join(root, "dataman")
        dm_removed = False
        if os.path.exists(dm):
            os.remove(dm)
            dm_removed = True
        log_dir = os.path.join(root, "log")
        ulgs = glob.glob(os.path.join(log_dir, "*", "*.ulg"))
        log_bytes = sum(self._size(p) or 0 for p in ulgs)
        info = {"moved": moved, "dataman_removed": dm_removed, "log_dir": log_dir, "log_ulg_count": len(ulgs), "log_bytes": log_bytes}
        self.log(f"px4 {k} rootfs hermetic: {info}")
        return info

    def _px4_param_snapshot(self, k: int, tag: str) -> Dict[str, str]:
        rc, out = self._px4_client(k, "px4-param", "show", "-c", timeout=20.0)
        with open(os.path.join(self.run_dir, f"px4_{k}_params_{tag}.txt"), "w") as fh:
            fh.write(out + "\n")
        return preflight.parse_param_show(out) if rc == 0 else {}

    def s3_px4(self) -> None:
        for k, ns in enumerate(self.namespaces, start=1):
            self.mark(f"S3 PX4 daemon {k}")
            self.manifest.setdefault("px4_rootfs", {})[f"px4_{k}"] = self._hermetic_px4_rootfs(k)
            log_path = os.path.join(self.run_dir, f"px4_{k}.log")
            env = self._gz_env()
            env.update({
                "HEADLESS": "1",
                "PX4_UXRCE_DDS_NS": ns,
                "PX4_SYS_AUTOSTART": "4002",
                "PX4_GZ_MODEL": "x500_depth",
                "PX4_GZ_MODEL_POSE": self.pose_strings[k - 1],
                "PX4_UXRCE_DDS_PORT": str(self.cfg.agent_port),
            })
            self.procs.start(f"px4_{k}", ["./build/px4_sitl_default/bin/px4", "-d", "-i", str(k)], cwd=self.cfg.px4_dir, env=env, log_path=log_path)
            fatal = ("Service call timed out", "EntityFactory service call failed", "timed out waiting for clock message", "PX4 server already running", "starting gazebo with world", "[param] importing from")

            def ready(k=k, ns=ns, log_path=log_path) -> bool:
                txt = self._read(log_path)
                for tok in fatal:
                    if tok in txt:
                        raise InfraError(f"PX4 {k}: '{tok}' in {log_path}")
                if not self.procs.procs[f"px4_{k}"].alive():
                    raise InfraError(f"PX4 {k} exited early (see {log_path})")
                return (f"gazebo already running world: {self.world_name}" in txt
                        and f"model name: x500_depth_{k}," in txt
                        and "Ready for takeoff!" in txt
                        and f"rt/{ns}/fmu/out/vehicle_odometry data writer" in txt)

            self._wait_for(f"PX4 {k} Ready for takeoff", ready, 120.0, 1.0)
            models = self._gz("model", "--list")
            if f"x500_depth_{k}" not in models:
                self.log(f"WARN gz model --list did not show x500_depth_{k}: {models[:200]}")
            params = self._px4_param_snapshot(k, "boot")
            bad = preflight.px4_params_not_allowed(params)
            self.manifest["px4_rootfs"][f"px4_{k}"]["params_changed_at_boot"] = params
            self.manifest["px4_rootfs"][f"px4_{k}"]["params_not_allowed"] = bad
            if bad:
                raise InfraError(f"PX4 {k}: non-default parameters outside the first-boot allowlist: {bad}")
            # Before the ROS stack starts, so /odom is baro-referenced from its first message.
            self._apply_indoor_ekf(k)

    def _apply_indoor_ekf(self, k: int) -> Dict:
        params = ", ".join(f"{n}={v}" for n, v in px4_indoor_ekf.INDOOR_EKF_PARAMS)
        self.mark(f"S3b PX4 {k} indoor EKF height reference ({params} + ekf2 restart)")

        def client(tool: str, *args: str, timeout: float = px4_indoor_ekf.CLIENT_TIMEOUT_S) -> Tuple[int, str]:
            try:
                return self._px4_client(k, tool, *args, timeout=timeout)
            except subprocess.TimeoutExpired:
                self.log(f"px4 client {tool} --instance {k} {' '.join(args)} -> rc=124: timeout after {timeout:.0f} s")
                return 124, f"timeout after {timeout:.0f} s"

        slot = self.manifest.setdefault("px4_rootfs", {}).setdefault(f"px4_{k}", {})
        try:
            rec = px4_indoor_ekf.apply_indoor_ekf(client, log=self.log)
        except px4_indoor_ekf.StepError as exc:
            slot["indoor_ekf"] = exc.record
            self._write_manifest()
            raise InfraError(f"PX4 {k}: indoor EKF height reference failed ({params}): {exc}") from exc
        slot["indoor_ekf"] = rec
        self._write_manifest()
        return rec

    def s4_truth(self) -> None:
        self.mark("S4 gz truth capture")
        log_path = os.path.join(self.run_dir, "gz_truth.log")
        script = f"stdbuf -oL gz topic -e -t /world/{self.world_name}/dynamic_pose/info | python3 -m aether_harness.stamper"
        self.procs.start("gz_truth", ["bash", "-o", "pipefail", "-c", script], env=self._gz_env(), log_path=log_path)
        self._wait_for("gz truth file growing", lambda: os.path.exists(log_path) and os.path.getsize(log_path) > 1000, 10.0)

    def s5_launch(self) -> None:
        self.mark("S5 ros2 launch")
        log_path = os.path.join(self.run_dir, "launch.log")
        args = launch_args(self.cfg, self.world)
        cmd = ros_wrap(["ros2", "launch", "-n", "aether_ros_bridge", "aether_n_drones_full.launch.py", *args])
        self.procs.start("launch", cmd, cwd=self.ws, env=child_env({"PYTHONPATH": self._pythonpath()}), log_path=log_path)
        n = self.cfg.num_drones

        def ready() -> bool:
            txt = self._read(log_path)
            if "gain=[0.0,4.5]" in txt:
                raise InfraError("STALE BUILD: planner ALT BAND gain=[0.0,4.5]")
            if "px4_msgs not on PYTHONPATH" in txt:
                raise InfraError("shim: px4_msgs not on PYTHONPATH")
            if not self.procs.procs["launch"].alive():
                raise InfraError("ros2 launch exited early")
            ok = all(f"aether_pilot up (namespace={ns}," in txt and f"[px4_odom_shim_{ns}]" in txt and "px4_odom_shim up" in txt for ns in self.namespaces)
            ok = ok and txt.count("Swarm session opened") >= n and txt.count("ALT BAND") >= 2 * n and txt.count("AETHER ready.") >= n
            ok = ok and txt.count("Creating GZ->ROS Bridge") >= n + 1
            return ok

        self._wait_for("launch readiness lines", ready, 45.0, 1.0)
        txt = self._read(log_path)
        if txt.count("ALT BAND") != 2 * n:
            raise InfraError(f"ALT BAND count {txt.count('ALT BAND')} != {2*n}")
        for ns in self.namespaces:
            self._wait_for(f"{ns} odom", lambda ns=ns: self.ros.latest_odom(ns) is not None, 20.0)
            c0, _ = self.ros.clouds(ns)
            self._wait_for(f"{ns} cloud (>= 5 msgs)", lambda ns=ns, c0=c0: self.ros.clouds(ns)[0] - c0 >= 5, 30.0)
            self._wait_for(f"{ns} vehicle_status", lambda ns=ns: self.ros.latest_status(ns) is not None, 20.0)
        self._wait_for("shim stamp skew", lambda: "stamp skew:" in self._read(log_path), 15.0)
        self._wait_for("pilot DO_SET_MODE sent", lambda: "sent VehicleCommand: DO_SET_MODE" in self._read(log_path), 20.0)
        self._wait_for("first target accepted", lambda: "target accepted:" in self._read(log_path), 30.0)

    def s6_bag(self) -> None:
        self.mark("S6 rosbag")
        log_path = os.path.join(self.run_dir, "bag.log")
        topics: List[str] = []
        for ns in self.namespaces:
            topics += [f"/{ns}/odom", f"/{ns}/aether/viz/global_path", f"/{ns}/aether/viz/frontiers", f"/{ns}/aether/viz/voxel_grid",
                       f"/{ns}/fmu/out/vehicle_status", f"/{ns}/fmu/out/failsafe_flags", f"/{ns}/aether/target",
                       f"/{ns}/aether/diagnostics"]
        cmd = ros_wrap(["ros2", "bag", "record", "-o", os.path.join(self.run_dir, "bag"), *topics])
        self.procs.start("bag", cmd, cwd=self.run_dir, env=child_env(), log_path=log_path)
        self._wait_for("bag subscribed to voxel_grid", lambda: all(f"Subscribed to topic '/{ns}/aether/viz/voxel_grid'" in self._read(log_path) for ns in self.namespaces), 30.0)
        self.manifest["bag_topics"] = topics

    def _truth_latest(self, model: str) -> Optional[List[float]]:
        self._pump_truth()
        rows = self.truth_parser.samples.get(model)
        return rows[-1] if rows else None

    def _pump_truth(self) -> None:
        path = os.path.join(self.run_dir, "gz_truth.log")
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                fh.seek(self.truth_offset)
                chunk = fh.read()
                self.truth_offset = fh.tell()
        except OSError:
            return
        for ln in chunk.splitlines():
            self.truth_parser.feed(ln)
        for name, rows in self.truth_parser.samples.items():
            if len(rows) > 5000:
                del rows[:-2000]

    @staticmethod
    def _tilt_deg(row: List[float]) -> float:
        qx, qy, qz, qw = row[4], row[5], row[6], row[7]
        n2 = qx * qx + qy * qy + qz * qz + qw * qw or 1.0
        c = max(-1.0, min(1.0, 1.0 - 2.0 * (qx * qx + qy * qy) / n2))
        return math.degrees(math.acos(c))

    def _ekf_gate(self, k: int, ns: str) -> Dict:
        spawn = self.poses[k - 1]
        t0 = time.time()
        last: Dict = {}
        while True:
            od = self.ros.latest_odom(ns)
            tr = self._truth_latest(f"x500_depth_{k}")
            if od and tr:
                dz = tr[3] - od[3]
                dxy = math.hypot((tr[1] - od[1]) - spawn[0], (tr[2] - od[2]) - spawn[1])
                last = {"odom": [round(od[1], 3), round(od[2], 3), round(od[3], 3)], "truth": [round(tr[1], 3), round(tr[2], 3), round(tr[3], 3)],
                        "frame_offset": [round(tr[1] - od[1], 3), round(tr[2] - od[2], 3), round(dz, 3)], "dz": round(dz, 3), "dxy_vs_spawn": round(dxy, 3), "waited_s": round(time.time() - t0, 1)}
                if abs(dz) <= EKF_GATE_Z_M and dxy <= EKF_GATE_XY_M:
                    last["ok"] = True
                    return last
            if time.time() - t0 > EKF_GATE_POLL_S:
                last["ok"] = False
                return last
            time.sleep(0.5)

    def s7_arm(self) -> None:
        if self.cfg.prearm_settle_s > 0:
            self.mark(f"S7 pre-arm settle {self.cfg.prearm_settle_s:.0f}s")
            t_end = time.time() + self.cfg.prearm_settle_s
            while time.time() < t_end:
                if not self.procs.procs["launch"].alive():
                    raise InfraError("ros2 launch exited during the pre-arm settle")
                time.sleep(1.0)
        for k, ns in enumerate(self.namespaces, start=1):
            self.mark(f"S7 arm {ns}")
            gate = self._ekf_gate(k, ns)
            self.log(f"{ns} EKF gate (truth vs odom): {gate}")
            self.manifest.setdefault("arm", {})[ns] = {"ekf_gate": gate}
            self._write_manifest()
            if not gate.get("ok"):
                raise InfraError(f"{ns}: EKF did not converge within {EKF_GATE_POLL_S:.0f} s (|dz| <= {EKF_GATE_Z_M} m, xy-vs-spawn <= {EKF_GATE_XY_M} m): {gate}")
            self.frame_offset_at_arm[ns] = gate["frame_offset"]
            rc, out = self._px4_client(k, "px4-param", "set", "COM_ARM_WO_GPS", "1")
            if rc != 0:
                raise InfraError(f"px4-param set COM_ARM_WO_GPS failed for instance {k}: {out}")
            rc, out = self._px4_client(k, "px4-param", "compare", "COM_ARM_WO_GPS", "1")
            if rc != 0:
                raise InfraError(f"px4-param compare COM_ARM_WO_GPS 1 failed for instance {k} (rc={rc}): {out}")
            truth_mark = self._size(os.path.join(self.run_dir, "gz_truth.log"))
            rc, out = self._px4_client(k, "px4-commander", "arm")
            self.arm_t[ns] = time.time()
            if rc != 0:
                raise InfraError(f"commander arm returned rc={rc} for instance {k}: {out}")
            log_path = os.path.join(self.run_dir, f"px4_{k}.log")
            self._wait_for(f"{ns} arming_state==2", lambda ns=ns: (self.ros.latest_status(ns) or (0, 0, 0, False))[1] == 2, 10.0, 0.25)
            self._wait_for(f"{ns} 'Armed by internal command'", lambda p=log_path: "Armed by internal command" in self._read(p), 10.0, 0.25)
            self.manifest["arm"][ns].update({"t": self.arm_t[ns], "frame_offset_at_arm": self.frame_offset_at_arm.get(ns), "truth_log_bytes": truth_mark, "prearm_settle_s": self.cfg.prearm_settle_s})
            self._write_manifest()

    def s8_monitor(self) -> int:
        self.mark("S8 monitor")
        ns = self.namespaces[0]
        tracker = EndConditionTracker(cap_s=self.cfg.max_flight_s)
        tracker.mark_armed(self.arm_t[ns])
        launch_path = os.path.join(self.run_dir, "launch.log")
        truth_path = os.path.join(self.run_dir, "gz_truth.log")
        px4_paths = [os.path.join(self.run_dir, f"px4_{k}.log") for k in range(1, self.cfg.num_drones + 1)]
        offsets = {p: 0 for p in [launch_path, *px4_paths]}
        last_status_print = 0.0
        never_lifted_deadline = self.arm_t[ns] + 90.0
        released_logged = False
        truth_size = self._size(truth_path) or 0
        truth_grew_t = time.time()

        def tail(path: str) -> List[str]:
            try:
                with open(path, "r", encoding="utf-8", errors="replace") as fh:
                    fh.seek(offsets[path])
                    data = fh.read()
                    offsets[path] = fh.tell()
            except OSError:
                return []
            return data.splitlines()

        while True:
            now = time.time()
            for ln in tail(launch_path):
                tracker.observe_launch_line(ln, now)
            for p in px4_paths:
                for ln in tail(p):
                    tracker.observe_px4_line(ln)
            st = self.ros.latest_status(ns)
            if st:
                tracker.observe_status(now, st[1], st[2], st[3])
            od = self.ros.latest_odom(ns)
            if od:
                tracker.observe_odom(now, od[1], od[2], od[3])
            sz = self._size(truth_path) or 0
            if sz > truth_size:
                truth_size, truth_grew_t = sz, now
            if not self.procs.procs["gz_truth"].alive():
                raise InfraError(f"gz truth capture died in flight (rc={self.procs.procs['gz_truth'].popen.returncode}) at t_arm+{now - self.arm_t[ns]:.0f}s")
            if now - truth_grew_t > TRUTH_STALL_S:
                raise InfraError(f"gz truth capture stalled ({now - truth_grew_t:.1f} s without growth) at t_arm+{now - self.arm_t[ns]:.0f}s")
            self._pump_truth()
            rows = self.truth_parser.samples.get("x500_depth_1")
            if rows:
                r = rows[-1]
                tracker.observe_truth_z(now, r[3])
                tracker.observe_tilt(now, self._tilt_deg(r))
            if tracker.ascent_released_t and not released_logged:
                released_logged = True
                self.ascent_release_t[ns] = tracker.ascent_released_t
                self.log(f"{ns} ascent released (truth z >= 1.95) at t_arm+{tracker.ascent_released_t - self.arm_t[ns]:.1f}s nav_state={tracker.nav_state}")
            if not tracker.ascent_released_t and now > never_lifted_deadline:
                self.end_reason = ("never_lifted_off", f"no ascent release within 90 s of arm (truth z_max={tracker.max_z:.2f}, armed={tracker.armed}, nav={tracker.nav_state})")
                break
            reason = tracker.evaluate(now)
            if reason is not None:
                self.end_reason = (reason.kind, reason.detail)
                break
            if not self.procs.procs["launch"].alive():
                self.end_reason = ("launch_died", f"ros2 launch exited during flight (rc={self.procs.procs['launch'].popen.returncode})")
                break
            if now - last_status_print >= 10.0:
                last_status_print = now
                rtf = self.ros.rtf()
                tz = round(rows[-1][3], 2) if rows else None
                oz = round(od[3], 2) if od else None
                chz = self.ros.cloud_rate_hz(ns)
                self.log(f"t_arm+{now - self.arm_t[ns]:.0f}s truth_z={tz} odom_z={oz} armed={tracker.armed} nav={tracker.nav_state} done_since={tracker.done_since and round(now - tracker.done_since)} tilt_max={tracker.max_tilt:.1f} clouds={self.ros.clouds(ns)[0]} ({chz and round(chz, 1)} Hz) rtf={rtf and round(rtf, 3)}")
            time.sleep(1.0)
        self.mark("S8 end")
        self.log(f"END: {self.end_reason}")
        self.manifest["end"] = {"reason": self.end_reason[0], "detail": self.end_reason[1], "t": time.time(), "flight_s_after_arm": time.time() - self.arm_t[ns],
                                "rtf": self.ros.rtf(), "sim_time": self.ros.sim_time(), "max_tilt_seen": tracker.max_tilt, "truth_log_bytes": self._size(truth_path),
                                "cloud_hz": {n: self.ros.cloud_rate_hz(n) for n in self.namespaces}, "cloud_count": {n: self.ros.clouds(n)[0] for n in self.namespaces}}
        self._write_manifest()
        if self.end_reason[0] == "launch_died":
            raise InfraError(f"launch died in flight: {self.end_reason[1]}")
        return 0

    def _force_handler(self, signum, _frame):
        self._force_signals += 1
        self.log(f"signal {signum} during teardown (#{self._force_signals}): force-killing our process groups {sorted(self.procs.pgids)}")
        self.procs.force_kill_all()

    def s9_teardown(self) -> None:
        if self._stopping:
            return
        self._stopping = True
        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            try:
                signal.signal(s, self._force_handler)
            except (ValueError, OSError):
                pass
        self.mark("S9 teardown")
        for k in range(1, self.cfg.num_drones + 1):
            if f"px4_{k}" in self.procs.procs and self.procs.procs[f"px4_{k}"].alive():
                try:
                    self._px4_param_snapshot(k, "end")
                except Exception as exc:  # noqa: BLE001
                    self.log(f"param snapshot {k} failed: {exc!r}")
        # PX4 log marks are taken after the bag stop: before it is flight, after it is teardown.
        self.procs.stop("bag", sig=signal.SIGINT, timeout=30.0, group=False)
        bag_meta = os.path.join(self.run_dir, "bag", "metadata.yaml")
        self.log(f"bag metadata present: {os.path.exists(bag_meta)}")
        px4_marks = {f"px4_{k}": self._size(os.path.join(self.run_dir, f"px4_{k}.log")) for k in range(1, self.cfg.num_drones + 1)}
        if "end" in self.manifest:
            self.manifest["end"]["px4_log_bytes"] = px4_marks
            self.manifest["end"]["px4_log_bytes_taken_after"] = "bag stop"
            self.manifest["end"]["truth_log_bytes_at_bag_stop"] = self._size(os.path.join(self.run_dir, "gz_truth.log"))
        self.procs.stop("gz_truth", sig=signal.SIGINT, timeout=5.0, group=True)
        self.procs.stop("launch", sig=signal.SIGINT, timeout=15.0, group=False)
        for k in range(1, self.cfg.num_drones + 1):
            self.procs.stop(f"px4_{k}", sig=signal.SIGINT, timeout=10.0, group=False)
            self._copy_ulg(k)
        self.procs.stop("agent", sig=signal.SIGINT, timeout=5.0, group=True)
        self.procs.stop("gz_server", sig=signal.SIGINT, timeout=10.0, group=True)
        self.procs.stop_all()
        if self.ros is not None:
            try:
                self.ros.shutdown()
            except Exception:  # noqa: BLE001
                pass
            self.ros = None
        # No `ros2 daemon stop`: the harness starts none, so it would hit a user's daemon.
        still = self.procs.sweep()
        table = preflight.read_proc_table()
        leftovers = preflight.find_foreign(table, {os.getpid()})
        self.manifest["teardown_leftovers"] = [{"pid": p, "cmd": c} for p, c in leftovers]
        self.manifest["teardown_our_groups_alive"] = still
        self.manifest["force_signals_during_teardown"] = self._force_signals
        self.log(f"teardown leftovers (should be empty): {leftovers}; our groups alive: {still}")
        self._write_manifest()

    def _copy_ulg(self, k: int) -> None:
        txt = self._read(os.path.join(self.run_dir, f"px4_{k}.log"))
        m = re.search(r"Opened full log file: (\S+\.ulg)", txt)
        root = self._px4_rootfs(k)
        src = os.path.normpath(os.path.join(root, m.group(1))) if m else None
        if src is None or not os.path.exists(src):
            cands = sorted(glob.glob(os.path.join(root, "log", "*", "*.ulg")), key=os.path.getmtime)
            src = cands[-1] if cands else None
        if src and os.path.exists(src):
            dst = os.path.join(self.run_dir, f"px4_{k}.ulg")
            shutil.copy2(src, dst)
            entry = {"src": src, "dst": dst, "bytes": os.path.getsize(dst), "src_removed": False}
            if os.path.getsize(dst) == os.path.getsize(src):
                try:
                    os.remove(src)
                    entry["src_removed"] = True
                except OSError as exc:
                    entry["src_remove_error"] = repr(exc)
            self.manifest.setdefault("ulg", {})[f"px4_{k}"] = entry
            self.log(f"copied {src} -> {dst} (source removed: {entry['src_removed']})")

    def s10_verdict(self) -> int:
        self.mark("S10 verdict")
        ns = self.namespaces[0]
        end = self.manifest.get("end", {})
        inp = VerdictInputs(
            launch_log=os.path.join(self.run_dir, "launch.log"),
            gz_truth=os.path.join(self.run_dir, "gz_truth.log"),
            world=self.world,
            out_dir=self.run_dir,
            bag=os.path.join(self.run_dir, "bag"),
            pxh_log=os.path.join(self.run_dir, "px4_1.log"),
            ns=ns,
            model="x500_depth_1",
            end_t=end.get("t"),
            arm_t=self.arm_t.get(ns),
            expected_spawn=self.poses[0],
            pxh_log_end_offset=(end.get("px4_log_bytes") or {}).get("px4_1"),
            end_reason=end.get("reason"),
            end_detail=end.get("detail"),
            rendering=self.cfg.rendering,
            manifest=os.path.join(self.run_dir, "manifest.json"),
            cloud_count=(end.get("cloud_count") or {}).get(ns),
            spawn_angle_deg=self.cfg.spawn_angle_deg,
        )
        v = compute_verdict(inp)
        jp, mp = write_verdict(v, self.run_dir)
        self.manifest["verdict"] = {"verdict": v["verdict"], "exit_code": v["exit_code"], "criteria": v["criteria_summary"], "json": jp, "summary": mp}
        self._write_manifest()
        self.log(open(mp).read())
        if not self.cfg.keep_bag:
            bag_dir = os.path.join(self.run_dir, "bag")
            if os.path.isdir(bag_dir):
                shutil.rmtree(bag_dir, ignore_errors=True)
                self.manifest["bag_pruned"] = True
                self.log("bag/ pruned (--prune-bag); snapshot + coverage JSON kept")
        return int(v["exit_code"])

    def run(self) -> int:
        code = EXIT_INFRA
        verdict_code: Optional[int] = None

        def on_signal(signum, _frame):
            raise KeyboardInterrupt(f"signal {signum}")

        for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
            signal.signal(s, on_signal)
        try:
            self.s0_preflight()
            self.s1_gz_server()
            self.s2_agent()
            self.s3_px4()
            self.s4_truth()
            self.s5_launch()
            self.s6_bag()
            self.s7_arm()
            self.s8_monitor()
        except InfraError as exc:
            self.infra_error = str(exc)
            self.log(f"INFRA ERROR: {exc}")
        except KeyboardInterrupt as exc:
            self.infra_error = f"interrupted: {exc}"
            self.log(f"INTERRUPTED: {exc}")
        except Exception as exc:  # noqa: BLE001
            self.infra_error = f"{exc!r}"
            self.log("EXCEPTION:\n" + traceback.format_exc())
        finally:
            # BaseException: a KeyboardInterrupt in teardown must not skip the rest of cleanup.
            for attempt in range(2):
                try:
                    self._stopping = False if attempt else self._stopping
                    self.s9_teardown()
                    break
                except BaseException:  # noqa: BLE001
                    self.log("TEARDOWN EXCEPTION:\n" + traceback.format_exc())
                    self.procs.force_kill_all()
                    self._stopping = False
        try:
            if self.arm_t and not self.cfg.skip_verdict and os.path.exists(os.path.join(self.run_dir, "launch.log")):
                verdict_code = self.s10_verdict()
        except Exception:  # noqa: BLE001
            self.log("VERDICT EXCEPTION:\n" + traceback.format_exc())
            self.infra_error = self.infra_error or "verdict raised"
        if self.infra_error:
            code = EXIT_INFRA
        elif verdict_code is not None:
            code = verdict_code
        self.manifest["utc_end"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.manifest["status"] = "infra_error" if self.infra_error else "complete"
        self.manifest["infra_error"] = self.infra_error
        self.manifest["exit_code"] = code
        self._write_manifest()
        self.log(f"exit {code} ({'PASS' if code == 0 else 'FAIL' if code == 1 else 'INFRA/VOID'}); artifacts in {self.run_dir}")
        self._log_fh.close()
        return code
