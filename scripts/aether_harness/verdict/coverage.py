# SPDX-License-Identifier: Apache-2.0
"""Coverage criterion: run coverage_eval and decide pass, fail or void."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

COVERAGE_THRESHOLD_PCT = 90.0
SANITY_MAX_FRACTION = 0.03
SMALL_SNAPSHOT_BINS_WARN = 100_000
EXPECTED_DENOMINATOR = {(42, "rooms"): 410185, (43, "rooms"): 280721}
EXPECTED_SEED_CELL = [0, 0, 10]
EXPECTED_BAND = (1.0, 3.5)
EXPECTED_MARGIN = 0.0
EXPECTED_RESOLUTION = 0.2


def passes_threshold(covered: int, denominator: int, threshold_pct: float = COVERAGE_THRESHOLD_PCT) -> bool:
    """Integer comparison, since the tool's 2-dp pct string can round a fail up to 90.00."""
    if denominator <= 0:
        return False
    if float(threshold_pct).is_integer():
        return covered * 100 >= int(threshold_pct) * denominator
    return covered * 100.0 >= threshold_pct * denominator


@dataclass
class CoverageRead:
    pct: Optional[float]
    covered: Optional[int]
    denominator: Optional[int]
    secondary_pct: Optional[float]
    observed_cells: Optional[int]
    observed_free_in_solid: Optional[int]
    sanity_fraction: Optional[float]
    covered_but_occupied: Optional[int]
    seed_cell: Optional[List[int]]
    band_source: Optional[str]
    offset: Optional[Tuple[float, float, float]]
    snapshot_cells: Optional[int]
    snapshot_messages: Optional[int]
    void_reasons: List[str]
    passed: Optional[bool]
    json_path: Optional[str]
    snapshot_path: Optional[str]
    error: Optional[str] = None
    warn_reasons: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict:
        return asdict(self)


def _ws_root() -> str:
    return os.environ.get("AETHER_WS", os.path.expanduser("~/aether_ws"))


def coverage_eval_cmd() -> List[str]:
    ws = _ws_root()
    exe = os.path.join(ws, "install", "aether_scenario_gen", "lib", "aether_scenario_gen", "coverage_eval")
    if os.path.exists(exe):
        return [exe]
    return [sys.executable, "-c", "from aether_scenario_gen.coverage_eval.cli import main; import sys; sys.exit(main(sys.argv[1:]))"]


def _env_with_src() -> Dict[str, str]:
    env = dict(os.environ)
    ws = _ws_root()
    extra = os.pathsep.join([os.path.join(ws, "src", "aether_scenario_gen"), os.path.join(ws, "src", "aether_pilot")])
    env["PYTHONPATH"] = extra + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    return env


def run_bag2snapshot(bag_dir: str, snapshot_path: str, topic: str, log_path: Optional[str] = None) -> Tuple[int, int, str]:
    cmd = coverage_eval_cmd() + ["bag2snapshot", "--bag", bag_dir, "--topic", topic, "--output", snapshot_path]
    res = subprocess.run(cmd, capture_output=True, text=True, env=_env_with_src())
    out = res.stdout + res.stderr
    if log_path:
        with open(log_path, "w") as fh:
            fh.write(" ".join(cmd) + "\n" + out)
    if res.returncode != 0:
        raise RuntimeError(f"bag2snapshot failed rc={res.returncode}: {out[-800:]}")
    cells = msgs = 0
    for ln in res.stdout.splitlines():
        if ln.startswith("wrote "):
            import re
            m = re.search(r"\((\d+) cells from (\d+) messages\)", ln)
            if m:
                cells, msgs = int(m.group(1)), int(m.group(2))
    return cells, msgs, out


def run_evaluate(snapshots: Sequence[str], offset: Tuple[float, float, float], json_path: str, seed: int = 42, layout: str = "rooms", log_path: Optional[str] = None, extra_args: Sequence[str] = ()) -> Dict:
    cmd = coverage_eval_cmd() + ["evaluate", "--seed", str(seed), "--layout", layout]
    for s in snapshots:
        cmd += ["--snapshot", s]
    cmd += [f"--frame-offset={offset[0]},{offset[1]},{offset[2]}", "--json", json_path] + list(extra_args)
    res = subprocess.run(cmd, capture_output=True, text=True, env=_env_with_src())
    out = res.stdout + res.stderr
    if log_path:
        with open(log_path, "w") as fh:
            fh.write(" ".join(cmd) + "\n" + out)
    if res.returncode != 0:
        raise RuntimeError(f"coverage evaluate failed rc={res.returncode}: {out[-800:]}")
    with open(json_path) as fh:
        return json.load(fh)


def read_from_json(report: Dict, seed: int = 42, layout: str = "rooms", snapshot_cells: Optional[int] = None, snapshot_messages: Optional[int] = None, json_path: Optional[str] = None, snapshot_path: Optional[str] = None) -> CoverageRead:
    agg = report["aggregate"]
    diag = report["diagnostics"]
    sec = report["secondary_observed_free_only"]
    band = report["band"]
    obs = diag["observed_cell_count"]
    fis = diag["observed_free_in_solid"]
    frac = (fis / obs) if obs else None
    void: List[str] = []
    exp = EXPECTED_DENOMINATOR.get((seed, layout))
    if exp is not None and agg["denominator"] != exp:
        void.append(f"coverage denominator {agg['denominator']} != {exp} (wrong world params)")
    if list(report.get("seed_cell", [])) != EXPECTED_SEED_CELL and exp is not None:
        void.append(f"seed cell {report.get('seed_cell')} != {EXPECTED_SEED_CELL}")
    if band.get("band_source") == "override":
        void.append("band_source is override")
    if exp is not None:
        bmin, bmax = band.get("band_min"), band.get("band_max")
        if bmin is None or bmax is None or abs(float(bmin) - EXPECTED_BAND[0]) > 1e-6 or abs(float(bmax) - EXPECTED_BAND[1]) > 1e-6:
            void.append(f"coverage band [{bmin},{bmax}] != {list(EXPECTED_BAND)}")
        if abs(float(band.get("margin", 0.0) or 0.0) - EXPECTED_MARGIN) > 1e-6:
            void.append(f"coverage margin {band.get('margin')} != {EXPECTED_MARGIN}")
        res = report.get("resolution")
        if res is not None and abs(float(res) - EXPECTED_RESOLUTION) > 1e-9:
            void.append(f"coverage resolution {res} != {EXPECTED_RESOLUTION}")
    if frac is not None and frac > SANITY_MAX_FRACTION:
        void.append(f"frame-sanity {100*frac:.1f}% observed-FREE-in-solid > {100*SANITY_MAX_FRACTION:.0f}%")
    warn: List[str] = []
    if snapshot_messages is not None and snapshot_messages <= 0:
        void.append("bag2snapshot read no voxel-grid frames (empty or wrong-topic bag)")
    if int(obs) <= 0:
        void.append("snapshot union has zero observed bins (empty or malformed snapshot)")
    elif int(obs) < SMALL_SNAPSHOT_BINS_WARN:
        warn.append(f"snapshot union has only {int(obs)} observed bins (< {SMALL_SNAPSHOT_BINS_WARN}): a short or confined flight, scored as flown (never a VOID)")
    covered_i = int(agg["covered"])
    denom_i = int(agg["denominator"])
    pct = (100.0 * covered_i / denom_i) if denom_i else float(agg["pct"])
    return CoverageRead(
        pct=pct,
        covered=covered_i,
        denominator=denom_i,
        secondary_pct=float(sec["pct"]),
        observed_cells=int(obs),
        observed_free_in_solid=int(fis),
        sanity_fraction=frac,
        covered_but_occupied=int(diag["covered_but_observed_occupied"]),
        seed_cell=list(report.get("seed_cell", [])),
        band_source=band.get("band_source"),
        offset=tuple(report.get("offset", (0, 0, 0))),
        snapshot_cells=snapshot_cells,
        snapshot_messages=snapshot_messages,
        void_reasons=void,
        passed=passes_threshold(covered_i, denom_i) if not void else None,
        json_path=json_path,
        snapshot_path=snapshot_path,
        warn_reasons=warn,
    )


def compute_coverage(bag_dir: str, out_dir: str, offset: Tuple[float, float, float], ns: str = "drone_1", seed: int = 42, layout: str = "rooms", snapshot_path: Optional[str] = None) -> CoverageRead:
    os.makedirs(out_dir, exist_ok=True)
    topic = f"/{ns}/aether/viz/voxel_grid"
    snap = snapshot_path or os.path.join(out_dir, f"snapshot_{ns}.txt")
    cells = msgs = None
    try:
        if not (snapshot_path and os.path.exists(snapshot_path)):
            cells, msgs, _ = run_bag2snapshot(bag_dir, snap, topic, os.path.join(out_dir, "bag2snapshot.log"))
        else:
            with open(snap) as fh:
                cells = sum(1 for ln in fh if ln.strip() and not ln.startswith("#"))
        jp = os.path.join(out_dir, f"coverage_{ns}.json")
        rep = run_evaluate([snap], offset, jp, seed=seed, layout=layout, log_path=os.path.join(out_dir, "coverage_evaluate.log"))
        return read_from_json(rep, seed, layout, cells, msgs, jp, snap)
    except Exception as exc:  # noqa: BLE001 - reported, never raised past the verdict
        return CoverageRead(None, None, None, None, None, None, None, None, None, None, offset, cells, msgs, [f"coverage tool error: {exc}"], None, None, snap, error=str(exc))
