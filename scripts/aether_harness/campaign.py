# SPDX-License-Identifier: Apache-2.0
"""Campaign aggregator (PATH_TO_BAR P3, orchestrator ruling 4): the claim is
a CAMPAIGN, machine-aggregated, never a single PASS.

    python3 -m aether_harness.campaign [--runs-dir logs_local/runs] [--head | --sha SHA]
        [--judge-version V] [--world seed_42_rooms.sdf] [--spawn-angle DEG]
        [--claim] [--json OUT.json] [--markdown OUT.md]

Lists EVERY run under logs_local/runs (manifest.json [+ verdict.json]) as
one row -- PASS / FAIL / VOID / INCOMPLETE with its reason, the world, the
spawn (pose + angle), the tree sha (+dirty), the judge version, coverage,
contacts, dz and time-to-DONE -- optionally filtered, and with --claim
evaluates ruling 4 at one HEAD:

  * >= CLAIM_MIN_CONSECUTIVE (3) CONSECUTIVE PASS attempts on the default
    variant (seed_42_rooms.sdf, spawn angle 0) -- consecutive in start-time
    order over EVERY attempt at that HEAD on that variant;
  * >= 1 PASS on the alternate-spawn variant (default world, angle != 0);
  * >= 1 PASS on the alternate world (seed_43_rooms.sdf);

ATTEMPT SEMANTICS (explicit; judge p3b):
  * PASS / FAIL / VOID are minted from a VERDICT (a flown flight the judge
    scored). A verdict FAIL and a verdict VOID (band alignment, stamp
    domain, truth capture, ...) are both ATTEMPTS: each BREAKS the
    consecutive-PASS streak and is listed with its reason -- a VOID never
    drops out of the tally (the survivorship objection).
  * INCOMPLETE (manifest never finalized: abandoned / still running, or an
    exit 0 without any verdict record) is an attempt too and breaks the
    streak: an abandoned flight could be hiding a bad one.
  * INFRA = the harness raised an infra error BEFORE the vehicle was armed
    (preflight, gz/agent/PX4 boot, launch, the pre-arm EKF gate) and no
    verdict exists: NO flight was flown, so the planner was never
    exercised. It is LISTED with its reason (nothing disappears from the
    table) but it is NOT an attempt: it neither adds to nor breaks the
    streak, and it is counted separately. An infra error AFTER arming
    (truth capture died in flight, launch died, the judge itself raised)
    is a flown flight the harness could not score cleanly = a VOID
    attempt (breaks the streak).
  * every counted attempt was flown at that sha with a CLEAN tree and
    scored by ONE judge version (the current one unless --judge-version);
    a claim under the current version also requires the run's recorded
    judge FINGERPRINT (the sha256 of verdict/ at scoring time) to equal
    the current one, so a run scored from a dirty verdict/ tree at the
    same version can never count; dirty-tree / other-judge /
    other-fingerprint runs at the sha are listed and named as excluded,
    never silently counted or dropped.

A run whose manifest says exit 0 but carries no verdict record anywhere is
INCOMPLETE, never PASS: a PASS is only ever minted from a verdict.

Exit code with --claim: 0 = claim satisfied, 1 = not. Without --claim: 0.
Pure functions (load_run / collect_runs / filter_runs / evaluate_claim /
render_markdown / status_of / longest_pass_streak) are hermetically tested
on synthetic run directories.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from .verdict import JUDGE_VERSION, judge_fingerprint

DEFAULT_WORLD = "seed_42_rooms.sdf"
ALT_WORLD = "seed_43_rooms.sdf"
DEFAULT_SPAWN_ANGLE_DEG = 0.0
CLAIM_MIN_CONSECUTIVE = 3
STATUS_ORDER = ("PASS", "FAIL", "VOID", "INCOMPLETE", "INFRA")
ATTEMPT_STATUSES = ("PASS", "FAIL", "VOID", "INCOMPLETE")


@dataclass
class RunRecord:
    run_id: str
    run_dir: str
    utc_start: Optional[str]
    sha: Optional[str]
    short: Optional[str]
    dirty: Optional[bool]
    judge_version: Optional[str]
    judge_fingerprint: Optional[str]
    world: Optional[str]
    world_sha256: Optional[str]
    spawn: Optional[str]
    spawn_angle_deg: Optional[float]
    num_drones: Optional[int]
    status: str
    exit_code: Optional[int]
    reason: str
    end_reason: Optional[str]
    max_flight_s: Optional[float]
    flight_s: Optional[float]
    time_to_done_s: Optional[float]
    coverage_pct: Optional[float]
    contacts: Optional[int]
    dz: Optional[float]
    criteria: Dict[str, str] = field(default_factory=dict)

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @property
    def angle(self) -> float:
        return float(self.spawn_angle_deg) if self.spawn_angle_deg is not None else DEFAULT_SPAWN_ANGLE_DEG


def _load_json(path: str) -> Optional[Dict]:
    try:
        with open(path) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return None


def was_armed(manifest: Dict) -> bool:
    arm = manifest.get("arm") or {}
    return any(isinstance(v, dict) and v.get("t") is not None for v in arm.values())


def status_of(manifest: Dict, verdict: Optional[Dict]) -> tuple:
    if manifest.get("status") == "running" or manifest.get("exit_code") is None and not manifest.get("infra_error") and verdict is None:
        return "INCOMPLETE", "manifest never finalized (run abandoned or still running)"
    infra = manifest.get("infra_error")
    vres = (manifest.get("verdict") or {}).get("verdict") or (verdict or {}).get("verdict")
    code = manifest.get("exit_code")
    if infra:
        if vres is None and not was_armed(manifest):
            return "INFRA", f"infra, no flight flown (never armed): {infra}"
        return "VOID", f"infra after arming (a flown flight the harness could not score cleanly): {infra}"
    if code == 0 and vres == "PASS":
        return "PASS", ""
    if vres == "FAIL":
        reasons = (verdict or {}).get("fail_reasons") or []
        return "FAIL", "; ".join(reasons[:3]) if reasons else "verdict FAIL"
    if vres == "VOID":
        reasons = (verdict or {}).get("void_reasons") or []
        return "VOID", "; ".join(reasons[:2]) if reasons else "verdict VOID"
    if code == 0:
        return "INCOMPLETE", "exit 0 but no verdict record (manifest verdict / verdict.json missing): never a PASS"
    if code == 1:
        return "FAIL", "exit 1 (no verdict.json)"
    return "VOID", f"exit {code} (no verdict)"


def load_run(run_dir: str) -> Optional[RunRecord]:
    m = _load_json(os.path.join(run_dir, "manifest.json"))
    if m is None:
        return None
    v = _load_json(os.path.join(run_dir, "verdict.json"))
    git = m.get("aether_git") or {}
    cfg = m.get("config") or {}
    world = m.get("world") or {}
    end = m.get("end") or {}
    judge = m.get("judge") or {}
    status, reason = status_of(m, v)
    ttd = ((v or {}).get("time_to_done") or {}).get("from_liftoff_s")
    cov = ((v or {}).get("coverage") or {}) or {}
    contacts = ((v or {}).get("contacts") or {}).get("contacts")
    dz = ((v or {}).get("band_alignment") or {}).get("offset_dz")
    spawn_angle = cfg.get("spawn_angle_deg")
    if spawn_angle is None:
        spawn_angle = (m.get("launch_args") or {}).get("spawn_angle")
    world_path = world.get("path") or cfg.get("world")
    return RunRecord(
        run_id=str(m.get("run_id") or os.path.basename(run_dir.rstrip("/"))),
        run_dir=run_dir,
        utc_start=m.get("utc_start"),
        sha=git.get("sha"),
        short=git.get("short") or (git.get("sha") or "")[:7] or None,
        dirty=git.get("dirty"),
        judge_version=judge.get("version") or m.get("judge_version"),
        judge_fingerprint=judge.get("fingerprint"),
        world=os.path.basename(world_path) if world_path else None,
        world_sha256=world.get("sha256"),
        spawn=(m.get("spawn_poses") or {}).get("drone_1"),
        spawn_angle_deg=float(spawn_angle) if spawn_angle is not None else None,
        num_drones=cfg.get("num_drones"),
        status=status,
        exit_code=m.get("exit_code"),
        reason=reason,
        end_reason=end.get("reason"),
        max_flight_s=cfg.get("max_flight_s"),
        flight_s=end.get("flight_s_after_arm"),
        time_to_done_s=ttd,
        coverage_pct=cov.get("pct") if isinstance(cov, dict) else None,
        contacts=contacts,
        dz=dz,
        criteria=((v or {}).get("criteria_summary") or (m.get("verdict") or {}).get("criteria") or {}),
    )


def _sort_key(r: RunRecord) -> tuple:
    try:
        mtime = os.path.getmtime(os.path.join(r.run_dir, "manifest.json"))
    except OSError:
        mtime = 0.0
    return (r.utc_start or "", mtime, r.run_id)


def collect_runs(runs_dir: str) -> List[RunRecord]:
    out: List[RunRecord] = []
    if not os.path.isdir(runs_dir):
        return out
    for name in sorted(os.listdir(runs_dir)):
        d = os.path.join(runs_dir, name)
        if os.path.isdir(d):
            r = load_run(d)
            if r is not None:
                out.append(r)
    out.sort(key=_sort_key)
    return out


def filter_runs(records: Sequence[RunRecord], sha: Optional[str] = None, judge_version: Optional[str] = None, world: Optional[str] = None,
                spawn_angle_deg: Optional[float] = None) -> List[RunRecord]:
    def keep(r: RunRecord) -> bool:
        if sha is not None and (r.sha or "")[: len(sha)] != sha:
            return False
        if judge_version is not None and r.judge_version != judge_version:
            return False
        if world is not None and r.world != os.path.basename(world):
            return False
        if spawn_angle_deg is not None and abs(r.angle - float(spawn_angle_deg)) > 1e-9:
            return False
        return True

    return [r for r in records if keep(r)]


def longest_pass_streak(statuses: Sequence[str]) -> int:
    best = cur = 0
    for s in statuses:
        if s not in ATTEMPT_STATUSES:
            continue
        cur = cur + 1 if s == "PASS" else 0
        best = max(best, cur)
    return best


@dataclass
class ClaimResult:
    sha: str
    judge_version: str
    judge_fingerprint: Optional[str]
    satisfied: bool
    reasons: List[str]
    default_streak: int
    default_attempts: List[str]
    default_statuses: List[str]
    alt_spawn_pass: int
    alt_spawn_attempts: int
    alt_world_pass: int
    alt_world_attempts: int
    counts: Dict[str, int]
    excluded: List[Dict[str, str]]

    def as_dict(self) -> Dict[str, Any]:
        return asdict(self)


def evaluate_claim(records: Sequence[RunRecord], sha: str, judge_version: str = JUDGE_VERSION, default_world: str = DEFAULT_WORLD,
                   alt_world: str = ALT_WORLD, default_spawn_angle: float = DEFAULT_SPAWN_ANGLE_DEG, min_consecutive: int = CLAIM_MIN_CONSECUTIVE,
                   fingerprint: Optional[str] = None) -> ClaimResult:
    at_sha = [r for r in records if r.sha == sha]
    eligible: List[RunRecord] = []
    excluded: List[Dict[str, str]] = []
    for r in at_sha:
        if r.dirty:
            excluded.append({"run_id": r.run_id, "why": "dirty tree at this sha (not the HEAD that is claimed)"})
        elif r.judge_version != judge_version:
            excluded.append({"run_id": r.run_id, "why": f"judge {r.judge_version} != {judge_version} (a claim never mixes judges)"})
        elif fingerprint is not None and r.judge_fingerprint != fingerprint:
            excluded.append({"run_id": r.run_id, "why": (f"judge fingerprint {(r.judge_fingerprint or 'none')[:12]} != current {fingerprint[:12]} at the same version "
                                                          f"{judge_version} (verdict/ sources differed when it was scored: a different judge, a claim never mixes judges)")})
        else:
            eligible.append(r)
    eligible.sort(key=_sort_key)
    default = [r for r in eligible if r.world == default_world and abs(r.angle - default_spawn_angle) < 1e-9]
    alt_spawn = [r for r in eligible if r.world == default_world and abs(r.angle - default_spawn_angle) >= 1e-9]
    alt_w = [r for r in eligible if r.world == alt_world]
    statuses = [r.status for r in default]
    streak = longest_pass_streak(statuses)
    asp = sum(1 for r in alt_spawn if r.status == "PASS")
    awp = sum(1 for r in alt_w if r.status == "PASS")

    def _n_attempts(rs: Sequence[RunRecord]) -> str:
        n_att = sum(1 for r in rs if r.status in ATTEMPT_STATUSES)
        n_inf = len(rs) - n_att
        return f"{n_att} attempt(s)" + (f" (+{n_inf} INFRA listed, no flight flown, not attempts)" if n_inf else "")

    reasons: List[str] = []
    if streak < min_consecutive:
        reasons.append(f"default variant ({default_world}, spawn angle {default_spawn_angle:g}): longest consecutive PASS streak {streak} < {min_consecutive} over {_n_attempts(default)} {statuses}")
    if asp < 1:
        reasons.append(f"alternate spawn variant ({default_world}, spawn angle != {default_spawn_angle:g}): {asp} PASS over {_n_attempts(alt_spawn)}")
    if awp < 1:
        reasons.append(f"alternate world variant ({alt_world}): {awp} PASS over {_n_attempts(alt_w)}")
    counts = {s: sum(1 for r in eligible if r.status == s) for s in STATUS_ORDER}
    return ClaimResult(sha=sha, judge_version=judge_version, judge_fingerprint=fingerprint, satisfied=not reasons, reasons=reasons, default_streak=streak,
                       default_attempts=[r.run_id for r in default], default_statuses=statuses, alt_spawn_pass=asp, alt_spawn_attempts=len(alt_spawn),
                       alt_world_pass=awp, alt_world_attempts=len(alt_w), counts=counts, excluded=excluded)


def _fmt(v: Any, nd: int = 2) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


def render_markdown(records: Sequence[RunRecord], claim: Optional[ClaimResult] = None, current_fingerprint: Optional[str] = None) -> str:
    lines = ["| run | start (UTC) | sha | judge | world | spawn (angle) | status | reason | end | flight s | time-to-DONE s | coverage % | contacts | dz m |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in records:
        sha = (r.short or "-") + ("*" if r.dirty else "")
        judge = r.judge_version or "pre-P3"
        if current_fingerprint and r.judge_version and r.judge_fingerprint != current_fingerprint:
            judge += "!"
        spawn = f"{r.spawn or '-'} ({_fmt(r.spawn_angle_deg, 1) if r.spawn_angle_deg is not None else '0.0'})"
        reason = (r.reason or "").replace("|", "\\|")
        lines.append(f"| {r.run_id} | {r.utc_start or '-'} | {sha} | {judge} | {r.world or '-'} | {spawn} | **{r.status}** | {reason} | {r.end_reason or '-'} | {_fmt(r.flight_s, 0)} | {_fmt(r.time_to_done_s, 1)} | {_fmt(r.coverage_pct, 2)} | {_fmt(r.contacts)} | {_fmt(r.dz, 2)} |")
    lines.append("")
    lines.append("_sha `*` = dirty tree; judge `!` = verdict/ sources differ from the current judge fingerprint (or none recorded) -- excluded from a claim under the current version; `pre-P3` = no judge_version recorded. "
                 "Status: PASS/FAIL/VOID = a scored flight (FAIL and VOID are attempts that break a PASS streak); INCOMPLETE = abandoned (an attempt); INFRA = harness error before arming, no flight flown (listed, not an attempt)._")
    if claim is not None:
        lines.append("")
        fp_txt = f" (fingerprint {claim.judge_fingerprint[:12]})" if claim.judge_fingerprint else " (fingerprint not enforced)"
        lines.append(f"## Claim (ruling 4) at {claim.sha[:7]} under judge {claim.judge_version}{fp_txt}: {'SATISFIED' if claim.satisfied else 'NOT satisfied'}")
        lines.append(f"- default variant attempts in order: {list(zip(claim.default_attempts, claim.default_statuses))}; longest consecutive PASS = {claim.default_streak} (need >= {CLAIM_MIN_CONSECUTIVE})")
        lines.append(f"- alternate spawn: {claim.alt_spawn_pass} PASS / {claim.alt_spawn_attempts} attempts; alternate world: {claim.alt_world_pass} PASS / {claim.alt_world_attempts} attempts")
        lines.append(f"- attempts at this sha counted: {claim.counts}; excluded: {claim.excluded or 'none'}")
        for r in claim.reasons:
            lines.append(f"- NOT: {r}")
    return "\n".join(lines) + "\n"


def head_sha(ws: str) -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ws, capture_output=True, text=True, check=True).stdout.strip()


def main(argv=None) -> int:
    ws = os.environ.get("AETHER_WS", os.path.expanduser("~/aether_ws"))
    ap = argparse.ArgumentParser(prog="aether_harness.campaign", description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-dir", default=os.path.join(ws, "logs_local", "runs"))
    ap.add_argument("--sha", default=None, help="only runs at this sha (prefix ok)")
    ap.add_argument("--head", action="store_true", help="--sha = the workspace's current git HEAD")
    ap.add_argument("--judge-version", default=None, help=f"only runs scored by this judge (claim default: the current {JUDGE_VERSION})")
    ap.add_argument("--world", default=None, help="only runs on this world (basename)")
    ap.add_argument("--spawn-angle", dest="spawn_angle_deg", type=float, default=None, help="only runs at this spawn angle")
    ap.add_argument("--claim", action="store_true", help="evaluate ruling 4 at --sha/--head (exit 0 satisfied / 1 not)")
    ap.add_argument("--json", default=None, help="write the table (+ claim) as JSON")
    ap.add_argument("--markdown", default=None, help="write the markdown table (+ claim)")
    args = ap.parse_args(argv)
    sha = head_sha(ws) if args.head else args.sha
    if args.claim and not sha:
        ap.error("--claim needs --sha or --head")
    records = collect_runs(args.runs_dir)
    shown = filter_runs(records, sha=sha, judge_version=args.judge_version, world=args.world, spawn_angle_deg=args.spawn_angle_deg)
    fp = judge_fingerprint()
    claim = None
    if args.claim:
        full = next((r.sha for r in records if r.sha and r.sha.startswith(sha)), sha)
        jv = args.judge_version or JUDGE_VERSION
        claim = evaluate_claim(records, full, judge_version=jv, fingerprint=fp if jv == JUDGE_VERSION else None)
    md = render_markdown(shown, claim, current_fingerprint=fp)
    print(md)
    if args.markdown:
        with open(args.markdown, "w") as fh:
            fh.write(md)
    if args.json:
        with open(args.json, "w") as fh:
            json.dump({"judge_version": JUDGE_VERSION, "judge_fingerprint": fp, "runs": [r.as_dict() for r in shown], "claim": claim.as_dict() if claim else None}, fh, indent=2, sort_keys=True)
    if claim is not None:
        return 0 if claim.satisfied else 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
