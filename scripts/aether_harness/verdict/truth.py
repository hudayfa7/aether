# SPDX-License-Identifier: Apache-2.0
"""Parse gz `dynamic_pose/info` captures into per-model pose tracks."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

import numpy as np

VEL_HALF_WINDOW_S = 0.05
ACC_HALF_WINDOW_S = 0.1
SIM_T_COVERAGE_MIN = 0.99
WALL_DT_FLOOR_FRACTION = 0.9


@dataclass
class Track:
    name: str
    t: np.ndarray  # wall-clock epoch seconds
    xyz: np.ndarray
    quat: np.ndarray
    sim_t: Optional[np.ndarray] = None  # gz header.stamp (sim seconds), NaN where absent

    def __len__(self) -> int:
        return int(self.t.shape[0])

    @property
    def x(self) -> np.ndarray:
        return self.xyz[:, 0]

    @property
    def y(self) -> np.ndarray:
        return self.xyz[:, 1]

    @property
    def z(self) -> np.ndarray:
        return self.xyz[:, 2]

    def tilt_deg(self) -> np.ndarray:
        q = self.quat
        n2 = np.sum(q * q, axis=1)
        n2 = np.where(n2 > 0, n2, 1.0)
        c = 1.0 - 2.0 * (q[:, 0] ** 2 + q[:, 1] ** 2) / n2
        return np.degrees(np.arccos(np.clip(c, -1.0, 1.0)))

    def rate_hz(self) -> float:
        if len(self) < 2:
            return 0.0
        return float((len(self) - 1) / max(self.t[-1] - self.t[0], 1e-9))

    def has_sim_time(self) -> bool:
        if self.sim_t is None or len(self) == 0:
            return False
        return bool(np.mean(np.isfinite(self.sim_t)) >= SIM_T_COVERAGE_MIN)

    def derivative_basis(self) -> str:
        return "sim" if self.has_sim_time() else "wall"

    def deriv_t(self) -> np.ndarray:
        if not self.has_sim_time():
            return self.t
        st = np.asarray(self.sim_t, dtype=float)
        bad = ~np.isfinite(st)
        if bad.any():
            st = st.copy()
            idx = np.arange(len(st))
            st[bad] = np.interp(idx[bad], idx[~bad], st[~bad])
        return np.maximum.accumulate(st)

    def _window(self, tb: np.ndarray, half_window_s: float):
        n = len(self)
        dt_med = float(np.median(np.diff(tb))) if n > 1 else 0.02
        dt_med = max(dt_med, 1e-6)
        k = max(1, int(round(half_window_s / dt_med)))
        i = np.arange(n)
        lo = np.clip(i - k, 0, n - 1)
        hi = np.clip(i + k, 0, n - 1)
        dt = tb[hi] - tb[lo]
        # Floor dt so a burst of wall stamps cannot inflate a derivative; a no-op with sim time.
        floor = WALL_DT_FLOOR_FRACTION * (hi - lo) * dt_med
        dt = np.maximum(dt, np.maximum(floor, 1e-9))
        return lo, hi, dt

    def velocity(self, half_window_s: float = VEL_HALF_WINDOW_S) -> np.ndarray:
        n = len(self)
        if n < 3:
            return np.zeros((n, 3))
        lo, hi, dt = self._window(self.deriv_t(), half_window_s)
        return (self.xyz[hi] - self.xyz[lo]) / dt[:, None]

    def speed(self, half_window_s: float = VEL_HALF_WINDOW_S) -> np.ndarray:
        return np.linalg.norm(self.velocity(half_window_s), axis=1)

    def accel_mag(self, half_window_s: float = ACC_HALF_WINDOW_S) -> np.ndarray:
        n = len(self)
        if n < 3:
            return np.zeros(n)
        v = self.velocity()
        lo, hi, dt = self._window(self.deriv_t(), half_window_s)
        return np.linalg.norm(v[hi] - v[lo], axis=1) / dt

    def gap_stats(self, t_from: Optional[float] = None, t_to: Optional[float] = None) -> Dict[str, Optional[float]]:
        n = len(self)
        if n < 2:
            return {"max_gap_s": None, "t_at": None, "basis": self.derivative_basis(), "n": n}
        m = np.ones(n, dtype=bool)
        if t_from is not None:
            m &= self.t >= t_from
        if t_to is not None:
            m &= self.t <= t_to
        idx = np.nonzero(m)[0]
        if idx.size < 2:
            return {"max_gap_s": None, "t_at": None, "basis": self.derivative_basis(), "n": int(idx.size)}
        tb = self.deriv_t()[idx]
        d = np.diff(tb)
        j = int(np.argmax(d))
        return {"max_gap_s": float(d[j]), "t_at": float(self.t[idx[j]]), "basis": self.derivative_basis(), "n": int(idx.size)}

    def slice_time(self, t0: float, t1: float) -> "Track":
        m = (self.t >= t0) & (self.t <= t1)
        return Track(self.name, self.t[m], self.xyz[m], self.quat[m], None if self.sim_t is None else self.sim_t[m])


class TruthParser:
    def __init__(self) -> None:
        self._name: Optional[str] = None
        self._t: Optional[float] = None
        self._section: Optional[str] = None
        self._pos: Dict[str, float] = {}
        self._ori: Dict[str, float] = {}
        self._have_pos = False
        self._have_ori = False
        self._hdr_section: Optional[str] = None
        self._hdr_sec: Optional[int] = None
        self._hdr_nsec: Optional[int] = None
        self._sim_t: Optional[float] = None
        self.samples: Dict[str, List[List[float]]] = {}
        self.n_lines = 0

    def feed(self, line: str) -> None:
        self.n_lines += 1
        epoch, sep, content = line.partition("|")
        if not sep:
            return
        s = content.strip()
        if s.startswith("header {"):
            self._flush()
            self._hdr_section = "header"
            self._hdr_sec = self._hdr_nsec = None
            return
        if self._hdr_section is not None:
            if s.startswith("stamp {"):
                self._hdr_section = "stamp"
            elif s.startswith("sec:"):
                try:
                    self._hdr_sec = int(s[4:].strip())
                except ValueError:
                    pass
            elif s.startswith("nsec:"):
                try:
                    self._hdr_nsec = int(s[5:].strip())
                except ValueError:
                    pass
            elif s == "}":
                if self._hdr_section == "stamp":
                    self._hdr_section = "header"
                else:
                    self._hdr_section = None
                    self._sim_t = (self._hdr_sec or 0) + (self._hdr_nsec or 0) * 1e-9 if (self._hdr_sec is not None or self._hdr_nsec is not None) else None
            return
        if s.startswith("name:"):
            self._flush()
            self._name = s[5:].strip().strip('"')
            try:
                self._t = float(epoch)
            except ValueError:
                self._t = None
            self._pos, self._ori, self._section = {}, {}, None
            self._have_pos = self._have_ori = False
            return
        if self._name is None:
            return
        if s.startswith("position {"):
            self._section = "pos"
            self._pos = {}
        elif s.startswith("orientation {"):
            self._section = "ori"
            self._ori = {}
        elif s == "}":
            if self._section == "pos":
                self._have_pos = True
            elif self._section == "ori":
                self._have_ori = True
            self._section = None
            if self._have_pos and self._have_ori:
                self._flush()
        elif s.startswith("--"):
            self._flush()
            self._sim_t = None
        elif self._section is not None and len(s) > 2 and s[1] == ":" and s[0] in "xyzw":
            try:
                val = float(s[2:].strip())
            except ValueError:
                return
            (self._pos if self._section == "pos" else self._ori)[s[0]] = val

    def _flush(self) -> None:
        if self._name is not None and self._t is not None and self._have_pos and self._have_ori:
            p, o = self._pos, self._ori
            self.samples.setdefault(self._name, []).append(
                [
                    self._t,
                    p.get("x", 0.0),
                    p.get("y", 0.0),
                    p.get("z", 0.0),
                    o.get("x", 0.0),
                    o.get("y", 0.0),
                    o.get("z", 0.0),
                    o.get("w", 0.0),
                    self._sim_t if self._sim_t is not None else math.nan,
                ]
            )
        self._name, self._t = None, None
        self._pos, self._ori, self._section = {}, {}, None
        self._have_pos = self._have_ori = False

    def finish(self) -> Dict[str, Track]:
        self._flush()
        return {name: _to_track(name, rows) for name, rows in self.samples.items()}


def _to_track(name: str, rows: List[List[float]]) -> Track:
    a = np.asarray(rows, dtype=float)
    if a.size == 0:
        return Track(name, np.zeros(0), np.zeros((0, 3)), np.zeros((0, 4)), None)
    order = np.argsort(a[:, 0], kind="stable")
    a = a[order]
    sim = a[:, 8] if a.shape[1] > 8 else None
    if sim is not None and not np.isfinite(sim).any():
        sim = None
    return Track(name, a[:, 0], a[:, 1:4], a[:, 4:8], sim)


def parse_truth_lines(lines: Iterable[str]) -> Dict[str, Track]:
    p = TruthParser()
    for ln in lines:
        p.feed(ln.rstrip("\n"))
    return p.finish()


def parse_truth_file(path: str) -> Dict[str, Track]:
    with open(path, "r", encoding="utf-8", errors="replace") as fh:
        return parse_truth_lines(fh)


def make_track(name: str, t, xyz, quat=None, sim_t=None) -> Track:
    t = np.asarray(t, dtype=float)
    xyz = np.asarray(xyz, dtype=float).reshape(-1, 3)
    if quat is None:
        quat = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(t), 1))
    quat = np.asarray(quat, dtype=float).reshape(-1, 4)
    sim = None if sim_t is None else np.asarray(sim_t, dtype=float)
    return Track(name, t, xyz, quat, sim)


def quat_for_tilt(tilt_deg: float) -> List[float]:
    h = math.radians(tilt_deg) / 2.0
    return [math.sin(h), 0.0, 0.0, math.cos(h)]
