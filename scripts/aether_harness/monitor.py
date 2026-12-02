# SPDX-License-Identifier: Apache-2.0
"""Live end-of-flight tracker: crash, DONE held, grounded, settled or time cap."""
from __future__ import annotations

import math
import re
from collections import deque
from dataclasses import dataclass
from typing import Deque, Optional, Tuple

DONE_HOLD_S = 60.0
SETTLE_S = 180.0
SETTLE_DISP_M = 0.5
GROUNDED_S = 60.0
GROUNDED_Z = 0.3
TILT_CRASH_DEG = 90.0
TILT_SUSTAIN_S = 1.0
ASCENT_RELEASE_Z = 1.95
NAV_OFFBOARD = 14
ARMED = 2

_DONE_ENTRY = re.compile(r"(LOCAL|GLOBAL) \S+ DONE:")
_DONE_WAKE = re.compile(r"DONE \S+ LOCAL: woken")
_CRASH = re.compile(r"CRASH GUARD:")
_PX4_BAD = ("Failsafe activated", "Preflight Fail: Attitude failure")


@dataclass
class EndReason:
    kind: str
    detail: str


class EndConditionTracker:
    def __init__(self, cap_s: float, done_hold_s: float = DONE_HOLD_S, settle_s: float = SETTLE_S, settle_disp_m: float = SETTLE_DISP_M,
                 grounded_s: float = GROUNDED_S, grounded_z: float = GROUNDED_Z, tilt_crash_deg: float = TILT_CRASH_DEG, tilt_sustain_s: float = TILT_SUSTAIN_S) -> None:
        self.cap_s = cap_s
        self.done_hold_s = done_hold_s
        self.settle_s = settle_s
        self.settle_disp_m = settle_disp_m
        self.grounded_s = grounded_s
        self.grounded_z = grounded_z
        self.tilt_crash_deg = tilt_crash_deg
        self.tilt_sustain_s = tilt_sustain_s
        self.arm_t: Optional[float] = None
        self.ascent_released_t: Optional[float] = None
        self.done_since: Optional[float] = None
        self.done_entries = 0
        self.done_wakes = 0
        self.crash: Optional[str] = None
        self.armed = False
        self.nav_state = -1
        self.failsafe = False
        self.grounded_since: Optional[float] = None
        self.tilt_high_since: Optional[float] = None
        self.max_tilt = 0.0
        self.last_z: Optional[float] = None
        self.window: Deque[Tuple[float, float, float, float]] = deque()
        self.max_z = -math.inf

    def mark_armed(self, t: float) -> None:
        self.arm_t = t

    def observe_launch_line(self, line: str, now: float) -> None:
        if _DONE_ENTRY.search(line):
            self.done_entries += 1
            self.done_since = now
        elif _DONE_WAKE.search(line):
            self.done_wakes += 1
            self.done_since = None
        elif _CRASH.search(line) and self.crash is None:
            self.crash = "CRASH GUARD: " + line.strip()[-160:]

    def observe_px4_line(self, line: str) -> None:
        for tok in _PX4_BAD:
            if tok in line and self.crash is None:
                self.crash = tok

    def observe_status(self, now: float, arming_state: int, nav_state: int, failsafe: bool) -> None:
        self.armed = arming_state == ARMED
        self.nav_state = nav_state
        self.failsafe = failsafe
        if failsafe and self.crash is None:
            self.crash = "vehicle_status.failsafe == true"

    def observe_odom(self, now: float, x: float, y: float, z: float) -> None:
        """Feeds only the settle window; EKF z is offset, so altitude rules use truth z."""
        self.window.append((now, x, y, z))
        while self.window and now - self.window[0][0] > self.settle_s + 1.0:
            self.window.popleft()

    def observe_truth_z(self, now: float, z: float) -> None:
        self.last_z = z
        self.max_z = max(self.max_z, z)
        if self.ascent_released_t is None and z >= ASCENT_RELEASE_Z:
            self.ascent_released_t = now
        if self.ascent_released_t is not None and self.armed and self.nav_state == NAV_OFFBOARD and z < self.grounded_z:
            if self.grounded_since is None:
                self.grounded_since = now
        else:
            self.grounded_since = None

    def observe_tilt(self, now: float, tilt_deg: float) -> None:
        self.max_tilt = max(self.max_tilt, tilt_deg)
        if tilt_deg >= self.tilt_crash_deg:
            if self.tilt_high_since is None:
                self.tilt_high_since = now
            elif now - self.tilt_high_since >= self.tilt_sustain_s and self.crash is None:
                self.crash = f"truth tilt >= {self.tilt_crash_deg:.0f} deg sustained {now - self.tilt_high_since:.1f} s"
        else:
            self.tilt_high_since = None

    def settled(self, now: float) -> bool:
        if self.done_since is not None or self.ascent_released_t is None or not self.window:
            return False
        t_first, x0, y0, z0 = self.window[0]
        if now - t_first < self.settle_s:
            return False
        disp = max(math.sqrt((x - x0) ** 2 + (y - y0) ** 2 + (z - z0) ** 2) for (_, x, y, z) in self.window)
        return disp < self.settle_disp_m

    def evaluate(self, now: float) -> Optional[EndReason]:
        if self.crash is not None:
            return EndReason("crash", self.crash)
        if self.done_since is not None and now - self.done_since >= self.done_hold_s:
            return EndReason("done_held", f"DONE held {now - self.done_since:.0f} s (entries={self.done_entries}, wakes={self.done_wakes})")
        if self.grounded_since is not None and now - self.grounded_since > self.grounded_s:
            return EndReason("grounded", f"armed+OFFBOARD below {self.grounded_z} m for {now - self.grounded_since:.0f} s after ascent release")
        if self.settled(now):
            return EndReason("settled", f"net displacement < {self.settle_disp_m} m over {self.settle_s:.0f} s while not DONE")
        if self.arm_t is not None and now - self.arm_t >= self.cap_s:
            return EndReason("cap", f"max flight {self.cap_s:.0f} s after arm reached")
        return None
