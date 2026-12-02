# SPDX-License-Identifier: Apache-2.0
"""Verdict computations for the flight acceptance bar."""
from __future__ import annotations

import hashlib
import os

# Bump on any edit under verdict/; a test pins it together with judge_fingerprint().
JUDGE_VERSION = "p3e-2026-12-02"


def judge_fingerprint() -> str:
    here = os.path.dirname(os.path.abspath(__file__))
    h = hashlib.sha256()
    for name in sorted(n for n in os.listdir(here) if n.endswith(".py")):
        h.update(name.encode() + b"\0")
        with open(os.path.join(here, name), "rb") as fh:
            h.update(fh.read())
        h.update(b"\0")
    return h.hexdigest()


def judge_record() -> dict:
    return {"version": JUDGE_VERSION, "fingerprint": judge_fingerprint()}
