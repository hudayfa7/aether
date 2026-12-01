# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import hashlib
import os

JUDGE_VERSION = "p3d-2026-11-30"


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
