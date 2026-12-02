# SPDX-License-Identifier: Apache-2.0
"""Lets offline pytest import the launch/ helpers and the sibling aether_pilot package."""
import os
import sys

_LAUNCH_DIR = os.path.join(os.path.dirname(__file__), "launch")
if _LAUNCH_DIR not in sys.path:
    sys.path.insert(0, _LAUNCH_DIR)

_PILOT_PKG_ROOT = os.path.normpath(
    os.path.join(os.path.dirname(__file__), os.pardir, "aether_pilot")
)
if _PILOT_PKG_ROOT not in sys.path:
    sys.path.insert(0, _PILOT_PKG_ROOT)
