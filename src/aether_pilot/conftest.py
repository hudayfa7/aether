# SPDX-License-Identifier: Apache-2.0
"""Puts this package on sys.path so tests run without colcon build or pip install."""
import os
import sys

_PACKAGE_ROOT = os.path.dirname(__file__)
if _PACKAGE_ROOT not in sys.path:
    sys.path.insert(0, _PACKAGE_ROOT)
