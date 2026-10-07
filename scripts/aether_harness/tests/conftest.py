# SPDX-License-Identifier: Apache-2.0
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
SCRIPTS = os.path.abspath(os.path.join(HERE, "..", ".."))
for p in (SCRIPTS, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)
