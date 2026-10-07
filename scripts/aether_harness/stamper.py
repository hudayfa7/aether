# SPDX-License-Identifier: Apache-2.0
import sys
import time


def main() -> int:
    out = sys.stdout
    inp = sys.stdin
    n = 0
    for line in inp:
        out.write("%.6f|%s" % (time.time(), line))
        n += 1
        if n % 20 == 0:
            out.flush()
    out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
