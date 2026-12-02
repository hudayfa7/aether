#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# One headless flight, scored by the judge:
#
#   scripts/sim_headless.sh [--detach] [--world PATH] [--num-drones N] [--max-flight-s 1200]
#                           [--run-id ID] [--no-build] [--radius R] [--spawn-angle DEG]
#                           [--swarm-penalty X] [--prearm-settle-s 30] [--prune-bag]
#                           [--skip-verdict] [--px4-dir DIR] [--free-space-floor-gb 20]
#
# --world defaults to worlds/demo/seed_42_rooms.sdf; seed_43_rooms.sdf is the second map.
# --spawn-angle rotates the spawn ring, degrees. --prune-bag deletes the recording after the verdict.
# --detach runs it under setsid+nohup; stdout goes to logs_local/runs/<stamp>.stdout and the
#   exit code to the run's manifest.json.
# Results go to logs_local/runs/<run-id>/. Exit code: 0 PASS, 1 FAIL, 2 infra error or VOID.
#
# px4_msgs must be the PX4 v1.14.3 build in ~/px4_ros_com_ws; the harness refuses a newer one.
# No `set -u`: ROS setup.bash reads unset variables.
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export AETHER_WS="$WS"
# shellcheck disable=SC1091
source /opt/ros/humble/setup.bash
# shellcheck disable=SC1091
source "$HOME/px4_ros_com_ws/install/setup.bash"
# shellcheck disable=SC1091
source "$WS/install/setup.bash"
export PYTHONPATH="$WS/scripts${PYTHONPATH:+:$PYTHONPATH}"
unset DISPLAY WAYLAND_DISPLAY
if [ "${1:-}" = "--detach" ]; then
  shift
  mkdir -p "$WS/logs_local/runs"
  OUT="$WS/logs_local/runs/$(date +%Y%m%dT%H%M%S).stdout"
  setsid nohup python3 -m aether_harness "$@" > "$OUT" 2>&1 < /dev/null &
  echo "detached pid $! ; stdout -> $OUT"
  exit 0
fi
exec python3 -m aether_harness "$@"
