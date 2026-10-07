#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# One-command headless acceptance run (modelled on an earlier project's
# scripts/sim_*_headless.sh):
#
#   scripts/sim_headless.sh [--detach] [--world PATH] [--num-drones N] [--max-flight-s 1200]
#                           [--run-id ID] [--no-build] [--radius R] [--spawn-angle DEG]
#                           [--swarm-penalty X] [--prearm-settle-s 30] [--prune-bag]
#                           [--skip-verdict] [--px4-dir DIR] [--free-space-floor-gb 20]
# (the bag is kept by default; --prune-bag deletes it after the verdict;
#  --spawn-angle rotates the spawn ring = the P3 initial-condition variant;
#  --world worlds/demo/seed_43_rooms.sdf = the second generated world;
#  the campaign table: python3 -m aether_harness.campaign --head --claim)
#
# Every run writes logs_local/runs/<run-id>/{manifest.json, verdict.json,
# summary.md, launch.log, px4_K.log, gz_server.log, agent.log, gz_truth.log,
# bag/, px4_K.ulg, coverage_*.json, snapshot_*.txt, pids/}.
#
# Exit code: 0 = verdict PASS, 1 = verdict FAIL, 2 = harness/infra error or
# VOID read (never conflated with a flight FAIL).
#
# --detach: run unattended under setsid+nohup (survives a terminal/ssh drop;
# the harness also handles SIGHUP/second-SIGINT itself, but a detached run
# never receives them). Stdout goes to logs_local/runs/<stamp>.stdout and the
# PID is printed; `tail -f` that file. Exit code is in manifest.json.
#
# Source order is load-bearing (px4_msgs 20-field = PX4 v1.14.3 lives in
# ~/px4_ros_com_ws; another workspace has a WRONG newer px4_msgs).
# (no `set -u`: ROS setup.bash references unset AMENT_TRACE_SETUP_FILES)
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
