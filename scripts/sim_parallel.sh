#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Launch K containerized headless acceptance runs CONCURRENTLY, each in its
# own network-isolated container (C13), wait for all, print a verdict table.
#
#   scripts/sim_parallel.sh K [harness args...]
#     e.g. scripts/sim_parallel.sh 3 --max-flight-s 120 --prune-bag
#
#   AETHER_IMAGE      image to run (default aether:dev; build it first:
#                     docker compose -f docker/docker-compose.yaml build)
#   AETHER_NET_MODE   none (default: loopback only — no DDS/Zenoh/gz-transport
#                     reach between containers or to the host) | internal
#                     (one --internal user-defined bridge per run: a real
#                     interface with multicast, still unreachable from the
#                     host stack and from sibling runs)
#   AETHER_RUN_PREFIX run-id prefix (default par_<stamp>); run i is
#                     <prefix>_<i>, artifacts in logs_local/runs/<prefix>_<i>/
#
# Every run gets a distinct --run-id, a distinct container name and (in
# internal mode) a distinct network. Results: one row per run from its
# manifest.json / verdict.json, plus the isolation evidence the harness
# itself records (its preflight refuses to start if it can see a foreign
# gz world or a /clock publisher — a leak between containers ends as exit 2
# "INFRA", never as a silently shared sim). Exit code: 0 if every run
# produced a verdict (PASS or FAIL), 2 if any run hit an infra error / VOID.
set -uo pipefail
WS="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
K="${1:?usage: sim_parallel.sh K [harness args...]}"
shift
IMAGE="${AETHER_IMAGE:-aether:dev}"
NET_MODE="${AETHER_NET_MODE:-none}"
PREFIX="${AETHER_RUN_PREFIX:-par_$(date +%Y%m%dT%H%M%S)}"
RUNS="$WS/logs_local/runs"
mkdir -p "$RUNS"

declare -a IDS NAMES CIDS NETS
cleanup() {
  for n in "${NETS[@]:-}"; do
    if [ -n "$n" ]; then docker network rm "$n" >/dev/null 2>&1 || true; fi
  done
}
trap cleanup EXIT

echo "launching $K runs (image $IMAGE, net $NET_MODE, prefix $PREFIX, args: $*)"
for i in $(seq 1 "$K"); do
  ID="${PREFIX}_${i}"
  NAME="aether_${ID}"
  NETARGS=(--network none)
  if [ "$NET_MODE" = "internal" ]; then
    NET="net_${ID}"
    docker network create --internal "$NET" >/dev/null || { echo "network create failed for $NET" >&2; exit 2; }
    NETS+=("$NET")
    NETARGS=(--network "$NET")
  fi
  # --init: tini reaps the orphans ros2 launch / px4 -d leave (the harness
  # would otherwise be PID 1 and they would linger as zombies).
  CID=$(docker run -d --init --name "$NAME" "${NETARGS[@]}" \
        --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
        -e AETHER_WS=/home/aether/aether_ws --shm-size=2g \
        -v "$RUNS:/home/aether/aether_ws/logs_local/runs" \
        "$IMAGE" scripts/sim_headless.sh --no-build --run-id "$ID" "$@") || { echo "docker run failed for $ID" >&2; exit 2; }
  IDS+=("$ID"); NAMES+=("$NAME"); CIDS+=("$CID")
  echo "  started $ID container ${CID:0:12} (${NETARGS[*]})"
done

WORST=0
for idx in "${!CIDS[@]}"; do
  CID="${CIDS[$idx]}"; ID="${IDS[$idx]}"; NAME="${NAMES[$idx]}"
  RC=$(docker wait "$CID")
  docker logs "$CID" > "$RUNS/${ID}.docker.log" 2>&1
  docker rm "$CID" >/dev/null 2>&1 || true
  echo "  finished $ID rc=$RC"
  if [ "$RC" != "0" ] && [ "$RC" != "1" ]; then WORST=2; fi
done

echo
echo "| run_id | exit | verdict | end reason | flight s | rtf | cloud Hz | gz world | infra_error |"
echo "|---|---|---|---|---|---|---|---|---|"
for ID in "${IDS[@]}"; do
  M="$RUNS/$ID/manifest.json"
  if [ ! -f "$M" ]; then
    echo "| $ID | ? | (no manifest) | | | | | | container died before S0 (see $RUNS/$ID.docker.log) |"
    WORST=2
    continue
  fi
  python3 - "$M" "$ID" <<'PY'
import json, sys
m = json.load(open(sys.argv[1])); rid = sys.argv[2]
end = m.get("end") or {}
v = (m.get("verdict") or {}).get("verdict") or "-"
hz = (end.get("cloud_hz") or {}).get("drone_1")
rtf = end.get("rtf")
row = [rid, str(m.get("exit_code")), v, str(end.get("reason") or "-"),
       f"{end.get('flight_s_after_arm', 0) or 0:.0f}", f"{rtf:.3f}" if rtf else "-",
       f"{hz:.1f}" if hz else "-", (m.get("world") or {}).get("name") or "-",
       (m.get("infra_error") or "").replace("|", "/")[:80] or "-"]
print("| " + " | ".join(row) + " |")
PY
done
echo
echo "isolation evidence per run (each harness preflight saw NO foreign gz world / /clock publisher, else it would have exited 2):"
for ID in "${IDS[@]}"; do
  H="$RUNS/$ID/harness.log"
  [ -f "$H" ] || continue
  printf '  %s: gz worlds seen at S1=%s; clock pubs at S0=%s; swarm sessions=%s; peers=%s\n' "$ID" \
    "$(grep -c 'expected exactly one /world' "$H")" \
    "$(grep -c 'already has .* publisher' "$H")" \
    "$(grep -c 'Swarm session opened' "$RUNS/$ID/launch.log" 2>/dev/null)" \
    "$(grep -c -i 'peer' "$RUNS/$ID/launch.log" 2>/dev/null)"
done
exit "$WORST"
