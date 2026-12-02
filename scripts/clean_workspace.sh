#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
#
# Keeps logs_local/ from growing without bound, losslessly. Dry run unless --apply.
#
#   scripts/clean_workspace.sh [--apply] [--days N]        (default: 7)
#
# Acts only on what nothing has touched (inode change time) for N days:
#   1. deletes cargo target* folders in scratch copies under logs_local/;
#   2. zstd-compresses rosbag .db3 files in place, verified byte for byte first.
#      Restore one with: zstd -d --rm logs_local/runs/<id>/bag/bag_0.db3.zst
#      A bag below a directory named in logs_local/keep_uncompressed.txt (one
#      name per line) is never compressed.
# Restore a bag before re-scoring its run: the judge scores without a missing bag.
# Never touches sources, run results, logs, src/aether_core/target, build/ or install/.
#
# Exit code: 0 done, 1 something could not be cleaned (what it left is intact),
# 2 nothing was attempted.
set -euo pipefail

WS="${AETHER_WS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
APPLY=0
DAYS=7
while [ $# -gt 0 ]; do
  case "$1" in
    --apply) APPLY=1 ;;
    --days) DAYS="${2:-}"; [ $# -lt 2 ] || shift ;;
    *) echo "usage: $0 [--apply] [--days N]" >&2; exit 2 ;;
  esac
  shift
done
case "$DAYS" in '' | *[!0-9]*) echo "clean_workspace: --days needs a whole number" >&2; exit 2 ;; esac
command -v zstd > /dev/null || { echo "clean_workspace: zstd is not installed -- nothing done" >&2; exit 2; }
cd "$WS"
[ -d logs_local ] || exit 0 # a fresh clone has nothing to clean

# A container that mounts only logs_local/runs sees neither the keep file nor the lock.
if mountpoint -q logs_local/runs; then
  echo "clean_workspace: logs_local/runs is a separate mount (partial view of logs_local) -- nothing done" >&2
  exit 2
fi

# One run at a time: two overlapping runs could each remove what the other relies on.
exec 9< logs_local
flock -n 9 || { echo "clean_workspace: another run holds the lock -- nothing done" >&2; exit 2; }

KEEP=logs_local/keep_uncompressed.txt
CUTOFF="-$DAYS days"
# "find cannot tell" must never read as "old": refuse up front if this find rejects the cutoff
find logs_local -maxdepth 0 -newerct "$CUTOFF" > /dev/null 2>&1 || {
  echo "clean_workspace: find cannot use --days $DAYS -- nothing done" >&2
  exit 2
}
bad=0

# find without -L never walks the symlinks under logs_local that point back into the workspace.
is_cargo_out() {
  [ -f "$1/.rustc_info.json" ] || return 1
  local e
  for e in "$1"/* "$1"/.[!.]* "$1"/..?*; do
    [ -e "$e" ] || [ -L "$e" ] || continue
    case "${e##*/}" in debug | release | cuda | CACHEDIR.TAG | .rustc_info.json | .cargo-lock) ;; *) return 1 ;; esac
  done
  return 0
}
untouched() { # nothing inside changed since the cutoff; a find that fails proves nothing
  local newer
  newer=$(find "$1" -newerct "$CUTOFF" -print -quit) || return 1
  [ -z "$newer" ]
}
n=0
mapfile -d '' -t dirs < <(find logs_local -type d -name 'target*' -prune -print0) # listed first: the loop renames what find would still be reading
for d in "${dirs[@]}"; do
  case "$d" in
    *.deleting) ;; # left by an interrupted run of this script: finish the job
    *) { is_cargo_out "$d" && untouched "$d"; } || continue ;;
  esac
  if [ $APPLY != 1 ]; then n=$((n + 1)); echo "would delete build folder: $d"; continue; fi
  echo "deleting build folder: $d"
  # rename first, so an interrupted delete can never leave a half-empty folder that still looks live
  case "$d" in
    *.deleting) ;;
    *)
      mv -T -- "$d" "$d.deleting" || { echo "clean_workspace: cannot rename $d -- left alone" >&2; bad=1; continue; }
      d="$d.deleting"
      ;;
  esac
  if rm -rf --one-file-system -- "$d"; then
    n=$((n + 1))
  else
    echo "clean_workspace: could not finish deleting $d -- the next run retries" >&2
    bad=1
  fi
done

keep_names=""
if [ -f "$KEEP" ]; then
  keep_names="$(sed 's/^[[:space:]]*//; s/[[:space:]]*$//; /^#/d; /^$/d' "$KEEP")"
  while IFS= read -r name; do # a mistyped line protects nothing: say so
    [ -z "$name" ] || [ -d "logs_local/runs/$name" ] || [ -d "logs_local/$name" ] ||
      echo "clean_workspace: $KEEP names '$name', but there is no logs_local/runs/$name or logs_local/$name -- check the spelling" >&2
  done <<< "$keep_names"
fi
is_kept() { # some directory on the bag's path below logs_local is named in the keep file
  local p="${1%/*}"
  while [ "$p" != logs_local ] && [ "$p" != "${p%/*}" ]; do
    if grep -qxF -- "${p##*/}" <<< "$keep_names"; then return 0; fi
    p="${p%/*}"
  done
  return 1
}
same() { zstd -dc -- "$1" 2> /dev/null | cmp -s - "$2"; } # archive $1 decompresses to exactly file $2
m=0
mapfile -d '' -t bags < <(find logs_local -type f -name '*.db3' ! -newerct "$CUTOFF" -print0)
for f in "${bags[@]}"; do
  if is_kept "$f"; then continue; fi
  # only a closed rosbag: rosbag2 writes metadata.yaml when it closes the bag
  [ -f "$(dirname -- "$f")/metadata.yaml" ] || continue
  [ "$(head -c 15 -- "$f" | tr -d '\0')" = "SQLite format 3" ] || continue
  if [ -e "$f.zst" ]; then # an archive already exists: never overwrite it
    if same "$f.zst" "$f"; then
      if [ $APPLY = 1 ]; then rm -- "$f"; echo "removed $f (identical archive beside it)"; else echo "would remove (matching archive exists): $f"; fi
    else
      echo "clean_workspace: STOP -- $f.zst exists and does not match $f; both kept" >&2
      bad=1
    fi
    continue
  fi
  m=$((m + 1))
  if [ $APPLY != 1 ]; then echo "would compress: $f"; continue; fi
  echo "compressing: $f"
  zstd -3 --long=27 -T0 -q -f -o "$f.zst.part" -- "$f" || {
    rm -f -- "$f.zst.part"
    echo "clean_workspace: zstd failed, original kept: $f" >&2
    exit 1
  }
  if same "$f.zst.part" "$f"; then
    sync -- "$f.zst.part"
    mv -- "$f.zst.part" "$f.zst"
    sync -- "$(dirname -- "$f")"
    rm -- "$f"
  else
    rm -f -- "$f.zst.part"
    echo "clean_workspace: VERIFY FAILED, original kept: $f" >&2
    exit 1
  fi
done

if [ $APPLY = 1 ]; then verb="deleted"; verb2="compressed"; else verb="would delete"; verb2="would compress"; fi
echo "clean_workspace: $verb $n build folder(s), $verb2 $m recording(s) untouched for $DAYS day(s); free: $(df --output=avail -BG . | tail -1 | tr -dc '0-9') GB"
exit $bad
