#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 3 ]]; then
  printf 'Usage: %s MANIFEST JOB_DIR RESULTS_DIR\n' "$0" >&2
  exit 2
fi
manifest="$(realpath "$1")"
root="$(cd "$2" && pwd -P)"
launcher="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
test -s "$root/runtime-ready"
mkdir -p -- "$3"
campaign="$(mktemp -d "$3/concurrent-paired.XXXXXX")"
printf 'Paired prefix and Blend campaign %s\n' "$campaign"

export ES2_PD_DECODERS=3 ES2_PD_STORAGE_MODE=memory ES2_PD_GPU_MEMORY_UTILIZATION=0.90
export ES2_PD_MATCH_BLEND_PREFILL=1 ES2_PD_BLEND_PROBE=0 ES2_PD_BLEND_RECOMPUTE_RATIO=0.15
for count in 5 10 20; do
  printf '\nPrefix with %s concurrent conversations\n' "$count"
  ES2_PD_BLEND=0 bash "$launcher/upstream_pd_smoke.sh" "$manifest" "$root" \
    "$campaign/prefix" --concurrent "$count"
  printf '\nBlend with %s concurrent conversations\n' "$count"
  ES2_PD_BLEND=1 bash "$launcher/upstream_pd_smoke.sh" "$manifest" "$root" \
    "$campaign/blend" --concurrent "$count"
done

"$root/venv/bin/python" -B "$launcher/upstream_pd_mp_blend_report.py" "$campaign"
cat "$campaign/README.md"
