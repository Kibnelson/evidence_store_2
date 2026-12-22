#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 4 || ( "$4" != qa && "$4" != mtrag ) ]]; then
  printf 'Usage: %s MANIFEST JOB_DIR RESULTS_DIR {qa|mtrag}\n' "$0" >&2
  exit 2
fi

manifest="$1"
root="$2"
results="$3"
workload="$4"
launcher="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
test -s "$root/runtime-ready"
mkdir -p "$results"
campaign="$(mktemp -d "$results/paired-$workload.XXXXXX")"
printf 'Colocated %s campaign %s\n' "$workload" "$campaign"

for mode in prefix blend; do
  bash "$launcher/upstream_pd_smoke.sh" "$manifest" "$root" "$campaign/$mode" "--$workload-$mode"
done
"$root/venv/bin/python" -B "$launcher/colocated_blend_${workload}_report.py" "$campaign"
