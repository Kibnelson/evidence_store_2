#!/usr/bin/env bash
set -euo pipefail
umask 077

case "$#:${4:-}" in
  3:)
    run_kind=--blend-cases
    campaign_prefix=paired-cases ;;
  4:--repeat-threads)
    run_kind=--repeat-threads
    campaign_prefix=paired-repeat ;;
  4:--warm-repeat-threads)
    run_kind=--warm-repeat-threads
    campaign_prefix=paired-repeat-warm ;;
  4:--qa-datasets)
    run_kind=--qa-datasets
    campaign_prefix=paired-qa ;;
  *)
    printf 'Usage: %s MANIFEST JOB_DIR RESULTS_DIR [--repeat-threads | --warm-repeat-threads | --qa-datasets]\n' "$0" >&2
    exit 2 ;;
esac
manifest="$(realpath "$1")"
root="$(cd "$2" && pwd -P)"
launcher="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ ! -s "$root/runtime-ready" ]]; then
  printf 'Build the runtime in %s before running the paired comparison.\n' "$root" >&2
  exit 1
fi

mkdir -p -- "$3"
campaign="$(mktemp -d "$3/$campaign_prefix.XXXXXX")"
printf 'Paired case campaign %s\n' "$campaign"

export ES2_PD_DECODERS=3 ES2_PD_STORAGE_MODE=memory ES2_PD_GPU_MEMORY_UTILIZATION=0.90
export ES2_PD_MATCH_BLEND_PREFILL=1 ES2_PD_BLEND_PROBE=0 ES2_PD_BLEND_RECOMPUTE_RATIO=0.15

printf '\nPrefix cases\n'
ES2_PD_BLEND=0 bash "$launcher/upstream_pd_smoke.sh" "$manifest" "$root" \
  "$campaign/prefix" "$run_kind"
printf '\nBlend cases\n'
ES2_PD_BLEND=1 bash "$launcher/upstream_pd_smoke.sh" "$manifest" "$root" \
  "$campaign/blend" "$run_kind"

if [[ "$run_kind" == --qa-datasets ]]; then
  "$root/venv/bin/python" -B "$launcher/upstream_pd_mp_blend_qa_report.py" "$campaign"
else
  "$root/venv/bin/python" -B "$launcher/upstream_pd_mp_blend_case_report.py" "$campaign"
  cat "$campaign/README.md"
fi
