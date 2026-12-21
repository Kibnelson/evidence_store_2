#!/usr/bin/env bash
set -euo pipefail
umask 077

if [[ $# != 3 && ( $# != 4 || "$4" != --resume ) ]]; then
  printf 'Usage: %s MANIFEST JOB_DIR RESULTS_DIR\n' "$0" >&2
  printf '       %s MANIFEST JOB_DIR EXISTING_PAIR_DIR --resume\n' "$0" >&2
  exit 2
fi

launcher="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
root="$(cd "$2" && pwd -P)"
manifest="$(realpath "$1")"
if [[ "${4:-}" == --resume ]]; then
  pair="$(cd "$3" && pwd -P)"
  if [[ "${pair##*/}" != paired.* || ! -d "$pair/prefix" ]]; then
    printf 'Expected an existing paired results directory. Got %s\n' "$pair" >&2
    exit 2
  fi
else
  mkdir -p -- "$3"
  results="$(cd "$3" && pwd -P)"
  pair="$(mktemp -d "$results/paired.XXXXXX")"
fi
exec 8>"$pair/.pair.lock"
if ! flock -n 8; then
  printf 'A paired run is already active in %s\n' "$pair" >&2
  exit 1
fi
printf 'Paired prefix and Blend results %s\n' "$pair"

shopt -s nullglob
run_arm() {
  local mode="$1" enabled="$2" attempt
  local -a receipts=("$pair/$mode"/results.*/pd/blend-probe/summary.json)
  case "${#receipts[@]}" in
    0)
      ES2_PD_BLEND_PROBE=1 ES2_PD_BLEND="$enabled" ES2_PD_STORAGE_MODE=memory \
        bash "$launcher/upstream_pd_smoke.sh" "$manifest" "$root" "$pair/$mode"
      ;;
    1)
      attempt="${receipts[0]%/pd/blend-probe/summary.json}"
      if ! cmp -s "$attempt/manifest.json" "$manifest" ||
         ! cmp -s "$attempt/build-receipt.json" "$root/build-receipt.json"; then
        printf 'The completed %s probe used a different manifest or runtime. Start a fresh pair.\n' "$mode" >&2
        return 1
      fi
      printf 'Using completed %s probe %s\n' "$mode" "${receipts[0]}"
      ;;
    *) printf 'Multiple completed %s probes in %s\n' "$mode" "$pair" >&2; return 1 ;;
  esac
}
run_arm prefix 0
run_arm blend 1

"$root/venv/bin/python" -B - "$pair" <<'PY'
import json
import sys
from pathlib import Path

pair = Path(sys.argv[1])
arms = {}
for mode in ("prefix", "blend"):
    receipts = sorted((pair / mode).glob("results.*/pd/blend-probe/summary.json"))
    if len(receipts) != 1:
        raise SystemExit(f"Expected one completed {mode} probe in {pair}")
    path = receipts[0]
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt["mode"] != mode or not receipt["gpu_prefix_reset"]:
        raise SystemExit(f"Expected a {mode} probe with a fresh GPU prefix at {path}")
    arms[mode] = path, receipt

prefix = arms["prefix"][1]
blend = arms["blend"][1]
fixture_fields = ("seed_sha256", "prompt_sha256", "source_span", "destination_span")
if any(prefix[field] != blend[field] for field in fixture_fields):
    raise SystemExit("The prefix and Blend arms used different shifted prompts")
if prefix["prefill_prefix"] != blend["prefill_prefix"]:
    raise SystemExit("The prefix and Blend arms did not reuse the same contiguous prefix")
if prefix["shifted_chunks_restored"] != 0 or blend["shifted_chunks_restored"] < 1:
    raise SystemExit("Expected shifted retrieval only in the Blend arm")
if any(receipt["mp_chunks_restored"] < 1 for _, receipt in arms.values()):
    raise SystemExit("Expected an ordinary MP GPU restore in both arms")
if not 0 < blend["recompute_rows_after_check_layer"] <= prefix["recompute_rows_after_check_layer"]:
    raise SystemExit("Unexpected later-layer compute counts")

lines = [
    "# Per-engine MP prefix and Blend smoke",
    "",
    f"Both arms replayed the same {prefix['prompt_tokens']}-token prompt after clearing P's GPU prefix. "
    "The MP cache remained warm.",
    "",
    "| Mode | GPU prefix tokens | MP prefix tokens | Ordinary MP GPU chunks restored | "
    "Shifted chunks restored | Matched rows selected | Later-layer rows | NIXL transfers / failures | P TTFT (ms) |",
    "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
]
for mode, (path, receipt) in arms.items():
    coverage = receipt["prefill_prefix"]
    event = receipt["prefill_evidence"] or {}
    transfers = sum(row["transfers"] for row in receipt["nixl_by_decoder"])
    failures = sum(row["failures"] for row in receipt["nixl_by_decoder"])
    ttft = receipt["prefill_ttft"]
    elapsed = f"{1000 * ttft['seconds_sum'] / ttft['samples']:.2f}" if ttft["samples"] else "—"
    lines.append(
        f"| [{mode}]({path.relative_to(pair)}) | {coverage['local_prefix_tokens']} | "
        f"{coverage['external_prefix_tokens']} | {receipt['mp_chunks_restored']} | "
        f"{receipt['shifted_chunks_restored']} | {event.get('selected_matched_tokens', 0)} | "
        f"{receipt['recompute_rows_after_check_layer']} | {transfers} / {failures} | {elapsed} |"
    )
lines.extend([
    "",
    "Prefix later-layer rows are derived from prompt length minus prefix coverage. "
    "Blend later-layer rows come from the model trace. P still projects the full suffix at the scoring layer.",
    "",
    "TTFT comes from one request per arm. These smoke timings are diagnostic.",
])
report = pair / "README.md"
report.write_text("\n".join(lines) + "\n", encoding="utf-8")
print(report.read_text(encoding="utf-8"), end="")
print(f"Wrote {report}")
PY
