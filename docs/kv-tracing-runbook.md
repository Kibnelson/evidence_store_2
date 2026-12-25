# Trace Blend on McGill Slurm

Use the `evidence_store_2_upstream_pd_mp_per_engine_blend_trace_test` deployment branch and the separate `evidence_store_kv_tracing` tools branch. The original Blend branch remains the reference. The test checkout inherits its vLLM and LMCache source snapshots, standalone router with round robin, and prefill-side Blend model and connector.

| Component | v4 plan examples | Experimental source |
| --- | --- | --- |
| vLLM | v0.32.0 | [`b24eda7127a9`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) |
| LMCache | v0.5.7.post1 | [`bb3d7b6e935a`](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3) |

The pilot keeps the Blend deployment's existing source commits. The installer checks adapters against these commits and the imported source digests. Record the effective build and adapter status with each run.

| Case | Allocation | LMCache MP | What the run verifies |
| --- | --- | --- | --- |
| `synthetic` | 1 P + 1 D, two RTX A5000s | One shared 2 GiB L1 server | Two exact 768-token requests, a shifted chunk restored by Blend, actual selective recomputation, and a partial NIXL transfer on R2 |
| `mtrag` | 1 P + 3 D, four RTX A5000s | Four private 2 GiB L1 servers | Five frozen aviation turns, exact paired P/D inputs, and completed NIXL transfers with Blend enabled |

The synthetic fixture uses the v4 plan's eight-token insertion. Run it first with ordinary prefix reuse and then repeat with Blend enabled. Both captures use the same token IDs and shared MP server layout. MT-RAG uses the five IBM passages in ranked order before the archived dialogue history. The frozen inputs contain repeated passages and the offline check found zero eligible shifted 256-token source chunks. The synthetic run is the positive test for shifted Blend. [Pinned IBM MT-RAG rows](https://github.com/IBM/mt-rag-benchmark/blob/e0970de1b1207c2a9506adf238e6e1a22037e38a/mtrag-human/generation_tasks/RAG.jsonl#L238-L242)

| MT-RAG round | Prompt tokens | Shifted repeated tokens, minimum span 16 |
| --- | ---: | ---: |
| 238 | 520 | 0 |
| 239 | 571 | 428 |
| 240 | 734 | 402 |
| 241 | 749 | 244 |
| 242 | 829 | 543 |

The synthetic BF16 geometry predicts 108 MiB for R1's 48 transferred blocks and 72 MiB for R2's 32 transferred blocks after 16 decoder-local blocks. The gate compares ordered source and destination block pairs, lengths from native registration, and completion telemetry before accepting those predictions. NIXL can merge adjacent pairs when preparing a transfer. The analyzer checks the completed byte count exactly and checks the prepared descriptor count against the bounds implied by the ordered pairs. Each completed NIXL operation must belong to one reconciled attempt on the specific decoder. The exact total stays unknown when any operation or scheduled attempt lacks matching evidence. Notification-only handling is a separate CPU regression. The pinned Qwen path caps ordinary local reuse below the final prompt token, so the GPU pilot still needs to establish whether an actual full-local notification can occur.

## 1. Allocate GPUs

On `teach-node-09`, start a dedicated tmux session and load Slurm.

```bash
tmux new-session -A -s es2-kvtrace /bin/bash -il
module load slurm
```

For the **synthetic** probe, request two GPUs.

```bash
srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
  --gpus=2 -c 16 --mem=96G -t 12:00:00 --pty /bin/bash -l
```

For **MT-RAG**, use a new allocation with four GPUs after the synthetic probe passes.

```bash
srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
  --gpus=4 -c 16 --mem=192G -t 12:00:00 --pty /bin/bash -l
```

## 2. Clone both branches inside the allocation

Run the remaining GPU steps on `gpu-grad-01`. Set `phase=synthetic` for the two-GPU allocation or `phase=mtrag` for the four-GPU allocation.

```bash
export phase=synthetic
test -n "${SLURM_JOB_ID:?Run inside the GPU allocation}" &&
  test "$(hostname -s)" = gpu-grad-01 &&
  mountpoint -q /home/slurm/llminference
nvidia-smi --query-gpu=uuid,name,compute_cap,driver_version --format=csv
df -h /tmp /home/slurm/llminference
```

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01
  mountpoint -q /home/slurm/llminference
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/$SLURM_JOB_ID"
  mkdir -p "$root" "$workspace/common"
  remote=https://github.com/Kibnelson/evidence_store_2.git
  git clone --depth=1 --single-branch --no-tags \
    --branch evidence_store_2_upstream_pd_mp_per_engine_blend_trace_test "$remote" "$root/source"
  git clone --depth=1 --single-branch --no-tags \
    --branch evidence_store_kv_tracing "$remote" "$root/tracing"
  git -C "$root/source" log -1 --oneline
  git -C "$root/tracing" log -1 --oneline
  cd "$root/source"
  bash scripts/upstream_pd_sources.sh verify
  exec 8>"$workspace/common/.manifest.lock"
  flock 8
  manifest="$workspace/common/manifest.json"
  sha=7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f
  if [[ ! -e "$manifest" ]]; then
    stage="$(mktemp "$workspace/common/manifest.XXXXXX")"
    trap 'rm -f -- "$stage"' EXIT
    cp workloads/upstream_pd_mtrag_smoke.json "$stage"
    printf '%s  %s\n' "$sha" "$stage" | sha256sum -c -
    mv -- "$stage" "$manifest"
  fi
  printf '%s  %s\n' "$sha" "$manifest" | sha256sum -c -
)
```

Both Git branches must be available to the allocation. Use a fresh job root for a new pair of revisions. The launcher reuses the verified model manifest and downloads under `common`. The two trace workloads are defined in the deployment checkout.

## 3. Build the runtime

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/$SLURM_JOB_ID"
  case "${phase:?Set phase to synthetic or mtrag}" in
    synthetic) decoders=1 ;;
    mtrag) decoders=3 ;;
    *) exit 2 ;;
  esac
  cd "$root/source"
  ES2_PD_DECODERS="$decoders" ES2_PD_BUILD_TMPDIR="$root/tmp" \
    bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
  cat "$root/build-receipt.json"
)
```

## 4. Capture and check the trace

### 1P1D prefix control

On the two-GPU allocation, run the prefix control first. Its analyzer verifies both requests and the partial NIXL handoff before the matched Blend attempt below. Skip this block on the four-GPU MT-RAG allocation.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/$SLURM_JOB_ID"
  launcher="${ES2_KVTRACE_LAUNCHER:-$root/source}"
  parent="$workspace/kv-tracing/results/$SLURM_JOB_ID"
  mkdir -p "$parent"
  attempt="$(mktemp -d "$parent/synthetic.prefix.XXXXXX")"
  ES2_PD_BLEND=0 ES2_PD_STORAGE_MODE=memory ES2_KVTRACE_CHECKOUT="$root/tracing" \
    bash "$launcher/scripts/upstream_pd_smoke.sh" \
      "$workspace/common/manifest.json" "$root" "$attempt" --trace-synthetic
  reports=("$attempt"/results.*)
  test "${#reports[@]}" = 1
  cd "$root/tracing"
  "$root/venv/bin/python" -B -m analyzer "${reports[0]}/raw" \
    --output "${reports[0]}/analysis" --require partial-nixl
  test ! -s "${reports[0]}/forced-shutdown-pgids.txt"
)
```

### Routed Blend capture

The launcher starts fresh workers, stages the reviewed adapters, and sends the selected requests through the router. The analysis step opens the capture after all processes have been shut down.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/$SLURM_JOB_ID"
  launcher="${ES2_KVTRACE_LAUNCHER:-$root/source}"
  case "${phase:?Set phase to synthetic or mtrag}" in
    synthetic) checks=(--require partial-nixl --require blend) ;;
    mtrag) checks=(--require trace) ;;
    *) exit 2 ;;
  esac
  parent="$workspace/kv-tracing/results/$SLURM_JOB_ID"
  mkdir -p "$parent"
  attempt="$(mktemp -d "$parent/$phase.capture.XXXXXX")"
  printf 'Capture attempt %s\n' "$attempt"
  ES2_PD_BLEND=1 ES2_PD_STORAGE_MODE=memory ES2_KVTRACE_CHECKOUT="$root/tracing" \
    bash "$launcher/scripts/upstream_pd_smoke.sh" \
      "$workspace/common/manifest.json" "$root" "$attempt" "--trace-$phase"
  reports=("$attempt"/results.*)
  test "${#reports[@]}" = 1
  report="${reports[0]}"
  test -s "$report/raw/install-plan.json"
  cd "$root/tracing"
  "$root/venv/bin/python" -B -m analyzer "$report/raw" \
    --output "$report/analysis" "${checks[@]}"
  test ! -s "$report/forced-shutdown-pgids.txt"
  printf 'Review %s/analysis/README.md\n' "$report"
)
```

Review `raw/install-plan.json`, the writer health receipts, and `analysis/coverage.json` with the report. The replay saves raw HTTP responses and the original prefill Blend diagnostics under `pd/`. The synthetic gate checks R1 and R2 separately. The Blend gate ties R2's shifted scatter and configured recomputation ratio to its completed handoff. MT-RAG requires matching P and D inputs and accounted prompt coverage for each request.

To repeat with tracing disabled, use another attempt directory and run the same launcher with `ES2_KVTRACE_CHECKOUT` unset and `ES2_PD_BLEND=1`. This still saves the existing Blend diagnostic logs. For a timing study use matched repetitions with the same settings and keep tensor validation runs separate.

## 5. Run the two-GPU controls

Run these controls on the two-GPU allocation with the same build as the synthetic Blend probe. Each attempt starts fresh engines and one shared MP server.

The direct MP controls seed P and replay on D through the individual worker endpoints. The memory attempt waits for shared L1 publication. The filesystem attempt waits for L2 publication, verifies the shared L1 is empty and the D GPU prefix was reset, then records filesystem reads linked to the D request. It also repeats the prompt on the warm P. The metadata-only gate checks every linked session, including Blend sessions, for filesystem reads, GPU restores, and scatter. Same-salt filesystem reads with uncertain request ownership can also prevent acceptance.

The analyzer matches the P seed and D lookup token spans to the published objects and requires a matching MP transfer start, copied-object receipt, and native GPU completion. This Qwen BF16 TP1 control restores two full 256-token objects at 36 MiB each. The filesystem arm requires a complete 36 MiB accepted read for each object. Short, missing, and failed reads have their own receipts.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/$SLURM_JOB_ID"
  launcher="${ES2_KVTRACE_LAUNCHER:-$root/source}"
  parent="$workspace/kv-tracing/results/$SLURM_JOB_ID"
  mkdir -p "$parent"
  for storage in memory independent-l2; do
    if [[ "$storage" == memory ]]; then
      checks=(--require mp-restore)
    else
      checks=(--require filesystem-restore --require metadata-touch)
    fi
    attempt="$(mktemp -d "$parent/shared-mp.$storage.XXXXXX")"
    ES2_PD_BLEND=1 ES2_PD_STORAGE_MODE="$storage" ES2_KVTRACE_CHECKOUT="$root/tracing" \
      ES2_PD_L2_ROOT="$workspace/kv-tracing/l2/$SLURM_JOB_ID" \
      bash "$launcher/scripts/upstream_pd_smoke.sh" \
        "$workspace/common/manifest.json" "$root" "$attempt" --trace-shared-mp
    reports=("$attempt"/results.*)
    test "${#reports[@]}" = 1
    report="${reports[0]}"
    test -s "$report/pd/shared-mp-probe/summary.json"
    test ! -s "$report/forced-shutdown-pgids.txt"
    (cd "$root/tracing" && "$root/venv/bin/python" -B -m analyzer "$report/raw" \
      --output "$report/analysis" --probe-receipt "$report/pd/shared-mp-probe/summary.json" "${checks[@]}")
    cat "$report/pd/shared-mp-probe/summary.json"
  done
)
```

These direct controls use MP for reuse. Interpret their L1/L2 and GPU restore receipts separately from the routed NIXL handoff gate.

## 6. Capture live K/V rows

Use the two-GPU synthetic allocation after the prefix and Blend traces pass. This separate Blend replay captures the first eight rows of the shifted span, in layer 0 on rank 0. It synchronizes and copies the sampled rows to host storage, so use this run for correctness checks.

| Phase | Rows | Capture point |
| --- | --- | --- |
| P target | R2 `[264,272)` | After prefill and Blend, while P holds the blocks for the NIXL handoff |
| D before | R1 `[256,264)` | Read from D's earlier indexed prefix before posting R2's NIXL read |
| D after | R2 `[264,272)` | Read on D after NIXL completion and before scheduling decode |

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/$SLURM_JOB_ID"
  launcher="${ES2_KVTRACE_LAUNCHER:-$root/source}"
  parent="$workspace/kv-tracing/results/$SLURM_JOB_ID"
  mkdir -p "$parent"
  attempt="$(mktemp -d "$parent/synthetic.kv-samples.XXXXXX")"
  ES2_PD_BLEND=1 ES2_PD_STORAGE_MODE=memory ES2_KVTRACE_TENSOR_SAMPLES=1 \
    ES2_KVTRACE_CHECKOUT="$root/tracing" bash "$launcher/scripts/upstream_pd_smoke.sh" \
      "$workspace/common/manifest.json" "$root" "$attempt" --trace-synthetic
  reports=("$attempt"/results.*)
  test "${#reports[@]}" = 1
  report="${reports[0]}"
  cd "$root/tracing"
  "$root/venv/bin/python" -B -m analyzer "$report/raw" --output "$report/analysis" \
    --require partial-nixl --require blend --require kv-samples
  test ! -s "$report/forced-shutdown-pgids.txt"
  printf 'Review %s/analysis/tensor-validation.json\n' "$report"
)
```

The tensor report includes SHA-256 hashes per sampled K and V row, the slot generation, and byte comparisons. D-before can differ from P even for the same token IDs. The gate requires all sampled D-after rows to match P. A partial-block sample establishes equality only for the sampled rows. Transfer savings require evidence for a whole range that the connector can skip.

## Retry with the existing build

If a launcher or tracing update is available while the allocation is still open, keep the built source checkout at its recorded commit. Use a separate launcher checkout and update the tracing checkout. The launcher checks that its upstream source trees match the existing build.

```bash
if (
  set -u
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  root="/home/slurm/llminference/$(id -un)/es2-upstream-pd/kv-tracing/runtime/$SLURM_JOB_ID"
  if [[ ! -s "$root/runtime-ready" ]]; then
    printf 'Build the runtime for this allocation in Step 3.\n' >&2
    exit 1
  fi
  git -C "$root/tracing" pull --ff-only || exit $?
  launcher="$root/trace-launcher"
  if [[ -d "$launcher/.git" ]]; then
    git -C "$launcher" pull --ff-only
  else
    git clone --depth=1 --single-branch --no-tags \
      --branch evidence_store_2_upstream_pd_mp_per_engine_blend_trace_test \
      https://github.com/Kibnelson/evidence_store_2.git "$launcher"
  fi
); then
  export ES2_KVTRACE_LAUNCHER="/home/slurm/llminference/$(id -un)/es2-upstream-pd/kv-tracing/runtime/$SLURM_JOB_ID/trace-launcher"
fi
```

Return to Step 4 and run the prefix control. The new attempt writes to a fresh results directory. Check `analysis/coverage.json` for closed writers and `analysis/README.md` for the exact completed NIXL bytes before running the Blend fixture.

## Coverage for the first pilot

The source-matched adapters capture exact engine token arrays, native MP events, the applied Blend spans and model recomputation counts, and final NIXL pull descriptor IDs and completion counters. The analyzer links P and D through the NIXL remote request ID and checks request-level delivery. Scheduler allocation indexes, generation and reference events describe the scheduler's block pool. Measuring actual device residency and readiness requires device evidence.

The current router binary has no reviewed outbound dispatch hook. The synthetic tensor probe checks one bounded slot per phase. An explicit slot-reassignment test, full device residency tracking, and physical filesystem traffic require separate evidence. Verify decoder routing and retry attribution with 1P3D before collecting baseline results.
