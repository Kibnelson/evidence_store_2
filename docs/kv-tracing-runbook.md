# Trace Blend on McGill Slurm

Use the `evidence_store_2_upstream_pd_mp_per_engine_blend_trace_test` deployment branch and the separate `evidence_store_kv_tracing` tools branch. The original Blend branch remains the reference. The test checkout inherits its vLLM and LMCache source snapshots, standalone router with round robin, and prefill-side Blend model and connector.

| Case | Allocation | LMCache MP | What the run verifies |
| --- | --- | --- | --- |
| `synthetic` | 1 P + 1 D, two RTX A5000s | One shared 2 GiB L1 server | Two exact 768-token requests, a shifted chunk restored by Blend, actual selective recomputation, and a partial NIXL transfer on R2 |
| `mtrag` | 1 P + 3 D, four RTX A5000s | Four private 2 GiB L1 servers | Five frozen aviation turns, exact paired P/D inputs, and completed NIXL transfers with Blend enabled |

The synthetic fixture uses the v4 plan's eight-token insertion. Enabling Blend is the intentional adaptation. MT-RAG uses the five IBM passages in ranked order before the archived dialogue history. The frozen inputs contain repeated passages and the offline check found zero eligible shifted 256-token source chunks. The synthetic run is the positive test for shifted Blend. [Pinned IBM MT-RAG rows](https://github.com/IBM/mt-rag-benchmark/blob/e0970de1b1207c2a9506adf238e6e1a22037e38a/mtrag-human/generation_tasks/RAG.jsonl#L238-L242)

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

The launcher starts fresh workers, stages the reviewed adapters, and sends the selected requests through the router. The analysis step opens the capture after all processes have been shut down.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/$SLURM_JOB_ID"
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
    bash "$root/source/scripts/upstream_pd_smoke.sh" \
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

Review `raw/install-plan.json`, the writer health receipts, and `analysis/coverage.json` with the report. The replay saves raw HTTP responses and the original prefill Blend diagnostics under `pd/`. The strict synthetic check links R2's applied scatter and model recomputation to its completed partial handoff. MT-RAG requires paired inputs and completed, descriptor-backed transfers. Both arms keep the raw inputs and outputs.

To repeat with tracing disabled, use another attempt directory and run the same launcher with `ES2_KVTRACE_CHECKOUT` unset and `ES2_PD_BLEND=1`. This still saves the existing Blend diagnostic logs. For a timing study use matched repetitions with the same settings and keep tensor validation runs separate.

## Coverage for the first pilot

The source-matched adapters capture exact engine token arrays, native MP events, the applied Blend spans and model recomputation counts, and the final NIXL pull descriptor IDs and completion counters. The analyzer links P and D through the NIXL remote request ID. The current router binary has no reviewed outbound dispatch hook. GPU slot generations, device-ready timestamps, tensor samples, and per-key physical filesystem traffic require additional probes. The 1P1D and 1P3D GPU gates are pending until they run on the allocation.
