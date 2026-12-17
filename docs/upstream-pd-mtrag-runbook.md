# Test upstream PD with NIXL on Slurm

Use one GPU for prefill (P) and one or three GPUs for decode (D). The pinned vLLM proxy routes each request, and vLLM's `NixlConnector` moves the prompt KV over NIXL with the UCX backend. LMCache stays unloaded. [Pinned NIXL deployment guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md#basic-usage-on-the-same-host)

All three smoke tests replay the same five frozen Chat turns from MT-RAG CLAPNQ conversation `1534a095279f2cb888fb0bea17bd70da`. The prompt lengths are **702, 669, 723, 765, and 851 tokens**. The prompts include the prior reference answers and use the archived Qwen3-4B model revision. [Published MT-RAG manifest](https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

## Workspace layout

The checkout, build files, and Python environment live on the GPU node for this Slurm allocation.

```text
/tmp/<user>/es2-upstream-pd/<job>/<deployment>/
  source/             EvidenceStore checkout with both upstream source trees
  build.log           build output
  build-receipt.json  runtime and source provenance
  runtime-ready       project commit for this runtime
```

The shared filesystem keeps the inputs and results across allocations.

```text
/home/slurm/llminference/<user>/es2-upstream-pd/
  common/              frozen manifest, model and package downloads
  nixl/results/<job>/  NIXL-only results
  mp/results/<job>/    shared LMCache MP results
  p2p/results/<job>/   LMCache peer-to-peer results
```

Each deployment uses its own checkout and runtime. Run the build and smoke test in the same allocation.

## 1. Start tmux and allocate two GPUs for the build and smoke test

For the four-GPU allocation and matched sweep, start with [Step 8](#8-run-nixl-with-one-prefill-and-three-decode-workers).

On `teach-node-09`, start or attach to a tmux session.

```bash
tmux new-session -A -s es2-upstream-pd /bin/bash -il
```

Inside tmux, load Slurm and check the node. The example requests one GPU for P, one for D, and 48 GiB of host memory. Check `RealMemory` and the available resources in the node report.

```bash
module unload slurm 2>/dev/null || true
module load slurm &&
  command -v srun &&
  scontrol -o show node gpu-grad-01 &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=2 -c 16 --mem=48G -t 12:00:00 --pty /bin/bash -l
```

At the `gpu-grad-01` prompt, check the allocation, driver, and free space on node-local `/tmp`. Verify that the shared filesystem is mounted for downloads and results.

```bash
printf 'Host %s | job %s | GPUs %s\n' \
  "$(hostname -s)" "${SLURM_JOB_ID:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv
findmnt -T /home/slurm/llminference -no TARGET,FSTYPE,OPTIONS
findmnt -T /tmp -no TARGET,FSTYPE,OPTIONS
df -h /tmp /home/slurm/llminference
```

**Driver preflight.** The pinned runtime uses CUDA 13.2. CUDA 13.x requires NVIDIA driver branch 580 or newer, and CUDA 13.2 ships with an R595 driver. The prior CUDA 13.2 runs on `gpu-grad-01` used driver `595.71.05`. The build script checks the driver before compiling. [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)

Detach with `Ctrl+b`, then `d`. Reattach from `teach-node-09` with `tmux attach-session -t es2-upstream-pd`.

## 2. Clone EvidenceStore in the GPU allocation

Run Steps 2–5 on `gpu-grad-01`. The selected branch already includes the full vLLM and LMCache source trees. Use a fresh [Git bundle](#bundle-staging) to test an unpublished revision, or clone the published branch from EvidenceStore on GitHub.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01

  branch=evidence_store_2_upstream_pd
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  source_dir="$root/source"
  mkdir -p "$root"
  exec 9>"$root/.smoke.lock"
  flock -n 9
  options="$(findmnt -T "$root" -no OPTIONS)"
  case ",$options," in
    *,noexec,*) printf 'The job filesystem must allow execution.\n' >&2; exit 1 ;;
  esac

  clone_options=(--single-branch --no-tags --branch "$branch")
  if [[ -n "${ES2_PD_SOURCE_BUNDLE:-}" ]]; then
    remote="$(realpath -e "$ES2_PD_SOURCE_BUNDLE")"
    refs="$(git bundle list-heads "$remote" "refs/heads/$branch")"
  else
    remote=https://github.com/Kibnelson/evidence_store_2.git
    clone_options+=(--depth=1)
    refs="$(git ls-remote --exit-code "$remote" "refs/heads/$branch")"
  fi

  read -r expected _ <<< "$refs"
  [[ "$expected" =~ ^[0-9a-f]{40}$ ]]
  if [[ ! -d "$source_dir/.git" ]]; then
    git clone "${clone_options[@]}" "$remote" "$source_dir"
  fi
  if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$expected" ]]; then
    printf 'The job checkout differs from the selected branch tip. Use a fresh job checkout for the new revision.\n' >&2
    exit 1
  fi

  git -C "$source_dir" log -1 --oneline
  printf 'Job checkout %s\n' "$source_dir"
)
```

## 3. Stage the frozen prompts

The manifest is shared by all three deployments. This step installs or reuses it and checks the archived SHA-256.

```bash
(
  set -euo pipefail
  umask 077
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  common="$workspace/common"
  mkdir -p "$common"
  exec 8>"$common/.manifest.lock"
  flock 8

  manifest="$common/manifest.json"
  sha=7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f
  if [[ ! -e "$manifest" ]]; then
    stage="$(mktemp "$common/manifest.XXXXXX")"
    trap 'rm -f -- "$stage"' EXIT
    if [[ -n "${ES2_PD_MANIFEST:-}" ]]; then
      cp -- "$ES2_PD_MANIFEST" "$stage"
    else
      curl -fLsS --retry 3 --max-time 60 'https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json' -o "$stage"
    fi
    printf '%s  %s\n' "$sha" "$stage" | sha256sum -c -
    mv -- "$stage" "$manifest"
  fi
  printf '%s  %s\n' "$sha" "$manifest" | sha256sum -c -
)
```

For an optional source audit before the build, run the verifier from the job checkout. It checks the tracked trees and pristine working files against the upstream pins.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  cd "/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl/source"
  bash scripts/upstream_pd_sources.sh verify
)
```

## 4. Build the runtime from source

The build compiles vLLM from the tracked source in the job checkout. It needs `uv`, GCC and G++ 13 or newer, network access for packages and pinned native build dependencies, and enough space in node-local `/tmp`. The build installs the CUDA 13.2 toolkit into the job environment and supplies the linker names for the CUDA runtime and NVRTC libraries. Both primary source trees come with the EvidenceStore clone. A successful build writes `runtime-ready` and `build-receipt.json`. [Build script](../scripts/upstream_pd_build.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  cd "$root/source"
  bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
)
```

If the build stops, inspect `build.log` under the job root. If Slurm ends the allocation, check its state from the login node with `sacct -j JOB_ID --format=JobID,State,Elapsed,Timelimit,ReqMem,MaxRSS`. After a timeout, start a new 12-hour allocation and repeat Steps 2 through 4. The new job uses fresh local build scratch and reuses the manifest and downloads on shared storage.

Once the build succeeds, keep the allocation open for the smoke test. A subsequent campaign in the same allocation can reuse the built runtime.

## 5. Run the five-turn smoke test

This test uses the fixed MT-RAG manifest staged in Step 3 and the runtime built in Step 4. Its first start may download the pinned model to `common/`. The launcher supplies the installed CUDA wheel library directory when FlashInfer links its kernels. The test defaults to 90% GPU memory utilization and one active sequence. Set `ES2_PD_GPU_MEMORY_UTILIZATION` if the allocation needs a different GPU memory budget, or `ES2_PD_PORT_BASE` if the default loopback range is busy. A retry starts fresh serving processes in the same runtime. [Smoke launcher](../scripts/upstream_pd_smoke.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/nixl"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  cd "$root/source"
  bash scripts/upstream_pd_smoke.sh "$workspace/common/manifest.json" "$root" \
    "$deployment/results/$SLURM_JOB_ID"
)
```

## 6. Expand to 5, 10, 15, or 20 conversations

After the five-turn smoke passes, use the same allocation and compiled runtime to replay the frozen CLAPNQ Chat cohort. The cohort starts with the smoke conversation and includes 19 more distinct conversations. The launcher starts a fresh prefill and decode pair with a 4,096-token context. The longest prompt uses 2,671 tokens, and each turn requests eight generated tokens.

The cohort contains selected, tokenized MT-RAG turns using the CLAPNQ passages and EvidenceStore's archived retrieval rankings. Its metadata records the source revision, hashes, and rendering method. [IBM MT-RAG benchmark](https://github.com/IBM/mt-rag-benchmark/tree/e0970de1b1207c2a9506adf238e6e1a22037e38a) · [CLAPNQ dataset](https://huggingface.co/datasets/PrimeQA/clapnq) · [Apache 2.0 license](../third_party/checkouts/vllm/LICENSE)

Run the block below for all 20 conversations and cumulative checkpoints at 5, 10, 15, and 20. Change `--conversations 20` to `5`, `10`, or `15` to stop at that checkpoint. [Frozen cohort](../workloads/upstream_pd_clapnq_20.json.gz)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/nixl"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  launcher="${ES2_PD_REPLAY_SOURCE:-$root/source}"
  bash "$launcher/scripts/upstream_pd_smoke.sh" "$workspace/common/manifest.json" "$root" \
    "$deployment/results/$SLURM_JOB_ID" --conversations 20
)
```

If the smoke passed earlier in the current allocation using a checkout without the cohort, clone the published launcher separately. The replay checks that its upstream source trees match the built runtime and records both EvidenceStore commits.

```bash
root="/tmp/$(id -un)/es2-upstream-pd/${SLURM_JOB_ID:?Run inside the allocation}/nixl"
git clone --depth=1 --single-branch --no-tags --branch evidence_store_2_upstream_pd \
  https://github.com/Kibnelson/evidence_store_2.git "$root/replay-source" &&
  export ES2_PD_REPLAY_SOURCE="$root/replay-source"
```

Then run the cohort command above in the same shell.

| Checkpoint | Conversations verified | Turns verified |
| --- | ---: | ---: |
| `checkpoint-05.json` | 5 | 34 |
| `checkpoint-10.json` | 10 | 69 |
| `checkpoint-15.json` | 15 | 107 |
| `checkpoint-20.json` | 20 | 147 |

Each checkpoint records cumulative prompt verification and decoder NIXL transfer, byte, and failure counts. The first turn must transfer KV over NIXL. Every turn must return the exact frozen prompt token IDs and generated tokens, with zero NIXL failures across the replay. The attempt directory keeps its cohort, per-turn responses, and raw counter snapshots. A completed run writes `summary.json`.

## 7. Test concurrent conversations with native vLLM metrics

Run this sweep to start 5, 10, 20, and 25 distinct conversations at once within each load level. Each conversation sends its next turn after receiving the previous response. Each load level starts a fresh prefill/decode pair in the same compiled runtime. vLLM uses its default scheduler limits, and all levels use the same model, 4,096-token context, and GPU memory setting.

The first 20 conversations are the same as Step 6. The extended cohort adds five complete Chat conversations with archived retrieval ranks. Load levels use the first 5, 10, 20, and 25 conversations, yielding 34, 69, 147, and 191 turns. [Concurrent cohort](../workloads/upstream_pd_clapnq_25.json.gz)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  launcher="${ES2_PD_REPLAY_SOURCE:-$root/source}"
  failures=0

  for count in 5 10 20 25; do
    printf '\nRunning %s concurrent conversations\n' "$count"
    status=0
    bash "$launcher/scripts/upstream_pd_smoke.sh" "$workspace/common/manifest.json" "$root" \
      "$workspace/nixl/results/$SLURM_JOB_ID" --concurrent "$count" || status=$?
    case "$status" in
      0) ;;
      130|143) exit "$status" ;;
      *) printf '%s-conversation run exited with status %s\n' "$count" "$status" >&2
         failures=$((failures + 1)) ;;
    esac
  done
  test "$failures" -eq 0
)
```

Each attempt has its own results directory. `native-metrics.jsonl.gz` keeps the full Prometheus output from P and D, sampled about four times per second. Completed runs also include final snapshots and a `summary.json` with the conversation count and peak sampled native gauges. Compare wait reasons, decode KV fetch stages, and KV cache usage to see where requests spent time waiting. [vLLM production metrics](https://docs.vllm.ai/en/stable/usage/metrics/)

| Native metric | What it shows |
| --- | --- |
| `vllm:num_requests_running` | Requests in execution batches. |
| `vllm:num_requests_waiting` and `vllm:num_requests_waiting_by_reason` | Queue depth and the split between capacity and deferred work. |
| `vllm:request_queue_time_seconds` | Queue-time histogram, including waits between scrapes. |
| `vllm:kv_cache_usage_perc` | KV cache usage as a fraction of capacity. |
| `vllm:num_requests_kv_fetch_by_stage` | The decode worker's outstanding KV loads by stage. |

## 8. Run NIXL with one prefill and three decode workers

This branch runs the NIXL-only baseline in its own allocation and runtime. The pinned upstream proxy sends each request to P and assigns its decode to D0, D1, or D2 round-robin. Each worker uses the same model and GPU memory setting as the matched MP and P2P runs. [Pinned proxy](../third_party/checkouts/vllm/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py)

On `teach-node-09`, open a dedicated tmux session and request four GPUs on `gpu-grad-01`.

```bash
tmux new-session -A -s es2-nixl-1p3d /bin/bash -il
```

```bash
module load slurm &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=4 -c 16 --mem=192G -t 12:00:00 --pty /bin/bash -l
```

In the GPU shell, check the four GPUs and shared mount with the preflight in Step 1. Export `ES2_PD_DECODERS=3`, then use Steps 2–4 to clone `evidence_store_2_upstream_pd`, stage the pinned manifest, and compile vLLM for the allocated GPU architectures.

```bash
export ES2_PD_DECODERS=3
```

The four-GPU launcher defaults to `TOKENIZERS_PARALLELISM=false`, one thread each for Rayon, OpenMP, MKL, and OpenBLAS, and `VLLM_NO_USAGE_STATS=1`. The launcher collects native Prometheus metrics from all workers.

The smoke replays the fixed five-turn prompt sequence with the 2,048-token context used by the other deployments. After it passes, run 5, 10, and 20 conversations with the 4,096-token context and the default vLLM scheduler limits. Each load level starts fresh workers. The server runs only vLLM’s `NixlConnector`.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  export ES2_PD_DECODERS=3 ES2_PD_GPU_MEMORY_UTILIZATION=0.90
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  launcher="${ES2_PD_REPLAY_SOURCE:-$root/source}"
  manifest="$workspace/common/manifest.json"
  results="$workspace/nixl/results/$SLURM_JOB_ID"
  mkdir -p "$results"

  smoke="$(mktemp -d "$results/smoke-1p3d.XXXXXX")"
  bash "$launcher/scripts/upstream_pd_smoke.sh" "$manifest" "$root" "$smoke"

  campaign="$(mktemp -d "$results/concurrent-1p3d.XXXXXX")"
  printf 'NIXL campaign %s\n' "$campaign"
  for count in 5 10 20; do
    bash "$launcher/scripts/upstream_pd_smoke.sh" "$manifest" "$root" \
      "$campaign" --concurrent "$count"
  done
)
```

Each completed attempt has `results.*/pd/summary.json` under its smoke or campaign directory. The client verifies the frozen prompt token IDs and eight output tokens per turn. It also requires positive NIXL bytes and transfers on every decoder, zero NIXL failures, and native completion counts across D0–D2 that add up to the verified turn count. The load levels cover 34, 69, and 147 turns. The `pd/` folder preserves the native metric streams, per-worker logs, and per-turn responses. The attempt directory keeps the source and launcher commits, build receipt, package versions, GPU inventory, and frozen cohort.

To compare deployments, supply the completed NIXL campaign directory as `--nixl` to `scripts/upstream_pd_p2p_report.py` from the four-GPU P2P checkout, along with the matching MP and P2P campaigns. The report checks topology, routing, context, cohort SHA-256, and ordered prompt receipts before comparing metrics.

## 9. Read the results and release the allocation

Paste the results directory printed by the launcher. It is already on the shared filesystem.

```bash
read -r -p 'Results directory: ' results
if [[ -f "$results/pd/summary.json" ]]; then
  cat "$results/pd/summary.json"
else
  cat "$results/summary.json"
fi
cat "$results/source-commit.txt" "$results/launcher-commit.txt" "$results/upstream-pins.tsv" "$results/gpus.csv"
cat "$results/build-receipt.json"
```

- The smoke summary contains five verified turns. A cohort summary reports the selected conversation count and cumulative verified turns.
- The two-GPU smoke records `cold_turn_nixl_delta`. The four-GPU runs record `decoder_nixl_delta` and `decoder_completed_requests` for D0–D2. Later turns may reuse KV on D’s GPU.
- The build receipt and logs record the project commit, source pins, and runtime used for the test.

If a check fails, inspect the logs, responses, and metrics in this results directory. Rerun the failed smoke or cohort command after addressing the issue.

After checking the evidence, you can reclaim the deployment’s job-local clone and build directory. The shared downloads, manifest, and results stay on the NFS mount. This command prompts before removing job files. Run `exit` from the GPU shell when you are done.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/nixl"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  results="$(realpath -e "${results:?Read the results first}")"
  job_results="$(realpath -e "$deployment/results/$SLURM_JOB_ID")"
  case "$(dirname "$results")" in
    "$job_results"|"$job_results"/smoke-1p3d.*|"$job_results"/concurrent-1p3d.*) ;;
    *) printf 'Use a results directory from this NIXL allocation.\n' >&2; exit 1 ;;
  esac
  [[ "$(basename "$results")" == results.* ]]
  [[ -s "$results/summary.json" || -s "$results/pd/summary.json" ]]
  test -s "$results/build-receipt.json"
  test -d "$root/source/.git"

  printf 'Keeping results at %s\n' "$results"
  du -xhd1 "$root"
  cd /tmp
  exec 9>"$root/.smoke.lock"
  flock -n 9
  rm -rI -- "$root"
  df -h /tmp
)
```

## Bundle staging

If the branch is unpublished or GitHub cloning is unavailable from the GPU node, prepare a fresh bundle from the updated branch on your workstation. You can upload it before allocating GPUs. The bundle and manifest go into `$HOME/es2-upstream-pd-inputs` through the login node. Step 2 clones the bundle into node-local scratch and Step 3 copies the manifest to the shared workspace.

```bash
(
  set -euo pipefail
  umask 077
  stage="$(mktemp -d "${TMPDIR:-/tmp}/es2-upstream-pd.XXXXXX")"
  git bundle create "$stage/source.bundle" evidence_store_2_upstream_pd
  curl -fLsS --retry 3 --max-time 60 'https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json' -o "$stage/manifest.json"
  (
    cd "$stage"
    printf '%s  manifest.json\n' 7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f |
      shasum -a 256 -c -
    shasum -a 256 source.bundle manifest.json > SHA256SUMS
  )
  login="${ES2_SLURM_LOGIN:-nbore@teach-node-09.cs.mcgill.ca}"
  tar -czf - -C "$stage" source.bundle manifest.json SHA256SUMS |
    ssh "$login" '
      set -eu
      umask 077
      inbox="$HOME/es2-upstream-pd-inputs"
      mkdir -p "$inbox"
      upload="$(mktemp -d "$inbox/.incoming.XXXXXX")"
      trap "rm -rf -- \"\$upload\"" EXIT
      tar -xzf - -C "$upload"
      (cd "$upload" && sha256sum -c SHA256SUMS)
      mv -- "$upload/source.bundle" "$upload/manifest.json" "$upload/SHA256SUMS" "$inbox/"
      printf "Verified bundle inbox %s\n" "$inbox"
    '
)
```

After the upload prints `Verified bundle inbox`, run this block in the GPU allocation shell. Verify the upload and export both paths, then return to Step 2.

```bash
(
  set -euo pipefail
  cd "$HOME/es2-upstream-pd-inputs"
  sha256sum -c SHA256SUMS
) &&
  export ES2_PD_SOURCE_BUNDLE="$HOME/es2-upstream-pd-inputs/source.bundle" \
    ES2_PD_MANIFEST="$HOME/es2-upstream-pd-inputs/manifest.json"
```
