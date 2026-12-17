# Test upstream PD with NIXL on Slurm

Follow Steps 1–7 in order to run one prefill worker (P) and three decoders (D0–D2). The upstream vLLM proxy routes decode requests round-robin, and vLLM's `NixlConnector` moves prompt KV over NIXL with the UCX backend. [Pinned NIXL deployment guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md#basic-usage-on-the-same-host)

The smoke test replays five frozen Chat turns from MT-RAG CLAPNQ conversation `1534a095279f2cb888fb0bea17bd70da`. The prompt lengths are **702, 669, 723, 765, and 851 tokens**. The prompts include the prior reference answers and use the archived Qwen3-4B model revision. [Published MT-RAG manifest](https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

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

Run the clone, build, smoke test, and sweep in the same allocation. For a two-GPU run, see [1 prefill and 1 decoder](#1-prefill-and-1-decoder).

## 1. Allocate four GPUs for NIXL

On `teach-node-09`, start or attach to a tmux session.

```bash
tmux new-session -A -s es2-nixl-1p3d /bin/bash -il
```

Inside tmux, load Slurm and check the node. The example requests one GPU for P, one each for D0–D2, and 192 GiB of host memory. Check `RealMemory` and the available resources in the node report.

```bash
module unload slurm 2>/dev/null || true
module load slurm &&
  command -v srun &&
  scontrol -o show node gpu-grad-01 &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=4 -c 16 --mem=192G -t 12:00:00 --pty /bin/bash -l
```

At the `gpu-grad-01` prompt, check the job, four allocated GPUs, and free space. If a four-GPU job is already open, start with these checks and continue to Step 2 in that job.

```bash
printf 'Host %s | job %s | GPUs %s\n' \
  "$(hostname -s)" "${SLURM_JOB_ID:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
export ES2_PD_DECODERS=3
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv
findmnt -T /home/slurm/llminference -no TARGET,FSTYPE,OPTIONS
findmnt -T /tmp -no TARGET,FSTYPE,OPTIONS
df -h /tmp /home/slurm/llminference
```

**Driver preflight.** The pinned runtime uses CUDA 13.2. CUDA 13.x requires NVIDIA driver branch 580 or newer, and CUDA 13.2 ships with an R595 driver. The prior CUDA 13.2 runs on `gpu-grad-01` used driver `595.71.05`. The build script checks the driver before compiling. [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)

Detach with `Ctrl+b`, then `d`. Reattach from `teach-node-09` with `tmux attach-session -t es2-nixl-1p3d`.

## 2. Clone EvidenceStore in the GPU allocation

Run Steps 2–7 on `gpu-grad-01`. Clone the published EvidenceStore branch directly into node-local scratch. The checkout includes the full vLLM and LMCache source trees and the frozen MT-RAG workloads.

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

  remote=https://github.com/Kibnelson/evidence_store_2.git
  if [[ ! -d "$source_dir/.git" ]]; then
    git clone --depth=1 --single-branch --no-tags --branch "$branch" "$remote" "$source_dir"
  fi
  test "$(git -C "$source_dir" branch --show-current)" = "$branch"
  test "$(git -C "$source_dir" remote get-url origin)" = "$remote"
  test -r "$source_dir/scripts/upstream_pd_smoke.sh"

  git -C "$source_dir" log -1 --oneline
  printf 'Job checkout %s\n' "$source_dir"
)
```

Continue when the clone prints `Job checkout` and the commit. The allocation's checkout is reused on retries.

## 3. Stage the frozen prompts

Copy the checked-in smoke manifest to the shared workspace and verify its SHA-256. All three branches carry the same manifest. [Frozen smoke manifest](../workloads/upstream_pd_mtrag_smoke.json)

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  common="$workspace/common"
  source_dir="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl/source"
  if [[ ! -r "$source_dir/workloads/upstream_pd_mtrag_smoke.json" ]]; then
    printf 'Run Step 2 to clone the branch in this allocation.\n' >&2
    exit 1
  fi
  mkdir -p "$common"
  exec 8>"$common/.manifest.lock"
  flock 8

  manifest="$common/manifest.json"
  sha=7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f
  if [[ ! -e "$manifest" ]]; then
    stage="$(mktemp "$common/manifest.XXXXXX")"
    trap 'rm -f -- "$stage"' EXIT
    cp -- "$source_dir/workloads/upstream_pd_mtrag_smoke.json" "$stage"
    printf '%s  %s\n' "$sha" "$stage" | sha256sum -c -
    mv -- "$stage" "$manifest"
  fi
  printf '%s  %s\n' "$sha" "$manifest" | sha256sum -c -
)
```

Continue after `common/manifest.json: OK`. For an optional source audit before the build, run the verifier from the job checkout. It checks the tracked trees and pristine working files against the upstream pins.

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
  ES2_PD_DECODERS="${ES2_PD_DECODERS:-3}" bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
)
```

If the build stops, inspect `build.log` under the job root. If Slurm ends the allocation, check its state from the login node with `sacct -j JOB_ID --format=JobID,State,Elapsed,Timelimit,ReqMem,MaxRSS`. After a timeout, return to Step 1 and build in the new 12-hour allocation. The new job uses fresh local build scratch and reuses the manifest and downloads on shared storage.

### Recover from a full build filesystem

Check both filesystems if CMake reports `No space left on device` while compiling or copying a native extension.

```bash
df -h /tmp /home/slurm/llminference
df -i /tmp /home/slurm/llminference
du -xhd2 "/tmp/$(id -un)/es2-upstream-pd" | sort -hr | head -20
```

Set `ES2_PD_BUILD_TMPDIR` to move build intermediates and editable-wheel staging to a job-specific directory on the shared mount. The checkout, installed native extensions, and virtual environment still need space in node-local `/tmp`. The retry runs the source build again. Shared storage can take longer for compilation.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  results="$workspace/nixl/results/$SLURM_JOB_ID"
  mkdir -p "$results"
  if [[ -s "$root/build.log" ]]; then
    failed_log="$(mktemp "$results/build-failed.XXXXXX")"
    cp -- "$root/build.log" "$failed_log"
    printf 'Saved previous build log at %s\n' "$failed_log"
  fi
  cd "$root/source"
  ES2_PD_DECODERS="${ES2_PD_DECODERS:-3}" \
    ES2_PD_BUILD_TMPDIR="$workspace/nixl/build-tmp/$SLURM_JOB_ID" \
    bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
)
```

Wait for `Runtime ready at .../nixl`. Keep that allocation open and continue to Step 5.

## 5. Run the five-turn smoke test

Use the runtime built in Step 4. The first run may download the pinned model into shared storage. The launcher uses a 2,048-token context, one active sequence per worker, and 90% GPU memory utilization. Four-worker startup uses serial tokenization and one thread each for Rayon, OpenMP, MKL, and OpenBLAS, and disables the optional vLLM usage reporting. [Smoke launcher](../scripts/upstream_pd_smoke.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  manifest="$workspace/common/manifest.json"
  launcher="$root/source/scripts/upstream_pd_smoke.sh"
  if [[ ! -r "$launcher" ]]; then
    printf 'Run Step 2 to clone the branch in this allocation.\n' >&2
    exit 1
  fi
  if [[ ! -s "$manifest" ]]; then
    printf 'Run Step 3 to stage the frozen prompts.\n' >&2
    exit 1
  fi
  if [[ ! -s "$root/runtime-ready" ]]; then
    printf 'Complete Step 4 before starting the smoke test.\n' >&2
    exit 1
  fi

  results="$workspace/nixl/results/$SLURM_JOB_ID"
  mkdir -p "$results"
  smoke="$(mktemp -d "$results/smoke-1p3d.XXXXXX")"
  ES2_PD_DECODERS=3 ES2_PD_GPU_MEMORY_UTILIZATION=0.90 \
    bash "$launcher" "$manifest" "$root" "$smoke"
)
```

Wait for `Upstream PD smoke passed`. The printed attempt contains `pd/summary.json` with five verified turns and native NIXL counters for D0–D2. Continue to Step 6 after that result appears.

## 6. Run 5, 10, and 20 concurrent conversations

Each load level starts fresh workers with a 4,096-token context and the default vLLM scheduler limits. Conversations start together and send their turns in order. The three cohorts verify 34, 69, and 147 turns, respectively. [Frozen MT-RAG cohort](../workloads/upstream_pd_clapnq_25.json.gz) · [IBM MT-RAG benchmark](https://github.com/IBM/mt-rag-benchmark/tree/e0970de1b1207c2a9506adf238e6e1a22037e38a) · [CLAPNQ dataset](https://huggingface.co/datasets/PrimeQA/clapnq)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  export ES2_PD_DECODERS=3 ES2_PD_GPU_MEMORY_UTILIZATION=0.90
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  results="$workspace/nixl/results/$SLURM_JOB_ID"
  if ! compgen -G "$results/smoke-1p3d.*/results.*/pd/summary.json" >/dev/null; then
    printf 'Complete Step 5 in this allocation before starting the sweep.\n' >&2
    exit 1
  fi

  campaign="$(mktemp -d "$results/concurrent-1p3d.XXXXXX")"
  printf 'NIXL campaign %s\n' "$campaign"
  for count in 5 10 20; do
    bash "$root/source/scripts/upstream_pd_smoke.sh" "$workspace/common/manifest.json" \
      "$root" "$campaign" --concurrent "$count"
  done
)
```

Expect one `Upstream PD replay passed` message for each cohort. Each attempt keeps its `pd/summary.json` and raw metrics under the printed campaign directory.

## 7. Review the results and release the allocation

Paste an attempt directory printed by the launcher. It ends in `results.*` under the smoke or campaign directory and is already on shared storage.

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

- Review the smoke's five verified turns and the sweep's 34, 69, and 147 turns. Each decoder must record positive NIXL bytes and transfers with zero failures. The native completion counts across D0–D2 must sum to the verified turns.
- Check `source-commit.txt` and `launcher-commit.txt` for the same EvidenceStore commit. The build receipt records the upstream pins, package versions, and runtime used.
- Read `pd/native-metrics.jsonl.gz` for the sampled vLLM metrics and `pd/` for per-worker logs, final metric snapshots, and per-turn responses.

| Native metric | What it shows |
| --- | --- |
| `vllm:num_requests_running` | Requests in execution batches. |
| `vllm:num_requests_waiting` and `vllm:num_requests_waiting_by_reason` | Queue depth and the split between capacity and deferred work. |
| `vllm:request_queue_time_seconds` | Queue time, including waits between scrapes. |
| `vllm:kv_cache_usage_perc` | KV cache usage as a fraction of capacity. |
| `vllm:num_requests_kv_fetch_by_stage` | The decode worker's outstanding KV loads by stage. |

If a check fails, inspect the logs, responses, and metrics. The launcher creates a fresh attempt on retry. To compare deployments, pass the NIXL campaign directory as `--nixl` to the report generator in the P2P checkout along with the matched MP and P2P campaigns. [Three-way comparison instructions](https://github.com/Kibnelson/evidence_store_2/blob/evidence_store_2_upstream_pd_p2p/docs/upstream-pd-mtrag-runbook.md#9-compare-the-three-branch-runs)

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

## 1 prefill and 1 decoder

For the two-GPU baseline, use the Step 1 allocation command with `--gpus=2 --mem=48G`. Export `ES2_PD_DECODERS=1` in the GPU shell and follow Steps 2–4. Use the following commands for the smoke and load tests.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  export ES2_PD_DECODERS=1
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  manifest="$workspace/common/manifest.json"
  results="$workspace/nixl/results/$SLURM_JOB_ID"
  launcher="$root/source/scripts/upstream_pd_smoke.sh"
  bash "$launcher" "$manifest" "$root" "$results"

  for count in 5 10 20 25; do
    bash "$launcher" "$manifest" "$root" "$results" --concurrent "$count"
  done
)
```

For a serial replay, pass `--conversations 20` to the same launcher after the smoke. That run records cumulative checkpoints at 5, 10, 15, and 20 conversations. Pass a smaller checkpoint to stop early. Read the flat `summary.json` in the attempt directory. The two-GPU smoke records `cold_turn_nixl_delta`. [Serial cohort](../workloads/upstream_pd_clapnq_20.json.gz)
