# Test upstream PD with NIXL on Slurm

> **GPU validation pending for NIXL-only.** The `vllm-router==0.1.17` round-robin launcher passed checks with mock workers. This branch still needs its first end-to-end GPU test with the standalone router. Run the [GPU smoke test in Step 5](#5-run-the-five-turn-smoke-test) after building the runtime.
>
> **Working reference.** Per-engine MP job 33018 passed the 1P+3D GPU smoke test and the 5-, 10-, and 20-conversation runs on `gpu-grad-01` with the same router version and policy. That validation covers Per-engine MP. [Job 33018 results and router receipt](https://github.com/Kibnelson/evidence_store_2/blob/b32517d5359882812960f8b5cdb89df920591eb4/reports/upstream-pd/mp-per-engine-1p3d-33018/README.md)

Follow Steps 1–9 in order to run one prefill worker (P) and three decoders (D0–D2), review the run, and publish its evidence. Standalone `vllm-router==0.1.17` routes decode requests with `--policy round_robin`, and vLLM's `NixlConnector` moves prompt KV over NIXL with the UCX backend. [Pinned NIXL deployment guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md#basic-usage-on-the-same-host)

The smoke test replays five frozen Chat turns from MT-RAG CLAPNQ conversation `1534a095279f2cb888fb0bea17bd70da`. The prompt lengths are **702, 669, 723, 765, and 851 tokens**. The prompts include the prior reference answers and use the archived Qwen3-4B model revision. [Published MT-RAG manifest](https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

## Published reports

Open the report for a Slurm job to find its measurements, evidence links, and archive. The 1P+3D column lists the runs built and launched from each deployment's own branch. The jobs in the table used vLLM's example proxy.

| Deployment | 1P+3D | 1P+1D |
| --- | --- | --- |
| NIXL-only | [Job 32114](https://github.com/Kibnelson/evidence_store_2/blob/75c8a95345d659f7fee75048e6d2b56349363373/reports/upstream-pd/nixl-1p3d-32114/README.md) | [Job 31883](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/README.md) |
| Shared LMCache MP | [Job 32128](https://github.com/Kibnelson/evidence_store_2/blob/80c69542c18032375545e0466a02b1b15c38dd5f/reports/upstream-pd/mp-1p3d-32128/README.md) | [Job 31926](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/README.md) |
| LMCache P2P | [Job 32143](https://github.com/Kibnelson/evidence_store_2/blob/df60891fb4b90b76859f0560e2d37d8a31c16c3d/reports/upstream-pd/p2p-1p3d-32143/README.md) | [Job 32099](https://github.com/Kibnelson/evidence_store_2/blob/4d28a419b8223ca0f47c2fa7519b1a7ab65fc63c/reports/upstream-pd/p2p-concurrent-32099/README.md) |

### Comparisons

- Jobs `32114`, `32128`, and `32143` used their individual deployment branches. [Three-way 1P+3D comparison](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/pd-1p3d-compare-32114-32128-32143.md)
- Job `32101` used one shared source build for its three deployment modes. [Earlier 1P+3D comparison](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/pd-1p3d-32101/README.md) · [Earlier P2P report](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/pd-1p3d-32101/p2p.md)
- Jobs `32101` and `32143` ran P2P on the same four GPUs with the same upstream source pins. [P2P repeat comparison](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/p2p-repeat-32101-32143.md)
- Jobs `31883`, `31926`, and `32099` used two GPUs. [Three-way 1P+1D metrics](https://github.com/Kibnelson/evidence_store_2/blob/4d28a419b8223ca0f47c2fa7519b1a7ab65fc63c/reports/upstream-pd/p2p-concurrent-32099/native-metrics.md) · [Shared MP versus NIXL-only](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/native-metrics.md)

## Workspace layout

The checkout, installed runtime, and build log live on the GPU node for this Slurm allocation.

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
  nixl/build-tmp/<job>/ NIXL compilation and editable-wheel staging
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

The build compiles vLLM from the job checkout and installs the pinned vLLM Router wheel. Compilation intermediates and editable-wheel staging use a job-specific directory on `/home/slurm/llminference`. The checkout, virtual environment, and installed native extensions still require space in node-local `/tmp`. The build needs `uv`, GCC and G++ 13 or newer, and network access for packages and pinned native dependencies. It installs CUDA 13.2 into the job environment and supplies the linker names for the CUDA runtime and NVRTC libraries. A successful build writes `runtime-ready` and `build-receipt.json`. [Build script](../scripts/upstream_pd_build.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/nixl"
  if ! mountpoint -q /home/slurm/llminference; then
    printf 'Shared build storage at /home/slurm/llminference is unavailable.\n' >&2
    exit 1
  fi
  cd "$root/source"
  if [[ -s "$root/build.log" && ! -s "$root/runtime-ready" ]]; then
    results="$workspace/nixl/results/$SLURM_JOB_ID"
    mkdir -p "$results"
    failed_log="$(mktemp "$results/build-failed.XXXXXX")"
    cp -- "$root/build.log" "$failed_log"
    printf 'Saved previous build log at %s\n' "$failed_log"
  fi
  ES2_PD_DECODERS="${ES2_PD_DECODERS:-3}" \
    ES2_PD_BUILD_TMPDIR="$workspace/nixl/build-tmp/$SLURM_JOB_ID" \
    bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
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

If space is available on both filesystems, rerun the Step 4 block. It saves the failed build log to the shared results directory before starting the source build again.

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

Wait for `Upstream PD smoke passed`. The printed attempt contains `pd/summary.json` with five verified turns, a 2/2/1 split across D0–D2 in any order, and native NIXL counters for each decoder. The launcher waits for all four workers before sending the first request. Continue to Step 6 after the smoke passes.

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

## 7. Review the results

Paste an attempt directory printed by the launcher. It ends in `results.*` under the smoke or campaign directory and is already on shared storage.

```bash
read -r -p 'Results directory: ' results
if [[ -f "$results/pd/summary.json" ]]; then
  cat "$results/pd/summary.json"
  router="$results/pd/router.json"
else
  cat "$results/summary.json"
  router="$results/router.json"
fi
if [[ -f "$router" ]]; then cat "$router"; fi
cat "$results/source-commit.txt" "$results/launcher-commit.txt" "$results/upstream-pins.tsv" "$results/gpus.csv"
cat "$results/build-receipt.json"
```

- Review the smoke's five verified turns and the sweep's 34, 69, and 147 turns. Each decoder must record positive NIXL bytes and transfers with zero failures. The native completion counts across D0–D2 must sum to the verified turns and differ by at most one.
- Check `pd/router.json` for the release, explicit round-robin policy, and healthy worker counts. The router writes its log to `pd/router.log`. Two-GPU attempts keep these files directly in the attempt directory.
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

## 8. Publish the report to GitHub and verify a fresh pull

Run this block in the GPU shell after the sweep completes. It uses `$SLURM_JOB_ID` to find the completed smoke attempt and 5-, 10-, and 20-conversation campaign on `/home/slurm/llminference`. From a different shell with the shared mount, set `ES2_PD_RESULTS_JOB` to the completed job ID first. The packager checks the build and launcher receipts, router evidence, prompt receipts, per-decoder completions, and transfer counters. It produces a readable report, summary JSONs, and a checksummed archive of the raw evidence. The push uses your GitHub SSH credentials.

```bash
(
  set -euo pipefail
  umask 077
  job="${ES2_PD_RESULTS_JOB:-${SLURM_JOB_ID:-}}"
  if [[ ! "$job" =~ ^[0-9]+$ ]]; then
    printf 'Run inside the completed allocation or set ES2_PD_RESULTS_JOB to its job ID.\n' >&2
    exit 1
  fi

  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  job_results="$workspace/nixl/results/$job"
  github=https://github.com/Kibnelson/evidence_store_2.git
  push_url=git@github.com:Kibnelson/evidence_store_2.git
  branch="results/upstream-pd-nixl-1p3d-$job"
  ref="refs/heads/$branch"
  report="reports/upstream-pd/nixl-1p3d-$job"

  existing="$(git ls-remote --refs "$github" "$ref")"
  if [[ -n "$existing" ]]; then
    printf 'Results branch already published at %s\n' "$existing"
    printf 'Use the GitHub readback below.\n'
    exit 0
  fi
  if [[ ! -d "$job_results" ]]; then
    printf 'Results directory is unavailable at %s\n' "$job_results" >&2
    exit 1
  fi

  stage="$(mktemp -d "$workspace/nixl/publish-$job.XXXXXX")"
  repo="$stage/source"
  git clone --depth=1 --filter=blob:none --no-tags --single-branch --sparse \
    --branch evidence_store_2_upstream_pd "$github" "$repo"
  git -C "$repo" sparse-checkout set --cone scripts third_party/upstream "$report"
  git -C "$repo" switch -c "$branch"
  python3 -B "$repo/scripts/upstream_pd_nixl_results.py" \
    --results-dir "$job_results" "$repo/$report" "$job"
  (cd "$repo/$report" && sha256sum -c SHA256SUMS)
  git -C "$repo" add -- "$report"
  git -C "$repo" diff --cached --check
  git -C "$repo" commit -m "Archive NIXL 1P + 3D results for job $job"
  commit="$(git -C "$repo" rev-parse HEAD)"
  printf 'Git publication checkout %s\n' "$repo"
  git -C "$repo" push "$push_url" "HEAD:$ref"
  read -r published _ <<< "$(git ls-remote --refs --exit-code "$github" "$ref")"
  test "$published" = "$commit"
  printf 'Published %s at %s\n' "$branch" "$published"
)
```

On a workstation, enter the job ID and the full commit printed by the publisher. Run this in the directory where you want the review checkout. Repeat the same block to pull updates into that checkout. `README.md` links the summaries and shows how to extract the raw evidence.

```bash
(
  set -euo pipefail
  read -r -p 'Slurm job ID: ' job
  read -r -p 'Published Git commit: ' commit
  [[ "$job" =~ ^[0-9]+$ && "$commit" =~ ^[0-9a-f]{40}$ ]]
  github=https://github.com/Kibnelson/evidence_store_2.git
  branch="results/upstream-pd-nixl-1p3d-$job"
  report="reports/upstream-pd/nixl-1p3d-$job"
  checkout="nixl-1p3d-$job-git"

  if [[ ! -d "$checkout/.git" ]]; then
    git clone --depth=1 --filter=blob:none --no-tags --single-branch --sparse \
      --branch "$branch" "$github" "$checkout"
  else
    test "$(git -C "$checkout" remote get-url origin)" = "$github"
    test "$(git -C "$checkout" branch --show-current)" = "$branch"
    git -C "$checkout" pull --ff-only
  fi
  test "$(git -C "$checkout" rev-parse HEAD)" = "$commit"
  git -C "$checkout" sparse-checkout set --cone "$report"
  cd "$checkout/$report"
  if command -v sha256sum >/dev/null; then
    sha256sum -c SHA256SUMS
  else
    shasum -a 256 -c SHA256SUMS
  fi
  printf 'Verified report %s/README.md\n' "$PWD"
)
```

## 9. Reclaim the job files and release the allocation

After the Step 8 GitHub readback passes, run this block in the completed four-GPU allocation. It checks the published results branch and lists this job's checkout and runtime, shared build scratch, and publication checkouts. Type `yes` once to remove every listed path, including write-protected files inside those paths.

To also remove this job's Slurm-side result copies, run `export ES2_PD_RECLAIM_RESULTS=1` before the block. The published archive contains the verified smoke and sweep. Check the shared results directory first for any other attempts you want to keep. Review the printed paths before confirming.

```bash
(
  set -euo pipefail
  job="${SLURM_JOB_ID:?Run inside the completed GPU allocation}"
  [[ "$job" =~ ^[0-9]+$ ]]
  test "$(hostname -s)" = gpu-grad-01
  mountpoint -q /home/slurm/llminference
  github=https://github.com/Kibnelson/evidence_store_2.git
  ref="refs/heads/results/upstream-pd-nixl-1p3d-$job"
  if ! published="$(git ls-remote --refs --exit-code "$github" "$ref")"; then
    printf 'Publish and verify job %s in Step 8 before reclaiming it.\n' "$job" >&2
    exit 1
  fi
  printf 'Published evidence %s\n' "$published"

  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/nixl"
  root="/tmp/$(id -un)/es2-upstream-pd/$job/nixl"
  if [[ -d "$root" ]]; then
    exec 9>"$root/.smoke.lock"
    flock -n 9
  fi

  shopt -s nullglob
  candidates=("$root" "$deployment/build-tmp/$job" "$deployment"/publish-"$job".*)
  if [[ "${ES2_PD_RECLAIM_RESULTS:-0}" == 1 ]]; then
    candidates+=("$deployment/results/$job")
  fi
  targets=()
  for path in "${candidates[@]}"; do
    if [[ -e "$path" ]]; then
      targets+=("$path")
    fi
  done
  if (( ${#targets[@]} == 0 )); then
    printf 'Job %s files have already been reclaimed.\n' "$job"
    exit 0
  fi

  du -shx -- "${targets[@]}"
  if ! read -r -p "Type yes to remove all listed paths for job $job: " confirm || [[ "$confirm" != yes ]]; then
    printf 'Cleanup canceled.\n'
    exit 0
  fi
  cd /tmp
  rm -rf --one-file-system -- "${targets[@]}"
  df -h /tmp /home/slurm/llminference
)
```

Run `exit` from the GPU shell after reclaiming the files. Start Step 1 of the [shared MP runbook](https://github.com/Kibnelson/evidence_store_2/blob/evidence_store_2_upstream_pd_mp/docs/upstream-pd-mtrag-runbook.md#1-start-tmux-and-allocate-the-gpus) in a new allocation. MP builds its own checkout and runtime and uses the model and package downloads in `common/`.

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
