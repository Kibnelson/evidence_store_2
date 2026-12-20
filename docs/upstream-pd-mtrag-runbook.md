# Test upstream PD with shared LMCache MP on Slurm

> **GPU validation pending for Shared MP.** The `vllm-router==0.1.17` round-robin launcher passed checks with mock workers. This branch still needs its first end-to-end GPU test with the standalone router. Run the [GPU smoke test in Step 5](#5-run-the-five-turn-smoke-test) after building the runtime.
>
> **Working reference.** Per-engine MP job 33018 passed the 1P+3D GPU smoke test and the 5-, 10-, and 20-conversation runs on `gpu-grad-01` with the same router version and policy. That validation covers Per-engine MP. [Job 33018 results and router receipt](https://github.com/Kibnelson/evidence_store_2/blob/b32517d5359882812960f8b5cdb89df920591eb4/reports/upstream-pd/mp-per-engine-1p3d-33018/README.md)

Run one prefill worker and one or three decode workers. Every worker uses `LMCacheMPConnector` with the same node-local 8 GiB LMCache server for CPU offload and prefix reuse. Standalone `vllm-router` runs in PD mode with explicit `--policy round_robin`, and `MultiConnector` uses NIXL for the current request’s handoff. [Pinned LMCache MP deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/deployment.rst#L121-L127) · [vLLM Router PD guide](https://github.com/vllm-project/router#prefill-decode-disaggregation)

All three smoke tests replay the same five frozen Chat turns from MT-RAG CLAPNQ conversation `1534a095279f2cb888fb0bea17bd70da`. The prompt lengths are **702, 669, 723, 765, and 851 tokens**. The prompts include the prior reference answers and use the archived Qwen3-4B model revision. [Published MT-RAG manifest](https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

## Published reports

Open a Slurm job report to find its measurements, evidence links, and archive. Jobs 32114, 32128, 32143, 31883, 31926, and 32099 used vLLM's example proxy.

| Deployment | 1P+3D | 1P+1D |
| --- | --- | --- |
| NIXL-only | [Job 32114](https://github.com/Kibnelson/evidence_store_2/blob/75c8a95345d659f7fee75048e6d2b56349363373/reports/upstream-pd/nixl-1p3d-32114/README.md) | [Job 31883](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/README.md) |
| Shared LMCache MP | [Job 32128](https://github.com/Kibnelson/evidence_store_2/blob/80c69542c18032375545e0466a02b1b15c38dd5f/reports/upstream-pd/mp-1p3d-32128/README.md) | [Job 31926](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/README.md) |
| Per-engine LMCache MP, standalone router | [Job 33018](https://github.com/Kibnelson/evidence_store_2/blob/b32517d5359882812960f8b5cdb89df920591eb4/reports/upstream-pd/mp-per-engine-1p3d-33018/README.md) | — |
| LMCache P2P | [Job 32143](https://github.com/Kibnelson/evidence_store_2/blob/df60891fb4b90b76859f0560e2d37d8a31c16c3d/reports/upstream-pd/p2p-1p3d-32143/README.md) | [Job 32099](https://github.com/Kibnelson/evidence_store_2/blob/4d28a419b8223ca0f47c2fa7519b1a7ab65fc63c/reports/upstream-pd/p2p-concurrent-32099/README.md) |

### Comparisons

- Jobs `32114`, `32128`, and `32143` used their individual deployment branches. [Three-way 1P+3D comparison](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/pd-1p3d-compare-32114-32128-32143.md)
- Job `32101` used one shared source build for its three deployment modes. [Earlier 1P+3D comparison](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/pd-1p3d-32101/README.md) · [Earlier P2P report](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/pd-1p3d-32101/p2p.md)
- Jobs `32101` and `32143` ran P2P on the same four GPUs with the same upstream source pins. [P2P repeat comparison](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/p2p-repeat-32101-32143.md)
- Jobs `31883`, `31926`, and `32099` used two GPUs. [Three-way 1P+1D metrics](https://github.com/Kibnelson/evidence_store_2/blob/4d28a419b8223ca0f47c2fa7519b1a7ab65fc63c/reports/upstream-pd/p2p-concurrent-32099/native-metrics.md) · [Shared MP versus NIXL-only](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/native-metrics.md)

## Workspace layout

The checkout, installed extensions, build receipts, and Python environment live on the GPU node for this Slurm allocation.

```text
/tmp/<user>/es2-upstream-pd/<job>/<deployment>/
  source/             EvidenceStore checkout with both upstream source trees
  build.log           build output
  build-receipt.json  runtime and source provenance
  runtime-ready       project commit for this runtime
```

The shared filesystem holds package and model downloads, build intermediates, and results.

```text
/home/slurm/llminference/<user>/es2-upstream-pd/
  common/              frozen manifest, model and package downloads
  nixl/results/<job>/  NIXL-only results
  mp/build-tmp/<job>/  build intermediates and wheel staging
  mp/results/<job>/    shared LMCache MP results
  p2p/results/<job>/   LMCache peer-to-peer results
```

Each deployment uses its own checkout and runtime. Run the build and smoke test in the same allocation.

## 1. Start tmux and allocate the GPUs

On `teach-node-09`, start or attach to a tmux session.

```bash
tmux new-session -A -s es2-upstream-pd-mp /bin/bash -il
```

Inside tmux, load Slurm and check the node. The example requests four GPUs and 192 GiB of host memory for P, D0, D1, and D2. For a 1P+1D run, request `--gpus=2` and `--mem=48G` and use `ES2_PD_DECODERS=1` in the GPU shell.

```bash
module unload slurm 2>/dev/null || true
module load slurm &&
  command -v srun &&
  scontrol -o show node gpu-grad-01 &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=4 -c 16 --mem=192G -t 12:00:00 --pty /bin/bash -l
```

At the `gpu-grad-01` prompt, select the decoder count and check the allocation, driver, and filesystems. Keep the same `ES2_PD_DECODERS` setting for the build, smoke, and sweep.

```bash
export ES2_PD_DECODERS=3
printf 'Host %s | job %s | GPUs %s\n' \
  "$(hostname -s)" "${SLURM_JOB_ID:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv
findmnt --mountpoint /home/slurm/llminference -no TARGET,FSTYPE,OPTIONS
findmnt -T /tmp -no TARGET,FSTYPE,OPTIONS
df -h /tmp /home/slurm/llminference
```

**Driver preflight.** The pinned runtime uses CUDA 13.2. CUDA 13.x requires NVIDIA driver branch 580 or newer, and CUDA 13.2 ships with an R595 driver. The prior CUDA 13.2 runs on `gpu-grad-01` used driver `595.71.05`. The build script checks the driver before compiling. [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)

Detach with `Ctrl+b`, then `d`. Reattach from `teach-node-09` with `tmux attach-session -t es2-upstream-pd-mp`.

## 2. Clone EvidenceStore in the GPU allocation

Run Steps 2–5 on `gpu-grad-01`. Clone the published EvidenceStore branch directly into node-local scratch. The checkout includes the full vLLM and LMCache source trees and the frozen MT-RAG workloads.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01

  branch=evidence_store_2_upstream_pd_mp
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp"
  source_dir="$root/source"
  mkdir -p "$root"
  exec 9>"$root/.smoke.lock"
  flock -n 9
  options="$(findmnt -T "$root" -no OPTIONS)"
  case ",$options," in
    *,noexec,*) printf 'The job filesystem must allow execution.\n' >&2; exit 1 ;;
  esac

  remote=https://github.com/Kibnelson/evidence_store_2.git
  refs="$(git ls-remote --exit-code "$remote" "refs/heads/$branch")"
  read -r expected _ <<< "$refs"
  [[ "$expected" =~ ^[0-9a-f]{40}$ ]]
  if [[ ! -d "$source_dir/.git" ]]; then
    git clone --depth=1 --single-branch --no-tags --branch "$branch" "$remote" "$source_dir"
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

Copy the checked-in smoke manifest to the shared workspace and verify its SHA-256. All three branches carry the same manifest. [Frozen smoke manifest](../workloads/upstream_pd_mtrag_smoke.json)

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  common="$workspace/common"
  source_dir="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp/source"
  findmnt --mountpoint /home/slurm/llminference -no TARGET,FSTYPE,OPTIONS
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

For an optional source audit before the build, run the verifier from the job checkout. It checks the tracked trees and pristine working files against the upstream pins.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  cd "/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp/source"
  bash scripts/upstream_pd_sources.sh verify
)
```

## 4. Build the runtime from source

The build compiles vLLM and LMCache from the tracked job checkout and installs `vllm-router==0.1.17` in the job virtual environment. It uses `uv`, GCC and G++ 13 or newer, CUDA 13.2 build dependencies, and network access for packages and pinned native dependencies. Step 4 puts temporary build intermediates and wheel staging under `/home/slurm/llminference`. The checkout, installed native extensions, and virtual environment still need node-local `/tmp` space. A successful build writes `runtime-ready` and `build-receipt.json`. [Build script](../scripts/upstream_pd_build.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp"
  options="$(findmnt --mountpoint /home/slurm/llminference -no OPTIONS)"
  case ",$options," in
    *,ro,*|*,noexec,*) printf 'Shared build scratch must be writable and allow execution.\n' >&2; exit 1 ;;
  esac
  cd "$root/source"
  ES2_PD_BUILD_TMPDIR="$workspace/mp/build-tmp/$SLURM_JOB_ID" \
    bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
)
```

If the build reports `No space left on device`, check available bytes and inodes with `df -h /tmp /home/slurm/llminference` and `df -i /tmp /home/slurm/llminference`. Inspect `build.log` under the job root. If Slurm ends the allocation, check its state from the login node with `sacct -j JOB_ID --format=JobID,State,Elapsed,Timelimit,ReqMem,MaxRSS`. After a timeout, start a new 12-hour allocation and repeat Steps 2 through 4. The new job uses fresh build directories and reuses the manifest and downloads on shared storage.

Once the build succeeds, keep the allocation open for the smoke test. A subsequent campaign in the same allocation can reuse the built runtime.

## 5. Run the five-turn smoke test

The smoke starts one 8 GiB LMCache server and the requested workers. It seeds the first prompt on P and verifies that a cold decode GPU restores the matching KV from shared CPU. With three decoders, this direct probe targets D0. Fresh workers and a fresh cache then replay all five frozen turns through `vllm-router`. The router waits for P and every decoder to be healthy. The 1P+3D smoke verifies a 2 / 2 / 1 completion split and NIXL transfers on D0, D1, and D2. The first start may download the pinned model to `common/`. The smoke defaults to 90% GPU memory utilization and one active sequence per worker. Set `ES2_PD_GPU_MEMORY_UTILIZATION` if the allocation needs a different GPU memory budget, or `ES2_PD_PORT_BASE` if the default loopback range is busy. [Smoke launcher](../scripts/upstream_pd_smoke.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/mp"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp"
  cd "$root/source"
  bash scripts/upstream_pd_smoke.sh "$workspace/common/manifest.json" "$root" \
    "$deployment/results/$SLURM_JOB_ID"
)
```

## 6. Run 5, 10, and 20 concurrent conversations

Each load level submits the first turn of all its conversations together. Each conversation sends its next turn after its previous response. The three levels contain 34, 69, and 147 turns from the same frozen Chat cohort used for the NIXL-only baseline. Each level starts fresh vLLM workers, one shared LMCache CPU server, and a new round-robin router. The workers use a 4,096-token context and vLLM's default scheduler limits. LMCache uses an 8 GiB total budget and 256-token chunks. In the four-GPU case, the launcher defaults to serial tokenization and one thread each for Rayon, OpenMP, MKL, and OpenBLAS. It disables optional vLLM usage reporting. [Frozen cohort](../workloads/upstream_pd_clapnq_25.json.gz) · [NIXL-only baseline](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/README.md)

Run in the same allocation after both smoke phases in Step 5 pass. Use the launcher and runtime from this branch checkout. Both commits are recorded in the results.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp"
  launcher="$root/source"
  results_dir="$workspace/mp/results/$SLURM_JOB_ID"
  mkdir -p "$results_dir"
  campaign="$(mktemp -d "$results_dir/concurrent.XXXXXX")"
  printf 'Campaign directory %s\n' "$campaign"

  for count in 5 10 20; do
    printf '\nRunning %s concurrent conversations\n' "$count"
    bash "$launcher/scripts/upstream_pd_smoke.sh" "$workspace/common/manifest.json" \
      "$root" "$campaign" --concurrent "$count"
  done

  "$root/venv/bin/python" -B "$launcher/scripts/upstream_pd_mp_report.py" \
    "$campaign" --output "$campaign/README.md"
  cat "$campaign/README.md"
)
```

- Each `results.*/pd` contains the native Prometheus scrapes from P, every decoder, and the one shared LMCache server. `native-metrics.jsonl.gz` stores the time series, and `*-before.prom` and `*-after.prom` retain the endpoint snapshots. Compare queue depth, queue time, and GPU KV usage by worker. `topology.tsv` records the GPU and shared cache endpoint for each worker. In 1P+3D, `summary.json` reports native completed requests and NIXL transfers, bytes, and failures per decoder.
- Shared LMCache metrics show tokens requested and found, chunks committed to CPU, chunks restored to a GPU, and peak CPU cache occupancy. A token found during lookup can still be supplied by another connector. The loaded-chunk counter records actual restores. [Pinned LMCache metric definitions](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/observability/metrics.rst)
- Both connectors can check a request. The first connector with a match supplies the external KV. NIXL is first on D, and LMCache can supply a match when NIXL offers no tokens. The cache-only probe in Step 5 independently verifies cross-engine reuse from shared CPU. [Pinned vLLM connector selection](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py#L492-L539)
- To build a side-by-side report, add `--nixl` with the NIXL-only campaign directory. Match the topology, router version, routing policy, model, and prompt receipts to isolate cache differences. The archived NIXL run in this section used 1P+1D and vLLM's example proxy. The report identifies differences in router implementation or version. Add `--cache-probe` with the path to Step 5's `cache-probe/summary.json` to include the direct cross-engine reuse measurement. The report script also runs on a workstation with Python 3.10 or newer. [Report script](../scripts/upstream_pd_mp_report.py)

## 7. Review the results

For the concurrent campaign, read `README.md` from the campaign directory printed in Step 6. To review the original smoke, paste its results directory below. Both are already on the shared filesystem.

```bash
read -r -p 'Results directory: ' results
cat "$results/cache-probe/summary.json" "$results/pd/summary.json"
cat "$results/source-commit.txt" "$results/launcher-commit.txt" "$results/upstream-pins.tsv" "$results/gpus.csv"
cat "$results/build-receipt.json"
cat "$results/pd/router.json"
```

- The cache probe stores the first prompt through engine A. A cold engine B loads matching KV from the shared LMCache server into its GPU. B has zero GPU prefix hits, at least 512 LMCache hit tokens, and the same generated token IDs as A.
- Fresh workers replay all five turns. The 1P+1D smoke verifies positive NIXL bytes and transfers with zero failures on the first turn. The 1P+3D smoke checks positive NIXL traffic on all decoders and a 2 / 2 / 1 completion split.
- The build receipt records the project commit, source pins, and installed router version. `pd/router.json` records the round-robin command and readiness, and `pd/router.log` records startup and runtime messages.

If a check fails, inspect the logs and metrics in this results directory. Rerun Step 5 after addressing a serving or replay issue.

## 8. Publish the report to GitHub and verify a fresh pull

For 1P + 3D, run this block in the GPU shell after the sweep completes. It uses `$SLURM_JOB_ID` to find the completed smoke attempt and 5-, 10-, and 20-conversation campaign on `/home/slurm/llminference`. From a different shell with the shared mount, set `ES2_PD_RESULTS_JOB` to the completed job ID first. The packager checks the build, router, launcher and prompt receipts, the direct shared-cache probe, shared LMCache metrics, and each decoder's NIXL counters. It produces a readable report, summary JSONs, and a checksummed archive of the raw evidence. The push uses your GitHub SSH credentials.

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
  job_results="$workspace/mp/results/$job"
  github=https://github.com/Kibnelson/evidence_store_2.git
  push_url=git@github.com:Kibnelson/evidence_store_2.git
  branch="results/upstream-pd-mp-1p3d-$job"
  ref="refs/heads/$branch"
  report="reports/upstream-pd/mp-1p3d-$job"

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

  stage="$(mktemp -d "$workspace/mp/publish-$job.XXXXXX")"
  repo="$stage/source"
  git clone --depth=1 --filter=blob:none --no-tags --single-branch --sparse \
    --branch evidence_store_2_upstream_pd_mp "$github" "$repo"
  git -C "$repo" sparse-checkout set --cone scripts third_party/upstream "$report"
  git -C "$repo" switch -c "$branch"
  python3 -B "$repo/scripts/upstream_pd_mp_results.py" \
    --results-dir "$job_results" "$repo/$report" "$job"
  (cd "$repo/$report" && sha256sum -c SHA256SUMS)
  git -C "$repo" add -- "$report"
  git -C "$repo" diff --cached --check
  git -C "$repo" commit -m "Archive shared MP 1P + 3D results for job $job"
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
  branch="results/upstream-pd-mp-1p3d-$job"
  report="reports/upstream-pd/mp-1p3d-$job"
  checkout="mp-1p3d-$job-git"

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

To also remove this job's Slurm-side result copies, run `export ES2_PD_RECLAIM_RESULTS=1` before the block. The published archive contains the direct shared-cache probe, the verified smoke, and the sweep. Check the shared results directory first for any other attempts you want to keep. Review the printed paths before confirming.

```bash
(
  set -euo pipefail
  job="${SLURM_JOB_ID:?Run inside the completed GPU allocation}"
  [[ "$job" =~ ^[0-9]+$ ]]
  test "$(hostname -s)" = gpu-grad-01
  mountpoint -q /home/slurm/llminference
  github=https://github.com/Kibnelson/evidence_store_2.git
  ref="refs/heads/results/upstream-pd-mp-1p3d-$job"
  if ! published="$(git ls-remote --refs --exit-code "$github" "$ref")"; then
    printf 'Publish and verify job %s in Step 8 before reclaiming it.\n' "$job" >&2
    exit 1
  fi
  printf 'Published evidence %s\n' "$published"

  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/mp"
  root="/tmp/$(id -un)/es2-upstream-pd/$job/mp"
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

Run `exit` from the GPU shell after reclaiming the files. For the next branch-native benchmark, use a new allocation and follow the [four-GPU P2P runbook](https://github.com/Kibnelson/evidence_store_2/blob/evidence_store_2_upstream_pd_p2p/docs/upstream-pd-mtrag-runbook.md#8-run-p2p-with-one-prefill-and-three-decode-workers).
