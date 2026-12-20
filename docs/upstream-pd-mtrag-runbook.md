# Test upstream PD with one LMCache MP server per worker

Run one prefill worker and three decode workers. Each worker connects to its own node-local 2 GiB LMCache MP server, for 8 GiB of RAM across the four servers. The caches are independent. Each serves its own worker's offload and prefix reuse. Every worker uses `MultiConnector` with `NixlConnector` for the current request's handoff and `LMCacheMPConnector` for cross-request reuse. Standalone `vllm-router` fronts the workers with `--vllm-pd-disaggregation` and `--policy round_robin`. It routes requests to P and rotates among D0–D2. [Pinned LMCache PD guide](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst#L20-L48) · [vLLM Router PD guide](https://github.com/vllm-project/router#prefill-decode-disaggregation)

The smoke replays the same five frozen Chat turns as the other deployments, from MT-RAG CLAPNQ conversation `1534a095279f2cb888fb0bea17bd70da`. The prompt lengths are **702, 669, 723, 765, and 851 tokens**. The prompts include the prior reference answers and use the archived Qwen3-4B model revision. [Published MT-RAG manifest](https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

## Published reports

Open the report for a Slurm job to find its measurements, evidence links, and archive. The 1P+3D column lists the runs built and launched from each deployment's own branch. The historical runs below used vLLM's example proxy.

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

The checkout, installed extensions, build receipts, and Python environment live on the GPU node for this Slurm allocation.

```text
/tmp/<user>/es2-upstream-pd/<job>/mp-per-engine/
  source/             EvidenceStore checkout with both upstream source trees
  build.log           build output
  build-receipt.json  runtime and source provenance
  packages.txt       installed package versions
  runtime-ready       project commit for this runtime
```

The shared filesystem holds package and model downloads, build intermediates, and results.

```text
/home/slurm/llminference/<user>/es2-upstream-pd/
  common/                        frozen manifest, model and package downloads
  mp-per-engine/build-tmp/<job>/ build intermediates and wheel staging
  mp-per-engine/results/<job>/   per-engine LMCache MP results
```

Each deployment uses its own checkout and runtime. Run the build and smoke test in the same allocation.

## 1. Start tmux and allocate the GPUs

On `teach-node-09`, start or attach to a tmux session.

```bash
tmux new-session -A -s es2-upstream-pd-mp-per-engine /bin/bash -il
```

Inside tmux, load Slurm and check the node. Request four GPUs and 192 GiB of host memory for P, D0, D1, and D2.

```bash
module unload slurm 2>/dev/null || true
module load slurm &&
  command -v srun &&
  scontrol -o show node gpu-grad-01 &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=4 -c 16 --mem=192G -t 12:00:00 --pty /bin/bash -l
```

At the `gpu-grad-01` prompt, check the allocation, driver, and filesystems. The build, smoke, and sweep use three decoders.

```bash
printf 'Host %s | job %s | GPUs %s\n' \
  "$(hostname -s)" "${SLURM_JOB_ID:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv
findmnt --mountpoint /home/slurm/llminference -no TARGET,FSTYPE,OPTIONS
findmnt -T /tmp -no TARGET,FSTYPE,OPTIONS
df -h /tmp /home/slurm/llminference
```

**Driver preflight.** The pinned runtime uses CUDA 13.2. CUDA 13.x requires NVIDIA driver branch 580 or newer, and CUDA 13.2 ships with an R595 driver. The prior CUDA 13.2 runs on `gpu-grad-01` used driver `595.71.05`. The build script checks the driver before compiling. [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)

Detach with `Ctrl+b`, then `d`. Reattach from `teach-node-09` with `tmux attach-session -t es2-upstream-pd-mp-per-engine`.

## 2. Clone EvidenceStore in the GPU allocation

Run Steps 2 through 7 on `gpu-grad-01`. Clone the published EvidenceStore branch directly into node-local scratch. The checkout includes the full vLLM and LMCache source trees and the frozen MT-RAG workloads.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01

  branch=evidence_store_2_upstream_pd_mp_per_engine
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp-per-engine"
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

Copy the checked-in smoke manifest to the shared workspace and verify its SHA-256. The benchmark branches use the same manifest. [Frozen smoke manifest](../workloads/upstream_pd_mtrag_smoke.json)

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  common="$workspace/common"
  source_dir="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp-per-engine/source"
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
  cd "/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp-per-engine/source"
  bash scripts/upstream_pd_sources.sh verify
)
```

## 4. Build the runtime from source

The build compiles vLLM and LMCache from the tracked job checkout and installs `vllm-router==0.1.17` into the job virtual environment. It uses `uv`, GCC and G++ 13 or newer, CUDA 13.2 build dependencies, and network access for packages and pinned native dependencies. Step 4 puts temporary build intermediates and wheel staging under `/home/slurm/llminference`. The checkout, installed native extensions, and virtual environment still need node-local `/tmp` space. A successful build writes `runtime-ready` and `build-receipt.json`. [Build script](../scripts/upstream_pd_build.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp-per-engine"
  options="$(findmnt --mountpoint /home/slurm/llminference -no OPTIONS)"
  case ",$options," in
    *,ro,*|*,noexec,*) printf 'Shared build scratch must be writable and allow execution.\n' >&2; exit 1 ;;
  esac
  cd "$root/source"
  ES2_PD_DECODERS=3 ES2_PD_BUILD_TMPDIR="$workspace/mp-per-engine/build-tmp/$SLURM_JOB_ID" \
    bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
)
```

If the build reports `No space left on device`, check available bytes and inodes with `df -h /tmp /home/slurm/llminference` and `df -i /tmp /home/slurm/llminference`. Inspect `build.log` under the job root. If Slurm ends the allocation, check its state from the login node with `sacct -j JOB_ID --format=JobID,State,Elapsed,Timelimit,ReqMem,MaxRSS`. After a timeout, start a new 12-hour allocation and repeat Steps 2 through 4. The new job uses fresh build directories and reuses the manifest and downloads on shared storage.

Once the build succeeds, keep the allocation open for the smoke test. A subsequent campaign in the same allocation can reuse the built runtime.

## 5. Run the five-turn smoke test

The smoke starts four fresh workers and four private LMCache servers. It records cache status, waits for the router to report all four workers healthy, and replays all five frozen turns through `vllm-router`. Round-robin should split the five completions as 2, 2, and 1 in some order across D0–D2. Each decoder must record NIXL transfers. The launcher saves the router configuration and readiness in `pd/router.json` and logs in `pd/router.log`. The first start may download the pinned model to `common/`. The smoke uses 90% GPU memory utilization and one active sequence per worker. Set `ES2_PD_PORT_BASE` if the default loopback range is busy. A retry starts fresh serving processes in the same runtime. [Smoke launcher](../scripts/upstream_pd_smoke.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/mp-per-engine"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp-per-engine"
  cd "$root/source"
  ES2_PD_DECODERS=3 ES2_PD_GPU_MEMORY_UTILIZATION=0.90 \
    bash scripts/upstream_pd_smoke.sh "$workspace/common/manifest.json" "$root" \
    "$deployment/results/$SLURM_JOB_ID"
)
```

## 6. Run 5, 10, and 20 concurrent conversations

Each load level submits the first turn of all its conversations together. Each conversation sends its next turn after its previous response. The three levels contain 34, 69, and 147 turns from the same frozen Chat cohort used for the NIXL-only baseline. Each level starts fresh vLLM workers, private LMCache servers, and a router. The workers use a 4,096-token context and vLLM's default scheduler limits. The router runs with `--policy round_robin`. LMCache uses 256-token chunks and four 2 GiB RAM caches, the same 8 GiB total budget as shared MP and P2P. The launcher defaults to serial tokenization and one thread each for Rayon, OpenMP, MKL, and OpenBLAS. It disables optional vLLM usage reporting. [Frozen cohort](../workloads/upstream_pd_clapnq_25.json.gz) · [Four-GPU NIXL baseline](https://github.com/Kibnelson/evidence_store_2/blob/75c8a95345d659f7fee75048e6d2b56349363373/reports/upstream-pd/nixl-1p3d-32114/README.md)

Run in the same allocation after the smoke in Step 5 passes. Use the launcher and runtime from this branch checkout. Both commits are recorded in the results.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp-per-engine"
  launcher="$root/source"
  results_dir="$workspace/mp-per-engine/results/$SLURM_JOB_ID"
  mkdir -p "$results_dir"
  if ! compgen -G "$results_dir/results.*/pd/summary.json" >/dev/null; then
    printf 'Complete the five-turn smoke in Step 5 first.\n' >&2
    exit 1
  fi
  campaign="$(mktemp -d "$results_dir/concurrent.XXXXXX")"
  printf 'Campaign directory %s\n' "$campaign"

  for count in 5 10 20; do
    printf '\nRunning %s concurrent conversations\n' "$count"
    ES2_PD_DECODERS=3 ES2_PD_GPU_MEMORY_UTILIZATION=0.90 \
      bash "$launcher/scripts/upstream_pd_smoke.sh" "$workspace/common/manifest.json" \
        "$root" "$campaign" --concurrent "$count"
  done

  "$root/venv/bin/python" -B "$launcher/scripts/upstream_pd_mp_report.py" \
    "$campaign" --output "$campaign/README.md"
  cat "$campaign/README.md"
)
```

- Each `results.*/pd` contains native Prometheus scrapes from P, D0–D2, and all four caches. `native-metrics.jsonl.gz` stores the time series. Files such as `lmcache_prefill-before.prom` and `lmcache_decode0-after.prom` retain the endpoint snapshots. `topology.tsv` records each worker's GPU and private cache endpoint. The summary reports native completions and NIXL transfers, bytes, and failures per decoder.
- Per-cache metrics show lookup requests and matches, chunks written into CPU, chunks restored to a GPU, and peak CPU cache occupancy. A lookup match can occur while NIXL supplies the request's KV. The loaded-chunk counter shows whether LMCache actually restored it to a GPU. [Pinned LMCache metric definitions](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/observability/metrics.rst)
- Both connectors can check a request. The first connector with a match supplies the external KV. NIXL comes first on D, and its local LMCache can supply a match when NIXL offers no tokens. [Pinned vLLM connector selection](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py#L492-L539)
- To compare against job 32114, pass its published `evidence/concurrent-1p3d.7QXhe1` directory to `upstream_pd_mp_report.py --nixl`. That historical comparison includes the switch from vLLM's example proxy to the standalone router. The reporter checks the topology, routing policy, model, and ordered prompt receipts. [Report script](../scripts/upstream_pd_mp_report.py)

## 7. Review the results

For the concurrent campaign, read `README.md` from the campaign directory printed in Step 6. To review the original smoke, paste its results directory below. Both are already on the shared filesystem.

```bash
read -r -p 'Smoke results directory: ' results
cat "$results/pd/summary.json" "$results/pd/topology.tsv" "$results/pd/router.json"
cat "$results"/pd/cache-{prefill,decode0,decode1,decode2}-status.json
cat "$results/source-commit.txt" "$results/launcher-commit.txt" "$results/upstream-pins.tsv" "$results/gpus.csv"
cat "$results/build-receipt.json"
grep -F "vllm-router==" "$results/packages.txt"
```

- The topology lists four distinct cache endpoints. Each status reports a 2 GiB DRAM cache with 256-token chunks and zero L2 adapters. The deployment runs without a coordinator or peer connections.
- Fresh workers replay all five turns. Each decoder records positive NIXL traffic with zero failures, and native completion counts sum to five.
- Verify the router version in `build-receipt.json` and `packages.txt`. Inspect `pd/router.json` for the round-robin policy and `pd/router.log` for startup and runtime logs. The build receipt also records the deployment, runtime source commit, and upstream source pins.

If a check fails, inspect the logs and metrics in this results directory. Rerun Step 5 after addressing a serving or replay issue.

## 8. Publish the report to GitHub and verify a fresh pull

Run this block in the GPU shell after the sweep completes. It uses `$SLURM_JOB_ID` to find the completed smoke and 5-, 10-, and 20-conversation campaign on `/home/slurm/llminference`. From a different shell with the shared mount, set `ES2_PD_RESULTS_JOB` to the completed job ID first. The packager checks the build and launcher receipts, router configuration, frozen prompts, isolated cache topology, per-cache metrics, and each decoder's NIXL counters. It writes a report, summary JSONs, and a checksummed raw archive named `mp-per-engine-1p3d-<job>.tar.gz.part-*`. The push uses your GitHub SSH credentials.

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
  job_results="$workspace/mp-per-engine/results/$job"
  github=https://github.com/Kibnelson/evidence_store_2.git
  push_url=git@github.com:Kibnelson/evidence_store_2.git
  branch="results/upstream-pd-mp-per-engine-1p3d-$job"
  ref="refs/heads/$branch"
  report="reports/upstream-pd/mp-per-engine-1p3d-$job"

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

  stage="$(mktemp -d "$workspace/mp-per-engine/publish-$job.XXXXXX")"
  repo="$stage/source"
  git clone --depth=1 --filter=blob:none --no-tags --single-branch --sparse \
    --branch evidence_store_2_upstream_pd_mp_per_engine "$github" "$repo"
  git -C "$repo" sparse-checkout set --cone scripts third_party/upstream "$report"
  git -C "$repo" switch -c "$branch"
  python3 -B "$repo/scripts/upstream_pd_mp_results.py" \
    --results-dir "$job_results" "$repo/$report" "$job"
  (cd "$repo/$report" && sha256sum -c SHA256SUMS)
  git -C "$repo" add -- "$report"
  git -C "$repo" diff --cached --check
  git -C "$repo" commit -m "Archive per-engine MP 1P + 3D results for job $job"
  commit="$(git -C "$repo" rev-parse HEAD)"
  printf 'Git publication checkout %s\n' "$repo"
  git -C "$repo" push "$push_url" "HEAD:$ref"
  read -r published _ <<< "$(git ls-remote --refs --exit-code "$github" "$ref")"
  test "$published" = "$commit"
  printf 'Published %s at %s\n' "$branch" "$published"
)
```

On a workstation, run this block in Bash from the directory where you want the review checkout. Enter the job ID and the full commit printed by the publisher. Repeat the same block to pull updates into that checkout. `README.md` links the summaries and shows how to extract the raw evidence.

```bash
(
  set -euo pipefail
  read -r -p 'Slurm job ID: ' job
  read -r -p 'Published Git commit: ' commit
  [[ "$job" =~ ^[0-9]+$ && "$commit" =~ ^[0-9a-f]{40}$ ]]
  github=https://github.com/Kibnelson/evidence_store_2.git
  branch="results/upstream-pd-mp-per-engine-1p3d-$job"
  report="reports/upstream-pd/mp-per-engine-1p3d-$job"
  checkout="mp-per-engine-1p3d-$job-git"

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
  ref="refs/heads/results/upstream-pd-mp-per-engine-1p3d-$job"
  if ! published="$(git ls-remote --refs --exit-code "$github" "$ref")"; then
    printf 'Publish and verify job %s in Step 8 before reclaiming it.\n' "$job" >&2
    exit 1
  fi
  printf 'Published evidence %s\n' "$published"

  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/mp-per-engine"
  root="/tmp/$(id -un)/es2-upstream-pd/$job/mp-per-engine"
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

Run `exit` from the GPU shell after reclaiming the files.
