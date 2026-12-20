# Test upstream PD with LMCache P2P on Slurm

> **GPU validation pending for P2P.** The `vllm-router==0.1.17` round-robin launcher passed checks with mock workers. This branch still needs its first end-to-end GPU test with the standalone router. Run the [GPU smoke test in Step 5](#5-run-the-peer-probe-and-five-turn-smoke-test) after building the runtime.
>
> **Working reference.** Per-engine MP job 33018 passed the 1P+3D GPU smoke test and the 5-, 10-, and 20-conversation runs on `gpu-grad-01` with the same router version and policy. That validation covers Per-engine MP. [Job 33018 results and router receipt](https://github.com/Kibnelson/evidence_store_2/blob/b32517d5359882812960f8b5cdb89df920591eb4/reports/upstream-pd/mp-per-engine-1p3d-33018/README.md)

Follow Steps 1–9 in order to run one prefill worker (P) and three decoders (D0–D2). Each worker has its own 2 GiB LMCache server, and the coordinator lets the four servers discover each other for peer KV reads. Standalone `vllm-router` pairs P with a decoder using `--vllm-pd-disaggregation` and explicit `--policy round_robin`. NIXL handles the current request’s PD handoff. [Pinned PD deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst) · [Pinned localhost P2P setup](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/p2p.rst#L216-L289) · [Pinned vLLM Router](https://github.com/vllm-project/router/tree/v0.1.17)

The smoke test replays five frozen Chat turns from MT-RAG CLAPNQ conversation `1534a095279f2cb888fb0bea17bd70da`. The prompt lengths are **702, 669, 723, 765, and 851 tokens**. The prompts include the prior reference answers and use the archived Qwen3-4B model revision. [Published MT-RAG manifest](https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

For a two-GPU run, see [1 prefill and 1 decoder](#1-prefill-and-1-decoder).

## Published reports

Open the report for a Slurm job to find its measurements, evidence links, and archive. The historical runs in the table used vLLM's example proxy. The 1P+3D column lists the runs built and launched from each deployment's own branch.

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

The checkout, installed native extensions, Python environment, and build receipts live on the GPU node for this Slurm allocation.

```text
/tmp/<user>/es2-upstream-pd/<job>/<deployment>/
  source/             EvidenceStore checkout with both upstream source trees
  build.log           build output
  build-receipt.json  runtime and source provenance
  runtime-ready       project commit for this runtime
```

The shared filesystem holds temporary build files, downloads, and results.

```text
/home/slurm/llminference/<user>/es2-upstream-pd/
  common/              frozen manifest, model and package downloads
  nixl/results/<job>/  NIXL-only results
  mp/results/<job>/    shared LMCache MP results
  p2p/build-tmp/<job>/ temporary compilation and wheel staging
  p2p/results/<job>/   LMCache peer-to-peer results
```

Run the clone, source build, smoke test, and sweep in the same allocation.

<a name="8-run-p2p-with-one-prefill-and-three-decode-workers"></a>

## 1. Allocate four GPUs for LMCache P2P

On `teach-node-09`, start or attach to a tmux session.

```bash
tmux new-session -A -s es2-upstream-pd-p2p /bin/bash -il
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

At the `gpu-grad-01` prompt, check the allocation, driver, and free space on both filesystems. Verify that `/home/slurm/llminference` is mounted for build staging, downloads, and results.

```bash
printf 'Host %s | job %s | GPUs %s\n' \
  "$(hostname -s)" "${SLURM_JOB_ID:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
export ES2_PD_DECODERS=3
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv
findmnt --mountpoint /home/slurm/llminference -no TARGET,FSTYPE,OPTIONS
findmnt -T /tmp -no TARGET,FSTYPE,OPTIONS
df -h /tmp /home/slurm/llminference
```

**Driver preflight.** The pinned runtime uses CUDA 13.2. CUDA 13.x requires NVIDIA driver branch 580 or newer, and CUDA 13.2 ships with an R595 driver. The prior CUDA 13.2 runs on `gpu-grad-01` used driver `595.71.05`. The build script checks the driver before compiling. [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)

Detach with `Ctrl+b`, then `d`. Reattach from `teach-node-09` with `tmux attach-session -t es2-upstream-pd-p2p`.

## 2. Clone EvidenceStore in the GPU allocation

Run Steps 2–7 on `gpu-grad-01`. Clone the published EvidenceStore branch directly into node-local scratch. The checkout includes the full vLLM and LMCache source trees and the frozen MT-RAG workloads.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01

  branch=evidence_store_2_upstream_pd_p2p
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p"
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

Continue when the clone prints `Job checkout` and the commit. Retries reuse this job's checkout.

## 3. Stage the frozen prompts

Copy the checked-in smoke manifest to the shared workspace and verify its SHA-256. All three branches carry the same manifest. [Frozen smoke manifest](../workloads/upstream_pd_mtrag_smoke.json)

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  common="$workspace/common"
  source_dir="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p/source"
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
  cd "/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p/source"
  bash scripts/upstream_pd_sources.sh verify
)
```

## 4. Build the runtime from source

The build compiles vLLM and LMCache from the tracked source in the job checkout and installs the published `vllm-router==0.1.17` wheel into the job's Python environment. It needs `uv`, GCC and G++ 13 or newer, CUDA 13.2 build dependencies, and network access for packages and pinned native build dependencies. This step sets `ES2_PD_BUILD_TMPDIR` to the job's shared build directory for temporary compilation and wheel staging. Node-local `/tmp` still needs room for the checkout, installed native extensions, Python environment, and build files written into the checkout. A successful build writes `runtime-ready` and `build-receipt.json`. [Build script](../scripts/upstream_pd_build.sh)

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  shared_mount=/home/slurm/llminference
  workspace="$shared_mount/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p"
  build_tmp="$workspace/p2p/build-tmp/$SLURM_JOB_ID"
  findmnt --mountpoint "$shared_mount" -no TARGET,FSTYPE,OPTIONS
  mkdir -p -- "$build_tmp"
  for path in "$root" "$build_tmp"; do
    options="$(findmnt -T "$path" -no OPTIONS)"
    case ",$options," in
      *,noexec,*) printf 'The build filesystem must allow execution at %s.\n' "$path" >&2; exit 1 ;;
    esac
  done
  df -h "$root" "$build_tmp"
  cd "$root/source"
  ES2_PD_DECODERS="${ES2_PD_DECODERS:-3}" ES2_PD_BUILD_TMPDIR="$build_tmp" \
    bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
)
```

If CMake reports `No space left on device`, check free space and inodes with `df -h /tmp /home/slurm/llminference` and `df -i /tmp /home/slurm/llminference`. The build log prints the selected temporary directory and its filesystem usage.

If the build stops, inspect `build.log` under the job root. If Slurm ends the allocation, check its state from the login node with `sacct -j JOB_ID --format=JobID,State,Elapsed,Timelimit,ReqMem,MaxRSS`. After a timeout, return to Step 1 and build in the new 12-hour allocation.

Wait for `Runtime ready at .../p2p`. Keep the allocation open and continue to Step 5.

## 5. Run the peer probe and five-turn smoke test

The direct probe seeds the first prompt on P. A cold D0 reads its matching chunks from P's LMCache server and restores the KV to its GPU. Fresh workers then replay all five turns through standalone `vllm-router` with a 2,048-token context and one active sequence per worker. The launcher waits for P and all three decoders to be healthy on the router. It uses 90% GPU memory utilization and one thread each for Rayon, OpenMP, MKL, and OpenBLAS. It uses serial tokenization and keeps native Prometheus metrics enabled. [Smoke launcher](../scripts/upstream_pd_smoke.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p"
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

  results="$workspace/p2p/results/$SLURM_JOB_ID"
  mkdir -p "$results"
  smoke="$(mktemp -d "$results/smoke-1p3d.XXXXXX")"
  ES2_PD_DECODERS=3 ES2_PD_DEPLOYMENT=p2p ES2_PD_GPU_MEMORY_UTILIZATION=0.90 \
    bash "$launcher" "$manifest" "$root" "$smoke"
)
```

Wait for `Upstream p2p PD smoke passed`. The printed attempt contains `cache-probe/summary.json` for direct peer reuse and `pd/summary.json` for the five-turn PD run.

## 6. Run 5, 10, and 20 concurrent conversations

Each load level starts fresh workers, a coordinator, and four 2 GiB LMCache servers. Conversations start together and send turns in order. The three cohorts verify 34, 69, and 147 turns. The replay uses a 4,096-token context and the default vLLM scheduler limits. [Frozen MT-RAG cohort](../workloads/upstream_pd_clapnq_25.json.gz)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  export ES2_PD_DECODERS=3 ES2_PD_DEPLOYMENT=p2p ES2_PD_GPU_MEMORY_UTILIZATION=0.90
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p"
  results="$workspace/p2p/results/$SLURM_JOB_ID"
  if ! compgen -G "$results/smoke-1p3d.*/results.*/pd/summary.json" >/dev/null; then
    printf 'Complete Step 5 in this allocation before starting the sweep.\n' >&2
    exit 1
  fi

  campaign="$(mktemp -d "$results/concurrent-1p3d.XXXXXX")"
  printf 'P2P campaign %s\n' "$campaign"
  for count in 5 10 20; do
    bash "$root/source/scripts/upstream_pd_smoke.sh" "$workspace/common/manifest.json" \
      "$root" "$campaign" --concurrent "$count"
  done
  "$root/venv/bin/python" -B "$root/source/scripts/upstream_pd_p2p_report.py" \
    "$campaign" --output "$campaign/README.md"
  cat "$campaign/README.md"
)
```

Expect one `Upstream p2p PD replay passed` message for each cohort. Each attempt contains `pd/summary.json`, `pd/router.json`, `pd/router.log`, and native metric captures alongside the campaign report.

## 7. Review the results

Open the campaign's `README.md` and the smoke attempt's `cache-probe/summary.json` and `pd/summary.json`.

- Check the direct probe for zero GPU prefix hits on D0, at least 512 extra LMCache tokens, positive peer chunks and GPU restores, and matching generated token IDs.
- Check the PD smoke's five turns and the sweep's 34, 69, and 147 turns. The smoke completion counts should be 2 / 2 / 1 in some order. D0–D2 must account for all requests, with positive NIXL transfers per decoder and zero failures.
- Check `pd/router.json` for `vllm-router` 0.1.17, `--policy round_robin`, and healthy counts of one prefill worker and three decoders. The raw archive includes `pd/router.log`.
- Use `source-commit.txt`, `launcher-commit.txt`, and `build-receipt.json` to verify that the same P2P checkout built and launched the run.
- During the sweep, track peer chunks staged in decoder CPU caches, actual LMCache restores to GPUs, and NIXL bytes separately. `pd/native-metrics.jsonl.gz` keeps the timestamped Prometheus scrapes.

## 8. Publish the report to GitHub and verify a fresh pull

For 1P + 3D, run this block in the GPU shell after the sweep completes. It uses `$SLURM_JOB_ID` to find the completed smoke attempt and 5-, 10-, and 20-conversation campaign on `/home/slurm/llminference`. From a different shell with the shared mount, set `ES2_PD_RESULTS_JOB` to the completed job ID first. The packager checks the build and launcher receipts, prompt receipts, the direct peer probe, each LMCache server's metrics, and each decoder's NIXL counters. It produces a readable report, summary JSONs, and a checksummed archive of the raw evidence. The push uses your GitHub SSH credentials.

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
  job_results="$workspace/p2p/results/$job"
  github=https://github.com/Kibnelson/evidence_store_2.git
  push_url=git@github.com:Kibnelson/evidence_store_2.git
  branch="results/upstream-pd-p2p-1p3d-$job"
  ref="refs/heads/$branch"
  report="reports/upstream-pd/p2p-1p3d-$job"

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

  stage="$(mktemp -d "$workspace/p2p/publish-$job.XXXXXX")"
  repo="$stage/source"
  git clone --depth=1 --filter=blob:none --no-tags --single-branch --sparse \
    --branch evidence_store_2_upstream_pd_p2p "$github" "$repo"
  git -C "$repo" sparse-checkout set --cone scripts third_party/upstream "$report"
  git -C "$repo" switch -c "$branch"
  python3 -B "$repo/scripts/upstream_pd_p2p_results.py" \
    --results-dir "$job_results" "$repo/$report" "$job"
  (cd "$repo/$report" && sha256sum -c SHA256SUMS)
  git -C "$repo" add -- "$report"
  git -C "$repo" diff --cached --check
  git -C "$repo" commit -m "Archive P2P 1P + 3D results for job $job"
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
  branch="results/upstream-pd-p2p-1p3d-$job"
  report="reports/upstream-pd/p2p-1p3d-$job"
  checkout="p2p-1p3d-$job-git"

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

To also remove this job's Slurm-side result copies, run `export ES2_PD_RECLAIM_RESULTS=1` before the block. The published archive contains the direct peer probe, the verified smoke, and the sweep. Check the shared results directory first for any other attempts you want to keep. Review the printed paths before confirming.

```bash
(
  set -euo pipefail
  job="${SLURM_JOB_ID:?Run inside the completed GPU allocation}"
  [[ "$job" =~ ^[0-9]+$ ]]
  test "$(hostname -s)" = gpu-grad-01
  mountpoint -q /home/slurm/llminference
  github=https://github.com/Kibnelson/evidence_store_2.git
  ref="refs/heads/results/upstream-pd-p2p-1p3d-$job"
  if ! published="$(git ls-remote --refs --exit-code "$github" "$ref")"; then
    printf 'Publish and verify job %s in Step 8 before reclaiming it.\n' "$job" >&2
    exit 1
  fi
  printf 'Published evidence %s\n' "$published"

  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/p2p"
  root="/tmp/$(id -un)/es2-upstream-pd/$job/p2p"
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

Run `exit` from the GPU shell after reclaiming the files. The comparison runs from your workstation.

<a name="9-compare-the-three-branch-runs"></a>

## 10. Compare the published NIXL, MP, and P2P runs

Run this on the workstation in the directory that contains the three verified Git checkouts from their respective Step 8 blocks. Enter the NIXL, shared MP, and P2P job IDs in that order. The renderer uses the Git evidence summaries and P2P probe directly. It checks the model, topology, routing policy, frozen cohort, and ordered prompt receipts. The report identifies any baseline that uses a different router implementation or version.

```bash
(
  set -euo pipefail
  read -r -p 'NIXL, MP, and P2P job IDs: ' nixl_job mp_job p2p_job
  [[ "$nixl_job" =~ ^[0-9]+$ && "$mp_job" =~ ^[0-9]+$ && "$p2p_job" =~ ^[0-9]+$ ]]
  nixl_checkout="nixl-1p3d-$nixl_job-git"
  mp_checkout="mp-1p3d-$mp_job-git"
  p2p_checkout="p2p-1p3d-$p2p_job-git"

  shopt -s nullglob
  nixl=("$nixl_checkout/reports/upstream-pd/nixl-1p3d-$nixl_job/evidence"/concurrent-1p3d.*)
  mp=("$mp_checkout/reports/upstream-pd/mp-1p3d-$mp_job/evidence"/concurrent.*)
  p2p=("$p2p_checkout/reports/upstream-pd/p2p-1p3d-$p2p_job/evidence"/concurrent-1p3d.*)
  probes=("$p2p_checkout/reports/upstream-pd/p2p-1p3d-$p2p_job/evidence"/smoke-1p3d.*/results.*/cache-probe/summary.json)
  if (( ${#nixl[@]} != 1 || ${#mp[@]} != 1 || ${#p2p[@]} != 1 || ${#probes[@]} != 1 )); then
    printf 'Use the parent directory of the three verified results checkouts.\n' >&2
    exit 1
  fi

  git -C "$p2p_checkout" sparse-checkout add scripts
  python3 -B "$p2p_checkout/scripts/upstream_pd_p2p_report.py" "${p2p[0]}" \
    --nixl "${nixl[0]}" --mp "${mp[0]}" --cache-probe "${probes[0]}" \
    --output "pd-1p3d-compare-$nixl_job-$mp_job-$p2p_job.md"
)
```

## 1 prefill and 1 decoder

For the two-GPU baseline, use the Step 1 allocation command with `--gpus=2 --mem=48G`. Export `ES2_PD_DECODERS=1` and follow Steps 2–4. Each worker gets a 4 GiB LMCache server.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  export ES2_PD_DECODERS=1 ES2_PD_DEPLOYMENT=p2p
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p"
  manifest="$workspace/common/manifest.json"
  results="$workspace/p2p/results/$SLURM_JOB_ID"
  launcher="$root/source"
  mkdir -p "$results"

  smoke="$(mktemp -d "$results/smoke.XXXXXX")"
  bash "$launcher/scripts/upstream_pd_smoke.sh" "$manifest" "$root" "$smoke"
  probe=("$smoke"/results.*/cache-probe/summary.json)

  campaign="$(mktemp -d "$results/concurrent.XXXXXX")"
  for count in 5 10 20; do
    bash "$launcher/scripts/upstream_pd_smoke.sh" "$manifest" "$root" "$campaign" --concurrent "$count"
  done
  "$root/venv/bin/python" -B "$launcher/scripts/upstream_pd_p2p_report.py" \
    "$campaign" --cache-probe "${probe[0]}" --output "$campaign/README.md"
)
```

The two-GPU run keeps its evidence under the job's shared results directory and writes build and launcher receipts in the attempt directories.
