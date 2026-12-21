# Test upstream PD with one LMCache MP server per worker

Run one prefill worker and three decode workers. Each worker connects to its own node-local LMCache MP server with a private 2 GiB DRAM L1, for 8 GiB total across the four servers. `MultiConnector` uses `NixlConnector` for the current request's handoff and `LMCacheMPConnector` for cross-request prefix reuse. The Blend arm uses a subclass of `LMCacheMPConnector` on P for shifted chunks. Standalone `vllm-router` fronts the workers with `--vllm-pd-disaggregation` and `--policy round_robin`. It routes requests to P and rotates among D0–D2. [Pinned LMCache PD guide](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst#L20-L48) · [vLLM Router PD guide](https://github.com/vllm-project/router#prefill-decode-disaggregation)

The smoke replays the same five frozen Chat turns as the other deployments, from MT-RAG CLAPNQ conversation `1534a095279f2cb888fb0bea17bd70da`. The prompt lengths are **702, 669, 723, 765, and 851 tokens**. The prompts include the prior reference answers and use the archived Qwen3-4B model revision. [Published MT-RAG manifest](https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

For a fresh build and test, follow Steps 1–5 in a new allocation. Step 5 runs prefix and Blend on the newly built runtime with fresh workers and the same shifted prompt. Then use the [matched prefix and Blend sweep](#matched-prefix-and-blend-sweep) to test concurrent conversations.

## Storage modes

Select the mode in Step 5. Use the same build for all three modes, and run the smoke and sweep once per mode.

| `ES2_PD_STORAGE_MODE` | Filesystem L2 | Expected storage probe |
| --- | --- | --- |
| `memory` (default) | DRAM L1 only | Five-turn PD smoke |
| `independent-l2` | Separate filesystem directory for each of P, D0, D1, and D2 | P restores its own L2 prefix into its cold GPU |
| `shared-l2` | One filesystem directory for all four servers | D0 restores a prefix P wrote to the shared directory |

Each L2 attempt starts with a fresh directory. With shared L2, each server writes to its own temporary subdirectory before atomically publishing the completed KV file to the common directory. Each server's L1 remains private. The native filesystem adapter uses buffered I/O, so the host page cache can satisfy reads. The adapter keeps KV files after shutdown and has no automatic size limit, so check capacity and inode availability on the shared mount before the L2 sweep. [Pinned LMCache L2 guide](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/l2_storage/index.rst) · [Pinned filesystem adapter](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/l2_storage/fs.rst)

**GPU validation.** Job 33018 passed the smoke and all three cohorts in `memory` mode. Run Step 5 to validate each new L2 mode on the GPU. [Job 33018 report](https://github.com/Kibnelson/evidence_store_2/blob/b32517d5359882812960f8b5cdb89df920591eb4/reports/upstream-pd/mp-per-engine-1p3d-33018/README.md)

## Published reports

Open the report for a Slurm job to find its measurements, evidence links, and archive. The historical NIXL-only, Shared MP, and P2P runs below used vLLM's example proxy.

| Deployment | 1P+3D | 1P+1D |
| --- | --- | --- |
| NIXL-only | [Job 32114](https://github.com/Kibnelson/evidence_store_2/blob/75c8a95345d659f7fee75048e6d2b56349363373/reports/upstream-pd/nixl-1p3d-32114/README.md) | [Job 31883](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/README.md) |
| Shared LMCache MP | [Job 32128](https://github.com/Kibnelson/evidence_store_2/blob/80c69542c18032375545e0466a02b1b15c38dd5f/reports/upstream-pd/mp-1p3d-32128/README.md) | [Job 31926](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/README.md) |
| Per-engine LMCache MP, memory, standalone router | [Job 33018](https://github.com/Kibnelson/evidence_store_2/blob/b32517d5359882812960f8b5cdb89df920591eb4/reports/upstream-pd/mp-per-engine-1p3d-33018/README.md) | — |
| LMCache P2P | [Job 32143](https://github.com/Kibnelson/evidence_store_2/blob/df60891fb4b90b76859f0560e2d37d8a31c16c3d/reports/upstream-pd/p2p-1p3d-32143/README.md) | [Job 32099](https://github.com/Kibnelson/evidence_store_2/blob/4d28a419b8223ca0f47c2fa7519b1a7ab65fc63c/reports/upstream-pd/p2p-concurrent-32099/README.md) |

### Comparisons

- Job `33054` compared Prefix and Blend on 2WikiMQA and MuSiQue with warm passage KV. [Seeded QA results and reproduction steps](#2wikimqa-and-musique-with-warm-passage-kv)
- Jobs `32114`, `32128`, and `32143` used their individual deployment branches. [Three-way 1P+3D comparison](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/pd-1p3d-compare-32114-32128-32143.md)
- Job `32101` used one shared source build for its three deployment modes. [Earlier 1P+3D comparison](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/pd-1p3d-32101/README.md) · [Earlier P2P report](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/pd-1p3d-32101/p2p.md)
- Jobs `32101` and `32143` ran P2P on the same four GPUs with the same upstream source pins. [P2P repeat comparison](https://github.com/Kibnelson/evidence_store_2/blob/075f8aafca8bf25a38fe55f47973de5881c35d8c/reports/upstream-pd/p2p-repeat-32101-32143.md)
- Jobs `31883`, `31926`, and `32099` used two GPUs. [Three-way 1P+1D metrics](https://github.com/Kibnelson/evidence_store_2/blob/4d28a419b8223ca0f47c2fa7519b1a7ab65fc63c/reports/upstream-pd/p2p-concurrent-32099/native-metrics.md) · [Shared MP versus NIXL-only](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/native-metrics.md)

## Workspace layout

Each allocation creates a separate checkout, environment, and build directory on the shared filesystem. The model and package downloads are reused. The GPU workers use short local `/tmp/es2pd.*` paths for sockets and serving temporary files.

```text
/home/slurm/llminference/<user>/es2-upstream-pd/
  common/                        frozen manifest, model and package downloads
  mp-per-engine/blend-runtime/<job>/
    source/                      EvidenceStore checkout with both upstream source trees
    venv/                        Python environment and CUDA dependencies
    tmp/                         build intermediates and wheel staging
    build.log, build-receipt.json, packages.txt, runtime-ready
  mp-per-engine/results/<job>/    paired Blend reports and storage test outputs
  mp-per-engine/l2/<job>/<mode>/  L2 attempt directories for the filesystem modes
```

Each deployment uses its own checkout and runtime. Run the build and smoke test in the same allocation.

## 1. Start tmux and allocate the GPUs

For a clean restart, exit the completed allocation and start a new one. Slurm assigns a new job ID, so the fresh run has its own build directory and results. On `teach-node-09`, start or attach to a tmux session.

```bash
tmux new-session -A -s es2-upstream-pd-mp-blend /bin/bash -il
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
df -i /tmp /home/slurm/llminference
```

**Driver preflight.** The pinned runtime uses CUDA 13.2. CUDA 13.x requires NVIDIA driver branch 580 or newer, and CUDA 13.2 ships with an R595 driver. The prior CUDA 13.2 runs on `gpu-grad-01` used driver `595.71.05`. The build script checks the driver before compiling. [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)

Detach with `Ctrl+b`, then `d`. Reattach from `teach-node-09` with `tmux attach-session -t es2-upstream-pd-mp-blend`.

## 2. Clone EvidenceStore in the GPU allocation

Run Steps 2–5 on `gpu-grad-01`. Clone the published EvidenceStore branch into the job directory on the shared mount. The checkout includes the full vLLM and LMCache source trees and the frozen MT-RAG workloads.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01
  mountpoint -q /home/slurm/llminference

  branch=evidence_store_2_upstream_pd_mp_per_engine_blend
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/mp-per-engine/blend-runtime/$SLURM_JOB_ID"
  source_dir="$root/source"
  mkdir -p "$root"
  options="$(findmnt -T "$root" -no OPTIONS)"
  case ",$options," in
    *,ro,*|*,noexec,*) printf 'The job filesystem must be writable and executable.\n' >&2; exit 1 ;;
  esac
  exec 9>"$root/.smoke.lock"
  flock -n 9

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
  source_dir="$workspace/mp-per-engine/blend-runtime/$SLURM_JOB_ID/source"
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
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  cd "$workspace/mp-per-engine/blend-runtime/$SLURM_JOB_ID/source"
  bash scripts/upstream_pd_sources.sh verify
)
```

## 4. Build the runtime from source

The build compiles vLLM and LMCache from the tracked job checkout and installs `vllm-router==0.1.17` into the job virtual environment. It uses `uv`, GCC and G++ 13 or newer, CUDA 13.2 build dependencies, and network access for packages and pinned native dependencies. The checkout, installed native extensions, environment, and build intermediates all use the job directory on `/home/slurm/llminference`. A successful build writes `runtime-ready` and `build-receipt.json`. [Build script](../scripts/upstream_pd_build.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/mp-per-engine/blend-runtime/$SLURM_JOB_ID"
  options="$(findmnt --mountpoint /home/slurm/llminference -no OPTIONS)"
  case ",$options," in
    *,ro,*|*,noexec,*) printf 'Shared build scratch must be writable and allow execution.\n' >&2; exit 1 ;;
  esac
  cd "$root/source"
  ES2_PD_DECODERS=3 ES2_PD_BUILD_TMPDIR="$root/tmp" \
    bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
  cat "$root/build-receipt.json"
)
```

If the build reports `No space left on device`, check available bytes and inodes with `df -h /tmp /home/slurm/llminference` and `df -i /tmp /home/slurm/llminference`. Inspect `build.log` under the job root. If Slurm ends the allocation, check its state from the login node with `sacct -j JOB_ID --format=JobID,State,Elapsed,Timelimit,ReqMem,MaxRSS`. After a timeout, start a new 12-hour allocation and repeat Steps 2 through 4. The new job uses fresh build directories and reuses the manifest and downloads on shared storage.

Once the build succeeds, keep the allocation open. All three storage modes can reuse this build.

## 5. Run the matched prefix and Blend smoke

Run after Step 4 in the same allocation. This runs the five-turn smoke in each arm, seeds P, clears only P's GPU prefix, then replays the same shifted prompt through the router. Both arms keep MP warm and use the same prefill scheduler and attention backend. It writes a comparison `README.md` beside the raw receipts under `blend/paired.*`.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/mp-per-engine/blend-runtime/$SLURM_JOB_ID"
  ES2_PD_DECODERS=3 ES2_PD_GPU_MEMORY_UTILIZATION=0.90 ES2_PD_BLEND_RECOMPUTE_RATIO=0.15 \
    bash "$root/source/scripts/upstream_pd_mp_blend_pair.sh" \
      "$workspace/common/manifest.json" "$root" \
      "$workspace/mp-per-engine/results/$SLURM_JOB_ID/blend"
)
```

The comparison shows native GPU and external prefix hits, ordinary MP GPU restores, shifted MP chunks, model-measured Blend recompute rows, and decoder NIXL transfers and failures. Both arms should restore the contiguous prefix from MP. Only the Blend arm should restore the shifted chunk and emit a selective recompute event. The two TTFT samples are diagnostics for the smoke. [Metrics and expected counts](mp-bulk-blend-review.md#paired-prefix-and-blend-validation)

To resume an interrupted pair, pass its exact `paired.*` directory as the third argument and add `--resume`. Use the same manifest and runtime. The runner reuses completed probe receipts and retries the missing arm in a fresh attempt directory.

### Optional smoke with a previously built prefix runtime

To test the launchers with an existing node-local prefix build, clone the Blend branch into a sibling checkout. Use Steps 1–5 above for fresh-build validation. The launcher checks that both checkouts use the same vendored source trees.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp-per-engine"
  launcher="$root/blend-source"
  branch=evidence_store_2_upstream_pd_mp_per_engine_blend
  remote=https://github.com/Kibnelson/evidence_store_2.git
  if [[ -d "$launcher/.git" ]]; then
    test "$(git -C "$launcher" remote get-url origin)" = "$remote"
    test "$(git -C "$launcher" branch --show-current)" = "$branch"
    git -C "$launcher" pull --ff-only
  else
    git clone --depth=1 --single-branch --no-tags --branch "$branch" "$remote" "$launcher"
  fi
  bash "$launcher/scripts/upstream_pd_mp_blend_pair.sh" \
    "$workspace/common/manifest.json" "$root" \
    "$workspace/mp-per-engine/results/$SLURM_JOB_ID/blend"
)
```

### Storage-only smoke

For a prefix storage sweep, start with `memory`. To test the L2 modes, set the variable to `independent-l2` or `shared-l2` and repeat the storage-only smoke and Step 6. For an L2 mode, check free space and inodes with `df -h /home/slurm/llminference` and `df -i /home/slurm/llminference`.

```bash
export ES2_PD_STORAGE_MODE=memory
```

The smoke starts fresh workers, cache servers, and a router and runs the five frozen turns. Round-robin should split the completions as 2, 2, and 1 across D0–D2. Each decoder must record NIXL transfers. For either L2 mode, a separate direct probe follows the measured replay. It seeds a fresh salted prompt on P, waits for its L2 stores, and checks an L2 load and a GPU restore of the same prefix. In `independent-l2`, the probe clears P's GPU prefix and DRAM L1 and then replays on P. In `shared-l2`, it replays the salted prompt on D0, whose cache is cold for that salt. The probe records matching output token IDs. The first smoke may download the model to `common/`. The smoke uses 90% GPU memory utilization and one active sequence per worker. A retry starts with fresh processes and an empty attempt L2 directory. [Smoke launcher](../scripts/upstream_pd_smoke.sh) · [Storage probe](../scripts/upstream_pd_mp_l2_probe.py)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/mp-per-engine"
  root="$deployment/blend-runtime/$SLURM_JOB_ID"
  mode="${ES2_PD_STORAGE_MODE:-memory}"
  case "$mode" in
    memory|independent-l2|shared-l2) ;;
    *) printf 'Choose memory, independent-l2, or shared-l2.\n' >&2; exit 1 ;;
  esac
  cd "$root/source"
  ES2_PD_BLEND=0 ES2_PD_BLEND_PROBE=0 ES2_PD_MATCH_BLEND_PREFILL=0 \
    ES2_PD_DECODERS=3 ES2_PD_GPU_MEMORY_UTILIZATION=0.90 ES2_PD_STORAGE_MODE="$mode" \
    ES2_PD_L2_ROOT="$deployment/l2/$SLURM_JOB_ID/$mode" \
    bash scripts/upstream_pd_smoke.sh "$workspace/common/manifest.json" "$root" \
    "$deployment/results/$SLURM_JOB_ID/$mode"
)
```

## 6. Run 5, 10, and 20 concurrent conversations

### Matched prefix and Blend sweep

After the paired smoke passes, use the same four-GPU allocation and runtime. This runs prefix followed by Blend at each cohort size. The three sizes replay 34, 69, and 147 turns per mode from the frozen MT-RAG cohort. Both modes use memory storage, FlashAttention, and one active sequence at P, which the current Blend implementation requires. The three decoders use the same settings in both modes. Each run starts fresh workers, cache servers, and a router.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/mp-per-engine/blend-runtime/$SLURM_JOB_ID"
  launcher="$root/source"
  test -s "$root/runtime-ready"

  if [[ ! -f "$launcher/scripts/upstream_pd_mp_blend_sweep.sh" ]]; then
    # Use the latest launcher beside an older completed build.
    launcher="$root/sweep-source"
    branch=evidence_store_2_upstream_pd_mp_per_engine_blend
    remote=https://github.com/Kibnelson/evidence_store_2.git
    if [[ -d "$launcher/.git" ]]; then
      test "$(git -C "$launcher" remote get-url origin)" = "$remote"
      test "$(git -C "$launcher" branch --show-current)" = "$branch"
      git -C "$launcher" pull --ff-only
    else
      git clone --depth=1 --single-branch --no-tags --branch "$branch" "$remote" "$launcher"
    fi
  fi

  bash "$launcher/scripts/upstream_pd_mp_blend_sweep.sh" \
    "$workspace/common/manifest.json" "$root" \
    "$workspace/mp-per-engine/results/$SLURM_JOB_ID/blend"
)
```

The comparison is written to `blend/concurrent-paired.*/README.md`. It links the raw summaries and native metrics reports for both modes. P's LMCache counters and the Blend model trace show actual shifted reuse and selective recomputation. These are the original MT-RAG prompts, so a cohort can complete with zero shifted restores. The Step 5 fixture deliberately shifts a known cached chunk. Each size runs once per mode, so the measured latency differences are descriptive.

### Targeted MT-RAG Blend cases

Replay archived MT-RAG prompts selected for shared token spans at different positions. Both arms use the same prompts and request order, a fresh 1P+3D deployment, four private DRAM caches, and one active prefill sequence. A cache salt isolates each case. The replay waits for seed stores before sending dependent requests. [Case runner](../scripts/upstream_pd_mp_blend_cases.sh)

| Case | Requests per arm |
| --- | ---: |
| Conversation #1, all five turns | 5 |
| Conversation #6, all six turns | 6 |
| Conversations #9 and #16, all turns interleaved | 17 |
| Conversation #6 Turn 5 seeds the cache, then conversation #2 Turn 6 probes it | 2 |
| **Total** | **30** |

Each prompt retains its original token IDs and archived reference history. Generation uses temperature 0 with normal end-of-sequence termination and a maximum of 128 tokens. The case receipts record the finish reason so the report can identify responses that reached the cap.

Run after Step 5 in the same GPU allocation. The command can reuse an older completed build by updating a sibling launcher checkout. Its source trees must match the build's vendored trees.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/mp-per-engine/blend-runtime/$SLURM_JOB_ID"
  launcher="$root/source"
  test -s "$root/runtime-ready"

  if [[ ! -f "$launcher/scripts/upstream_pd_mp_blend_cases.sh" ]]; then
    launcher="$root/sweep-source"
    branch=evidence_store_2_upstream_pd_mp_per_engine_blend
    remote=https://github.com/Kibnelson/evidence_store_2.git
    if [[ -e "$launcher/.git" ]]; then
      test "$(git -C "$launcher" remote get-url origin)" = "$remote"
      test "$(git -C "$launcher" branch --show-current)" = "$branch"
      git -C "$launcher" pull --ff-only
    else
      git clone --depth=1 --single-branch --no-tags --branch "$branch" "$remote" "$launcher"
    fi
  fi

  bash "$launcher/scripts/upstream_pd_mp_blend_cases.sh" \
    "$workspace/common/manifest.json" "$root" \
    "$workspace/mp-per-engine/results/$SLURM_JOB_ID/blend"
)
```

Open `blend/paired-cases.*/README.md` to compare the returned responses turn by turn. Each arm's `results.*/pd/targeted/` directory holds the full response JSON and case metrics. A shared span identifies a candidate for reuse. The native shifted-restore counters show whether LMCache loaded shifted KV, and the model trace shows whether P ran selective recomputation.

### Three MT-RAG conversations with repeated passages

Replay three full IBM MT-RAG conversations selected for repeated evidence across turns. The frozen fixture records the prompts and archived reference histories, with the top-five RAG passages verified offline. Each conversation runs from its first turn to its last before the next starts. Earlier turns can warm the cache for later turns in that conversation. [Frozen workload](../workloads/upstream_pd_mtrag_three_repeat.json.gz)

| Conversation | MT-RAG ID | Turns per arm |
| --- | --- | ---: |
| IBM Cloud dialog nodes | `f5a8ca2f2bc12180940167fb920bb018` | 9 |
| West Nile reporting | `e52ab8d5f61ccdfc3712a2608d8c2aba` | 10 |
| NASA Mars game | `72ba19c38518da1fc894fc638a2802f7` | 9 |
| **Total** | | **28** |

Prefix and Blend each start fresh workers and caches. Both use 1P+3D, memory storage, and one active sequence at P. The Blend arm enables selective recomputation on P at ratio `0.15`. Both arms use temperature 0 and generate up to 128 tokens per turn, with normal end-of-sequence termination.

Run in the same GPU allocation after Step 5. For a new four-GPU allocation on the same node, set `ES2_PD_BUILD_JOB` to the job ID of the completed shared build. The command updates the separate `sweep-source/` checkout and writes the results under the active job ID.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  build_job="${ES2_PD_BUILD_JOB:-$SLURM_JOB_ID}"
  [[ "$build_job" =~ ^[0-9]+$ ]]
  root="$workspace/mp-per-engine/blend-runtime/$build_job"
  launcher="$root/sweep-source"
  branch=evidence_store_2_upstream_pd_mp_per_engine_blend
  remote=https://github.com/Kibnelson/evidence_store_2.git
  test -s "$root/runtime-ready"

  if [[ -e "$launcher/.git" ]]; then
    test "$(git -C "$launcher" remote get-url origin)" = "$remote"
    test "$(git -C "$launcher" branch --show-current)" = "$branch"
    git -C "$launcher" pull --ff-only
  else
    git clone --depth=1 --single-branch --no-tags --branch "$branch" "$remote" "$launcher"
  fi

  bash "$launcher/scripts/upstream_pd_mp_blend_cases.sh" \
    "$workspace/common/manifest.json" "$root" \
    "$workspace/mp-per-engine/results/$SLURM_JOB_ID/blend" --repeat-threads
)
```

The `blend/paired-repeat.*/README.md` report links the 56 raw replies and shows prefill TTFT beside each answer. It compares prefix reuse, shifted restores, selective recomputation, and NIXL handoff by turn. To refresh a completed report, run `python3 -B scripts/upstream_pd_mp_blend_case_report.py "$campaign"` from the updated launcher checkout, with `campaign` set to the printed paired results directory. The reporter reads the saved receipts.

#### Warm MT-RAG with Turn 1

Run the same block with `--warm-repeat-threads` in place of `--repeat-threads`. This retains the three original conversations and their frozen prompt histories. Each conversation starts with an empty P GPU prefix cache and P LMCache L1. Turn 1 runs normally and the runner checks that its eight full 256-token chunks committed to LMCache. It then clears P's GPU prefix cache while preserving LMCache KV for Turn 2.

| Conversation | Measured turns per arm | Exact shifted candidates from Turn 1 to Turn 2 |
| --- | ---: | ---: |
| IBM Cloud dialog nodes | 8 | 1 |
| West Nile reporting | 9 | 3 |
| NASA Mars game | 8 | 1 |
| **Total** | **25** | **5** |

Both arms run all 28 requests in conversation order. The report keeps the three seed replies for review and excludes their TTFT from the measured aggregates. Turns 2 onward can also populate the caches for subsequent turns. Passage reuse varies by turn. The candidate counts come from matching token IDs, and the run measures actual shifted restores and selective recomputation. Open the printed `blend/paired-repeat-warm.*/README.md` for per-turn TTFT and raw responses.

### 2WikiMQA and MuSiQue with warm passage KV

Each arm runs 10 scored questions and one warmup question per dataset. The fixture selects questions from the CacheBlend authors' prepared inputs with six full, ranked passages that fit Qwen's 4,096-token context with a 64-token answer budget. Each seed rotates those six passages. The measured prompt restores the original passage order and keeps the question identical. The report measures this selected subset. [Frozen workload](../workloads/upstream_pd_blend_qa.json.gz) · [CacheBlend evaluation](https://arxiv.org/html/2405.16444v3#S7.SS1)

- The fixture requires at least two disjoint 256-token shifted matches per question and a reference answer string in the retained evidence. The prepared inputs supply answer strings and passage text. Gold supporting-passage labels would be needed to verify every reasoning hop.
- Each question starts with an empty P GPU prefix cache and P LMCache L1. This gives each seed the full 2 GiB L1 budget. The runner verifies the seed's MP writes, resets P's GPU prefix cache while keeping the seed's MP KV, then sends the identical ranked target in both arms. Both arms use 1P+3D with round robin, private DRAM caches, and one active sequence on P.
- Both arms generate up to 64 answer tokens at temperature 0. The report scores the 20 measured targets per arm. It preserves the cold seeds and warmup responses alongside them.

#### Run the paired QA benchmark

Start with Steps 1–5 for a fresh four-GPU build and smoke. Run this block in the same allocation. To reuse one of your completed shared builds in a new four-GPU allocation on `gpu-grad-01`, set `ES2_PD_BUILD_JOB` to its job ID. The block fetches the exact launcher commit used in job `33054` from GitHub.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  build_job="${ES2_PD_BUILD_JOB:-$SLURM_JOB_ID}"
  [[ "$build_job" =~ ^[0-9]+$ ]]
  root="$workspace/mp-per-engine/blend-runtime/$build_job"
  launcher_commit=584704b839dae63c1700da83a96e8945525b9b10
  launcher="$root/qa-source-$launcher_commit"
  remote=https://github.com/Kibnelson/evidence_store_2.git
  test -s "$root/runtime-ready"

  if [[ ! -d "$launcher/.git" ]]; then
    git init -q "$launcher"
  fi
  if ! git -C "$launcher" cat-file -e "$launcher_commit^{commit}" 2>/dev/null; then
    git -C "$launcher" fetch --depth=1 --no-tags "$remote" "$launcher_commit"
  fi
  git -C "$launcher" checkout --detach "$launcher_commit"
  git -C "$launcher" diff --exit-code "$launcher_commit" --

  bash "$launcher/scripts/upstream_pd_mp_blend_cases.sh" \
    "$workspace/common/manifest.json" "$root" \
    "$workspace/mp-per-engine/results/$SLURM_JOB_ID/blend" --qa-datasets
)
```

Open `README.md` and `comparison.json` under the printed `blend/paired-qa.*` campaign directory. Check that both arms passed and that each dataset has 10 scored targets per arm. The report shows prefill TTFT, shifted restores, selective recomputation, exact match, and token F1, with links to the raw answers. P TTFT includes the target's cache lookup, restore, and computation. [Fixture preparation](../scripts/upstream_pd_mp_blend_qa_prepare.py)

#### Verified run for job 33054

Both arms passed on December 21, 2026 on `gpu-grad-01` with four RTX A5000 GPUs and driver `595.71.05`. The source build was `fe0e6bf90684933f3d4822de775f15ff54721025`. Both arms verified fixture SHA-256 `4f8512c2ea8ff0d0060d62d476cf123e1fb407230f91f9b70041f0c05be8e795`.

The console logs show one selective-recompute event on every scored Blend target. Each restored 11–13 shifted chunks. Prefix recorded zero shifted chunks. The means below exclude the warmup and seed requests.

| Dataset | Scored targets per arm | Mean Prefix P TTFT (ms) | Mean Blend P TTFT (ms) | Reduction | Blend shifted chunks |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2WikiMQA | 10 | 417.9 | 263.6 | 36.9% | 118 |
| MuSiQue | 10 | 405.3 | 250.9 | 38.1% | 113 |

The recorded campaign is on the Slurm shared filesystem at `/home/slurm/llminference/nbore/es2-upstream-pd/mp-per-engine/results/33054/blend/paired-qa.70rUSZ`. Its generated `README.md` links the answer scores and raw responses. The completed arms are `prefix/results.90QSG0` and `blend/results.ZVaoSJ`. The timings describe one paired run on the selected workloads.

### Prefix storage sweep

Each load level submits the first turn of all its conversations together. Each conversation sends its next turn after its previous response. The three levels contain 34, 69, and 147 turns from the same frozen Chat cohort used for the NIXL-only baseline. Each level starts fresh vLLM workers, private LMCache servers, and a router. The workers use a 4,096-token context and vLLM's default scheduler limits. The router runs with `--policy round_robin`. LMCache uses 256-token chunks and four 2 GiB RAM caches, the same 8 GiB total budget as shared MP and P2P. The launcher defaults to serial tokenization and one thread each for Rayon, OpenMP, MKL, and OpenBLAS. It disables optional vLLM usage reporting. [Frozen cohort](../workloads/upstream_pd_clapnq_25.json.gz) · [Four-GPU NIXL baseline](https://github.com/Kibnelson/evidence_store_2/blob/75c8a95345d659f7fee75048e6d2b56349363373/reports/upstream-pd/nixl-1p3d-32114/README.md)

Run in the same allocation once the storage-only smoke passes for the selected mode. Keep `ES2_PD_STORAGE_MODE` set to that mode. Save the printed campaign directory to compare the three completed sweeps in Step 7.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/mp-per-engine"
  root="$deployment/blend-runtime/$SLURM_JOB_ID"
  launcher="$root/source"
  mode="${ES2_PD_STORAGE_MODE:-memory}"
  case "$mode" in
    memory|independent-l2|shared-l2) ;;
    *) printf 'Choose memory, independent-l2, or shared-l2.\n' >&2; exit 1 ;;
  esac
  results_dir="$deployment/results/$SLURM_JOB_ID/$mode"
  smoke_passed=0
  for summary in "$results_dir"/results.*/pd/summary.json; do
    if [[ -s "$summary" && ( "$mode" == memory || -s "${summary%/*}/l2-probe/summary.json" ) ]]; then
      smoke_passed=1
      break
    fi
  done
  if (( ! smoke_passed )); then
    printf 'Complete the storage-only smoke for %s first.\n' "$mode" >&2
    exit 1
  fi
  campaign="$(mktemp -d "$results_dir/concurrent.XXXXXX")"
  printf 'Campaign directory %s\n' "$campaign"

  for count in 5 10 20; do
    printf '\nRunning %s concurrent conversations in %s mode\n' "$count" "$mode"
    ES2_PD_BLEND=0 ES2_PD_BLEND_PROBE=0 ES2_PD_MATCH_BLEND_PREFILL=0 \
      ES2_PD_DECODERS=3 ES2_PD_GPU_MEMORY_UTILIZATION=0.90 ES2_PD_STORAGE_MODE="$mode" \
      ES2_PD_L2_ROOT="$deployment/l2/$SLURM_JOB_ID/$mode" \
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
- L2 counters record write samples and filesystem-to-DRAM loads. The report counts each directory's final data files and logical bytes once, including the common directory in `shared-l2`. It records these measurements before the separate smoke probe.
- Both connectors can check a request. The first connector with a match supplies the external KV. NIXL comes first on D, and its local LMCache can supply a match when NIXL offers no tokens. [Pinned vLLM connector selection](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py#L492-L539)
- To compare against job 32114, pass its published `evidence/concurrent-1p3d.7QXhe1` directory to `upstream_pd_mp_report.py --nixl`. That historical comparison includes the switch from vLLM's example proxy to the standalone router. The reporter checks the topology, routing policy, model, and ordered prompt receipts. [Report script](../scripts/upstream_pd_mp_report.py)

## 7. Review the results

For the matched prefix and Blend smoke, read the `README.md` printed at the end of Step 5. It links each arm's `pd/blend-probe/summary.json`. For the fresh-build test, both arms' `build-receipt.json` should show `build_mode: source` and the new Slurm job ID. Both arms' `source-commit.txt` and `launcher-commit.txt` should match the clone from Step 2. Once this comparison passes, you can exit the GPU allocation. Its evidence remains on the shared filesystem.

For a storage-only sweep, read `README.md` from the campaign directory printed in Step 6. To review a storage-only smoke, paste the attempt directory printed by the launcher.

```bash
read -r -p 'Smoke results directory: ' results
cat "$results/pd/summary.json" "$results/pd/topology.tsv" "$results/pd/router.json"
cat "$results/pd/storage.json"
if [[ -f "$results/pd/l2-probe/summary.json" ]]; then
  cat "$results/pd/l2-probe/summary.json"
fi
cat "$results"/pd/cache-{prefill,decode0,decode1,decode2}-status.json
cat "$results/source-commit.txt" "$results/launcher-commit.txt" "$results/upstream-pins.tsv" "$results/gpus.csv"
cat "$results/build-receipt.json"
grep -F "vllm-router==" "$results/packages.txt"
```

- The topology lists four distinct cache endpoints. Each status reports a 2 GiB DRAM L1 and 256-token chunks. In `memory` mode each status reports zero L2 adapters. In either L2 mode, each status reports one healthy filesystem adapter with the path recorded in `pd/storage.json`. The independent paths are distinct. All shared paths are the same.
- Fresh workers replay all five turns. Each decoder records positive NIXL traffic with zero failures, and native completion counts sum to five.
- Verify the router version in `build-receipt.json` and `packages.txt`. Inspect `pd/router.json` for the round-robin policy and `pd/router.log` for startup and runtime logs. The build receipt also records the deployment, runtime source commit, and upstream source pins.

If a check fails, inspect the logs and metrics in this results directory. Rerun Step 5 after addressing a serving or replay issue.

After all three sweeps complete, compare them with the mode-specific campaign directories from Step 6. The report checks that the workload and serving settings match and shows the L2 activity, disk footprint, GPU restores, and NIXL traffic for each mode.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/mp-per-engine/blend-runtime/$SLURM_JOB_ID"
  read -r -p 'Memory campaign directory: ' memory_campaign
  read -r -p 'Independent L2 campaign directory: ' independent_campaign
  read -r -p 'Shared L2 campaign directory: ' shared_campaign
  "$root/venv/bin/python" -B "$root/source/scripts/upstream_pd_mp_report.py" \
    "$memory_campaign" --compare-storage "$independent_campaign" \
    --compare-storage "$shared_campaign" --output comparison.md
)
```

## 8. Publish the report to GitHub and verify a fresh pull

The publisher below is for the prefix storage smoke and sweep. The matched Blend experiment keeps its raw evidence in the separate `blend/paired.*` directory.

Run this block after a mode's sweep completes. Select that mode with `ES2_PD_STORAGE_MODE` and repeat the block for each completed mode. It finds the smoke and 5-, 10-, and 20-conversation campaign for that job and mode on the shared filesystem. From a different shell with the shared mount, set `ES2_PD_RESULTS_JOB` to the completed job ID. The archive includes raw replies, metrics, storage receipts, and the L2 probe evidence for the L2 modes. The L2 KV files remain in the separate job L2 directory. The push uses your GitHub SSH credentials.

Memory results use `mp-per-engine-1p3d-<job>` for the report and archive prefix. L2 results use `mp-per-engine-1p3d-<mode>-<job>`. Every mode has its own `results/upstream-pd-<prefix>` branch.

```bash
(
  set -euo pipefail
  umask 077
  job="${ES2_PD_RESULTS_JOB:-${SLURM_JOB_ID:-}}"
  if [[ ! "$job" =~ ^[0-9]+$ ]]; then
    printf 'Run inside the completed allocation or set ES2_PD_RESULTS_JOB to its job ID.\n' >&2
    exit 1
  fi

  mode="${ES2_PD_STORAGE_MODE:-memory}"
  case "$mode" in
    memory) suffix="$job" ;;
    independent-l2|shared-l2) suffix="$mode-$job" ;;
    *) printf 'Choose memory, independent-l2, or shared-l2.\n' >&2; exit 1 ;;
  esac
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  job_base="$workspace/mp-per-engine/results/$job"
  job_results="$job_base/$mode"
  if [[ "$mode" == memory && ! -d "$job_results" ]]; then
    job_results="$job_base"
  fi
  prefix="mp-per-engine-1p3d-$suffix"
  github=https://github.com/Kibnelson/evidence_store_2.git
  push_url=git@github.com:Kibnelson/evidence_store_2.git
  branch="results/upstream-pd-$prefix"
  ref="refs/heads/$branch"
  report="reports/upstream-pd/$prefix"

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

  stage="$(mktemp -d "$workspace/mp-per-engine/publish-$job.$mode.XXXXXX")"
  repo="$stage/source"
  git clone --depth=1 --filter=blob:none --no-tags --single-branch --sparse \
    --branch evidence_store_2_upstream_pd_mp_per_engine "$github" "$repo"
  git -C "$repo" sparse-checkout set --cone scripts third_party/upstream "$report"
  git -C "$repo" switch -c "$branch"
  python3 -B "$repo/scripts/upstream_pd_mp_results.py" \
    --results-dir "$job_results" --storage-mode "$mode" "$repo/$report" "$job"
  (cd "$repo/$report" && sha256sum -c SHA256SUMS)
  git -C "$repo" add -- "$report"
  git -C "$repo" diff --cached --check
  git -C "$repo" commit -m "Archive per-engine MP $mode results for job $job"
  commit="$(git -C "$repo" rev-parse HEAD)"
  printf 'Git publication checkout %s\n' "$repo"
  git -C "$repo" push "$push_url" "HEAD:$ref"
  read -r published _ <<< "$(git ls-remote --refs --exit-code "$github" "$ref")"
  test "$published" = "$commit"
  printf 'Published %s at %s\n' "$branch" "$published"
)
```

On a workstation, run this block in Bash from the directory where you want the review checkout. Enter the storage mode, job ID, and full commit printed by the publisher. Press Enter at the storage-mode prompt for a memory run, including job 33018. `README.md` links the summaries and shows how to extract the raw evidence.

```bash
(
  set -euo pipefail
  read -r -p 'Storage mode [memory]: ' mode
  mode="${mode:-memory}"
  read -r -p 'Slurm job ID: ' job
  read -r -p 'Published Git commit: ' commit
  [[ "$job" =~ ^[0-9]+$ && "$commit" =~ ^[0-9a-f]{40}$ ]]
  case "$mode" in
    memory) suffix="$job" ;;
    independent-l2|shared-l2) suffix="$mode-$job" ;;
    *) printf 'Choose memory, independent-l2, or shared-l2.\n' >&2; exit 1 ;;
  esac
  prefix="mp-per-engine-1p3d-$suffix"
  github=https://github.com/Kibnelson/evidence_store_2.git
  branch="results/upstream-pd-$prefix"
  report="reports/upstream-pd/$prefix"
  checkout="$prefix-git"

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

For a prefix storage sweep, verify the selected modes' Step 8 readbacks before reclaiming the build. The block checks the published mode refs and lists the job runtime and publication checkouts matching a published commit. Type `yes` once to remove the listed paths. Slurm result and L2 directories remain available for analysis, including any failed attempts.

```bash
(
  set -euo pipefail
  job="${SLURM_JOB_ID:?Run inside the completed GPU allocation}"
  [[ "$job" =~ ^[0-9]+$ ]]
  test "$(hostname -s)" = gpu-grad-01
  mountpoint -q /home/slurm/llminference
  github=https://github.com/Kibnelson/evidence_store_2.git
  ref_base="refs/heads/results/upstream-pd-mp-per-engine-1p3d"
  published="$(git ls-remote --refs "$github" \
    "$ref_base-$job" "$ref_base-independent-l2-$job" "$ref_base-shared-l2-$job")"
  if [[ -z "$published" ]]; then
    printf 'Publish and verify a completed mode for job %s in Step 8 first.\n' "$job" >&2
    exit 1
  fi
  printf 'Published evidence %s\n' "$published"

  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/mp-per-engine"
  root="$deployment/blend-runtime/$job"
  if [[ -d "$root" ]]; then
    exec 9>"$root/.smoke.lock"
    flock -n 9
  fi

  shopt -s nullglob
  candidates=("$root")
  for stage in "$deployment"/publish-"$job".*; do
    if [[ -d "$stage/source/.git" ]]; then
      commit="$(git -C "$stage/source" rev-parse HEAD)"
      if awk -v sha="$commit" '$1 == sha { found = 1 } END { exit !found }' <<< "$published"; then
        candidates+=("$stage")
      fi
    fi
  done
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

The GitHub archive retains receipts and measurements. The filesystem KV files live outside the archive. To free L2 space later, use the `l2_root` in each verified attempt's archived `pd/storage.json` to identify its directory after the servers have stopped.
