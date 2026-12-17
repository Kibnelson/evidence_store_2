# Test upstream PD with LMCache P2P on Slurm

Run one prefill and one decode worker on two GPUs, each with its own LMCache server. A coordinator lets the two servers discover each other for peer KV reads. The five-turn PD replay uses NIXL for the current request’s handoff. The peer probe exercises the localhost path for functional validation. [Pinned PD deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst) · [Pinned localhost P2P setup](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/p2p.rst#L216-L289)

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

On `teach-node-09`, start or attach to a tmux session.

```bash
tmux new-session -A -s es2-upstream-pd-p2p /bin/bash -il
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

Detach with `Ctrl+b`, then `d`. Reattach from `teach-node-09` with `tmux attach-session -t es2-upstream-pd-p2p`.

## 2. Clone EvidenceStore in the GPU allocation

Run Steps 2–5 on `gpu-grad-01`. The selected branch already includes the full vLLM and LMCache source trees. Use a fresh [Git bundle](#bundle-staging) to test an unpublished revision, or clone the published branch from EvidenceStore on GitHub.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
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
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  cd "/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p/source"
  bash scripts/upstream_pd_sources.sh verify
)
```

## 4. Build the runtime from source

The build compiles vLLM from the tracked source in the job checkout and builds LMCache from its tracked source in the same checkout. It needs `uv`, GCC and G++ 13 or newer, CUDA 13.2 build dependencies, network access for packages and pinned native build dependencies, and enough space in node-local `/tmp`. Both primary source trees come with the EvidenceStore clone. A successful build writes `runtime-ready` and `build-receipt.json`. [Build script](../scripts/upstream_pd_build.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p"
  cd "$root/source"
  bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
)
```

If the build stops, inspect `build.log` under the job root. If Slurm ends the allocation, check its state from the login node with `sacct -j JOB_ID --format=JobID,State,Elapsed,Timelimit,ReqMem,MaxRSS`. A new allocation on the same GPU node can reuse a completed runtime at its original path. Set `ES2_PD_RUNTIME_ROOT` to the earlier job's `p2p` directory when it still contains `runtime-ready` and the matching source checkout. Repeat Steps 2 through 4 if the build was incomplete or its scratch directory is unavailable.

Once the build succeeds, keep the allocation open for the smoke test. A subsequent campaign in the same allocation can reuse the built runtime.

## 5. Run the five-turn smoke test

This test uses the fixed MT-RAG manifest staged in Step 3 and the runtime built in Step 4. Its first start may download the pinned model to `common/`. It defaults to 90% GPU memory utilization and one active sequence. Set `ES2_PD_GPU_MEMORY_UTILIZATION` if the allocation needs a different GPU memory budget, or `ES2_PD_PORT_BASE` if the default loopback range is busy. A retry starts fresh serving processes in the same runtime. [Smoke launcher](../scripts/upstream_pd_smoke.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/p2p"
  root="${ES2_PD_RUNTIME_ROOT:-/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p}"
  cd "$root/source"
  bash scripts/upstream_pd_smoke.sh "$workspace/common/manifest.json" "$root" \
    "$deployment/results/$SLURM_JOB_ID"
)
```

## 6. Run 5, 10, and 20 concurrent conversations

Keep one prefill worker and one decode worker. Each worker has a 4 GiB LMCache CPU server. Each load level starts fresh workers, caches, and a coordinator, then submits the first turn of all its conversations together. Later turns follow in order within each conversation. The levels cover 34, 69, and 147 turns from the same frozen MT-RAG Chat cohort used for NIXL-only and shared MP. Use a 4,096-token context and the default vLLM scheduler limits. [Frozen cohort](../workloads/upstream_pd_clapnq_25.json.gz) · [Shared MP and NIXL comparison](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/README.md)

When reusing a runtime built from an earlier revision, set `ES2_PD_REPLAY_SOURCE` to a checkout of the concurrent launcher. The launcher verifies that both checkouts use the same deployment and upstream source trees. Set `ES2_PD_P2P_PROBE` to the `cache-probe/summary.json` file from Step 5 to include the direct peer-probe evidence alongside the sweep.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="${ES2_PD_RUNTIME_ROOT:-/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p}"
  launcher="${ES2_PD_REPLAY_SOURCE:-$root/source}"
  results_dir="$workspace/p2p/results/$SLURM_JOB_ID"
  mkdir -p "$results_dir"
  campaign="$(mktemp -d "$results_dir/concurrent.XXXXXX")"
  printf 'Campaign directory %s\n' "$campaign"

  for count in 5 10 20; do
    printf '\nRunning %s concurrent conversations\n' "$count"
    bash "$launcher/scripts/upstream_pd_smoke.sh" "$workspace/common/manifest.json" \
      "$root" "$campaign" --concurrent "$count"
  done

  report_args=()
  if [[ -n "${ES2_PD_P2P_PROBE:-}" ]]; then
    report_args+=(--cache-probe "$ES2_PD_P2P_PROBE")
  fi
  "$root/venv/bin/python" -B "$launcher/scripts/upstream_pd_p2p_report.py" \
    "$campaign" --output "$campaign/README.md" "${report_args[@]}"
  cat "$campaign/README.md"
)
```

Each attempt preserves native scrapes from both vLLM workers and both LMCache servers. The report shows chunks read from a peer into CPU memory, chunks restored from CPU to GPU, decoder NIXL traffic, and worker queueing. Add `--nixl` and `--mp` to compare with the archived NIXL-only and shared MP campaigns. The comparison checks the frozen cohort and ordered prompt receipts. [Report script](../scripts/upstream_pd_p2p_report.py)

## 7. Read the results and release the allocation

For the concurrent campaign, open the campaign `README.md` on the shared filesystem. To review the smoke, paste the smoke results directory printed by the launcher.

```bash
read -r -p 'Results directory: ' results
cat "$results/cache-probe/summary.json" "$results/pd/summary.json"
cat "$results/source-commit.txt" "$results/upstream-pins.tsv" "$results/gpus.csv"
cat "$results/build-receipt.json"
```

- Both LMCache servers register and discover each other. After engine A seeds the first prompt, engine B has zero GPU prefix hits and at least 512 LMCache hit tokens. The metrics show chunks read from the peer and loaded into B’s GPU. A and B generate the same token IDs.
- Fresh workers replay all five turns and show positive NIXL bytes and transfers with zero failures on the first turn.
- The build receipt and logs record the project commit, source pins, and runtime used for the test.

If a check fails, inspect the logs and metrics in this results directory. Rerun Step 5 after addressing a serving or replay issue.

After checking the evidence, you can reclaim the deployment’s job-local clone and build directory. The shared downloads, manifest, and results stay on the NFS mount. This command prompts before removing job files. Run `exit` from the GPU shell when you are done.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/p2p"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p"
  results="$(realpath -e "${results:?Read the results first}")"
  test "$(dirname "$results")" = "$(realpath -e "$deployment/results/$SLURM_JOB_ID")"
  test -s "$results/pd/summary.json"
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

## 8. Run P2P with one prefill and three decode workers

Use a new four-GPU allocation on `gpu-grad-01`. Start one vLLM worker and one LMCache server per GPU. Each LMCache server gets 2 GiB of CPU cache and must discover the other three peers through the coordinator. The upstream vLLM proxy assigns decode requests round-robin after prefill completes. Use the same proxy routing when running the four-GPU NIXL-only and shared MP baselines. [Pinned proxy](../third_party/checkouts/vllm/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py)

From the login node, run the allocation command below. Use a dedicated tmux session for the four-GPU run.

```bash
module load slurm &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=4 -c 16 --mem=192G -t 12:00:00 --pty /bin/bash -l
```

Inside the allocation, set `ES2_PD_DECODERS=3` and use the updated launcher. Set `ES2_PD_RUNTIME_ROOT` to reuse an existing completed P2P runtime on the same node, and `ES2_PD_REPLAY_SOURCE` to the updated launcher checkout if it is separate. The launcher checks that the runtime covers the allocated GPUs' CUDA architectures. If you need to build, keep `ES2_PD_DECODERS=3` set during Step 4.

Four-worker startup defaults to `TOKENIZERS_PARALLELISM=false` and one thread each for Rayon, OpenMP, MKL, and OpenBLAS. It also sets `VLLM_NO_USAGE_STATS=1` to skip the optional usage-reporting thread. The launcher still collects the native Prometheus counters. To retry in the same allocation with an earlier launcher after a thread-creation error, set these variables when you invoke it. Use the same settings for the four-GPU baselines.

```bash
TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 \
  MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1 \
  bash "$HOME/es2-p2p-1p3d/run-1p3d.sh"
```

The four-GPU launcher configures the pinned upstream PD test proxy and connectors. The smoke checks, frozen prompt replay, and metric collection run in the EvidenceStore harness. Each attempt records the runtime source commit, launcher commit, and pinned upstream trees. [Upstream runtime and EvidenceStore configuration](../README.md#upstream-pd-runtime-and-evidencestore-configuration)

Run the smoke and begin the sweep after it passes. The smoke reads the seed prompt from P's cache into a cold D0 GPU, then restarts the workers and verifies five PD turns across D0–D2. The concurrent sweeps keep the same frozen prompts and scheduler settings used in Step 6.

```bash
(
  set -euo pipefail
  export ES2_PD_DECODERS=3
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="${ES2_PD_RUNTIME_ROOT:-/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p}"
  launcher="${ES2_PD_REPLAY_SOURCE:-$root/source}"
  results="$workspace/p2p/results/$SLURM_JOB_ID"
  manifest="$workspace/common/manifest.json"
  mkdir -p "$results"

  smoke="$(mktemp -d "$results/smoke-1p3d.XXXXXX")"
  bash "$launcher/scripts/upstream_pd_smoke.sh" "$manifest" "$root" "$smoke"
  probes=("$smoke"/results.*/cache-probe/summary.json)
  test "${#probes[@]}" -eq 1
  test -s "${probes[0]}"

  campaign="$(mktemp -d "$results/concurrent-1p3d.XXXXXX")"
  printf 'Campaign directory %s\n' "$campaign"
  for count in 5 10 20; do
    bash "$launcher/scripts/upstream_pd_smoke.sh" "$manifest" "$root" "$campaign" --concurrent "$count"
  done
  "$root/venv/bin/python" -B "$launcher/scripts/upstream_pd_p2p_report.py" \
    "$campaign" --output "$campaign/README.md" --cache-probe "${probes[0]}"
  cat "$campaign/README.md"
)
```

Check the completed requests and NIXL counters for D0, D1, and D2 before comparing aggregate traffic. Native scrapes also preserve each server's peer reads, GPU restores, and CPU evictions. The report requires matching worker counts, routing, cohort, and prompt receipts for side-by-side comparisons.

## 9. Run the matched NIXL and shared MP baselines

Use the same four-GPU allocation and compiled runtime as Step 8. Keep the upstream round-robin proxy, frozen MT-RAG cohorts, and thread settings. `ES2_PD_DEPLOYMENT=nixl` selects the upstream `NixlConnector` alone. `ES2_PD_DEPLOYMENT=mp` selects NIXL and LMCache MP with all four workers connected to one 8 GiB CPU cache. The P2P setup divides that same CPU cache budget among four servers.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="${ES2_PD_RUNTIME_ROOT:-/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/p2p}"
  launcher="${ES2_PD_REPLAY_SOURCE:-$root/source}"
  manifest="$workspace/common/manifest.json"
  export ES2_PD_DECODERS=3 ES2_PD_GPU_MEMORY_UTILIZATION=0.90
  export TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VLLM_NO_USAGE_STATS=1

  for deployment in nixl mp; do
    results="$workspace/$deployment/results/$SLURM_JOB_ID"
    mkdir -p "$results"
    smoke="$(mktemp -d "$results/smoke-1p3d.XXXXXX")"
    ES2_PD_DEPLOYMENT="$deployment" bash "$launcher/scripts/upstream_pd_smoke.sh" \
      "$manifest" "$root" "$smoke"

    campaign="$(mktemp -d "$results/concurrent-1p3d.XXXXXX")"
    printf '%s campaign %s\n' "$deployment" "$campaign"
    for count in 5 10 20; do
      ES2_PD_DEPLOYMENT="$deployment" bash "$launcher/scripts/upstream_pd_smoke.sh" \
        "$manifest" "$root" "$campaign" --concurrent "$count"
    done
  done
)
```

Use the P2P campaign as the report input. Pass the two baseline campaign directories with `--nixl` and `--mp` to `scripts/upstream_pd_p2p_report.py`. The report links each cohort's receipt and includes per-decoder NIXL counters and shared or per-server LMCache activity where applicable.

## Bundle staging

If the branch is unpublished or GitHub cloning is unavailable from the GPU node, prepare a fresh bundle from the updated branch on your workstation. You can upload it before allocating GPUs. The bundle and manifest go into `$HOME/es2-upstream-pd-inputs` through the login node. Step 2 clones the bundle into node-local scratch and Step 3 copies the manifest to the shared workspace.

```bash
(
  set -euo pipefail
  umask 077
  stage="$(mktemp -d "${TMPDIR:-/tmp}/es2-upstream-pd-p2p.XXXXXX")"
  git bundle create "$stage/source.bundle" evidence_store_2_upstream_pd_p2p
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
