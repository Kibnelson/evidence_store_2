# Test upstream PD with shared LMCache MP on Slurm

Run one prefill worker and one or three decode workers. Every worker uses `LMCacheMPConnector` with the same node-local 8 GiB LMCache server for CPU offload and prefix reuse. During PD, the pinned upstream proxy routes decode requests round-robin and `MultiConnector` uses NIXL for the current request’s handoff. [Pinned LMCache MP deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/deployment.rst#L121-L127)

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
findmnt -T /home/slurm/llminference -no TARGET,FSTYPE,OPTIONS
findmnt -T /tmp -no TARGET,FSTYPE,OPTIONS
df -h /tmp /home/slurm/llminference
```

**Driver preflight.** The pinned runtime uses CUDA 13.2. CUDA 13.x requires NVIDIA driver branch 580 or newer, and CUDA 13.2 ships with an R595 driver. The prior CUDA 13.2 runs on `gpu-grad-01` used driver `595.71.05`. The build script checks the driver before compiling. [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)

Detach with `Ctrl+b`, then `d`. Reattach from `teach-node-09` with `tmux attach-session -t es2-upstream-pd-mp`.

## 2. Clone EvidenceStore in the GPU allocation

Run Steps 2–5 on `gpu-grad-01`. The selected branch already includes the full vLLM and LMCache source trees. Use a fresh [Git bundle](#bundle-staging) to test an unpublished revision, or clone the published branch from EvidenceStore on GitHub.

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
  cd "/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp/source"
  bash scripts/upstream_pd_sources.sh verify
)
```

## 4. Build the runtime from source

The build compiles vLLM from the tracked source in the job checkout and builds LMCache from its tracked source in the same checkout. It needs `uv`, GCC and G++ 13 or newer, CUDA 13.2 build dependencies, network access for packages and pinned native build dependencies, and enough space in node-local `/tmp`. Both primary source trees come with the EvidenceStore clone. A successful build writes `runtime-ready` and `build-receipt.json`. [Build script](../scripts/upstream_pd_build.sh)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp"
  cd "$root/source"
  bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
)
```

If the build stops, inspect `build.log` under the job root. If Slurm ends the allocation, check its state from the login node with `sacct -j JOB_ID --format=JobID,State,Elapsed,Timelimit,ReqMem,MaxRSS`. After a timeout, start a new 12-hour allocation and repeat Steps 2 through 4. The new job uses fresh local build scratch and reuses the manifest and downloads on shared storage.

Once the build succeeds, keep the allocation open for the smoke test. A subsequent campaign in the same allocation can reuse the built runtime.

## 5. Run the five-turn smoke test

The smoke starts one 8 GiB LMCache server and the requested workers. It seeds the first prompt on P and verifies that a cold decode GPU restores the matching KV from shared CPU. With three decoders, this direct probe targets D0. Fresh workers and a fresh cache then replay all five frozen turns through the upstream proxy. The 1P+3D smoke checks native completions and NIXL transfer counters on D0, D1, and D2. The first start may download the pinned model to `common/`. The smoke defaults to 90% GPU memory utilization and one active sequence per worker. Set `ES2_PD_GPU_MEMORY_UTILIZATION` if the allocation needs a different GPU memory budget, or `ES2_PD_PORT_BASE` if the default loopback range is busy. A retry starts fresh serving processes in the same runtime. [Smoke launcher](../scripts/upstream_pd_smoke.sh)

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

Each load level submits the first turn of all its conversations together. Each conversation sends its next turn after its previous response. The three levels contain 34, 69, and 147 turns from the same frozen Chat cohort used for the NIXL-only baseline. Each level starts fresh vLLM workers and one shared LMCache CPU server. The workers use a 4,096-token context and vLLM's default scheduler limits. The proxy routes decode requests round-robin. LMCache uses an 8 GiB total budget and 256-token chunks. In the four-GPU case, the launcher defaults to serial tokenization and one thread each for Rayon, OpenMP, MKL, and OpenBLAS. It disables optional vLLM usage reporting. [Frozen cohort](../workloads/upstream_pd_clapnq_25.json.gz) · [NIXL-only baseline](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/README.md)

Run in the same allocation after both smoke phases in Step 5 pass. The launcher can reuse that runtime through `ES2_PD_REPLAY_SOURCE` when the launcher checkout and built runtime have the same deployment and tracked upstream source trees. Both commits are recorded in the results.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp"
  launcher="${ES2_PD_REPLAY_SOURCE:-$root/source}"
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
- To build a side-by-side report, add `--nixl` with the NIXL-only campaign directory. Use matching topology, routing, model, and prompt receipts across deployments. The archived NIXL run in this section used 1P+1D. Add `--cache-probe` with the path to Step 5's `cache-probe/summary.json` to include the direct cross-engine reuse measurement. The report script also runs on a workstation with Python 3.10 or newer. [Report script](../scripts/upstream_pd_mp_report.py)

## 7. Read the results and release the allocation

For the concurrent campaign, read `README.md` from the campaign directory printed in Step 6. To review the original smoke, paste its results directory below. Both are already on the shared filesystem.

```bash
read -r -p 'Results directory: ' results
cat "$results/cache-probe/summary.json" "$results/pd/summary.json"
cat "$results/source-commit.txt" "$results/upstream-pins.tsv" "$results/gpus.csv"
cat "$results/build-receipt.json"
```

- The cache probe stores the first prompt through engine A. A cold engine B loads matching KV from the shared LMCache server into its GPU. B has zero GPU prefix hits, at least 512 LMCache hit tokens, and the same generated token IDs as A.
- Fresh workers replay all five turns. The 1P+1D smoke verifies positive NIXL bytes and transfers with zero failures on the first turn. The 1P+3D smoke checks positive NIXL traffic on all decoders and checks that their native completion counts sum to five.
- The build receipt and logs record the project commit, source pins, and runtime used for the test.

If a check fails, inspect the logs and metrics in this results directory. Rerun Step 5 after addressing a serving or replay issue.

After checking the evidence, you can reclaim the deployment’s job-local clone and build directory. The shared downloads, manifest, and results stay on the NFS mount. This command prompts before removing job files. Run `exit` from the GPU shell when you are done.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/mp"
  root="/tmp/$(id -un)/es2-upstream-pd/$SLURM_JOB_ID/mp"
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

## Bundle staging

If the branch is unpublished or GitHub cloning is unavailable from the GPU node, prepare a fresh bundle from the updated branch on your workstation. You can upload it before allocating GPUs. The bundle and manifest go into `$HOME/es2-upstream-pd-inputs` through the login node. Step 2 clones the bundle into node-local scratch and Step 3 copies the manifest to the shared workspace.

```bash
(
  set -euo pipefail
  umask 077
  stage="$(mktemp -d "${TMPDIR:-/tmp}/es2-upstream-pd-mp.XXXXXX")"
  git bundle create "$stage/source.bundle" evidence_store_2_upstream_pd_mp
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
