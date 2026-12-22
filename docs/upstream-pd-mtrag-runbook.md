# Colocated CacheBlend with vLLM Router

Run Qwen3-4B-Instruct-2507 on one or four independent GPUs. Each GPU serves the whole request through a `TP=1` vLLM worker. Each worker owns its own in-process LMCache and uses one active sequence for the layerwise Blend smoke. The router sends complete requests by round robin. There is no prefill-to-decode handoff.

The build uses the official source snapshots in this branch. LMCache Core provides the CUDA operations. The upstream InProcess package provides `LMCacheConnectorV1`'s in-process adapter. The project worker registers the model and adapts the standard RoPE call by dropping the retired dual-chunk keyword when its value is `None`. [Worker adapter](../es2_naive_blend/worker.py) · [Pinned sources](../third_party/UPSTREAM.md) · [Upstream CacheBlend example](https://github.com/LMCache/LMCache_inprocess/blob/ad47085138cc38cdb67bffb88234ce8fdda9d8b3/examples/inprocess/blend/README.md) · [Router 0.1.17 configuration](https://pypi.org/project/vllm-router/0.1.17/)

The project worker also handles the pinned vLLM's packed NHD cache layout. For those pages, a PyTorch adapter copies each head's K and V between vLLM's packed pages and LMCache's separate layerwise buffers. Smoke TTFT includes this compatibility transfer. [Packed KV transfer](../es2_naive_blend/kv_transfer.py)

The project connector supplies the InProcess adapter with the resume field it expects on continuing requests. The pinned vLLM scheduler sends resumed requests in full through its new-request batch. The adapter passes that batch through and uses a temporary metadata copy for the continuing requests. [Scheduler adapter](../es2_naive_blend/connector.py)

## 1. Allocate GPUs

Start on `teach-node-09`. Run the smoke with one GPU. Then use `replicas=4` for the four-worker test. You can run both in the same tmux session with separate Slurm allocations.

```bash
tmux new-session -A -s es2-colocated-blend /bin/bash -il
```

```bash
replicas=1
module load slurm &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus="$replicas" -c 16 --mem="$((48 * replicas))G" \
    -t 12:00:00 --pty /bin/bash -l
```

In the allocation, check the visible GPUs and the shared mount. Use a CUDA 13.2-compatible driver. The existing RTX A5000 runs on this node used driver `595.71.05`.

```bash
printf '%s | job %s | GPUs %s\n' "$(hostname -s)" "$SLURM_JOB_ID" "$CUDA_VISIBLE_DEVICES"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv
findmnt -T /home/slurm/llminference
df -h /home/slurm/llminference /tmp
```

## 2. Clone EvidenceStore and stage MT-RAG

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01
  mountpoint -q /home/slurm/llminference

  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/colocated-runtime/$SLURM_JOB_ID"
  common="$workspace/common"
  branch=evidence_store_2_upstream_pd_naive_blend
  remote=https://github.com/Kibnelson/evidence_store_2.git
  mkdir -p "$root" "$common"

  if [[ ! -d "$root/source/.git" ]]; then
    git clone --depth=1 --single-branch --no-tags --branch "$branch" "$remote" "$root/source"
  fi
  test "$(git -C "$root/source" branch --show-current)" = "$branch"
  git -C "$root/source" log -1 --oneline

  exec 8>"$common/.manifest.lock"
  flock 8
  digest=7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f
  manifest="$common/manifest.json"
  if [[ ! -e "$manifest" ]]; then
    stage="$(mktemp "$common/manifest.XXXXXX")"
    trap 'rm -f -- "$stage"' EXIT
    cp -- "$root/source/workloads/upstream_pd_mtrag_smoke.json" "$stage"
    printf '%s  %s\n' "$digest" "$stage" | sha256sum -c -
    mv -- "$stage" "$manifest"
  fi
  printf '%s  %s\n' "$digest" "$manifest" | sha256sum -c -
)
```

To verify all three vendored trees, run `bash scripts/upstream_pd_sources.sh verify` from the fresh checkout before compiling.

## 3. Build from source

Build in the shared job directory. Downloads are reused from `common`. The build records the project commit, upstream pins, CUDA architectures, and loaded native extensions.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/colocated-runtime/$SLURM_JOB_ID"

  bash "$root/source/scripts/upstream_pd_build.sh" "$root" "$workspace/common"
)
```

Look for `Colocated CacheBlend runtime ready`. The same successful build can be reused on the same GPU architecture for the four-replica smoke. In the new allocation set `ES2_COLOCATED_BUILD_JOB` to the completed build's job ID before Step 4.

## 4. Run the routed smoke

Use a separate launcher checkout so it can receive project fixes while the built source and its receipt remain aligned. The launcher verifies that the upstream trees in the two checkouts match.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  build_job="${ES2_COLOCATED_BUILD_JOB:-$SLURM_JOB_ID}"
  [[ "$build_job" =~ ^[0-9]+$ ]]
  root="$workspace/colocated-runtime/$build_job"
  launcher="$root/smoke-source"
  branch=evidence_store_2_upstream_pd_naive_blend
  remote=https://github.com/Kibnelson/evidence_store_2.git
  test -s "$root/runtime-ready"

  if [[ -d "$launcher/.git" ]]; then
    test "$(git -C "$launcher" remote get-url origin)" = "$remote"
    test "$(git -C "$launcher" branch --show-current)" = "$branch"
    git -C "$launcher" pull --ff-only
  else
    git clone --depth=1 --single-branch --no-tags --branch "$branch" "$remote" "$launcher"
  fi

  bash "$launcher/scripts/upstream_pd_smoke.sh" \
    "$workspace/common/manifest.json" "$root" \
    "$workspace/colocated/results/$SLURM_JOB_ID"
)
```

The smoke checks router readiness and verifies request placement against each worker's native counters. A controlled seed and reordered target use the upstream CacheBlend separator and exercise layerwise reuse on every replica. The five frozen MT-RAG turns check serving and routing with the original prompt tokens. They keep their original formatting for comparison with the PD runs.

Open the printed results directory for raw requests and replies, replica logs, and TTFT receipts. The synthetic Blend probe verifies the engine path. Use the smoke timings for diagnostics. The two modes in the PD runbooks use a different KV path and serving topology.
If another job holds the default loopback ports, set `ES2_COLOCATED_PORT_BASE` to a free base port before running the smoke.
