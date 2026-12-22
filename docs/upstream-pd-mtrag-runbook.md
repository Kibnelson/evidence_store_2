# Colocated CacheBlend with vLLM Router

Run Qwen3-4B-Instruct-2507 on one or four independent GPUs. Each GPU serves the whole request through a `TP=1` vLLM worker. Each worker owns its own in-process LMCache and uses one active sequence for the layerwise Blend smoke. The router sends complete requests by round robin. There is no prefill-to-decode handoff.

The build uses the official source snapshots in this branch. LMCache Core provides the CUDA operations. The upstream InProcess package provides `LMCacheConnectorV1`'s in-process adapter. The project worker registers the model and adapts the standard RoPE call by dropping the retired dual-chunk keyword when its value is `None`. [Worker adapter](../es2_naive_blend/worker.py) · [Pinned sources](../third_party/UPSTREAM.md) · [Upstream CacheBlend example](https://github.com/LMCache/LMCache_inprocess/blob/ad47085138cc38cdb67bffb88234ce8fdda9d8b3/examples/inprocess/blend/README.md) · [Router 0.1.17 configuration](https://pypi.org/project/vllm-router/0.1.17/)

The project worker also handles the pinned vLLM's packed NHD cache layout. For those pages, a PyTorch adapter copies each head's K and V between vLLM's packed pages and LMCache's separate layerwise buffers. Smoke TTFT includes this compatibility transfer. [Packed KV transfer](../es2_naive_blend/kv_transfer.py)

The project connector supplies the InProcess adapter with the resume field it expects on continuing requests. The pinned vLLM scheduler sends resumed requests in full through its new-request batch. The adapter passes that batch through and uses a temporary metadata copy for the continuing requests. [Scheduler adapter](../es2_naive_blend/connector.py)

For a fresh run, complete Steps 1–5 with one GPU. Job `33089` passed this smoke on one RTX A5000. The [four-GPU follow-up](#6-run-the-four-replica-smoke) checks round-robin distribution across independent replicas.

## 1. Allocate GPUs

Start on `teach-node-09`. Use one GPU for the first smoke. You can use the same tmux session for the four-worker test in a separate Slurm allocation.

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

Build in the shared job directory. The GPU node needs `uv` on `PATH` or in `~/.local/bin`, GCC/G++ 13 or newer, and access to download dependencies and the model if they are missing from `common`. The build records the project commit, upstream pins, CUDA architectures, and loaded native extensions.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/colocated-runtime/$SLURM_JOB_ID"

  bash "$root/source/scripts/upstream_pd_build.sh" "$root" "$workspace/common"
)
```

Look for `Colocated CacheBlend runtime ready`. The completed runtime stays under `$workspace/colocated-runtime/$SLURM_JOB_ID` and can serve other allocations with the same GPU architecture.

## 4. Run the routed smoke

Use the separate `smoke-source` checkout for the launcher. It pulls the latest branch changes and verifies that its upstream trees match the built runtime. To retry a smoke after a launcher update, rerun this step and reuse the existing build.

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

The smoke sends one seed prompt per replica to warm its private cache. The next round sends a reordered prompt back to each seeded replica and checks its logs for KV restoration and selective recomputation. The five frozen MT-RAG turns then check serving and round-robin routing with their original token IDs. The synthetic prompts exercise the Blend path.

If another job holds the default loopback ports, set `ES2_COLOCATED_PORT_BASE` to a free base port before running the smoke.

## 5. Verify the result

A pass ends with `Colocated Blend smoke passed`. The printed results directory contains `colocated/summary.json`, the raw responses, TTFT from the workers' native metrics, and the replica and router logs. The top-level `source-commit.txt` and `launcher-commit.txt` record the two revisions. If a request returns HTTP 500, inspect its `response-error.body` and the traceback in the corresponding `colocated/replica-*.log`.

On December 21, 2026, job `33089` passed on `gpu-grad-01` with one RTX A5000 and the `bf84447` launcher. The run captured the following on replica 0.

| Check | Observed |
| --- | --- |
| Reordered Blend target | 406 tokens restored and 61 indices selected |
| Synthetic seed and target TTFT | 129.20 ms seed, 357.77 ms target |
| Frozen MT-RAG replay | All five turns completed, with TTFT of 88.79–114.20 ms |

The seed and target are different prompts. Use their TTFTs as smoke diagnostics.

```text
/home/slurm/llminference/nbore/es2-upstream-pd/colocated/results/33089/results.zkxqDG
```

## 6. Run the four-replica smoke

The four-replica run is pending. From `teach-node-09`, repeat Step 1 with `replicas=4`. To reuse the successful build from job `33089`, run this inside the new allocation, then go directly to Step 4. Keep the shared runtime directory and common manifest available.

```bash
export ES2_COLOCATED_BUILD_JOB=33089
```

For a fresh build, leave `ES2_COLOCATED_BUILD_JOB` unset and run Steps 2–4 in the new allocation. A four-GPU pass requires four successful seed/target pairs, one per replica, and all five MT-RAG turns in round-robin order. Results go under the new Slurm job ID in either case.
