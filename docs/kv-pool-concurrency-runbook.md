# KV pool concurrency Slurm runbook

This test runs six frozen three-turn Chat RAG conversations on the V2 native NIXL 1P3D deployment. P hands off prompt KV to D0. D1 and D2 stay idle. At each offered conversation count, the driver submits the selected conversations' next turn together and waits for the batch to finish before submitting another turn. Later prompts include frozen prior Q&A so the input tokens match across arms. Compare per-engine and shared LMCache in both memory and disk at the same pool size and offered count. Each arm starts with fresh workers and empty caches. Workers keep their GPU prefix caches warm between turns within the arm. [Experiment plan](kv-pool-concurrency-plan.md) · [Frozen inputs](../workloads/kv-pool-concurrency-chat-v1.json)

The prompt has 1,032 tokens and the output budget is eight tokens. With 16 tokens per GPU block, each fully materialized request can occupy 65 blocks. One additional slot per engine is reserved. LMCache uses 256-token objects. The prompt fits four complete objects plus eight tail tokens. The aggregate LMCache L1 budget is 8 GB in both topologies. The engine sequence limit is six and the batch-token budget is 6,240 in every arm.

| Pool argument | Usable slots per engine | Configured slots per engine | Expected KV backing per GPU |
| ---: | ---: | ---: | ---: |
| `2` | 130 | 131 | 309,067,776 B |
| `4` | 260 | 261 | 615,776,256 B |
| `6` | 390 | 391 | 922,484,736 B |

## 1. Start a fresh allocation

On `teach-node-09`, start a regular tmux session.

```bash
tmux new-session -A -s es2-kv-pool /bin/bash -il
```

Inside tmux, load Slurm and request the four-GPU allocation.

```bash
module unload slurm 2>/dev/null || true
module load slurm &&
  command -v srun &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=4 -c 16 --mem=192G -t 12:00:00 --pty /bin/bash -l
```

On `gpu-grad-01`, check the job, assigned GPUs, and scratch space. Detach with `Ctrl+b` followed by `d`. From the same login host, use `tmux attach-session -t es2-kv-pool` to return to the allocation shell.

```bash
printf 'Host %s | job %s | GPUs %s\n' \
  "$(hostname -s)" "${SLURM_JOB_ID:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total --format=csv
df -h /tmp
```

## 2. Materialize the source and build the instrumented NIXL runtime

Use a branch containing the concurrency launcher and the GPU pool trace hook, or use the reviewed Git bundle. `KV_POOL_SOURCE_BRANCH` defaults to `kv-block-lifecycle`. The build copies the verified local vLLM and LMCache sources into new runtime scratch and applies the checked-in patches there. It needs `uv` on `PATH` or at `/tmp/$(id -un)/uv-bin/uv`. Budget about 40 GiB of free disk scratch before a fresh build. The Run 3 build started with 43 GiB and left 22 GiB. Allow additional space if the model cache needs to be downloaded.

The checkout command uses `/tmp/$(id -un)/es2-lifecycle-donors` by default. Point `EVIDENCESTORE_LIFECYCLE_DONORS` at an existing verified `third_party/checkouts` directory or [stage the three donor checkouts](kv-block-lifecycle-runbook.md#stage-the-local-donors-if-needed). The frozen synthetic fixture already contains the token IDs used by the launcher.

### Stage the bundle if using one

Copy `kv-pool-concurrency.bundle` and `SHA256SUMS` into a scratch directory on `teach-node-09`. In a second login terminal, set `bundle_dir` to that directory and `job` to the GPU allocation printed in Step 1. Verify the bundle and stream it to the job's node-local scratch.

```bash
(
  set -euo pipefail
  bundle_dir=/tmp/REPLACE_WITH_LOGIN_SCRATCH
  job=REPLACE_WITH_JOB_ID
  cd "$bundle_dir"
  sha256sum -c SHA256SUMS
  module load slurm
  srun --jobid="$job" --overlap --gres=none -N 1 -n 1 -c 1 bash -c '
    set -euo pipefail
    umask 077
    root="/tmp/$(id -un)/es2-concurrency-${SLURM_JOB_ID:?}"
    mkdir -p "$root"
    cat > "$root/kv-pool-concurrency.bundle"
  ' < kv-pool-concurrency.bundle
)
```

Back in the allocation shell, export the bundle path for the build block below. Leave this variable unset when pulling from GitHub.

```bash
export KV_POOL_SOURCE_BUNDLE="/tmp/$(id -un)/es2-concurrency-$SLURM_JOB_ID/kv-pool-concurrency.bundle"
```

### Check out the source and build

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the four-GPU Slurm allocation}"
  test "$(hostname -s)" = gpu-grad-01
  node="/tmp/$(id -un)"
  root="$node/es2-concurrency-$SLURM_JOB_ID"
  branch="${KV_POOL_SOURCE_BRANCH:-kv-block-lifecycle}"
  mkdir -p "$root"
  df -h "$root"
  export GIT_SSH_COMMAND='ssh -o BatchMode=yes'
  source_url=git@github.com:Kibnelson/evidence_store_2.git
  clone_args=(--depth=1)
  if [[ -n "${KV_POOL_SOURCE_BUNDLE:-}" ]]; then
    source_url="$(realpath -e -- "$KV_POOL_SOURCE_BUNDLE")"
    git bundle list-heads "$source_url" "refs/heads/$branch" | grep -F " refs/heads/$branch"
    clone_args=()
  fi

  if [[ -d "$root/source/.git" ]]; then
    current_branch="$(git -C "$root/source" branch --show-current)"
    if [[ "$current_branch" != "$branch" ]]; then
      printf 'Existing checkout is on %s. Use that branch or start with a fresh checkout.\n' "$current_branch" >&2
      exit 1
    fi
    git -C "$root/source" pull --ff-only "$source_url" "$branch"
  else
    git clone "${clone_args[@]}" --single-branch --no-tags --branch "$branch" "$source_url" "$root/source"
  fi
  cd "$root/source"
  git log -1 --oneline
  if [[ ! -s scripts/lifecycle_concurrency.py || ! -s scripts/lifecycle_concurrency_memory.py ||
        ! -s workloads/kv-pool-concurrency-chat-v1.json ]] ||
     ! grep -q 'vllm_gpu_pool_state' third_party/lifecycle/vllm.patch; then
    printf 'This checkout lacks the concurrency workload or trace hooks. Use the reviewed bundle or branch.\n' >&2
    exit 1
  fi
  donors="${EVIDENCESTORE_LIFECYCLE_DONORS:-$node/es2-lifecycle-donors}"
  python3 -B scripts/checkout_sources.py --from-checkouts "$donors" vllm lmcache mt-rag

  export EVIDENCESTORE_PD_HANDOFF=nixl
  export EVIDENCESTORE_LIFECYCLE_CHECKOUTS="$root/source/third_party/checkouts"
  commit="$(git rev-parse HEAD)"
  receipt="$root/activation-nixl-$commit.path"
  if [[ ! -s "$receipt" ]] || [[ ! -r "$(cat "$receipt")" ]]; then
    build_receipt="$(mktemp "$root/activation-build.XXXXXX")"
    bash scripts/lifecycle_runtime.sh "$build_receipt" 2>&1 | tee "$root/runtime-$commit.log"
    mv -- "$build_receipt" "$receipt"
  fi
  source "$(cat "$receipt")"
  test -s "$EVIDENCESTORE_LIFECYCLE_RUNTIME/check/runtime.json"
  python -B scripts/lifecycle_concurrency.py --help
  df -h "$root"
)
```

The receipt name ties the runtime to the source commit. Rebuild from clean pinned inputs after changing the trace patch. [Runtime build and recovery](kv-block-lifecycle-runbook.md#resume-an-interrupted-runtime-build)

## 3. Run one stage at a time

Start with `KV_POOL_SIZES=2` and `KV_POOL_COUNTS=1`, the defaults below. Run the same block again with `KV_POOL_COUNTS=2` after the first inspection. The two settings accept space-separated lists. Each invocation prints the fresh batch directory and gives every arm its own results and disk directory.

| Stage | `KV_POOL_SIZES` | `KV_POOL_COUNTS` | Review |
| --- | --- | --- | --- |
| Smoke | `2` | `1` | Check three prompt and output receipts in each of the four arms. Confirm the observed pool dimensions and a completed NIXL handoff. |
| Overlap | `2` | `2` | Check six receipts per arm. Inspect engine admission, overlapping GPU work, and live slot occupancy before raising the offered count. |
| First excess offered load | `2` | `3` | Locate any request wait and the slot release or capacity change that preceded its admission. |
| Finish small pool | `2` | `4 5 6` | Check how the measured peak, waits, and eviction reasons change with more offered work. |
| Larger pools | `4 6` | `1 2 3 4 5 6` | Repeat the full offered-count sweep for both larger capacities. |

Every stage runs `memory/per_engine`, `memory/shared_engine`, `disk/per_engine`, and `disk/shared_engine` for each setting. The complete matrix contains 72 arms. Use a node-local direct-I/O filesystem for disk mode. `KV_POOL_DISK_ROOT` can point at additional node-local disk scratch. A six-conversation disk arm has a conservative payload budget of `6 × 3 × 4 × 2 × 37,748,736 B`, about 5.06 GiB, counting both P and D stores before reuse. Retaining the entire disk tier sweep calls for about 106.31 GiB at that bound. Build, model cache, logs, traces, and package space are additional.

For limited scratch, set `KV_POOL_RECLAIM_DISK=1` to remove each completed arm's disposable LMCache object files after its receipts have been written. Retained logs contain object keys, I/O records, and slot maps. The object files contain the cached KV payloads. Leave this setting at its default of `0` if those payloads are needed for a later check.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the four-GPU Slurm allocation}"
  test "$(hostname -s)" = gpu-grad-01
  root="/tmp/$(id -un)/es2-concurrency-$SLURM_JOB_ID"
  cd "$root/source"
  commit="$(git rev-parse HEAD)"
  receipt="$root/activation-nixl-$commit.path"
  test -s "$receipt"
  source "$(cat "$receipt")"
  export EVIDENCESTORE_PD_HANDOFF=nixl EVIDENCESTORE_PD_COLD_D=0

  read -r -a pools <<< "${KV_POOL_SIZES:-2}"
  read -r -a counts <<< "${KV_POOL_COUNTS:-1}"
  fixture=workloads/kv-pool-concurrency-chat-v1.json
  batch="$(mktemp -d "$root/runs.XXXXXX")"
  disk_root="${KV_POOL_DISK_ROOT:-$root/disk}/${batch##*/}"
  mkdir -p "$disk_root"
  printf 'Batch %s\nDisk tiers %s\n' "$batch" "$disk_root"
  printf '%s\n' "${pools[@]}" > "$batch/planned-pools.txt"
  printf '%s\n' "${counts[@]}" > "$batch/planned-counts.txt"
  printf '%s\n' "$commit" > "$batch/source-commit.txt"
  sha256sum "$fixture" > "$batch/fixture.sha256"
  cp -- "$EVIDENCESTORE_LIFECYCLE_RUNTIME/check/runtime.json" "$batch/runtime.json"
  cp -- "$EVIDENCESTORE_LIFECYCLE_RUNTIME/check/sources.json" "$batch/sources.json"
  findmnt -T "$disk_root" -o TARGET,SOURCE,FSTYPE

  for pool in "${pools[@]}"; do
    for offered in "${counts[@]}"; do
      for mode in memory disk; do
        for topology in per_engine shared_engine; do
          phase="pool${pool}-n${offered}-${mode}-${topology}"
          disk=()
          if [[ "$mode" == disk ]]; then
            df -h "$disk_root"
            disk=(--disk-dir "$disk_root/$phase")
          fi
          python -B scripts/lifecycle_concurrency.py \
            --fixture "$fixture" --pool-requests "$pool" --conversations "$offered" \
            --mode "$mode" --topology "$topology" --run-dir "$batch/$phase" \
            --port-base "${KV_POOL_PORT_BASE:-18700}" --timeout 900 --sample-interval 0.2 \
            "${disk[@]}" 2>&1 | tee "$batch/$phase.launch.log"
          test -s "$batch/$phase/summary.json"
          test -s "$batch/$phase/requests.jsonl"
          if [[ "$mode" == disk && "${KV_POOL_RECLAIM_DISK:-0}" == 1 ]]; then
            arm_disk="$disk_root/$phase"
            [[ -d "$arm_disk" && -O "$arm_disk" && ! -L "$arm_disk" ]]
            rm -rf --one-file-system -- "$arm_disk"
            printf 'Reclaimed completed arm disk tier %s\n' "$arm_disk"
          fi
        done
      done
    done
  done
)
```

For example, run `export KV_POOL_SIZES=2 KV_POOL_COUNTS=2` in the allocation shell before repeating this block for the overlap gate. If a phase fails, inspect its launch log and worker logs in the printed batch. Select the relevant settings again and rerun into a fresh batch after fixing the failure.

## 4. Verify requests, slot pressure, and storage paths

Set `batch` to the printed batch path. The readout verifies that each arm produced `3 × offered` request receipts and compares the output hashes for matched requests. The receipts also contain reference answers and generated token IDs. Decode those IDs with the pinned tokenizer to inspect answer content.

```bash
batch=/tmp/nbore/es2-concurrency-REPLACE_JOB/runs.REPLACE_BATCH
python3 -B - "$batch" <<'PY'
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

batch = Path(sys.argv[1])
summaries = sorted(batch.glob("pool*/summary.json"))
if not summaries:
    raise SystemExit("No arm summaries found. Use the printed batch path.")
matched = defaultdict(dict)
for path in summaries:
    phase = path.parent.name
    pool_size, offered, mode, topology = re.fullmatch(r"pool(\d+)-n(\d+)-(memory|disk)-(.+)", phase).groups()
    summary = json.loads(path.read_text())
    rows = [json.loads(line) for line in (path.parent / "requests.jsonl").read_text().splitlines()]
    prompts = {row["request_key"]: row["prompt_sha256"] for row in rows}
    outputs = {row["request_key"]: row["output_sha256"] for row in rows}
    if len(rows) != 3 * int(offered) or len(rows) != summary["requests_completed"] or len(rows) != len(prompts):
        raise SystemExit(f"Unexpected request count in {phase}")
    matched[pool_size, offered][mode, topology] = prompts, outputs
    print(f"\n{phase} · {len(rows)} completed requests")
    memory = summary["memory"]["phases"]["measured"]
    for uuid, peak in memory["gpu_used_mib_peak_by_uuid"].items():
        total = memory["gpu_total_mib_by_uuid"].get(uuid)
        print(f"{uuid}: {peak} MiB peak sampled device memory used / {total} MiB total")
    for worker in ("p0", "d0", "d1", "d2"):
        pool = summary["gpu_pool"].get(worker, {})
        if pool.get("status") != "observed":
            print(worker, "no measured pool updates")
            continue
        evictions = pool["gpu_evictions_by_reason"]
        uuids = memory.get("workers", {}).get(worker, {}).get("sampled_gpu_uuids", [])
        gpu = uuids[0] if len(uuids) == 1 else "GPU memory attribution unresolved"
        print(worker, gpu,
              f'{pool["peak_referenced_slots"]}/{pool["usable_slots"]} peak live slots',
              f'{pool["min_reusable_slots"]} minimum reusable',
              f'{evictions.get("capacity", 0)} capacity evictions',
              f'{summary["allocation_refusals_by_engine"].get(worker, 0)} denied allocation attempts',
              f'{summary["gpu_pool_all_phases"][worker]["gpu_evictions_by_reason"].get("reset", 0)} teardown reset evictions')
        if pool["first_capacity_reuse"]:
            example = pool["first_capacity_reuse"]
            print(f'  Physical slot #{example["physical_block_id"]} reused, '
                  f'generation {example["evicted_generation"]} → {example["allocated_generation"]}')
    storage = summary["storage"]
    offered_objects = storage["distinct_offered_objects_per_active_server"]
    print(f"LMCache distinct prompt objects offered per active server: {offered_objects}")
    for server, counts in storage["by_active_server"].items():
        print(f'  {server}: {counts["distinct_objects_copied_to_cpu"]} copied to CPU, '
              f'{counts["distinct_objects_written_to_disk"]} written to disk, '
              f'{counts["failed_store_receipts"]} failed store receipts')
for (pool_size, offered), arms in matched.items():
    print(f"\nPool {pool_size} · offered {offered} · {len(arms)}/4 completed arms")
    pairs = [(('memory', 'per_engine'), ('memory', 'shared_engine')),
             (('disk', 'per_engine'), ('disk', 'shared_engine')),
             (('memory', 'per_engine'), ('disk', 'per_engine')),
             (('memory', 'shared_engine'), ('disk', 'shared_engine'))]
    for left, right in pairs:
        if left in arms and right in arms:
            prompts, outputs = arms[left]
            other_prompts, other_outputs = arms[right]
            if prompts != other_prompts:
                raise SystemExit(f"Unmatched prompt inputs for {left} and {right}")
            mismatches = [key for key in sorted(outputs) if outputs[key] != other_outputs[key]]
            print(left, right, "output mismatches", mismatches)
expected = {
    f"pool{pool}-n{offered}-{mode}-{topology}"
    for pool in (batch / "planned-pools.txt").read_text().splitlines()
    for offered in (batch / "planned-counts.txt").read_text().splitlines()
    for mode in ("memory", "disk")
    for topology in ("per_engine", "shared_engine")
}
missing = expected - {path.parent.name for path in summaries}
if missing:
    raise SystemExit("Incomplete batch. Missing summaries for " + ", ".join(sorted(missing)))
PY
```

Report P and D0 separately. Use D1 and D2 to confirm the intended idle baseline. `summary.json` contains `gpu_pool`, sampled `memory`, native D0 `nixl` counter deltas, and `storage`. `memory-samples.jsonl` and `client-events.jsonl` carry the timed samples and client events. For each arm, review the following evidence.

| Measurement | Evidence to report |
| --- | --- |
| Offered, waiting, and active work | Count driver submissions and recorded arrivals. Use scheduler running, waiting, and scheduled work to find the observed peak and actual overlap. A burst size describes the driver. |
| GPU memory allocation | Record device memory used and total memory by GPU UUID. Attribute it to an engine only when its process or GPU UUID identifies the device consistently. The configured block count determines the KV backing allocation. Device memory also includes model and runtime allocations. |
| Live KV pressure | Join `vllm_gpu_pool_state` by worker, pool ID, and timestamp. Compare `referenced_slots` with `usable_slots`, including references retained for a pending NIXL transfer. `reusable_slots` include available slots holding zero-reference cached data. Track `cached_slots` alongside them. Use slot IDs and generations to confirm reuse. |
| Capacity wait | Join `vllm_gpu_slots_unavailable` to the request's later allocation. The receipt records the attempted allocation's required slots, reusable slots, reservations, and watermark. Use client send and scheduler work timestamps to locate the wait. Report remote-KV and scheduler-limit waits separately. A count of denied attempts includes repeated scheduler attempts for the same request. |
| Eviction and preemption | Count `vllm_gpu_block_evicted` by worker and reason. A `capacity` eviction displaces a cached prefix during slot reuse. A `reset` eviction clears cached mappings. Report request preemptions and recomputation separately, with the corresponding scheduler events. |
| Handoff and LMCache | Join P and D request keys to NIXL block or transfer receipts. Compare native NIXL counters at arm scope. Report LMCache CPU placement, completed direct disk I/O, and LMCache GPU restores separately. Compare distinct offered objects to completed stores per server. LMCache can skip a store under tier pressure. In disk mode, each accepted object requires a disk completion receipt. |
| Output checks | Keep the frozen fixture, request receipts, output token counts and hashes, and any output differences alongside the measured timings. |

At the first pool boundary, show a request's arrival, denied allocation, and eventual admission, with elapsed time and the surrounding pool states. Full use requires a measured state with `referenced_slots == usable_slots` and `reusable_slots == 0`. To show eviction and reuse, match a `capacity` eviction to a later allocation by worker, pool ID, and physical block ID, then check that the slot generation increased. The backing tensor stays allocated as vLLM reuses slots, so device memory can remain flat through these events. If the offered load never exhausts the pool, report the observed peak and the wait evidence. Timings come from instrumented single-node runs.

## 5. Preserve a batch for review

The batch contains the frozen fixtures, requests, raw traces, worker and launch logs, per-arm summaries, GPU and engine metric samples, and runtime receipts. Archive the batch directory while the allocation is available. The LMCache disk tiers are in the separate path printed in Step 3.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the allocation that produced the batch}"
  root="/tmp/$(id -un)/es2-concurrency-$SLURM_JOB_ID"
  batch=runs.REPLACE_WITH_PRINTED_SUFFIX
  [[ "$batch" == runs.* && "$batch" != */* && -d "$root/$batch" ]]
  cd "$root"
  tar -czf "$batch.tar.gz" -- "$batch"
  sha256sum "$batch.tar.gz" | tee "$batch.tar.gz.sha256"
  printf 'Archive %s/%s.tar.gz\n' "$root" "$batch"
)
```

From a second `teach-node-09` terminal, copy the archive from the running GPU allocation to login scratch and verify its checksum.

```bash
(
  set -euo pipefail
  umask 077
  module load slurm
  job=REPLACE_WITH_JOB_ID
  batch=runs.REPLACE_WITH_PRINTED_SUFFIX
  node="/tmp/$(id -un)"
  mkdir -p "$node"
  review="$(mktemp -d "$node/es2-kv-pool-review.XXXXXX")"
  archive="$node/es2-concurrency-$job/$batch.tar.gz"

  cd "$review"
  srun --jobid="$job" --overlap --gres=none -N 1 -n 1 -c 1 cat "$archive" > "$batch.tar.gz"
  srun --jobid="$job" --overlap --gres=none -N 1 -n 1 -c 1 cat "$archive.sha256" > "$batch.tar.gz.sha256"
  sha256sum -c "$batch.tar.gz.sha256"
  printf 'Verified copy %s/%s.tar.gz\n' "$review" "$batch"
)
```

Keep the verified archive on the team's chosen storage before reclaiming scratch. Use the printed per-batch disk path to identify the disk state belonging to that run.
