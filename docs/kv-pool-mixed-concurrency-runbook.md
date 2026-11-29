# Mixed-size KV pool concurrency on Slurm

Measure how the native 1P3D scheduler admits long and short Chat requests, releases P's references, and reuses evicted GPU slots. Each run uses **130 usable 16-token slots per engine**, plus the reserved slot. P and the serving decoder use NIXL/UCX for the handoff. LMCache runs per engine or shared, with either CPU memory or direct-I/O disk storage. The decoder's GPU prefix cache stays warm between turns within an arm.

The driver submits three waves, one turn per selected conversation in each wave. Each submitted request proceeds through prefill, handoff, and decode on the native path. The driver records submission order and actual dispatch separately. Requests finish and release slots according to the observed scheduler and connector events. Hashes of the frozen prompts identify the matching turns across all arms. [Frozen mixed workload](../workloads/kv-pool-concurrency-chat-mixed-v1.json)

## Experiment matrix

| Offered conversations | Submission order within each turn wave | What to inspect |
| ---: | --- | --- |
| 1 | Long | One complete request lifecycle and the 65-slot cold allocation. |
| 2 | Long, Long | Whether live references reach 130 and P has zero reusable slots. |
| 3 | Long, Long, Short | Whether the 10-slot request waits at zero and what release precedes its admission. |
| 4 | Long, Long, Short, Long | Whether the fourth arrival is denied at 55 reusable slots and what makes enough capacity available. |
| 5 | Long, Long, Short, Long, Short | Whether a short request behind an older long request is considered when the short one could fit. |
| 6 | Long, Long, Short, Long, Short, Long | Which requests wait, which old generations are evicted, and what KV later turns reuse. |

| Request class | Prompt tokens | Output budget | Cold prompt GPU slots | Complete LMCache objects |
| --- | ---: | ---: | ---: | ---: |
| Long | 1,032 | 8 | 65 | 4 |
| Short | 152 | 8 | 10 | 0 |

The short request still has a native NIXL path. On a cold decoder, its 152 prompt tokens span 10 destination blocks. The measured local prefix can reduce that transfer on a later turn. When reviewing 55 reusable slots, 65 is the threshold for a cold long request. If a short release adds the missing 10 while a long still occupies 65, the receipts can establish that ordering. A preceding long release, connector completion, or queue decision may produce a different measured sequence.

The full matrix is **48 arms per repeat**. It covers six offered counts, two decode routing policies, two LMCache topologies, and two storage modes. The `fixed_d0` arm sends all decode requests to D0. The `least_inflight` arm chooses among D0, D1, and D2 after P returns handoff metadata. With tied in-flight counts, it prefers the conversation's previous decoder. Each arm launches fresh workers and caches.

## 1. Open a durable four-GPU allocation

On `teach-node-09`, open tmux and request the allocation from inside it.

```bash
tmux new-session -A -s es2-kv-mixed /bin/bash -il
```

```bash
module unload slurm 2>/dev/null || true
module load slurm &&
  command -v srun &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=4 -c 16 --mem=192G -t 12:00:00 --pty /bin/bash -l
```

```bash
printf 'Host %s | job %s | GPUs %s\n' \
  "$(hostname -s)" "${SLURM_JOB_ID:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=uuid,name,memory.total,driver_version --format=csv
df -h /tmp
```

Detach with `Ctrl+b` then `d`. Reattach on the same login host with `tmux attach-session -t es2-kv-mixed`.

## 2. Stage the reviewed source

Use the reviewed `kv-pool-mixed-v1.bundle` and its `SHA256SUMS`. On the Mac, set `KV_MIXED_BUNDLE_DIR` to the directory containing those two files. Use the same commands after the team regenerates the bundle from a reviewed source commit.

```bash
(
  set -euo pipefail
  cd "${KV_MIXED_BUNDLE_DIR:?Set the directory containing the reviewed bundle}"
  shasum -a 256 -c SHA256SUMS
  login="${KV_MIXED_LOGIN:-nbore@teach-node-09.cs.mcgill.ca}"
  inbox="$(ssh "$login" 'umask 077; mktemp -d "/tmp/$(id -un)-es2-mixed.XXXXXX"')"
  scp kv-pool-mixed-v1.bundle SHA256SUMS "$login:$inbox/"
  printf 'Login inbox %s\n' "$inbox"
)
```

In a second login terminal, set `KV_MIXED_JOB` to the active job ID and `KV_MIXED_INBOX` to the printed inbox. Relay the bundle into the GPU node's scratch and check its digest there.

```bash
(
  set -euo pipefail
  module load slurm
  cd "${KV_MIXED_INBOX:?Set the printed login inbox}"
  sha256sum -c SHA256SUMS
  read -r digest _ < SHA256SUMS
  srun --jobid="${KV_MIXED_JOB:?Set the active GPU job ID}" --overlap --gres=none \
    -N 1 -n 1 -c 1 --chdir=/tmp bash -c '
      set -euo pipefail
      umask 077
      root="/tmp/$(id -un)/es2-kv-mixed-${SLURM_JOB_ID:?}"
      mkdir -p "$root"
      stage="$(mktemp "$root/source.XXXXXX")"
      trap '\''rm -f -- "$stage"'\'' EXIT
      cat > "$stage"
      printf "%s  %s\n" "$1" "$stage" | sha256sum -c -
      mv -- "$stage" "$root/kv-pool-mixed-v1.bundle"
    ' bundle-relay "$digest" < kv-pool-mixed-v1.bundle
)
```

If the team publishes the same reviewed source on a Git branch, set `KV_MIXED_SOURCE` and `KV_MIXED_BRANCH` in the allocation shell to use that repository and branch. The default below uses the verified bundle.

## 3. Verify local pins and build the mixed-trace runtime

Inside the allocation, verify pristine local vLLM and LMCache donor checkouts. The runtime copies them into build scratch and applies the reviewed patches. Use `EVIDENCESTORE_LIFECYCLE_DONORS` for another local donor path. Allow space for a fresh runtime, its package cache, the model cache, the current arm's KV payloads, and the retained traces. Earlier builds used roughly 21 GiB of additional node-local space with caches present. [Stage the local donors if needed](kv-block-lifecycle-runbook.md#stage-the-local-donors-if-needed)

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01
  node="/tmp/$(id -un)"
  root="$node/es2-kv-mixed-$SLURM_JOB_ID"
  mkdir -p "$root"
  df -h "$root"
  source_url="${KV_MIXED_SOURCE:-$root/kv-pool-mixed-v1.bundle}"
  branch="${KV_MIXED_BRANCH:-kv-pool-mixed-v1}"
  if [[ ! -d "$root/source/.git" ]]; then
    git clone --single-branch --no-tags --branch "$branch" "$source_url" "$root/source"
  fi
  cd "$root/source"
  git log -1 --oneline
  test -s scripts/lifecycle_mixed_sweep.py
  test -s scripts/lifecycle_mixed_analysis.py
  test -s workloads/kv-pool-concurrency-chat-mixed-v1.json
  grep -q '"vllm_kv_release_applied"' third_party/lifecycle/vllm.patch
  donors="${EVIDENCESTORE_LIFECYCLE_DONORS:-$node/es2-lifecycle-donors}"
  python3 -B scripts/checkout_sources.py --from-checkouts "$donors" vllm lmcache
  python3 -B scripts/checkout_sources.py --verify vllm lmcache
  export EVIDENCESTORE_PD_HANDOFF=nixl
  export EVIDENCESTORE_LIFECYCLE_CHECKOUTS="$root/source/third_party/checkouts"
  commit="$(git rev-parse HEAD)"
  receipt="$root/activation-nixl-$commit.path"
  if [[ ! -s "$receipt" || ! -r "$(cat "$receipt")" ]]; then
    staged_receipt="$(mktemp "$root/activation.XXXXXX")"
    bash scripts/lifecycle_runtime.sh "$staged_receipt" 2>&1 | tee "$root/runtime-$commit.log"
    mv -- "$staged_receipt" "$receipt"
  fi
  source "$(cat "$receipt")"
  test -s "$EVIDENCESTORE_LIFECYCLE_RUNTIME/check/runtime.json"
  python -B scripts/lifecycle_mixed_sweep.py --help
  df -h "$root"
)
```

The sweep checks the activated runtime's patch digests against this source checkout. A new patch needs a matching build receipt. [Runtime build and recovery](kv-block-lifecycle-runbook.md#resume-an-interrupted-runtime-build)

## 4. Run one offered-count stage at a time

Set up the allocation shell once. The fixed submission gap defaults to zero. Keep that value for the primary comparison. A separate campaign with a positive gap can test the effect of staggered arrivals. The gap only governs when the driver submits a request.

```bash
root="/tmp/$(id -un)/es2-kv-mixed-${SLURM_JOB_ID:?Run inside the GPU allocation}"
cd "$root/source"
source "$(cat "$root/activation-nixl-$(git rev-parse HEAD).path")"
batch="$root/campaign"
repeats=1
gap_ms=0
port_base=18700
```

Start with one offered conversation. This runs all eight routing, topology, and storage combinations at that count.

```bash
python -B scripts/lifecycle_mixed_sweep.py "$batch" --through 1 \
  --repeats "$repeats" --submission-gap-ms "$gap_ms" --port-base "$port_base" --reclaim-disk

python -B scripts/lifecycle_mixed_analysis.py "$batch" --allow-incomplete \
  --output-dir "$root/review-through-1"
```

Rerun the sweep with `--through 2`, then `3`, `4`, `5`, and `6` as each checkpoint is reviewed. A passed arm with matching receipts is skipped. On retry, the launcher moves earlier incomplete logs and traces to `failed/` and creates fresh workers and disk objects. Read the arm's `*.launch.log` and per-worker logs on failure. Check the active job and any remaining listeners before retrying an interrupted arm. The port base may be changed for a retry.

```bash
through=2
python -B scripts/lifecycle_mixed_sweep.py "$batch" --through "$through" \
  --repeats "$repeats" --submission-gap-ms "$gap_ms" --port-base "$port_base" --reclaim-disk

python -B scripts/lifecycle_mixed_analysis.py "$batch" --allow-incomplete \
  --output-dir "$root/review-through-$through"
```

The default plan includes counts 1–6. A small separate smoke campaign can use `--counts 1 --routings fixed_d0 --modes memory --topologies per_engine`. Choose `--repeats` before starting a campaign. Repeats use fresh arms and make it possible to count how often the natural 55-slot wait and short-release sequence occurs. The plan binds the source, input, runtime, and submission settings to the campaign directory.

Disk mode uses direct I/O on a filesystem outside RAM. At six offered conversations there are four long conversations. Even if every long turn writes four objects on both P and D before reuse, the arm's KV payload is bounded by `4 × 3 × 4 × 2 × 37,748,736 B`, about **3.38 GiB** for this fixture. `--reclaim-disk` removes only a completed arm's temporary LMCache object payloads. Its raw receipts, logs, prompts, memory samples, and object identities remain available. Omit the option to retain the payloads.

## 5. Analyze the native receipts in V3

Run the full analyzer after the last stage. Without `--allow-incomplete`, the analyzer checks the planned matrix for missing arms.

```bash
python -B scripts/lifecycle_mixed_analysis.py "$batch" --output-dir "$root/v3"
```

| Output | How to read it |
| --- | --- |
| `comparison.md` and `summary.json` | Match routing, LMCache topology, mode, offered count, and repeat. Read waits by short and long request class. Check decoder assignment and LMCache bytes separately from NIXL bytes. |
| `repeat-NN-<routing>-timeline-v3.md` | Open a cache category and offered count. Start with the shared-clock wave table, then open a single conversation and its three familiar V3 turn tables. |
| `repeat-NN-<routing>-slot-events.jsonl` | Review the raw-backed slot events with the worker, pool, physical block ID and generation. Use the exact slot identity when checking an eviction and later allocation. |

For each mixed wave, follow the queue head, the request's required and reusable slots, the owner that releases its references, the capacity evictions, and the new assignment. A release increases reusable slots when the last reference drops. An eviction removes an old cached entry when a slot is recycled. A later allocation increments the same physical slot's generation. The disk object receipt has separate identity and timing.

| Evidence | What it establishes |
| --- | --- |
| P submit, HTTP dispatch, arrival, scheduler admission decision, and denied allocation | Separate offered order from scheduler order. A native admission attempt records the observed queue and available capacity. A request listed behind the head can wait without its own denied allocator attempt. |
| Scheduler request release, applied release ID, reference counts, and pool checkpoint | Match the releasing request directly to reusable capacity. Cached zero-reference slots remain available for prefix reuse until reclaimed. |
| Per-slot capacity eviction and new allocation | Follow the old cached block hash and generation to the later generation of the physical slot. Keep teardown reset events separate. |
| NIXL KV ready, connector sender and child completion, LMCache GPU-copy completion, and local GPU hits | Explain which connector or request phase was holding P's references. Disk writes and reads have their own server and object receipts. |
| Later-turn prefix lookup, model-write receipt, or restore | Check whether a later turn actually needed an evicted prefix and how it obtained that KV. |

For the short-release case, require native receipts for all steps before reporting it. Look for a short denial requiring 10 with zero reusable, a long denial requiring 65 with 55 reusable, then an identified short release and the long grant. Keep the earlier long request's reference state visible across this sequence. Some runs may follow a different order. Report the sequences that occurred and how often.

The historical all-long fixed-D0 archive gives a reference for the matching long prompts and pool pressure. Its timings also reflect a different Slurm allocation. To include that reference, extract its verified `traces.tar.gz.part-*` and pass the extraction root to `--baseline`. [Published fixed-D0 archive](https://github.com/Kibnelson/evidence_store_2/tree/103b8bdee08168914b135ca350dd76f79940eec9/reports/lifecycle/kv-pool-30870-fixed-d0)

## 6. Verify, transfer, and reclaim scratch

On the GPU node, package the receipts and finished V3 analysis after the analyzer passes. This excludes the separate LMCache object payload directory. It includes the campaign plan, runtime receipt, frozen inputs, per-arm logs, raw traces, and V3 outputs.

```bash
(
  set -euo pipefail
  umask 077
  root="/tmp/$(id -un)/es2-kv-mixed-${SLURM_JOB_ID:?}"
  batch="$root/campaign"
  package="$(mktemp -d "$root/archive.XXXXXX")"
  (
    flock -n 9
    python -B "$root/source/scripts/lifecycle_mixed_analysis.py" "$batch" \
      --output-dir "$root/v3"
    tar --exclude='campaign/disk-work' --exclude='campaign/.sweep.lock' \
      -czf "$package/mixed-kv-traces.tar.gz" -C "$root" campaign v3
  ) 9>>"$batch/.sweep.lock"
  cd "$package"
  sha256sum mixed-kv-traces.tar.gz > SHA256SUMS
  sha256sum -c SHA256SUMS
  printf 'GPU archive directory %s\n' "$package"
)
```

From the login host, set `KV_MIXED_JOB` to the active job and `KV_MIXED_GPU_ARCHIVE` to the printed directory. Relay the files into login-node scratch while the GPU allocation is available.

```bash
(
  set -euo pipefail
  umask 077
  module load slurm
  job="${KV_MIXED_JOB:?Set the active GPU job ID}"
  gpu_archive="${KV_MIXED_GPU_ARCHIVE:?Set the printed GPU archive directory}"
  inbox="$(mktemp -d "/tmp/$(id -un)-es2-mixed-results.XXXXXX")"
  for file in mixed-kv-traces.tar.gz SHA256SUMS; do
    srun --jobid="$job" --overlap --gres=none -N 1 -n 1 -c 1 --chdir=/tmp \
      cat "$gpu_archive/$file" > "$inbox/$file"
  done
  cd "$inbox"
  sha256sum -c SHA256SUMS
  printf 'Verified login archive directory %s\n' "$inbox"
)
```

From the Mac, set `KV_MIXED_RESULT_INBOX` to the printed login location and `KV_MIXED_REVIEW_DIR` to a new review directory. Run this from the reviewed source checkout.

```bash
(
  set -euo pipefail
  umask 077
  login="${KV_MIXED_LOGIN:-nbore@teach-node-09.cs.mcgill.ca}"
  inbox="${KV_MIXED_RESULT_INBOX:?Set the verified login archive directory}"
  review="${KV_MIXED_REVIEW_DIR:?Set a new local review directory}"
  mkdir -m 700 "$review"
  for file in SHA256SUMS mixed-kv-traces.tar.gz; do
    scp "$login:$inbox/$file" "$review/"
  done
  (cd "$review" && shasum -a 256 -c SHA256SUMS)
  tar -xzf "$review/mixed-kv-traces.tar.gz" -C "$review"
  python3 -B scripts/lifecycle_mixed_analysis.py "$review/campaign" \
    --output-dir "$review/readback-v3"
)
```

Once the archive readback is verified, inspect the job's exact scratch paths with `du -xhd1 "$root"` and `df -h "$root"` before reclaiming them. Release the Slurm allocation from the login host with `scancel "$KV_MIXED_JOB"` after GPU work and transfer complete. [Scratch cleanup reference](kv-block-lifecycle-runbook.md)
