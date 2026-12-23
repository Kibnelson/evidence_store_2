# Colocated CacheBlend with vLLM Router

Run Qwen3-4B-Instruct-2507 on one or four independent GPUs. Each GPU serves the whole request through a `TP=1` vLLM worker. Each worker owns its own in-process LMCache and uses one active sequence for the layerwise Blend smoke. The router sends complete requests by round robin. There is no prefill-to-decode handoff.

The build uses the official source snapshots in this branch. LMCache Core provides the CUDA operations. The upstream InProcess package provides `LMCacheConnectorV1`'s in-process adapter. The project worker registers the model and adapts the standard RoPE call by dropping the retired dual-chunk keyword when its value is `None`. [Worker adapter](../es2_naive_blend/worker.py) · [Pinned sources](../third_party/UPSTREAM.md) · [Upstream CacheBlend example](https://github.com/LMCache/LMCache_inprocess/blob/ad47085138cc38cdb67bffb88234ce8fdda9d8b3/examples/inprocess/blend/README.md) · [Router 0.1.17 configuration](https://pypi.org/project/vllm-router/0.1.17/)

The project worker also handles the pinned vLLM's packed NHD cache layout. For those pages, a PyTorch adapter copies each head's K and V between vLLM's packed pages and LMCache's separate layerwise buffers. Smoke TTFT includes this compatibility transfer. [Packed KV transfer](../es2_naive_blend/kv_transfer.py)

The project connector supplies the InProcess adapter with the resume field it expects on continuing requests. The pinned vLLM scheduler sends resumed requests in full through its new-request batch. The adapter passes that batch through and uses a temporary metadata copy for the continuing requests. [Scheduler adapter](../es2_naive_blend/connector.py)

Choose either GPU path below. Step 4 runs the smoke on all GPUs assigned to that allocation. After it passes, you can run either warm-cache benchmark from the same shell. [Four-GPU path](#four-gpu-path) · [One-GPU path](#one-gpu-path) · [After the smoke](#6-choose-a-paired-benchmark)

## 1. Allocate GPUs

Open a shell on `teach-node-09`. Use the allocation command for the path you want to test.

```bash
tmux new-session -A -s es2-colocated-blend /bin/bash -il
```

### Four-GPU path

Allocate four GPUs for four independent `TP=1` replicas.

```bash
module load slurm &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=4 -c 16 --mem=192G -t 12:00:00 --pty /bin/bash -l
```

Check the new allocation below. For a fresh build, run `unset ES2_COLOCATED_BUILD_JOB` inside the allocation and follow Steps 2–5. Step 4 starts all four replicas. [Reuse an earlier build](#reuse-an-earlier-build) · [Verified four-GPU smoke](#verified-four-gpu-smoke-for-job-33144)

### One-GPU path

Allocate one GPU for the single-replica smoke.

```bash
module load slurm &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=1 -c 16 --mem=48G -t 12:00:00 --pty /bin/bash -l
```

Check the new allocation below. For a fresh build, run `unset ES2_COLOCATED_BUILD_JOB` inside the allocation and follow Steps 2–5. Step 4 starts one replica. [Reuse an earlier build](#reuse-an-earlier-build) · [Verified one-GPU smoke](#verified-one-gpu-smoke-for-job-33089)

### Check the allocation

Confirm that `CUDA_VISIBLE_DEVICES` contains four or one assigned devices for your chosen path and that the shared filesystem is mounted. Use a CUDA 13.2-compatible driver. The RTX A5000 run on this node used driver `595.71.05`.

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

### Reuse an earlier build

Choose the build before Step 4. If you finished Steps 2 and 3 in this allocation, leave `ES2_COLOCATED_BUILD_JOB` unset so both the smoke and benchmarks use `$SLURM_JOB_ID`.

To skip Steps 2 and 3 in a new allocation, select a completed shared build by exporting `ES2_COLOCATED_BUILD_JOB` with its numeric job ID before Step 4. For example, `export ES2_COLOCATED_BUILD_JOB=33089` selects job `33089` for GPUs with compute capability 8.6. The shared runtime directory and manifest must be available. Step 4 checks the build against the assigned GPUs. Results always use the active allocation's job ID.

## 4. Run the routed smoke

Run this block inside the chosen allocation. The launcher starts one worker for each assigned GPU. Keep all four devices visible for the four-GPU smoke. The separate `smoke-source` checkout pulls the latest branch changes and verifies that its upstream trees match the built runtime. To retry after a launcher update, rerun this step using the existing build.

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

### Verified four-GPU smoke for job 33144

On December 22, 2026, Step 4 passed on `gpu-grad-01` using the runtime built in job `33144`. Each of the four replicas served a seed and its reordered target. Check `"replicas": 4` and the replica assignments in `colocated/summary.json`.

| Check | Observed |
| --- | --- |
| Reordered Blend targets | Each replica restored 406 KV tokens and selected 61 indices |
| Frozen MT-RAG replay | Replica order `3 → 1 → 2 → 0 → 3` over all five turns |

```text
/home/slurm/llminference/nbore/es2-upstream-pd/colocated/results/33144/results.91A8uG
```

### Verified one-GPU smoke for job 33089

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

## 6. Choose a paired benchmark

Once Step 4 passes, the smoke for your chosen GPU count is complete. Stay in the same allocation and keep the build selected for that smoke. For the fresh build in job `33144`, leave `ES2_COLOCATED_BUILD_JOB` unset. If you set it to `33089` after the smoke, run `unset ES2_COLOCATED_BUILD_JOB` so the benchmark uses the current job's build.

Run the paired command once for each workload you want to measure. Both workloads use the first assigned GPU so the seed and measured requests reach the same replica. [2WikiMQA and MuSiQue with workload=qa](#7-compare-prefix-and-blend-on-2wikimqa-and-musique) · [MT-RAG with workload=mtrag](#8-compare-prefix-and-blend-on-mt-rag-conversations)

## 7. Compare Prefix and Blend on 2WikiMQA and MuSiQue

This benchmark uses the same 22 questions, reference answers, and six passages per question as the MP Blend run. The colocated fixture adds native InProcess separators to both modes. The unscored seed asks the same question with rotated passages and an extra instruction in its suffix. The target restores the ranked passage order and uses its own question suffix. Both modes receive identical token IDs for each corresponding request. [Colocated fixture](../workloads/colocated_blend_qa.json.gz) · [MP experiment](https://github.com/Kibnelson/evidence_store_2/blob/43c0f29420bda08c818319548cc9bea20d0e53e6/docs/upstream-pd-mtrag-runbook.md#2wikimqa-and-musique-with-warm-passage-kv)

Each mode starts a fresh replica and clears its private 2 GiB LMCache through a job-local Unix socket before each question. The seed writes the passages into that cache, and the target goes through the same router to the same worker. The GPU prefix cache is disabled in both modes. Prefix uses native 256-token LMCache prefix chunks. Blend looks up the delimited passages and selectively recomputes rows after loading their KV. [Packed NHD compatibility adapter](../es2_naive_blend/worker.py)

For a fresh build, run this after the smoke passes. To resume with an already validated build in a new allocation, set `ES2_COLOCATED_BUILD_JOB` to that build's job ID and use its existing `smoke-source` checkout. Keep `workload=qa` for this example. The block uses the first assigned GPU so the seed and target reach the same replica. The GPU selection applies only to this block. [Pause and resume](../README.md#pause-and-resume)

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  : "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU assignment}"
  workload=qa
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  build_job="${ES2_COLOCATED_BUILD_JOB:-$SLURM_JOB_ID}"
  [[ "$build_job" =~ ^[0-9]+$ ]]
  root="$workspace/colocated-runtime/$build_job"
  launcher="$root/smoke-source"
  results="$workspace/colocated/results/$SLURM_JOB_ID"
  test -s "$root/runtime-ready"
  git -C "$launcher" pull --ff-only
  printf 'Job %s | build %s | benchmark GPU %s\n' \
    "$SLURM_JOB_ID" "$build_job" "${CUDA_VISIBLE_DEVICES%%,*}"
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}" \
    bash "$launcher/scripts/colocated_blend_paired.sh" \
      "$workspace/common/manifest.json" "$root" "$results" "$workload"
)
```

Check `README.md` and `comparison.json` under the printed `paired-qa.*` directory. Each arm's `colocated/topology.tsv` records the GPU used by the replica. Each dataset has ten scored targets per mode. Seeds and one warmup per dataset remain in the raw results. The report compares worker TTFT, exact match, token F1, restored KV tokens, and native Blend selection counts. Worker TTFT includes cache lookup, restoration, prefill, and first-token generation on the colocated replica. The current fixture shares fewer than 256 leading tokens between each seed and target, so the prefix arm expects zero target restores.

### Verified QA run for job 33089

Both modes passed on one RTX A5000 on `gpu-grad-01` on December 21, 2026, using launcher `454dad9`. Native Blend restored KV and ran selective recomputation on all 20 scored targets. It restored 3,422–3,950 tokens on the scored 2WikiMQA targets and 3,341–3,622 on MuSiQue.

| Dataset | Scored targets per mode | Mean worker TTFT, Prefix → Blend | TTFT reduction | Exact match, Prefix → Blend | Token F1, Prefix → Blend |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2WikiMQA | 10 | 432.35 → 243.03 ms | 43.8% | 10.0% → 30.0% | 24.3% → 36.9% |
| MuSiQue | 10 | 422.98 → 237.99 ms | 43.7% | 40.0% → 40.0% | 52.7% → 52.7% |

The results cover these selected questions with seeded passage KV. The Prefix and Blend figures use the same token IDs within the colocated run. The MP experiment measures prefill-worker TTFT in 1P+3D and uses different token boundaries.

Read the aggregate table and raw answer links in the campaign's generated `README.md`. The Prefix arm is `prefix/results.YyPFgH` and the Blend arm is `blend/results.42EHhp`.

```text
/home/slurm/llminference/nbore/es2-upstream-pd/colocated/results/33089/paired-qa.EjJuw3
```

### Verified QA repeat for job 33144

Both modes passed on December 22, 2026 using one replica in the four-GPU allocation and the runtime built in job `33144`. For all 20 scored Blend targets, the restored-token and recomputation selection counts match job `33089` question by question.

The console timings put mean Blend worker TTFT at 242.1 ms on 2WikiMQA and 238.0 ms on MuSiQue. The means for job `33089` were 243.0 ms and 238.0 ms.

The generated `README.md` and `comparison.json` hold the full paired comparison and raw answer links. The Prefix arm is `prefix/results.7GMbWq` and the Blend arm is `blend/results.iyW08R`.

```text
/home/slurm/llminference/nbore/es2-upstream-pd/colocated/results/33144/paired-qa.yCCAvj
```

## 8. Compare Prefix and Blend on MT-RAG conversations

This example replays the three conversations from the MP warm-thread run. Each mode sends all 28 turns in order. Turn 1 warms the worker's private LMCache, and the 25 later turns contribute to the latency summary. The runner clears the cache at each conversation boundary. Both modes allow up to 128 answer tokens per turn. [MP warm-thread runbook](https://github.com/Kibnelson/evidence_store_2/blob/43c0f29420bda08c818319548cc9bea20d0e53e6/docs/upstream-pd-mtrag-runbook.md#warm-mt-rag-with-turn-1) · [Colocated MT-RAG fixture](../workloads/colocated_blend_mtrag.json.gz)

| Conversation | Total turns | Measured turns per mode |
| --- | ---: | ---: |
| IBM Cloud dialog nodes | 9 | 8 |
| West Nile reporting | 10 | 9 |
| NASA Mars sample collection game | 9 | 8 |

Both colocated modes use the same derived token IDs. The fixture keeps the same retrieved passages in rank order and adds native InProcess separators. It places the archived dialogue history after the evidence so the growing history does not cut off the passage lookup. Each turn uses its frozen history, so generation differences do not carry into later prompts. Step 4 still replays the exact original five-turn MT-RAG smoke.

Use the paired command with `workload=mtrag`. It selects one GPU from either allocation so consecutive turns reach the same replica. Open `README.md` and `comparison.json` under the printed `paired-mtrag.*` directory, alongside all 56 raw responses and worker evidence. The report shows per-turn worker TTFT, restored tokens, and native recomputation. Native lookup can stop at the first uncached passage. The report distinguishes passage reuse from cache hits on the instruction and labels. [Paired command in Step 7](#7-compare-prefix-and-blend-on-2wikimqa-and-musique)

The paired MT-RAG GPU run is pending. Jobs `33089` and `33144` verified the original five-turn smoke with one and four replicas, and both passed the paired QA example.
