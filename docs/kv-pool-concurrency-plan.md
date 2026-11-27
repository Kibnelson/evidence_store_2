# Controlled KV pool concurrency experiment

Start with six synthetic three-turn Chat conversations. Run one conversation as a smoke check, then offer 2, 3, 4, 5, and 6 conversations concurrently. Keep the prompts, routing, and GPU pool size identical when comparing the two LMCache topologies or tiers. [Slurm runbook](kv-pool-concurrency-runbook.md) · [Frozen conversations, prompts, and token IDs](../workloads/kv-pool-concurrency-chat-v1.json)

## Six conversations to share

The evidence in the fixture supplies one answer and a distractor on each turn. Turns 2 and 3 refer back to earlier Q&A. These are fictional cases. The fixture includes the full question, evidence, reference answer, rendered prompt, and token IDs for every turn.

| ID | Conversation | Turn 1 answer | Turn 2 answer | Turn 3 answer |
| --- | --- | --- | --- | --- |
| `alder-17` | Cold-storage sample | Bay Spruce | 2–8 C | Night Integrity |
| `beacon-26` | Radio relay | Harbor Tower | Channel 14 | Coastal Operations |
| `cedar-34` | Archive folio | Shelf Delta | 45 percent | Index Team |
| `dune-43` | Greenhouse tray | Tray Amber | 30 milliliters | Bench Lead |
| `ember-52` | Ferry safety kit | Locker Seven | Every 14 days | Deck Officer |
| `flint-61` | Workshop wheel order | Rack Indigo | 80 units | Wheel Lead |

The prompt starts with a case ID and fixed instructions, then includes any previous Q&A, current evidence, the current question, and the answer cue. Text labelled `Calibration` controls length. The instructions tell the model to ignore it. The six cases have distinct first 16-token blocks, so there is no shared starting block between independent conversations. Each case has a stable **288-token prefix** across its turns. Later turns can reuse their own history and can match at least one complete 256-token LMCache object if that object is available.

All 18 prompts were tokenized with the recorded Qwen3-4B tokenizer and verified at **1,032 tokens**. The fixture stores a hash of each token-ID array. Each prompt spans **four full LMCache objects plus eight tail tokens**. Request eight generated tokens and cap each sequence at 1,040 tokens. The 1,032-token prompt and its output budget occupy **65 GPU KV blocks** with 16 tokens per block.

## Fixed KV capacity

Keep the same vLLM model, precision, 16-token GPU block size, 256-token LMCache object size, and native NIXL handoff as Run 3. Keep the launcher’s 75% GPU memory profiling target. Use the block override as the capacity control. Each engine has one reserved slot in addition to its usable pool. [Engine launch configuration](../scripts/lifecycle_run.py#L189)

| Requests that can fit at once on one engine | Usable slots | `--num-gpu-blocks-override` | KV backing per GPU |
| ---: | ---: | ---: | ---: |
| 2 | 130 | 131 | 309,067,776 B |
| 4 | 260 | 261 | 615,776,256 B |
| 6 | 390 | 391 | 922,484,736 B |

These capacities assume 65 referenced blocks per fully materialized request and distinct conversation prefixes. Cached blocks with zero request references can occupy reusable slots. Record both referenced and reusable occupancy. Put `--max-num-seqs` at 6 and keep the batch-token budget fixed at 6,240 tokens across all arms. Keep lookahead, speculative decoding, and other admission limits fixed. A burst of six client requests gives the engines six requests to schedule. The trace determines how many actually overlap.

## Run sequence and matched comparisons

1. Use one conversation and three ordered turns to check prompt hashes, P→D handoff, output, and the existing receipts. The serial launcher can serve this smoke test with a single-conversation manifest. Its automatic pool for this fixture is 81 slots. The fixed-pool comparison uses the overrides above. [Current serial launcher](../scripts/lifecycle_run.py#L234)
2. Keep the 1P3D deployment and route the measured conversations to **D0** for the capacity comparison. That makes both the shared P pool and the same-D pool observable. Keep D1 and D2 idle in this comparison. Record which engine queues a request. A separate round-robin run can measure how distributing requests across all three D GPUs changes that result.
3. For each offered count, start fresh workers and caches. Select the first `n` conversations from the fixture in its listed order. Submit their turn 1 requests together, then their turn 2 requests together once all turn 1s finish, then turn 3. Preserve history and caches between turns within an arm. Give every request an ID containing the arm, conversation, turn, and P or D stage.
4. Run the same schedule for **per-engine memory**, **per-engine disk**, **shared memory**, and **shared disk**, at each pool size. The full matrix is 6 offered counts × 3 pools × 4 LMCache configurations = **72 arms**. Start with count 1, then count 2, and inspect overlap and queueing before increasing to count 3 and beyond. Compare all offered counts around each pool boundary.
5. Start each request’s D stage as soon as its P stage returns the NIXL metadata. P may keep source slots referenced until D pulls the KV. Dispatching D per request lets a small P pool drain while other P requests wait. Finish and drain the KV operations before taking final storage totals or resetting engines.

For a serial smoke manifest, run this in the repository and use the emitted path as `--manifest` in the existing lifecycle run command. The conversion keeps the pinned model, conversation ID, and frozen Chat rows. [Lifecycle runbook](kv-block-lifecycle-runbook.md#5-run-both-storage-tiers-and-both-prompt-layouts)

```bash
python3 - workloads/kv-pool-concurrency-chat-v1.json alder-17 <<'PY'
import json
from pathlib import Path
import sys
import tempfile

fixture = json.loads(Path(sys.argv[1]).read_text())
case = next(item for item in fixture["conversations"] if item["conversation_id"] == sys.argv[2])
fields = ("schema_version", "dataset", "model", "model_revision", "tokenizer_sha256", "block_size", "chunk_size")
manifest = {key: fixture[key] for key in fields}
manifest.update(conversation_id=case["conversation_id"], layouts=case["layouts"])
with tempfile.NamedTemporaryFile(mode="w", suffix=".json", prefix="kv-pool-smoke-", delete=False) as file:
    json.dump(manifest, file)
    print(file.name)
PY
```

## Trace evidence needed under concurrency

The concurrent harness keeps the existing per-request scheduler, slot generation, LMCache transfer, CPU placement, disk completion, and GPU-write receipts. It adds exact KV pool state and denied allocation events, plus sampled GPU memory and scheduler metrics. [Slurm runbook and evidence](kv-pool-concurrency-runbook.md#4-verify-requests-slot-pressure-and-storage-paths) · [vLLM trace hooks](../third_party/lifecycle/vllm.patch) · [LMCache trace hooks](../third_party/lifecycle/lmcache.patch)

| Question | What to capture or check |
| --- | --- |
| Did the requests overlap? | Record client send, P and D arrival, admission, reservation, KV-ready, first generated token, and release. Report peak submitted, waiting, and active requests per engine. Use overlapping GPU residency and scheduler steps to show actual batching. |
| What stopped a request from starting? | Join each denied KV allocation to that request's eventual admission. Its receipt records required, reusable, reserved, and watermark slots. Track actual pool occupancy and keep NIXL wait, capacity evictions, request preemptions, and recomputed work separate. A full pool can queue a request without causing preemption. |
| Did an LMCache lookup miss or stay in CPU? | Add request-keyed lookup submission and completion receipts, including zero-hit completions. Record CPU hits, disk hits, and which connector was selected for GPU loading. Keep disk-to-CPU reads and LMCache-to-GPU restores as distinct events. Run 3’s INFO log showed positive hits only. |
| Which NIXL values belong to each request? | Keep the request-keyed slot mapping. Snapshot native NIXL counters per worker over the whole arm. For request-level bytes or duration, join the native READ handle to the request at post and completion. Overlapping requests on one D share the same native counters. |
| Did outputs and storage work finish? | Check one complete result per request, prompt and output hashes, expected answer fields, successful NIXL transfers, and final write completions. Use one trace consumer for concurrent requests. Report timings from instrumented runs with the GPU trace fence in view. |

The first concurrency result is ready to share when the trace can explain the transition at a pool boundary. For example, with the 2-request pool and three offered conversations, show the third request’s arrival, the engine and reason it waited, and which slot releases let it proceed. If only two requests became resident, report that measured peak. Report P and D separately.
