# Bulk MP and in-process Blend on prefill

The Blend branch starts at the tested per-engine prefix baseline `80f77d1`. Set `ES2_PD_BLEND=1` to enable the experimental prefill path. This mode uses MP's whole-request sparse retrieval and performs the selective recomputation inside the existing Qwen3 prefill worker.

## What came from the earlier Full Blend work

The previous Full Blend run used vLLM `164debe6ae34aeaea8384912f6e7733011052f53` and LMCache `c5c0b8e497149696760d6c970774e6b4e6059907`. The port reuses its layerwise Qwen3 computation and token-selection rule. At the scoring layer, compare newly projected, position-encoded keys with cached keys in float32 and select the matched rows with the largest squared deviations. Preserve their original positions in later layers. The previous in-process loader interleaved layer retrieval and computation. This branch uses the pinned MP server's bulk scatter into the request's existing paged GPU cache. [Full Blend source receipts](https://github.com/Kibnelson/evidence_store_2/tree/945a4cd/third_party)

## Changes to review

| File | Responsibility |
| --- | --- |
| [connector.py](../es2_mp_blend/connector.py) | Extends the native MP prefix connector on P. Carries a singleton prefill's token ranges and block table to the worker, registers RoPE, queries sparse matches in a separate MP session, and waits for the bulk scatter completion event before model computation. |
| [model.py](../es2_mp_blend/model.py) | Uses the existing Qwen3 projections, normalization, RoPE, and paged KV writer. At layer 1 it selects a fraction of matched tokens to recompute. It computes every uncovered token and the sampled tail, and uses absolute token positions to mask attention. |
| [upstream_pd_smoke.sh](../scripts/upstream_pd_smoke.sh) | Selects the experimental connector and model class on P only and exposes its vLLM startup plugin. The plugin registers the connector by name in each process, including the API process that reconstructs worker metrics. P's MP server enables `--engine-type blend`. |
| [upstream_pd_mp_blend_probe.py](../scripts/upstream_pd_mp_blend_probe.py) | Warms a prompt on P, moves a cached 256-token chunk later in the same prompt, and replays it through the router. It checks the prefix, shifted cache load, selective recomputation, and one nonempty NIXL handoff. |

The vLLM and LMCache source trees match the baseline pins. The experiment uses the public MP Blend lookup and retrieval calls. The Qwen3 adapter and worker integration live in `es2_mp_blend/`.

### Prefix and Blend in the same request

1. Native vLLM and `LMCacheMPConnector` establish the contiguous prefix on P. Only that coverage advances the scheduler's computed-prefix length.
2. The Blend integration opens a separate MP session, keeps sparse matches within the scheduled suffix, and loads them into allocated slots. The slot check protects pages owned by the prefix. The stock prefix path handles a sparse miss or a declined, synchronized scatter. An uncertain scatter completion fails the request to avoid racing writes into the same pages.
3. The model runs the initial layers needed to score matches. From the scoring layer onward it updates missed and selected rows while keeping the other loaded KV in place. It leaves the final prompt row available to vLLM's normal sampling path. Native MP stores and NIXL see the finished paged KV.

This integration covers single-request eager text prefill on Qwen3 with one attention group, full prompt allocation, and FlashAttention's packed HND KV layout. It disables P chunked prefill and async scheduling. The additional Blend lookup can prefetch exact-prefix objects as part of the upstream unified lookup. The connector releases that private lookup's contiguous-prefix read locks because the native MP session already handles prefix loading. Sparse objects stay read-locked through scatter. This lets the warm MT-RAG runner clear P's LMCache normally between conversations.

## GPU smoke

Run from the Blend checkout on `gpu-grad-01` inside a four-GPU allocation. Use the runtime built from this checkout in Steps 1–4 of the runbook. Start with the memory mode and write to a dedicated Blend result directory. [MT-RAG runbook](upstream-pd-mtrag-runbook.md)

```bash
workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
root="$workspace/mp-per-engine/blend-runtime/${SLURM_JOB_ID:?}"
cd "$root/source"

ES2_PD_BLEND=1 ES2_PD_STORAGE_MODE=memory \
  bash scripts/upstream_pd_smoke.sh "$workspace/common/manifest.json" "$root" \
  "$workspace/mp-per-engine/results/$SLURM_JOB_ID/blend/memory"
```

The default fraction of matched rows recomputed is `0.15`. Use `ES2_PD_BLEND_RECOMPUTE_RATIO=1` for a control that recomputes every scheduled suffix token.

- `pd/blend.json` records the settings and hashes of the project Python sources.
- `pd/blend-events.jsonl` records the matched spans, prefix length, and rows recomputed by the model.
- `pd/blend-probe/summary.json` requires a shifted restore, a model Blend event, and a decoder-side NIXL transfer. It records token agreement with an independently salted full-prefill reference. Agreement is an observation in this smoke, since partial recomputation is approximate.

The local checks cover the model's sparse row selection and causal masking, the connector's event and fallback behavior, and the P-only launcher configuration. Run the CPU model tests in an environment with PyTorch using `python -m unittest discover -s tests -p 'test_mp_blend_model.py'`. Job `33023` verified the shifted restore and NIXL handoff on four GPUs using the build from job `33018`. The fresh-build run verifies that the Blend branch can build and serve from its own checkout. Keep the experimental smoke and sweeps under `blend/`. The prefix publisher rejects attempts with a Blend configuration receipt.

## Paired prefix and Blend validation

Use the same Slurm allocation, branch checkout, prompt staging, and build steps as the per-engine runbook. Step 5 runs one smoke for `ES2_PD_BLEND=0` and another for `ES2_PD_BLEND=1`. Both arms use fresh workers, the same singleton P scheduler, and FlashAttention. Each arm seeds the same frozen 702-token prompt and clears only P's local GPU prefix before sending the shifted replay. MP stays warm in both arms. [Run the paired smoke](upstream-pd-mtrag-runbook.md#5-run-the-matched-prefix-and-blend-smoke)

| Evidence | Expected prefix control | Expected Blend at ratio `0.15` |
| --- | ---: | ---: |
| P GPU prefix tokens (`vllm:prefix_cache_hits_total`) | 0 | 0 |
| P external prefix tokens (`vllm:external_prefix_cache_hits_total`) | 256 | 256 |
| Completed ordinary MP GPU restores (`lmcache_mp_num_chunks_loaded_total`) | 1 or more | 1 or more |
| Shifted MP chunks (`lmcache_blend_scatter_shifted_chunks_total`) | 0 | 1 or more |
| Matched rows selected by the model trace | 0 | 38 |
| Rows computed per layer after the scoring layer | 446, derived from prefix coverage | 228, from the Blend model event |
| Decoder NIXL transfers and failures | 1 transfer, 0 failures | 1 transfer, 0 failures |

The shifted chunk moves from token range `[256, 512)` to `[336, 592)`. The vLLM counters count contiguous prefix hits. The Blend event is separate and follows the CUDA completion wait, so a started scatter alone cannot pass the probe. At ratio `0.15`, the expected 228 later-layer rows are `702 − 256 − 256 + 38`. Earlier layers still project the suffix for scoring. The report links the metrics snapshots and exact prompt hash for both arms, plus the measured P TTFT from one request per arm.

The five-turn smoke can index the seed's tokens before the probe starts. The probe uses a fresh cache salt and verifies two committed KV chunks under that salt. It records new fingerprint registrations for diagnosis. The shifted scatter and model event verify Blend reuse.
