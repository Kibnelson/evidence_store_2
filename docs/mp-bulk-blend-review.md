# Bulk MP and in-process Blend on prefill

The Blend branch starts at the tested per-engine prefix baseline `80f77d1`. Set `ES2_PD_BLEND=1` to enable the experimental prefill path. This mode uses MP's whole-request sparse retrieval and performs the selective recomputation inside the existing Qwen3 prefill worker.

## What came from the earlier Full Blend work

The previous Full Blend run used vLLM `164debe6ae34aeaea8384912f6e7733011052f53` and LMCache `c5c0b8e497149696760d6c970774e6b4e6059907`. The port reuses its layerwise Qwen3 computation and token-selection rule. At the scoring layer, compare newly projected, position-encoded keys with cached keys in float32 and select the matched rows with the largest squared deviations. Preserve their original positions in later layers. The previous in-process loader interleaved layer retrieval and computation. This branch uses the pinned MP server's bulk scatter into the request's existing paged GPU cache. [Full Blend source receipts](https://github.com/Kibnelson/evidence_store_2/tree/945a4cd/third_party)

## Changes to review

| File | Responsibility |
| --- | --- |
| [connector.py](../es2_mp_blend/connector.py) | Extends the native MP prefix connector on P. Carries a singleton prefill's token ranges and block table to the worker, registers RoPE, queries sparse matches in a separate MP session, and waits for the bulk scatter completion event before model computation. |
| [model.py](../es2_mp_blend/model.py) | Uses the existing Qwen3 projections, normalization, RoPE, and paged KV writer. At layer 1 it selects a fraction of matched tokens to recompute. It computes every uncovered token and the sampled tail, and uses absolute token positions to mask attention. |
| [upstream_pd_smoke.sh](../scripts/upstream_pd_smoke.sh) | Selects the experimental connector and model class on P only. P's existing MP server enables `--engine-type blend`. The router, NIXL connectors, and three decoder launch configurations use the baseline path. |
| [upstream_pd_mp_blend_probe.py](../scripts/upstream_pd_mp_blend_probe.py) | Warms a prompt on P, moves a cached 256-token chunk later in the same prompt, and replays it through the router. It checks the prefix, shifted cache load, selective recomputation, and one nonempty NIXL handoff. |

The vLLM and LMCache source trees match the baseline pins. The experiment uses the public MP Blend lookup and retrieval calls. The Qwen3 adapter and worker integration live in `es2_mp_blend/`.

### Prefix and Blend in the same request

1. Native vLLM and `LMCacheMPConnector` establish the contiguous prefix on P. Only that coverage advances the scheduler's computed-prefix length.
2. The Blend integration opens a separate MP session, keeps sparse matches within the scheduled suffix, and loads them into allocated slots. The slot check protects pages owned by the prefix. The stock prefix path handles a sparse miss or a declined, synchronized scatter. An uncertain scatter completion fails the request to avoid racing writes into the same pages.
3. The model runs the initial layers needed to score matches. From the scoring layer onward it updates missed and selected rows while keeping the other loaded KV in place. It leaves the final prompt row available to vLLM's normal sampling path. Native MP stores and NIXL see the finished paged KV.

This first integration covers single-request eager text prefill on Qwen3 with one attention group, full prompt allocation, and FlashAttention's packed HND KV layout. It disables P chunked prefill and async scheduling. The additional Blend lookup can prefetch exact-prefix objects as part of the upstream unified lookup. Native prefix loading remains authoritative, and only the non-overlapping sparse ranges are scattered by the Blend integration. Keep these settings and the additional lookup in mind when interpreting timings against the prefix baseline.

## GPU smoke

Run from the Blend checkout on `gpu-grad-01` inside a four-GPU allocation. Use a runtime built from this checkout or the per-engine prefix checkout at `80f77d1` with the same pinned source trees. Start with the memory mode and write to a dedicated Blend result directory.

```bash
workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
root="/tmp/$(id -un)/es2-upstream-pd/${SLURM_JOB_ID:?}/mp-per-engine"

ES2_PD_BLEND=1 ES2_PD_STORAGE_MODE=memory \
  bash scripts/upstream_pd_smoke.sh "$workspace/common/manifest.json" "$root" \
  "$workspace/mp-per-engine/results/$SLURM_JOB_ID/blend/memory"
```

The default fraction of matched rows recomputed is `0.15`. Use `ES2_PD_BLEND_RECOMPUTE_RATIO=1` for a control that recomputes every scheduled suffix token.

- `pd/blend.json` records the settings and hashes of the project Python sources.
- `pd/blend-events.jsonl` records the matched spans, prefix length, and rows recomputed by the model.
- `pd/blend-probe/summary.json` requires a shifted restore, a model Blend event, and a decoder-side NIXL transfer. It records token agreement with an independently salted full-prefill reference. Agreement is an observation in this smoke, since partial recomputation is approximate.

The local checks cover the model's sparse row selection and causal masking, the connector's event and fallback behavior, and the P-only launcher configuration. Run the CPU model tests in an environment with PyTorch using `python -m unittest discover -s tests -p 'test_mp_blend_model.py'`. CUDA IPC, the actual shifted match, and NIXL consumption still need the four-GPU smoke receipt. Keep the experimental smoke and sweeps under `blend/`. The prefix publisher rejects attempts with a Blend configuration receipt.
