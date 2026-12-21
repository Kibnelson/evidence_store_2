# SPDX-License-Identifier: Apache-2.0
"""Eager Qwen3 prefill over KV already loaded by MP.

The scoring rule comes from the earlier EvidenceStore Full Blend fork
(``c5c0b8e``, ``LMCBlender.process_qkv``). Here the source of cached K/V is
the request's paged GPU cache and the retained rows keep their absolute
positions, including when a hit is separated from the prefix by a miss.
"""

import json
import logging
import os

import torch
from torch.nn import functional as F
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

from es2_mp_blend.connector import load_mp_blend

logger = logging.getLogger(__name__)
CHECK_LAYER = 1
ATTENTION_QUERY_TILE = 128


def select_recompute_rows(keys, cached_keys, candidates, ratio):
    """Return every fresh row and the matched rows with the highest K deviation."""
    candidate_rows = torch.where(candidates)[0]
    differences = keys[candidate_rows].float() - cached_keys[candidate_rows].float()
    scores = differences.square().flatten(1).sum(dim=1)
    count = min(len(candidate_rows), max(1, int(len(candidate_rows) * ratio)))
    selected = ~candidates
    selected[candidate_rows[torch.topk(scores, count).indices]] = True
    return torch.where(selected)[0], count


def attend_at_positions(query, key, value, query_positions, key_positions, scale):
    """Causal attention for queries at arbitrary absolute prompt positions."""
    query_heads = query.transpose(0, 1).unsqueeze(0)
    key_heads = key.transpose(0, 1).unsqueeze(0)
    value_heads = value.transpose(0, 1).unsqueeze(0)
    outputs = []
    # Bound scratch if masked GQA uses the general SDPA implementation.
    for start in range(0, query.shape[0], ATTENTION_QUERY_TILE):
        end = start + ATTENTION_QUERY_TILE
        allowed = key_positions[None, :] <= query_positions[start:end, None]
        outputs.append(
            F.scaled_dot_product_attention(
                query_heads[:, :, start:end],
                key_heads,
                value_heads,
                attn_mask=allowed,
                scale=scale,
                enable_gqa=query.shape[1] != key.shape[1],
            )
        )
    return (
        torch.cat(outputs, dim=2).squeeze(0).transpose(0, 1).reshape(query.shape[0], -1)
    )


def _record_blend(plan, candidates, chosen, active, layers):
    trace = os.environ.get("ES2_PD_BLEND_TRACE_FILE")
    if not trace:
        return
    event = {
        "event": "prefill_blended",
        "request_id": plan["request_id"],
        "prefix_tokens": plan["prefix_tokens"],
        "matched_spans": plan["ranges"],
        "loaded_matched_tokens": sum(end - start for start, end in plan["ranges"]),
        "matched_tokens": candidates,
        "selected_matched_tokens": chosen,
        "recomputed_tokens_after_check_layer": active,
        "check_layer": CHECK_LAYER,
        "layers": layers,
        "ratio": plan["recompute_ratio"],
    }
    try:
        with open(trace, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(event) + "\n")
    except OSError:
        logger.exception("Could not record MP Blend for %s", plan["request_id"])


class EvidenceStoreQwen3ForCausalLM(Qwen3ForCausalLM):
    """Qwen3 with an optional singleton sparse prefill forward on P."""

    def forward(
        self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None
    ):
        if (
            input_ids is None
            or input_ids.ndim != 1
            or positions.ndim != 1
            or intermediate_tensors is not None
            or inputs_embeds is not None
            or not is_forward_context_available()
        ):
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )

        context = get_forward_context()
        if not isinstance(context.slot_mapping, dict) or not context.attn_metadata:
            return super().forward(
                input_ids, positions, intermediate_tensors, inputs_embeds
            )

        plan = load_mp_blend(self.model, context)
        if plan is not None:
            output = self._forward_blended(input_ids, positions, context, plan)
            if output is not None:
                return output
            logger.info("MP Blend uses ordinary prefill for %s", plan["request_id"])
        return super().forward(
            input_ids, positions, intermediate_tensors, inputs_embeds
        )

    def _forward_blended(self, input_ids, positions, context, plan):
        layers = self.model.layers[self.model.start_layer : self.model.end_layer]
        prefix_tokens = plan["prefix_tokens"]
        prompt_tokens = plan["prompt_tokens"]
        block_size = plan["block_size"]
        if (
            len(layers) <= CHECK_LAYER + 1
            or prefix_tokens + input_ids.numel() != prompt_tokens
            or positions.numel() != input_ids.numel()
            or len(plan["block_ids"]) < (prompt_tokens + block_size - 1) // block_size
        ):
            return None

        key_positions = torch.arange(prompt_tokens, device=positions.device)
        if not torch.equal(positions, key_positions[prefix_tokens:]):
            return None
        pages = torch.as_tensor(
            plan["block_ids"], dtype=torch.long, device=positions.device
        )
        key_blocks = pages[key_positions // block_size]
        key_offsets = key_positions % block_size
        suffix_slots = (key_blocks * block_size + key_offsets)[prefix_tokens:]

        candidates = torch.zeros_like(positions, dtype=torch.bool)
        for start, end in plan["ranges"]:
            if not prefix_tokens <= start < end <= prompt_tokens:
                return None
            candidates[start - prefix_tokens : end - prefix_tokens] = True
        # The runner samples the final prompt row. Always compute its hidden state.
        candidates[-1] = False
        matched_count = int(candidates.sum().item())
        if not matched_count:
            return None

        # Verify the allocated slots and attention geometry before changing any KV.
        expected_pages = min(plan["block_ids"]), max(plan["block_ids"])
        for layer in layers:
            attention = layer.self_attn
            cache = attention.attn.kv_cache
            slots = context.slot_mapping.get(attention.attn.layer_name)
            if (
                cache.ndim != 4
                or cache.shape[1:]
                != (attention.num_kv_heads, block_size, 2 * attention.head_dim)
                or cache.dtype not in (torch.float16, torch.bfloat16)
                or expected_pages[0] < 0
                or expected_pages[1] >= cache.shape[0]
                or slots is None
                or not torch.equal(slots, suffix_slots)
            ):
                return None

        hidden = self.model.embed_input_ids(input_ids)
        residual = None
        active_rows = torch.arange(input_ids.numel(), device=positions.device)
        chosen = 0
        for layer_index, layer in enumerate(layers):
            attention = layer.self_attn
            if residual is None:
                residual = hidden
                hidden = layer.input_layernorm(hidden)
            else:
                hidden, residual = layer.input_layernorm(hidden, residual)

            qkv, _ = attention.qkv_proj(hidden)
            query, key, value = qkv.split(
                (attention.q_size, attention.kv_size, attention.kv_size), -1
            )
            heads = attention.num_heads
            kv_heads = attention.num_kv_heads
            head_dim = attention.head_dim
            if attention.qk_norm:
                query = attention.q_norm(query.reshape(-1, heads, head_dim)).reshape(
                    query.shape
                )
                key = attention.k_norm(key.reshape(-1, kv_heads, head_dim)).reshape(
                    key.shape
                )
            query, key = attention.rotary_emb(positions[active_rows], query, key)
            query = query.reshape(-1, heads, head_dim)
            key = key.reshape(-1, kv_heads, head_dim)
            value = value.reshape(-1, kv_heads, head_dim)

            attn = attention.attn
            cache = attn.kv_cache
            if layer_index == CHECK_LAYER:
                cached_keys = cache[
                    key_blocks[prefix_tokens:],
                    :,
                    key_offsets[prefix_tokens:],
                    :head_dim,
                ]
                active_rows, chosen = select_recompute_rows(
                    key, cached_keys, candidates, plan["recompute_ratio"]
                )
                query = query[active_rows]
                key = key[active_rows]
                value = value[active_rows]
                residual = residual[active_rows]

            attn.impl.do_kv_cache_update(
                attn, key, value, cache, suffix_slots[active_rows]
            )
            all_keys, all_values = cache[key_blocks, :, key_offsets, :].split(
                head_dim, dim=-1
            )
            attended = attend_at_positions(
                query,
                all_keys,
                all_values,
                positions[active_rows],
                key_positions,
                attention.scaling,
            )
            hidden, _ = attention.o_proj(attended)
            hidden, residual = layer.post_attention_layernorm(hidden, residual)
            hidden = layer.mlp(hidden)

        hidden, _ = self.model.norm(hidden, residual)
        # Keep vLLM's original packed-row indices, including the sampled tail row.
        output = hidden.new_zeros((input_ids.numel(), hidden.shape[-1]))
        output.index_copy_(0, active_rows, hidden)
        _record_blend(plan, matched_count, chosen, active_rows.numel(), len(layers))
        return output
