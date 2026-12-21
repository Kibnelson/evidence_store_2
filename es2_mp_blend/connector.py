# SPDX-License-Identifier: Apache-2.0
"""Extend the native MP prefix connector with one prefill-side sparse load."""

import logging
import math
import time
from dataclasses import dataclass, replace
from typing import Any
from uuid import uuid4

import torch
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector
from lmcache.v1.client.worker_transfer import LMCacheDrivenTransferContext
from lmcache.v1.common.custom_types import IPCCacheServerKey
from lmcache.v1.platform.base.event_ipc import get_event_ipc_backend
from lmcache.v1.platform.devices.cuda.ipc_wrapper import CudaIPCWrapper
from lmcache.v1.transport.errors import REQUEST_FAILURES, MPRequestError
from vllm.distributed.kv_transfer import get_kv_transfer_group, has_kv_transfer_group
from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import MultiConnector

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class SparsePrefill:
    request_id: str
    token_ids: tuple[int, ...]
    prefix_tokens: int
    block_ids: tuple[int, ...]
    block_size: int
    cache_salt: str
    request_configs: dict[str, Any]


class EvidenceStoreMPBlendConnector(LMCacheMPConnector):
    """Keep native prefix scheduling and stores, and hydrate sparse MP hits."""

    def __init__(self, vllm_config, role, kv_cache_config=None):
        ratio = vllm_config.kv_transfer_config.get_from_extra_config(
            "es2.blend.recompute_ratio", 0.15
        )
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (float, int))
            or not math.isfinite(ratio)
            or not 0 < ratio <= 1
        ):
            raise ValueError("es2.blend.recompute_ratio must be a number in (0, 1]")
        super().__init__(vllm_config, role, kv_cache_config)
        self.recompute_ratio = float(ratio)
        self._rope_context = None
        self._rope_cache = None

    def build_connector_meta(self, scheduler_output):
        metadata = super().build_connector_meta(scheduler_output)
        metadata.es2_sparse_prefill = self._sparse_prefill(scheduler_output)
        return metadata

    def _sparse_prefill(self, output) -> SparsePrefill | None:
        # Sparse recompute returns the sample row and active rows. It is only
        # valid for a singleton, ordinary text-generation prefill in this worker.
        config = self._vllm_config
        parallel = config.parallel_config
        if (
            not config.model_config.enforce_eager
            or config.speculative_config is not None
            or parallel.tensor_parallel_size != 1
            or parallel.pipeline_parallel_size != 1
            or len(output.scheduled_new_reqs) != 1
            or len(output.num_scheduled_tokens) != 1
            or len(self._group_tokens_per_block) != 1
            or output.has_sync_kv_loads
        ):
            return None
        request = output.scheduled_new_reqs[0]
        tokens = request.prompt_token_ids
        prefix = request.num_computed_tokens
        sampling = request.sampling_params
        if (
            not tokens
            or request.prefill_token_ids != tokens
            or request.prompt_embeds is not None
            or request.mm_features
            or request.lora_request is not None
            or request.pooling_params is not None
            or sampling is None
            or sampling.skip_reading_prefix_cache
            or sampling.prompt_logprobs is not None
            or sampling.prompt_logprob_token_ids is not None
            or not 0 <= prefix < len(tokens)
            or output.num_scheduled_tokens.get(request.req_id) != len(tokens) - prefix
            or len(request.block_ids) != 1
        ):
            return None
        block_size = self._group_tokens_per_block[0]
        if block_size <= 0:
            return None
        needed_blocks = (len(tokens) + block_size - 1) // block_size
        blocks = tuple(request.block_ids[0][:needed_blocks])
        if len(blocks) != needed_blocks or any(block <= 0 for block in blocks):
            return None
        tracker = self.request_trackers.get(request.req_id)
        if tracker is None:
            return None
        return SparsePrefill(
            request_id=request.req_id,
            token_ids=tuple(tokens),
            prefix_tokens=prefix,
            block_ids=blocks,
            block_size=block_size,
            cache_salt=tracker.cache_salt,
            request_configs=dict(tracker.request_configs or {}),
        )

    def _register_rope(self, model, device, timeout) -> None:
        worker = self.worker_adapter
        context = worker.transfer_ctx
        if self._rope_context is context:
            return
        rope = model.layers[model.start_layer].self_attn.rotary_emb
        if any(layer.self_attn.rotary_emb is not rope for layer in model.layers):
            raise ValueError("Bulk Blend requires one shared Qwen3 rotary embedding")
        cache = rope.cos_sin_cache.to(device=device).contiguous()
        worker.req_client.cb_register_rope(
            worker.instance_id,
            [CudaIPCWrapper.wrap(cache)],
            rope.head_size,
            rope.is_neox_style,
            [0],
            [[0, rope.rotary_dim]],
            [rope.head_size],
        ).result(timeout=timeout)
        self._rope_context = context
        self._rope_cache = (
            cache  # Retain the CUDA allocation exported to the MP server.
        )

    def _load_sparse_prefill(self, model, forward_context) -> dict[str, Any] | None:
        if not self.has_connector_metadata():
            return None
        prefill = getattr(self._get_connector_metadata(), "es2_sparse_prefill", None)
        if prefill is None:
            return None
        worker = self.worker_adapter
        if (
            not worker.is_healthy
            or not isinstance(worker.transfer_ctx, LMCacheDrivenTransferContext)
            or worker.world_size != 1
            or len(worker.engine_group_infos) != 1
            or worker.engine_group_infos[0].tokens_per_block != prefill.block_size
            or len(prefill.token_ids) - prefill.prefix_tokens
            < worker.lmcache_tokens_per_chunk
        ):
            return None
        device = next(iter(worker.kv_caches.values())).device
        if device.type != "cuda":
            return None
        # Check the actual worker slots before allowing a remote scatter into
        # the scheduler's block table. Ignore startup forwards without slots.
        layer_name = model.layers[model.start_layer].self_attn.attn.layer_name
        slots = forward_context.slot_mapping
        if not isinstance(slots, dict) or layer_name not in slots:
            return None
        rows = torch.arange(
            prefill.prefix_tokens, len(prefill.token_ids), device=device
        )
        block_ids = torch.tensor(prefill.block_ids, dtype=torch.long, device=device)
        expected_slots = (
            block_ids[rows // prefill.block_size] * prefill.block_size
            + rows % prefill.block_size
        )
        if not torch.equal(slots[layer_name][: rows.numel()], expected_slots):
            logger.info(
                "MP Blend slot table differs for %s, using normal prefill",
                prefill.request_id,
            )
            return None

        timeout = worker._mq_timeout
        client = worker.req_client
        try:
            self._register_rope(model, device, timeout)
        except (TimeoutError, MPRequestError, ValueError):
            logger.warning(
                "MP Blend RoPE registration failed for %s",
                prefill.request_id,
                exc_info=True,
            )
            return None

        # Native prefix LOOKUP/RETRIEVE uses the original id. The sparse
        # session owns independent locks and can be ended without disturbing it.
        session_id = f"es2-blend-{uuid4().hex}"
        key = IPCCacheServerKey.from_token_ids(
            worker.model_name,
            worker.world_size,
            None,
            prefill.token_ids,
            end=len(prefill.token_ids),
            request_id=session_id,
            cache_salt=prefill.cache_salt,
            request_configs=prefill.request_configs,
        )
        deadline = time.monotonic() + timeout
        try:
            while True:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("MP Blend lookup did not reach a ready state")
                result = client.cb_unified_lookup(key, 1).result(timeout=remaining)
                if result is not None:
                    break
                time.sleep(min(0.005, remaining))

            # The native session owns prefix loading. Release the extra
            # contiguous-prefix locks from this private lookup before ending
            # its session. Sparse matches retain their own locks for scatter.
            if result.prefix_coverage_tokens:
                prefix_key = replace(key, end=result.prefix_coverage_tokens)
                client.free_lookup_locks(prefix_key, 1).result(timeout=timeout)

            # Prefix blocks are scheduler-owned and may be shared by other
            # requests. This scatter only writes the scheduled suffix.
            matches = []
            covered_end = prefill.prefix_tokens
            for row in sorted(result.non_prefix_segments, key=lambda row: row.cur_st):
                if covered_end <= row.cur_st < row.cur_ed <= len(prefill.token_ids):
                    matches.append(row)
                    covered_end = row.cur_ed
            if not matches:
                return None

            backend = get_event_ipc_backend(device)
            forward_ready = worker.create_recorded_event()
            if forward_ready is None:
                return None
            ready_handle = backend.export_event(forward_ready, device)
            # An RPC error here leaves the server's write state unknown. Let
            # it fail closed rather than race a stock forward on these pages.
            completed_handle, applied = client.cb_retrieve_pre_computed(
                replace(key, worker_id=worker.worker_id),
                matches,
                [list(prefill.block_ids)],
                worker.instance_id,
                ready_handle,
            ).result(timeout=timeout)
            if not completed_handle:
                raise RuntimeError("MP Blend did not return a scatter completion event")
            completed = backend.import_event(completed_handle, device)
            backend.synchronize_event(completed, device)
            if not applied:
                logger.info(
                    "MP Blend scatter declined for %s, using normal prefill",
                    prefill.request_id,
                )
                return None

            ranges = [(row.cur_st, row.cur_ed) for row in matches]
            logger.info(
                "MP Blend loaded request=%s ranges=%s shifted=%d prefix_tokens=%d",
                prefill.request_id,
                ranges,
                sum(row.old_st != row.cur_st for row in matches),
                prefill.prefix_tokens,
            )
            return {
                "request_id": prefill.request_id,
                "ranges": ranges,
                "prompt_tokens": len(prefill.token_ids),
                "prefix_tokens": prefill.prefix_tokens,
                "block_ids": list(prefill.block_ids),
                "block_size": prefill.block_size,
                "recompute_ratio": self.recompute_ratio,
            }
        finally:
            try:
                client.end_session(session_id).result(timeout=timeout)
            except REQUEST_FAILURES:
                logger.warning(
                    "Ending MP Blend session failed for %s",
                    prefill.request_id,
                    exc_info=True,
                )


def load_mp_blend(model, forward_context) -> dict[str, Any] | None:
    """Hydrate sparse KV at eager model entry after vLLM binds metadata."""
    if not has_kv_transfer_group():
        return None
    group = get_kv_transfer_group()
    connectors = group._connectors if isinstance(group, MultiConnector) else (group,)
    for connector in connectors:
        if isinstance(connector, EvidenceStoreMPBlendConnector):
            return connector._load_sparse_prefill(model, forward_context)
    return None
