"""Bind one synthetic KV slice per phase to the live TP1 block pool."""

import os
from dataclasses import dataclass, field

from adapters import records, tensor_samples

SOURCE = (256, 264)
TARGET = (264, 272)
BLOCK_TOKENS = 16
LAYER_NAME = "model.layers.0.self_attn.attn"
R1 = (*range(1000, 1256), *range(2000, 2256), *range(3000, 3256))
R2 = (*range(1000, 1256), *range(4000, 4008), *range(2000, 2256), *range(5000, 5248))
STAGE = {
    "p_target": "prefill_native_publication",
    "d_before": "decoder_before_nixl_post",
    "d_after": "decoder_after_native_receive",
}


@dataclass
class _LiveState:
    pid: int
    worker: object = None
    manager: object = None
    ambiguous: bool = False
    requests: dict = field(default_factory=dict)
    candidate: tuple | None = None
    pending: dict = field(default_factory=dict)


_live = None


def enabled():
    return os.environ.get("KVTRACE_TENSOR_SAMPLES") == "1"


def _state():
    global _live
    if _live is None or _live.pid != os.getpid():
        _live = _LiveState(os.getpid())
    return _live


def _fixture_label(request):
    tokens = tuple(request.prompt_token_ids or ())
    if tokens == R1:
        return "R1"
    if tokens == R2:
        return "R2"
    return None


def _supported_engine(config):
    parallel = config.parallel_config
    return (
        parallel.distributed_executor_backend == "uni"
        and all(getattr(parallel, axis) == 1 for axis in (
            "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
            "prefill_context_parallel_size", "decode_context_parallel_size",
        ))
        and config.scheduler_config.async_scheduling is False
        and config.scheduler_config.max_num_seqs == 1
        and config.model_config.model == "Qwen/Qwen3-4B-Instruct-2507"
    )


@records.best_effort
def engine_input(engine, request):
    """Remember the native request identity and same-process live allocator."""
    if not enabled():
        return
    label = _fixture_label(request)
    if label is None:
        return
    state = _state()
    if not _supported_engine(engine.vllm_config):
        return
    manager = engine.scheduler.kv_cache_manager
    if (state.manager is not None and state.manager is not manager
        or state.requests.get(label) not in (None, request.request_id)):
        state.ambiguous = True
        return
    state.manager = manager
    state.requests[label] = request.request_id


@records.best_effort
def register_worker(worker):
    if not enabled():
        return
    state = _state()
    if state.worker is not None and state.worker is not worker:
        state.ambiguous = True
        return
    state.worker = worker


def _generation(pool, block, expected):
    # The scheduler's pool is in the same EngineCore process as the uni worker.
    # Both before and after the synchronous copy, check identity and allocation.
    from adapters.runtime import slot_reference

    block_id = block.block_id
    if (
        block.is_null or block_id <= 0 or block_id >= len(pool.blocks)
        or pool.blocks[block_id] is not block
        or slot_reference(pool, block) != expected
    ):
        return None
    return expected[2]


@records.best_effort
def indexed_span(pool, block, request, group, start, end, key, slot):
    if not enabled() or not os.environ.get("KVTRACE_ROLE", "").startswith("decode"):
        return
    state = _state()
    if (
        not state.ambiguous and state.manager is not None and state.manager.block_pool is pool
        and request.request_id == state.requests.get("R1") and group == 0 and start == SOURCE[0]
        and end == SOURCE[0] + BLOCK_TOKENS and _generation(pool, block, slot) is not None
    ):
        candidate = (request.request_id, pool, block, key, slot)
        if state.candidate is None:
            state.candidate = candidate
        elif state.candidate != candidate:
            state.ambiguous = True


def _active_target(state, req):
    from adapters.runtime import slot_reference

    if state.ambiguous or state.manager is None or state.requests.get("R2") != req:
        return None
    pool = state.manager.block_pool
    groups = state.manager.get_blocks(req).blocks
    page = TARGET[0] // BLOCK_TOKENS
    if len(groups) != 1 or len(groups[0]) <= page:
        return None
    block = groups[0][page]
    slot = slot_reference(pool, block)
    if slot is None or block.ref_cnt <= 0 or _generation(pool, block, slot) is None:
        return None
    return pool, block, slot


def _worker_cache(worker):
    if not (
        worker is not None and _supported_engine(worker.vllm_config)
        and worker.backend_name == "FLASH_ATTN" and worker.tp_rank == 0
        and worker.block_size == BLOCK_TOKENS and worker._physical_blocks_per_logical_kv_block == 1
        and len(worker.kv_cache_config.transfer_groups) == 1
        and not worker.use_host_buffer and not worker._mixed_mem_types and not worker._has_mamba
        and not worker.use_mla and not worker.enable_permute_local_kv
        and not worker.enable_heterogeneous_attn_post_process
    ):
        return None
    cache = worker.device_kv_caches.get(LAYER_NAME)
    if cache is None or not cache.is_cuda or len(cache.shape) != 4 or tuple(cache.shape[1:]) != (8, 16, 256):
        return None
    return cache


def _receipt(phase, req, remote, op=None):
    return {
        "comparison_id": remote, "phase": phase, "req": req, "layer": 0, "rank": 0,
        "span": SOURCE if phase == "d_before" else TARGET,
        "capture_stage": STAGE[phase], "remote": remote, "operation": op,
    }


def _capture(cache, block, slot, verify_generation, **receipt):
    if cache is None or block.block_id >= cache.shape[0]:
        tensor_samples.record_unsampled(**receipt, reason="registered_flash_attention_cache_unavailable")
        return
    start, end = receipt["span"]
    # FlashAttention's registered view is [blocks, heads, token, packed K/V].
    page = cache[block.block_id, :, start % BLOCK_TOKENS:start % BLOCK_TOKENS + end - start, :]
    keys, values = page.transpose(0, 1).split(128, dim=-1)
    tensor_samples.capture_rows(
        **receipt, slot=slot, k_rows=keys, v_rows=values, verify_generation=verify_generation,
    )


@records.best_effort
def prefill_target(scheduler, request, metadata, leased):
    if not enabled() or not isinstance(metadata, dict) or not metadata.get("do_remote_prefill"):
        return
    req = request.request_id
    if _fixture_label(request) != "R2":
        return
    remote = metadata.get("remote_request_id")
    if remote != req:
        return
    receipt = _receipt("p_target", req, remote)
    state = _state()
    target = _active_target(state, req)
    groups = metadata.get("remote_block_ids") or ()
    page = TARGET[0] // BLOCK_TOKENS
    if (
        not leased or target is None or metadata.get("remote_num_tokens") != len(R2)
        or len(groups) != 1 or len(groups[0]) != len(R2) // BLOCK_TOKENS
        or target[1].block_id != groups[0][page]
        or state.worker is None or state.worker.engine_id != scheduler.engine_id
        or state.worker.engine_id != metadata.get("remote_engine_id")
    ):
        tensor_samples.record_unsampled(**receipt, reason="prefill_lease_or_block_binding_unverified")
        return
    _, block, slot = target

    def verify():
        return slot[2] if _active_target(state, req) == target else None

    _capture(_worker_cache(state.worker), block, slot, verify, **receipt)


@records.best_effort
def before_read(worker, req, remote, local_blocks, remote_blocks, *, region_indexed, operation):
    """Sample the cached R1 candidate before posting R2's NIXL operation."""
    if not enabled():
        return
    state = _state()
    if state.requests.get("R2") != req:
        return
    req1 = state.requests.get("R1")
    target = _active_target(state, req)
    cache = _worker_cache(worker) if worker is state.worker else None
    if (
        target is None or cache is None or region_indexed
        or len(local_blocks) != 1 or len(remote_blocks) != 1
        or len(local_blocks[0]) != 32 or len(remote_blocks[0]) != 32
        or local_blocks[0][0] != target[1].block_id or req in state.pending
    ):
        tensor_samples.record_unsampled(
            **_receipt("d_after", req, remote, operation), reason="nixl_destination_binding_unverified",
        )
        return
    state.pending[req] = (remote, operation, target)
    if req1 is None:
        return
    receipt = _receipt("d_before", req1, remote, operation)
    if state.candidate is None:
        tensor_samples.record_unsampled(**receipt, reason="earlier_decoder_slot_unobserved")
        return
    candidate_req, pool, block, key, slot = state.candidate
    if candidate_req != req1 or pool is not target[0] or block.block_id in local_blocks[0]:
        tensor_samples.record_unsampled(**receipt, reason="earlier_decoder_slot_not_independent")
        return

    def verify():
        if not pool.cached_block_hash_to_block.contain(key, block.block_id):
            return None
        return _generation(pool, block, slot)

    if verify() is None:
        tensor_samples.record_unsampled(**receipt, reason="earlier_decoder_slot_generation_or_index_changed")
        return
    _capture(cache, block, slot, verify, **receipt)


@records.best_effort
def after_receive(worker, ready, failed):
    """Sample the confirmed destination after device receive handling."""
    if not enabled():
        return
    state = _state()
    for req in ready | failed:
        pending = state.pending.pop(req, None)
        if pending is None:
            continue
        remote, op, target = pending
        receipt = _receipt("d_after", req, remote, op)
        if req in failed or req not in ready or _active_target(state, req) != target or worker is not state.worker:
            tensor_samples.record_unsampled(**receipt, reason="decoder_receive_or_slot_generation_unverified")
            continue
        _, block, slot = target

        def verify():
            return slot[2] if _active_target(state, req) == target else None

        _capture(_worker_cache(worker), block, slot, verify, **receipt)
