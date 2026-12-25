"""Bind diagnostic KV copies to the live TP1 scheduler and registered buffers."""

import os
from dataclasses import dataclass, field
from time import perf_counter

from adapters import nixl_payload, records, tensor_samples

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
    payload_requests: dict = field(default_factory=dict)
    payload_pending: dict = field(default_factory=dict)


_live = None


def enabled():
    return os.environ.get("KVTRACE_TENSOR_SAMPLES") == "1"


def any_sampling():
    return enabled() or nixl_payload.enabled()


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


def _supported_engine(config, *, single_sequence=True):
    parallel = config.parallel_config
    return (
        parallel.distributed_executor_backend == "uni"
        and all(getattr(parallel, axis) == 1 for axis in (
            "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
            "prefill_context_parallel_size", "decode_context_parallel_size",
        ))
        and config.scheduler_config.async_scheduling is False
        and (not single_sequence or config.scheduler_config.max_num_seqs == 1)
        and config.model_config.model == "Qwen/Qwen3-4B-Instruct-2507"
    )


@records.best_effort
def engine_input(engine, request):
    """Remember the native request identity and same-process live allocator."""
    if not any_sampling():
        return
    state = _state()
    if nixl_payload.enabled():
        if not _supported_engine(engine.vllm_config, single_sequence=False):
            return
        manager = engine.scheduler.kv_cache_manager
        if state.manager is not None and state.manager is not manager:
            state.ambiguous = True
            return
        state.manager = manager
        state.payload_requests[request.request_id] = request.num_prompt_tokens
        return
    label = _fixture_label(request)
    if label is None:
        return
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
    if not any_sampling():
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


def _supported_worker(worker, *, single_sequence=True):
    return (
        worker is not None and _supported_engine(worker.vllm_config, single_sequence=single_sequence)
        and worker.backend_name == "FLASH_ATTN" and worker.tp_rank == 0
        and worker.block_size == BLOCK_TOKENS and worker._physical_blocks_per_logical_kv_block == 1
        and len(worker.kv_cache_config.transfer_groups) == 1
        and not worker.use_host_buffer and not worker._mixed_mem_types and not worker._has_mamba
        and not worker.use_mla and not worker.enable_permute_local_kv
        and not worker.enable_heterogeneous_attn_post_process
    )


def _worker_cache(worker):
    if not _supported_worker(worker):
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
    if nixl_payload.enabled():
        _prefill_payload(scheduler, request, metadata, leased)
        return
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
    if nixl_payload.enabled():
        _after_payload_receive(worker, ready, failed)
        return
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


def _payload_caches(worker):
    if not _supported_worker(worker, single_sequence=False):
        return None
    names = nixl_payload.LAYER_NAMES
    if (
        tuple(worker.region_names) != names
        or tuple(tuple(members) for members in worker.region_members) != tuple((name,) for name in names)
        or any(name not in worker.device_kv_caches for name in names)
    ):
        return None
    return tuple(worker.device_kv_caches[name] for name in names)


def _payload_slots(state, req, ordinals, blocks):
    from adapters.runtime import slot_reference

    if state.ambiguous or state.manager is None or req not in state.payload_requests:
        return None
    pool = state.manager.block_pool
    groups = state.manager.get_blocks(req).blocks
    if len(groups) != 1 or len(groups[0]) <= ordinals[-1]:
        return None
    slots = []
    for ordinal, block_id in zip(ordinals, blocks, strict=True):
        block = groups[0][ordinal]
        if block.block_id != block_id or block.ref_cnt <= 0:
            return None
        slot = slot_reference(pool, block)
        if slot is None or _generation(pool, block, slot) is None:
            return None
        slots.append(slot)
    return slots


def _block_list(groups, count=None):
    if not isinstance(groups, (list, tuple)) or len(groups) != 1:
        return None
    blocks = list(groups[0])
    if not blocks or any(type(block) is not int or block <= 0 for block in blocks):
        return None
    if len(set(blocks)) != len(blocks) or count is not None and len(blocks) != count:
        return None
    return blocks


def _payload_identity(stage, req, remote, op=None):
    return {"capture_stage": stage, "req": req, "remote": remote, "operation": op}


def _payload_geometry(
    identity, *, slots, block_ids, source_block_ids, source_block_ordinals, publication_tokens,
):
    counts = [min(BLOCK_TOKENS, publication_tokens - ordinal * BLOCK_TOKENS)
              for ordinal in source_block_ordinals]
    return {
        **identity, "slots": slots, "block_ids": block_ids, "source_block_ids": source_block_ids,
        "source_block_ordinals": source_block_ordinals, "publication_tokens": publication_tokens,
        "valid_rows_by_block": counts, "padding_rows_by_block": [BLOCK_TOKENS - count for count in counts],
        "format": "BF16", "row_bytes": nixl_payload.ROW_BYTES, "block_tokens": BLOCK_TOKENS,
        "rank": 0, "heads": nixl_payload.HEADS, "head_dim": nixl_payload.HEAD_DIM, "byte_order": "little",
        "layers": list(nixl_payload.LAYERS), "file_order": "layer_component_block_row_head_dim",
    }


def _publication_size(state, req, publication_tokens):
    prompt = state.payload_requests.get(req)
    if not (
        type(prompt) is int and 0 < prompt <= 4096
        and type(publication_tokens) is int and 0 < publication_tokens
        and publication_tokens in (prompt, prompt - 1)
    ):
        return None
    return (publication_tokens + BLOCK_TOKENS - 1) // BLOCK_TOKENS


def _prefill_payload(scheduler, request, metadata, leased):
    if not isinstance(metadata, dict) or not metadata.get("do_remote_prefill"):
        return
    req, remote = request.request_id, metadata.get("remote_request_id")
    identity = _payload_identity("prefill_native_publication", req, remote)
    state = _state()
    tokens = metadata.get("remote_num_tokens")
    count = _publication_size(state, req, tokens)
    worker = state.worker
    caches = _payload_caches(worker)
    blocks = _block_list(metadata.get("remote_block_ids"), count)
    expiry = metadata.get("remote_blocks_expiry_time")
    if type(expiry) not in (float, int) or expiry <= perf_counter():
        nixl_payload.unsampled(identity, "prefill_publication_lease_expired_or_missing")
        return

    def live_lease():
        return scheduler._reqs_need_send.get(req) == expiry and perf_counter() < expiry

    if (
        not leased or req != remote or count is None or blocks is None or caches is None
        or worker.engine_id != scheduler.engine_id or worker.engine_id != metadata.get("remote_engine_id")
        or not live_lease()
    ):
        nixl_payload.unsampled(identity, "prefill_lease_or_registered_payload_unverified")
        return
    ordinals = list(range(count))
    slots = _payload_slots(state, req, ordinals, blocks)
    if slots is None:
        nixl_payload.unsampled(identity, "prefill_publication_generations_unverified")
        return
    geometry = _payload_geometry(
        identity, slots=slots, block_ids=blocks, source_block_ids=blocks, source_block_ordinals=ordinals,
        publication_tokens=tokens,
    )
    nixl_payload.capture(
        geometry, caches, lambda: live_lease() and _payload_slots(state, req, ordinals, blocks) == slots,
    )


@records.best_effort
def payload_receive_plan(
    worker, req, remote, local_blocks, source_blocks, pairs, remote_info, *,
    by_region, awaiting, operation, remote_rank,
):
    """Remember only native destination and source identities before the read."""
    identity = _payload_identity("decoder_after_native_receive", req, remote, operation)
    state = _state()
    meta = worker._recving_metadata.get(req)
    peer = meta.remote if meta else None
    tokens = peer.num_tokens if peer else None
    count = _publication_size(state, req, tokens)
    before = _block_list(peer.block_ids, count) if peer else None
    destination = _block_list(local_blocks)
    source = _block_list(source_blocks)
    all_layers = list(nixl_payload.LAYERS)
    if (
        state.worker is not worker or _payload_caches(worker) is None or count is None or before is None
        or peer.request_id != remote or not awaiting or by_region
        or remote_rank != 0 or remote_info.remote_block_size != BLOCK_TOKENS
        or remote_info.remote_physical_blocks_per_logical != 1 or remote_info.remote_tp_size != 1
        or remote_info.remote_dcp_size != 1
        or list(pairs.local) != all_layers or list(pairs.remote) != all_layers
        or list(pairs.group) != [0] * len(all_layers)
        or source is None or destination is None or len(destination) != len(source)
        or before[-len(source):] != source
    ):
        nixl_payload.unsampled(identity, "native_receive_pairs_or_remote_publication_unverified")
        return
    ordinals = list(range(count - len(source), count))
    slots = _payload_slots(state, req, ordinals, destination)
    if slots is None:
        nixl_payload.unsampled(identity, "decoder_destination_generations_unverified_before_read")
        return
    geometry = _payload_geometry(
        identity, slots=slots, block_ids=destination, source_block_ids=source, source_block_ordinals=ordinals,
        publication_tokens=tokens,
    )
    state.payload_pending.setdefault(req, []).append(geometry)


def _after_payload_receive(worker, ready, failed):
    state = _state()
    for req in ready | failed:
        for geometry in state.payload_pending.pop(req, ()):
            ordinals, blocks, slots = (geometry[key] for key in ("source_block_ordinals", "block_ids", "slots"))
            caches = _payload_caches(worker) if state.worker is worker else None

            def verify_slots():
                return _payload_slots(state, req, ordinals, blocks) == slots

            if req in failed or req not in ready or caches is None or not verify_slots():
                nixl_payload.unsampled(geometry, "decoder_receive_or_slot_generations_unverified")
                continue
            nixl_payload.capture(geometry, caches, verify_slots)
