"""Opt-in evidence for eager Qwen FlashAttention model writes."""

import os
import re
import uuid
from collections import defaultdict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

from .records import best_effort, emit

BLOCK_TOKENS = 16
LAYER = re.compile(r"model\.layers\.([0-9]+)\.self_attn\.attn")
_batch = ContextVar("kvtrace_gpu_write_batch", default=None)
_engine = None
_allocations = {}
_buffers = {}


def enabled():
    return os.environ.get("KVTRACE_GPU_WRITES") == "1"


def _scope_supported(config):
    parallel = config.parallel_config
    return (
        parallel.distributed_executor_backend == "uni"
        and all(getattr(parallel, axis) == 1 for axis in (
            "tensor_parallel_size", "pipeline_parallel_size", "data_parallel_size",
            "prefill_context_parallel_size", "decode_context_parallel_size",
        ))
        and config.scheduler_config.async_scheduling is False
        and config.model_config.enforce_eager
        and config.model_config.model == "Qwen/Qwen3-4B-Instruct-2507"
        and str(config.model_config.dtype) == "torch.bfloat16"
        and config.speculative_config is None
    )


@best_effort
def bind_engine(engine):
    """Bind the allocator only when the scheduler and the worker share a process."""
    global _engine
    if not enabled() or not _scope_supported(engine.vllm_config):
        return
    pid = os.getpid()
    if _engine is None or _engine[0] != pid:
        _engine = (pid, engine.vllm_config, engine.scheduler.kv_cache_manager)
        _allocations.clear()
        _buffers.clear()
    elif _engine[2] is not engine.scheduler.kv_cache_manager:
        _engine = (pid, None, None)


@dataclass
class Batch:
    manager: object
    request_ids: tuple
    step: str = field(default_factory=lambda: f"gpu-step-{uuid.uuid4().hex}")
    input_batch: object = None
    pending: list = field(default_factory=list)


def _unobserved(reason, **fields):
    emit("kv_write_unobserved", reason=reason, **fields)


@best_effort
def _open_batch(runner, scheduler_output):
    if (
        _engine is None or _engine[0] != os.getpid() or _engine[1] is not runner.vllm_config
        or not _scope_supported(runner.vllm_config)
        or runner.extensible_kv_cache is not None
        or len(runner.kv_cache_config.kv_cache_groups) != 1
        or len(runner.kv_cache_config.transfer_groups) != 1
    ):
        _unobserved("unsupported_or_unbound_gpu_worker")
        return None
    return Batch(_engine[2], tuple(scheduler_output.num_scheduled_tokens))


@contextmanager
def model_batch(runner, scheduler_output, dummy_run):
    if not enabled():
        yield
        return
    batch = _open_batch(runner, scheduler_output) if not dummy_run and scheduler_output.total_num_scheduled_tokens else None
    token = _batch.set(batch)
    try:
        yield
    finally:
        _batch.reset(token)
        if batch is not None:
            _finish(batch)


def set_input_batch(input_batch):
    batch = _batch.get()
    if batch is not None:
        batch.input_batch = input_batch


def _slot(pool, block_id):
    from .runtime import slot_reference

    if not 0 <= block_id < len(pool.blocks):
        return None
    block = pool.blocks[block_id]
    if block.is_null or block.block_id != block_id or block.ref_cnt <= 0:
        return None
    slot = slot_reference(pool, block)
    return slot if slot is not None and slot[0] == pool._kvtrace_identity else None


def _ranges(offsets):
    ranges = []
    for offset in sorted(set(offsets)):
        if ranges and offset == ranges[-1][1]:
            ranges[-1][1] += 1
        else:
            ranges.append([offset, offset + 1])
    return ranges


def _placements(pool, flat_slots):
    positions = defaultdict(list)
    for flat in flat_slots:
        if flat < 0:
            continue
        block, row = divmod(flat, BLOCK_TOKENS)
        positions[block].append(row)
    placed = []
    for block, offsets in sorted(positions.items()):
        slot = _slot(pool, block)
        if slot is None:
            return None
        placed.append({"slot": slot, "row_ranges": _ranges(offsets)})
    return placed


def _exact_rows(batch, pool, flat_slots):
    """Attach request/token rows only if native slots reproduce the live tables."""
    inputs = batch.input_batch
    if inputs is None or len(flat_slots) < inputs.num_tokens or set(inputs.req_ids) != set(batch.request_ids) or any(
        slot >= 0 for slot in flat_slots[inputs.num_tokens:]
    ):
        return None
    bounds = inputs.query_start_loc_np
    positions = inputs.positions[:inputs.num_tokens].detach().cpu().tolist()
    rows = []
    for index, request in enumerate(inputs.req_ids):
        groups = batch.manager.get_blocks(request).blocks
        if len(groups) != 1:
            return None
        blocks = groups[0]
        for i in range(int(bounds[index]), int(bounds[index + 1])):
            flat = flat_slots[i]
            if flat < 0:
                continue
            page, row = divmod(positions[i], BLOCK_TOKENS)
            block_id, physical_row = divmod(flat, BLOCK_TOKENS)
            if not 0 <= page < len(blocks) or blocks[page].block_id != block_id or row != physical_row:
                return None
            slot = _slot(pool, block_id)
            if (
                rows and rows[-1]["req"] == request and rows[-1]["slot"] == slot
                and rows[-1]["span"][1] == positions[i] and rows[-1]["row_range"][1] == row
            ):
                rows[-1]["span"][1] += 1
                rows[-1]["row_range"][1] += 1
            else:
                rows.append({"req": request, "span": [positions[i], positions[i] + 1],
                             "slot": slot, "row_range": [row, row + 1]})
    return rows


def _buffer(cache, pool, layer):
    storage = cache.untyped_storage()
    device, size = str(cache.device), storage.nbytes()
    key = (pool._kvtrace_identity, device, storage.data_ptr(), size)
    allocation = _allocations.get(key)
    if allocation is None:
        allocation = _allocations[key] = f"allocation-{uuid.uuid4().hex}"
    shape, stride = tuple(cache.shape), tuple(cache.stride())
    offset = cache.storage_offset() * cache.element_size()
    view = (allocation, shape, stride, offset, layer)
    identity = _buffers.get(view)
    if identity is None:
        identity = _buffers[view] = f"buffer-{uuid.uuid4().hex}"
        emit("device_kv_pool", stream="placements", pool=pool._kvtrace_identity, device=device,
             layer=layer, rank=0, group=0, buffer=identity, allocation=allocation,
             allocation_bytes=size, storage_offset_bytes=offset, block_tokens=BLOCK_TOKENS,
             block_stride_bytes=stride[0] * cache.element_size(),
             slot_payload_bytes=shape[1] * shape[2] * shape[3] * cache.element_size(),
             slot_capacity=shape[0],
             shape=list(shape), strides=list(stride), layout="HND_packed_KV", format="BF16")
    return identity


@best_effort
def before_model_write(layer, cache, slot_mapping):
    """Resolve actual slots before the native FlashAttention write is enqueued."""
    batch = _batch.get()
    if batch is None:
        return None
    match = LAYER.fullmatch(layer.layer_name)
    if not (
        match and int(match[1]) < 36 and layer.attn_type == "decoder"
        and cache.is_cuda and str(cache.dtype) == "torch.bfloat16"
        and len(cache.shape) == 4 and tuple(cache.shape[1:]) == (8, BLOCK_TOKENS, 256)
        and len(slot_mapping.shape) == 1 and slot_mapping.device == cache.device
    ):
        _unobserved("unsupported_flash_attention_write_layout", layer_name=layer.layer_name)
        return None
    pool = batch.manager.block_pool
    flat_slots = slot_mapping.detach().cpu().tolist()
    placements = _placements(pool, flat_slots)
    if placements is None or any(row["slot"][1] >= cache.shape[0] for row in placements):
        _unobserved("model_write_slot_generation_unavailable", layer_name=layer.layer_name)
        return None
    if not placements:
        return None
    layer_index = int(match[1])
    fields = {
        "kind": "model_flash_attention", "op": f"gpu-write-{uuid.uuid4().hex}",
        "step": batch.step,
        "device": str(cache.device), "layer": layer_index, "rank": 0, "group": 0,
        "buffer": _buffer(cache, pool, layer_index), "placements": placements,
    }
    rows = _exact_rows(batch, pool, flat_slots)
    if rows is None:
        fields["request_row_binding"] = "unknown"
    else:
        fields.update(request_rows=rows, request_row_binding="native_batch_and_live_slot_mapping")
    return fields, cache.device


@best_effort
def model_write_enqueued(ticket):
    if ticket is None:
        return
    import torch

    fields, device = ticket
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    emit("kv_write", stream="placements", phase="enqueued", **fields)
    _batch.get().pending.append((event, fields))


@best_effort
def _finish(batch):
    pool = batch.manager.block_pool
    for event, fields in batch.pending:
        try:
            event.synchronize()
        except RuntimeError:
            _unobserved("model_write_device_completion_unavailable", op=fields["op"])
            continue
        if any(_slot(pool, item["slot"][1]) != item["slot"] for item in fields["placements"]):
            _unobserved("model_write_slot_generation_changed", op=fields["op"])
            continue
        emit("kv_write", stream="placements", phase="completed", **fields)
    if batch.input_batch is not None and not batch.pending:
        _unobserved("no_flash_attention_write_observed", step=batch.step, requests=list(batch.request_ids))


@best_effort
def observe_block_mutations(scheduler_output):
    """Invalidate prior destination evidence when zeroing or COW enqueues writes."""
    batch = _batch.get()
    if batch is None:
        return
    pool = batch.manager.block_pool
    for kind, block_ids in (
        ("zero_on_allocate", scheduler_output.new_block_ids_to_zero or ()),
        ("copy_on_write", (copy.dst_block_id for copy in scheduler_output.kv_cache_block_copies or ())),
    ):
        blocks = sorted(set(block_ids))
        if blocks:
            emit("kv_mutation", stream="placements", kind=kind, phase="enqueued", step=batch.step,
                 pool=pool._kvtrace_identity, blocks=blocks, slots=[_slot(pool, block) for block in blocks],
                 row_range=[0, BLOCK_TOKENS], scope="all_cache_layers",
                 byte_provenance="unobserved")
