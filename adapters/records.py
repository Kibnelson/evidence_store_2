"""Translate verified hook observations without changing any serving result."""

import hashlib
import itertools
import logging
import math
import os
import uuid
from collections.abc import Mapping
from contextvars import ContextVar
from enum import Enum
from functools import wraps
from weakref import WeakKeyDictionary

from collector import emit

LOGGER = logging.getLogger("kvtrace.adapters")
_OPERATION_IDS = itertools.count(1)
_INSTANCE = uuid.uuid4().hex
_PENDING_READS = {}
_PREFETCH_CONTROLLERS = WeakKeyDictionary()
_L2_ADAPTERS = WeakKeyDictionary()
_L2_TOUCH = ContextVar("kvtrace_l2_touch", default=(None, None))


def best_effort(callback):
    @wraps(callback)
    def guarded(*args, **kwargs):
        try:
            return callback(*args, **kwargs)
        except Exception:
            LOGGER.exception("Trace observation failed in %s", callback.__name__)
            emit("adapter_error", adapter=callback.__name__, reason="observation_failed")
            return None

    return guarded


def _namespace(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def normalize(value):
    """Serialize native scalar/list metadata without touching device tensors."""
    if isinstance(value, Enum):
        return normalize(value.value)
    if value is None or isinstance(value, (str, int, bool)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, bytes):
        return value.hex()
    if isinstance(value, (tuple, list)):
        return [normalize(item) for item in value]
    if isinstance(value, Mapping):
        if all(isinstance(key, str) for key in value):
            return {
                key: _namespace(item) if key == "cache_salt" and isinstance(item, str)
                else normalize(item)
                for key, item in value.items()
            }
        return [{"key": normalize(key), "value": normalize(item)}
                for key, item in value.items()]
    if type(value).__name__ in ("ObjectKey", "ObjectKeyIdentity"):
        identity = getattr(value, "identity", value)
        return {
            "chunk_hash_hex": identity.chunk_hash.hex(), "model_name": identity.model_name,
            "kv_rank": identity.kv_rank, "object_group_id": identity.object_group_id,
            "cache_salt": _namespace(identity.cache_salt), "tags": normalize(identity.tags),
        }
    if type(value).__name__ == "L1ObjectMeta":
        return {"size_bytes": value.size_bytes, "backend": normalize(value.backend)}
    return {"unsupported_type": type(value).__name__}


@best_effort
def engine_input(core_request, engine_request):
    token_ids = engine_request.prompt_token_ids
    emit("input", stream="requests", req=engine_request.request_id,
         external_req_id=core_request.external_req_id,
         tokens=list(token_ids) if token_ids is not None else None,
         text=None, text_reason="not_captured_by_engine_input",
         **({"reason": "engine_prompt_has_no_token_array"} if token_ids is None else {}))


@best_effort
def nixl_publish(request, metadata):
    if metadata and metadata.get("do_remote_prefill") and metadata.get("remote_request_id"):
        emit("publish", req=request.request_id, remote=metadata["remote_request_id"],
             engine_id=metadata["remote_engine_id"],
             computed_tokens=metadata["remote_num_tokens"],
             physical_blocks=normalize(metadata["remote_block_ids"]),
             block_id_space="scheduler_logical",
             registration_generation=metadata["remote_registration_generation"],
             remote_tp_size=metadata.get("tp_size"), remote_pp_size=metadata.get("pp_size"),
             remote_dcp_size=metadata.get("dcp_size"))


def _physical_groups(groups):
    return [[int(block) for block in group] for group in groups]


@best_effort
def nixl_register_dlist(worker, dlist, strided_descriptors, memory_type):
    """Retain lengths and counts from the native prep call without device addresses."""
    layouts = worker.__dict__.setdefault("_kvtrace_dlists", {})
    layouts.pop(dlist, None)
    ends, lengths = [], []
    for row in strided_descriptors:
        length, count = int(row[1]), int(row[4])
        if length <= 0 or count <= 0:
            return
        end = (ends[-1] if ends else 0) + count
        if lengths and lengths[-1] == length:
            ends[-1] = end
        else:
            ends.append(end)
            lengths.append(length)
    layouts[dlist] = tuple(ends), tuple(lengths), memory_type


@best_effort
def nixl_forget_dlist(worker, dlist):
    getattr(worker, "_kvtrace_dlists", {}).pop(dlist, None)


def _descriptor_sizes(worker, dlist, ids):
    from bisect import bisect_right

    layout = getattr(worker, "_kvtrace_dlists", {}).get(dlist)
    if layout is None:
        return None, None
    ends, lengths, memory_type = layout
    if not ends or any(descriptor < 0 or descriptor >= ends[-1] for descriptor in ids):
        return None, memory_type
    return [lengths[bisect_right(ends, descriptor)] for descriptor in ids], memory_type


@best_effort
def nixl_geometry(worker, remote_info, pairs, read_spec, region_num_blocks, block_size_ratio):
    local_region_counts = worker.region_num_blocks or [worker.dst_num_blocks[worker.engine_id]] * (
        worker.num_regions or len(worker.block_len_per_layer)
    )
    return {
        "geometry_basis": "nixl_native_read_plan",
        "local_kernel_block_tokens": int(worker.block_size),
        "remote_kernel_block_tokens": int(remote_info.remote_block_size),
        "local_physical_blocks_per_logical": int(worker._physical_blocks_per_logical_kv_block),
        "remote_physical_blocks_per_logical": int(remote_info.remote_physical_blocks_per_logical),
        "block_ids_by_region": bool(read_spec.block_ids_by_region),
        "layout_has_mamba": bool(worker._has_mamba),
        "tp_ratio": int(worker.transfer_topo.tp_ratio(remote_info.remote_tp_size)),
        "local_dcp_size": int(worker.dcp_size), "remote_dcp_size": int(remote_info.remote_dcp_size),
        "block_size_ratio": int(block_size_ratio),
        "local_region_ids": [int(region) for region in pairs.local],
        "remote_region_ids": [int(region) for region in pairs.remote],
        "region_groups": [int(group) for group in pairs.group],
        "local_region_num_blocks": [int(count) for count in local_region_counts],
        "remote_region_num_blocks": [int(count) for count in region_num_blocks],
    }


def nixl_operation_id():
    return f"nixl-{_INSTANCE}-{os.getpid()}-{next(_OPERATION_IDS)}"


@best_effort
def nixl_submission(worker, handle, req, remote, local_blocks, remote_blocks,
                    remote_rank, local_descriptor_ids, remote_descriptor_ids, *,
                    remote_registration_generation=None, remote_engine_id=None,
                    local_dlist=None, remote_dlist=None, geometry=None, operation=None):
    operation = operation or nixl_operation_id()
    _PENDING_READS[os.getpid(), id(worker), handle] = operation
    local_ids = [int(descriptor) for descriptor in local_descriptor_ids]
    remote_ids = [int(descriptor) for descriptor in remote_descriptor_ids]
    emit("submit", req=req, op=operation, remote=remote, path="NIXL",
         span=None, **{"from": None, "to": None},
         reason="logical_slot_generation_unavailable",
         local_blocks=_physical_groups(local_blocks), remote_blocks=_physical_groups(remote_blocks),
         block_id_space="worker_kernel",
         remote_registration_generation=remote_registration_generation,
         remote_engine_id=remote_engine_id,
         local_rank=int(worker.tp_rank), remote_rank=int(remote_rank), descriptor_count=len(local_ids),
         **(geometry or {}))
    local_bytes, local_memory = _descriptor_sizes(worker, local_dlist, local_ids)
    remote_bytes, remote_memory = _descriptor_sizes(worker, remote_dlist, remote_ids)
    exact_pairs = local_bytes is not None and local_bytes == remote_bytes
    emit("descriptor", stream="descriptors", op=operation,
         local_descriptor_ids=local_ids, remote_descriptor_ids=remote_ids,
         local_descriptor_bytes=local_bytes, remote_descriptor_bytes=remote_bytes,
         local_memory=local_memory, remote_memory=remote_memory,
         payload_bytes=sum(local_bytes) if exact_pairs else None,
         basis="nixl_registered_strided_descriptors" if exact_pairs else None,
         **({} if exact_pairs else {"reason": "missing_or_inconsistent_dlist_geometry"}))


@best_effort
def nixl_done(worker, handle, req, ok, telemetry=None):
    operation = _PENDING_READS.pop((os.getpid(), id(worker), handle), None)
    if operation is None:
        return
    fields = {"req": req, "op": operation, "ok": ok, "bytes": None, "basis": None,
              "descriptor_count": None, "reason": "telemetry_missing" if ok else "transfer_failed"}
    if telemetry is not None and ok:
        fields.update(bytes=int(telemetry.totalBytes), basis="telemetry",
                      descriptor_count=int(telemetry.descCount))
        fields.pop("reason")
    emit("done", **fields)


@best_effort
def nixl_read_exception(worker, handle, req, failure_phase):
    if failure_phase == "telemetry":
        nixl_done(worker, handle, req, True)
        return
    operation = _PENDING_READS.pop((os.getpid(), id(worker), handle), None)
    if operation is not None:
        emit("nixl_observation_error", req=req, op=operation, phase=failure_phase,
             reason="native_completion_status_unavailable")


@best_effort
def nixl_notification(req, remote, rank, ok, *, remote_registration_generation=None,
                      remote_engine_id=None, reason=None, no_payload_posted_for_read=None,
                      local_rank=None, awaiting_kvs=None):
    emit("nixl_notification", req=req, remote=remote, remote_rank=int(rank), ok=ok,
         remote_registration_generation=remote_registration_generation,
         remote_engine_id=remote_engine_id, reason=reason,
         no_payload_posted_for_read=no_payload_posted_for_read,
         local_rank=local_rank, awaiting_kvs=awaiting_kvs)


@best_effort
def nixl_unsupported(req, remote, reason):
    emit("nixl_unsupported", req=req, remote=remote, reason=reason)


@best_effort
def scheduler_ready(request, load_failed, *, before=None, prefix_replay=None):
    if load_failed:
        emit("kv_wait_cleared", req=request.request_id, ok=False,
             reason="scheduler_remote_load_failed", computed_tokens=request.num_computed_tokens)
    else:
        after = request.num_computed_tokens
        tail = before - after if before is not None and before >= after else None
        reason = None
        if tail:
            reason = ("last_token_recompute" if tail == 1 and before == request.num_tokens
                      and prefix_replay == 0 else "scheduler_prefix_replay")
        emit("ready", req=request.request_id, kind="scheduler", computed_tokens=after,
             computed_tokens_before_ready=before, recomputed_tail_tokens=tail,
             recompute_span=[after, before] if tail else None, recompute_reason=reason,
             request_tokens=request.num_tokens, prompt_tokens=request.num_prompt_tokens)


@best_effort
def blend_session(req, sid):
    emit("session", req=req, sid=sid, path="blend")


@best_effort
def mp_session(req):
    emit("session", req=req, sid=req, path="mp", basis="submitted_lookup_ipc_key")


@best_effort
def mp_lookup_token_binding(key, hashes, previous_hash, start_chunk, chunk_size, unpack_tokens):
    tokens = unpack_tokens(key.token_bytes)
    offsets = [(start_chunk + index) * chunk_size for index in range(len(hashes))]
    chunks = [tokens[offset:offset + chunk_size] for offset in offsets]
    if not hashes or any(len(chunk) != chunk_size for chunk in chunks):
        return
    emit("native_event", native_type="mp.tokens", sid=key.request_id, native_wall_s=None,
         observation="reviewed_memory_lookup_suffix", payload=normalize({
             "chunk_hashes": hashes, "token_chunks": chunks, "token_offsets": offsets,
             "parent_hashes": [previous_hash, *hashes[:-1]], "model_name": key.model_name,
             "cache_salt": key.cache_salt,
         }))


@best_effort
def mp_retrieve_geometry(key, transfer_key, instance_id, device, model_name, chunk_size,
                         skip_first_n_tokens, group_skips, skipped_groups, has_unfull_chunk,
                         enqueue_ok, prefetched_keys, copied_object_bytes, total_bytes, num_tokens):
    complete_count = len(copied_object_bytes)
    emit("mp_retrieve_geometry", sid=key.request_id, transfer_key=transfer_key,
         engine_id=instance_id, device=str(device), model_name=model_name,
         cache_salt=_namespace(key.cache_salt), start=key.start, end=key.end, chunk_size=chunk_size,
         skip_first_n_tokens=skip_first_n_tokens, group_skips=list(group_skips),
         skipped_groups=sorted(skipped_groups), has_unfull_chunk=has_unfull_chunk,
         enqueue_ok=enqueue_ok, copied_keys=normalize(prefetched_keys[:complete_count]),
         copied_object_bytes=list(copied_object_bytes),
         unfull_copied_keys=normalize(prefetched_keys[complete_count:]),
         total_bytes=total_bytes, num_tokens=num_tokens, basis="ordinary_lmcache_driven_retrieve")


def _prefetch_controller_id(controller):
    controller_id = _PREFETCH_CONTROLLERS.get(controller)
    if controller_id is None:
        # Weak keys preserve identity for the controller's lifetime, even if
        # Python later reuses its address for another storage controller.
        controller_id = _PREFETCH_CONTROLLERS.setdefault(controller, uuid.uuid4().hex)
    return controller_id


@best_effort
def prefetch_submission(controller, handle):
    if handle.prefetch_request_id >= 0:
        emit("prefetch_submission", controller=_prefetch_controller_id(controller),
             prefetch_id=handle.prefetch_request_id, sid=handle.external_request_id or None,
             requested_keys=handle.total_requested_keys, basis="storage_manager_prefetch_handle")


@best_effort
def prefetch_result(controller, request, result, *, published):
    if not published:
        return
    masks = (result.hit_cells, result.l1_hit_cells, result.l2_hit_cells)
    if result.found_cells is not None:
        masks += (result.found_cells,)
    if any(len(plane) != len(request.key_groups) for plane in masks):
        raise ValueError("Prefetch receipt has an unexpected number of key groups")
    outcomes = []
    for group, row in enumerate(request.key_groups):
        if any(len(plane[group]) != len(row.keys) for plane in masks):
            raise ValueError("Prefetch receipt bitmap does not match the key group width")
        for column, key in enumerate(row.keys):
            hit, l1, l2 = (plane[group].test(column) for plane in masks[:3])
            found = masks[3][group].test(column) if len(masks) == 4 else None
            if (l1 and l2) or (hit != (l1 or l2)) or (hit and found is False):
                raise ValueError("Prefetch receipt reports inconsistent tier outcomes")
            outcomes.append({
                "key": normalize(key), "group": group, "column": column,
                "found": found, "hit": hit, "source_tier": "L1" if l1 else "L2" if l2 else None,
                "bytes": None, "backend": None,
            })
    emit("lookup", controller=_prefetch_controller_id(controller), prefetch_id=request.request_id,
         sid=None, path=None, phase="tier_result", status="per_key_result", key_outcomes=outcomes,
         basis="prefetch_controller_result")


@best_effort
def blend_applied(req, sid, matches):
    emit("blend_applied", req=req, sid=sid,
         matched_spans=[[row.cur_st, row.cur_ed] for row in matches],
         source_spans=[[row.old_st, row.old_st + row.cur_ed - row.cur_st] for row in matches],
         shifted_chunks=sum(row.old_st != row.cur_st for row in matches))


@best_effort
def blend_recompute(plan, candidates, chosen, active, layers, check_layer):
    emit("blend_recompute", req=plan["request_id"], matched_spans=normalize(plan["ranges"]),
         matched_tokens=candidates, selected_matched_tokens=chosen, later_layer_rows=active,
         prefix_tokens=plan["prefix_tokens"], check_layer=check_layer, layers=layers,
         ratio=plan["recompute_ratio"])


def _l2_adapter_id(adapter):
    adapter_id = _L2_ADAPTERS.get(adapter)
    if adapter_id is None:
        adapter_id = _L2_ADAPTERS.setdefault(adapter, uuid.uuid4().hex)
    return adapter_id


@best_effort
def l2_load_completed(controller, prefetch_id, adapter, task_id, loaded_keys):
    if loaded_keys:
        emit("l2_load_completed", controller=_prefetch_controller_id(controller),
             prefetch_id=prefetch_id, adapter=_l2_adapter_id(adapter), adapter_task=str(task_id),
             keys=normalize(loaded_keys), basis="prefetch_controller_adapter_result")


def touch_cached_keys(storage, sid, phase, keys):
    """Expose the caller's session during the synchronous recency update."""
    token = _L2_TOUCH.set((sid, phase))
    try:
        return storage.touch_cached_keys(keys)
    finally:
        _L2_TOUCH.reset(token)


@best_effort
def l2_metadata_touch(adapter, keys):
    if keys:
        sid, phase = _L2_TOUCH.get()
        emit("access", status="metadata_only", tier="l2", backend=adapter._backend_name,
             keys=normalize(keys), adapter=_l2_adapter_id(adapter), access_kind="metadata_touch",
             bytes=0, sid=sid, phase=phase, basis="l2_adapter_submit_touch")


@best_effort
def filesystem_file_identity(file):
    """Snapshot metadata from the descriptor that supplies the payload."""
    return filesystem_stat_identity(os.fstat(file if type(file) is int else file.fileno()))


@best_effort
def filesystem_stat_identity(metadata):
    return {"device": metadata.st_dev, "inode": metadata.st_ino, "size_bytes": metadata.st_size,
            "mtime_ns": metadata.st_mtime_ns, "ctime_ns": metadata.st_ctime_ns}


@best_effort
def filesystem_pin_fd(fd, descriptors):
    descriptors.append(os.dup(fd))


@best_effort
def filesystem_close_fd(fd):
    os.close(fd)


@best_effort
def filesystem_published_identity(descriptors, path):
    if len(descriptors) != 1:
        return None
    try:
        opened = filesystem_stat_identity(os.fstat(descriptors[0]))
        named = filesystem_stat_identity(os.stat(path, follow_symlinks=False))
    except OSError:
        # Another writer may have removed or replaced this pathname.
        return None
    return opened if opened == named else None


def _filesystem_copy(file_path, adapter, *, opened_file=None, stable=False, path_snapshot=None):
    generation = None
    if stable and opened_file is not None and adapter is not None:
        generation = ":".join(str(value) for value in (
            adapter, opened_file["device"], opened_file["inode"], opened_file["ctime_ns"],
            opened_file["mtime_ns"], opened_file["size_bytes"],
        ))
    return {
        "path": str(file_path), "generation": generation, "opened_file": opened_file,
        "path_snapshot": path_snapshot,
        "generation_basis": "adapter_scoped_fstat_version" if generation is not None else None,
    }


@best_effort
def filesystem_write(adapter, task_id, key, file_path, *, published=False, skipped=False,
                     expected_bytes=None, opened_file=None, error=None):
    adapter_id = _l2_adapter_id(adapter)
    actual = opened_file["size_bytes"] if published and opened_file is not None else None
    if skipped:
        status, actual = "skipped_existing", 0
    elif error is not None:
        status = "failed"
    elif actual is None or expected_bytes is None:
        status = "published_size_unknown"
    elif actual != expected_bytes:
        status = "short_write" if actual < expected_bytes else "size_mismatch"
    else:
        status = "completed"
    emit(
        "filesystem_write", key=normalize(key), tier="l2", backend="fs",
        op=f"fs-write-{_INSTANCE}-{os.getpid()}-{next(_OPERATION_IDS)}", adapter=adapter_id,
        adapter_task=str(task_id) if task_id is not None else None,
        status=status, ok=status in {"completed", "skipped_existing", "published_size_unknown"},
        published=published, bytes=actual, expected_bytes=expected_bytes,
        basis="published_file_size" if actual is not None and published else "filesystem_write_outcome",
        copy=_filesystem_copy(file_path, adapter_id, opened_file=opened_file, stable=published),
        error_type=type(error).__name__ if error is not None else None,
        error_number=error.errno if isinstance(error, OSError) else None,
    )


@best_effort
def filesystem_delete(adapter, key, file_path, *, path_snapshot=None, error=None):
    adapter_id = _l2_adapter_id(adapter)
    status = "not_found" if isinstance(error, FileNotFoundError) else "failed" if error else "completed"
    # stat followed by unlink does not establish the removed inode in the
    # presence of a concurrent replace. Preserve the snapshot as a hint only.
    emit(
        "filesystem_delete", key=normalize(key), tier="l2", backend="fs",
        op=f"fs-delete-{_INSTANCE}-{os.getpid()}-{next(_OPERATION_IDS)}", adapter=adapter_id,
        status=status, ok=status == "completed", bytes=0, basis="filesystem_path_unlink",
        copy=_filesystem_copy(file_path, adapter_id, path_snapshot=path_snapshot),
        error_type=type(error).__name__ if error is not None else None,
        error_number=error.errno if isinstance(error, OSError) else None,
    )


@best_effort
def filesystem_read(key, task_id, file_path, num_read, *, expected_bytes=None,
                    adapter=None, opened_file=None, closed_file=None, error=None):
    actual = int(num_read) if num_read is not None else None
    expected = int(expected_bytes) if expected_bytes is not None else None
    reason = None
    if isinstance(error, FileNotFoundError):
        status = "not_found"
        reason = "file_not_found"
    elif error is not None:
        status = "failed"
        reason = "filesystem_error"
    elif actual is None:
        status = "failed"
        reason = "byte_count_unavailable"
    elif expected is not None and actual < expected:
        status = "short_read"
        reason = "incomplete_payload"
    elif expected is not None and actual > expected:
        status = "failed"
        reason = "unexpected_byte_count"
    else:
        status = "completed"
    ok = status == "completed"
    operation = f"fs-read-{_INSTANCE}-{os.getpid()}-{next(_OPERATION_IDS)}"
    adapter_id = _l2_adapter_id(adapter) if adapter is not None else None
    emit(
        "read", key=normalize(key), tier="l2", backend="fs", ok=ok, status=status, reason=reason,
        access_kind="payload_read" if ok else "payload_read_attempt",
        copy=_filesystem_copy(
            file_path, adapter_id, opened_file=opened_file,
            stable=error is None and actual is not None and opened_file == closed_file,
        ),
        op=operation, adapter_task=str(task_id), bytes=actual, expected_bytes=expected,
        adapter=adapter_id,
        basis="accepted_userspace_read" if ok else "filesystem_read_attempt", sid=None,
        request_binding="requires_l2_load_completion" if ok and adapter is not None else "unknown",
        error_type=type(error).__name__ if error is not None else None,
        error_number=error.errno if isinstance(error, OSError) else None,
    )


@best_effort
def native_event(event):
    name = event.event_type.value
    fields = {"sid": event.session_id or None, "native_wall_s": event.timestamp,
              "payload": normalize(event.metadata)}
    if name == "cb.scatter.end":
        # The CUDA recorder transports bool metadata through its integer map.
        success = event.metadata.get("success")
        ok = bool(success) if type(success) in (bool, int) and success in (0, 1) else None
        emit("blend_scatter", ok=ok, **fields)
    emit("native_event", native_type=name, **fields)
