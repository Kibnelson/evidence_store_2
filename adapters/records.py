"""Translate verified hook observations without changing any serving result."""

import hashlib
import itertools
import logging
import math
import os
import uuid
from collections.abc import Mapping
from enum import Enum
from functools import wraps

from collector import emit

LOGGER = logging.getLogger("kvtrace.adapters")
_OPERATION_IDS = itertools.count(1)
_INSTANCE = uuid.uuid4().hex
_PENDING_READS = {}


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
             registration_generation=metadata["remote_registration_generation"])


def _physical_groups(groups):
    return [[int(block) for block in group] for group in groups]


@best_effort
def nixl_submission(worker, handle, req, remote, local_blocks, remote_blocks,
                    remote_rank, local_descriptor_ids, remote_descriptor_ids):
    operation = f"nixl-{_INSTANCE}-{os.getpid()}-{next(_OPERATION_IDS)}"
    _PENDING_READS[os.getpid(), id(worker), handle] = operation
    local_ids = [int(descriptor) for descriptor in local_descriptor_ids]
    remote_ids = [int(descriptor) for descriptor in remote_descriptor_ids]
    emit("submit", req=req, op=operation, remote=remote, path="NIXL",
         span=None, **{"from": None, "to": None},
         reason="logical_slot_generation_unavailable",
         local_blocks=_physical_groups(local_blocks), remote_blocks=_physical_groups(remote_blocks),
         local_rank=int(worker.tp_rank), remote_rank=int(remote_rank), descriptor_count=len(local_ids))
    emit("descriptor", stream="descriptors", op=operation,
         local_descriptor_ids=local_ids, remote_descriptor_ids=remote_ids,
         local_memory=None, remote_memory=None, reason="memory_geometry_not_observed")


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
def nixl_notification(req, remote, rank, ok):
    emit("nixl_notification", req=req, remote=remote, remote_rank=int(rank), ok=ok)


@best_effort
def nixl_unsupported(req, remote, reason):
    emit("nixl_unsupported", req=req, remote=remote, reason=reason)


@best_effort
def scheduler_ready(request, load_failed):
    if load_failed:
        emit("kv_wait_cleared", req=request.request_id, ok=False,
             reason="scheduler_remote_load_failed", computed_tokens=request.num_computed_tokens)
    else:
        emit("ready", req=request.request_id, kind="scheduler",
             computed_tokens=request.num_computed_tokens)


@best_effort
def blend_session(req, sid):
    emit("session", req=req, sid=sid, path="blend")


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
