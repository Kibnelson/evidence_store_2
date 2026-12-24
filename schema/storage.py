"""Read native LMCache receipts using their pinned event contracts.

Derived records keep the original collector envelope so evidence references
point to the native receipt. The collector writes only the native record.
"""


_L1_EVENTS = {
    "l1.write.finished": ("store", "published"),
    "l1.write_finished_and_read_reserved": ("store", "published_and_read_reserved"),
    "l1.keys.evicted": ("evict", "removed"),
    "l1.keys.accessed": ("access", "touched"),
    "l1.read.reserved": ("read_reservation", "reserved"),
    "l1.read.finished": ("read_release", "released"),
}
_L2_EVENTS = {
    "l2.keys.stored": ("store", "published"),
    "l2.keys.deleted": ("evict", "removed"),
    "l2.keys.accessed": ("access", "touched"),
}
_LOOKUP_RESULTS = {
    "mp.lookup_prefetch.end": (
        "mp", ("found_count", "requested_tokens", "apc_covered_tokens", "hit_tokens",
               "l1_hit_tokens", "l2_hit_tokens", "l1_hit_keys", "l2_hit_keys",
               "prompt_tokens", "engine_hit_tokens", "request_hit_tokens",
               "unfull_chunk_boundary", "unfull_chunk_probes"),
    ),
    "cb.lookup.end": (
        "blend", ("num_tokens", "fingerprint_hits", "prefix_hits", "prefix_chunks",
                  "storage_hits", "stale_chunks", "prefix_hit_tokens",
                  "segmented_prefix_hit_tokens", "non_prefix_hit_tokens", "hit_tokens",
                  "requested_tokens"),
    ),
}


def _count(value):
    return value if type(value) is int and value >= 0 else None


def _text(value):
    return value if isinstance(value, str) and value else None


def _array(value):
    return value if isinstance(value, list) else None


def _native_flag(value):
    # CUDA callbacks serialize booleans through their integer metadata map.
    return bool(value) if type(value) in (bool, int) and value in (0, 1) else None


def _lifecycle(name, payload, tier, event, status):
    keys = _array(payload.get("keys"))
    if keys == []:
        return None
    fields = {
        "event": event, "status": status, "tier": tier, "keys": keys,
        "l1_tag": _text(payload.get("l1_tag")) if tier == "L1" else None,
        "backend": _text(payload.get("backend")) if tier == "L2" else None,
        "shared": _native_flag(payload.get("shared")) if tier == "L2" else None,
        "bytes": None, "object_bytes": None, "objects": None,
    }
    if keys is None:
        fields["reason"] = "native_object_keys_missing"
        return fields
    if tier == "L1":
        metadata = _array(payload.get("meta"))
        if metadata is not None and len(metadata) == len(keys):
            fields["objects"] = [
                {"key": key, "object_bytes": _count(meta.get("size_bytes")),
                 "backend": _text(meta.get("backend"))}
                if isinstance(meta, dict) else {"key": key, "object_bytes": None, "backend": None}
                for key, meta in zip(keys, metadata)
            ]
            backends = {row["backend"] for row in fields["objects"]}
            if len(backends) == 1:
                fields["backend"] = next(iter(backends))
    elif name == "l2.keys.stored":
        sizes = _array(payload.get("sizes"))
        if sizes is not None and len(sizes) == len(keys):
            fields["objects"] = [
                {"key": key, "object_bytes": _count(size), "backend": fields["backend"]}
                for key, size in zip(keys, sizes)
            ]
    if fields["objects"] is not None:
        sizes = [row["object_bytes"] for row in fields["objects"]]
        if all(size is not None for size in sizes):
            fields["object_bytes"] = sum(sizes)
    return fields


def _lookup(name, payload):
    if name == "mp.lookup":
        return {
            "event": "lookup", "phase": "candidates", "status": "outcome_unknown",
            # Both ordinary MP and Blend emit this event.
            "path": None, "keys": None, "key_outcomes": None,
            "candidate_chunk_hashes": _array(payload.get("chunk_hashes")),
            "candidate_chunk_size": _count(payload.get("chunk_size")),
            "sequence_tokens": _count(payload.get("seq_len")),
            "requested_tokens": None, "hit_tokens": None, "unserved_tokens": None,
            "reason": "native_candidates_have_no_lookup_outcomes",
            "model_name": _text(payload.get("model_name")),
        }
    path, counts = _LOOKUP_RESULTS[name]
    observed = {key: _count(payload.get(key)) for key in counts}
    requested, hits = observed["requested_tokens"], observed["hit_tokens"]
    # The provider's requested denominator excludes some tails. Keep its
    # own measurements even if a partial hit extends past that denominator.
    unserved = (
        requested - hits
        if requested is not None and hits is not None and hits <= requested else None
    )
    return {
        "event": "lookup", "phase": "result", "status": "aggregate_result",
        "path": path, "keys": None, "key_outcomes": None,
        "reason": "native_lookup_result_has_no_per_key_outcomes",
        "unserved_tokens": unserved, **observed,
        "model_name": _text(payload.get("model_name")),
        "cache_salt": _text(payload.get("cache_salt")),
        "early_exit_reason": _text(payload.get("early_exit_reason")),
        "no_gpu_context": _native_flag(payload.get("no_gpu_context")),
    }


def _read(name, payload):
    if name == "l1.read.failed":
        return {
            "event": "read", "status": "failed", "path": None, "tier": "L1",
            "backend": None, "keys": _array(payload.get("keys")), "bytes": None,
            "during": _text(payload.get("during")), "reason": _text(payload.get("reason")),
        }
    if name == "mp.retrieve.end":
        tokens = _count(payload.get("num_tokens"))
        keys = _count(payload.get("retrieved_count"))
        observed_bytes = _count(payload.get("total_bytes"))
        completed = tokens is not None and tokens > 0 and keys is not None and keys > 0
        return {
            "event": "read", "status": "completed" if completed else "outcome_unknown",
            "path": "mp", "tier": "L1", "backend": None, "keys": None,
            "bytes": observed_bytes if completed else None,
            "native_reported_bytes": observed_bytes,
            "retrieved_count": keys, "num_tokens": tokens,
            "transfer_key": _text(payload.get("transfer_key")),
            "device": _text(payload.get("device")),
            "reason": ("native_read_has_no_key_or_backend_detail" if completed
                       else "native_read_end_has_no_confirmed_delivery"),
        }
    success = _native_flag(payload.get("success"))
    status = {True: "completed", False: "failed", None: "outcome_unknown"}[success]
    return {
        "event": "read", "status": status, "path": "blend", "tier": "L1",
        "backend": None, "keys": None, "bytes": None,
        "worker_id": _count(payload.get("worker_id")),
        "reason": "native_read_has_no_keys_backend_or_payload_bytes",
    }


def native_storage_records(rows):
    """Yield storage, access, and lookup records with native provenance."""
    for row in rows:
        name = row.get("native_type")
        payload = row.get("payload")
        if not isinstance(name, str) or not isinstance(payload, dict):
            continue
        if name in _L1_EVENTS:
            fields = _lifecycle(name, payload, "L1", *_L1_EVENTS[name])
        elif name in _L2_EVENTS:
            fields = _lifecycle(name, payload, "L2", *_L2_EVENTS[name])
        elif name in _LOOKUP_RESULTS or name == "mp.lookup":
            fields = _lookup(name, payload)
        elif name in ("mp.retrieve.end", "cb.retrieve.end", "l1.read.failed"):
            fields = _read(name, payload)
        else:
            continue
        if fields is not None:
            yield {**{key: value for key, value in row.items() if key != "payload"}, **fields}
