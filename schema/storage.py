"""Read native LMCache receipts using their pinned event contracts.

Derived records keep the original collector envelope so evidence references
point to the native receipt. The collector writes only the native record.
"""

from collections import defaultdict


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
    "l2.keys.accessed": ("access", "observed"),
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
    if name == "l2.keys.accessed":
        # The same notification is sent by explicit LRU touches and by loads.
        fields.update(access_kind=None, reason="native_l2_access_kind_unreported")
    elif name == "l1.keys.accessed":
        fields["access_kind"] = "cache_touch"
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
            "engine_id": _count(payload.get("engine_id")),
            "cache_salt": _text(payload.get("cache_salt")),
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


def _adapter_task(row):
    fields = (row.get("src"), row.get("adapter"), row.get("adapter_task"))
    return fields if all(_text(value) for value in fields) else None


def _prefetch_task(row):
    source, controller, task = row.get("src"), row.get("controller"), row.get("prefetch_id")
    return (source, controller, task) if _text(source) and _text(controller) and _count(task) is not None else None


def _evidence(row):
    return {key: row[key] for key in ("src", "seq", "ns")}


def _full_object_key(key):
    return (
        isinstance(key, dict)
        and all(_text(key.get(field)) for field in ("chunk_hash_hex", "model_name", "cache_salt"))
        and _count(key.get("kv_rank")) is not None and _count(key.get("object_group_id")) is not None
        and isinstance(key.get("tags"), dict)
    )


def link_filesystem_reads(reads, l2_load_completions, prefetch_submissions):
    """Attach exact prefetch session evidence to completed direct-filesystem reads."""
    completions = defaultdict(list)
    for row in l2_load_completions:
        task = _adapter_task(row)
        if task is not None:
            completions[task].append(row)
    submissions = defaultdict(list)
    for row in prefetch_submissions:
        task = _prefetch_task(row)
        if task is not None:
            submissions[task].append(row)
    for row in reads:
        yield _link_filesystem_read(row, completions, submissions)


def filesystem_operations(reads, writes, deletes):
    """Expose per-key filesystem outcomes with evidence from the same adapter instance."""
    rows = [
        row for row in reads
        if row.get("basis") in {"accepted_userspace_read", "filesystem_read_attempt"}
        and row.get("backend") == "fs"
    ]
    rows.extend(writes)
    rows.extend(deletes)
    publications = {}
    for row in sorted(rows, key=lambda row: (row["src"], row["seq"])):
        copy = row.get("copy")
        if not isinstance(copy, dict):
            copy = {}
        generation = _text(copy.get("generation"))
        path = _text(copy.get("path"))
        adapter = _text(row.get("adapter"))
        origin = (row["src"], adapter, path) if adapter is not None and path is not None else None
        receipt = None
        if origin is not None:
            if row["event"] == "filesystem_write" and row.get("published") is True:
                # Even without an observed generation, a replacement ends the
                # earlier pathname binding for this adapter.
                publications[origin] = row if generation is not None else None
            elif row["event"] == "filesystem_delete" and row.get("status") in {"completed", "not_found"}:
                publications.pop(origin, None)
            elif row["event"] == "read":
                prior = publications.get(origin)
                if row.get("status") == "not_found":
                    publications.pop(origin, None)
                elif generation is not None and prior is not None:
                    if prior["copy"]["generation"] == generation and prior["key"] == row["key"]:
                        receipt = _evidence(prior)
                    else:
                        publications.pop(origin, None)
        yield {
            "evidence": _evidence(row),
            **{key: value for key, value in row.items() if key not in {"src", "seq", "ns"}},
            "matching_publication": receipt,
        }


def _link_filesystem_read(row, completions, submissions):
    key = row.get("key")
    if not (
        row.get("basis") == "accepted_userspace_read" and row.get("backend") == "fs"
        and row.get("ok") is True and row.get("status", "completed") == "completed"
        and _full_object_key(key)
    ):
        return row
    completed = completions.get(_adapter_task(row), ())
    if len(completed) != 1:
        return row
    (completion,) = completed
    if not (
        _count(row.get("seq")) is not None and _count(completion.get("seq")) is not None
        and row["seq"] < completion["seq"]
        and isinstance(completion.get("keys"), list) and key in completion["keys"]
    ):
        return row
    submitted = submissions.get(_prefetch_task(completion), ())
    if len(submitted) != 1 or not _text(submitted[0].get("sid")):
        return row
    (submission,) = submitted
    if row.get("sid") not in (None, submission["sid"]):
        return row
    # The controller and filesystem threads may complete before the manager
    # returns the handle to its caller. The submission's sequence is immaterial.
    return {
        **row, "sid": submission["sid"], "controller": completion["controller"],
        "prefetch_id": completion["prefetch_id"],
        "request_binding": "controller_load_task_and_prefetch_submission",
        "l2_load_completion": _evidence(completion), "prefetch_submission": _evidence(submission),
    }
