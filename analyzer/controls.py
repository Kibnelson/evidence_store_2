"""Acceptance for direct shared-MP controls, independent of the NIXL gate."""

from collections import defaultdict
from hashlib import sha256
import json

from schema.storage import link_filesystem_reads

from .analysis import reference
from .mp_evidence import object_geometry, object_key, restore_operations, token_bindings

REQUIREMENTS = frozenset({"mp-restore", "filesystem-restore", "metadata-touch"})
CACHE_ROLE = "lmcache-prefill"


def _count(value):
    return type(value) is int and value >= 0


def _digest(value):
    return sha256(value.encode()).hexdigest()


def _key_id(key):
    return json.dumps(key, sort_keys=True, separators=(",", ":"))


def _keys(values, salt):
    return {
        _key_id(key) for key in values or ()
        if object_key(key, salt)
    }


def _engine_input(rows, external_id):
    inputs = [row for row in rows if row["event"] == "input" and row.get("external_req_id") == external_id]
    if isinstance(external_id, str) and external_id and len(inputs) == 1:
        row = inputs[0]
        if (
            isinstance(row.get("req"), str) and row["req"] and isinstance(row.get("tokens"), list)
            and all(map(_count, row["tokens"]))
        ):
            return row
    return None


def _sessions(rows, request, path=None):
    return {
        row["sid"] for row in rows
        if row["event"] == "session" and row.get("req") == request and (path is None or row.get("path") == path)
        and isinstance(row.get("sid"), str) and row["sid"]
    }


def _retained_lookups(metrics, sessions, sources, tier, salt):
    selected = defaultdict(set)
    for row in metrics["cache_lookup_records"]:
        submission = row.get("prefetch_submission")
        if (
            row.get("phase") == "tier_result" and row.get("sid") in sessions
            and row["evidence"]["src"] in sources
            and isinstance(submission, dict) and submission.get("src") == row["evidence"]["src"]
        ):
            retained = _keys([
                item["key"] for item in row.get("key_outcomes") or ()
                if item.get("hit") is True and item.get("source_tier") == tier
            ], salt)
            for key in retained:
                selected[key].add((row["evidence"]["src"], row.get("controller"), row.get("prefetch_id")))
    return selected


def _published_keys(metrics, sources, tier, salt, object_bytes):
    sizes = defaultdict(set)
    for row in metrics["storage_records"]:
        if row.get("event") != "store" or row.get("tier") != tier or row["evidence"]["src"] not in sources:
            continue
        for item in row.get("objects") or ():
            if object_key(item.get("key"), salt):
                size = item.get("object_bytes")
                sizes[_key_id(item["key"])].add(size if _count(size) else None)
    return {key for key, observed in sizes.items() if observed == {object_bytes}}


def _linked_reads(cache):
    return list(link_filesystem_reads(
        (row for row in cache if row["event"] == "read"),
        (row for row in cache if row["event"] == "l2_load_completed"),
        (row for row in cache if row["event"] == "prefetch_submission"),
    ))


def _file_reads(reads, sessions, keys, salt, object_bytes):
    verified = defaultdict(list)
    for row in reads:
        if (
            row.get("request_binding") != "controller_load_task_and_prefetch_submission"
            or row.get("sid") not in sessions or row.get("bytes") != object_bytes
            or row.get("expected_bytes") != object_bytes
        ):
            continue
        task = (row["src"], row["controller"], row["prefetch_id"])
        for key in _keys([row.get("key")], salt):
            if task in keys.get(key, ()):
                verified[key].append({
                    "read": reference(row), "load_completed": row["l2_load_completion"],
                    "prefetch_submission": row["prefetch_submission"], "bytes": row["bytes"],
                })
    exact = {key: reports[0] for key, reports in verified.items() if len(reports) == 1}
    return exact


def _warm_movement(rows, sessions, warm_request):
    for row in rows:
        if row.get("sid") not in sessions and row.get("req") != warm_request:
            continue
        payload = row.get("payload")
        payload = payload if isinstance(payload, dict) else {}
        if (
            (row.get("native_type") == "mp.retrieve.end" and any(
                payload.get(field) != 0 for field in ("retrieved_count", "num_tokens", "total_bytes")
            ))
            or (row.get("native_type") in {"cb.scatter.end", "cb.retrieve.end"} and payload.get("success") == 1)
            or (row["event"] == "mp_retrieve_geometry" and row.get("enqueue_ok") is True)
            or (row["event"] == "blend_scatter" and row.get("ok") is True)
            or row["event"] == "blend_applied"
        ):
            return True
    return False


def _unreconciled_reads(rows, sessions, salt, accepted):
    # Failed or short reads can move data without a controller completion.
    # Treat a same-salt read of unknown ownership as ambiguous in this fixture.
    for row in rows:
        if row.get("bytes") == 0 or row.get("backend") != "fs":
            continue
        if row.get("sid") in sessions:
            return True
        key = row.get("key")
        if (
            isinstance(key, dict) and key.get("cache_salt") == salt
            and row.get("sid") is None and reference(row) not in accepted
        ):
            return True
    return False


def check_control(manifest, coverage, metrics, rows, receipt, requirements):
    """Require independent engine, cache, and replay evidence from the same run."""
    errors = []
    evidence = {}
    if receipt is None:
        return ["Supply the control's replay receipt."], evidence
    if (
        manifest.get("case") != "shared-mp" or manifest.get("mp_layout") != "shared"
        or receipt.get("trace_run") != manifest["run"]
        or receipt.get("storage_mode") != manifest.get("storage")
    ):
        return ["The shared-MP replay receipt does not match this trace."], evidence

    disk = manifest["storage"] == "independent-l2"
    if not disk and requirements & {"filesystem-restore", "metadata-touch"}:
        return ["The filesystem controls require the independent-l2 shared-MP run."], evidence
    writers = coverage["writers"]
    by_role = defaultdict(list)
    for row in rows:
        by_role[writers[row["src"]]["role"]].append(row)
    expected_roles = {"prefill", "decode0", CACHE_ROLE}
    if (
        not coverage["complete"] or not expected_roles <= by_role.keys()
        or not any(row["event"] == "native_event" for row in by_role[CACHE_ROLE])
    ):
        errors.append("The control needs complete P, D0, and shared LMCache streams with native events.")

    seed = _engine_input(by_role["prefill"], receipt.get("seed_external_req_id"))
    reuse = _engine_input(by_role["decode0"], receipt.get("reuse_external_req_id"))
    count = receipt.get("prompt_tokens")
    chunk = manifest.get("lmcache_chunk_tokens")
    cache_salt = receipt.get("cache_salt")
    if (
        not _count(count) or not _count(chunk) or chunk == 0 or count < chunk
        or not isinstance(cache_salt, str) or not cache_salt
        or not seed or not reuse or seed["req"] == reuse["req"]
        or seed["tokens"] != reuse["tokens"] or len(reuse["tokens"]) != count
        or _digest(json.dumps(reuse["tokens"], separators=(",", ":"))) != receipt.get("prompt_sha256")
    ):
        errors.append("The control needs the exact seed and replay inputs linked to P and D0.")
        return errors, evidence

    evidence.update(seed_input=reference(seed), reuse_input=reference(reuse))
    salt = _digest(cache_salt)
    object_bytes = object_geometry(manifest)
    if object_bytes is None:
        errors.append("The control needs the pinned Qwen BF16 TP1 object geometry.")
        return errors, evidence
    required = count // chunk
    evidence["expected_object_bytes"] = object_bytes
    evidence["expected_gpu_restore_bytes"] = required * object_bytes
    seed_stats = receipt.get("seed_cached_token_stats")
    reuse_stats = receipt.get("reuse_cached_token_stats")
    tier = "L2" if disk else "L1"
    count_fields = ["gpu_chunks_restored", "l2_chunks_stored", "l2_chunks_loaded"] if disk else [
        "gpu_chunks_restored", "l1_chunks_stored",
    ]
    if (
        receipt.get("output_token_ids_match") is not True
        or not isinstance(seed_stats, dict) or not isinstance(reuse_stats, dict)
        or seed_stats.get("num_vllm_cached_tokens") != 0 or seed_stats.get("num_lmcache_cached_tokens") != 0
        or reuse_stats.get("num_vllm_cached_tokens") != 0
        or not _count(reuse_stats.get("num_lmcache_extra_cached_tokens"))
        or reuse_stats["num_lmcache_extra_cached_tokens"] < required * chunk
        or any(not _count(receipt.get(field)) or receipt[field] < required for field in count_fields)
        or (disk and receipt.get("pre_restore_clear") != {"l1_used_bytes": 0, "gpu_prefix_reset": True})
    ):
        errors.append("The serving receipt lacks the expected cold seed, full MP restores, or filesystem clear.")

    cache = by_role[CACHE_ROLE]
    sessions = _sessions(by_role["decode0"], reuse["req"], "mp")
    seed_sessions = _sessions(by_role["prefill"], seed["req"], "mp") | {seed["req"]}
    seed_hashes, seed_bindings = token_bindings(cache, seed_sessions, seed["tokens"], chunk)
    reuse_hashes, reuse_bindings = token_bindings(cache, sessions, reuse["tokens"], chunk)
    evidence.update(seed_token_bindings=seed_bindings, reuse_token_bindings=reuse_bindings)
    restored, restores = None, []
    if seed_hashes is None or reuse_hashes is None or seed_hashes != reuse_hashes:
        errors.append("The seed and decoder tokens lack matching native MP object hash bindings.")
    else:
        restored, restores = restore_operations(cache, sessions, salt, reuse_hashes, chunk, object_bytes)
        if restored is None:
            errors.append("MP GPU restores lack matching transfer starts, copied objects, or completed bytes.")
    sources = {proof["start"]["src"] for proof in restores}
    if restored is not None and (len(sources) != 1 or any(
        row["src"] not in sources for row in seed_bindings + reuse_bindings
    )):
        errors.append("The shared-MP control needs one cache writer for bindings and transfers.")
        restored, restores = None, []
    evidence["gpu_restores"] = restores

    restored_keys = {_key_id(key) for key in (restored or {}).values()}
    lookups = _retained_lookups(metrics, sessions, sources, tier, salt)
    published = _published_keys(metrics, sources, tier, salt, object_bytes)
    keys = {key: tasks for key, tasks in lookups.items() if key in published and key in restored_keys}
    if len(keys) != required:
        errors.append("The GPU restore needs every published object and decoder-bound lookup in the requested tier.")
    evidence["published_and_retained_keys"] = len(keys)

    linked_reads = _linked_reads(cache) if requirements & {"filesystem-restore", "metadata-touch"} else []
    reads = _file_reads(linked_reads, sessions, keys, salt, object_bytes)
    if "filesystem-restore" in requirements:
        if set(reads) != restored_keys or len(reads) != required:
            errors.append("The filesystem restore lacks exact accepted payload bytes for each restored decoder object.")
        evidence["filesystem_reads"] = list(reads.values())

    if "metadata-touch" in requirements:
        touch = receipt.get("metadata_touch")
        if not isinstance(touch, dict):
            touch = {}
        warm = _engine_input(by_role["prefill"], touch.get("external_req_id"))
        verified = []
        if warm and warm["req"] != seed["req"] and warm["tokens"] == seed["tokens"]:
            # The connector also uses the engine request ID for direct recency updates.
            warm_sessions = _sessions(by_role["prefill"], warm["req"]) | {warm["req"]}
            verified = [
                row for row in cache if row.get("access_kind") == "metadata_touch"
                and row.get("sid") in warm_sessions and row.get("bytes") == 0
                and _keys(row.get("keys"), salt) & keys.keys()
                and row.get("phase") in {"apc_covered_prefix", "end_session"}
            ]
            accepted = [row["read"] for row in reads.values()]
            if (
                _warm_movement(cache + by_role["prefill"], warm_sessions, warm["req"])
                or _unreconciled_reads(linked_reads, warm_sessions, salt, accepted)
            ):
                verified = []
        if not verified or touch.get("l2_chunks_loaded") != 0 or touch.get("gpu_chunks_restored") != 0:
            errors.append("The warm request lacks a bound metadata-only touch with zero data movement.")
        evidence["metadata_touches"] = [reference(row) for row in verified]
    return errors, evidence
