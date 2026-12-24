"""Acceptance for direct shared-MP controls, independent of the NIXL gate."""

from collections import defaultdict
from hashlib import sha256
import json

from schema.storage import link_filesystem_reads

from .analysis import reference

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
        if isinstance(key, dict) and key.get("cache_salt") == salt and key.get("chunk_hash_hex")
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


def _sessions(rows, request):
    return {
        row["sid"] for row in rows
        if row["event"] == "session" and row.get("req") == request and row.get("path") == "mp"
        and isinstance(row.get("sid"), str) and row["sid"]
    }


def _gpu_restores(cache, sessions, salt):
    restores = {}
    for row in cache:
        if row.get("native_type") != "mp.retrieve.end" or row.get("sid") not in sessions:
            continue
        payload = row.get("payload")
        if not isinstance(payload, dict):
            return []
        transfer = payload.get("transfer_key")
        device = payload.get("device")
        if (
            payload.get("cache_salt") != salt or not isinstance(device, str)
            or not device.startswith("cuda:") or not isinstance(transfer, str) or not transfer
            or transfer in restores
            or any(not _count(payload.get(field)) or payload[field] == 0
                   for field in ("num_tokens", "retrieved_count", "total_bytes"))
        ):
            return []
        restores[transfer] = row
    return list(restores.values())


def _retained_lookups(metrics, sessions, sources, tier, salt):
    selected = defaultdict(set)
    for row in metrics["cache_lookup_records"]:
        if (
            row.get("phase") == "tier_result" and row.get("sid") in sessions
            and row["evidence"]["src"] in sources
        ):
            retained = _keys([
                item["key"] for item in row.get("key_outcomes") or ()
                if item.get("hit") is True and item.get("source_tier") == tier
            ], salt)
            for key in retained:
                selected[key].add((row["evidence"]["src"], row.get("controller"), row.get("prefetch_id")))
    return selected


def _file_reads(cache, sessions, keys, salt):
    verified = set()
    evidence = []
    for row in link_filesystem_reads(
        (row for row in cache if row["event"] == "read"),
        (row for row in cache if row["event"] == "l2_load_completed"),
        (row for row in cache if row["event"] == "prefetch_submission"),
    ):
        if (
            row.get("request_binding") != "controller_load_task_and_prefetch_submission"
            or row.get("sid") not in sessions or not _count(row.get("bytes")) or row["bytes"] == 0
        ):
            continue
        task = (row["src"], row["controller"], row["prefetch_id"])
        observed = {key for key in _keys([row.get("key")], salt) if task in keys.get(key, ())}
        if observed:
            verified.update(observed)
            evidence.append({
                "read": reference(row), "load_completed": row["l2_load_completion"],
                "prefetch_submission": row["prefetch_submission"],
            })
    return verified, evidence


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
    required = count // chunk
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
    sources = {row["src"] for row in cache}
    sessions = _sessions(by_role["decode0"], reuse["req"])
    restored = _gpu_restores(cache, sessions, salt)
    if (
        sum(row["payload"]["num_tokens"] for row in restored) < required * chunk
        or sum(row["payload"]["retrieved_count"] for row in restored) < required
    ):
        errors.append("No complete, decoder-bound MP GPU restore accounts for the expected cached tokens.")
    evidence["gpu_restores"] = [reference(row) for row in restored]
    keys = _retained_lookups(metrics, sessions, sources, tier, salt)
    published = set()
    for row in metrics["storage_records"]:
        if row.get("event") == "store" and row.get("tier", "").upper() == tier and row["evidence"]["src"] in sources:
            published.update(_keys(row.get("keys"), salt))
    keys = {key: tasks for key, tasks in keys.items() if key in published}
    if len(keys) < required:
        errors.append("The expected published objects lack decoder-bound, per-key lookup results in the requested tier.")
    evidence["published_and_retained_keys"] = len(keys)

    if "filesystem-restore" in requirements:
        read_keys, reads = _file_reads(cache, sessions, keys, salt)
        if len(read_keys) < required:
            errors.append("The filesystem restore lacks successful payload reads bound to the decoder's retained keys.")
        evidence["filesystem_reads"] = reads

    if "metadata-touch" in requirements:
        touch = receipt.get("metadata_touch")
        if not isinstance(touch, dict):
            touch = {}
        warm = _engine_input(by_role["prefill"], touch.get("external_req_id"))
        verified = []
        if warm and warm["req"] != seed["req"] and warm["tokens"] == seed["tokens"]:
            # The pinned MP connector uses the engine request ID as the session
            # ID on APC and end-session touch paths, even without a prefetch.
            direct = {warm["req"]}
            verified = [
                row for row in cache if row.get("access_kind") == "metadata_touch"
                and row.get("sid") in direct and row.get("bytes") == 0 and _keys(row.get("keys"), salt) & keys.keys()
                and row.get("phase") in {"apc_covered_prefix", "end_session"}
            ]
            if any(
                row.get("sid") in direct and row.get("native_type") == "mp.retrieve.end"
                for row in cache
            ):
                verified = []
        if not verified or touch.get("l2_chunks_loaded") != 0 or touch.get("gpu_chunks_restored") != 0:
            errors.append("The warm request lacks a bound metadata-only touch with zero data movement.")
        evidence["metadata_touches"] = [reference(row) for row in verified]
    return errors, evidence
