"""Object and GPU transfer evidence for the uncompressed Qwen BF16 control."""

from collections import defaultdict

from .analysis import reference

QWEN_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
QWEN_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
QWEN_BYTES_PER_TOKEN = 36 * 8 * 128 * 2 * 2
# LMCache packs world size, global rank, local world size, and local rank.
SINGLE_WORKER_KV_RANK = 0x01_00_01_00


def _count(value):
    return type(value) is int and value >= 0


def object_geometry(manifest):
    if (
        manifest.get("model") == QWEN_MODEL and manifest.get("model_revision") == QWEN_REVISION
        and manifest.get("kv_format") == "BF16" and manifest.get("tensor_parallel_size") == 1
        and manifest.get("lmcache_chunk_tokens") == 256
    ):
        return 256 * QWEN_BYTES_PER_TOKEN
    return None


def object_key(key, salt):
    return (
        isinstance(key, dict) and key.get("model_name") == QWEN_MODEL and key.get("cache_salt") == salt
        and key.get("kv_rank") == SINGLE_WORKER_KV_RANK and key.get("object_group_id") == 0
        and isinstance(key.get("chunk_hash_hex"), str) and bool(key["chunk_hash_hex"])
        and isinstance(key.get("tags"), dict) and key["tags"].get("revision") == QWEN_REVISION
    )


def token_bindings(cache, sessions, tokens, chunk):
    """Match both engine inputs to native token/hash bindings for every full prefix chunk."""
    offsets = range(0, len(tokens) - chunk + 1, chunk)
    hashes = {}
    evidence = []
    for row in cache:
        if row.get("sid") not in sessions or row.get("native_type") != "mp.tokens":
            continue
        data = row.get("payload")
        if not isinstance(data, dict):
            return None, []
        fields = tuple(data.get(name) for name in ("chunk_hashes", "token_chunks", "token_offsets"))
        if not all(isinstance(field, list) for field in fields) or len({len(field) for field in fields}) != 1:
            return None, []
        for digest, token_ids, start in zip(*fields):
            if (
                not isinstance(digest, str) or not digest or not _count(start) or start % chunk
                or not isinstance(token_ids, list) or not token_ids or not all(map(_count, token_ids))
                or start + len(token_ids) > len(tokens) or token_ids != tokens[start:start + len(token_ids)]
            ):
                return None, []
            if start in offsets:
                if len(token_ids) != chunk or start in hashes and hashes[start] != digest:
                    return None, []
                hashes[start] = digest
        evidence.append(reference(row))
    if set(hashes) != set(offsets) or len(set(hashes.values())) != len(hashes):
        return None, []
    return hashes, evidence


def restore_operations(cache, sessions, salt, hashes, chunk, object_bytes):
    """Require the same START, actual enqueued geometry and stream-completed END."""
    transfers = defaultdict(dict)
    for row in cache:
        if row.get("sid") not in sessions:
            continue
        kind = {
            "mp.retrieve.start": "start", "mp.retrieve.end": "end",
        }.get(row.get("native_type"))
        if row["event"] == "mp_retrieve_geometry":
            kind = "geometry"
        if kind is None:
            continue
        data = row if kind == "geometry" else row.get("payload")
        if not isinstance(data, dict) or not isinstance(data.get("transfer_key"), str) or not data["transfer_key"]:
            return None, []
        operation = transfers[row["src"], row["sid"], data["transfer_key"]]
        if kind in operation:
            return None, []
        operation[kind] = (row, data)

    restored = {}
    evidence = []
    for stages in transfers.values():
        if set(stages) != {"start", "end", "geometry"}:
            return None, []
        start_row, start = stages["start"]
        end_row, end = stages["end"]
        geometry_row, geometry = stages["geometry"]
        if not _validate_transfer(start_row, start, end_row, end, geometry, salt, chunk, object_bytes):
            return None, []
        offset = geometry["start"]
        for index, key in enumerate(geometry["copied_keys"]):
            position = offset + index * chunk
            if (
                not object_key(key, salt) or position in restored
                or hashes.get(position) != key.get("chunk_hash_hex")
            ):
                return None, []
            restored[position] = key
        evidence.append({
            "start": reference(start_row), "geometry": reference(geometry_row), "end": reference(end_row),
            "host_object_bytes": geometry["total_bytes"], "skipped_tokens": geometry["skip_first_n_tokens"],
        })
    if set(restored) != set(hashes):
        return None, []
    return restored, evidence


def _validate_transfer(start_row, start, end_row, end, geometry, salt, chunk, object_bytes):
    device, engine = start.get("device"), start.get("engine_id")
    copied = geometry.get("copied_keys")
    begin, stop = geometry.get("start"), geometry.get("end")
    if (
        start_row["seq"] >= end_row["seq"] or not isinstance(device, str) or not device.startswith("cuda:")
        or not (_count(engine) or isinstance(engine, str) and engine)
        or any(payload.get("device") != device or payload.get("engine_id") != engine
               or payload.get("model_name") != QWEN_MODEL for payload in (start, end, geometry))
        or end.get("cache_salt") != salt or geometry.get("cache_salt") != salt
        or not _count(begin) or not _count(stop) or begin % chunk or stop <= begin
        or geometry.get("chunk_size") != chunk or geometry.get("enqueue_ok") is not True
        or geometry.get("skip_first_n_tokens") != 0 or geometry.get("group_skips") != [0]
        or geometry.get("skipped_groups") != [] or geometry.get("has_unfull_chunk") is not False
        or geometry.get("unfull_copied_keys") != []
        or geometry.get("basis") != "ordinary_lmcache_driven_retrieve"
        or not isinstance(copied, list) or not copied
    ):
        return False
    count = len(copied)
    return (
        (stop - begin) // chunk == count
        and geometry.get("copied_object_bytes") == [object_bytes] * count
        and geometry.get("total_bytes") == end.get("total_bytes") == count * object_bytes
        and geometry.get("num_tokens") == end.get("num_tokens") == count * chunk
        and end.get("retrieved_count") == count
    )
