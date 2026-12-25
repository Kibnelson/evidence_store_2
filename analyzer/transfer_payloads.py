"""Verify a single-run capture of the full valid KV rows around NIXL reads."""

from collections import defaultdict
from hashlib import sha256
from mmap import ACCESS_READ, mmap
from pathlib import Path

from .analysis import reference
from .mp_evidence import QWEN_MODEL, QWEN_REVISION
from .reader import is_count

LAYERS = list(range(36))
ROW_BYTES = 8 * 128 * 2
BLOCK_TOKENS = 16
COMPONENTS = ("K", "V")
FILE_ORDER = "layer_component_block_row_head_dim"
PUBLISH = "prefill_native_publication"
RECEIVE = "decoder_after_native_receive"


def _same_writer_before(earlier, later):
    return (
        isinstance(earlier, dict) and isinstance(later, dict)
        and earlier["src"] == later["src"] and earlier["seq"] < later["seq"]
    )


def _one_group(groups):
    return groups[0] if isinstance(groups, list) and len(groups) == 1 else None


def _valid_rows(tokens, block):
    return min(BLOCK_TOKENS, tokens - block * BLOCK_TOKENS)


def _verify_slot_generations(slots, earlier, later, assignments):
    for slot in slots:
        history = assignments.get((earlier["src"], slot[0], slot[1]), ())
        assignment = max(
            (row for row in history if row["evidence"]["seq"] < later["seq"]),
            key=lambda row: row["evidence"]["seq"], default=None,
        )
        if assignment is None or assignment["slot"] != slot or assignment["evidence"]["seq"] >= earlier["seq"]:
            raise ValueError("payload slot generation lacks a current native assignment throughout handoff")


def _payload_path(raw, sample_ref):
    if not isinstance(sample_ref, str):
        raise ValueError("missing payload file")
    name = Path(sample_ref)
    root = raw / "payloads"
    if name.is_absolute() or len(name.parts) != 2 or name.parts[0] != "payloads":
        raise ValueError("payload must be a file under raw/payloads")
    path = raw / name
    if root.is_symlink() or root.resolve() != root or path.is_symlink() or not path.is_file():
        raise ValueError("payload must be a regular file under raw/payloads")
    return path


def _payload_inventory(raw, rows, budget):
    """Count one file per raw receipt even when several reads share a publication."""
    files = {}
    errors = []
    for row in rows:
        if row["event"] != "tensor_payload" or row.get("state") != "present":
            continue
        try:
            path = _payload_path(raw, row.get("sample_ref"))
            stat = path.stat()
        except (OSError, ValueError) as error:
            errors.append(f"Payload receipt {row['src']}:{row['seq']} is invalid ({error}).")
            continue
        file_id = stat.st_dev, stat.st_ino
        if file_id in files:
            errors.append(f"Distinct tensor payload receipts reference the same file ({path.name}).")
            continue
        files[file_id] = stat.st_size
    total = sum(files.values())
    if total > budget:
        errors.append(f"Captured payload files total {total:,} bytes, exceeding the {budget:,}-byte budget.")
    return {"unique_files": len(files), "observed_bytes": total, "max_bytes": budget}, errors


def _payload_file(raw, sample, blocks, source_blocks, ordinals, tokens, budget):
    valid_rows = [_valid_rows(tokens, ordinal) for ordinal in ordinals]
    expected_bytes = len(LAYERS) * len(COMPONENTS) * ROW_BYTES * sum(valid_rows)
    slots = sample.get("slots")
    if (
        sample.get("state") != "present" or sample.get("layers") != LAYERS
        or sample.get("format") != "BF16" or sample.get("row_bytes") != ROW_BYTES
        or sample.get("rank") != 0 or sample.get("block_tokens") != BLOCK_TOKENS
        or sample.get("heads") != 8 or sample.get("head_dim") != 128 or sample.get("byte_order") != "little"
        or sample.get("write_complete") is not True or sample.get("generation_verified") is not True
        or sample.get("file_order") != FILE_ORDER or sample.get("publication_tokens") != tokens
        or sample.get("block_ids") != blocks or sample.get("source_block_ids") != source_blocks
        or sample.get("source_block_ordinals") != ordinals or sample.get("valid_rows_by_block") != valid_rows
        or sample.get("padding_rows_by_block") != [BLOCK_TOKENS - rows for rows in valid_rows]
        or not all(rows > 0 for rows in valid_rows)
        or not isinstance(slots, list) or len(slots) != len(blocks)
        or any(
            not isinstance(slot, list) or len(slot) != 3 or not isinstance(slot[0], str)
            or not slot[0] or slot[1] != block or not is_count(slot[2]) or slot[2] == 0
            for block, slot in zip(blocks, slots)
        )
        or not 0 < expected_bytes <= budget or sample.get("payload_bytes") != expected_bytes
    ):
        raise ValueError(sample.get("reason") or "inconsistent payload geometry or slot generation")
    path = _payload_path(raw, sample.get("sample_ref"))
    if path.stat().st_size != expected_bytes:
        raise ValueError("payload file size disagrees with valid KV rows")
    return path, valid_rows


def _row_offsets(valid_rows):
    offsets = [0]
    for rows in valid_rows:
        offsets.append(offsets[-1] + rows)
    return offsets


def _compare_payloads(source, destination, published_rows, received_rows, ordinals):
    """Join ordered blocks across binary payloads and compare exact valid K/V bytes."""
    p_offsets = _row_offsets(published_rows)
    d_offsets = _row_offsets(received_rows)
    verified = 0
    mismatches = []
    fingerprints = [sha256() for _ in range(d_offsets[-1])]
    for layer in LAYERS:
        for index, component in enumerate(COMPONENTS):
            plane = layer * len(COMPONENTS) + index
            p_plane = plane * p_offsets[-1] * ROW_BYTES
            d_plane = plane * d_offsets[-1] * ROW_BYTES
            for block, ordinal in enumerate(ordinals):
                p_start = p_plane + p_offsets[ordinal] * ROW_BYTES
                d_start = d_plane + d_offsets[block] * ROW_BYTES
                size = received_rows[block] * ROW_BYTES
                p_chunk = source[p_start:p_start + size]
                d_chunk = destination[d_start:d_start + size]
                if p_chunk == d_chunk:
                    verified += received_rows[block]
                else:
                    mismatch_rows = [
                        row for row in range(received_rows[block])
                        if p_chunk[row * ROW_BYTES:(row + 1) * ROW_BYTES]
                        != d_chunk[row * ROW_BYTES:(row + 1) * ROW_BYTES]
                    ]
                    verified += received_rows[block] - len(mismatch_rows)
                    mismatches.append({
                        "layer": layer, "component": component, "published_block_ordinal": ordinal,
                        "rows": [ordinal * BLOCK_TOKENS + row for row in mismatch_rows],
                    })
                for row, offset in enumerate(range(0, size, ROW_BYTES)):
                    fingerprints[d_offsets[block] + row].update(d_chunk[offset:offset + ROW_BYTES])
    return verified, mismatches, [digest.hexdigest() for digest in fingerprints]


def _operation_payload(raw, transfer, timeline, p_sample, d_sample, budget, writers, assignments):
    op, remote = transfer["op"], transfer["remote"]
    handoff = timeline["nixl_handoff"]
    published = _one_group(handoff.get("published_block_groups"))
    source = _one_group(transfer.get("remote_blocks"))
    received = _one_group(transfer.get("local_blocks"))
    tokens = handoff.get("published_tokens")
    if (
        not published or not source or not received or not is_count(tokens) or tokens == 0
        or len(source) != len(received) or len(published) != (tokens + BLOCK_TOKENS - 1) // BLOCK_TOKENS
        or len(set(published)) != len(published)
    ):
        raise ValueError("missing single-group native block geometry")
    positions = {block: ordinal for ordinal, block in enumerate(published)}
    if not all(block in positions for block in source):
        raise ValueError("NIXL source block is outside the publication")
    ordinals = [positions[block] for block in source]
    if (
        p_sample.get("operation") is not None or p_sample.get("req") != timeline["prefill_req"]
        or d_sample.get("operation") != op or d_sample.get("req") != timeline["decode_req"]
        or p_sample.get("remote") != remote or d_sample.get("remote") != remote
        or not writers.get(p_sample["src"], {}).get("complete")
        or not writers.get(d_sample["src"], {}).get("complete")
        or not _same_writer_before(p_sample, transfer["published"])
        or not _same_writer_before(transfer["submitted"], transfer["completed"])
        or not _same_writer_before(transfer["completed"], d_sample)
        or not _same_writer_before(d_sample, handoff["prompt_accounting"]["scheduler_ready"])
    ):
        raise ValueError("payload phases do not bracket the native handoff")
    pub_path, pub_rows = _payload_file(
        raw, p_sample, published, published, list(range(len(published))), tokens, budget,
    )
    recv_path, recv_rows = _payload_file(raw, d_sample, received, source, ordinals, tokens, budget)
    _verify_slot_generations(p_sample["slots"], p_sample, transfer["published"], assignments)
    _verify_slot_generations(d_sample["slots"], transfer["submitted"], d_sample, assignments)
    expected_transport = len(received) * BLOCK_TOKENS * ROW_BYTES * len(LAYERS) * len(COMPONENTS)
    if pub_path == recv_path or transfer["bytes"] != expected_transport:
        raise ValueError("native transfer did not account for distinct payload files and their bytes")
    with pub_path.open("rb") as p, recv_path.open("rb") as d:
        with mmap(p.fileno(), 0, access=ACCESS_READ) as p_bytes, mmap(d.fileno(), 0, access=ACCESS_READ) as d_bytes:
            equal, mismatches, fingerprints = _compare_payloads(p_bytes, d_bytes, pub_rows, recv_rows, ordinals)
    offsets = [
        ordinal * BLOCK_TOKENS + row for ordinal, rows in zip(ordinals, recv_rows) for row in range(rows)
    ]
    return {
        "operation": op, "remote": remote, "decoder_actor": transfer["decoder_actor"],
        "decode_request": timeline["decode_req"], "prefill_request": timeline["prefill_req"],
        "prefill_payload": {**reference(p_sample), "file": p_sample["sample_ref"]},
        "decoder_payload": {**reference(d_sample), "file": d_sample["sample_ref"]},
        "decoder_submission": transfer["submitted"],
        "transport_bytes": transfer["bytes"], "valid_payload_bytes": d_sample["payload_bytes"],
        "tested_rows_per_component_per_layer": len(offsets), "equal_component_layer_rows": equal,
        "mismatches": mismatches,
        "received_rows": [
            {"offset": offset, "row_sha256": digest, "slot": slot}
            for offset, digest, slot in zip(
                offsets, fingerprints, (slot for slot, rows in zip(d_sample["slots"], recv_rows) for _ in range(rows)),
            )
        ],
    }


def _slot_changes(metrics, operations):
    changes = defaultdict(list)

    def record(evidence, slot, offsets, kind):
        if isinstance(slot, list) and len(slot) == 3:
            changes[evidence["src"], slot[0], slot[1]].append((evidence["seq"], offsets, kind))

    for row in metrics.get("placement_records", ()):
        if row["event"] == "assign":
            record(row["evidence"], row.get("slot"), [0, BLOCK_TOKENS], "slot_reassigned")
    for row in metrics.get("device_kv_records", ()):
        if row.get("phase") != "enqueued":
            continue
        if row["event"] == "kv_write":
            for placement in row["placements"]:
                for bounds in placement["row_ranges"]:
                    record(row, placement["slot"], bounds, "model_write")
        if row["event"] == "kv_mutation":
            for slot in row["slots"]:
                record(row, slot, row["row_range"], row["kind"])
    for operation in operations:
        slots = {tuple(row["slot"]) for row in operation["received_rows"]}
        for slot in slots:
            record(operation["decoder_payload"], list(slot), [0, BLOCK_TOKENS], "nixl_receive")
    return changes


def _record_earlier_matches(metrics, operations):
    changes = _slot_changes(metrics, operations)
    earlier = defaultdict(list)
    ordered = sorted(
        operations, key=lambda row: (row["decoder_payload"]["src"], row["decoder_payload"]["seq"]),
    )
    for operation in ordered:
        actor = operation["decoder_actor"]
        payload = operation["decoder_payload"]
        decoder = actor["role"], actor["worker"], payload["src"]
        request = operation["decode_request"]
        if operation["mismatches"]:
            continue
        submission = operation["decoder_submission"]
        observed = {}
        for row in operation["received_rows"]:
            key = (decoder, row["row_sha256"])
            # A verified receipt follows native completion on its decoder writer.
            candidate = next((
                prior for prior in reversed(earlier[key])
                if prior["request"] != request and _same_writer_before(prior["evidence"], submission)
            ), None)
            if candidate is not None:
                evidence = candidate["evidence"]
                scope = (evidence["src"], *candidate["slot"][:2])
                offset = candidate["offset"] % BLOCK_TOKENS
                intervening = [
                    {"seq": seq, "kind": kind}
                    for seq, bounds, kind in changes[scope]
                    if evidence["seq"] < seq < submission["seq"]
                    and bounds[0] <= offset < bounds[1]
                ]
                row["earlier_fingerprint_match"] = {
                    **candidate, "observed_invalidations": intervening,
                    "residency": "earlier_value_invalidated" if intervening else "unverified",
                }
            observed[key] = {
                "request": request, "offset": row["offset"], "slot": row["slot"],
                "evidence": payload,
            }
        for key, candidate in observed.items():
            earlier[key].append(candidate)


def check_payload_capture(raw, manifest, rows, coverage, metrics, timelines):
    """Verify both endpoint payloads for each reconciled NIXL completion."""
    errors, results = [], []
    budget = manifest.get("nixl_payload_max_bytes")
    if (
        manifest.get("case") != "mtrag" or manifest.get("nixl_payload_capture") is not True
        or manifest.get("decoders") != 3
        or manifest.get("tensor_parallel_size") != 1 or manifest.get("gpu_block_tokens") != BLOCK_TOKENS
        or manifest.get("model") != QWEN_MODEL or manifest.get("model_revision") != QWEN_REVISION
        or manifest.get("kv_format") != "BF16" or not is_count(budget) or budget == 0
    ):
        return {"operations": []}, ["Full payload validation requires an enabled pinned MT-RAG capture."]

    inventory, inventory_errors = _payload_inventory(raw, rows, budget)
    if inventory_errors:
        return {
            "operations": [], "capture_errors": inventory_errors, "payload_inventory": inventory,
            "measured_avoidable_bytes": None,
            "residency_status": "requires_complete_device_write_and_invalidation_history",
        }, inventory_errors

    published, received = defaultdict(list), defaultdict(list)
    for row in rows:
        if row["event"] == "tensor_payload":
            key = row.get("remote") if row.get("capture_stage") == PUBLISH else row.get("operation")
            if isinstance(key, str):
                if row.get("capture_stage") == PUBLISH:
                    published[key].append(row)
                elif row.get("capture_stage") == RECEIVE:
                    received[key].append(row)
    assignments = defaultdict(list)
    for record in metrics.get("placement_records", ()):
        slot = record.get("slot")
        if (record["event"] == "assign" and isinstance(slot, list) and len(slot) == 3
                and isinstance(slot[0], str) and is_count(slot[1])):
            assignments[record["evidence"]["src"], slot[0], slot[1]].append(record)
    by_operation = {op: row for row in timelines for op in row["operations"]}
    completed = {row["op"] for row in metrics["nixl"]["transfers"] if row["delivery"] == "completed"}
    if received.keys() - completed:
        errors.append("There are decoder payloads without a successful native transfer.")
    if not completed:
        errors.append("The capture has no completed NIXL transfers to verify.")

    for transfer in metrics["nixl"]["transfers"]:
        op = transfer["op"]
        if op not in completed or op not in by_operation or not is_count(transfer["bytes"]):
            errors.append(f"NIXL operation {op} lacks a reconciled byte completion.")
            continue
        p_samples, d_samples = published[transfer["remote"]], received[op]
        if len(p_samples) != 1 or len(d_samples) != 1:
            errors.append(f"NIXL operation {op} needs exactly one P payload and one D payload.")
            continue
        try:
            result = _operation_payload(
                raw, transfer, by_operation[op], p_samples[0], d_samples[0], budget, coverage["writers"], assignments,
            )
        except (OSError, ValueError, KeyError, TypeError) as error:
            errors.append(f"NIXL operation {op} payload could not be verified ({error}).")
            continue
        if result["mismatches"]:
            errors.append(f"NIXL operation {op} delivered K/V rows that differ from P.")
        results.append(result)
    _record_earlier_matches(metrics, results)
    return {
        "operations": results,
        "capture_errors": errors,
        "payload_inventory": inventory,
        "measured_avoidable_bytes": None,
        "residency_status": "requires_complete_device_write_and_invalidation_history",
    }, errors
