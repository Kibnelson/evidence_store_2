"""Validate exact tensor row bytes from an explicitly aligned sample group."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from .mp_evidence import QWEN_MODEL, QWEN_REVISION
from .reader import is_count

PHASES = ("p_target", "d_before", "d_after")
PROBE_STAGES = {
    "p_target": "prefill_native_publication",
    "d_before": "decoder_before_nixl_post",
    "d_after": "decoder_after_native_receive",
}
PROBE_SPANS = {"p_target": [264, 272], "d_before": [256, 264], "d_after": [264, 272]}
PROBE_BLOCK_TOKENS = 16
PROBE_ROW_BYTES = 8 * 128 * 2


def _row_data(raw, sample, writers):
    state = sample.get("state")
    writer_complete = writers.get(sample["src"], {}).get("complete")
    if state == "absent" and (not writer_complete or sample.get("absence_verified") is not True):
        return {"state": "unknown", "reason": "absence_not_verified"}, []
    if state in ("absent", "unsampled", "unknown"):
        return {"state": state, "reason": sample.get("reason")}, []
    span, slot = sample.get("span"), sample.get("slot")
    row_bytes, reference = sample.get("row_bytes"), sample.get("sample_ref")
    if (
        state != "present" or not writer_complete
        or sample.get("write_complete") is not True or sample.get("generation_verified") is not True
        or not isinstance(span, list) or len(span) != 2 or not all(map(is_count, span))
        or span[1] <= span[0] or not isinstance(slot, list) or len(slot) != 3
        or not isinstance(slot[0], str) or not slot[0] or not all(map(is_count, slot[1:]))
        or not is_count(row_bytes) or row_bytes == 0
        or not isinstance(sample.get("format"), str) or not sample["format"]
        or not isinstance(sample.get("req"), str) or not sample["req"]
        or not isinstance(reference, str)
    ):
        return {"state": "unknown", "reason": "sample_metadata_incomplete"}, []
    count = span[1] - span[0]
    directory = raw / "samples"
    try:
        base = directory.resolve(strict=True)
        target = (raw / reference).resolve(strict=True)
        if Path(reference).is_absolute() or base != directory or not target.is_relative_to(base):
            raise ValueError("sample file must be inside the raw samples directory")
        if target.stat().st_size != count * row_bytes:
            raise ValueError("sample size does not match the declared row span")
        with target.open("rb") as stream:
            payload = stream.read(count * row_bytes + 1)
        if len(payload) != count * row_bytes:
            raise ValueError("sample size changed while reading")
    except (OSError, ValueError, RuntimeError) as error:
        return {"state": "unknown", "reason": str(error)}, []
    rows = [payload[offset:offset + row_bytes] for offset in range(0, len(payload), row_bytes)]
    return {
        "state": "present", "format": sample["format"], "span": span, "slot": slot,
        "sample_ref": target.relative_to(raw).as_posix(), "req": sample["req"], "row_bytes": row_bytes,
        "evidence": {field: sample.get(field) for field in ("src", "seq", "ns")},
        "remote": sample.get("remote"), "operation": sample.get("operation"),
        "capture_stage": sample.get("capture_stage"),
        "row_sha256": [sha256(row).hexdigest() for row in rows],
    }, rows


def _compare(target, candidate, target_rows, candidate_rows, inputs, *, same_position):
    if target["state"] != "present" or candidate["state"] != "present":
        return {"state": "unknown", "reason": "required_sample_missing"}
    if (
        target["format"] != candidate["format"] or target["row_bytes"] != candidate["row_bytes"]
        or len(target_rows) != len(candidate_rows) or same_position and target["span"] != candidate["span"]
    ):
        return {"state": "unknown", "reason": "incompatible_rows"}
    equal, different = [], []
    for offset, (left, right) in enumerate(zip(target_rows, candidate_rows), start=target["span"][0]):
        if left == right:
            equal.append(offset)
        else:
            different.append(offset)
    token_rows_equal = preceding_context_equal = None
    left_inputs = inputs.get(target["req"], ())
    right_inputs = inputs.get(candidate["req"], ())
    if len(left_inputs) == len(right_inputs) == 1:
        left, = left_inputs
        right, = right_inputs
        ls, le = target["span"]
        rs, re = candidate["span"]
        if le <= len(left) and re <= len(right):
            token_rows_equal = left[ls:le] == right[rs:re]
            preceding_context_equal = left[:ls] == right[:rs]
    return {"state": "compared", "tested_rows": len(target_rows), "byte_equal_rows": len(equal),
            "byte_equal_target_offsets": equal, "byte_different_target_offsets": different,
            "token_rows_equal": token_rows_equal, "preceding_context_equal": preceding_context_equal}


def validate_samples(raw, events, coverage):
    """Check saved same-run bytes. A sample group is an explicit producer-supplied alignment."""
    groups = defaultdict(lambda: defaultdict(list))
    rejected = []
    inputs = defaultdict(set)
    for row in events:
        request, tokens = row.get("req"), row.get("tokens")
        if (
            row["event"] == "input" and isinstance(request, str)
            and isinstance(tokens, list) and all(map(is_count, tokens))
            and coverage["writers"].get(row["src"], {}).get("complete")
        ):
            inputs[request].add(tuple(tokens))
    for sample in (row for row in events if row["event"] == "sample"):
        identity = sample.get("comparison_id")
        layer, rank = sample.get("layer"), sample.get("rank")
        component, phase = sample.get("component"), sample.get("phase")
        if (
            not isinstance(identity, str) or not identity or not is_count(layer)
            or not is_count(rank) or component not in ("K", "V") or phase not in PHASES
        ):
            rejected.append({"src": sample["src"], "seq": sample["seq"], "reason": "sample_identity_incomplete"})
            continue
        groups[identity, layer, rank, component][phase].append(sample)

    comparisons = []
    for (identity, layer, rank, component), group in sorted(groups.items()):
        data = {}
        for phase in PHASES:
            matches = group[phase]
            if len(matches) == 1:
                data[phase] = _row_data(raw, matches[0], coverage["writers"])
            else:
                data[phase] = ({"state": "unknown", "reason": "ambiguous_phase" if matches else "phase_missing"}, [])
        p_target, target_rows = data["p_target"]
        before, before_rows = data["d_before"]
        after, after_rows = data["d_after"]
        comparisons.append({
            "comparison_id": identity, "layer": layer, "rank": rank, "component": component,
            "samples": {phase: data[phase][0] for phase in PHASES},
            "before": _compare(p_target, before, target_rows, before_rows, inputs, same_position=False),
            "after": _compare(p_target, after, target_rows, after_rows, inputs, same_position=True),
        })
    return {"comparisons": comparisons, "rejected": rejected}


def _ordered_writer(*references):
    if not all(isinstance(row, dict) and is_count(row.get("seq")) for row in references):
        return False
    source = references[0].get("src")
    return (
        isinstance(source, str) and bool(source)
        and all(row.get("src") == source for row in references)
        and all(left["seq"] < right["seq"] for left, right in zip(references, references[1:]))
    )


def _probe_handoffs(metrics, timelines):
    """Return the two unique, precisely accounted synthetic handoffs and their native operations."""
    occurrences = metrics["content"]["recurrence"]
    if not metrics["content"].get("exact_synthetic_inputs") or len(occurrences) != 2 or len(timelines) != 2:
        return None
    by_operation = {row["op"]: row for row in metrics["nixl"]["transfers"]}
    handoffs = []
    for occurrence, state in zip(occurrences, ("full_transfer", "partial_transfer")):
        matches = [
            row for row in timelines
            if row["prefill_req"] == occurrence["req"] and row["prefill_actor"] == occurrence["prefill_actor"]
        ]
        if len(matches) != 1:
            return None
        (request,) = matches
        if (
            request["input_arrays_match"] is not True or request["nixl_handoff"]["state"] != state
            or request["nixl_handoff"]["prompt_accounting"] is None or len(request["operations"]) != 1
        ):
            return None
        transfer = by_operation.get(request["operations"][0])
        if not transfer or transfer["delivery"] != "completed":
            return None
        handoffs.append((request, transfer))
    return handoffs


def _probe_slots(seed_transfer, target_handoff, target_transfer):
    """Map the sampled token positions through the exact registered native block pairs."""
    try:
        seed_index = PROBE_SPANS["d_before"][0] // PROBE_BLOCK_TOKENS
        target_index = PROBE_SPANS["p_target"][0] // PROBE_BLOCK_TOKENS
        source = target_handoff["published_block_groups"][0][target_index]
        target_pair = target_transfer["remote_blocks"][0].index(source)
        return {
            "p_target": source,
            "d_before": seed_transfer["local_blocks"][0][seed_index],
            "d_after": target_transfer["local_blocks"][0][target_pair],
        }
    except (IndexError, KeyError, TypeError, ValueError):
        return None


def _current_generation(sample, placements, *, candidate=False):
    evidence, slot = sample["evidence"], sample["slot"]
    prior = [
        row for row in placements
        if _ordered_writer(row["evidence"], evidence)
        and (
            isinstance(row.get("slot"), list) and row["slot"][:2] == slot[:2]
            or row.get("pool") == slot[0]
        )
    ]
    assignments = [row for row in prior if row["event"] == "assign"]
    if not assignments:
        return False
    latest = max(assignments, key=lambda row: row["evidence"]["seq"])
    if latest["slot"] != slot:
        return False
    if not candidate:
        return True
    # A free block may still carry its indexed KV. Require the old request's
    # indexed range and rule out index eviction or reset before the copy.
    indexed = [
        row for row in prior if row["event"] == "scheduler_indexed_span"
        and row.get("req") == sample["req"] and row.get("group") == 0 and row["slot"] == slot
        and isinstance(row.get("span"), list) and len(row["span"]) == 2 and all(map(is_count, row["span"]))
        and row["span"][0] <= sample["span"][0] < sample["span"][1] <= row["span"][1]
        and _ordered_writer(latest["evidence"], row["evidence"])
    ]
    if not indexed:
        return False
    last_index = max(indexed, key=lambda row: row["evidence"]["seq"])
    return not any(
        _ordered_writer(last_index["evidence"], row["evidence"])
        and (row["event"] == "slot_index_reset" or row["event"] == "slot_index" and row.get("action") == "remove")
        for row in prior
    )


def _probe_sample_matches(sample, phase, request, remote, operation, slot, writer, placements):
    return (
        sample["state"] == "present" and sample.get("format") == "BF16"
        and sample.get("row_bytes") == PROBE_ROW_BYTES and sample.get("span") == PROBE_SPANS[phase]
        and sample.get("capture_stage") == PROBE_STAGES[phase]
        and sample.get("req") == request and sample.get("remote") == remote
        and sample.get("operation") == operation and sample["slot"][1] == slot
        and sample["evidence"]["src"] == writer
        and _current_generation(sample, placements, candidate=phase == "d_before")
    )


def check_synthetic_samples(manifest, tensors, metrics, timelines):
    """Check the explicit one-layer shifted warm replay against native handoff and placement receipts."""
    failures = []
    result = {
        "state": "unverified", "layer": 0, "rank": 0, "spans": PROBE_SPANS, "components": {},
        "failures": failures,
    }
    if (
        manifest.get("case") != "synthetic" or manifest.get("tensor_sampling") is not True
        or manifest.get("model") != QWEN_MODEL or manifest.get("model_revision") != QWEN_REVISION
        or manifest.get("kv_format") != "BF16" or manifest.get("tensor_parallel_size") != 1
        or manifest.get("decoders") != 1 or manifest.get("gpu_block_tokens") != PROBE_BLOCK_TOKENS
    ):
        failures.append("K/V sampling requires the declared synthetic 1P1D Qwen BF16 validation replay.")
        return result
    handoffs = _probe_handoffs(metrics, timelines)
    if handoffs is None:
        failures.append("K/V sampling requires the verified R1 and R2 native NIXL handoffs.")
        return result
    (seed, seed_transfer), (target, target_transfer) = handoffs
    target_handoff = target["nixl_handoff"]
    slots = _probe_slots(seed_transfer, target_handoff, target_transfer)
    if slots is None or seed["decoder_actor"] != target["decoder_actor"]:
        failures.append("K/V sampling requires the paired native blocks on one decoder.")
        return result

    remote = target["remote"]
    operation = target_transfer["op"]
    publication, submitted = target_handoff["publication"], target_transfer["submitted"]
    decoder_source = submitted["src"]
    requests = {"p_target": target["prefill_req"], "d_before": seed["decode_req"], "d_after": target["decode_req"]}
    sources = {"p_target": publication["src"], "d_before": decoder_source, "d_after": decoder_source}
    result.update(comparison_id=remote, requests=requests, operation=operation)
    by_component = {
        row["component"]: row for row in tensors["comparisons"]
        if row["comparison_id"] == remote and row["layer"] == 0 and row["rank"] == 0
    }
    sample_files = []
    for component in ("K", "V"):
        row = by_component.get(component)
        if row is None:
            failures.append(f"The layer 0 {component} sample group is missing.")
            continue
        samples = row["samples"]
        if not all(
            _probe_sample_matches(
                samples[phase], phase, requests[phase], remote, None if phase == "p_target" else operation,
                slots[phase], sources[phase], metrics["placement_records"],
            ) for phase in PHASES
        ):
            failures.append(f"The layer 0 {component} sample group lacks a present, generation-bound phase.")
            continue
        p, before, after = (samples[phase]["evidence"] for phase in PHASES)
        if not _ordered_writer(p, publication) or not _ordered_writer(
            seed_transfer["completed"], before, submitted, target_transfer["completed"], after,
            target_handoff["prompt_accounting"]["scheduler_ready"],
        ):
            failures.append(f"The layer 0 {component} sample group does not bracket the native handoff.")
            continue
        result["components"][component] = {"before": row["before"], "after": row["after"]}
        sample_files.extend(samples[phase]["sample_ref"] for phase in PHASES)
        if any(row[side].get("token_rows_equal") is not True for side in ("before", "after")):
            failures.append(f"The layer 0 {component} sample group lacks exact aligned input tokens.")
        elif row["after"].get("byte_equal_rows") != PROBE_SPANS["d_after"][1] - PROBE_SPANS["d_after"][0]:
            failures.append(f"The layer 0 {component} decoder result differs from the prefill target.")
    if len(sample_files) != len(set(sample_files)):
        failures.append("K/V validation phases share a raw sample file.")
    if not failures:
        result["state"] = "verified"
    return result
