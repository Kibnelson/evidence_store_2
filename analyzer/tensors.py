"""Validate exact tensor row bytes from an explicitly aligned sample group."""

from collections import defaultdict
from hashlib import sha256
from pathlib import Path

from .reader import is_count

PHASES = ("p_target", "d_before", "d_after")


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
        "sample_ref": reference, "req": sample.get("req"), "row_bytes": row_bytes,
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
    equal = [index for index, (left, right) in enumerate(zip(target_rows, candidate_rows)) if left == right]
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
            "byte_equal_target_offsets": [target["span"][0] + index for index in equal],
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
