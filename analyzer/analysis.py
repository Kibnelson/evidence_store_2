"""Join only links carried by trace records."""

from collections import defaultdict
import json

from .content import History
from .reader import is_count, role_name


def identifier(value):
    return isinstance(value, str) and bool(value)


def reference(row):
    return {"src": row["src"], "seq": row["seq"], "ns": row["ns"]}


def details(row):
    return {key: value for key, value in row.items() if key not in {"src", "seq", "ns"}}


def unique(rows):
    """Return evidence only when every producer agrees on the recorded fields."""
    choices = {json.dumps(details(row), sort_keys=True): row for row in rows}
    return next(iter(choices.values())) if len(choices) == 1 else None


def index(rows, field):
    result = defaultdict(list)
    for row in rows:
        value = row.get(field)
        if identifier(value):
            result[value].append(row)
    return result


def token_array(value):
    if isinstance(value, list) and value and all(is_count(token) for token in value):
        return tuple(value)
    return None


def request_tokens(events, coverage, minimum):
    refs = index(events["tokens"], "tokens_ref")
    inputs = defaultdict(list)
    recurrence = []
    histories = {}
    identities = set()
    for row in events["input"]:
        req = row.get("req")
        if not identifier(req):
            continue
        role = role_name(row.get("role") or coverage["writers"][row["src"]]["role"])
        if role not in {"prefill", "decode"}:
            continue
        tokens = token_array(row.get("tokens", row.get("token_ids")))
        tokens_ref = row.get("tokens_ref")
        if tokens is None and identifier(tokens_ref):
            source = unique(refs[tokens_ref])
            if source:
                tokens = token_array(source.get("tokens", source.get("token_ids")))
        inputs[role, req].append((row, tokens))
        if tokens is None or role != "prefill" or (row["src"], req) in identities:
            continue
        identities.add((row["src"], req))
        history = histories.setdefault(row["src"], History(minimum))
        content = history.compare(req, tokens)
        recurrence.append({
            "req": req, "input": reference(row), **content,
            "history_complete": coverage["writers"][row["src"]]["complete"],
        })
    return inputs, recurrence


def input_for(inputs, role, req):
    entries = inputs.get((role, req), ())
    if len(entries) != 1 or entries[0][1] is None:
        return None, None
    row, tokens = entries[0]
    return reference(row), tokens


def observed_route(assignments, lanes, req):
    routes = []
    for row in assignments[req]:
        leg = row.get("leg")
        if not identifier(leg):
            continue
        dispatch = unique(lanes[leg])
        if dispatch is None:
            continue
        call, attempt, role = (dispatch.get(k) for k in ("call", "attempt", "role"))
        if identifier(call) and role_name(role) in {"prefill", "decode"}:
            routes.append({"call": call, "attempt": attempt, "leg": leg, "role": role})
    return routes


def explicit_route(prefill, decode):
    if prefill and decode and len(prefill) == len(decode) == 1:
        p, d = prefill[0], decode[0]
        if (
            p["call"] == d["call"] and p["attempt"] is not None
            and p["attempt"] == d["attempt"]
            and role_name(p["role"]) == "prefill" and role_name(d["role"]) == "decode"
        ):
            return {"call": p["call"], "attempt": p["attempt"], "legs": [p["leg"], d["leg"]]}
    return None


def descriptor_receipt(row, records):
    if row is None:
        return None
    if type(row.get("local_descriptor_ids")) is not list or type(row.get("remote_descriptor_ids")) is not list:
        return None
    local, remote = row["local_descriptor_ids"], row["remote_descriptor_ids"]
    count = records.get("descriptor_count")
    if (
        not local or len(local) != len(remote) or not all(map(is_count, local))
        or not all(map(is_count, remote)) or (is_count(count) and count != len(local))
    ):
        return None
    return {
        "evidence": reference(row), "pairs": len(local),
        "local_descriptor_ids": local, "remote_descriptor_ids": remote,
        "local_memory": row.get("local_memory"), "remote_memory": row.get("remote_memory"),
    }


def block_groups(value):
    if not isinstance(value, list) or not value:
        return None
    if all(is_count(item) for item in value):
        return [set(value)]
    if all(isinstance(group, list) and all(map(is_count, group)) for group in value):
        return [set(group) for group in value]
    return None


def partial_transfer(submit, publication, descriptors):
    """Verify the transferred native block IDs are a strict subset of the publication."""
    if publication is None or descriptors is None:
        return None
    original = block_groups(publication.get("physical_blocks"))
    fetched = block_groups(submit.get("remote_blocks"))
    if (
        original is None or fetched is None or len(original) != len(fetched) or not any(fetched)
        or not all(selected <= offered for offered, selected in zip(original, fetched))
    ):
        return None
    return fetched != original


def valid_slot(value):
    return (
        isinstance(value, list) and len(value) == 3 and identifier(value[0])
        and is_count(value[1]) and is_count(value[2])
    )


def valid_span(value):
    return isinstance(value, list) and len(value) == 2 and all(map(is_count, value)) and value[0] < value[1]


def mapped_placement(maps, req, slot, span):
    if not identifier(req) or not valid_slot(slot) or not valid_span(span):
        return None
    mapping = unique([
        row for row in maps[req] if row.get("slot") == slot and valid_span(row.get("span"))
        and row["span"][0] <= span[0] and row["span"][1] >= span[1]
    ])
    return reference(mapping) if mapping else None


def request_lookups(sessions, lookups, req):
    observed = []
    for session in sessions[req]:
        sid = session.get("sid")
        if identifier(sid):
            observed.extend(
                {"lookup": reference(lookup), "session": reference(session), **details(lookup)}
                for lookup in lookups[sid]
            )
    return observed


def transfers_and_timelines(events, inputs):
    submissions = index(events["submit"], "op")
    completions = index(events["done"], "op")
    descriptors = index(events["descriptor"], "op")
    publications = index(events["publish"], "remote")
    dispatch = index(events["dispatch"], "leg")
    assignments = index(events["bind"], "req")
    readiness = index(events["ready"], "req")
    sessions = index(events["session"], "req")
    lookups = index(events["lookup"], "sid")
    maps = index(events["map"], "req")
    transfers = []
    timeline = {}
    issues = []
    for operation in sorted(submissions.keys() | completions.keys() | descriptors.keys()):
        submission = unique(submissions[operation])
        completion = unique(completions[operation])
        descriptor = unique(descriptors[operation])
        if submission is None:
            issues.append({
                "kind": "missing_or_conflicting_submission", "op": operation,
                "completion": reference(completion) if completion else None,
            })
            continue
        path = submission.get("path")
        req = submission.get("req")
        remote = submission.get("remote")
        publication = (
            unique(publications[remote])
            if isinstance(path, str) and path.lower() == "nixl" and identifier(remote)
            else None
        )
        prefill = publication.get("req") if publication else None
        desc = descriptor_receipt(descriptor, submission)
        ok = completion.get("ok") if completion else None
        if completion and (
            (completion.get("req") is not None and completion["req"] != req)
            or (completion["src"] == submission["src"] and completion["seq"] <= submission["seq"])
            or (type(ok) is not bool)
        ):
            issues.append({"kind": "invalid_completion", "op": operation})
            ok = None
        payload = completion.get("bytes") if completion else None
        basis = completion.get("basis") if completion else None
        span, origin, destination = (submission.get(key) for key in ("span", "from", "to"))
        row = {
            "op": operation, "path": path, "req": req, "remote": remote,
            "prefill_req": prefill, "submitted": reference(submission),
            "published": reference(publication) if publication else None,
            "completed": reference(completion) if completion and ok is not None else None,
            "delivery": {True: "completed", False: "failed", None: "unknown"}[ok],
            "reason": "missing_or_conflicting_completion" if ok is None else None,
            "bytes": payload if ok is True and basis == "telemetry" and is_count(payload) else None,
            "reported_basis": basis,
            "partial_native_blocks": partial_transfer(submission, publication, desc),
            "span": span, "from": origin, "to": destination,
            "prefill_mapping": mapped_placement(maps, prefill, origin, span),
            "decode_mapping": mapped_placement(maps, req, destination, span),
            "local_blocks": submission.get("local_blocks"),
            "remote_blocks": submission.get("remote_blocks"), "descriptors": desc,
        }
        transfers.append(row)
        if identifier(req):
            d_ref, d_tokens = input_for(inputs, "decode", req)
            p_ref, p_tokens = input_for(inputs, "prefill", prefill)
            p_routes = observed_route(assignments, dispatch, prefill)
            d_routes = observed_route(assignments, dispatch, req)
            route = explicit_route(p_routes, d_routes)
            key = req, prefill
            if key not in timeline:
                timeline[key] = {
                    "decode_req": req, "prefill_req": prefill,
                    "request_link": "nixl_remote_publication" if publication else None,
                    "route": route,
                    "prefill_input": p_ref, "decode_input": d_ref,
                    "prefill_prompt_tokens": len(p_tokens) if p_tokens else None,
                    "decode_prompt_tokens": len(d_tokens) if d_tokens else None,
                    "input_arrays_match": p_tokens == d_tokens if p_tokens and d_tokens else None,
                    "lmcache_lookup": {
                        "prefill": request_lookups(sessions, lookups, prefill),
                        "decode": request_lookups(sessions, lookups, req),
                    },
                    "ready": [{"evidence": reference(ready), "kind": ready.get("kind")}
                              for ready in readiness[req]],
                    "operations": [],
                }
            timeline[key]["operations"].append(operation)

    return transfers, list(timeline.values()), issues


def positive_count(value):
    return is_count(value) and value > 0


def confirmed_blend(events, timelines, complete_nixl):
    """Tie scatter and model application to P and its completed handoff."""
    sessions = index(events["session"], "sid")
    scatters = index(events["blend_scatter"], "sid")
    recomputes = index(events["blend_recompute"], "req")
    fully_paired = {row["prefill_req"] for row in timelines if row["input_arrays_match"] is True}
    delivered = {row["prefill_req"] for row in complete_nixl if row["descriptors"]}
    confirmed = []
    for applied in events["blend_applied"]:
        req, sid = applied.get("req"), applied.get("sid")
        if not identifier(req) or not identifier(sid) or not positive_count(applied.get("shifted_chunks")):
            continue
        session = unique(sessions[sid])
        scatter = unique(scatters[sid])
        recompute = unique(recomputes[req])
        if (
            req in fully_paired and req in delivered and session and session.get("req") == req
            and scatter and scatter.get("ok") is True and recompute
            and positive_count(recompute.get("matched_tokens"))
            and positive_count(recompute.get("selected_matched_tokens"))
            and recompute.get("matched_spans") == applied.get("matched_spans")
        ):
            confirmed.append({
                "prefill_req": req, "session_id": sid, "shifted_chunks": applied["shifted_chunks"],
                "matched_spans": applied["matched_spans"],
                "source_spans": applied.get("source_spans"),
                "session": reference(session), "scatter": reference(scatter),
                "applied": reference(applied), "recompute": reference(recompute),
            })
    return confirmed


def nixl_writers_complete(events, coverage):
    """Keep independently observed NIXL evidence usable after a cache-only drop."""
    writers = coverage["writers"]
    relevant = {
        source for source, writer in writers.items()
        if role_name(writer["role"]) in {"prefill", "decode"}
    }
    relevant.update(row["src"] for kind in ("submit", "done", "descriptor") for row in events[kind])
    if not relevant or any(not writers[source]["complete"] for source in relevant):
        return False
    if any(row["src"] in relevant for row in events["adapter_error"]):
        return False
    for issue in coverage["issues"]:
        source = issue.get("src")
        if source is None and issue["kind"] == "invalid_record":
            source = issue["file"].split("/")[1]
        if source is None or source in relevant:
            return False
    return True


def analyze(rows, coverage, minimum):
    events = defaultdict(list)
    for row in rows:
        events[row["event"]].append(row)
    inputs, recurrence = request_tokens(events, coverage, minimum)
    provider_losses = [
        {"evidence": reference(row), **details(row)} for row in events["provider_drop"]
        if positive_count(row.get("dropped"))
    ]
    adapter_errors = [
        {"evidence": reference(row), **details(row)} for row in events["adapter_error"]
    ]
    coverage["complete"] = coverage["complete"] and not provider_losses and not adapter_errors
    transfers, timelines, issues = transfers_and_timelines(events, inputs)
    issues.extend(
        {"kind": f"invalid_{kind}_identity", "evidence": reference(row)}
        for kind in ("submit", "done", "descriptor") for row in events[kind]
        if not identifier(row.get("op"))
    )
    issues.extend({"kind": "unsupported_nixl_path", "evidence": reference(row),
                   "reason": row.get("reason")} for row in events["nixl_unsupported"])
    nixl = [row for row in transfers if isinstance(row["path"], str) and row["path"].lower() == "nixl"]
    completed = [row for row in nixl if row["delivery"] == "completed"]
    blend = confirmed_blend(events, timelines, completed)
    known_bytes = [row["bytes"] for row in completed if row["bytes"] is not None]
    pair_count = sum(row["input_arrays_match"] is True for row in timelines)
    metrics = {
        "content": {"compared_prefill_inputs": len(recurrence), "minimum_tokens": minimum,
                    "recurrence": recurrence},
        "nixl": {
            "observed_submissions": len(nixl), "observed_completions": len(completed),
            "observed_failures": sum(row["delivery"] == "failed" for row in nixl),
            "unknown_completions": sum(row["delivery"] == "unknown" for row in nixl),
            "known_completed_payload_bytes": sum(known_bytes),
            "exact_completed_payload_bytes": (
                sum(known_bytes) if nixl and len(known_bytes) == len(nixl)
                and nixl_writers_complete(events, coverage) and not issues else None
            ),
            "transfers": nixl,
        },
        "paired_input_count": pair_count,
        "placement_records": [
            {"evidence": reference(row), **details(row)}
            for kind in ("map", "assign", "release") for row in events[kind]
        ],
        "storage_records": [
            {"evidence": reference(row), **details(row)}
            for kind in ("read", "store", "evict") for row in events[kind]
        ],
        "blend": {
            "scatter": [{"evidence": reference(row), **details(row)}
                        for row in events["blend_scatter"]],
            "recompute": [{"evidence": reference(row), **details(row)}
                          for row in events["blend_recompute"]],
            "confirmed_shifted_handoffs": blend,
        },
    }
    if len(recurrence) == 2:
        seed = (*range(1000, 1256), *range(2000, 2256), *range(3000, 3256))
        target = (*range(1000, 1256), *range(4000, 4008), *range(2000, 2256), *range(5000, 5248))
        actual = [input_for(inputs, "prefill", row["req"])[1] for row in recurrence]
        metrics["content"]["exact_synthetic_inputs"] = actual == [seed, target]
    counts = {kind: len(events[kind]) for kind in sorted(events)}
    coverage.update({
        "event_counts": counts, "link_issues": issues, "provider_losses": provider_losses,
        "adapter_errors": adapter_errors,
        "adapter_status": [
            {"evidence": reference(row), **details(row)} for row in events["adapter_status"]
        ],
        "fields": {
            "router_dispatch": "observed" if any(row["route"] for row in timelines) else "unobserved",
            "slot_generations": "observed" if events["assign"] else "unobserved",
            "same_run_tensor_samples": "observed" if events["sample"] else "unobserved",
            "exact_nixl_byte_total": "observed" if metrics["nixl"]["exact_completed_payload_bytes"] is not None else "unknown",
            "per_request_nixl": "observed" if pair_count else "unobserved",
            "gpu_residency_and_capacity": "unsupported",
            "patch_reconstruction": "unsupported",
        },
    })
    return metrics, timelines


def acceptance_errors(manifest, coverage, metrics, timelines, requirements):
    errors = []
    if not requirements:
        return errors
    if not coverage["complete"]:
        errors.append("At least one trace writer has incomplete, invalid, or conflicting records.")
    missing_roles = [role for role, status in coverage["roles"].items() if status != "observed"]
    if missing_roles:
        errors.append(f"Missing expected trace roles: {', '.join(missing_roles)}.")
    if coverage["link_issues"]:
        errors.append("A captured transfer operation could not be joined without ambiguity.")
    pairs = {row["prefill_req"]: row for row in timelines if row["input_arrays_match"] is True}
    observed = metrics["content"]["recurrence"]
    expected = manifest.get("expected_request_count")
    if not positive_count(expected):
        expected = {"synthetic": 2, "mtrag": 5}.get(manifest.get("case"))
    if expected and (len(observed) != expected or len(pairs) != expected):
        errors.append(f"Expected {expected} prefill inputs with paired, identical decode inputs.")
    if not observed or any(row["req"] not in pairs for row in observed):
        errors.append("Some prefill token arrays lack a matching decoder array linked by NIXL publication.")
    nixl = metrics["nixl"]
    if not nixl["observed_completions"] or nixl["unknown_completions"] or nixl["observed_failures"]:
        errors.append("Expected successful NIXL completions and no failed or unknown operations.")
    paired_transfers = {
        (row["prefill_req"], row["req"]) for row in nixl["transfers"]
        if row["descriptors"] and row["delivery"] == "completed"
    }
    if any((req, row["decode_req"]) not in paired_transfers for req, row in pairs.items()):
        errors.append("Some paired requests lack a completed NIXL transfer with descriptor evidence.")
    if "partial-nixl" in requirements:
        candidate = observed[1] if len(observed) == 2 else None
        if not candidate or (
            not metrics["content"].get("exact_synthetic_inputs")
            or candidate["longest_earlier_prefix"] != 256
            or candidate["shifted_suffix_tokens"] != 256
            or not any(
                span["source_span"] == [256, 512] and span["target_span"] == [264, 520]
                for span in candidate["spans"]
            )
            or not any(
                row["prefill_req"] == candidate["req"] and row["delivery"] == "completed"
                and row["partial_native_blocks"] is True
                for row in nixl["transfers"]
            )
        ):
            errors.append("The synthetic R2 shifted span and completed partial NIXL read were not verified.")
    if "blend" in requirements:
        confirmed = metrics["blend"]["confirmed_shifted_handoffs"]
        if manifest.get("case") == "synthetic":
            # The cold R1 cannot substitute for the planned shifted restore on R2.
            confirmed = [
                row for row in confirmed if len(observed) == 2
                and row["prefill_req"] == observed[1]["req"]
                and isinstance(row["source_spans"], list)
                and ([256, 512], [264, 520]) in zip(row["source_spans"], row["matched_spans"])
            ]
        if not confirmed:
            errors.append("The expected request lacks a linked shifted scatter, model recomputation, and completed NIXL handoff.")
    return errors
