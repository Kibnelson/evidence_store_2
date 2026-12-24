"""Join only links carried by trace records."""

from collections import defaultdict
import json

from schema.storage import native_storage_records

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
        value = [value]
    if all(isinstance(group, list) and all(map(is_count, group)) for group in value):
        if all(len(group) == len(set(group)) for group in value):
            return value
    return None


def publication_for(publications, record):
    remote = record.get("remote")
    if not identifier(remote):
        return None
    claims = {
        key: value for key, value in {
            "engine_id": record.get("remote_engine_id"),
            "registration_generation": record.get("remote_registration_generation"),
        }.items() if value is not None
    }
    return unique([
        row for row in publications[remote]
        if all(row.get(key) == value for key, value in claims.items())
    ])


def native_local_prefix(rows, writers, prompt_tokens):
    observed = unique([
        row for row in rows
        if role_name(writers[row["src"]]["role"]) == "decode"
        and row.get("source") == "scheduler_native_prefix"
        and row.get("phase") == "before_connector_lookup"
        and row.get("unit") == "tokens" and row.get("prompt_tokens") == prompt_tokens
        and is_count(row.get("local_tokens")) and is_count(prompt_tokens)
        and row["local_tokens"] <= prompt_tokens
        and is_count(row.get("block_size")) and row["block_size"] > 0
        and row.get("connector_local_tokens")
        == row["local_tokens"] // row["block_size"] * row["block_size"]
    ])
    return {"evidence": reference(observed), **details(observed)} if observed else None


def completed_block_union(operations, offered):
    """Reconcile completed descriptor-backed operations in native block group order."""
    if not operations or offered is None or not any(offered):
        return None, "missing_operations_or_published_blocks"
    ranks = {(row["remote_rank"], row["local_rank"]) for row in operations}
    if len(ranks) != 1:
        return None, "multiple_or_unresolved_rank_pairs"
    supplied = [set() for _ in offered]
    source_descriptors = set()
    destination_descriptors = set()
    for row in operations:
        if row["delivery"] != "completed" or not row["descriptors"] or not row["published"]:
            return None, "operation_incomplete_or_unlinked"
        published = row["publication"]
        if any(
            value is not None and value != published[key]
            for key, value in (
                ("engine_id", row["remote_engine_id"]),
                ("registration_generation", row["remote_registration_generation"]),
            )
        ):
            return None, "operation_publication_mismatch"
        selected = block_groups(row["remote_blocks"])
        if selected is None or len(selected) != len(offered) or not any(selected):
            return None, "missing_or_invalid_transferred_blocks"
        for used, ids in (
            (source_descriptors, row["descriptors"]["remote_descriptor_ids"]),
            (destination_descriptors, row["descriptors"]["local_descriptor_ids"]),
        ):
            if len(ids) != len(set(ids)) or used.intersection(ids):
                return None, "duplicate_descriptor_ids"
            used.update(ids)
        for accumulated, group, expected in zip(supplied, selected, offered):
            if not set(group).issubset(expected):
                return None, "transferred_blocks_outside_publication"
            if accumulated.intersection(group):
                return None, "duplicate_transferred_blocks"
            accumulated.update(group)
    ordered = [[block for block in group if block in supplied[i]] for i, group in enumerate(offered)]
    return ordered, None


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


def join_prefetch_lookups(events):
    submissions = defaultdict(list)
    for row in events["prefetch_submission"]:
        controller, prefetch_id = row.get("controller"), row.get("prefetch_id")
        if identifier(controller) and is_count(prefetch_id):
            submissions[row["src"], controller, prefetch_id].append(row)
    linked = []
    for row in events["lookup"]:
        controller, prefetch_id = row.get("controller"), row.get("prefetch_id")
        submitted = (
            unique(submissions[row["src"], controller, prefetch_id])
            if identifier(controller) and is_count(prefetch_id) else None
        )
        # An L1-only result can be published inside submit_prefetch_task,
        # before that call returns the handle used to record the submission.
        outcomes = row.get("key_outcomes")
        if (
            row.get("phase") == "tier_result" and not identifier(row.get("sid"))
            and submitted and identifier(submitted.get("sid")) and isinstance(outcomes, list)
            and submitted.get("requested_keys") == len(outcomes)
        ):
            row = {**row, "sid": submitted["sid"], "prefetch_submission": reference(submitted)}
        linked.append(row)
    return linked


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


def verified_zero_payload(notifications, plans, publication, local, offered, nixl_complete):
    """A notification is only evidence of zero payload with a fully local receive plan."""
    if not nixl_complete or len(notifications) != 1 or publication is None or local is None or not offered:
        return False
    notification = notifications[0]
    plan = unique(plans)
    if (
        not plan or plan.get("kind") != "scheduled_receive"
        or type(plan.get("external_tokens")) is not int or plan["external_tokens"] != 0
    ):
        return False
    if (
        notification.get("ok") is not True or not is_count(notification.get("remote_rank"))
        or notification["remote_rank"] != 0
        or notification.get("no_payload_posted_for_read") is not True
    ):
        return False
    if any(plan.get(f"remote_{mesh}_size") != 1 for mesh in ("tp", "pp", "dcp")):
        return False
    for record in (notification, plan):
        for field in ("engine_id", "registration_generation"):
            value = record.get(f"remote_{field}")
            if value is not None and value != publication.get(field):
                return False
    covered = publication.get("computed_tokens")
    counts = plan.get("local_computed_block_counts")
    return (
        is_count(covered) and covered > 0 and plan.get("remote_num_tokens") == covered
        and local["local_tokens"] >= covered
        and isinstance(counts, list) and len(offered) == len(counts)
        and all(is_count(count) and count >= len(group) for count, group in zip(counts, offered))
    )


def request_handoff(handoff, publication, local, plans, nixl_complete, conflicting_remote,
                    submission_seen):
    operations = handoff["operations"]
    notifications = handoff["notifications"]
    offered = block_groups(publication.get("physical_blocks")) if publication else None
    reconciled = None
    state = "unknown"
    payload = None
    if conflicting_remote:
        reason = "multiple_remote_publications_for_decoder_request"
    elif operations:
        reconciled, reason = completed_block_union(operations, offered)
        if reconciled is not None:
            state = "full_transfer" if reconciled == offered else "partial_transfer"
            if all(row["bytes"] is not None for row in operations):
                payload = sum(row["bytes"] for row in operations)
    elif not submission_seen and verified_zero_payload(
        notifications, plans, publication, local, offered, nixl_complete,
    ):
        state, reason = "zero_payload", None
        payload = 0
    else:
        reason = "notification_does_not_prove_zero_payload" if notifications else "no_linked_nixl_receipt"
    return {
        "state": state,
        "reason": reason,
        "payload_bytes": payload,
        "published_block_groups": offered,
        "completed_remote_block_groups": reconciled,
        "partial_native_blocks": state == "partial_transfer" if reconciled is not None else None,
        "published_tokens": publication.get("computed_tokens") if publication else None,
        "publication": reference(publication) if publication else None,
        "receive_plans": [{"evidence": reference(row), **details(row)} for row in plans],
    }


def transfers_and_timelines(events, inputs, coverage, nixl_complete):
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
    local_prefixes = index(events["local_prefix"], "req")
    receive_plans = index(events["nixl_receive_plan"], "req")
    submitted_by_req = index(events["submit"], "req")
    transfers = []
    handoffs = defaultdict(lambda: {"operations": [], "notifications": [], "publications": []})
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
        nixl = isinstance(path, str) and path.lower() == "nixl"
        publication = publication_for(publications, submission) if nixl else None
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
            "publication": {
                "engine_id": publication.get("engine_id"),
                "registration_generation": publication.get("registration_generation"),
            } if publication else None,
            "remote_engine_id": submission.get("remote_engine_id"),
            "remote_registration_generation": submission.get("remote_registration_generation"),
            "remote_rank": submission.get("remote_rank") if is_count(submission.get("remote_rank")) else None,
            "local_rank": submission.get("local_rank") if is_count(submission.get("local_rank")) else None,
            "span": span, "from": origin, "to": destination,
            "prefill_mapping": mapped_placement(maps, prefill, origin, span),
            "decode_mapping": mapped_placement(maps, req, destination, span),
            "local_blocks": submission.get("local_blocks"),
            "remote_blocks": submission.get("remote_blocks"), "descriptors": desc,
        }
        transfers.append(row)
        if nixl and identifier(req):
            handoff = handoffs[req, remote if identifier(remote) else None]
            handoff["operations"].append(row)
            if publication:
                handoff["publications"].append(publication)

    for notification in events["nixl_notification"]:
        req, remote = notification.get("req"), notification.get("remote")
        if not identifier(req) or not identifier(remote):
            issues.append({"kind": "invalid_nixl_notification", "evidence": reference(notification)})
            continue
        handoff = handoffs[req, remote]
        handoff["notifications"].append(notification)
        publication = publication_for(publications, notification)
        if publication:
            handoff["publications"].append(publication)

    destinations = defaultdict(int)
    for req, _ in handoffs:
        destinations[req] += 1
    for role, req in inputs:
        if role == "decode" and req not in destinations:
            handoffs[req, None]

    timelines = []
    for (req, remote), handoff in handoffs.items():
        publication = unique(handoff["publications"])
        prefill = publication.get("req") if publication else None
        d_ref, d_tokens = input_for(inputs, "decode", req)
        p_ref, p_tokens = input_for(inputs, "prefill", prefill)
        d_len = len(d_tokens) if d_tokens else None
        local = native_local_prefix(local_prefixes[req], coverage["writers"], d_len)
        route = explicit_route(
            observed_route(assignments, dispatch, prefill),
            observed_route(assignments, dispatch, req),
        )
        plans = [
            row for row in receive_plans[req]
            if row.get("remote") == remote
            and role_name(coverage["writers"][row["src"]]["role"]) == "decode"
        ]
        transport = request_handoff(
            handoff, publication, local, plans, nixl_complete, destinations[req] > 1,
            bool(submitted_by_req[req]),
        )
        timelines.append({
            "decode_req": req, "prefill_req": prefill,
            "request_link": "nixl_remote_publication" if publication else None,
            "remote": remote, "route": route,
            "prefill_input": p_ref, "decode_input": d_ref,
            "prefill_prompt_tokens": len(p_tokens) if p_tokens else None,
            "decode_prompt_tokens": d_len,
            "input_arrays_match": p_tokens == d_tokens if p_tokens and d_tokens else None,
            "local_prefix": local, "nixl_handoff": transport,
            "lmcache_lookup": {
                "prefill": request_lookups(sessions, lookups, prefill),
                "decode": request_lookups(sessions, lookups, req),
            },
            "ready": [{"evidence": reference(ready), "kind": ready.get("kind")}
                      for ready in readiness[req]],
            "operations": [row["op"] for row in handoff["operations"]],
            "notifications": [{"evidence": reference(row), **details(row)}
                              for row in handoff["notifications"]],
        })

    return transfers, timelines, issues


def positive_count(value):
    return is_count(value) and value > 0


def confirmed_blend(events, timelines):
    """Tie scatter and model application to P and its completed handoff."""
    sessions = index(events["session"], "sid")
    scatters = index(events["blend_scatter"], "sid")
    recomputes = index(events["blend_recompute"], "req")
    delivered = {
        row["prefill_req"] for row in timelines if row["input_arrays_match"] is True
        and row["nixl_handoff"]["state"] in {"partial_transfer", "full_transfer"}
    }
    confirmed = []
    for applied in events["blend_applied"]:
        req, sid = applied.get("req"), applied.get("sid")
        if not identifier(req) or not identifier(sid) or not positive_count(applied.get("shifted_chunks")):
            continue
        session = unique(sessions[sid])
        scatter = unique(scatters[sid])
        recompute = unique(recomputes[req])
        if (
            req in delivered and session and session.get("req") == req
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
    relevant.update(row["src"] for kind in (
        "submit", "done", "descriptor", "nixl_notification", "nixl_receive_plan",
    ) for row in events[kind])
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


def mp_provider_coverage(events, coverage):
    provider = "lmcache.v1.mp_observability.event_bus"
    expected = sorted(
        role for role in coverage["roles"]
        if role == "mp" or role.startswith("lmcache")
    )
    writers = coverage["writers"]
    evidence = defaultdict(list)
    for row in events["adapter_status"]:
        if row.get("adapter") == provider and row.get("verdict") == "subscribed":
            evidence[writers[row["src"]]["role"]].append(reference(row))
    for row in events["native_event"]:
        if isinstance(row.get("native_type"), str) and row["native_type"].startswith(
            ("mp.", "cb.", "l1.", "l2.", "sm.")
        ):
            evidence[writers[row["src"]]["role"]].append(reference(row))
    return {
        role: {"status": "observed" if evidence[role] else "unobserved", "evidence": evidence[role]}
        for role in expected
    }


def analyze(rows, coverage, minimum):
    events = defaultdict(list)
    for row in rows:
        events[row["event"]].append(row)
    raw_counts = {kind: len(events[kind]) for kind in sorted(events)}
    derived_storage = list(native_storage_records(events["native_event"]))
    for row in derived_storage:
        events[row["event"]].append(row)
    events["lookup"] = join_prefetch_lookups(events)
    inputs, recurrence = request_tokens(events, coverage, minimum)
    provider_losses = [
        {"evidence": reference(row), **details(row)} for row in events["provider_drop"]
        if positive_count(row.get("dropped"))
    ]
    adapter_errors = [
        {"evidence": reference(row), **details(row)} for row in events["adapter_error"]
    ]
    coverage["complete"] = coverage["complete"] and not provider_losses and not adapter_errors
    nixl_capture_complete = nixl_writers_complete(events, coverage)
    transfers, timelines, issues = transfers_and_timelines(events, inputs, coverage, nixl_capture_complete)
    issues.extend(
        {"kind": f"invalid_{kind}_identity", "evidence": reference(row)}
        for kind in ("submit", "done", "descriptor") for row in events[kind]
        if not identifier(row.get("op"))
    )
    issues.extend({"kind": "unsupported_nixl_path", "evidence": reference(row),
                   "reason": row.get("reason")} for row in events["nixl_unsupported"])
    issues.extend({"kind": row["event"], "evidence": reference(row), "reason": row.get("reason")}
                  for row in events["nixl_observation_error"])
    scheduler_failures = [
        {"evidence": reference(row), **details(row)} for row in events["kv_wait_cleared"]
        if row.get("ok") is False
    ]
    nixl = [row for row in transfers if isinstance(row["path"], str) and row["path"].lower() == "nixl"]
    completed = [row for row in nixl if row["delivery"] == "completed"]
    blend = confirmed_blend(events, timelines)
    known_bytes = [row["bytes"] for row in completed if row["bytes"] is not None]
    unknown_notifications = any(
        row["notifications"] and not row["operations"] and row["nixl_handoff"]["state"] != "zero_payload"
        for row in timelines
    )
    pair_count = sum(row["input_arrays_match"] is True for row in timelines)
    metrics = {
        "content": {"compared_prefill_inputs": len(recurrence), "minimum_tokens": minimum,
                    "recurrence": recurrence},
        "nixl": {
            "observed_submissions": len(nixl), "observed_completions": len(completed),
            "observed_failures": sum(row["delivery"] == "failed" for row in nixl),
            "unknown_completions": sum(row["delivery"] == "unknown" for row in nixl),
            "observed_notifications": len(events["nixl_notification"]),
            "observed_notification_failures": sum(row.get("ok") is False for row in events["nixl_notification"]),
            "verified_zero_payload_requests": sum(row["nixl_handoff"]["state"] == "zero_payload" for row in timelines),
            "unreconciled_requests": sum(row["nixl_handoff"]["state"] == "unknown" for row in timelines),
            "scheduler_failures": scheduler_failures,
            "known_completed_payload_bytes": sum(known_bytes),
            "exact_completed_payload_bytes": (
                sum(known_bytes) if (nixl or events["nixl_notification"]) and len(known_bytes) == len(nixl)
                and nixl_capture_complete and not issues and not unknown_notifications else None
            ),
            "transfers": nixl,
            "requests": [
                {"decode_req": row["decode_req"], "prefill_req": row["prefill_req"],
                 "remote": row["remote"], "operations": row["operations"], **row["nixl_handoff"]}
                for row in timelines
            ],
        },
        "paired_input_count": pair_count,
        "placement_records": [
            {"evidence": reference(row), **details(row)}
            for kind in ("allocator_pool", "map", "assign", "release", "slot_ref", "slot_index",
                         "slot_index_reset", "scheduler_indexed_span") for row in events[kind]
        ],
        "storage_records": [
            {"evidence": reference(row), **details(row)}
            for kind in ("read", "store", "evict") for row in events[kind]
        ],
        "storage_access_records": [
            {"evidence": reference(row), **details(row)}
            for kind in ("access", "read_reservation", "read_release") for row in events[kind]
        ],
        "cache_lookup_records": [
            {"evidence": reference(row), **details(row)} for row in events["lookup"]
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
    coverage.update({
        "event_counts": raw_counts, "derived_native_storage_records": len(derived_storage),
        "link_issues": issues, "provider_losses": provider_losses,
        "adapter_errors": adapter_errors,
        "mp_providers": mp_provider_coverage(events, coverage),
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


def synthetic_partial(row):
    local = row["local_prefix"]
    handoff = row["nixl_handoff"]
    offered = handoff["published_block_groups"]
    supplied = handoff["completed_remote_block_groups"]
    return (
        local is not None and local["local_tokens"] == local["connector_local_tokens"] == 256
        and local["block_size"] == 16 and local.get("hit_diverged") is not True
        and handoff["state"] == "partial_transfer"
        and handoff["published_tokens"] == 768 and offered is not None
        and len(offered) == 1 and len(offered[0]) == 48
        and supplied == [offered[0][16:]]
    )


def acceptance_errors(manifest, coverage, metrics, timelines, requirements):
    errors = []
    if not requirements:
        return errors
    if not coverage["complete"]:
        errors.append("At least one trace writer has incomplete, invalid, or conflicting records.")
    missing_roles = [role for role, status in coverage["roles"].items() if status != "observed"]
    if missing_roles:
        errors.append(f"Missing expected trace roles: {', '.join(missing_roles)}.")
    inactive_mp = [role for role, data in coverage["mp_providers"].items() if data["status"] != "observed"]
    if inactive_mp:
        errors.append(f"No LMCache event-provider activity for: {', '.join(inactive_mp)}.")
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
    if (
        not (nixl["observed_completions"] or nixl["verified_zero_payload_requests"])
        or nixl["unknown_completions"] or nixl["observed_failures"]
        or nixl["observed_notification_failures"] or nixl["scheduler_failures"]
    ):
        errors.append("Expected successful NIXL handoffs and no failed or unknown operations.")
    if any(row["input_arrays_match"] is not True or row["nixl_handoff"]["state"] == "unknown" for row in timelines):
        errors.append("Some requests lack complete descriptor-backed NIXL or verified zero-payload evidence.")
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
            or candidate["req"] not in pairs
            or not synthetic_partial(pairs[candidate["req"]])
        ):
            errors.append("The synthetic R2 requires 16 proven local prefix blocks and a completed NIXL union covering exactly the remaining 32 blocks.")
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
