"""Join only links carried by trace records."""

from collections import Counter, defaultdict
import json
import math

from schema.storage import filesystem_operations, link_filesystem_reads, native_storage_records

from .content import History
from .reader import is_count, role_name


QWEN_KV_BLOCK_BYTES = 2_359_296
NIXL_GEOMETRY_FIELDS = (
    "geometry_basis", "local_kernel_block_tokens", "remote_kernel_block_tokens",
    "local_physical_blocks_per_logical", "remote_physical_blocks_per_logical",
    "block_ids_by_region", "block_size_ratio", "layout_has_mamba", "tp_ratio",
    "local_dcp_size", "remote_dcp_size", "local_region_ids", "remote_region_ids",
    "local_region_num_blocks", "remote_region_num_blocks", "region_groups", "block_id_space",
)


def identifier(value):
    return isinstance(value, str) and bool(value)


def writer_actor(row, writers, family=None):
    writer = writers[row["src"]]
    role, worker = writer["role"], writer["worker"]
    if not (identifier(role) and identifier(worker) and (family is None or role_name(role) == family)):
        return None
    if any(key in row and row[key] != writer[key] for key in ("role", "worker")):
        return None
    return role, worker


def actor_receipt(actor):
    return {"role": actor[0], "worker": actor[1]} if actor else None


def actor_key(actor):
    return (actor["role"], actor["worker"]) if actor else None


def attempt_key(actor, req):
    return actor_key(actor), req


def reference(row):
    return {"src": row["src"], "seq": row["seq"], "ns": row["ns"]}


def details(row):
    return {key: value for key, value in row.items() if key not in {"src", "seq", "ns"}}


def unique(rows):
    """Return evidence only when every producer agrees on the recorded fields."""
    choices = {json.dumps(details(row), sort_keys=True): row for row in rows}
    return next(iter(choices.values())) if len(choices) == 1 else None


def single_record(rows):
    return rows[0] if len(rows) == 1 else None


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
    invalid_inputs = []
    for row in events["input"]:
        req = row.get("req")
        actor = writer_actor(row, coverage["writers"])
        role = role_name(actor[0]) if actor else None
        if role not in {"prefill", "decode"}:
            writer_role = role_name(coverage["writers"][row["src"]]["role"])
            if writer_role in {"prefill", "decode"}:
                invalid_inputs.append({"kind": "invalid_engine_input_actor", "evidence": reference(row)})
            continue
        if not identifier(req):
            invalid_inputs.append({"kind": "invalid_engine_input_request", "evidence": reference(row)})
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
            "req": req, "prefill_actor": actor_receipt(actor), "input": reference(row), **content,
            "history_complete": coverage["writers"][row["src"]]["complete"],
        })
    return inputs, recurrence, invalid_inputs


def input_for(inputs, role, req, *, actor=None, writers=None):
    entries = inputs.get((role, req), ())
    if actor is not None:
        entries = [(row, tokens) for row, tokens in entries if writer_actor(row, writers, role) == actor]
    if len(entries) != 1 or entries[0][1] is None:
        return None, None
    row, tokens = entries[0]
    return reference(row), tokens


def observed_route(assignments, lanes, req, actor, writers):
    routes = []
    for row in assignments[req]:
        leg = row.get("leg")
        if actor is None or writer_actor(row, writers) != actor or not identifier(leg):
            continue
        dispatch = unique(lanes[leg])
        if dispatch is None:
            continue
        call, attempt, role = (dispatch.get(k) for k in ("call", "attempt", "role"))
        if identifier(call) and role == actor[0] and dispatch.get("worker", actor[1]) == actor[1]:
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
        "local_descriptor_bytes": row.get("local_descriptor_bytes"),
        "remote_descriptor_bytes": row.get("remote_descriptor_bytes"),
        "payload_bytes": row.get("payload_bytes"),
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


def publication_for(publications, record, writers):
    remote = record.get("remote")
    if not identifier(remote):
        return None
    claims = {
        key: value for key, value in {
            "engine_id": record.get("remote_engine_id"),
            "registration_generation": record.get("remote_registration_generation"),
        }.items() if value is not None
    }
    return single_record([
        row for row in publications[remote]
        if identifier(row.get("req")) and writer_actor(row, writers, "prefill") is not None
        and all(row.get(key) == value for key, value in claims.items())
    ])


def native_local_prefix(rows, writers, actor, prompt_tokens):
    observed = unique([
        row for row in rows
        if actor is not None and writer_actor(row, writers, "decode") == actor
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


def mapped_placement(maps, req, slot, span, actor, writers):
    if actor is None or not identifier(req) or not valid_slot(slot) or not valid_span(span):
        return None
    mapping = unique([
        row for row in maps[req] if row.get("slot") == slot and valid_span(row.get("span"))
        and writer_actor(row, writers) == actor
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


def request_lookups(sessions, lookups, req, actor, writers):
    observed = []
    for session in sessions[req]:
        sid = session.get("sid")
        if actor is not None and writer_actor(session, writers) == actor and identifier(sid):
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
    plan = single_record(plans)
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


def region_descriptors(blocks, regions, sizes):
    if (
        not blocks or not isinstance(regions, list) or not regions or not all(map(is_count, regions))
        or len(regions) != len(set(regions))
        or not isinstance(sizes, list) or not sizes or not all(map(positive_count, sizes))
        or max(regions) >= len(sizes) or any(max(blocks) >= sizes[region] for region in regions)
    ):
        return None
    return [sum(sizes[:region]) + block for region in regions for block in blocks]


def verify_operation_geometry(row, block_size, source, destination):
    geometry = row["geometry"]
    if (
        geometry["geometry_basis"] != "nixl_native_read_plan"
        or geometry["block_id_space"] != "worker_kernel"
        or geometry["block_ids_by_region"] is not False or geometry["layout_has_mamba"] is not False
        or row["remote_rank"] != 0 or row["local_rank"] != 0
        or any(geometry[field] != 1 for field in (
            "block_size_ratio", "tp_ratio", "local_dcp_size", "remote_dcp_size",
            "local_physical_blocks_per_logical", "remote_physical_blocks_per_logical",
        ))
        or any(geometry[field] != block_size
               for field in ("local_kernel_block_tokens", "remote_kernel_block_tokens"))
    ):
        return "unsupported_or_missing_native_descriptor_geometry"
    descriptors = row["descriptors"]
    local_regions = geometry["local_region_ids"]
    remote_regions = geometry["remote_region_ids"]
    local = region_descriptors(destination, local_regions, geometry["local_region_num_blocks"])
    remote = region_descriptors(source, remote_regions, geometry["remote_region_num_blocks"])
    if (
        local is None or remote is None or len(local_regions) != len(remote_regions)
        or geometry["region_groups"] != [0] * len(local_regions)
        or local != descriptors["local_descriptor_ids"] or remote != descriptors["remote_descriptor_ids"]
    ):
        return "descriptor_ids_do_not_reproduce_ordered_native_pairs"
    lengths = descriptors["local_descriptor_bytes"]
    if (
        not isinstance(lengths, list) or len(lengths) != len(local)
        or not all(map(positive_count, lengths)) or lengths != descriptors["remote_descriptor_bytes"]
        or descriptors["payload_bytes"] != sum(lengths)
        or any(len(set(lengths[offset:offset + len(source)])) != 1
               for offset in range(0, len(lengths), len(source)))
    ):
        return "descriptor_byte_geometry_missing_or_inconsistent"
    if row["bytes"] != descriptors["payload_bytes"]:
        return "completed_telemetry_disagrees_with_descriptors"
    # NIXL 1.5.2 makeXferReq can merge consecutive pairs within dense
    # prepared strides. A discontinuity or length change must start a new
    # descriptor. The trace does not carry the backend's stride boundaries.
    minimum = 1 + sum(
        local[i] != local[i - 1] + 1 or remote[i] != remote[i - 1] + 1 or lengths[i] != lengths[i - 1]
        for i in range(1, len(local))
    )
    descriptors["prepared_count_bounds"] = [minimum, len(local)]
    count = row["telemetry_descriptor_count"]
    if not is_count(count) or not minimum <= count <= len(local):
        return "completed_telemetry_descriptor_count_outside_merge_bounds"
    return None


def verify_prompt_accounting(handoff, publication, local, plans, ready, transport):
    """Reconcile the pinned singleton attention-group source, destination and prompt geometry."""
    plan = single_record(plans)
    offered = transport["published_block_groups"]
    supplied = transport["completed_remote_block_groups"]
    if local is None or plan is None or plan.get("kind") != "scheduled_receive" or publication is None:
        return None, "missing_unique_native_prefix_or_receive_plan"
    block_size, length = local["block_size"], local["prompt_tokens"]
    local_tokens = local["connector_local_tokens"]
    covered = publication.get("computed_tokens")
    external = plan.get("external_tokens")
    if (
        local.get("hit_diverged") is True or not is_count(covered) or covered not in {length, length - 1}
        or publication.get("block_id_space") != "scheduler_logical"
        or plan.get("block_id_space") != "scheduler_logical"
        or plan.get("remote_num_tokens") != covered or not is_count(external)
        or any(plan.get(f"remote_{mesh}_size") != 1 for mesh in ("tp", "pp", "dcp"))
        or not offered or len(offered) != 1 or len(offered[0]) != (covered + block_size - 1) // block_size
        or any(plan.get(f"remote_{field}") != publication.get(field)
               for field in ("engine_id", "registration_generation"))
    ):
        return None, "unsupported_or_inconsistent_prompt_geometry"
    if transport["state"] == "zero_payload":
        # The notify-only path is measured independently of scheduler-ready rollback.
        return {
            "local_prefix_tokens": local["local_tokens"], "received_prompt_tokens": 0,
            "published_tokens": covered, "transport_block_tokens": block_size,
            "transport_blocks": 0, "transport_padding_tokens": 0,
            "final_prompt_positions_to_compute": max(1, length - local["local_tokens"]),
            "unaccounted_prompt_tokens": 0,
        }, None
    if transport["state"] not in {"full_transfer", "partial_transfer"}:
        return None, "unreconciled_nixl_transfer"
    local_blocks = local_tokens // block_size
    source = offered[0][local_blocks:]
    destination = block_groups(plan.get("local_blocks"))
    if (
        plan.get("awaiting_kvs") is not True or local_tokens + external != covered
        or external <= 0 or plan.get("local_computed_block_counts") != [local_blocks]
        or not source or supplied != [source]
        or destination is None or len(destination) != 1 or len(destination[0]) != len(source)
    ):
        return None, "transferred_blocks_do_not_cover_the_scheduled_suffix"
    destination = destination[0]
    position = {block: index for index, block in enumerate(source)}
    for row in handoff["operations"]:
        remote_groups = block_groups(row["remote_blocks"])
        local_groups = block_groups(row["local_blocks"])
        if remote_groups is None or local_groups is None or len(remote_groups) != 1 or len(local_groups) != 1:
            return None, "invalid_native_source_or_destination_blocks"
        indices = [position[block] for block in remote_groups[0]]
        if indices != sorted(indices) or local_groups[0] != [destination[i] for i in indices]:
            return None, "ordered_source_to_destination_blocks_disagree_with_receive_plan"
        failure = verify_operation_geometry(row, block_size, remote_groups[0], local_groups[0])
        if failure:
            return None, failure
    ready = single_record([row for row in ready if row.get("kind") == "scheduler"])
    computed = min(covered, length - 1)
    rollback = covered - computed
    if (
        not ready or ready.get("computed_tokens_before_ready") != covered
        or ready.get("computed_tokens") != computed or ready.get("recomputed_tail_tokens") != rollback
        or ready.get("prompt_tokens") != length or ready.get("request_tokens") != length
        or (rollback and (
            ready.get("recompute_span") != [computed, covered]
            or ready.get("recompute_reason") != "last_token_recompute"
        ))
    ):
        return None, "missing_or_inconsistent_decoder_final_prompt_boundary"
    return {
        "local_prefix_tokens": local_tokens, "received_prompt_tokens": external,
        "published_tokens": covered, "transport_block_tokens": block_size,
        "transport_blocks": len(source), "transport_padding_tokens": len(source) * block_size - external,
        "final_prompt_positions_to_compute": length - computed,
        "unaccounted_prompt_tokens": 0,
        "receive_plan": reference(plan), "scheduler_ready": reference(ready),
    }, None


def request_handoff(handoff, publication, local, plans, nixl_complete, conflicting_remote,
                    submission_seen, ready):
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
    transport = {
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
    accounting, accounting_reason = verify_prompt_accounting(
        handoff, publication, local, plans, ready, transport,
    )
    return {
        **transport,
        "source_block_state": state,
        "state": state if accounting else "unknown",
        "partial_native_blocks": transport["partial_native_blocks"] if accounting else None,
        "observed_completed_payload_bytes": payload,
        "payload_bytes": payload if accounting else None,
        "prompt_accounting": accounting,
        "accounting_reason": accounting_reason,
    }


def transfers_and_timelines(events, inputs, coverage, nixl_complete):
    writers = coverage["writers"]
    submissions = index(events["submit"], "op")
    completions = index(events["done"], "op")
    descriptors = index(events["descriptor"], "op")
    publications = index(events["publish"], "remote")
    dispatch = index(events["dispatch"], "leg")
    assignments = index(events["bind"], "req")
    sessions = index(events["session"], "req")
    lookups = index(events["lookup"], "sid")
    maps = index(events["map"], "req")
    local_prefixes = defaultdict(list)
    readiness = defaultdict(list)
    submitted_requests = set()
    transfers = []
    handoffs = defaultdict(lambda: {"operations": [], "notifications": [], "publications": {}, "plans": []})
    issues = []
    for operation in sorted(submissions.keys() | completions.keys() | descriptors.keys()):
        submission = single_record(submissions[operation])
        completion = single_record(completions[operation])
        descriptor = single_record(descriptors[operation])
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
        actor = writer_actor(submission, writers, "decode") if nixl else None
        publication = publication_for(publications, submission, writers) if nixl else None
        prefill = publication.get("req") if publication else None
        if nixl:
            if actor is None or not identifier(req) or not identifier(remote):
                issues.append({
                    "kind": "invalid_nixl_submission_binding", "op": operation,
                    "evidence": reference(submission),
                })
            if len(descriptors[operation]) > 1 or (descriptor and (
                descriptor["src"] != submission["src"] or descriptor["seq"] <= submission["seq"]
                or writer_actor(descriptor, writers, "decode") != actor
                or (completion and completion["src"] == descriptor["src"]
                    and completion["seq"] <= descriptor["seq"])
            )):
                issues.append({
                    "kind": "invalid_nixl_descriptor_writer", "op": operation,
                    "evidence": [reference(row) for row in descriptors[operation]],
                })
                descriptor = None
        desc = descriptor_receipt(descriptor, submission)
        ok = completion.get("ok") if completion else None
        if len(completions[operation]) > 1 or (completion and (
            completion.get("req") != req or type(ok) is not bool
            or (nixl and (completion["src"] != submission["src"]
                          or writer_actor(completion, writers, "decode") != actor))
            or (completion["src"] == submission["src"] and completion["seq"] <= submission["seq"])
        )):
            issues.append({
                "kind": "invalid_completion", "op": operation,
                "evidence": [reference(row) for row in completions[operation]],
            })
            ok = None
        payload = completion.get("bytes") if completion else None
        basis = completion.get("basis") if completion else None
        span, origin, destination = (submission.get(key) for key in ("span", "from", "to"))
        row = {
            "op": operation, "path": path, "req": req, "remote": remote,
            "decoder_actor": actor_receipt(actor),
            "prefill_req": prefill, "submitted": reference(submission),
            "published": reference(publication) if publication else None,
            "completed": reference(completion) if completion and ok is not None else None,
            "delivery": {True: "completed", False: "failed", None: "unknown"}[ok],
            "reason": "missing_or_conflicting_completion" if ok is None else None,
            "bytes": payload if ok is True and basis == "telemetry" and is_count(payload) else None,
            "reported_basis": basis,
            "telemetry_descriptor_count": completion.get("descriptor_count") if completion else None,
            "geometry": {key: submission.get(key) for key in NIXL_GEOMETRY_FIELDS},
            "publication": {
                "engine_id": publication.get("engine_id"),
                "registration_generation": publication.get("registration_generation"),
            } if publication else None,
            "remote_engine_id": submission.get("remote_engine_id"),
            "remote_registration_generation": submission.get("remote_registration_generation"),
            "remote_rank": submission.get("remote_rank") if is_count(submission.get("remote_rank")) else None,
            "local_rank": submission.get("local_rank") if is_count(submission.get("local_rank")) else None,
            "span": span, "from": origin, "to": destination,
            "prefill_mapping": mapped_placement(
                maps, prefill, origin, span, writer_actor(publication, writers) if publication else None, writers,
            ),
            "decode_mapping": mapped_placement(maps, req, destination, span, actor, writers),
            "local_blocks": submission.get("local_blocks"),
            "remote_blocks": submission.get("remote_blocks"), "descriptors": desc,
        }
        transfers.append(row)
        if nixl and actor is not None and identifier(req):
            submitted_requests.add((actor, req))
            handoff = handoffs[actor, req, remote if identifier(remote) else None]
            handoff["operations"].append(row)
            if publication:
                handoff["publications"][publication["src"], publication["seq"]] = publication

    for kind, category in (("nixl_notification", "notifications"), ("nixl_receive_plan", "plans")):
        for row in events[kind]:
            actor = writer_actor(row, writers, "decode")
            req, remote = row.get("req"), row.get("remote")
            if actor is None or not identifier(req) or not identifier(remote):
                issues.append({"kind": f"invalid_{kind}_binding", "evidence": reference(row)})
                continue
            handoff = handoffs[actor, req, remote]
            handoff[category].append(row)
            publication = publication_for(publications, row, writers)
            if publication:
                handoff["publications"][publication["src"], publication["seq"]] = publication

    for kind, evidence in (("local_prefix", local_prefixes), ("ready", readiness)):
        for row in events[kind]:
            actor = writer_actor(row, writers, "decode")
            req = row.get("req")
            if role_name(writers[row["src"]]["role"]) == "prefill":
                continue
            if actor is None or not identifier(req):
                issues.append({"kind": f"invalid_decoder_{kind}_binding", "evidence": reference(row)})
                continue
            evidence[actor, req].append(row)

    destinations = Counter((actor, req) for actor, req, _ in handoffs)
    observed_decoders = {
        (writer_actor(row, writers, "decode"), req)
        for (role, req), records in inputs.items() if role == "decode" for row, _ in records
    } | set(local_prefixes) | set(readiness)
    for actor, req in sorted(observed_decoders - destinations.keys()):
        handoffs[actor, req, None]

    timelines = []
    for (actor, req, remote), handoff in handoffs.items():
        publication = single_record(list(handoff["publications"].values()))
        prefill = publication.get("req") if publication else None
        p_actor = writer_actor(publication, writers, "prefill") if publication else None
        d_ref, d_tokens = input_for(inputs, "decode", req, actor=actor, writers=writers)
        p_ref, p_tokens = input_for(inputs, "prefill", prefill, actor=p_actor, writers=writers)
        d_len = len(d_tokens) if d_tokens else None
        local = native_local_prefix(local_prefixes[actor, req], writers, actor, d_len)
        route = explicit_route(
            observed_route(assignments, dispatch, prefill, p_actor, writers),
            observed_route(assignments, dispatch, req, actor, writers),
        )
        ready = readiness[actor, req]
        transport = request_handoff(
            handoff, publication, local, handoff["plans"], nixl_complete, destinations[actor, req] > 1,
            (actor, req) in submitted_requests, ready,
        )
        timelines.append({
            "decode_req": req, "prefill_req": prefill,
            "decoder_actor": actor_receipt(actor), "prefill_actor": actor_receipt(p_actor),
            "request_link": (
                "nixl_remote_publication" if handoff["operations"] or handoff["notifications"]
                else "nixl_receive_plan_publication"
            ) if publication else None,
            "remote": remote, "route": route,
            "prefill_input": p_ref, "decode_input": d_ref,
            "prefill_prompt_tokens": len(p_tokens) if p_tokens else None,
            "decode_prompt_tokens": d_len,
            "input_arrays_match": p_tokens == d_tokens if p_tokens and d_tokens else None,
            "local_prefix": local, "nixl_handoff": transport,
            "lmcache_lookup": {
                "prefill": request_lookups(sessions, lookups, prefill, p_actor, writers),
                "decode": request_lookups(sessions, lookups, req, actor, writers),
            },
            "ready": [{"evidence": reference(row), **details(row)} for row in ready],
            "operations": [row["op"] for row in handoff["operations"]],
            "notifications": [{"evidence": reference(row), **details(row)}
                              for row in handoff["notifications"]],
        })

    return transfers, timelines, issues


def positive_count(value):
    return is_count(value) and value > 0


def recomputation_matches(recompute, prompt_tokens, configured_ratio):
    prefix = recompute.get("prefix_tokens")
    spans = recompute.get("matched_spans")
    layers = recompute.get("layers")
    ratio = recompute.get("ratio")
    if (
        not positive_count(prompt_tokens) or not is_count(prefix) or prefix >= prompt_tokens
        or not isinstance(spans, list) or not spans
        or not is_count(layers) or layers <= 2 or recompute.get("check_layer") != 1
        or type(ratio) not in (int, float) or not math.isfinite(ratio)
        or not 0 < ratio <= 1 or ratio != configured_ratio
        or not all(valid_span(span) and prefix <= span[0] < span[1] <= prompt_tokens for span in spans)
    ):
        return False
    candidates = {index for start, end in spans for index in range(start, min(end, prompt_tokens - 1))}
    count = len(candidates)
    selected = min(count, max(1, int(count * ratio)))
    return (
        count > 0 and recompute.get("matched_tokens") == count
        and recompute.get("selected_matched_tokens") == selected
        and recompute.get("later_layer_rows") == prompt_tokens - prefix - count + selected
    )


def confirmed_blend(events, timelines, configured_ratio):
    """Tie scatter and model application to P and its completed handoff."""
    sessions = index(events["session"], "sid")
    scatters = index(events["blend_scatter"], "sid")
    recomputes = index(events["blend_recompute"], "req")
    delivered = {
        row["prefill_req"]: row["prefill_prompt_tokens"] for row in timelines if row["input_arrays_match"] is True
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
            and recompute.get("matched_spans") == applied.get("matched_spans")
            and recomputation_matches(recompute, delivered[req], configured_ratio)
        ):
            confirmed.append({
                "prefill_req": req, "session_id": sid, "shifted_chunks": applied["shifted_chunks"],
                "matched_spans": applied["matched_spans"],
                "source_spans": applied.get("source_spans"),
                "ratio": recompute["ratio"],
                "matched_tokens": recompute["matched_tokens"],
                "selected_matched_tokens": recompute["selected_matched_tokens"],
                "later_layer_rows": recompute["later_layer_rows"],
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
    subscriptions = defaultdict(list)
    deliveries = defaultdict(list)
    for row in events["adapter_status"]:
        if row.get("adapter") == provider and row.get("verdict") == "subscribed":
            subscriptions[writers[row["src"]]["role"]].append(reference(row))
    for row in events["native_event"]:
        if (
            isinstance(row.get("native_type"), str)
            and row["native_type"].startswith(("mp.", "cb.", "l1.", "l2.", "sm."))
            and isinstance(row.get("payload"), dict)
        ):
            deliveries[writers[row["src"]]["role"]].append(reference(row))
    return {
        role: {
            "status": "observed" if deliveries[role] else "unobserved",
            "evidence": deliveries[role],
            "subscriptions": subscriptions[role],
        }
        for role in expected
    }


def expected_request_count(manifest):
    declared = manifest.get("expected_request_count")
    if positive_count(declared):
        return declared
    return {"synthetic": 2, "mtrag": 5}.get(manifest.get("case"))


def attempt_coverage(inputs, timelines, publications, writers, manifest):
    prefills = {
        (writer_actor(row, writers, "prefill"), req)
        for (role, req), records in inputs.items() if role == "prefill" for row, _ in records
    }
    decodes = {
        (writer_actor(row, writers, "decode"), req)
        for (role, req), records in inputs.items() if role == "decode" for row, _ in records
    }
    linked_prefills = defaultdict(list)
    linked_decodes = defaultdict(list)
    linked_publications = set()
    for row in timelines:
        if identifier(row["prefill_req"]):
            linked_prefills[actor_key(row["prefill_actor"]), row["prefill_req"]].append(row)
        if identifier(row["decode_req"]):
            linked_decodes[actor_key(row["decoder_actor"]), row["decode_req"]].append(row)
        publication = row["nixl_handoff"]["publication"]
        if publication:
            linked_publications.add((publication["src"], publication["seq"]))
    ambiguous_prefills = [(actor, req) for (actor, req), linked in linked_prefills.items() if len(linked) != 1]
    ambiguous_decodes = [(actor, req) for (actor, req), linked in linked_decodes.items() if len(linked) != 1]
    unpaired_prefills = sorted({req for _, req in prefills - linked_prefills.keys()})
    unpaired_decodes = sorted({req for _, req in decodes - linked_decodes.keys()})
    unmatched_publications = [
        reference(row) for row in publications if (row["src"], row["seq"]) not in linked_publications
    ]
    unknown_decodes = [
        {"request": req, "actor": actor_receipt(actor)}
        for actor, req in linked_decodes if (actor, req) not in decodes
    ]
    expected = expected_request_count(manifest)
    complete = (
        bool(timelines) and not (
            ambiguous_prefills or ambiguous_decodes or unpaired_prefills or unpaired_decodes
            or unmatched_publications or unknown_decodes
        )
        and len(timelines) == len(prefills) == len(decodes)
        and (expected is None or len(timelines) == expected)
        and all(row["input_arrays_match"] is True for row in timelines)
    )
    return {
        "complete": complete, "expected": expected,
        "ambiguous_prefill_requests": sorted({req for _, req in ambiguous_prefills}),
        "ambiguous_decode_requests": sorted({req for _, req in ambiguous_decodes}),
        "ambiguous_prefill_attempts": [
            {"actor": actor_receipt(actor), "request": req} for actor, req in ambiguous_prefills
        ],
        "ambiguous_decode_attempts": [
            {"actor": actor_receipt(actor), "request": req} for actor, req in ambiguous_decodes
        ],
        "unpaired_prefill_requests": unpaired_prefills, "unpaired_decode_requests": unpaired_decodes,
        "decoder_receipts_without_input": unknown_decodes,
        "publications_without_decoder_attempt": unmatched_publications,
    }


def unambiguous_attempts(timelines, attempt_status):
    ambiguous_prefills = {
        attempt_key(row["actor"], row["request"]) for row in attempt_status["ambiguous_prefill_attempts"]
    }
    ambiguous_decodes = {
        attempt_key(row["actor"], row["request"]) for row in attempt_status["ambiguous_decode_attempts"]
    }
    return [
        row for row in timelines
        if attempt_key(row["prefill_actor"], row["prefill_req"]) not in ambiguous_prefills
        and attempt_key(row["decoder_actor"], row["decode_req"]) not in ambiguous_decodes
    ]


def reconcile_operation_totals(completed, timelines, attempt_status):
    """Account every successful native operation exactly once in verified request totals."""
    by_operation = {row["op"]: row for row in completed}
    owners = Counter()
    mismatches = []
    request_totals = []
    for row in unambiguous_attempts(timelines, attempt_status):
        if row["input_arrays_match"] is not True or row["nixl_handoff"]["prompt_accounting"] is None:
            continue
        observed = []
        for operation in row["operations"]:
            receipt = by_operation.get(operation)
            if receipt and (
                receipt["req"], receipt["remote"], receipt["decoder_actor"], receipt["prefill_req"]
            ) == (row["decode_req"], row["remote"], row["decoder_actor"], row["prefill_req"]):
                owners[operation] += 1
                if is_count(receipt["bytes"]):
                    observed.append(receipt["bytes"])
        payload = row["nixl_handoff"]["payload_bytes"]
        if len(observed) != len(row["operations"]) or sum(observed) != payload:
            mismatches.append({
                "decoder_actor": row["decoder_actor"], "decode_req": row["decode_req"],
                "accounted_bytes": payload, "completed_operation_bytes": sum(observed),
            })
        else:
            request_totals.append(payload)
    unbound = sorted(by_operation.keys() - owners.keys())
    multiply_bound = sorted(op for op, count in owners.items() if count != 1)
    subtotal = sum(request_totals) if request_totals else None
    complete = (
        subtotal is not None and len(request_totals) == len(timelines)
        and not (unbound or multiply_bound or mismatches)
    )
    return {
        "complete": complete, "unbound_completed_operations": unbound,
        "multiply_bound_completed_operations": multiply_bound, "request_payload_mismatches": mismatches,
        "reconciled_request_payload_subtotal_bytes": subtotal,
    }


def apply_manifest_geometry(timelines, manifest):
    expected_block = manifest.get("gpu_block_tokens")
    is_qwen_bf16 = manifest.get("model") == "Qwen/Qwen3-4B-Instruct-2507" and manifest.get("kv_format") == "BF16"
    for row in timelines:
        handoff = row["nixl_handoff"]
        accounting = handoff["prompt_accounting"]
        if accounting is None:
            continue
        if (
            (expected_block is not None and accounting["transport_block_tokens"] != expected_block)
            or (is_qwen_bf16 and (
                accounting["transport_block_tokens"] != 16
                or handoff["payload_bytes"] != accounting["transport_blocks"] * QWEN_KV_BLOCK_BYTES
            ))
        ):
            handoff.update(state="unknown", partial_native_blocks=None, payload_bytes=None,
                           prompt_accounting=None, accounting_reason="capture_manifest_descriptor_geometry_mismatch")


def analyze(rows, coverage, minimum, *, manifest=None):
    manifest = manifest if manifest is not None else {}
    events = defaultdict(list)
    for row in rows:
        events[row["event"]].append(row)
    raw_counts = {kind: len(events[kind]) for kind in sorted(events)}
    derived_storage = list(native_storage_records(events["native_event"]))
    for row in derived_storage:
        events[row["event"]].append(row)
    events["lookup"] = join_prefetch_lookups(events)
    events["read"] = list(link_filesystem_reads(
        events["read"], events["l2_load_completed"], events["prefetch_submission"],
    ))
    inputs, recurrence, invalid_inputs = request_tokens(events, coverage, minimum)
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
    apply_manifest_geometry(timelines, manifest)
    attempt_status = attempt_coverage(inputs, timelines, events["publish"], coverage["writers"], manifest)
    issues.extend(invalid_inputs)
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
    operation_accounting = reconcile_operation_totals(completed, timelines, attempt_status)
    blend = confirmed_blend(
        events, unambiguous_attempts(timelines, attempt_status), manifest.get("blend_recompute_ratio", 0.15),
    )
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
                and nixl_capture_complete and not issues and not unknown_notifications
                and not scheduler_failures and attempt_status["complete"] and operation_accounting["complete"]
                and operation_accounting["reconciled_request_payload_subtotal_bytes"] == sum(known_bytes)
                else None
            ),
            "operation_accounting": operation_accounting,
            "transfers": nixl,
            "requests": [
                {"decode_req": row["decode_req"], "prefill_req": row["prefill_req"],
                 "decoder_actor": row["decoder_actor"], "prefill_actor": row["prefill_actor"],
                 "remote": row["remote"], "operations": row["operations"], **row["nixl_handoff"]}
                for row in timelines
            ],
        },
        "paired_input_count": pair_count,
        "attempt_coverage": attempt_status,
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
        "filesystem_operations": list(filesystem_operations(
            events["read"], events["filesystem_write"], events["filesystem_delete"],
        )),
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


def synthetic_transfer(row, local_hit):
    local = row["local_prefix"]
    handoff = row["nixl_handoff"]
    offered = handoff["published_block_groups"]
    supplied = handoff["completed_remote_block_groups"]
    accounting = handoff["prompt_accounting"]
    blocks = 48 - local_hit // 16
    return (
        local is not None and local["local_tokens"] == local["connector_local_tokens"] == local_hit
        and local["block_size"] == 16 and local.get("hit_diverged") is not True
        and handoff["state"] == ("partial_transfer" if local_hit else "full_transfer")
        and handoff["published_tokens"] == 768 and offered is not None
        and len(offered) == 1 and len(offered[0]) == 48
        and supplied == [offered[0][local_hit // 16:]]
        and handoff["payload_bytes"] == blocks * QWEN_KV_BLOCK_BYTES
        and accounting is not None and accounting["unaccounted_prompt_tokens"] == 0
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
    attempt_status = metrics["attempt_coverage"]
    if attempt_status["ambiguous_prefill_requests"] or attempt_status["ambiguous_decode_requests"]:
        errors.append("At least one engine request is linked to multiple possible P/D attempts.")
    if not attempt_status["complete"]:
        errors.append("The observed engine and receive-plan attempts do not have complete P/D bindings.")
    pairs = {
        attempt_key(row["prefill_actor"], row["prefill_req"]): row
        for row in unambiguous_attempts(timelines, attempt_status) if row["input_arrays_match"] is True
    }
    observed = metrics["content"]["recurrence"]
    expected = expected_request_count(manifest)
    if expected and (len(observed) != expected or len(pairs) != expected):
        errors.append(f"Expected {expected} prefill inputs with paired, identical decode inputs.")
    if not observed or any(attempt_key(row["prefill_actor"], row["req"]) not in pairs for row in observed):
        errors.append("Some prefill token arrays lack a matching decoder array linked by NIXL publication.")
    nixl = metrics["nixl"]
    if not nixl["operation_accounting"]["complete"]:
        errors.append("Completed NIXL operations do not have a one-to-one accounting in verified decoder attempts.")
    elif nixl["exact_completed_payload_bytes"] is None:
        errors.append("The reconciled decoder payload sum does not establish an exact capture total.")
    if (
        not (nixl["observed_completions"] or nixl["verified_zero_payload_requests"])
        or nixl["unknown_completions"] or nixl["observed_failures"]
        or nixl["observed_notification_failures"] or nixl["scheduler_failures"]
    ):
        errors.append("Expected successful NIXL handoffs and no failed or unknown operations.")
    if any(row["input_arrays_match"] is not True or row["nixl_handoff"]["state"] == "unknown" for row in timelines):
        errors.append("Some requests lack ordered source-to-destination, prompt, and payload accounting.")
    if "partial-nixl" in requirements:
        candidate = observed[1] if len(observed) == 2 else None
        seed_key = attempt_key(observed[0]["prefill_actor"], observed[0]["req"]) if observed else None
        candidate_key = attempt_key(candidate["prefill_actor"], candidate["req"]) if candidate else None
        if not candidate or (
            not metrics["content"].get("exact_synthetic_inputs")
            or candidate["longest_earlier_prefix"] != 256
            or candidate["shifted_suffix_tokens"] != 256
            or not any(
                span["source_span"] == [256, 512] and span["target_span"] == [264, 520]
                for span in candidate["spans"]
            )
            or candidate_key not in pairs
            or not synthetic_transfer(pairs[candidate_key], 256)
        ):
            errors.append("The synthetic R2 requires 16 local prefix blocks and exactly 32 ordered NIXL blocks totaling 72 MiB.")
        if seed_key not in pairs or not synthetic_transfer(pairs[seed_key], 0):
            errors.append("The synthetic R1 requires a cold decoder and all 48 ordered NIXL blocks totaling 108 MiB.")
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
