#!/usr/bin/env python3
"""Verify a mixed KV-pool batch and render shared-clock and per-turn V3 reports."""

import argparse
from collections import Counter, defaultdict
import hashlib
import itertools
import json
from pathlib import Path
from statistics import median

from lifecycle_receipts import Trace
from lifecycle_routing_timelines import (
    MODES, POLICIES, TOPOLOGIES, WORKERS, eviction_slots, identities, open_arm,
    pool_releases, read_jsonl, render_arm,
)


REQUEST_CLASSES = ("long", "long", "short", "long", "short", "long")
PROMPT_TOKENS = {"long": 1032, "short": 152}
P_RELEASE_EVENT = "vllm_kv_release_applied"
ADMISSION_EVENT = "vllm_kv_admission_decision"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def ms(stamp, origin):
    return (stamp - origin) / 1_000_000


def engine_name(worker):
    return "P" if worker == "p0" else worker.upper()


def measured_rows(trace, event, summary):
    return sorted((row for row in trace.by_event[event]
                   if summary["measurement_start_ns"] <= row["ts_ns"] < summary["measurement_end_ns"]),
                  key=lambda row: row["ts_ns"])


def load_campaign(batch):
    path = batch / "campaign.json"
    plan = read_json(path)
    if plan["schema_version"] != 1 or not isinstance(plan["repeats"], int) or plan["repeats"] < 1:
        raise ValueError(f"Invalid mixed campaign at {path}")
    dimensions = (("counts", range(1, 7)), ("routings", POLICIES.values()),
                  ("modes", MODES), ("topologies", TOPOLOGIES))
    for name, allowed in dimensions:
        values = plan[name]
        if not values or len(set(values)) != len(values) or set(values) - set(allowed):
            raise ValueError(f"Invalid {name} in {path}")
    return plan


def load_arm(path, plan, offered, routing, mode, topology):
    summary = read_json(path / "summary.json")
    fixture = read_json(path / "fixture.json")
    requests = read_jsonl(path / "requests.jsonl")
    keys = {row["request_key"]: row["prompt_sha256"] for row in requests}
    cases = fixture["conversations"]
    if (summary["status"] != "passed" or summary["fixture_sha256"] != plan["fixture_sha256"]
            or summary["workload"] != "kv-pool-mixed-chat-v1"
            or summary["submission_gap_ms"] != plan["submission_gap_ms"]
            or (summary["decode_routing"], summary["mode"], summary["topology"]) != (routing, mode, topology)
            or summary["conversations"] != offered or summary["pool_requests"] != 2
            or any(summary["gpu_pool"][worker]["configured_slots"] != 131 for worker in WORKERS)
            or summary["gpu_pool"]["p0"]["usable_slots"] != 130
            or (fixture["schema_version"], fixture["block_size"], fixture["chunk_size"]) != (2, 16, 256)
            or tuple(case["request_class"] for case in cases) != REQUEST_CLASSES[:offered]
            or len(requests) != summary["requests_completed"] or len(keys) != 3 * offered
            or len(requests) != len(keys)
            or summary["measurement_start_ns"] >= summary["measurement_end_ns"]):
        raise ValueError(f"Unexpected mixed-arm receipt at {path}")
    prompts = {}
    for index, case in enumerate(cases, 1):
        turns = case["layouts"]["chat"]
        if [row["turn"] for row in turns] != [1, 2, 3]:
            raise ValueError(f"Expected three ordered turns at {path}")
        for turn in turns:
            ids = turn["token_ids"]
            digest = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
            if digest != turn["prompt_sha256"]:
                raise ValueError(f"Frozen prompt digest mismatch at {path}")
            prompts[turn["request_key"]] = (index, case["request_class"], turn)
    for row in requests:
        index, kind, turn = prompts[row["request_key"]]
        tokens = PROMPT_TOKENS[kind]
        if (row["request_class"] != kind or row["submission_index"] != index
                or row["prompt_tokens"] != tokens or len(turn["token_ids"]) != tokens
                or row["turn"] != turn["turn"] or row["prompt_sha256"] != turn["prompt_sha256"]
                or row["cold_prompt_slots"] != (tokens + 15) // 16 or row["full_lmcache_objects"] != tokens // 256
                or row["decode_worker"] not in WORKERS[1:]
                or (routing == "fixed_d0" and row["decode_worker"] != "d0")
                or len(row["output_token_ids"]) != fixture["decode_output_tokens"]
                or not summary["measurement_start_ns"] <= row["p_submit_ns"] <= row["p_dispatch_ns"]
                <= row["decode_dispatch_ns"] <= row["decode_response_ns"] < summary["measurement_end_ns"]):
            raise ValueError(f"Unexpected mixed request {row['request_key']} at {path}")
    return path, summary, requests, keys


def request_index(requests):
    return {row[field]: row for row in requests for field in ("p_request_id", "d_request_id")}


def slot_identity(worker, slot):
    return worker, slot["pool_id"], slot["block_id"], slot["generation"]


def slot_receipts(trace, summary, by_id):
    """Join old and new physical slot generations to scheduler receipts."""
    allocated = measured_rows(trace, "vllm_gpu_block_allocated", summary)
    physical = {slot_identity(row["worker"], row): row for row in allocated}
    owners = {}
    arrivals = {row["request_id"]: row["ts_ns"]
                for row in measured_rows(trace, "vllm_request_arrived", summary)}
    for row in measured_rows(trace, "vllm_kv_slots_allocated", summary):
        native_id, worker = row["request_id"], row["worker"]
        req = by_id.get(native_id)
        if req is None:
            continue
        groups = row["new_blocks"]
        if row["async_load"]:
            local = row["local_tokens"] // 16
            groups = [group[local:] for group in row["blocks"]]
        eligible = identities(groups)
        for logical_group, group in enumerate(row["blocks"]):
            for logical, slot in enumerate(group):
                if slot is None or slot_identity(worker, slot)[1:] not in eligible:
                    continue
                key = slot_identity(worker, slot)
                event = physical.get(key)
                if event is None or not arrivals[native_id] <= event["ts_ns"] <= row["ts_ns"]:
                    continue
                owner = {"request": req["request_key"], "native_request_id": native_id,
                         "logical_group": logical_group, "logical_block": logical}
                if key in owners and owners[key] != owner:
                    owners[key] = None
                else:
                    owners[key] = owner

    result = []
    for event in ("vllm_gpu_block_allocated", "vllm_gpu_block_released", "vllm_gpu_block_evicted"):
        for row in measured_rows(trace, event, summary):
            key = slot_identity(row["worker"], row)
            record = {**row, "allocated_to": owners.get(key)}
            if event == "vllm_gpu_block_evicted":
                successor = (*key[:-1], key[-1] + 1)
                reused = physical.get(successor)
                if reused is not None and row["ts_ns"] <= reused["ts_ns"]:
                    record.update(reused_ts_ns=reused["ts_ns"], new_generation=successor[-1],
                                  reassigned_to=owners.get(successor))
            result.append(record)
    for row in measured_rows(trace, P_RELEASE_EVENT, summary):
        req = by_id.get(row["request_id"])
        receipt = {field: value for field, value in row.items() if field != "blocks"}
        receipt["release_pool_id"] = row["pool_id"]
        for block in row["blocks"]:
            key = slot_identity(row["worker"], block)
            result.append({**receipt, **block, "allocated_to": owners.get(key),
                           "released_by": req["request_key"] if req else None})
    return sorted(result, key=lambda row: row["ts_ns"])


def wait_summary(values):
    return {"n": len(values), "median_ms": median(values) if values else None,
            "max_ms": max(values) if values else None}


def analyze_arm(arm, collect_trace=True):
    path, summary, requests, _ = arm
    trace = Trace(path / "traces", summary["mode"])
    trace.refresh()
    by_id = request_index(requests)
    start = summary["measurement_start_ns"]
    origin = min(row.get("p_submit_ns", row["p_dispatch_ns"]) for row in requests)
    slots = slot_receipts(trace, summary, by_id) if collect_trace else []
    timeline, details, observations = [], [], defaultdict(list)
    threshold_sequences = {}

    def log(stamp, worker, key, action, reusable="—", description=""):
        if collect_trace:
            timeline.append((stamp, engine_name(worker), key, action, reusable, description))

    states = measured_rows(trace, "vllm_gpu_pool_state", summary)
    pool_by_worker = {worker: [row for row in states if row["worker"] == worker] for worker in WORKERS}
    releases = measured_rows(trace, P_RELEASE_EVENT, summary)
    by_request_release = defaultdict(list)
    release_requests = {(row["worker"], row["pid"], row["request_id"], row["release_id"]): row["ts_ns"]
                        for row in measured_rows(trace, "vllm_request_blocks_release", summary)
                        if "release_id" in row}
    for row in releases:
        req = by_id.get(row["request_id"])
        if not req:
            continue
        before, after = row["reusable_before"], row["reusable_after"]
        by_request_release[row["request_id"]].append(row)
        release_key = row["worker"], row["pid"], row["request_id"], row["release_id"]
        if release_key not in release_requests or release_requests[release_key] > row["ts_ns"]:
            raise ValueError(f"Missing matching release start for {row['request_id']} release {row['release_id']}")
        elapsed = ms(row["ts_ns"], release_requests[release_key])
        zero_ref = [slot for slot in row["blocks"] if slot["ref_count"] == 0]
        cached = sum(slot["prefix_resident"] for slot in zero_ref)
        log(row["ts_ns"], row["worker"], req["request_key"], "Release applied", f"{before} → {after}",
            f"Release {row['release_id']} applied to {len(row['blocks'])} slots after {elapsed:.3f} ms. "
            f"Zero references on {len(zero_ref)} slots, {cached} of those still cached.")

    if not releases:
        for worker in WORKERS:
            for stamp, _, key, description in pool_releases(trace, pool_by_worker[worker], requests, worker):
                log(stamp, worker, key, "Pool release checkpoint", description=description)

    grants = defaultdict(list)
    considered = defaultdict(list)
    decisions = measured_rows(trace, ADMISSION_EVENT, summary)
    for row in decisions:
        considered[row["request_id"]].append(row)
        if row["granted"]:
            grants[row["request_id"]].append(row)
    deny_by_request = defaultdict(list)
    for row in measured_rows(trace, "vllm_gpu_slots_unavailable", summary):
        deny_by_request[row["request_id"]].append(row)
    alloc_by_request = defaultdict(list)
    for row in measured_rows(trace, "vllm_kv_slots_allocated", summary):
        alloc_by_request[row["request_id"]].append(row)
    arrivals = {row["request_id"]: row["ts_ns"]
                for row in measured_rows(trace, "vllm_request_arrived", summary)}
    client = {(row["event"], row["request_id"]): row for row in read_jsonl(path / "client-events.jsonl")}
    for req in sorted(requests, key=lambda row: row.get("p_submit_ns", row["p_dispatch_ns"])):
        key, decoder = req["request_key"], req["decode_worker"]
        kind = req.get("request_class", "long")
        p_id, d_id = req["p_request_id"], req["d_request_id"]
        submit = req.get("p_submit_ns", req["p_dispatch_ns"])
        p_reply = client["p_response", p_id]["ts_ns"]
        item = {"request": key, "class": kind, "decoder": decoder,
                "submit_ms": ms(submit, origin), "end_to_end_ms": ms(req["decode_response_ns"], submit)}
        log(submit, "p0", key, "Submitted", description=f"{kind}, {req['prompt_tokens']} prompt tokens.")
        if req["p_dispatch_ns"] > submit:
            log(req["p_dispatch_ns"], "p0", key, "Prefill dispatch")
        log(p_reply, "p0", key, "Prefill response")
        log(req["decode_dispatch_ns"], decoder, key, "Decode dispatch")
        for trans in req["transfers"]:
            log(trans["kv_ready_ns"], decoder, key, "NIXL KV ready",
                description=f"{len(trans['blocks'])} blocks and {trans['gpu_prefix_tokens']} local prefix tokens.")
        log(req["decode_response_ns"], decoder, key, "Decode complete")
        for worker, native in (("p0", p_id), (decoder, d_id)):
            log(arrivals[native], worker, key, "Scheduler arrival")
            denials = deny_by_request[native]
            allocs = alloc_by_request[native]
            if not allocs:
                raise ValueError(f"Missing slot assignment for {native}")
            first = allocs[0]["ts_ns"]
            first_wait = denials[0]["ts_ns"] if denials else None
            latest = None
            denial_decisions = [decision for decision in considered[native] if not decision["granted"]]
            for row in denials:
                state = tuple(row[field] for field in ("required_slots", "reusable_slots", "reserved_slots", "reason"))
                decision = next((entry for entry in denial_decisions
                                 if entry["decision_started_ns"] <= row["ts_ns"] <= entry["ts_ns"]), None)
                queue = "" if decision is None else queue_description(decision, by_id)
                if decision and decision.get("stops_waiting_scan"):
                    queue += " Waiting scan stopped at this decision."
                queue_order = tuple(decision["queue_request_ids"]) if decision else ()
                signature = state, queue_order
                if signature != latest:
                    needed, reusable, reserved, reason = state
                    log(row["ts_ns"], worker, key, "Denied", str(reusable),
                        f"Needs {needed}, reserved {reserved}, reason `{reason}`.{queue}")
                    latest = signature
            previous_assignment = arrivals[native] - 1
            for row in allocs:
                count = len(identities(row["new_blocks"]))
                matched = [receipt for receipt in grants[native]
                           if previous_assignment < receipt["ts_ns"] <= row["ts_ns"]]
                grant = matched[0] if len(matched) == 1 else None
                previous_assignment = row["ts_ns"]
                pool = "—" if grant is None else f"{grant['reusable_before']} → {grant['reusable_after']}"
                queue = "" if grant is None else queue_description(grant, by_id)
                log(row["ts_ns"], worker, key, "Assigned", pool,
                    f"{count} new slots, {len(identities(row['blocks']))} assigned in total.{queue}")
            side = "p" if worker == "p0" else "d"
            admission = next((row["ts_ns"] for row in allocs if first_wait is None or row["ts_ns"] >= first_wait),
                             None)
            item[f"{side}_queue_ms"] = ms(first, arrivals[native])
            item[f"{side}_denied_attempts"] = len(denials)
            item[f"{side}_slot_wait_ms"] = ms(admission, first_wait) if first_wait is not None and admission else None
            if side == "p":
                item["p_response_to_release_ms"] = (
                    ms(by_request_release[native][0]["ts_ns"], p_reply) if by_request_release[native] else None)
        details.append(item)

    p_denials = [row for rows in deny_by_request.values() for row in rows if row["worker"] == "p0"]
    for row in p_denials:
        req = by_id.get(row["request_id"])
        if req is None or row["reserved_slots"] != 0:
            continue
        counts = row["required_slots"], row["reusable_slots"]
        if req.get("request_class") == "short" and counts == (10, 0):
            observations["short_need_10_at_0"].append(req["request_key"])
        if req.get("request_class", "long") == "long" and counts == (65, 55):
            key, native = req["request_key"], row["request_id"]
            observations["long_need_65_at_55"].append(key)
            decision = next((entry for entry in considered[native] if not entry["granted"]
                             and entry["decision_started_ns"] <= row["ts_ns"] <= entry["ts_ns"]), None)
            if decision and decision.get("stops_waiting_scan"):
                queued = decision["queue_request_ids"]
                if queued and queued[0] == native:
                    observations["short_behind_long_waiting_scan_stop"].extend(
                        f"{by_id[following]['request_key']} behind {key}" for following in queued[1:]
                        if following in by_id and by_id[following].get("request_class") == "short")
            after = next((grant for grant in grants[native] if grant["ts_ns"] > row["ts_ns"]), None)
            if not after:
                continue
            candidates = [release for release in releases if release["worker"] == "p0"
                          and row["ts_ns"] < release["ts_ns"] <= after["decision_started_ns"]
                          and release["reusable_after"] > release["reusable_before"]]
            if not candidates:
                continue
            last = candidates[-1]
            source = by_id.get(last["request_id"])
            threshold_sequences[key] = {
                "waiting_long": key, "release_request": source["request_key"] if source else None,
                "release_class": source.get("request_class") if source else None,
                "reusable_before_release": last["reusable_before"],
                "reusable_after_release": last["reusable_after"],
                "release_elapsed_ms": ms(last["ts_ns"], origin),
                "grant_elapsed_ms": ms(after["ts_ns"], origin),
                "reusable_at_grant": after["reusable_before"],
            }
            if (source and source.get("request_class") == "short"
                    and (last["reusable_before"], last["reusable_after"]) == (55, 65)
                    and after["reusable_before"] == 65 and after["reserved_slots"] == 0
                    and all(state["reusable_slots"] == 65 for state in pool_by_worker["p0"]
                            if last["ts_ns"] < state["ts_ns"] <= after["decision_started_ns"])):
                observations["short_release_55_to_65_before_long_grant"].append(key)

    connector = measured_rows(trace, "vllm_kv_connector_sender_ready", summary)
    child_ready = measured_rows(trace, "vllm_kv_connector_child_sender_ready", summary)
    for event, receipts in (("Connector sender ready", connector), ("Child sender ready", child_ready)):
        for row in receipts:
            req = by_id.get(row["request_id"])
            if req:
                detail = row["connector"]
                if "remaining_child_completions" in row:
                    detail += f", remaining completions {row['remaining_child_completions']}"
                log(row["ts_ns"], row["worker"], req["request_key"], event, description=f"`{detail}`.")

    stores = measured_rows(trace, "lmcache_store_completed", summary)
    for row in stores:
        req = by_id.get(row["request_id"])
        if req and row["success"] and row["objects"]:
            worker = "p0" if row["request_id"] == req["p_request_id"] else req["decode_worker"]
            log(row["ts_ns"], worker, req["request_key"], "GPU → LMCache CPU complete",
                description=f"{len(row['objects'])} objects on `{row['worker']}`, {row['bytes']:,} bytes.")

    evictions = [row for row in slots if row["event"] == "vllm_gpu_block_evicted" and row["reason"] == "capacity"]
    by_reassignment = defaultdict(list)
    for row in evictions:
        owner = row.get("reassigned_to")
        if owner:
            by_reassignment[row["worker"], owner["request"]].append(row)
    for (worker, key), rows in by_reassignment.items():
        available = {slot_identity(worker, row)[1:]: row for row in rows if "new_generation" in row}
        # Each joined eviction has a corresponding allocation in the slot ledger.
        physical = {(pool, block, generation + 1): {"ts_ns": row["reused_ts_ns"]}
                    for (pool, block, generation), row in available.items()}
        log(rows[-1]["ts_ns"], worker, key, "Capacity evictions",
            description=f"{len(rows)} cached slots evicted, {eviction_slots(rows, physical)}.")

    short_stores = [obj for row in stores if row["success"] and row["request_id"] in by_id
                    and by_id[row["request_id"]].get("request_class") == "short" for obj in row["objects"]
                    if obj["token_end"] - obj["token_start"] == 256]
    if short_stores:
        raise ValueError(f"Short request stored a full LMCache object at {path}")

    storage = summary["storage"]
    decoder_counts = Counter(row["decode_worker"] for row in requests)
    stats = {"measurement_origin_ns": origin, "measurement_start_ns": start,
             "requests": details, "observations": {key: sorted(set(values)) for key, values in observations.items()},
             "last_release_before_long_grant_after_65_at_55_denial": list(threshold_sequences.values()),
             "trace_coverage": {"admission_decisions": len(decisions), "request_linked_releases": len(releases),
                                "sender_ready": len(connector), "child_sender_ready": len(child_ready),
                                "capacity_evictions": len(evictions),
                                "capacity_evictions_with_reassignment": sum("reused_ts_ns" in row for row in evictions),
                                "capacity_evictions_with_next_request": sum(bool(row.get("reassigned_to")) for row in evictions)},
             "p_peak_slots": summary["gpu_pool"]["p0"]["peak_referenced_slots"],
             "decoder_turns": {worker: decoder_counts[worker] for worker in WORKERS[1:]},
             "nixl_bytes": sum(int(row["bytes"]) for row in summary["nixl"].values()),
             "disk_read_bytes": storage["disk_read_bytes"], "disk_write_bytes": storage["disk_write_bytes"],
             "gpu_to_lmcache_bytes": storage["gpu_to_lmcache_bytes"],
             "lmcache_to_gpu_bytes": storage["lmcache_to_gpu_bytes"],
             "p_capacity_evictions": summary["gpu_pool"]["p0"]["gpu_evictions_by_reason"].get("capacity", 0)}
    classes = {row["request_key"]: row.get("request_class", "long") for row in requests}
    transitions = Counter()
    for row in evictions:
        previous, following = row.get("allocated_to"), row.get("reassigned_to")
        if previous and following:
            transitions[f"{row['worker']}:{classes[previous['request']]}→{classes[following['request']]}"] += 1
    stats["capacity_evictions_by_joined_request_class"] = dict(sorted(transitions.items()))
    for kind in ("long", "short"):
        selected = [row for row in details if row["class"] == kind]
        stats[kind] = {"turns": len(selected),
                       "p_slots": wait_summary([row["p_slot_wait_ms"] for row in selected if row["p_slot_wait_ms"] is not None]),
                       "p_queue": wait_summary([row["p_queue_ms"] for row in selected]),
                       "d_slots": wait_summary([row["d_slot_wait_ms"] for row in selected if row["d_slot_wait_ms"] is not None]),
                       "end_to_end": wait_summary([row["end_to_end_ms"] for row in selected])}
    return stats, sorted(timeline), slots


def queue_description(decision, by_id):
    queued = decision["queue_request_ids"]
    head = by_id.get(queued[0]) if queued else None
    name = f", head `{head['request_key']}`" if head else ""
    return (f" Queue `{decision['queue']}`, depth {decision['waiting_queue_depth']}{name}, "
            f"scheduler step {decision['scheduler_step']}.")


def show_median(metric):
    value = metric["median_ms"]
    return "—" if value is None else f"{value:.3f}"


def render_shared(stats, timeline):
    lines = ["<details>", "<summary>Shared-clock admission and eviction timeline</summary>", "",
             "First submission is 0 ms. Native refusal and release events report reusable capacity at their own observation point.", "",
             "| Elapsed (ms) | Worker | Request | Event | Reusable slots | Evidence |",
             "| ---: | --- | --- | --- | ---: | --- |"]
    for stamp, worker, key, action, pool, detail in timeline:
        lines.append(f"| {ms(stamp, stats['measurement_origin_ns']):.3f} | {worker} | {key} | {action} | {pool} | {detail} |")
    lines.extend(["", "</details>", "", "| Request | Size | P queue (ms) | P slot wait (ms) | P reply to release (ms) | D | D slot wait (ms) | Submit to done (ms) |",
                  "| --- | --- | ---: | ---: | ---: | --- | ---: | ---: |"])
    for row in stats["requests"]:
        p_wait = row["p_slot_wait_ms"]
        d_wait = row["d_slot_wait_ms"]
        release = row["p_response_to_release_ms"]
        lines.append(f"| {row['request']} | {row['class']} | {row['p_queue_ms']:.3f} | "
                     f"{'—' if p_wait is None else f'{p_wait:.3f}'} | {'—' if release is None else f'{release:.3f}'} | "
                     f"{engine_name(row['decoder'])} | "
                     f"{'—' if d_wait is None else f'{d_wait:.3f}'} | {row['end_to_end_ms']:.3f} |")
    observed = stats["observations"]
    coverage = stats["trace_coverage"]
    lines.append("")
    for label, code in (("Short request denied at zero reusable slots", "short_need_10_at_0"),
                        ("Long request denied at 55 reusable slots", "long_need_65_at_55"),
                        ("Short release from 55 to 65 before that long grant", "short_release_55_to_65_before_long_grant"),
                        ("Short queued behind a 65-slot denial that stopped the scan", "short_behind_long_waiting_scan_stop")):
        requests = observed.get(code, [])
        detail = ", ".join(f"`{request}`" for request in requests) if requests else "No matching receipt sequence observed."
        if (code.startswith("short_release_") and not requests
                and not (coverage["request_linked_releases"] and coverage["admission_decisions"])):
            detail = "The request-linked release or grant hooks are missing."
        if code.startswith("short_behind_") and not requests and not coverage["admission_decisions"]:
            detail = "The queue-decision hook is missing."
        lines.append(f"- **{label}** · {detail}")
    for row in stats["last_release_before_long_grant_after_65_at_55_denial"]:
        owner = f"`{row['release_request']}`" if row["release_request"] else "unknown request"
        lines.append(f"- **`{row['waiting_long']}` after the 65-at-55 denial** · Last recorded release before grant "
                     f"was {owner}, {row['reusable_before_release']} → {row['reusable_after_release']} at "
                     f"{row['release_elapsed_ms']:.3f} ms. Grant at {row['grant_elapsed_ms']:.3f} ms "
                     f"observed {row['reusable_at_grant']} reusable.")
    return "\n".join(lines)


def compare_baseline(root, offered, mode, topology, arm, mixed):
    if root is None:
        return None
    old = open_arm(root, f"pool2-n{offered}-{mode}-{topology}", "fixed_d0", offered)
    old_prompts = old[3]
    retained = {row["request_key"] for row in arm[2] if row["request_class"] == "long"
                and old_prompts.get(row["request_key"]) == row["prompt_sha256"]}
    if len(retained) != sum(row["request_class"] == "long" for row in arm[2]):
        raise ValueError(f"All-long baseline does not match the retained long turns of {arm[0]}")
    previous, _, _ = analyze_arm(old, collect_trace=False)
    comparison = {"matched_long_turns": len(retained)}
    for label, source in (("all_long_baseline", previous), ("mixed", mixed)):
        turns = [row for row in source["requests"] if row["request"] in retained]
        comparison[label] = {"p_queue_ms": median(row["p_queue_ms"] for row in turns),
                             "end_to_end_ms": median(row["end_to_end_ms"] for row in turns)}
    return comparison


def render_comparison(entries, missing, paired):
    lines = ["# Mixed KV pool comparison", "",
             "Each row summarizes one measured arm. Slot-wait medians include only requests with a recorded denial, "
             "and their counts are shown alongside. Queue medians include every request of that size.", "",
             "| Repeat | Routing | Tier | Topology | Offered | Long / short turns | D0 / D1 / D2 turns | P peak | P slot waits L/S | Median wait L/S (ms) | Median queue L/S (ms) | P capacity evictions | NIXL MiB | GPU → LMCache / LMCache → GPU MiB | Disk read/write MiB |",
             "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for entry in entries:
        stats = entry["stats"]
        long, short = stats["long"], stats["short"]
        decoders = stats["decoder_turns"]
        lines.append(f"| {entry['repeat']} | {entry['routing']} | {entry['mode']} | {entry['topology']} "
                     f"| {entry['offered']} | {long['turns']}/{short['turns']} "
                     f"| {decoders['d0']}/{decoders['d1']}/{decoders['d2']} | {stats['p_peak_slots']} "
                     f"| {long['p_slots']['n']}/{short['p_slots']['n']} "
                     f"| {show_median(long['p_slots'])}/{show_median(short['p_slots'])} "
                     f"| {show_median(long['p_queue'])}/{show_median(short['p_queue'])} "
                     f"| {stats['p_capacity_evictions']} | {stats['nixl_bytes'] / 2**20:.2f} "
                     f"| {stats['gpu_to_lmcache_bytes'] / 2**20:.2f}/{stats['lmcache_to_gpu_bytes'] / 2**20:.2f} "
                     f"| {stats['disk_read_bytes'] / 2**20:.2f}/{stats['disk_write_bytes'] / 2**20:.2f} |")
    lines.extend(["", "## Observed admission sequences", "",
                  "Counts refer to distinct turns or, for queue stops, distinct short/long pairs. "
                  "An em dash indicates missing hooks for that observation.", "",
                  "| Repeat | Routing | Tier | Topology | Offered | Short needed 10 at 0 | Long needed 65 at 55 | Short release supplied 10 before long grant | Short behind waiting-scan stop |",
                  "| ---: | --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
    for entry in entries:
        stats = entry["stats"]
        observed, coverage = stats["observations"], stats["trace_coverage"]
        short_release = len(observed.get("short_release_55_to_65_before_long_grant", []))
        stopped = len(observed.get("short_behind_long_waiting_scan_stop", []))
        release_count = short_release if coverage["request_linked_releases"] and coverage["admission_decisions"] else "—"
        stopped_count = stopped if coverage["admission_decisions"] else "—"
        lines.append(f"| {entry['repeat']} | {entry['routing']} | {entry['mode']} | {entry['topology']} | {entry['offered']} "
                     f"| {len(observed.get('short_need_10_at_0', []))} | {len(observed.get('long_need_65_at_55', []))} "
                     f"| {release_count} | {stopped_count} |")
    controls = [entry for entry in entries if entry["baseline"]]
    if controls:
        lines.extend(["", "## Retained long turns versus the all-long fixed-D0 archive", "",
                      "The prompt hashes match for these turns. Timings also reflect separate job conditions.", "",
                      "| Repeat | Tier | Topology | Offered | Matched long turns | Baseline / mixed median P queue (ms) | Baseline / mixed median submit-to-done (ms) |",
                      "| ---: | --- | --- | ---: | ---: | ---: | ---: |"])
        for entry in controls:
            match = entry["baseline"]
            a, b = match["all_long_baseline"], match["mixed"]
            lines.append(f"| {entry['repeat']} | {entry['mode']} | {entry['topology']} | {entry['offered']} "
                         f"| {match['matched_long_turns']} | {a['p_queue_ms']:.3f}/{b['p_queue_ms']:.3f} "
                         f"| {a['end_to_end_ms']:.3f}/{b['end_to_end_ms']:.3f} |")
    if paired:
        lines.extend(["", "## Fixed D0 versus least-inflight", "",
                      "| Repeat | Tier | Topology | Offered | Output hashes equal / paired | Routed D0 / D1 / D2 turns | P capacity evictions fixed / routed | NIXL MiB fixed / routed |",
                      "| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for row in paired:
            counts = row["routed_decoder_turns"]
            lines.append(f"| {row['repeat']} | {row['mode']} | {row['topology']} | {row['offered']} "
                         f"| {row['equal_outputs']}/{row['paired_turns']} | {counts['d0']}/{counts['d1']}/{counts['d2']} "
                         f"| {row['fixed_p_evictions']}/{row['routed_p_evictions']} "
                         f"| {row['fixed_nixl_bytes'] / 2**20:.2f}/{row['routed_nixl_bytes'] / 2**20:.2f} |")
    if missing:
        lines.extend(["", "## Arms awaiting a completed receipt", "", *[f"- `{arm}`" for arm in missing]])
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--allow-incomplete", action="store_true", help="Report completed arms from an active batch")
    parser.add_argument("--baseline", type=Path, help="Expanded all-long fixed-D0 archive")
    args = parser.parse_args()
    try:
        plan = load_campaign(args.batch)
        entries, missing = [], []
        reports, ledgers, frozen = defaultdict(list), defaultdict(list), {}
        policy_pairs = defaultdict(dict)
        dimensions = (range(1, plan["repeats"] + 1), plan["routings"], plan["modes"],
                      plan["topologies"], plan["counts"])
        for repeat, routing, mode, topology, offered in itertools.product(*dimensions):
            relative = Path(f"repeat-{repeat:02}") / routing / f"pool2-n{offered}-{mode}-{topology}"
            path = args.batch / relative
            if not (path / "summary.json").is_file():
                missing.append(str(relative))
                continue
            arm = load_arm(path, plan, offered, routing, mode, topology)
            if any(key in frozen and frozen[key] != digest for key, digest in arm[3].items()):
                raise ValueError(f"Frozen prompts differ across arms at {relative}")
            frozen.update(arm[3])
            stats, timeline, slots = analyze_arm(arm)
            report = reports[repeat, routing]
            report.extend([f"## {mode} · {topology} · {offered} offered", "", render_shared(stats, timeline),
                           "", render_arm(arm), ""])
            ledgers[repeat, routing].extend({"arm": str(relative), **row} for row in slots)
            baseline = compare_baseline(args.baseline, offered, mode, topology, arm, stats) if routing == "fixed_d0" else None
            entries.append({"repeat": repeat, "routing": routing, "offered": offered, "mode": mode,
                            "topology": topology, "baseline": baseline, "stats": stats})
            outputs = {row["request_key"]: row["output_sha256"] for row in arm[2]}
            policy_pairs[repeat, mode, topology, offered][routing] = stats, outputs
        if missing and not args.allow_incomplete:
            raise ValueError(f"{len(missing)} planned arms lack summary.json. First missing arm: {missing[0]}")
        if not entries:
            raise ValueError("No passed arms with measurements")
        paired = []
        for (repeat, mode, topology, offered), policies in policy_pairs.items():
            if set(policies) != set(POLICIES.values()):
                continue
            fixed, fixed_outputs = policies["fixed_d0"]
            routed, routed_outputs = policies["least_inflight"]
            if fixed_outputs.keys() != routed_outputs.keys():
                raise ValueError("Routing comparison request sets differ")
            paired.append({"repeat": repeat, "mode": mode, "topology": topology, "offered": offered,
                           "paired_turns": len(fixed_outputs),
                           "equal_outputs": sum(output == routed_outputs[key] for key, output in fixed_outputs.items()),
                           "routed_decoder_turns": routed["decoder_turns"],
                           "fixed_p_evictions": fixed["p_capacity_evictions"],
                           "routed_p_evictions": routed["p_capacity_evictions"],
                           "fixed_nixl_bytes": fixed["nixl_bytes"], "routed_nixl_bytes": routed["nixl_bytes"]})
        args.output_dir.mkdir(parents=True, exist_ok=True)
        for (repeat, routing), sections in reports.items():
            prefix = f"repeat-{repeat:02}-{routing}"
            path = args.output_dir / f"{prefix}-timeline-v3.md"
            path.write_text(f"# Mixed KV pool V3 · repeat {repeat} · {routing}\n\n"
                            "The per-turn tables retain the prior V3 clock and columns. The shared clock starts at the "
                            "first submission of each arm. The slot ledger preserves every native allocation, reference "
                            "release, and eviction in the measurement interval, plus each slot in a request-linked release.\n\n"
                            + "\n".join(sections), encoding="utf-8")
            with (args.output_dir / f"{prefix}-slot-events.jsonl").open("w", encoding="utf-8") as stream:
                for row in ledgers[repeat, routing]:
                    stream.write(json.dumps(row, separators=(",", ":")) + "\n")
        (args.output_dir / "comparison.md").write_text(render_comparison(entries, missing, paired), encoding="utf-8")
        (args.output_dir / "summary.json").write_text(json.dumps(
            {"schema_version": 1, "campaign": plan, "arms": entries, "missing_arms": missing,
             "paired_routing": paired}, indent=2) + "\n",
            encoding="utf-8")
    except (KeyError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"Cannot analyze mixed lifecycle run: {error}\n")
    print(f"Rendered {len(entries)} measured arms in {args.output_dir}")


if __name__ == "__main__":
    main()
