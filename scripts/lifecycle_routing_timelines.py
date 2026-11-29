#!/usr/bin/env python3
"""Render matched fixed-D0 and routed V3 timelines from KV lifecycle traces."""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
import json
from pathlib import Path
import re
from statistics import median
from tempfile import TemporaryDirectory

from lifecycle_receipts import Trace
from lifecycle_routing_gpu import GpuResidency
from lifecycle_routing_storage import StorageResidency


WORKERS = ("p0", "d0", "d1", "d2")
MODES = ("memory", "disk")
TOPOLOGIES = ("per_engine", "shared_engine")
POLICIES = {"fixed-d0": "fixed_d0", "least-inflight": "least_inflight"}
P_RELEASE = "P GPU pool · release"
SECTION_START = "<!-- BEGIN ROUTING TRACE -->"
SECTION_END = "<!-- END ROUTING TRACE -->"
REPORT_FORMAT = "<!-- ROUTING TRACE FORMAT: CONVERSATION V3 -->"
PREFETCH_HITS = re.compile(
    r"Prefetch request completed .*?\((\d+) L1, (\d+) L2\).*?external_request_id=([^, )]+)"
)


def read_jsonl(path):
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def open_arm(root, name, routing, offered):
    candidates = [p for p in (root / name, *root.glob(f"runs.*/{name}"))
                  if (p / "summary.json").is_file()]
    if len(candidates) != 1:
        raise ValueError(f"{root} must contain exactly one completed {name}")
    path = candidates[0]
    summary = json.loads((path / "summary.json").read_text())
    requests = read_jsonl(path / "requests.jsonl")
    keys = {row["request_key"]: row["prompt_sha256"] for row in requests}
    _, _, mode, topology = name.split("-", 3)
    if (summary["status"] != "passed" or summary.get("decode_routing", "fixed_d0") != routing
            or (summary["mode"], summary["topology"]) != (mode, topology)
            or summary["pool_requests"] != 2 or summary["conversations"] != offered
            or summary["gpu_pool"]["p0"]["usable_slots"] != 130
            or len(requests) != summary["requests_completed"] or len(requests) != len(keys)
            or Counter(row["turn"] for row in requests) != dict.fromkeys(range(1, 4), offered)):
        raise ValueError(f"Unexpected request or arm receipt at {path}")
    if any(row["prompt_tokens"] != 1032 or row["decode_worker"] not in WORKERS[1:]
           or (routing == "fixed_d0" and row["decode_worker"] != "d0") for row in requests):
        raise ValueError(f"Unexpected prompt size or decoder assignment at {path}")
    return path, summary, requests, keys


def identities(groups):
    return {(block["pool_id"], block["block_id"], block["generation"])
            for group in groups for block in group if block is not None}


def slot_map(entries):
    entries = sorted({(group, logical, block["block_id"], block["generation"])
                      for group, logical, block in entries if block and block["block_id"] > 0})
    multiple_groups = len({group for group, *_ in entries}) > 1
    runs = []
    for entry in entries:
        group, logical, physical, generation = entry
        if runs:
            run = runs[-1]
            previous_group, previous_logical, previous_physical, previous_generation = run[-1]
            step = physical - previous_physical
            if (group == previous_group and generation == previous_generation
                    and logical == previous_logical + 1 and abs(step) == 1
                    and (len(run) == 1 or step == previous_physical - run[-2][2])):
                run.append(entry)
                continue
        runs.append([entry])
    parts = []
    for run in runs:
        group, first, first_slot, generation = run[0]
        _, last, last_slot, _ = run[-1]
        logical = f"L{first}" if first == last else f"L{first}–{last}"
        physical = f"#{first_slot}" if first == last else f"#{first_slot}–{last_slot}"
        scope = f"group {group} " if multiple_groups else ""
        parts.append(f"{scope}{logical} → {physical} g{generation}")
    return ", ".join(parts)


def token_ranges(spans):
    ranges = []
    for start, end in sorted(spans):
        if ranges and start <= ranges[-1][1]:
            ranges[-1][1] = max(end, ranges[-1][1])
        else:
            ranges.append([start, end])
    return ", ".join(f"[{start:,}, {end:,})" for start, end in ranges)


def pool_releases(trace, states, requests, worker):
    id_field = "p_request_id" if worker == "p0" else "d_request_id"
    actor = "P" if worker == "p0" else worker.upper()
    request_keys = {row[id_field]: row["request_key"] for row in requests
                    if worker == "p0" or row["decode_worker"] == worker}
    by_slot = defaultdict(list)
    for row in trace.select("vllm_request_blocks_release", worker=worker):
        if row["request_id"] in request_keys:
            for identity in identities(row["blocks"]):
                by_slot[identity].append((row["ts_ns"], request_keys[row["request_id"]]))
    zeroed = sorted(trace.select("vllm_gpu_block_released", worker=worker, ref_count=0),
                    key=lambda row: row["ts_ns"])
    times = [row["ts_ns"] for row in zeroed]
    result = []
    for before, after in zip(states, states[1:]):
        previous, reusable = before["reusable_slots"], after["reusable_slots"]
        if after["stage"] not in {"free_blocks", "unpin_blocks"} or reusable <= previous:
            continue
        stamp = after["ts_ns"]
        group = zeroed[bisect_right(times, before["ts_ns"]):bisect_right(times, stamp)]
        candidates = set()
        for block in group:
            identity = block["pool_id"], block["block_id"], block["generation"]
            candidates.update(key for when, key in by_slot[identity] if when <= block["ts_ns"])
        action = {"free_blocks": "Request block release", "unpin_blocks": "Connector unpin"}
        text = f"{action[after['stage']]} raised reusable slots from {previous} to {reusable}."
        cached = sum(block["prefix_resident"] for block in group)
        if cached:
            text += f" {cached} zero-reference slots kept their cached KV and became reusable."
        uncached = [f"#{block['block_id']} g{block['generation']}" for block in group
                    if not block["prefix_resident"]]
        if uncached:
            text += f" Released uncached slot{'s' if len(uncached) > 1 else ''} " + ", ".join(uncached) + "."
        if candidates:
            text += " Slot identities match release receipts for " + ", ".join(sorted(candidates)) + "."
        owner = next(iter(candidates)) if len(candidates) == 1 else "—"
        label = P_RELEASE if worker == "p0" else f"{actor} GPU pool · release"
        result.append((stamp, label, owner, text))
    return result


def gpu_writes(trace, worker, request_id, block_size):
    plans = {row["step"]: row["blocks"]
             for row in trace.select("vllm_gpu_work_planned", worker=worker, request_id=request_id)}
    entries = []
    for row in trace.select("vllm_gpu_kv_written", worker=worker, request_id=request_id):
        group, start, end = row["group"], row["token_start"], row["token_end"]
        logical = start // block_size
        block = plans[row["step"]][group][logical]
        if block is None or block["block_id"] != row["block_id"] or (end - 1) // block_size != logical:
            raise ValueError(f"GPU write differs from scheduled slot for {request_id} at token {start}")
        entries.append((row["ts_ns"], start, end, (group, logical, block)))
    return sorted(entries, key=lambda row: row[0])


def allocation_wait(trace, worker, request_id):
    denials = trace.select("vllm_gpu_slots_unavailable", worker=worker, request_id=request_id)
    if not denials:
        return None
    denied = min(denials, key=lambda row: row["ts_ns"])
    admitted = min((row for row in trace.select("vllm_kv_slots_allocated", worker=worker, request_id=request_id)
                    if row["ts_ns"] >= denied["ts_ns"]), key=lambda row: row["ts_ns"])
    return denied, admitted, len(denials)


def logical_ranges(spans, block_size):
    blocks = sorted({i for start, end in spans for i in range(start // block_size, (end - 1) // block_size + 1)})
    groups = []
    for block in blocks:
        if groups and block == groups[-1][1] + 1:
            groups[-1][1] = block
        else:
            groups.append([block, block])
    return ", ".join(f"L{start}" if start == end else f"L{start}–{end}" for start, end in groups)


def eviction_slots(events, physical_allocations):
    groups = defaultdict(list)
    for event in events:
        pool, slot, old = event["pool_id"], event["block_id"], event["generation"]
        new = physical_allocations.get((pool, slot, old + 1))
        reused = new is not None and new["ts_ns"] >= event["ts_ns"]
        groups[pool, old, reused].append(slot)

    show_pool = len({pool for pool, _, _ in groups}) > 1
    parts = []
    for (pool, old, reused), slots in sorted(groups.items()):
        ranges = []
        for slot in sorted(set(slots)):
            if ranges and slot == ranges[-1][1] + 1:
                ranges[-1][1] = slot
            else:
                ranges.append([slot, slot])
        label = f"g{old} → g{old + 1}" if reused else f"g{old}"
        numbers = ", ".join(f"#{lo}" if lo == hi else f"#{lo}–{hi}" for lo, hi in ranges)
        scope = f"pool {pool} " if show_pool else ""
        parts.append(f"{scope}{numbers} {label}")
    return " · ".join(parts)


def arrival_ns(trace, worker, request_id):
    arrival, = trace.select("vllm_request_arrived", worker=worker, request_id=request_id)
    return arrival["ts_ns"]


def prefetch_hits(path):
    hits = defaultdict(set)
    for log in path.glob("lmcache*.log"):
        for cpu, disk, request_id in PREFETCH_HITS.findall(log.read_text(encoding="utf-8", errors="replace")):
            hits[request_id].add((int(cpu), int(disk)))
    return {request_id: next(iter(counts)) for request_id, counts in hits.items() if len(counts) == 1}


def storage_stages(storage, key, origin, wave_end, measured_end, servers, add):
    rows = storage.events(key)
    for server, name in servers.items():
        server_rows = [row for row in rows if row["worker"] == server and origin <= row["ts_ns"] < measured_end]
        by_event = defaultdict(list)
        for row in server_rows:
            if row["ts_ns"] < wave_end:
                by_event[row["event"]].append(row)

        reads = by_event["lmcache_disk_read_completed"]
        if reads:
            noun = "read" if len(reads) == 1 else "reads"
            add(max(row["ts_ns"] for row in reads), f"{name} disk → CPU",
                f"Completed {len(reads)} {noun} of matching objects at "
                f"{token_ranges((row['token_start'], row['token_end']) for row in reads)} "
                f"({sum(row['bytes'] for row in reads):,} B).")
        for event, reason, verb in (("lmcache_l1_resident", "prefetch", "Placed"),
                                    ("lmcache_l1_evicted", "read_finished", "Released")):
            buffers = [row for row in by_event[event] if row.get("reason") == reason]
            if buffers:
                add(max(row["ts_ns"] for row in buffers), f"{name} CPU",
                    f"{verb} {len(buffers)} matching lookup buffers in CPU memory."
                    if verb == "Placed" else f"Released {len(buffers)} matching lookup buffers from CPU memory.")

        written = [row for row in server_rows if row["event"] == "lmcache_disk_write_completed"
                   and (row["ts_ns"] < wave_end or storage.unambiguous_store(key, row))]
        if written:
            last_write = {row["object_id"]: row["ts_ns"] for row in written}
            evicted = {}
            for row in server_rows:
                object_id, stamp = row["object_id"], row["ts_ns"]
                if (row["event"] == "lmcache_l1_evicted" and row.get("reason") == "l1_remove"
                        and object_id in last_write and last_write[object_id] <= stamp):
                    evicted.setdefault(object_id, stamp)
            completed = max((*last_write.values(), *evicted.values()))
            spans = [(row["token_start"], row["token_end"]) for row in written]
            detail = (f"Wrote {len(written)} matching objects to disk "
                      f"({sum(row['bytes'] for row in written):,} B, {token_ranges(spans)}).")
            if evicted:
                detail += f" Released {len(evicted)} of those CPU copies."
            add(completed, f"{name} CPU → disk", detail)


def render_turn(trace, request, prompt, gpu, storage, releases, hits, p_response, wave_end, measured_end,
                block_size, chunk_size):
    key, worker = request["request_key"], request["decode_worker"]
    decoder = worker.upper()
    p_id, d_id, token_count = request["p_request_id"], request["d_request_id"], request["prompt_tokens"]
    origin = arrival_ns(trace, "p0", p_id)
    d_arrival = arrival_ns(trace, worker, d_id)
    p_server, d_server = storage.server("p0"), storage.server(worker)
    shared = p_server == d_server
    servers = ({p_server: "Shared LMCache"} if shared
               else {p_server: "P LMCache", d_server: f"{decoder} LMCache"})
    rows = []
    notes = []
    windows = []

    def add(stamp, actor, detail, **cells):
        rows.append((stamp, actor, detail, cells))

    p_lookup = min(trace.select("vllm_prefix_lookup", worker="p0", request_id=p_id),
                   key=lambda row: row["ts_ns"])
    p_local = p_lookup["local_tokens"] // block_size
    add(p_lookup["ts_ns"], "P scheduler",
        f"Accepted the prompt and found {p_local} matching GPU blocks.",
        p=f"{p_local} matched" if p_local else "0")
    p_writes = gpu_writes(trace, "p0", p_id, block_size)
    d_writes = gpu_writes(trace, worker, d_id, block_size)
    if p_writes:
        written = {(group, logical) for _, _, _, (group, logical, _) in p_writes}
        spans = [(lo, min(hi, token_count)) for _, lo, hi, _ in p_writes if lo < token_count]
        stamp = p_writes[-1][0]
        p_count, _ = gpu.at(key, stamp)
        add(stamp, "P scheduler + GPU",
            f"Reserved GPU slots and wrote {len(written)} prompt blocks ({logical_ranges(spans, block_size)}).",
            p=f"**{p_count}** held<br>{slot_map(entry for _, _, _, entry in p_writes)}")
    add(d_arrival, f"Proxy → {decoder} scheduler",
        f"{decoder} received the prompt and the NIXL handoff metadata.")

    for engine, label, request_id, server in (("p0", "P", p_id, p_server), (worker, decoder, d_id, d_server)):
        for operation in ("store", "retrieve"):
            copies = trace.select(f"lmcache_{operation}_completed", worker=server, request_id=request_id, success=True)
            objects = [obj for row in copies for obj in row["objects"]]
            if not objects:
                continue
            spans = [(obj["token_start"], obj["token_end"]) for obj in objects]
            stamp = max(row["ts_ns"] for row in copies)
            amount = sum(row["bytes"] for row in copies)
            extent = f"{logical_ranges(spans, block_size)}, {amount:,} B"
            noun = "object" if len(objects) == 1 else "objects"
            if operation == "store":
                if shared:
                    keys = {obj["object_id"] for obj in objects}
                    placements = [row for row in storage.events(key)
                                  if row["worker"] == server and row["object_id"] in keys
                                  and row["event"] == "lmcache_l1_resident" and row.get("reason") == "store"
                                  and origin <= row["ts_ns"] <= stamp]
                    if placements:
                        add(max(row["ts_ns"] for row in placements), f"{servers[server]} CPU",
                            f"Placed {len(placements)} matching objects in CPU memory.")
                add(stamp, f"{label} GPU → {servers[server]} CPU",
                    f"Copied {len(objects)} {noun} into LMCache CPU memory ({extent}).")
            else:
                ready = min((row["ts_ns"] for row in trace.select("vllm_external_kv_ready", worker=engine,
                                                                request_id=request_id, success=True)
                             if row["ts_ns"] >= stamp), default=stamp)
                add(ready, f"{servers[server]} CPU → {label} GPU",
                    f"Completed the GPU copy of {len(objects)} {noun} from LMCache ({extent}).")

    matching_p_releases = [row for row in releases if row[1] == P_RELEASE and row[2] == key]
    merged_p = set()
    d_first_write = d_writes[0][0] if d_writes else request["decode_response_ns"]
    if request["transfers"]:
        windows.append(("A", request["decode_dispatch_ns"],
                        max(t["kv_ready_ns"] for t in request["transfers"])))
    if len(d_writes) > 1:
        windows.append(("B", d_writes[0][0], d_writes[-1][0]))

    for transfer in request["transfers"]:
        blocks = transfer["blocks"]
        reserved, ready = transfer["reserved_ns"], transfer["kv_ready_ns"]
        local = transfer["gpu_prefix_tokens"] // block_size
        spans = [(row["token_start"], row["token_end"]) for row in blocks]
        logical = logical_ranges(spans, block_size)
        if d_id in hits:
            l1, l2 = hits[d_id]
            decision = max((row["ts_ns"] for row in trace.select("vllm_prefix_lookup", worker=worker, request_id=d_id)
                            if row["ts_ns"] <= reserved), default=reserved)
            cpu_hit, disk_hit = ("hit" if count == 1 else "hits" for count in (l1, l2))
            add(decision, f"{decoder} lookup → {servers[d_server]}",
                f"At the prefix decision, LMCache reported {l1} CPU {cpu_hit} and {l2} disk {disk_hit}.")
        add(reserved, f"{decoder} scheduler",
            f"Kept {local} local GPU blocks and reserved slots for {len(blocks)} NIXL blocks ({logical}).",
            pending=f"**{len(blocks)}** requested · {logical}", d=f"{held(local)}<br>{len(blocks)} reserved")
        source = slot_map((row["group"], row["token_start"] // block_size, row["p_block"]) for row in blocks)
        dest = slot_map((row["group"], row["token_start"] // block_size, row["d_block"]) for row in blocks)
        detail = (f"Confirmed receipt of {len(blocks)} blocks containing {transfer['nixl_tokens']:,} prompt tokens "
                  f"at {(ready - origin) / 1e6:.3f} ms.")
        stamp = ready
        if not shared:
            for release in matching_p_releases:
                if reserved <= release[0] < d_first_write:
                    stamp = max(stamp, release[0])
                    merged_p.add(release[0])
                    detail += f" P released slots at {(release[0] - origin) / 1e6:.3f} ms."
        add(stamp, f"NIXL · P GPU → {decoder} GPU", detail,
            pending=f"**0** pending · {len(blocks)} received", d=f"**{gpu.at(key, stamp)[1]}** held")
        notes.append(f"- **NIXL block map** · P {source}. {decoder} {dest}.")

    for stamp, _, _, detail in matching_p_releases:
        if stamp not in merged_p:
            add(stamp, "P scheduler", detail)
        else:
            notes.append(f"- **P slot release at {(stamp - origin) / 1e6:.3f} ms** · {detail}")

    if d_writes:
        prompt_positions = {i for _, lo, hi, _ in d_writes for i in range(lo, min(hi, token_count))}
        answer_positions = {i for _, lo, hi, _ in d_writes for i in range(max(lo, token_count), hi)}
        prompt_action = ("Ran the last prompt token for logits" if prompt_positions == {token_count - 1}
                         else f"Wrote KV for {len(prompt_positions)} prompt token positions")
        add(d_writes[-1][0], f"{decoder} GPU",
            f"{prompt_action} and wrote KV for {len(answer_positions)} answer token positions.")

    release_rows = trace.select("vllm_request_blocks_release", worker=worker, request_id=d_id)
    released = [row for row in releases if row[1] == f"{decoder} GPU pool · release" and row[2] == key]
    if released:
        stamp, _, _, detail = released[-1]
        add(stamp, f"{decoder} scheduler", f"The request ended. {detail}")
    elif release_rows:
        stamp = max(row["ts_ns"] for row in release_rows)
        add(stamp, f"{decoder} scheduler", "The request ended and its block references were released.")

    storage_stages(storage, key, origin, wave_end, measured_end, servers, add)
    p_wait = allocation_wait(trace, "p0", p_id)
    final_stage = max(row[0] for row in rows)
    for engine, label, request_id, wait in (("p0", "P", p_id, p_wait),
                                            (worker, decoder, d_id, allocation_wait(trace, worker, d_id))):
        if wait:
            denied, admitted, count = wait
            first, last = denied["ts_ns"], admitted["ts_ns"]
            text = (f"- **{label} slot wait** · {count:,} denied attempts. First denial at "
                    f"{(first - origin) / 1e6:.3f} ms needed {denied['required_slots']} slots "
                    f"with {denied['reusable_slots']} reusable and {denied['reserved_slots']} reserved. "
                    f"Allocation followed {(last - first) / 1e6:.3f} ms later.")
            if engine == "p0":
                release = next((row for row in releases if row[1] == P_RELEASE and first < row[0] <= last), None)
                if release:
                    owner = f" for `{release[2]}`" if release[2] != "—" else ""
                    text += f" First reusable-slot increase at {(release[0] - origin) / 1e6:.3f} ms{owner}. {release[3]}"
            notes.append(text)
        allocations = sorted(trace.select("vllm_kv_slots_allocated", worker=engine, request_id=request_id),
                             key=lambda row: row["ts_ns"])
        physical = {(row["pool_id"], row["block_id"], row["generation"]): row
                    for row in trace.select("vllm_gpu_block_allocated", worker=engine)}
        capacity = trace.select("vllm_gpu_block_evicted", worker=engine, reason="capacity")
        next_slot = {(row["pool_id"], row["block_id"], row["generation"] + 1): row for row in capacity}
        engine_arrival = origin if engine == "p0" else d_arrival
        seen = set()
        for allocation in allocations:
            groups = allocation["new_blocks"]
            if allocation["async_load"]:
                local = allocation["local_tokens"] // block_size
                groups = [group[local:] for group in allocation["blocks"]]
            slots = identities(groups) - seen
            evicted = [old for slot in slots
                       if (old := next_slot.get(slot)) is not None and slot in physical
                       and engine_arrival <= old["ts_ns"] <= physical[slot]["ts_ns"] <= allocation["ts_ns"]]
            seen.update(slots)
            if evicted:
                add(max(row["ts_ns"] for row in evicted), f"{label} KV allocator",
                    f"Evicted **{len(evicted)}** older cached blocks to assign slots to this turn. "
                    f"{eviction_slots(evicted, physical)}.")
        assigned = set().union(*(identities(row["blocks"]) for row in allocations))
        displaced = [row for row in capacity if origin <= row["ts_ns"] <= final_stage
                     and (row["pool_id"], row["block_id"], row["generation"]) in assigned]
        if displaced:
            add(max(row["ts_ns"] for row in displaced), f"{label} KV allocator",
                f"Evicted **{len(displaced)}** cached blocks from this turn to reuse their slots. "
                f"{eviction_slots(displaced, physical)}.")
    if not trace.select("lmcache_retrieve_completed", worker=d_server, request_id=d_id, success=True):
        notes.append(f"- **{decoder} LMCache → GPU** · Zero completed restore receipts for this request.")
    ready = max((t["kv_ready_ns"] for t in request["transfers"]), default=None)
    if ready is not None:
        notes.append(f"- **After P returned prefill** · {decoder} reported NIXL KV ready "
                     f"{(ready - p_response) / 1e6:.3f} ms later.")
    for label, first, last in windows:
        description = "Decode dispatch through NIXL ready" if label == "A" else "First through last decoder KV write"
        notes.append(f"- **[{label}]** · {description}, "
                     f"{(first - origin) / 1e6:.3f}–{(last - origin) / 1e6:.3f} ms.")
    lines = [
        "", f"### Turn {request['turn']} on {decoder}", "", f"> {prompt['question']}", "",
        "**Prompt structure** · Case, instructions, and background → "
        + ("Prior Q&A → " if request["turn"] > 1 else "") + "Current evidence → Question → Answer cue.", "",
        f"**{token_count:,} prompt tokens · {(token_count + block_size - 1) // block_size} GPU blocks · "
        f"{token_count // chunk_size} complete LMCache objects · {token_count % chunk_size} tail tokens.**", "",
        f"| Actor / path | Elapsed (ms) | P GPU<br>(blocks) | P CPU<br>(block equivalents) | "
        f"P disk<br>(block equivalents) | NIXL pending<br>(blocks) | {decoder} GPU<br>(blocks) | "
        f"{decoder} CPU<br>(block equivalents) | {decoder} disk<br>(block equivalents) | "
        "Tracked copies<br>(block equivalents) | What happened |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for stamp, actor, detail, cells in sorted(rows, key=lambda row: row[0]):
        if not origin <= stamp < measured_end:
            raise ValueError(f"Event outside turn's measured time for {key}: {actor}")
        p_gpu, d_gpu = gpu.at(key, stamp)
        tiers = storage.at(key, stamp)
        p_cpu, p_disk = tiers.get(p_server, (0, 0))
        d_cpu, d_disk = tiers.get(d_server, (0, 0))
        total = p_gpu + d_gpu + sum(cpu + disk for cpu, disk in tiers.values())
        pending = sum(len(t["blocks"]) for t in request["transfers"] if t["reserved_ns"] <= stamp < t["kv_ready_ns"])
        labels = [f"[{label}]" for label, first, last in windows if first <= stamp <= last]
        if stamp >= wave_end:
            labels.append("[C]")
        elapsed = f"{(stamp - origin) / 1e6:.3f}" + (f"<br>**{' '.join(labels)}**" if labels else "")
        p_cell, d_cell = cells.get("p", held(p_gpu)), cells.get("d", held(d_gpu))
        pending_cell = cells.get("pending", f"{pending} pending" if pending else "0")
        cpu_cell, disk_cell = ("Shared with P", "Shared with P") if shared else (held(d_cpu), held(d_disk, "stored"))
        lines.append(f"| {actor} | {elapsed} | {p_cell} | {held(p_cpu)} | {held(p_disk, 'stored')} | "
                     f"{pending_cell} | {d_cell} | {cpu_cell} | {disk_cell} | {total} total | {detail} |")
    if any(row[0] >= wave_end for row in rows):
        notes.append("- **[C]** · The marked stage's last receipt arrived after the next wave was dispatched.")
    wait = (p_wait[1]["ts_ns"] - p_wait[0]["ts_ns"]) / 1e6 if p_wait else None
    return lines + ["", *notes], wait


def held(count, status="held"):
    return f"{count} {status}" if count else "0"


def render_arm(arm):
    path, summary, requests, _ = arm
    fixture = json.loads((path / "fixture.json").read_text())
    trace = Trace(path / "traces", summary["mode"])
    trace.refresh()
    block_size, chunk_size = fixture["block_size"], fixture["chunk_size"]
    gpu = GpuResidency(trace, requests, block_size)
    storage = StorageResidency(trace, fixture, requests, summary["topology"])
    hits = prefetch_hits(path)
    client = {(row["event"], row["request_id"]): row for row in read_jsonl(path / "client-events.jsonl")}
    end = summary["measurement_end_ns"]
    releases = sorted(row for worker in WORKERS for row in pool_releases(
        trace, sorted((event for event in trace.select("vllm_gpu_pool_state", worker=worker)
                       if event["ts_ns"] < end), key=lambda event: event["ts_ns"]), requests, worker))
    by_key = {row["request_key"]: row for row in requests}
    wave_ends = {turn: min((row["p_dispatch_ns"] for row in requests if row["turn"] == turn + 1), default=end)
                 for turn in range(1, 4)}
    counts = Counter(row["decode_worker"] for row in requests)
    offered = summary["conversations"]
    lines = ["<details open>" if offered == 6 else "<details>",
             f"<summary>{offered} offered conversations · {len(requests)} turns</summary>", "",
             f"**Decode turns** · D0 {counts['d0']} · D1 {counts['d1']} · D2 {counts['d2']}.", "",
             "| GPU | Peak referenced / usable | Denied attempts | Capacity evictions |",
             "| --- | ---: | ---: | ---: |"]
    for worker, pool in summary["gpu_pool"].items():
        denials = summary["allocation_refusals_by_engine"].get(worker, 0)
        evictions = pool["gpu_evictions_by_reason"].get("capacity", 0)
        peak = (f"{pool['peak_referenced_slots']} / {pool['usable_slots']}"
                if pool["status"] == "observed" else "—")
        lines.append(f"| {worker.upper()} | {peak} | {denials:,} | {evictions:,} |")
    waits = {}
    for index, case in enumerate(fixture["conversations"], 1):
        conversation = case["conversation_id"]
        example = index == 1 and offered == 6 and summary["mode"] == "disk" and storage.shared
        lines.extend(["", "<details open>" if example else "<details>",
                      f"<summary>Conversation {index:02} · {conversation} · 3 turns</summary>"])
        for prompt in sorted(case["layouts"]["chat"], key=lambda row: row["turn"]):
            key = prompt["request_key"]
            request = by_key[key]
            p_response = client["p_response", request["p_request_id"]]["ts_ns"]
            table, wait = render_turn(trace, request, prompt, gpu, storage, releases, hits, p_response,
                                      wave_ends[request["turn"]], end, block_size, chunk_size)
            lines.extend(table)
            if wait is not None:
                waits[key] = wait
        lines.extend(["", "</details>"])
    if waits:
        longest = max(waits, key=waits.get)
        lines.extend(["", f"**P slot waits** · {len(waits)}/{len(requests)} requests, "
                      f"median {median(waits.values()):.1f} ms, maximum {waits[longest]:.1f} ms for `{longest}`."])
    else:
        lines.extend(["", "**P slot waits** · zero requests had a slot denial."])
    resets = {row["worker"]: row for row in trace.select("vllm_prefix_cache_reset", success=True)
              if row["ts_ns"] >= end}
    if resets:
        evicted = Counter(row["worker"] for row in trace.select("vllm_gpu_block_evicted", reason="reset")
                          if row["ts_ns"] >= end)
        counts = ", ".join(f"{worker.upper()} {evicted[worker]} cached slots" for worker in sorted(resets))
        lines.extend(["", f"**GPU prefix-cache reset after measurement** · {counts}."])
    lines.extend(["", "</details>"])
    return "\n".join(lines)


def install_reports(docs_dir, reports):
    updates = {}
    for key, report in reports.items():
        title, _, body = report.partition("\n\n")
        if (title != f"# KV pool concurrency V3 trace · {POLICIES[key]}"
                or not body.lstrip().startswith(REPORT_FORMAT) or "| Actor / path | Elapsed (ms) |" not in body):
            raise ValueError(f"Expected a newly rendered conversation V3 timeline for {key}")
        body = "\n".join("#" + row if row.startswith("## ") or row.startswith("### ") else row
                         for row in body.strip().splitlines())
        path = docs_dir / f"kv-pool-{key}-timeline-v3.md"
        current = path.read_text(encoding="utf-8")
        if current.count(SECTION_START) != 1 or current.count(SECTION_END) != 1:
            raise ValueError(f"Expected one generated timeline section in {path}")
        before, _, rest = current.partition(SECTION_START)
        _, end, after = rest.partition(SECTION_END)
        if not end:
            raise ValueError(f"Timeline markers are out of order in {path}")
        updates[path] = f"{before}{SECTION_START}\n\n{body}\n\n{SECTION_END}{after}"
    for path, content in updates.items():
        with TemporaryDirectory(dir=docs_dir) as scratch:
            staged = Path(scratch) / path.name
            staged.write_text(content, encoding="utf-8")
            staged.chmod(path.stat().st_mode)
            staged.replace(path)
        print(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixed", type=Path, help="Expanded fixed-D0 archive")
    parser.add_argument("--routed", type=Path, help="Completed least-inflight batch")
    parser.add_argument("--offered", type=int, choices=range(1, 7), nargs="+",
                        help="Choose offered counts. Defaults to 1–6 for fixed D0 and 3 and 6 for routed")
    parser.add_argument("--output-dir", type=Path, help="Write standalone reports for transfer")
    parser.add_argument("--docs-dir", type=Path, help="Update the existing V3 Markdown files in this directory")
    parser.add_argument("--install-from", type=Path, help="Install previously rendered reports into --docs-dir")
    args = parser.parse_args()
    sources = {key: root for key, root in (("fixed-d0", args.fixed), ("least-inflight", args.routed)) if root}
    if args.install_from:
        if sources or args.output_dir or not args.docs_dir:
            parser.error("--install-from requires --docs-dir and cannot be combined with capture or output paths")
        try:
            files = {key: args.install_from / f"kv-pool-{key}-timeline-v3-trace.md" for key in POLICIES}
            reports = {key: path.read_text(encoding="utf-8") for key, path in files.items() if path.is_file()}
            if not reports:
                raise ValueError(f"No generated routing timelines in {args.install_from}")
            install_reports(args.docs_dir, reports)
        except (OSError, ValueError) as error:
            parser.exit(1, f"Cannot install routing timelines: {error}\n")
        return
    if not sources or not (args.output_dir or args.docs_dir):
        parser.error("Specify --fixed or --routed and an --output-dir or --docs-dir")
    offered = {key: set(args.offered or (range(1, 7) if key == "fixed-d0" else (3, 6))) for key in sources}
    reports = {key: [
        f"# KV pool concurrency V3 trace · {POLICIES[key]}", "",
        REPORT_FORMAT, "",
        "Choose a cache category, the number of offered conversations, and one conversation. "
        "Its turns appear together in order. Elapsed time starts at that turn's P scheduler arrival, "
        "as in Run 3 V3. Each row uses the copy counts at the recorded completion of that stage.", "",
        "`L` is the logical prompt block, `#` is its physical GPU slot, and `g` is the slot generation. "
        "One LMCache object is 16 block equivalents. Shared CPU and disk copies appear under the P "
        "columns. Disk events report matching objects on that server. A later disk write is included "
        "when an earlier successful store identifies the request unambiguously. "
        "Allocator rows show capacity evictions at the last receipt in a group. An arrow to the next "
        "generation means the trace confirms reuse of that slot. Capacity waits appear below each table.", "",
    ] for key in sources}
    try:
        for mode in reversed(MODES):
            for topology in reversed(TOPOLOGIES):
                cache_label = "Shared" if topology == "shared_engine" else "Per-engine"
                for sections in reports.values():
                    sections.append(f"## {mode.capitalize()} · {cache_label} LMCache")
                for count in sorted(set().union(*offered.values()), reverse=True):
                    name = f"pool2-n{count}-{mode}-{topology}"
                    arms = {key: open_arm(root, name, POLICIES[key], count)
                            for key, root in sources.items() if count in offered[key]}
                    if len(arms) == 2:
                        fixed, routed = arms["fixed-d0"], arms["least-inflight"]
                        if fixed[3] != routed[3] or fixed[1]["fixture_sha256"] != routed[1]["fixture_sha256"]:
                            raise ValueError(f"Frozen prompts differ for {name}")
                    for key, arm in arms.items():
                        reports[key].append(render_arm(arm))
        rendered = {key: "\n\n".join(sections) + "\n" for key, sections in reports.items()}
        if args.output_dir:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            for key, report in rendered.items():
                path = args.output_dir / f"kv-pool-{key}-timeline-v3-trace.md"
                path.write_text(report, encoding="utf-8")
                print(path)
        if args.docs_dir:
            install_reports(args.docs_dir, rendered)
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Cannot render routing timelines: {error}\n")


if __name__ == "__main__":
    main()
