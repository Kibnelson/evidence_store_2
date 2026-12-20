#!/usr/bin/env python3
"""Render verified per-engine LMCache MP concurrent PD results as Markdown."""

import argparse
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import quote


COHORTS = (5, 10, 20)
CONTEXT = ("model", "model_revision", "layout", "max_model_len", "cohort_sha256")
NIXL_COUNTERS = ("transfers", "bytes", "failures")
STORAGE_MODES = ("memory", "independent-l2", "shared-l2")
STORAGE_DESCRIPTIONS = {
    "memory": "Each server uses its own DRAM cache.",
    "independent-l2": "Each server uses its own DRAM cache and filesystem L2 directory.",
    "shared-l2": "Each server uses its own DRAM cache and all four use one filesystem L2 directory.",
}
L2_COUNTER_COLUMNS = (
    ("L2 chunks resolved by store", "store_chunks_completed"),
    ("L2 write samples", "store_io_samples"),
    ("L2 chunks read into DRAM", "prefetch_chunks_loaded"),
    ("L2 lookup hit tokens", "lookup_hit_tokens"),
)
MP_COUNTER_COLUMNS = (
    ("Store samples", "store_requests_completed"),
    ("Chunks loaded to GPU", "chunks_loaded_to_gpu"),
    ("Lookups", "lookup_requests"),
    ("Lookup tokens requested", "lookup_requested_tokens"),
    ("Lookup tokens hit", "lookup_hit_tokens"),
    ("Chunks written to CPU", "chunks_written_to_cpu"),
    ("Chunks evicted from CPU", "chunks_evicted_from_cpu"),
)
MP_COUNTERS = tuple(key for _, key in MP_COUNTER_COLUMNS) + (
    "store_requests_submitted", "store_requests_finished", "retrieve_requests_submitted", "retrieve_requests_finished",
)
GAUGES = (
    ("Running", "vllm:num_requests_running"),
    ("Waiting", "vllm:num_requests_waiting"),
    ("Capacity wait", 'vllm:num_requests_waiting_by_reason{reason="capacity"}'),
    ("Deferred", 'vllm:num_requests_waiting_by_reason{reason="deferred"}'),
    ("KV fetch queued", 'vllm:num_requests_kv_fetch_by_stage{stage="waiting_to_start"}'),
    ("KV fetch in progress", 'vllm:num_requests_kv_fetch_by_stage{stage="in_progress"}'),
    ("KV fetch complete, waiting", 'vllm:num_requests_kv_fetch_by_stage{stage="completed_waiting"}'),
    ("GPU KV use", "vllm:kv_cache_usage_perc"),
)
MP_GAUGES = ("lmcache_mp_l1_memory_usage_bytes", "lmcache_mp_l1_usage_ratio")
ENGINE_COUNTERS = ("local_prefix_tokens", "external_prefix_tokens", "queue_samples", "ttft_samples")
ENGINE_SUMS = ("queue_seconds_sum", "ttft_seconds_sum")


def read_summary(path):
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(summary, dict):
            raise ValueError("expected a JSON object")
        return summary
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def require_count(value, name, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def require_sha256(value, name):
    if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
        raise ValueError(f"{name} must be a SHA-256 digest")


def require_number(value, name):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, nonnegative number")


def topology(summary):
    prefillers = require_count(summary.get("num_prefillers", 1), "num_prefillers", 1)
    decoders = require_count(summary.get("num_decoders", 1), "num_decoders", 1)
    if prefillers != 1 or decoders not in (1, 3):
        raise ValueError("expected one prefill worker and one or three decode workers")
    routing = summary.get("routing_policy", "single" if decoders == 1 else None)
    if not isinstance(routing, str) or not routing:
        raise ValueError("expected a decode routing policy")
    if decoders == 1 and routing == "round-robin":
        routing = "single"
    return prefillers, decoders, routing


def workers(summary):
    _, decoders, _ = topology(summary)
    roles = [("prefill", "P")]
    if decoders == 1:
        return roles + [("decode", "D")]
    return roles + [(f"decode{i}", f"D{i}") for i in range(decoders)]


def ordered_receipts(summary):
    return [
        (row["conversation_id"], [
            (turn["turn"], turn["prompt_tokens"], turn["prompt_sha256"])
            for turn in row["turns"]
        ])
        for row in summary["conversations"]
    ]


def storage_mode(summary):
    mode = summary.get("storage_mode", "memory")
    if mode not in STORAGE_MODES:
        raise ValueError(f"unknown per-engine MP storage mode {mode!r}")
    return mode


def validate_run(path, summary, cohort, *, per_engine_mp):
    try:
        deployment = "mp_per_engine" if per_engine_mp else "nixl"
        if summary.get("deployment", "nixl") != deployment:
            raise ValueError(f"expected a {deployment} deployment receipt")
        worker_roles = workers(summary)
        if per_engine_mp and topology(summary) != (1, 3, "round-robin"):
            raise ValueError("expected 1P/3D with round-robin routing for per-engine LMCache MP")
        for field in CONTEXT[:3]:
            if not isinstance(summary[field], str) or not summary[field]:
                raise ValueError(f"{field} must be a nonempty string")
        context_length = require_count(summary["max_model_len"], "max_model_len", 1)
        require_sha256(summary["cohort_sha256"], "cohort_sha256")
        for field in ("concurrent_conversations", "conversations_verified"):
            if require_count(summary[field], field) != cohort:
                raise ValueError(f"{field} must equal {cohort}")

        receipts = ordered_receipts(summary)
        if len(receipts) != cohort:
            raise ValueError(f"expected {cohort} conversation receipts")
        identifiers = [identifier for identifier, _ in receipts]
        if any(not isinstance(identifier, str) or not identifier for identifier in identifiers):
            raise ValueError("conversation IDs must be nonempty strings")
        if len(set(identifiers)) != cohort:
            raise ValueError("conversation IDs are duplicated")
        for identifier, turns in receipts:
            if not turns:
                raise ValueError(f"conversation {identifier} has no turn receipts")
            for expected, (turn, tokens, digest) in enumerate(turns, 1):
                if require_count(turn, "turn number", 1) != expected:
                    raise ValueError(f"conversation {identifier} turns are out of order")
                if require_count(tokens, "prompt_tokens", 1) > context_length:
                    raise ValueError(f"conversation {identifier} exceeds the context length")
                require_sha256(digest, "prompt_sha256")
        if require_count(summary["turns_verified"], "turns_verified") != sum(
            len(turns) for _, turns in receipts
        ):
            raise ValueError("turns_verified differs from the turn receipt count")

        counters = summary["run_nixl_delta"]
        for name in NIXL_COUNTERS:
            require_count(counters[name], f"run_nixl_delta.{name}")
        decoders = {worker for worker, _ in worker_roles[1:]}
        if len(decoders) > 1 or "decoder_nixl_delta" in summary:
            decoder_nixl = summary["decoder_nixl_delta"]
            if decoder_nixl.keys() != decoders:
                raise ValueError("decoder NIXL receipt keys differ from the configured workers")
            for name in NIXL_COUNTERS:
                total = sum(require_count(decoder_nixl[role][name], f"{role} NIXL {name}") for role in decoders)
                if total != counters[name]:
                    raise ValueError(f"decoder NIXL {name} sum differs from the replay total")
        if len(decoders) > 1 or "decoder_completed_requests" in summary:
            completions = summary["decoder_completed_requests"]
            if completions.keys() != decoders:
                raise ValueError("decoder completion receipt keys differ from the configured workers")
            total = sum(require_count(completions[role], f"{role} completed requests") for role in decoders)
            if total != summary["turns_verified"]:
                raise ValueError("native decoder completions differ from the verified turn count")
        if per_engine_mp:
            for field, expected in (("lmcache_cpu_capacity_gib", 8),
                                    ("lmcache_cpu_capacity_gib_per_cache", 2),
                                    ("lmcache_chunk_tokens", 256)):
                if require_count(summary[field], field) != expected:
                    raise ValueError(f"{field} must equal {expected}")
            caches = summary["lmcache_delta_by_worker"]
            if caches.keys() != {role for role, _ in worker_roles}:
                raise ValueError("LMCache receipt keys differ from the configured workers")
            for role, deltas in caches.items():
                for name in MP_COUNTERS:
                    require_count(deltas[name], f"LMCache {role} delta {name}")
                cache_gauges = summary["peak_native_gauges"][f"lmcache_{role}"]
                require_number(cache_gauges[MP_GAUGES[0]], f"LMCache {role} peak {MP_GAUGES[0]}")
                if MP_GAUGES[1] in cache_gauges:
                    require_number(cache_gauges[MP_GAUGES[1]], f"LMCache {role} peak {MP_GAUGES[1]}")
            if type(summary["lmcache_transfers_drained"]) is not bool:
                raise ValueError("lmcache_transfers_drained must be a Boolean")
            mode = storage_mode(summary)
            if "storage_mode" in summary or "l2_delta_by_worker" in summary:
                l2_caches = summary["l2_delta_by_worker"]
                if l2_caches.keys() != caches.keys():
                    raise ValueError("L2 receipt keys differ from the configured workers")
                for role, deltas in l2_caches.items():
                    for _, name in L2_COUNTER_COLUMNS:
                        value = require_count(deltas[name], f"LMCache {role} delta {name}")
                        if mode == "memory" and value:
                            raise ValueError(f"memory mode recorded L2 activity from LMCache {role}")
                usage = summary["l2_disk_usage"]
                expected_dirs = {"memory": 0, "independent-l2": len(worker_roles), "shared-l2": 1}
                if len(usage) != expected_dirs[mode]:
                    raise ValueError(f"disk usage directory count differs from storage mode {mode}")
                for directory, observed in usage.items():
                    if not Path(directory).is_absolute():
                        raise ValueError(f"expected absolute L2 usage path, got {directory!r}")
                    for field in ("files", "bytes"):
                        require_count(observed[field], f"L2 usage {field} in {directory}")
        for worker, _ in worker_roles:
            gauges = summary["peak_native_gauges"][worker]
            for _, key in GAUGES:
                value = gauges.get(key)
                if value is not None:
                    require_number(value, f"{worker} peak {key}")
            metrics = summary.get("engine_metrics_delta", {}).get(worker, {})
            for name in ENGINE_COUNTERS:
                value = metrics.get(name)
                if value is not None:
                    require_number(value, f"{worker} delta {name}")
                    if value % 1:
                        raise ValueError(f"{worker} delta {name} must be a whole number")
            for name in ENGINE_SUMS:
                if metrics.get(name) is not None:
                    require_number(metrics[name], f"{worker} delta {name}")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return receipts


def collect_campaign(root, cohorts, mode):
    selected = {}
    paths = [(path, None) for path in sorted(root.glob("results.*/pd/summary.json"))]
    if mode == "NIXL-only":
        for cohort in cohorts:
            path = root / f"{cohort:02d}-conversations/summary.json"
            if path.is_file():
                paths.append((path, cohort))
    for path, archived_count in paths:
        summary = read_summary(path)
        if "concurrent_conversations" not in summary and archived_count is None:
            # The serial PD smoke publishes a separate receipt in the same layout.
            continue
        cohort = require_count(summary.get("concurrent_conversations"),
                               f"{path}: concurrent_conversations", 1)
        if archived_count is not None and cohort != archived_count:
            raise ValueError(f"{path}: expected the archived {archived_count}-conversation receipt")
        if cohort in cohorts:
            if cohort in selected:
                raise ValueError(f"multiple {mode} results for {cohort} conversations: "
                                 f"{selected[cohort][0]} and {path}")
            selected[cohort] = (path, summary)
    missing = sorted(set(cohorts) - selected.keys())
    if missing:
        raise ValueError(f"{root}: missing {mode} summaries for {', '.join(map(str, missing))} conversations")
    return {cohort: selected[cohort] for cohort in cohorts}


def validate_context(reference, candidate, path):
    different = [key for key in CONTEXT if reference[key] != candidate[key]]
    if different:
        raise ValueError(f"{path}: replay context differs in {', '.join(different)}")
    if topology(reference) != topology(candidate):
        raise ValueError(f"{path}: worker topology or routing differs from per-engine LMCache MP")


def collect_nixl(root, mp):
    selected = collect_campaign(root, mp, "NIXL-only")
    for cohort, (path, summary) in selected.items():
        _, reference = mp[cohort]
        receipts = validate_run(path, summary, cohort, per_engine_mp=False)
        validate_context(reference, summary, path)
        if receipts != ordered_receipts(reference):
            raise ValueError(f"{path}: ordered conversation and prompt receipts differ from MP")
    return selected


def collect_mp(root, counts):
    campaign = collect_campaign(root, counts, "MP")
    largest = max(counts)
    reference_path, reference = campaign[largest]
    all_receipts = validate_run(reference_path, reference, largest, per_engine_mp=True)
    for cohort, (path, summary) in campaign.items():
        if cohort == largest:
            continue
        receipts = validate_run(path, summary, cohort, per_engine_mp=True)
        validate_context(reference, summary, path)
        if summary.get("router") != reference.get("router"):
            raise ValueError(f"{path}: router differs from {reference_path}")
        if storage_mode(summary) != storage_mode(reference):
            raise ValueError(f"{path}: storage mode differs from {reference_path}")
        if receipts != all_receipts[:cohort]:
            raise ValueError(f"{path}: ordered prompt receipts are not a prefix of {reference_path}")
    return campaign


def collect_storage_comparisons(roots, mp):
    modes = {storage_mode(next(iter(mp.values()))[1]): mp}
    for root in roots:
        campaign = collect_mp(root, mp)
        mode = storage_mode(next(iter(campaign.values()))[1])
        if mode in modes:
            raise ValueError(f"{root}: duplicate storage mode {mode}")
        for cohort, (path, summary) in campaign.items():
            _, reference = mp[cohort]
            validate_context(reference, summary, path)
            if summary.get("router") != reference.get("router"):
                raise ValueError(f"{path}: router differs from the reference campaign")
            if summary.get("gpu_memory_utilization") != reference.get("gpu_memory_utilization"):
                raise ValueError(f"{path}: GPU memory setting differs from the reference campaign")
            if ordered_receipts(summary) != ordered_receipts(reference):
                raise ValueError(f"{path}: ordered conversation and prompt receipts differ from the reference campaign")
        modes[mode] = campaign
    return modes


def link(label, path, output):
    target = quote(os.path.relpath(path, output.parent), safe="/")
    return f"[{label}]({target})"


def table(headers, rows):
    return [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def native_rows(runs, mode):
    for cohort, (_, summary) in runs.items():
        for worker, label in workers(summary):
            gauges = summary["peak_native_gauges"][worker]
            values = []
            for _, key in GAUGES:
                value = gauges.get(key)
                if value is None:
                    values.append("Unavailable")
                elif key == "vllm:kv_cache_usage_perc":
                    values.append(f"{value:.1%}")
                else:
                    values.append(f"{value:g}")
            yield [cohort, mode, label, *values]


def count(value):
    return "Unavailable" if value is None else f"{int(value):,}"


def mean_ms(metrics, metric):
    total, samples = metrics.get(f"{metric}_seconds_sum"), metrics.get(f"{metric}_samples")
    if total is None or not samples:
        return "Unavailable"
    return f"{total * 1_000 / samples:,.1f} ({int(samples):,})"


def disk_usage(summary):
    directories = summary.get("l2_disk_usage", {}).values()
    return tuple(sum(directory[field] for directory in directories) for field in ("files", "bytes"))


def render(output, mp, nixl, *, storage_comparisons=None):
    reference = next(iter(mp.values()))[1]
    _, decoders, routing = topology(reference)
    mode = storage_mode(reference)
    router = reference.get("router")
    router_label = f"`{router['implementation']}=={router['version']}`" if router else "the upstream example proxy"
    lines = [
        "# Concurrent PD with per-engine LMCache MP",
        "",
        "The replay starts the selected conversations together and sends each conversation's turns in order.",
        f"One prefill worker and {decoders} decode workers use {routing} routing through {router_label}. "
        f"Each worker has its own {reference['lmcache_cpu_capacity_gib_per_cache']} GiB LMCache CPU cache "
        f"with {reference['lmcache_chunk_tokens']}-token chunks. Total cache capacity is "
        f"{reference['lmcache_cpu_capacity_gib']} GiB. Each server serves only its own engine.",
        f"Storage mode `{mode}`. {STORAGE_DESCRIPTIONS[mode]}",
        f"Model `{reference['model']}` at revision `{reference['model_revision']}`. "
        f"Layout `{reference['layout']}` and context limit {reference['max_model_len']:,} tokens.",
        f"Frozen cohort SHA-256 `{reference['cohort_sha256']}`.",
        "",
        "## Concurrent PD",
        "",
    ]
    if any(summary.get("router") != router for _, summary in nixl.values()):
        lines.extend(["The NIXL-only comparison uses a different router implementation or version. "
                      "The comparison includes routing differences alongside cache differences.", ""])
    headers = ["Conversations", "Verified turns", "Prompt tokens", "NIXL transfers", "NIXL GiB",
               "NIXL failures", "Cache transfers drained"]
    rows = []
    for cohort, (path, summary) in mp.items():
        counters = summary["run_nixl_delta"]
        prompt_tokens = sum(tokens for _, turns in ordered_receipts(summary) for _, tokens, _ in turns)
        rows.append([
            link(cohort, path, output), summary["turns_verified"], f"{prompt_tokens:,}",
            counters["transfers"], f"{counters['bytes'] / 2**30:.2f}", counters["failures"],
            "Yes" if summary["lmcache_transfers_drained"] else "Pending at final scrape",
        ])
    lines.extend(table(headers, rows))
    decoder_rows = []
    for deployment, campaign in (("Per-engine MP", mp), ("NIXL only", nixl)):
        for cohort, (_, summary) in campaign.items():
            if "decoder_nixl_delta" not in summary:
                continue
            completions = summary.get("decoder_completed_requests", {})
            for role, label in workers(summary)[1:]:
                counters = summary["decoder_nixl_delta"][role]
                decoder_rows.append([
                    cohort, deployment, label, count(completions.get(role)), counters["transfers"],
                    f"{counters['bytes']:,}", counters["failures"],
                ])
    if decoder_rows:
        lines.extend(["## Decode routing and NIXL by worker", ""])
        lines.extend(table([
            "Conversations", "Deployment", "Decoder", "Completed requests", "NIXL transfers", "NIXL bytes",
            "NIXL failures",
        ], decoder_rows))
    lines.extend([
        "The PD replay uses both NIXL and LMCacheMP through vLLM's MultiConnector. "
        "NIXL totals come from decoder counter deltas.",
        "",
        "## LMCache activity by engine",
        "",
        "Each row comes from that worker's LMCache server. A lookup hit records availability "
        "in its CPU cache. The GPU load counter records completed restores. "
        "Store samples count completed transfers with measured payload. CPU writes and GPU loads count chunks.",
        "",
    ])
    rows = []
    for cohort, (_, summary) in mp.items():
        for role, label in workers(summary):
            counters = summary["lmcache_delta_by_worker"][role]
            gauges = summary["peak_native_gauges"][f"lmcache_{role}"]
            peak_ratio = gauges.get(MP_GAUGES[1])
            rows.append([
                cohort, label, *(count(counters[key]) for _, key in MP_COUNTER_COLUMNS),
                f"{gauges[MP_GAUGES[0]] / 2**30:.2f}",
                "Unavailable" if peak_ratio is None else f"{peak_ratio:.1%}",
            ])
    lines.extend(table([
        "Conversations", "Worker", *(label for label, _ in MP_COUNTER_COLUMNS), "Peak CPU GiB", "Peak CPU use",
    ], rows))
    if mode != "memory":
        lines.extend([
            "## Filesystem L2 activity by engine",
            "",
            "Completed stores can include chunks already present on disk. A write sample records an L2 "
            "store task that wrote bytes. L2 reads fill the server's DRAM cache. GPU restores are reported above.",
            "",
        ])
        lines.extend(table(["Conversations", "Worker", *(label for label, _ in L2_COUNTER_COLUMNS)], [
            (cohort, label, *(count(summary["l2_delta_by_worker"][role][key]) for _, key in L2_COUNTER_COLUMNS))
            for cohort, (_, summary) in mp.items() for role, label in workers(summary)
        ]))
        lines.extend([
            "## Filesystem L2 footprint",
            "",
            "File counts and logical sizes include each L2 directory once after the replay. "
            "The observation is taken before any separate smoke probe.",
            "",
        ])
        lines.extend(table(["Conversations", "L2 data files", "Logical L2 GiB"], [
            (cohort, count(files), f"{bytes_on_disk / 2**30:.3f}")
            for cohort, (_, summary) in mp.items() for files, bytes_on_disk in [disk_usage(summary)]
        ]))

    if storage_comparisons:
        lines.extend([
            "## Matched storage-mode comparison",
            "",
            "The router, GPU memory setting, topology, model revision, context limit, and ordered prompts match. "
            "Each row sums the worker counters for one run.",
            "",
        ])
        rows = []
        for cohort in mp:
            for compared in STORAGE_MODES:
                if compared not in storage_comparisons:
                    continue
                path, summary = storage_comparisons[compared][cohort]
                l2_caches = summary.get("l2_delta_by_worker", {})
                files, bytes_on_disk = disk_usage(summary)
                rows.append([
                    link(cohort, path, output), compared, summary["turns_verified"],
                    *(count(sum(deltas[key] for deltas in l2_caches.values())) for _, key in L2_COUNTER_COLUMNS),
                    count(sum(deltas["chunks_loaded_to_gpu"] for deltas in summary["lmcache_delta_by_worker"].values())),
                    count(files), f"{bytes_on_disk / 2**30:.3f}",
                    f"{summary['run_nixl_delta']['bytes'] / 2**30:.2f}",
                    "Yes" if summary["lmcache_transfers_drained"] else "Pending at final scrape",
                ])
        lines.extend(table([
            "Conversations", "Storage mode", "Verified turns", *(label for label, _ in L2_COUNTER_COLUMNS),
            "LMCache chunks loaded to GPU", "L2 data files", "Logical L2 GiB", "NIXL GiB", "Cache transfers drained",
        ], rows))

    if nixl:
        lines.extend([
            "## Matched NIXL-only replay",
            "",
            "For each row, the cohort SHA-256, ordered prompt receipts, model revision, layout, and "
            "context limit match across deployments, along with the topology and decode routing. "
            "A negative byte change means the per-engine MP run "
            "transferred fewer bytes over NIXL.",
            "",
        ])
        rows = []
        for cohort, (path, summary) in nixl.items():
            baseline = summary["run_nixl_delta"]
            per_engine = mp[cohort][1]["run_nixl_delta"]
            delta_bytes = per_engine["bytes"] - baseline["bytes"]
            rows.append([
                link(cohort, path, output), baseline["transfers"], per_engine["transfers"],
                f"{baseline['bytes'] / 2**30:.2f}", f"{per_engine['bytes'] / 2**30:.2f}",
                f"{delta_bytes:+,}" if delta_bytes else "0",
                baseline["failures"], per_engine["failures"],
            ])
        lines.extend(table([
            "Conversations", "NIXL-only transfers", "Per-engine MP transfers", "NIXL-only GiB",
            "Per-engine MP NIXL GiB", "Byte change", "NIXL-only failures", "Per-engine MP failures",
        ], rows))

    lines.extend([
        "## Peak sampled worker gauges",
        "",
        "Each cell is the highest sampled value for that gauge. Peaks in a row can come from different scrapes.",
        "",
    ])
    lines.extend(table(["Conversations", "Deployment", "Worker", *(label for label, _ in GAUGES)],
                       [*native_rows(mp, "Per-engine MP"), *native_rows(nixl, "NIXL only")]))

    if any(summary.get("engine_metrics_delta") for _, summary in mp.values()):
        lines.extend([
            "## Per-engine MP worker prefix and latency counters",
            "",
            "Means use each worker's native histogram sum and sample-count deltas. The sample count "
            "appears in parentheses. TTFT starts when the request arrives at that worker.",
            "",
        ])
        rows = []
        for cohort, (_, summary) in mp.items():
            for worker, label in workers(summary):
                metrics = summary.get("engine_metrics_delta", {}).get(worker, {})
                rows.append([
                    cohort, label, count(metrics.get("local_prefix_tokens")),
                    count(metrics.get("external_prefix_tokens")),
                    mean_ms(metrics, "queue"), mean_ms(metrics, "ttft"),
                ])
        lines.extend(table([
            "Conversations", "Worker", "Local prefix tokens", "External prefix tokens",
            "Mean queue (ms) · samples", "Mean TTFT (ms) · samples",
        ], rows))

    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mp_results", type=Path, help="directory containing results.*/pd/summary.json")
    parser.add_argument("--output", type=Path, required=True, help="output Markdown file")
    parser.add_argument("--cohorts", type=int, nargs="+", choices=COHORTS, default=COHORTS,
                        help="conversation counts to report (default: 5 10 20)")
    parser.add_argument("--nixl", type=Path, help="NIXL-only campaign or published archive directory")
    parser.add_argument("--compare-storage", action="append", type=Path, default=[],
                        help="another per-engine MP campaign with a different storage mode (repeatable)")
    args = parser.parse_args()
    cohorts = sorted(set(args.cohorts))
    try:
        mp = collect_mp(args.mp_results, cohorts)
        nixl = collect_nixl(args.nixl, mp) if args.nixl else {}
        comparisons = collect_storage_comparisons(args.compare_storage, mp) if args.compare_storage else None
        markdown = render(args.output, mp, nixl, storage_comparisons=comparisons)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown, encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Per-engine LMCache MP report failed: {error}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
