#!/usr/bin/env python3
"""Render verified shared LMCache MP concurrent PD results as Markdown."""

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
MP_COUNTERS = ("store_requests_completed", "chunks_loaded_to_gpu")
MP_OPTIONAL_COUNTERS = ("lookup_requests", "lookup_requested_tokens", "lookup_hit_tokens",
                        "chunks_written_to_cpu", "chunks_evicted_from_cpu")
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


def validate_run(path, summary, cohort, *, shared_mp):
    try:
        deployment = "mp" if shared_mp else "nixl"
        if summary.get("deployment", deployment) != deployment:
            raise ValueError(f"expected a {deployment} deployment receipt")
        if "router" in summary:
            router = summary["router"]
            if (router["implementation"] != "vllm-router"
                    or not isinstance(router["version"], str) or not router["version"]):
                raise ValueError("expected a versioned vLLM Router receipt")
        worker_roles = workers(summary)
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
        if shared_mp:
            counters = summary["shared_lmcache_delta"]
            for name in MP_COUNTERS:
                require_count(counters[name], f"shared_lmcache_delta.{name}")
            for name in MP_OPTIONAL_COUNTERS:
                if counters.get(name) is not None:
                    require_count(counters[name], f"shared_lmcache_delta.{name}")
            cache_gauges = summary["peak_native_gauges"].get("lmcache", {})
            for name in MP_GAUGES:
                if cache_gauges.get(name) is not None:
                    require_number(cache_gauges[name], f"LMCache peak {name}")
            for role, deltas in summary.get("shared_lmcache_worker_delta", {}).items():
                for name in MP_COUNTERS:
                    require_count(deltas[name], f"LMCache {role} delta {name}")
            if "lmcache_transfers_drained" in summary and type(summary["lmcache_transfers_drained"]) is not bool:
                raise ValueError("lmcache_transfers_drained must be a Boolean")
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
        raise ValueError(f"{path}: worker topology or routing differs from shared MP")


def collect_nixl(root, mp):
    selected = collect_campaign(root, mp, "NIXL-only")
    for cohort, (path, summary) in selected.items():
        _, reference = mp[cohort]
        receipts = validate_run(path, summary, cohort, shared_mp=False)
        validate_context(reference, summary, path)
        if receipts != ordered_receipts(reference):
            raise ValueError(f"{path}: ordered conversation and prompt receipts differ from MP")
    return selected


def validate_probe(path, summary, reference):
    try:
        for field in CONTEXT[:3]:
            if summary[field] != reference[field]:
                raise ValueError(f"cache probe {field} differs from concurrent PD")
        identifier = summary["conversation_id"]
        tokens = require_count(summary["prompt_tokens"], "probe prompt_tokens", 1)
        digest = summary["prompt_sha256"]
        require_sha256(digest, "probe prompt_sha256")
        if (identifier, [(1, tokens, digest)]) not in [
            (conversation, turns[:1]) for conversation, turns in ordered_receipts(reference)
        ]:
            raise ValueError("cache probe prompt does not match a concurrent cohort first turn")
        if summary["output_token_ids_match"] is not True:
            raise ValueError("cache probe did not verify matching output token IDs")
        require_count(summary["completed_seed_stores"], "completed_seed_stores", 1)
        require_count(summary["chunks_restored_to_reuse_gpu"], "chunks_restored_to_reuse_gpu", 1)
        reuse = summary["reuse_cached_token_stats"]
        require_count(reuse["num_lmcache_extra_cached_tokens"], "num_lmcache_extra_cached_tokens", 1)
        if (summary["seed_cached_token_stats"]["num_vllm_cached_tokens"],
            summary["seed_cached_token_stats"]["num_lmcache_cached_tokens"],
            reuse["num_vllm_cached_tokens"]) != (0, 0, 0):
            raise ValueError("cache probe did not verify cold seed and reuse GPUs")
        if "chunks_loaded_from_peer" in summary:
            raise ValueError("expected the shared LMCache MP probe")
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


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


def render(output, mp, nixl, probe):
    reference = next(iter(mp.values()))[1]
    _, decoders, routing = topology(reference)
    router = reference.get("router")
    router_label = f"`{router['implementation']}=={router['version']}`" if router else "vLLM's example proxy"
    lines = [
        "# Concurrent PD with shared LMCache MP",
        "",
        "The replay starts the selected conversations together and sends each conversation's turns in order.",
        f"One prefill worker and {decoders} decode {'worker' if decoders == 1 else 'workers'} use "
        f"{routing} decode routing through {router_label} and share a single 8 GiB LMCache server.",
        f"Model `{reference['model']}` at revision `{reference['model_revision']}`. "
        f"Layout `{reference['layout']}` and context limit {reference['max_model_len']:,} tokens.",
        f"Frozen cohort SHA-256 `{reference['cohort_sha256']}`.",
        "",
        "## Concurrent PD",
        "",
    ]
    if any(summary.get("router") != router for _, summary in nixl.values()):
        lines.extend(["The NIXL-only comparison includes a change in router implementation or version "
                      "alongside the cache changes.", ""])
    headers = ["Conversations", "Verified turns", "Prompt tokens", "NIXL transfers", "NIXL GiB",
               "NIXL failures"]
    rows = []
    for cohort, (path, summary) in mp.items():
        counters = summary["run_nixl_delta"]
        prompt_tokens = sum(tokens for _, turns in ordered_receipts(summary) for _, tokens, _ in turns)
        rows.append([
            link(cohort, path, output), summary["turns_verified"], f"{prompt_tokens:,}",
            counters["transfers"], f"{counters['bytes'] / 2**30:.2f}", counters["failures"],
        ])
    lines.extend(table(headers, rows))
    decoder_rows = []
    for mode, campaign in (("Shared MP", mp), ("NIXL only", nixl)):
        for cohort, (_, summary) in campaign.items():
            if "decoder_nixl_delta" not in summary:
                continue
            completions = summary.get("decoder_completed_requests", {})
            for role, label in workers(summary)[1:]:
                counters = summary["decoder_nixl_delta"][role]
                decoder_rows.append([
                    cohort, mode, label, count(completions.get(role)), counters["transfers"],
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
        "## Shared LMCache server",
        "",
        "These native counter deltas aggregate the activity of all workers. Cache lookups can occur "
        "alongside NIXL handoff. Store samples count completed transfers with measured payload. "
        "CPU writes and GPU loads count chunks.",
        "",
    ])
    rows = []
    for cohort, (_, summary) in mp.items():
        counters = summary["shared_lmcache_delta"]
        gauges = summary["peak_native_gauges"].get("lmcache", {})
        peak_bytes, peak_ratio = (gauges.get(key) for key in MP_GAUGES)
        drained = summary.get("lmcache_transfers_drained")
        rows.append([
            cohort, *(count(counters.get(key)) for key in (*MP_COUNTERS, *MP_OPTIONAL_COUNTERS)),
            "Unavailable" if peak_bytes is None else f"{peak_bytes / 2**30:.2f}",
            "Unavailable" if peak_ratio is None else f"{peak_ratio:.1%}",
            {True: "Yes", False: "Pending at final scrape", None: "Unavailable"}[drained],
        ])
    lines.extend(table([
        "Conversations", "Store samples", "Chunks loaded to GPU", "Lookups", "Lookup tokens requested",
        "Lookup tokens hit", "Chunks written to CPU", "Chunks evicted from CPU", "Peak CPU GiB", "Peak CPU use",
        "Transfers drained",
    ], rows))

    if any(summary.get("shared_lmcache_worker_delta") for _, summary in mp.values()):
        lines.extend([
            "### Shared-server transfers by worker",
            "",
            "Worker attribution joins native exporter IDs to vLLM startup logs. "
            "The shared-server totals above also include traffic with no matched worker ID.",
            "",
        ])
        rows = []
        for cohort, (_, summary) in mp.items():
            deltas = summary.get("shared_lmcache_worker_delta", {})
            for role, label in [*workers(summary), ("unattributed", "Unattributed")]:
                worker = deltas.get(role, {})
                rows.append([cohort, label, *(count(worker.get(key)) for key in MP_COUNTERS)])
        lines.extend(table(["Conversations", "Worker", "Store samples", "Chunks loaded to GPU"], rows))

    if nixl:
        lines.extend([
            "## Matched NIXL-only replay",
            "",
            "For each row, the cohort SHA-256, ordered prompt receipts, model revision, layout, and "
            "context limit match across deployments, along with the topology and decode routing. "
            "A negative byte change means the shared MP run "
            "transferred fewer bytes over NIXL.",
            "",
        ])
        rows = []
        for cohort, (path, summary) in nixl.items():
            baseline = summary["run_nixl_delta"]
            shared = mp[cohort][1]["run_nixl_delta"]
            delta_bytes = shared["bytes"] - baseline["bytes"]
            rows.append([
                link(cohort, path, output), baseline["transfers"], shared["transfers"],
                f"{baseline['bytes'] / 2**30:.2f}", f"{shared['bytes'] / 2**30:.2f}",
                f"{delta_bytes:+,}" if delta_bytes else "0",
                baseline["failures"], shared["failures"],
            ])
        lines.extend(table([
            "Conversations", "NIXL-only transfers", "Shared MP transfers", "NIXL-only GiB",
            "Shared MP NIXL GiB", "Byte change", "NIXL-only failures", "Shared MP failures",
        ], rows))

    lines.extend([
        "## Peak sampled worker gauges",
        "",
        "Each cell is the highest sampled value for that gauge. Peaks in a row can come from different scrapes.",
        "",
    ])
    lines.extend(table(["Conversations", "Deployment", "Worker", *(label for label, _ in GAUGES)],
                       [*native_rows(mp, "Shared MP"), *native_rows(nixl, "NIXL only")]))

    if any(summary.get("engine_metrics_delta") for _, summary in mp.values()):
        lines.extend([
            "## Shared MP worker prefix and latency counters",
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

    if probe:
        path, summary = probe
        reuse = summary["reuse_cached_token_stats"]
        decoder = workers(reference)[1][1]
        lines.extend([
            "## Direct shared-cache smoke probe",
            "",
            f"The probe sent one prompt directly to P and repeated it on the cold {decoder} GPU. "
            "The concurrent PD runs used the proxy and have their own counters.",
            "",
        ])
        lines.extend(table([
            "Evidence", "Prompt tokens", "Completed seed stores", "Extra LMCache tokens at decode",
            "Chunks restored to decode GPU", "Matching output token IDs",
        ], [[
            link("Probe summary", path, output), summary["prompt_tokens"],
            summary["completed_seed_stores"], reuse["num_lmcache_extra_cached_tokens"],
            summary["chunks_restored_to_reuse_gpu"], "Yes",
        ]]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mp_results", type=Path, help="directory containing results.*/pd/summary.json")
    parser.add_argument("--output", type=Path, required=True, help="output Markdown file")
    parser.add_argument("--cohorts", type=int, nargs="+", choices=COHORTS, default=COHORTS,
                        help="conversation counts to report (default: 5 10 20)")
    parser.add_argument("--nixl", type=Path, help="NIXL-only campaign or published archive directory")
    parser.add_argument("--cache-probe", type=Path, help="direct smoke cache-probe/summary.json")
    args = parser.parse_args()
    cohorts = sorted(set(args.cohorts))
    try:
        mp = collect_campaign(args.mp_results, cohorts, "MP")
        reference_path, reference = mp[cohorts[-1]]
        all_receipts = validate_run(reference_path, reference, cohorts[-1], shared_mp=True)
        for cohort in cohorts[:-1]:
            path, summary = mp[cohort]
            receipts = validate_run(path, summary, cohort, shared_mp=True)
            validate_context(reference, summary, path)
            if summary.get("router") != reference.get("router"):
                raise ValueError(f"{path}: router differs from {reference_path}")
            if receipts != all_receipts[:cohort]:
                raise ValueError(f"{path}: ordered prompt receipts are not a prefix of {reference_path}")
        nixl = collect_nixl(args.nixl, mp) if args.nixl else {}
        probe = None
        if args.cache_probe:
            summary = read_summary(args.cache_probe)
            validate_probe(args.cache_probe, summary, reference)
            probe = args.cache_probe, summary
        markdown = render(args.output, mp, nixl, probe)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(markdown, encoding="utf-8")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Shared LMCache MP report failed: {error}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
