#!/usr/bin/env python3
"""Report concurrent LMCache P2P runs and optional matched PD baselines."""

import argparse
import json
import math
import os
from pathlib import Path
import re
from urllib.parse import quote


COHORTS = (5, 10, 20)
CONTEXT = ("model", "model_revision", "layout", "max_model_len", "cohort_sha256")
DEPLOYMENTS = {"P2P": "p2p", "NIXL only": "nixl", "Shared MP": "mp"}
NIXL_COUNTS = ("transfers", "bytes", "failures")
CACHE_COUNTS = (
    ("lookup_requests", "Lookups"),
    ("lookup_hit_tokens", "Local CPU lookup-hit tokens"),
    ("store_requests_completed", "Store samples"),
    ("chunks_written_to_cpu", "Chunks written to CPU"),
    ("chunks_loaded_from_peer", "Peer chunks staged in CPU"),
    ("chunks_loaded_to_gpu", "Chunks restored to GPU"),
    ("chunks_evicted_from_cpu", "Chunks evicted from CPU"),
)
WORKER_GAUGES = (
    ("vllm:num_requests_running", "Running"),
    ("vllm:num_requests_waiting", "Waiting"),
    ('vllm:num_requests_waiting_by_reason{reason="capacity"}', "Capacity wait"),
    ('vllm:num_requests_waiting_by_reason{reason="deferred"}', "Deferred"),
    ('vllm:num_requests_kv_fetch_by_stage{stage="in_progress"}', "KV fetch in progress"),
)


def read_summary(path):
    try:
        summary = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    if not isinstance(summary, dict):
        raise ValueError(f"{path}: expected a JSON object")
    return summary


def require_count(value, field, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"{field} must be an integer >= {minimum}")
    return value


def require_digest(value, field):
    if not isinstance(value, str) or not re.fullmatch(r"[a-f0-9]{64}", value):
        raise ValueError(f"{field} must be a SHA-256 digest")


def topology(summary):
    prefillers = require_count(summary.get("num_prefillers", 1), "num_prefillers", 1)
    decoders = require_count(summary.get("num_decoders", 1), "num_decoders", 1)
    if prefillers != 1:
        raise ValueError("expected one prefill GPU")
    policy = summary.get("routing_policy", "single" if decoders == 1 else None)
    if not isinstance(policy, str) or not policy:
        raise ValueError("expected a routing policy for multiple decode GPUs")
    if decoders == 1 and policy in ("single", "round-robin"):
        policy = "single"
    return prefillers, decoders, policy


def decoder_workers(summary):
    _, decoders, _ = topology(summary)
    if decoders == 1:
        return [("decode", "D")]
    return [(f"decode{index}", f"D{index}") for index in range(decoders)]


def validate_decoder_metrics(summary):
    workers = {role for role, _ in decoder_workers(summary)}
    if len(workers) > 1 or "decoder_nixl_delta" in summary:
        transfers = summary["decoder_nixl_delta"]
        if transfers.keys() != workers:
            raise ValueError("decoder NIXL receipt keys differ from the configured decoder workers")
        for field in NIXL_COUNTS:
            total = sum(require_count(transfers[role][field], f"{role} NIXL {field}") for role in workers)
            if total != summary["run_nixl_delta"][field]:
                raise ValueError(f"decoder NIXL {field} sum differs from the replay total")
    if len(workers) > 1 or "decoder_completed_requests" in summary:
        completions = summary["decoder_completed_requests"]
        if completions.keys() != workers:
            raise ValueError("decoder completion receipt keys differ from the configured decoder workers")
        total = sum(require_count(completions[role], f"{role} completed requests") for role in workers)
        if total != summary["turns_verified"]:
            raise ValueError("native decoder completions differ from the verified turn count")


def prompt_receipts(summary):
    return [
        (row["conversation_id"], [(turn["turn"], turn["prompt_tokens"], turn["prompt_sha256"])
                                  for turn in row["turns"]])
        for row in summary["conversations"]
    ]


def validate_run(path, summary, count, mode):
    try:
        deployment = DEPLOYMENTS[mode]
        if summary.get("deployment", deployment) != deployment:
            raise ValueError(f"expected a {mode} deployment receipt")
        for key in CONTEXT[:3]:
            if not isinstance(summary[key], str) or not summary[key]:
                raise ValueError(f"{key} must be a nonempty string")
        max_tokens = require_count(summary["max_model_len"], "max_model_len", 1)
        require_digest(summary["cohort_sha256"], "cohort_sha256")
        receipts = prompt_receipts(summary)
        for key in ("concurrent_conversations", "conversations_verified"):
            if require_count(summary[key], key) != count:
                raise ValueError(f"{key} must equal {count}")
        if len(receipts) != count or len({identifier for identifier, _ in receipts}) != count:
            raise ValueError(f"expected {count} distinct conversation receipts")
        for identifier, turns in receipts:
            if not isinstance(identifier, str) or not identifier or not turns:
                raise ValueError("expected a conversation ID and at least one turn")
            for index, (turn, tokens, digest) in enumerate(turns, 1):
                if require_count(turn, "turn", 1) != index:
                    raise ValueError(f"conversation {identifier} has out-of-order turns")
                if require_count(tokens, "prompt_tokens", 1) > max_tokens:
                    raise ValueError(f"conversation {identifier} exceeds the context limit")
                require_digest(digest, "prompt_sha256")
        if require_count(summary["turns_verified"], "turns_verified") != sum(
            len(turns) for _, turns in receipts
        ):
            raise ValueError("turns_verified differs from the number of prompt receipts")
        for field in NIXL_COUNTS:
            require_count(summary["run_nixl_delta"][field], f"run_nixl_delta.{field}")
        validate_decoder_metrics(summary)
        if mode == "P2P":
            for worker, _ in [("prefill", "P"), *decoder_workers(summary)]:
                cache = summary["p2p_lmcache_delta"][worker]
                for field in ("chunks_loaded_from_peer", "chunks_loaded_to_gpu"):
                    require_count(cache[field], f"{worker}.{field}")
        if mode == "Shared MP":
            require_count(summary["shared_lmcache_delta"]["chunks_loaded_to_gpu"], "MP GPU restores")
    except (AttributeError, KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error
    return receipts


def collect_campaign(root, cohorts, mode):
    found = {}
    paths = [(path, None) for path in sorted(root.glob("results.*/pd/summary.json"))]
    if mode == "NIXL only":
        for count in cohorts:
            path = root / f"{count:02d}-conversations/summary.json"
            if path.is_file():
                paths.append((path, count))
    for path, archived_count in paths:
        summary = read_summary(path)
        count = summary.get("concurrent_conversations")
        if count is None and archived_count is None:
            # A serial PD smoke may share the campaign directory.
            continue
        require_count(count, f"{path}: concurrent_conversations", 1)
        if archived_count is not None and count != archived_count:
            raise ValueError(f"{path}: expected the archived {archived_count}-conversation receipt")
        if count in cohorts:
            if count in found:
                raise ValueError(f"multiple {mode} results for {count} conversations: {found[count][0]} and {path}")
            found[count] = path, summary
    missing = sorted(set(cohorts) - found.keys())
    if missing:
        raise ValueError(f"{root}: missing {mode} results for {', '.join(map(str, missing))} conversations")
    return {count: found[count] for count in cohorts}


def match_context(reference, candidate, path):
    changed = [key for key in CONTEXT if reference[key] != candidate[key]]
    if changed:
        raise ValueError(f"{path}: replay context differs in {', '.join(changed)}")
    expected = topology(reference)
    actual = topology(candidate)
    if actual != expected:
        raise ValueError(f"{path}: topology or routing differs from P2P. Expected "
                         f"{expected[0]}P+{expected[1]}D with {expected[2]} routing, found "
                         f"{actual[0]}P+{actual[1]}D with {actual[2]} routing")


def validate_probe(path, summary, reference):
    try:
        for field in CONTEXT[:3]:
            if summary[field] != reference[field]:
                raise ValueError(f"probe {field} differs from the concurrent replay")
        tokens = summary["prompt_tokens"]
        digest = summary["prompt_sha256"]
        expected = [(identifier, turns[0]) for identifier, turns in prompt_receipts(reference)]
        if (summary["conversation_id"], (1, tokens, digest)) not in expected:
            raise ValueError("probe prompt differs from the corresponding first turn")
        if summary["output_token_ids_match"] is not True:
            raise ValueError("probe did not verify matching output token IDs")
        for field in ("completed_seed_stores", "chunks_loaded_from_peer", "chunks_restored_to_reuse_gpu"):
            require_count(summary[field], field, 1)
        seed = summary["seed_cached_token_stats"]
        reuse = summary["reuse_cached_token_stats"]
        if (seed["num_vllm_cached_tokens"], seed["num_lmcache_cached_tokens"],
                reuse["num_vllm_cached_tokens"]) != (0, 0, 0):
            raise ValueError("probe did not verify cold seed and reuse GPUs")
        require_count(reuse["num_lmcache_extra_cached_tokens"], "num_lmcache_extra_cached_tokens", 1)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{path}: {error}") from error


def link(label, path, output):
    return f"[{label}]({quote(os.path.relpath(path, output.parent), safe='/')})"


def table(headers, rows):
    return ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |",
            *("| " + " | ".join(map(str, row)) + " |" for row in rows), ""]


def number(value, format_spec=",g", scale=1):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        return "Unavailable"
    return format(value * scale, format_spec)


def count_cell(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or value % 1:
        return "Unavailable"
    return f"{int(value):,}"


def mean_ms(metrics, name):
    total = metrics.get(f"{name}_seconds_sum")
    samples = metrics.get(f"{name}_samples")
    if count_cell(samples) == "Unavailable" or not samples:
        return "Unavailable"
    mean = number(total, ",.1f", 1_000 / samples)
    return mean if mean == "Unavailable" else f"{mean} ({count_cell(samples)})"


def cache_rows(runs):
    for mode, campaign in runs.items():
        for cohort, (_, summary) in campaign.items():
            drain = summary.get("lmcache_transfers_drained")
            if mode == "P2P":
                caches = [(worker, label, summary["p2p_lmcache_delta"][worker], f"lmcache_{worker}")
                          for worker, label in [("prefill", "P"), *decoder_workers(summary)]]
                capacity = summary.get("lmcache_cpu_capacity_gib_per_cache")
            elif mode == "Shared MP":
                label = " + ".join(["P", *(label for _, label in decoder_workers(summary))])
                caches = [("shared", label, summary["shared_lmcache_delta"], "lmcache")]
                capacity = summary.get("lmcache_cpu_capacity_gib")
            else:
                continue
            for worker, label, counters, gauge_key in caches:
                gauges = summary.get("peak_native_gauges", {}).get(gauge_key, {})
                if isinstance(drain, dict):
                    drained = drain.get(worker, drain.get(gauge_key))
                    pending = "Pending"
                else:
                    drained = drain
                    pending = "Campaign pending" if mode == "P2P" else "Pending"
                cells = ["—" if mode == "Shared MP" and key == "chunks_loaded_from_peer"
                         else count_cell(counters.get(key)) for key, _ in CACHE_COUNTS]
                yield [cohort, mode, label, *cells, number(capacity),
                       number(gauges.get("lmcache_mp_l1_memory_usage_bytes"), ".2f", 2**-30),
                       {True: "Drained", False: pending, None: "Unavailable"}.get(drained, "Unavailable")]


def router_label(summary):
    router = summary.get("router")
    return f"`{router['implementation']}=={router['version']}`" if router else "the upstream example proxy"


def render(output, runs, probe):
    p2p = runs["P2P"]
    reference = next(iter(p2p.values()))[1]
    _, decoder_count, policy = topology(reference)
    if decoder_count == 1:
        routing = "One prefill GPU and one decode GPU serve the cohort."
    else:
        routing = f"One prefill GPU and {decoder_count} decode GPUs serve the cohort with {policy} decode routing."
    lines = [
        "# Concurrent PD with LMCache P2P", "",
        f"{routing} P2P requests use {router_label(reference)}. Each conversation sends its turns in order.",
        f"Model `{reference['model']}` at `{reference['model_revision']}`, {reference['layout']} layout, "
        f"{reference['max_model_len']:,}-token context. Frozen cohort SHA-256 `{reference['cohort_sha256']}`.",
        "", "## NIXL handoff", "",
        "The P2P replay uses NIXL and LMCacheMP through vLLM's MultiConnector. "
        "NIXL totals come from native decoder counters.", "",
    ]
    if len(runs) > 1:
        lines.extend([
            "Each baseline matches the cohort SHA-256, ordered conversation and prompt receipts, model, "
            "revision, layout, context limit, PD topology, and routing policy.", "",
        ])
        for mode, campaign in runs.items():
            if mode != "P2P":
                baseline = next(iter(campaign.values()))[1]
                if baseline.get("router") != reference.get("router"):
                    lines.extend([f"The {mode} baseline uses {router_label(baseline)}. "
                                  "This comparison includes router differences alongside cache differences.", ""])
    transport = []
    decoder_metrics = []
    worker_gauges = []
    worker_metrics = []
    for cohort in p2p:
        reference_bytes = p2p[cohort][1]["run_nixl_delta"]["bytes"]
        for mode, campaign in runs.items():
            path, summary = campaign[cohort]
            transfers = summary["run_nixl_delta"]
            delta = reference_bytes - transfers["bytes"]
            transport.append([
                link(cohort, path, output), mode, summary["turns_verified"], transfers["transfers"],
                number(transfers["bytes"], ",d"), number(transfers["bytes"], ".2f", 2**-30),
                transfers["failures"], "—" if mode == "P2P" else f"{delta:+,}",
            ])
            decoders = decoder_workers(summary)
            if "decoder_nixl_delta" in summary:
                completions = summary.get("decoder_completed_requests", {})
                for worker, label in decoders:
                    decoder = summary["decoder_nixl_delta"][worker]
                    decoder_metrics.append([
                        cohort, mode, label, count_cell(completions.get(worker)),
                        decoder["transfers"], number(decoder["bytes"], ",d"),
                        number(decoder["bytes"], ".2f", 2**-30), decoder["failures"],
                    ])
            for worker, label in [("prefill", "P"), *decoders]:
                gauges = summary.get("peak_native_gauges", {}).get(worker, {})
                worker_gauges.append([
                    cohort, mode, label, *(number(gauges.get(key)) for key, _ in WORKER_GAUGES),
                    number(gauges.get("vllm:kv_cache_usage_perc"), ".1%"),
                ])
                metrics = summary.get("engine_metrics_delta", {}).get(worker, {})
                if metrics:
                    worker_metrics.append([
                        cohort, mode, label, count_cell(metrics.get("local_prefix_tokens")),
                        count_cell(metrics.get("external_prefix_tokens")),
                        mean_ms(metrics, "queue"), mean_ms(metrics, "ttft"),
                    ])
    lines.extend(table([
        "Conversations", "Deployment", "Verified turns", "NIXL transfers", "NIXL bytes", "NIXL GiB", "Failures",
        "P2P minus baseline (bytes)",
    ], transport))
    if decoder_metrics:
        lines.extend(["## Decode routing and NIXL by worker", "",
                      "Completed requests come from each decoder's native success counter.", ""])
        lines.extend(table([
            "Conversations", "Deployment", "Decoder", "Completed requests", "NIXL transfers",
            "NIXL bytes", "NIXL GiB", "Failures",
        ], decoder_metrics))
    lines.extend([
        "## LMCache activity", "",
        "Each P2P worker has its own LMCache server. Peer chunks count transfers into the receiving server's "
        "CPU cache. GPU restores count LMCache loads from a server to a GPU. CPU writes can include peer "
        "chunks admitted to the local cache. Store samples count completed GPU-to-CPU transfers with "
        "measured payload.",
    ])
    if "Shared MP" in runs:
        lines.append("The Shared MP row gives the combined totals from one server.")
    lines.append("")
    lines.extend(table([
        "Conversations", "Deployment", "Cache server", *(label for _, label in CACHE_COUNTS),
        "CPU budget GiB", "Peak CPU GiB", "Transfer drain status",
    ], cache_rows(runs)))
    lines.extend(["## Peak sampled worker gauges", "",
                  "Peaks are per metric and can come from different scrapes.", ""])
    lines.extend(table([
        "Conversations", "Deployment", "Worker", *(label for _, label in WORKER_GAUGES), "GPU KV use",
    ], worker_gauges))
    if worker_metrics:
        lines.extend(["## Worker prefix and latency counters", "",
                      "Means use native histogram deltas, with sample counts in parentheses. TTFT starts at "
                      "arrival at that worker. External prefix totals include all connectors.", ""])
        lines.extend(table([
            "Conversations", "Deployment", "Worker", "Local prefix tokens", "External prefix tokens",
            "Mean queue (ms) · samples", "Mean TTFT (ms) · samples",
        ], worker_metrics))
    if probe:
        path, summary = probe
        probe_decoder = decoder_workers(reference)[0][1]
        lines.extend([
            "## Direct P2P cache probe", "",
            f"The smoke probe seeds one prompt on P and repeats it on a cold {probe_decoder} GPU. "
            "The probe has its own "
            "peer and GPU restore counters. The concurrent replay sends requests through the PD proxy.", "",
        ])
        lines.extend(table([
            "Evidence", "Prompt tokens", "Seed stores", f"Peer chunks staged in {probe_decoder} CPU",
            f"Chunks restored to {probe_decoder} GPU", f"Extra LMCache tokens at {probe_decoder}", "Output tokens match",
        ], [[
            link("Probe summary", path, output), summary["prompt_tokens"], summary["completed_seed_stores"],
            summary["chunks_loaded_from_peer"], summary["chunks_restored_to_reuse_gpu"],
            summary["reuse_cached_token_stats"]["num_lmcache_extra_cached_tokens"], "Yes",
        ]]))
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("p2p_results", type=Path, help="directory containing results.*/pd/summary.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohorts", type=int, nargs="+", choices=COHORTS, default=COHORTS)
    parser.add_argument("--nixl", type=Path,
                        help="NIXL-only campaign with results.*/pd/summary.json or archived NN-conversations")
    parser.add_argument("--mp", type=Path, help="Shared MP campaign with results.*/pd/summary.json")
    parser.add_argument("--cache-probe", type=Path, help="direct P2P smoke cache-probe/summary.json")
    args = parser.parse_args()
    cohorts = sorted(set(args.cohorts))
    try:
        p2p = collect_campaign(args.p2p_results, cohorts, "P2P")
        runs = {"P2P": p2p}
        if args.nixl:
            runs["NIXL only"] = collect_campaign(args.nixl, cohorts, "NIXL only")
        if args.mp:
            runs["Shared MP"] = collect_campaign(args.mp, cohorts, "Shared MP")
        path, reference = p2p[cohorts[-1]]
        receipts = validate_run(path, reference, cohorts[-1], "P2P")
        for mode, campaign in runs.items():
            baseline_router = campaign[cohorts[-1]][1].get("router")
            for count, (path, summary) in campaign.items():
                candidate = validate_run(path, summary, count, mode)
                match_context(reference, summary, path)
                if summary.get("router") != baseline_router:
                    raise ValueError(f"{path}: router differs within the {mode} campaign")
                if candidate != receipts[:count]:
                    raise ValueError(f"{path}: ordered conversation and prompt receipts differ from P2P")
        probe = None
        if args.cache_probe:
            summary = read_summary(args.cache_probe)
            validate_probe(args.cache_probe, summary, reference)
            probe = args.cache_probe, summary
        report = render(args.output, runs, probe)
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8")
    except (OSError, KeyError, ValueError) as error:
        parser.exit(1, f"LMCache P2P report failed: {error}\n")
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
