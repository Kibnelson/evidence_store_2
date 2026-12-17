#!/usr/bin/env python3
"""Replay concurrent MT-RAG conversations and capture native vLLM and peer-cache metrics."""

import argparse
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
import gzip
import json
from pathlib import Path
from threading import Barrier, Event
import time
from urllib.request import ProxyHandler, build_opener

from prometheus_client.parser import text_string_to_metric_families

from upstream_pd_cohort import (
    MODEL,
    MODEL_REVISION,
    fetch_metrics,
    load_conversations,
    metrics_delta,
    nixl_counters,
    replay_turn,
    write_report,
)


SCRAPE_INTERVAL_SECONDS = 0.25
SCHEDULER_GAUGES = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
)
LABELED_GAUGES = {
    "vllm:num_requests_waiting_by_reason": "reason",
    "vllm:num_requests_kv_fetch_by_stage": "stage",
}
PEER_JOB_GAUGES = ("lmcache_mp_active_prefetch_jobs", "lmcache_mp_active_p2p_lookup_jobs")
CACHE_GAUGES = ("lmcache_mp_l1_memory_usage_bytes", "lmcache_mp_l1_usage_ratio", *PEER_JOB_GAUGES)
CACHE_COUNTERS = {
    "lmcache_mp_l0_l1_store_throughput_GB_per_second_count": "store_requests_completed",
    "lmcache_mp_num_chunks_loaded_total": "chunks_loaded_to_gpu",
    "lmcache_mp_lookups_requests_total": "lookup_requests",
    "lmcache_mp_lookup_requested_tokens_total": "lookup_requested_tokens",
    "lmcache_mp_lookup_hit_l1_tokens_total": "lookup_hit_tokens",
    "lmcache_mp_l1_write_chunks_total": "chunks_written_to_cpu",
    "lmcache_mp_l1_evicted_chunks_total": "chunks_evicted_from_cpu",
    "lmcache_mp_num_submitted_stores_total": "store_requests_submitted",
    "lmcache_mp_num_finished_stores_total": "store_requests_finished",
    "lmcache_mp_num_submitted_retrieves_total": "retrieve_requests_submitted",
    "lmcache_mp_num_finished_retrieves_total": "retrieve_requests_finished",
    # The peer adapter is the only L2 backend in this deployment.
    "lmcache_mp_l2_prefetch_load_completed_chunks_total": "chunks_loaded_from_peer",
}
ENGINE_COUNTERS = {
    "vllm:prefix_cache_hits_total": "local_prefix_tokens",
    "vllm:external_prefix_cache_hits_total": "external_prefix_tokens",
    "vllm:request_queue_time_seconds_sum": "queue_seconds_sum",
    "vllm:request_queue_time_seconds_count": "queue_samples",
    "vllm:time_to_first_token_seconds_sum": "ttft_seconds_sum",
    "vllm:time_to_first_token_seconds_count": "ttft_samples",
}


def scrape(http, ports, stream, phase, peaks):
    snapshots = {}
    for role, port in ports.items():
        payload = fetch_metrics(http, port)
        stream.write(json.dumps({
            "timestamp_unix_ns": time.time_ns(),
            "worker": role,
            "phase": phase,
            "prometheus": payload,
        }) + "\n")
        for family in text_string_to_metric_families(payload):
            for sample in family.samples:
                label = LABELED_GAUGES.get(sample.name)
                if sample.name in SCHEDULER_GAUGES or sample.name in CACHE_GAUGES:
                    key = sample.name
                elif label and label in sample.labels:
                    key = f'{sample.name}{{{label}="{sample.labels[label]}"}}'
                else:
                    continue
                previous = peaks[role].get(key, sample.value)
                peaks[role][key] = max(previous, sample.value)
        snapshots[role] = payload
    stream.flush()
    return snapshots


def metric_totals(payload, names):
    values = {}
    for family in text_string_to_metric_families(payload):
        for sample in family.samples:
            if sample.name in names:
                key = names[sample.name]
                values[key] = values.get(key, 0) + sample.value
    return values


def counter_deltas(before, after, names, *, lazy=False):
    initial = metric_totals(before, names)
    final = metric_totals(after, names)
    delta = {
        key: final.get(key, 0) - initial.get(key, 0)
        for key in names.values()
        if lazy or key in initial or key in final
    }
    if any(value < 0 for value in delta.values()):
        raise ValueError("A native counter reset during concurrent replay")
    return delta


def cache_drained(payload):
    names = CACHE_COUNTERS | {gauge: gauge for gauge in PEER_JOB_GAUGES}
    totals = metric_totals(payload, names)
    return all(
        totals.get(f"{kind}_requests_submitted", 0) <= totals.get(f"{kind}_requests_finished", 0)
        for kind in ("store", "retrieve")
    ) and all(totals.get(gauge, 0) == 0 for gauge in PEER_JOB_GAUGES)


def replay_conversation(conversation, proxy_port, output, start, stop):
    http = build_opener(ProxyHandler({}))
    start.wait(timeout=30)
    receipts = []
    for turn in conversation["turns"]:
        if stop.is_set():
            break
        receipts.append(replay_turn(
            http, proxy_port, output / f"turn-{turn['turn']}.json", turn, timeout=900
        ))
    identifier = conversation["conversation_id"]
    if len(receipts) == len(conversation["turns"]):
        print(f"Conversation {identifier}: {len(receipts)} turns verified", flush=True)
    return {"conversation_id": identifier, "turns": receipts}


def run(args):
    conversations, cohort_digest = load_conversations(
        args.manifest, args.cohort, args.conversations, args.max_context
    )
    results = args.results
    cache_workers = {"prefill": "lmcache_prefill", "decode": "lmcache_decode"}
    ports = {
        "prefill": args.prefill_port,
        "decode": args.decode_port,
        "lmcache_prefill": args.prefill_cache_port,
        "lmcache_decode": args.decode_cache_port,
    }
    peaks = {role: {} for role in ports}
    outputs = [results / "conversations" / row["conversation_id"] for row in conversations]
    for output in outputs:
        output.mkdir(parents=True)

    http = build_opener(ProxyHandler({}))
    start = Barrier(len(conversations) + 1)
    stop = Event()
    with gzip.open(results / "native-metrics.jsonl.gz", "wt", compresslevel=1) as stream:
        before = scrape(http, ports, stream, "before", peaks)
        for worker in cache_workers.values():
            if CACHE_GAUGES[0] not in peaks[worker]:
                raise ValueError(f"{worker} did not expose its native L1 memory gauge")
        with ThreadPoolExecutor(max_workers=len(conversations)) as executor:
            futures = []
            try:
                for conversation, output in zip(conversations, outputs, strict=True):
                    futures.append(executor.submit(
                        replay_conversation, conversation, args.proxy_port, output, start, stop
                    ))
                print(f"Starting {len(conversations)} concurrent conversations", flush=True)
                start.wait(timeout=30)
                pending = set(futures)
                while pending:
                    scrape(http, ports, stream, "during", peaks)
                    done, pending = wait(
                        pending, timeout=SCRAPE_INTERVAL_SECONDS, return_when=FIRST_EXCEPTION
                    )
                    for future in done:
                        future.result()
            except BaseException:
                stop.set()
                start.abort()
                raise
        # Allow asynchronous publications after the last response, then drain cache transfers.
        time.sleep(2)
        after = scrape(http, ports, stream, "after", peaks)
        deadline = time.monotonic() + 15
        drained = all(cache_drained(after[worker]) for worker in cache_workers.values())
        while not drained and time.monotonic() < deadline:
            time.sleep(1)
            after = scrape(http, ports, stream, "after", peaks)
            drained = all(cache_drained(after[worker]) for worker in cache_workers.values())

    verified = [future.result() for future in futures]
    for role in ports:
        (results / f"{role}-before.prom").write_text(before[role])
        (results / f"{role}-after.prom").write_text(after[role])
    nixl = metrics_delta(nixl_counters(before["decode"], "decode baseline"),
                         nixl_counters(after["decode"], "decode final scrape"))
    if not nixl["bytes"] or not nixl["transfers"]:
        raise ValueError("No positive decoder NIXL transfer delta during the concurrent replay")
    caches = {}
    for role, worker in cache_workers.items():
        if not any(sample.name == CACHE_GAUGES[0]
                   for family in text_string_to_metric_families(after[worker])
                   for sample in family.samples):
            raise ValueError(f"{worker} L1 memory gauge disappeared from the final scrape")
        cache = counter_deltas(before[worker], after[worker], CACHE_COUNTERS, lazy=True)
        caches[role] = {metric: int(value) for metric, value in cache.items()}
    engines = {
        role: counter_deltas(before[role], after[role], ENGINE_COUNTERS)
        for role in ("prefill", "decode")
    }
    write_report(results / "summary.json", {
        "deployment": "p2p",
        "layout": "chat",
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "max_model_len": args.max_context,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "lmcache_cpu_capacity_gib": 8,
        "lmcache_cpu_capacity_gib_per_cache": 4,
        "lmcache_chunk_tokens": 256,
        "cohort_sha256": cohort_digest,
        "concurrent_conversations": args.conversations,
        "conversations_verified": len(verified),
        "turns_verified": sum(len(row["turns"]) for row in verified),
        "metrics_scrape_interval_seconds": SCRAPE_INTERVAL_SECONDS,
        "peak_native_gauges": peaks,
        "engine_metrics_delta": engines,
        "p2p_lmcache_delta": caches,
        "lmcache_transfers_drained": drained,
        "run_nixl_delta": nixl,
        "conversations": verified,
    })
    for role in engines:
        peak = peaks[role].get("vllm:num_requests_waiting")
        print(f"{role} peak sampled waiting requests: {peak if peak is not None else 'unavailable'}")
    for role, cache in caches.items():
        print(f"{role} LMCache: {cache['lookup_hit_tokens']:,} local CPU lookup-hit tokens, "
              f"{cache['chunks_written_to_cpu']:,} chunks written to CPU, "
              f"{cache['chunks_loaded_from_peer']:,} chunks loaded from the peer, "
              f"{cache['chunks_loaded_to_gpu']:,} chunks restored to GPU")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("proxy_port", type=int)
    parser.add_argument("decode_port", type=int)
    parser.add_argument("--prefill-port", type=int, required=True)
    parser.add_argument("--prefill-cache-port", type=int, required=True)
    parser.add_argument("--decode-cache-port", type=int, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--conversations", type=int, choices=(5, 10, 20), required=True)
    parser.add_argument("--max-context", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Concurrent MT-RAG replay failed: {error}\n")


if __name__ == "__main__":
    main()
