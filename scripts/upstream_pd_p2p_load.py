#!/usr/bin/env python3
"""Replay matched MT-RAG conversations and capture native PD metrics."""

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
    router_identity,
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
}
P2P_CACHE_COUNTERS = CACHE_COUNTERS | {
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


def completed_requests(payload, role):
    # vLLM exports aborts and errors in the same metric with other finish reasons.
    counts = [
        int(sample.value)
        for family in text_string_to_metric_families(payload)
        for sample in family.samples
        if sample.name == "vllm:request_success_total"
        and sample.labels.get("finished_reason") in ("length", "stop")
    ]
    if not counts:
        raise ValueError(f"Missing native {role} request completion counter")
    return sum(counts)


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
    num_decoders = len(args.decode_port)
    if num_decoders not in (1, 3):
        raise ValueError("Specify one or three decoder ports")
    decoder_roles = ("decode",) if num_decoders == 1 else ("decode0", "decode1", "decode2")
    engine_ports = {"prefill": args.prefill_port, **dict(zip(decoder_roles, args.decode_port, strict=True))}

    decode_cache_ports = args.decode_cache_port or ()
    if args.deployment != "p2p" and (args.prefill_cache_port is not None or decode_cache_ports):
        raise ValueError("Dedicated cache ports require --deployment p2p")
    if args.deployment != "mp" and args.shared_cache_port is not None:
        raise ValueError("--shared-cache-port requires --deployment mp")
    cache_ports = {}
    if args.deployment == "p2p":
        if args.prefill_cache_port is None or len(decode_cache_ports) != num_decoders:
            raise ValueError("P2P requires a prefill cache port and one cache port per decoder")
        cache_ports = {"lmcache_prefill": args.prefill_cache_port}
        cache_ports.update({f"lmcache_{role}": port
                            for role, port in zip(decoder_roles, decode_cache_ports, strict=True)})
    elif args.deployment == "mp":
        if args.shared_cache_port is None:
            raise ValueError("Shared MP requires --shared-cache-port")
        cache_ports = {"lmcache": args.shared_cache_port}

    ports = engine_ports | cache_ports
    if len(set(ports.values()) | {args.proxy_port}) != len(ports) + 1:
        raise ValueError("Use a distinct port for each worker, cache server, and proxy")

    conversations, cohort_digest = load_conversations(
        args.manifest, args.cohort, args.conversations, args.max_context
    )
    results = args.results
    peaks = {role: {} for role in ports}
    outputs = [results / "conversations" / row["conversation_id"] for row in conversations]
    for output in outputs:
        output.mkdir(parents=True)

    http = build_opener(ProxyHandler({}))
    start = Barrier(len(conversations) + 1)
    stop = Event()
    with gzip.open(results / "native-metrics.jsonl.gz", "wt", compresslevel=1) as stream:
        before = scrape(http, ports, stream, "before", peaks)
        for worker in cache_ports:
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
        # Allow asynchronous publications after the last response, then drain any cache transfers.
        time.sleep(2)
        after = scrape(http, ports, stream, "after", peaks)
        deadline = time.monotonic() + 15
        drained = all(cache_drained(after[worker]) for worker in cache_ports)
        while not drained and time.monotonic() < deadline:
            time.sleep(1)
            after = scrape(http, ports, stream, "after", peaks)
            drained = all(cache_drained(after[worker]) for worker in cache_ports)

    verified = [future.result() for future in futures]
    turns_verified = sum(len(row["turns"]) for row in verified)
    for role in ports:
        (results / f"{role}-before.prom").write_text(before[role])
        (results / f"{role}-after.prom").write_text(after[role])

    decoder_nixl = {}
    for role in decoder_roles:
        delta = metrics_delta(nixl_counters(before[role], f"{role} baseline"),
                              nixl_counters(after[role], f"{role} final scrape"))
        if not delta["bytes"] or not delta["transfers"]:
            raise ValueError(f"No positive {role} NIXL transfer delta during the replay")
        decoder_nixl[role] = delta
    nixl = {key: sum(delta[key] for delta in decoder_nixl.values())
            for key in ("bytes", "transfers", "failures")}
    decoder_completed = {}
    if num_decoders == 3:
        decoder_completed = {role: completed_requests(after[role], role) - completed_requests(before[role], role)
                             for role in decoder_roles}
        completions = decoder_completed.values()
        if (sum(completions) != turns_verified or min(completions) <= 0
                or max(completions) - min(completions) > 1):
            raise ValueError(f"Decoder completion deltas {decoder_completed} do not account for "
                             f"an even round-robin split of {turns_verified} verified turns")
    caches = {}
    cache_counters = P2P_CACHE_COUNTERS if args.deployment == "p2p" else CACHE_COUNTERS
    for worker in cache_ports:
        if not any(sample.name == CACHE_GAUGES[0]
                   for family in text_string_to_metric_families(after[worker])
                   for sample in family.samples):
            raise ValueError(f"{worker} L1 memory gauge disappeared from the final scrape")
        cache = counter_deltas(before[worker], after[worker], cache_counters, lazy=True)
        caches[worker] = {metric: int(value) for metric, value in cache.items()}
    engines = {
        role: counter_deltas(before[role], after[role], ENGINE_COUNTERS)
        for role in engine_ports
    }
    report = {
        "deployment": args.deployment,
        "num_prefillers": 1,
        "num_decoders": num_decoders,
        "routing_policy": "round-robin",
        "layout": "chat",
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "max_model_len": args.max_context,
        "gpu_memory_utilization": args.gpu_memory_utilization,
        "cohort_sha256": cohort_digest,
        "concurrent_conversations": args.conversations,
        "conversations_verified": len(verified),
        "turns_verified": turns_verified,
        "metrics_scrape_interval_seconds": SCRAPE_INTERVAL_SECONDS,
        "peak_native_gauges": peaks,
        "engine_metrics_delta": engines,
        "decoder_nixl_delta": decoder_nixl,
        "run_nixl_delta": nixl,
        "conversations": verified,
    }
    router = router_identity(results)
    if router:
        report["router"] = router
    if caches:
        report.update({
            "lmcache_cpu_capacity_gib": 8,
            "lmcache_cpu_capacity_gib_per_cache": 8 // len(caches),
            "lmcache_chunk_tokens": 256,
            "lmcache_transfers_drained": drained,
        })
    if args.deployment == "p2p":
        report["p2p_lmcache_delta"] = {role: caches[f"lmcache_{role}"] for role in engine_ports}
    elif args.deployment == "mp":
        report["shared_lmcache_delta"] = caches["lmcache"]
    if decoder_completed:
        report["decoder_completed_requests"] = decoder_completed
    write_report(results / "summary.json", report)
    for role in engines:
        peak = peaks[role].get("vllm:num_requests_waiting")
        print(f"{role} peak sampled waiting requests: {peak if peak is not None else 'unavailable'}")
    for role, count in decoder_completed.items():
        print(f"{role} completed {count} requests with {decoder_nixl[role]['transfers']} NIXL transfers")
    for worker, cache in caches.items():
        label = "Shared" if worker == "lmcache" else worker.removeprefix("lmcache_")
        peer = (f"{cache['chunks_loaded_from_peer']:,} chunks loaded from the peer, "
                if "chunks_loaded_from_peer" in cache else "")
        print(f"{label} LMCache: {cache['lookup_hit_tokens']:,} local CPU lookup-hit tokens, "
              f"{cache['chunks_written_to_cpu']:,} chunks written to CPU, "
              f"{peer}"
              f"{cache['chunks_loaded_to_gpu']:,} chunks restored to GPU")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("proxy_port", type=int)
    parser.add_argument("decode_port", type=int, nargs="+")
    parser.add_argument("--deployment", choices=("p2p", "mp", "nixl"), default="p2p")
    parser.add_argument("--prefill-port", type=int, required=True)
    parser.add_argument("--prefill-cache-port", type=int)
    parser.add_argument("--decode-cache-port", type=int, nargs="+")
    parser.add_argument("--shared-cache-port", type=int)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--conversations", type=int, choices=(1, 5, 10, 20), required=True)
    parser.add_argument("--max-context", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, required=True)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Concurrent MT-RAG replay failed: {error}\n")


if __name__ == "__main__":
    main()
