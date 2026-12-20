#!/usr/bin/env python3
"""Replay overlapping conversations and preserve native metrics from every worker."""

import argparse
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
import gzip
import json
from pathlib import Path
from threading import Barrier, Event
import time
from urllib.request import ProxyHandler, build_opener

from prometheus_client.parser import text_string_to_metric_families

from upstream_pd_nixl_replay import (
    MODEL,
    MODEL_REVISION,
    fetch_metrics,
    load_conversations,
    metrics_delta,
    nixl_counters,
    read_router_identity,
    replay_turn,
    write_report,
)


SCRAPE_INTERVAL_SECONDS = 0.25
MATCHED_COHORT_SHA256 = "1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d"
SCHEDULER_GAUGES = (
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:kv_cache_usage_perc",
)
LABELED_GAUGES = {
    "vllm:num_requests_waiting_by_reason": "reason",
    "vllm:num_requests_kv_fetch_by_stage": "stage",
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
                if sample.name in SCHEDULER_GAUGES:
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


def engine_counter_deltas(before, after):
    def totals(payload):
        values = {}
        for family in text_string_to_metric_families(payload):
            for sample in family.samples:
                key = ENGINE_COUNTERS.get(sample.name)
                if key is not None:
                    values[key] = values.get(key, 0) + sample.value
        return values

    initial, final = totals(before), totals(after)
    delta = {key: final.get(key, 0) - initial.get(key, 0) for key in initial.keys() | final.keys()}
    if any(value < 0 for value in delta.values()):
        raise ValueError("A native engine counter reset during the replay")
    return delta


def completed_requests(payload, role):
    # The upstream counter also records aborts and errors under separate reasons.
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


def replay_conversation(conversation, proxy_port, output, start, stop, require_full_output):
    http = build_opener(ProxyHandler({}))
    start.wait(timeout=30)
    receipts = []
    for turn in conversation["turns"]:
        if stop.is_set():
            break
        receipts.append(replay_turn(
            http, proxy_port, output / f"turn-{turn['turn']}.json", turn, timeout=900,
            require_full_output=require_full_output,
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
    ports = {"prefill": args.prefill_port}
    ports.update(zip(decoder_roles, args.decode_port, strict=True))
    if len(set(ports.values()) | {args.proxy_port}) != len(ports) + 1:
        raise ValueError("Use a distinct port for each worker and the proxy")

    conversations, cohort_digest = load_conversations(
        args.manifest, args.cohort, args.conversations, args.max_context
    )
    if num_decoders == 3 and cohort_digest != MATCHED_COHORT_SHA256:
        raise ValueError("Unexpected frozen CLAPNQ cohort SHA-256 for the three-decoder replay")
    results = args.results
    router = read_router_identity(results)
    peaks = {role: {} for role in ports}
    outputs = [results / "conversations" / row["conversation_id"] for row in conversations]
    for output in outputs:
        output.mkdir(parents=True)

    http = build_opener(ProxyHandler({}))
    start = Barrier(len(conversations) + 1)
    stop = Event()
    with gzip.open(results / "native-metrics.jsonl.gz", "wt", compresslevel=1) as stream:
        before = scrape(http, ports, stream, "before", peaks)
        with ThreadPoolExecutor(max_workers=len(conversations)) as executor:
            futures = []
            try:
                for conversation, output in zip(conversations, outputs, strict=True):
                    futures.append(executor.submit(
                        replay_conversation, conversation, args.proxy_port, output, start, stop,
                        num_decoders == 3,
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
        # The asynchronous NIXL statistics need a final scrape after publication.
        time.sleep(2)
        after = scrape(http, ports, stream, "after", peaks)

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
    report = {
        "deployment": "nixl",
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
        "decoder_nixl_delta": decoder_nixl,
        "run_nixl_delta": nixl,
        "conversations": verified,
    }
    if router is not None:
        report["router"] = router
    if num_decoders == 3:
        decoder_completed = {
            role: completed_requests(after[role], role) - completed_requests(before[role], role)
            for role in decoder_roles
        }
        if min(decoder_completed.values()) <= 0 or sum(decoder_completed.values()) != turns_verified:
            raise ValueError(f"Decoder completion deltas {decoder_completed} do not account for "
                             f"all {turns_verified} verified turns across the three decoders")
        if router is not None and max(decoder_completed.values()) - min(decoder_completed.values()) > 1:
            raise ValueError(f"Decoder completion deltas {decoder_completed} are not balanced by round-robin")
        report["decoder_completed_requests"] = decoder_completed
        report["engine_metrics_delta"] = {
            role: engine_counter_deltas(before[role], after[role]) for role in ports
        }
        for role, count in decoder_completed.items():
            print(f"{role} completed {count} requests with {decoder_nixl[role]['transfers']} NIXL transfers")
    write_report(results / "summary.json", report)
    for role, gauges in peaks.items():
        peak = gauges.get("vllm:num_requests_waiting")
        print(f"{role} peak sampled waiting requests: {peak if peak is not None else 'unavailable'}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("proxy_port", type=int)
    parser.add_argument("decode_port", type=int, nargs="+")
    parser.add_argument("--prefill-port", type=int, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--conversations", type=int, choices=(1, 5, 10, 15, 20, 25), required=True)
    parser.add_argument("--max-context", type=int, required=True)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.90)
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError) as error:
        parser.exit(1, f"Concurrent MT-RAG replay failed: {error}\n")


if __name__ == "__main__":
    main()
