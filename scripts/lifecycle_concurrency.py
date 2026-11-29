#!/usr/bin/env python3
"""Run one all-long or mixed-length fixed-pool Chat arm with native NIXL."""

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import signal
import threading
import time

from lifecycle_concurrency_memory import MemoryMonitor, pool_report
from lifecycle_nixl import _metric_delta, _received_blocks, nixl_metrics
from lifecycle_run import Arm, DECODE_OUTPUT_TOKENS, WORKERS, direct_io_directory, write_json


DECODERS = WORKERS[1:]
BLOCK_BYTES = 2_359_296
POOL_STATE = "vllm_gpu_pool_state"
LONG_WORKLOAD = "kv-pool-concurrency-chat-v1"
MIXED_WORKLOAD = "kv-pool-mixed-chat-v1"
MIXED_CLASSES = ("long", "long", "short", "long", "short", "long")


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def load_fixture(raw):
    data = json.loads(raw)
    if (data["layout"], data["block_size"], data["chunk_size"],
            data["model"], data["model_revision"], data["max_model_len"],
            data["decode_output_tokens"]) != (
                "chat", 16, 256, "Qwen/Qwen3-4B-Instruct-2507",
                "cdbee75f17c01a7cc42f958dc650907174af0554", 1040, DECODE_OUTPUT_TOKENS):
        raise ValueError("Expected the frozen Qwen concurrency KV geometry")
    cases = data["conversations"]
    if len(cases) != 6:
        raise ValueError("Expected six conversations")
    if data["schema_version"] == 1 and data["prompt_tokens"] == 1032:
        classes = ("long",) * len(cases)
    elif (data["schema_version"], data.get("workload")) == (2, MIXED_WORKLOAD):
        classes = tuple(case["request_class"] for case in cases)
        if classes != MIXED_CLASSES:
            raise ValueError(f"Expected conversation classes {MIXED_CLASSES}")
    else:
        raise ValueError("Expected the frozen all-long or mixed concurrency workload")
    identifiers, prefixes = set(), set()
    for case, request_class in zip(cases, classes, strict=True):
        cid = case["conversation_id"]
        if cid in identifiers or not cid.isascii() or not all(part.isalnum() for part in cid.split("-")):
            raise ValueError(f"Unsafe or repeated conversation ID: {cid}")
        identifiers.add(cid)
        turns = case["layouts"]["chat"]
        if [row["turn"] for row in turns] != [1, 2, 3]:
            raise ValueError(f"Expected three ordered turns for {cid}")
        first = tuple(turns[0]["token_ids"][:data["block_size"]])
        if first in prefixes:
            raise ValueError("Independent conversations share a first GPU block")
        prefixes.add(first)
        prompt_tokens = 152 if request_class == "short" else 1032
        for row in turns:
            ids = row["token_ids"]
            if (len(ids) != prompt_tokens or row.get("prompt_tokens", prompt_tokens) != prompt_tokens
                    or tuple(ids[:data["block_size"]]) != first
                    or row["prompt_sha256"] != digest(ids) or row["request_key"] != f"{cid}:T{row['turn']}"):
                raise ValueError(f"Frozen prompt differs for {cid} turn {row['turn']}")
    return data


class ConcurrentArm(Arm):
    def __init__(self, args, fixture, raw):
        self.cases = fixture["conversations"][:args.conversations]
        turns = [row for case in self.cases for row in case["layouts"]["chat"]]
        selected = {**fixture, "conversations": self.cases}
        super().__init__(args, {**selected, "layouts": {"chat": turns}})
        self.selected = selected
        self.fixture_hash = sha256(raw).hexdigest()
        self.workload = fixture.get("workload", LONG_WORKLOAD)
        self.blocks_per_request = (self.max_len + fixture["block_size"] - 1) // fixture["block_size"]
        self.slots = args.pool_requests * self.blocks_per_request + 1
        self.client_lock = threading.Lock()
        self.routing_lock = threading.Lock()
        self.decoders = DECODERS if args.decode_routing == "least_inflight" else DECODERS[:1]
        self.decode_inflight = dict.fromkeys(self.decoders, 0)
        self.decode_assignments = Counter()
        self.previous_decoder = {}

    def engine_capacity(self):
        return 6, 6 * self.max_len, self.slots

    def client_event(self, event, key, worker, **fields):
        row = {"event": event, "request_key": key, "worker": worker, "ts_ns": time.monotonic_ns(), **fields}
        with self.client_lock:
            self.client_log.write(json.dumps(row, separators=(",", ":")) + "\n")
            self.client_log.flush()
        return row["ts_ns"]

    def reserve_decoder(self, conversation):
        with self.routing_lock:
            previous = self.previous_decoder.get(conversation)
            before = self.decode_inflight.copy()
            decoder = min(self.decoders, key=lambda worker: (
                before[worker], worker != previous, self.decode_assignments[worker], worker,
            ))
            self.decode_inflight[decoder] += 1
            self.decode_assignments[decoder] += 1
            self.previous_decoder[conversation] = decoder
        return decoder, previous, before

    def request_stem(self, case, turn):
        # The result directory identifies the arm. Keep the request ID stable
        # within it and unique across its concurrent conversations.
        stem = f"pool{self.args.pool_requests}-n{self.args.conversations}-{self.args.topology}-{self.args.mode}"
        return f"{stem}-{case['conversation_id']}-t{turn}"

    def offer_wave(self, executor, turn_index):
        if self.workload == LONG_WORKLOAD and self.args.submission_gap_ms == 0:
            barrier = threading.Barrier(len(self.cases))
            return [executor.submit(self.dispatch_turn, case, case["layouts"]["chat"][turn_index], barrier=barrier)
                    for case in self.cases]
        futures = []
        for index, case in enumerate(self.cases, 1):
            # Pace the client offers. Each submitted task continues through
            # prefill and decode on its own.
            if index > 1 and self.args.submission_gap_ms:
                time.sleep(self.args.submission_gap_ms / 1000)
            prompt = case["layouts"]["chat"][turn_index]
            tokens = len(prompt["token_ids"])
            block = self.fixture["block_size"]
            receipt = {
                "submission_index": index,
                "request_class": case.get("request_class", "long"),
                "cold_prompt_slots": (tokens + block - 1) // block,
                "full_lmcache_objects": tokens // self.fixture["chunk_size"],
            }
            stem = self.request_stem(case, prompt["turn"])
            receipt["p_submit_ns"] = self.client_event(
                "p_submit", prompt["request_key"], "p0", request_id=f"cmpl-{stem}-p-0",
                prompt_tokens=tokens, **receipt,
            )
            futures.append(executor.submit(self.dispatch_turn, case, prompt, submission=receipt))
        return futures

    def dispatch_turn(self, case, prompt, *, barrier=None, submission=None):
        if barrier is not None:
            barrier.wait(timeout=self.args.timeout)
        key = prompt["request_key"]
        tokens = prompt["token_ids"]
        conversation = case["conversation_id"]
        stem = self.request_stem(case, prompt["turn"])
        p_label = f"{stem}-p"
        p_id = f"cmpl-{p_label}-0"
        p_sent = self.client_event("p_dispatch", key, "p0", request_id=p_id)
        remote = self.nixl_handoff(tokens, p_label, p_id)
        self.client_event("p_response", key, "p0", request_id=p_id)
        decoder, previous, inflight = self.reserve_decoder(conversation)
        try:
            d_label = f"{stem}-{decoder}"
            d_id = f"cmpl-{d_label}-0"
            d_sent = self.client_event("d_dispatch", key, decoder, request_id=d_id,
                                       previous_decoder=previous, inflight_before_assignment=inflight)
            output, _ = self.complete(decoder, d_label, tokens, DECODE_OUTPUT_TOKENS, remote)
            d_done = self.client_event("d_response", key, decoder, request_id=d_id)
        finally:
            with self.routing_lock:
                self.decode_inflight[decoder] -= 1
        if len(output) != DECODE_OUTPUT_TOKENS:
            raise RuntimeError(f"Incomplete decode for {d_id}: {output}")
        return {
            "conversation_id": conversation, "turn": prompt["turn"], "request_key": key,
            "prompt_sha256": prompt["prompt_sha256"], "prompt_tokens": len(tokens),
            "reference_answer": prompt["reference_answer"], "output_token_ids": output,
            "output_sha256": digest(output), "p_request_id": p_id, "d_request_id": d_id,
            "p_dispatch_ns": p_sent, "decode_dispatch_ns": d_sent, "decode_response_ns": d_done,
            "decode_worker": decoder, "nixl_source": remote,
            **(submission or {}),
        }

    def collect_request(self, request):
        p_id, d_id = request["p_request_id"], request["d_request_id"]
        decoder = request["decode_worker"]
        for worker, request_id in (("p0", p_id), (decoder, d_id)):
            arrival = self.trace.select("vllm_request_arrived", worker=worker, request_id=request_id)
            if not arrival or not self.trace.select("vllm_request_blocks_release", worker=worker, request_id=request_id):
                return None
            if len(arrival) != 1 or arrival[0]["prompt_tokens"] != request["prompt_tokens"]:
                raise RuntimeError(f"Prompt arrival differs for {request_id}")
        ready = sorted(self.trace.select("vllm_external_kv_ready", worker=decoder, request_id=d_id),
                       key=lambda row: row["ts_ns"])
        if not ready:
            return None
        if any(not row["success"] for row in ready):
            raise RuntimeError(f"NIXL load failed for {d_id}")
        reservations = [r for r in self.trace.select("vllm_kv_slots_allocated", worker=decoder, request_id=d_id)
                        if r["async_load"]]
        transfers = []
        previous_ready = request["decode_dispatch_ns"]
        for row in ready:
            timestamp = row["ts_ns"]
            matching = [r for r in reservations if previous_ready <= r["ts_ns"] <= timestamp]
            if not matching:
                return None
            reserved = max(matching, key=lambda r: r["ts_ns"])
            local, loaded = reserved["local_tokens"], reserved["external_tokens"]
            if not loaded or local + loaded != request["prompt_tokens"] or row["computed_tokens"] < local + loaded:
                raise RuntimeError(f"Incomplete NIXL prompt coverage for {d_id}")
            blocks = _received_blocks(self.trace, decoder, d_id, request["nixl_source"], row,
                                      local, loaded, self.fixture["block_size"])
            if blocks is None:
                return None
            transfers.append({"reserved_ns": reserved["ts_ns"], "kv_ready_ns": timestamp,
                              "gpu_prefix_tokens": local, "nixl_tokens": loaded, "blocks": blocks})
            previous_ready = timestamp
        writes = self.trace.select("vllm_gpu_kv_written", worker=decoder, request_id=d_id)
        prompt = request["prompt_tokens"]
        positions = {i for row in writes for i in range(max(prompt, row["token_start"]), row["token_end"])}
        if positions != set(range(prompt, prompt + DECODE_OUTPUT_TOKENS - 1)):
            return None
        return transfers

    def offered_objects_by_server(self, routing):
        size = self.fixture["chunk_size"]
        offered = defaultdict(set)
        for case in self.cases:
            for row in case["layouts"]["chat"]:
                ids = row["token_ids"]
                prefixes = {tuple(ids[:end]) for end in range(size, len(ids) + 1, size)}
                for worker in ("p0", routing[row["request_key"]]):
                    offered[self.worker_caches[worker]].update(prefixes)
        return {server: len(keys) for server, keys in sorted(offered.items())}

    def storage_drained(self, requests_finished_ns, servers):
        # A store can skip keys that already exist or could not reserve L1.
        # Wait for accepted objects instead of assuming every offered key was stored.
        stored = defaultdict(set)
        disk = defaultdict(set)
        failed = Counter()
        for row in self.trace.by_event["lmcache_store_completed"]:
            if row["success"]:
                stored[row["worker"]].update(obj["object_id"] for obj in row["objects"])
            else:
                failed[row["worker"]] += 1
        for row in self.trace.by_event["lmcache_disk_write_completed"]:
            disk[row["worker"]].add(row["object_id"])
        if any(stored[server] for server, offered in servers.items() if not offered):
            raise RuntimeError("LMCache stored an object on a server with no eligible full chunks")
        if any(not stored[server] for server, offered in servers.items() if offered):
            return None
        if self.args.mode == "disk" and any(stored[server] - disk[server] for server in servers):
            return None
        # Include asynchronous duplicate-store and CPU-release receipts.
        last_activity = max((row["ts_ns"] for event, rows in self.trace.by_event.items()
                             if event.startswith("lmcache_") for row in rows), default=requests_finished_ns)
        if time.monotonic_ns() - max(last_activity, requests_finished_ns) < 1_000_000_000:
            return None
        return {
            server: {
                "distinct_objects_copied_to_cpu": len(stored[server]),
                "distinct_objects_written_to_disk": len(disk[server]),
                "failed_store_receipts": failed[server],
            }
            for server in servers
        }

    def run(self):
        gpus = os.environ.get("CUDA_VISIBLE_DEVICES", "").split(",")
        if not os.environ.get("SLURM_JOB_ID") or len(gpus) != 4 or not all(gpus) or len(set(gpus)) != 4:
            raise RuntimeError("Run inside a Slurm allocation with four distinct visible GPUs")
        self.directory.mkdir(parents=False, exist_ok=False)
        self.trace.path.mkdir()
        write_json(self.directory / "fixture.json", self.selected)
        with ExitStack() as stack:
            disk = direct_io_directory(self.args.disk_dir) if self.args.mode == "disk" else None
            monitor = stack.enter_context(MemoryMonitor(
                self.directory / "memory-samples.jsonl", self.ports, dict(zip(WORKERS, gpus, strict=True)),
                self.processes, interval=self.args.sample_interval,
            ))
            output = stack.enter_context((self.directory / "requests.jsonl").open("x", encoding="utf-8"))
            self.client_log = stack.enter_context((self.directory / "client-events.jsonl").open("x", encoding="utf-8"))
            executor = ThreadPoolExecutor(max_workers=len(self.cases))
            # Release the services first so interrupted HTTP calls can finish
            # before joining the client threads and closing the event log.
            stack.callback(executor.shutdown, cancel_futures=True)
            self.launch(stack, gpus, disk)
            # Require fresh runtime hooks before offering any measured traffic.
            self.wait("opt-in GPU pool state from every worker", lambda: (
                {row["worker"] for row in self.trace.by_event[POOL_STATE]} >= set(WORKERS) or None
            ))
            baseline = {worker: nixl_metrics(self.ports[worker], self.args.timeout) for worker in self.decoders}
            start_ns = monitor.mark("measured")
            routing = {}
            blocks = Counter()
            for turn_index in range(3):
                futures = self.offer_wave(executor, turn_index)
                for future in as_completed(futures):
                    request = future.result()
                    receipts = self.wait(f"receipts for {request['request_key']}", lambda: self.collect_request(request))
                    request["transfers"] = receipts
                    output.write(json.dumps(request, separators=(",", ":")) + "\n")
                    output.flush()
                    decoder = request["decode_worker"]
                    routing[request["request_key"]] = decoder
                    blocks[decoder] += sum(len(row["blocks"]) for row in receipts)
                print(f"Verified wave {turn_index + 1}: {len(self.cases)} Chat requests", flush=True)
            offered_objects = self.offered_objects_by_server(routing)
            requests_by_decoder = Counter(routing.values())
            active_workers = ("p0", *sorted(requests_by_decoder))
            requests_finished_ns = time.monotonic_ns()
            storage = self.wait("LMCache completion receipts for accepted objects on active servers",
                                lambda: self.storage_drained(requests_finished_ns, offered_objects))
            nixl = {}
            for worker, before in baseline.items():
                delta = _metric_delta(before, nixl_metrics(self.ports[worker], self.args.timeout), worker)
                if int(delta["bytes"]) != blocks[worker] * BLOCK_BYTES:
                    raise RuntimeError(f"{worker} native NIXL bytes {delta['bytes']} "
                                       f"disagree with {blocks[worker]} traced blocks")
                nixl[worker] = {**delta, "traced_blocks": blocks[worker]}
            end_ns = monitor.mark("teardown")
            for worker in WORKERS:
                self.reset(worker)
        self.trace.refresh()
        slots = dict.fromkeys(WORKERS, self.slots)
        pools = pool_report(self.trace, slots, start_ns=start_ns, end_ns=end_ns)
        if any(pools[w]["status"] != "observed" for w in active_workers):
            raise RuntimeError("An active worker has no exact GPU pool samples")
        memory = monitor.summary()
        measured = memory.get("phases", {}).get("measured", {})
        if len(measured.get("gpu_used_mib_peak_by_uuid", {})) < len(WORKERS):
            raise RuntimeError("Missing measured GPU memory usage. See memory-samples.jsonl")
        if any(not measured.get("workers", {}).get(worker, {}).get("metrics_successful_scrapes")
               for worker in active_workers):
            raise RuntimeError("Missing measured scheduler metrics for an active worker. See memory-samples.jsonl")

        def count_bytes(event):
            return sum(row["bytes"] for row in self.trace.by_event[event]
                       if start_ns <= row["ts_ns"] < end_ns and row.get("success", True))

        refusals = Counter(row["worker"] for row in self.trace.by_event["vllm_gpu_slots_unavailable"]
                           if start_ns <= row["ts_ns"] < end_ns)
        offered_counts = set(offered_objects.values())
        common_offer = ({"distinct_offered_objects_per_active_server": next(iter(offered_counts))}
                        if len(offered_counts) == 1 else {})
        write_json(self.directory / "summary.json", {
            "status": "passed", "fixture_sha256": self.fixture_hash,
            "workload": self.workload, "submission_gap_ms": self.args.submission_gap_ms,
            "mode": self.args.mode, "topology": self.args.topology, "pool_requests": self.args.pool_requests,
            "conversations": len(self.cases), "requests_completed": len(routing), "blocks_per_request": self.blocks_per_request,
            "decode_routing": self.args.decode_routing,
            "decode_requests_by_worker": {worker: requests_by_decoder[worker] for worker in DECODERS},
            "gpu_pool": pools, "gpu_pool_all_phases": pool_report(self.trace, slots),
            "kv_backing_bytes_per_engine": self.slots * BLOCK_BYTES,
            "allocation_refusals_by_engine": dict(refusals),
            "measurement_start_ns": start_ns, "measurement_end_ns": end_ns,
            "memory": memory, "nixl": nixl,
            "storage": {
                **common_offer,
                "distinct_offered_objects_by_active_server": offered_objects,
                "by_active_server": storage,
                "disk_write_bytes": count_bytes("lmcache_disk_write_completed"),
                "disk_read_bytes": count_bytes("lmcache_disk_read_completed"),
                "gpu_to_lmcache_bytes": count_bytes("lmcache_store_completed"),
                "lmcache_to_gpu_bytes": count_bytes("lmcache_retrieve_completed"),
                "event_counts": {event: len(rows) for event, rows in self.trace.by_event.items()},
            },
        })
        print(f"Verified {self.directory / 'summary.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixture", type=Path, required=True, help="Frozen all-long or mixed Chat fixture")
    parser.add_argument("--pool-requests", type=int, choices=(2, 4, 6), required=True)
    parser.add_argument("--conversations", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--mode", choices=("memory", "disk"), required=True)
    parser.add_argument("--topology", choices=("per_engine", "shared_engine"), required=True)
    parser.add_argument("--decode-routing", choices=("fixed_d0", "least_inflight"), default="fixed_d0")
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--disk-dir", type=Path)
    parser.add_argument("--port-base", type=int, default=18700)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--sample-interval", type=float, default=0.2)
    parser.add_argument("--submission-gap-ms", type=float, default=0,
                        help="Optional fixed delay between driver submissions in each wave")
    args = parser.parse_args()
    if (args.disk_dir is not None) != (args.mode == "disk"):
        parser.error("--disk-dir is required exactly in disk mode")
    if not (1024 <= args.port_base <= 65520
            and math.isfinite(args.timeout) and args.timeout > 0
            and math.isfinite(args.sample_interval) and args.sample_interval > 0):
        parser.error("Invalid sampling interval, timeout, or port base")
    if not (math.isfinite(args.submission_gap_ms) and args.submission_gap_ms >= 0):
        parser.error("--submission-gap-ms must be finite and nonnegative")
    args.handoff, args.layout, args.cold_d = "nixl", "chat", False
    os.environ["EVIDENCESTORE_LIFECYCLE_POOL_STATE"] = "1"

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f"Signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    fresh = not args.run_dir.exists()
    try:
        raw = args.fixture.read_bytes()
        ConcurrentArm(args, load_fixture(raw), raw).run()
    except (OSError, RuntimeError, ValueError, KeyError, KeyboardInterrupt, threading.BrokenBarrierError) as error:
        if fresh and (args.run_dir / "traces").is_dir():
            write_json(args.run_dir / "failure.json", {"status": "failed", "error": str(error)})
        parser.exit(1, f"Concurrent lifecycle arm failed: {error}\n")


if __name__ == "__main__":
    main()
