#!/usr/bin/env python3
"""Run one fixed-pool concurrent Chat arm with NIXL and sampled memory."""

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


DECODER = "d0"
BLOCK_BYTES = 2_359_296
POOL_STATE = "vllm_gpu_pool_state"


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def load_fixture(raw):
    data = json.loads(raw)
    if (data["schema_version"], data["layout"], data["block_size"], data["chunk_size"],
            data["model"], data["model_revision"], data["prompt_tokens"], data["max_model_len"],
            data["decode_output_tokens"]) != (
                1, "chat", 16, 256, "Qwen/Qwen3-4B-Instruct-2507",
                "cdbee75f17c01a7cc42f958dc650907174af0554", 1032, 1040, DECODE_OUTPUT_TOKENS):
        raise ValueError("Expected the frozen v1 concurrency workload and Qwen KV geometry")
    cases = data["conversations"]
    if len(cases) != 6:
        raise ValueError("Expected six conversations")
    identifiers, prefixes = set(), set()
    for case in cases:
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
        for row in turns:
            ids = row["token_ids"]
            if (len(ids) != data["prompt_tokens"] or tuple(ids[:data["block_size"]]) != first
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
        self.blocks_per_request = (self.max_len + fixture["block_size"] - 1) // fixture["block_size"]
        self.slots = args.pool_requests * self.blocks_per_request + 1
        self.client_lock = threading.Lock()

    def engine_capacity(self):
        return 6, 6 * self.max_len, self.slots

    def client_event(self, event, key, worker, **fields):
        row = {"event": event, "request_key": key, "worker": worker, "ts_ns": time.monotonic_ns(), **fields}
        with self.client_lock:
            self.client_log.write(json.dumps(row, separators=(",", ":")) + "\n")
            self.client_log.flush()
        return row["ts_ns"]

    def dispatch_turn(self, barrier, case, prompt):
        barrier.wait(timeout=self.args.timeout)
        key = prompt["request_key"]
        tokens = prompt["token_ids"]
        # The result directory identifies the arm. Keep the request ID stable
        # within it and unique across its concurrent conversations.
        stem = f"pool{self.args.pool_requests}-n{self.args.conversations}-{self.args.topology}-{self.args.mode}"
        stem += f"-{case['conversation_id']}-t{prompt['turn']}"
        p_label, d_label = f"{stem}-p", f"{stem}-{DECODER}"
        p_id, d_id = f"cmpl-{p_label}-0", f"cmpl-{d_label}-0"
        p_sent = self.client_event("p_dispatch", key, "p0", request_id=p_id)
        remote = self.nixl_handoff(tokens, p_label, p_id)
        self.client_event("p_response", key, "p0", request_id=p_id)
        d_sent = self.client_event("d_dispatch", key, DECODER, request_id=d_id)
        output, _ = self.complete(DECODER, d_label, tokens, DECODE_OUTPUT_TOKENS, remote)
        d_done = self.client_event("d_response", key, DECODER, request_id=d_id)
        if len(output) != DECODE_OUTPUT_TOKENS:
            raise RuntimeError(f"Incomplete decode for {d_id}: {output}")
        return {
            "conversation_id": case["conversation_id"], "turn": prompt["turn"], "request_key": key,
            "prompt_sha256": prompt["prompt_sha256"], "prompt_tokens": len(tokens),
            "reference_answer": prompt["reference_answer"], "output_token_ids": output,
            "output_sha256": digest(output), "p_request_id": p_id, "d_request_id": d_id,
            "p_dispatch_ns": p_sent, "decode_dispatch_ns": d_sent, "decode_response_ns": d_done,
            "decode_worker": DECODER, "nixl_source": remote,
        }

    def collect_request(self, request):
        p_id, d_id = request["p_request_id"], request["d_request_id"]
        for worker, request_id in (("p0", p_id), (DECODER, d_id)):
            arrival = self.trace.select("vllm_request_arrived", worker=worker, request_id=request_id)
            if not arrival or not self.trace.select("vllm_request_blocks_release", worker=worker, request_id=request_id):
                return None
            if len(arrival) != 1 or arrival[0]["prompt_tokens"] != request["prompt_tokens"]:
                raise RuntimeError(f"Prompt arrival differs for {request_id}")
        ready = sorted(self.trace.select("vllm_external_kv_ready", worker=DECODER, request_id=d_id),
                       key=lambda row: row["ts_ns"])
        if not ready:
            return None
        if any(not row["success"] for row in ready):
            raise RuntimeError(f"NIXL load failed for {d_id}")
        reservations = [r for r in self.trace.select("vllm_kv_slots_allocated", worker=DECODER, request_id=d_id)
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
            blocks = _received_blocks(self.trace, DECODER, d_id, request["nixl_source"], row,
                                      local, loaded, self.fixture["block_size"])
            if blocks is None:
                return None
            transfers.append({"reserved_ns": reserved["ts_ns"], "kv_ready_ns": timestamp,
                              "gpu_prefix_tokens": local, "nixl_tokens": loaded, "blocks": blocks})
            previous_ready = timestamp
        writes = self.trace.select("vllm_gpu_kv_written", worker=DECODER, request_id=d_id)
        prompt = request["prompt_tokens"]
        positions = {i for row in writes for i in range(max(prompt, row["token_start"]), row["token_end"])}
        if positions != set(range(prompt, prompt + DECODE_OUTPUT_TOKENS - 1)):
            return None
        return transfers

    def expected_disk_or_memory_keys(self):
        size = self.fixture["chunk_size"]
        return len({tuple(row["token_ids"][:limit])
                    for case in self.cases for row in case["layouts"]["chat"]
                    for limit in range(size, len(row["token_ids"]) + 1, size)})

    def storage_drained(self, requests_finished_ns):
        # A store can skip keys that already exist or could not reserve L1.
        # Wait for accepted objects instead of assuming every offered key was stored.
        servers = sorted({self.worker_caches[w] for w in ("p0", DECODER)})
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
        if not all(stored[server] for server in servers):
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
            baseline = nixl_metrics(self.ports[DECODER], self.args.timeout)
            start_ns = monitor.mark("measured")
            count = 0
            blocks = 0
            for turn_index in range(3):
                barrier = threading.Barrier(len(self.cases))
                futures = [executor.submit(self.dispatch_turn, barrier, case, case["layouts"]["chat"][turn_index])
                           for case in self.cases]
                for future in as_completed(futures):
                    request = future.result()
                    receipts = self.wait(f"receipts for {request['request_key']}", lambda: self.collect_request(request))
                    request["transfers"] = receipts
                    output.write(json.dumps(request, separators=(",", ":")) + "\n")
                    output.flush()
                    count += 1
                    blocks += sum(len(row["blocks"]) for row in receipts)
                print(f"Verified wave {turn_index + 1}: {len(self.cases)} Chat requests", flush=True)
            expected_keys = self.expected_disk_or_memory_keys()
            requests_finished_ns = time.monotonic_ns()
            storage = self.wait("LMCache completion receipts for accepted objects on active servers",
                                lambda: self.storage_drained(requests_finished_ns))
            delta = _metric_delta(baseline, nixl_metrics(self.ports[DECODER], self.args.timeout), "concurrent arm")
            if int(delta["bytes"]) != blocks * BLOCK_BYTES:
                raise RuntimeError(f"Native NIXL bytes {delta['bytes']} disagree with {blocks} traced blocks")
            end_ns = monitor.mark("teardown")
            for worker in WORKERS:
                self.reset(worker)
        self.trace.refresh()
        slots = dict.fromkeys(WORKERS, self.slots)
        pools = pool_report(self.trace, slots, start_ns=start_ns, end_ns=end_ns)
        if any(pools.get(w, {}).get("status") != "observed" for w in ("p0", DECODER)):
            raise RuntimeError("Measured P or D0 has no exact GPU pool samples")
        memory = monitor.summary()
        measured = memory.get("phases", {}).get("measured", {})
        if len(measured.get("gpu_used_mib_peak_by_uuid", {})) < len(WORKERS):
            raise RuntimeError("Missing measured GPU memory usage. See memory-samples.jsonl")
        if any(not measured.get("workers", {}).get(worker, {}).get("metrics_successful_scrapes")
               for worker in ("p0", DECODER)):
            raise RuntimeError("Missing measured scheduler metrics on P or D0. See memory-samples.jsonl")

        def count_bytes(event):
            return sum(row["bytes"] for row in self.trace.by_event[event]
                       if start_ns <= row["ts_ns"] < end_ns and row.get("success", True))

        refusals = Counter(row["worker"] for row in self.trace.by_event["vllm_gpu_slots_unavailable"]
                           if start_ns <= row["ts_ns"] < end_ns)
        write_json(self.directory / "summary.json", {
            "status": "passed", "fixture_sha256": self.fixture_hash,
            "mode": self.args.mode, "topology": self.args.topology, "pool_requests": self.args.pool_requests,
            "conversations": len(self.cases), "requests_completed": count, "blocks_per_request": self.blocks_per_request,
            "gpu_pool": pools, "gpu_pool_all_phases": pool_report(self.trace, slots),
            "kv_backing_bytes_per_engine": self.slots * BLOCK_BYTES,
            "allocation_refusals_by_engine": dict(refusals),
            "measurement_start_ns": start_ns, "measurement_end_ns": end_ns,
            "memory": memory, "nixl": {"d0": {**delta, "traced_blocks": blocks}},
            "storage": {
                "distinct_offered_objects_per_active_server": expected_keys,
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
    parser.add_argument("--fixture", type=Path, required=True)
    parser.add_argument("--pool-requests", type=int, choices=(2, 4, 6), required=True)
    parser.add_argument("--conversations", type=int, choices=range(1, 7), required=True)
    parser.add_argument("--mode", choices=("memory", "disk"), required=True)
    parser.add_argument("--topology", choices=("per_engine", "shared_engine"), required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--disk-dir", type=Path)
    parser.add_argument("--port-base", type=int, default=18700)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--sample-interval", type=float, default=0.2)
    args = parser.parse_args()
    if (args.disk_dir is not None) != (args.mode == "disk"):
        parser.error("--disk-dir is required exactly in disk mode")
    if not (1024 <= args.port_base <= 65520
            and math.isfinite(args.timeout) and args.timeout > 0
            and math.isfinite(args.sample_interval) and args.sample_interval > 0):
        parser.error("Invalid sampling interval, timeout, or port base")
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
