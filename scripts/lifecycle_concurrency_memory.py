"""Sample native scheduler metrics and GPU memory alongside exact KV pool traces."""

from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import csv
from http.client import HTTPConnection, HTTPException
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
from threading import Event, Lock, Thread
import time


METRICS = {
    "vllm:kv_cache_usage_perc",
    "vllm:num_requests_running",
    "vllm:num_requests_waiting",
    "vllm:num_requests_waiting_by_reason",
    "vllm:num_requests_kv_fetch_by_stage",
    "vllm:num_preemptions",
    "vllm:num_preemptions_total",
}
PROMETHEUS_SAMPLE = re.compile(
    r"(?P<name>[\w:]+)(?:\{(?P<labels>[^\n]*)\})?[ \t]+(?P<value>\S+)(?:[ \t]+.*)?"
)
MAX_METRICS_BYTES = 4 * 1024 * 1024
SLOT_FIELDS = ("configured_slots", "usable_slots", "referenced_slots", "reusable_slots", "cached_slots")


def scheduler_metrics(port, timeout):
    started = time.monotonic_ns()
    result = {"started_ns": started, "raw_lines": [], "values": {}}
    connection = HTTPConnection("127.0.0.1", port, timeout=timeout)
    try:
        connection.request("GET", "/metrics", headers={"Accept": "text/plain"})
        with connection.getresponse() as response:
            result["http_status"] = response.status
            if response.status != 200:
                raise ValueError(f"HTTP {response.status} {response.reason}")
            payload = response.read(MAX_METRICS_BYTES + 1)
        if len(payload) > MAX_METRICS_BYTES:
            raise ValueError("Metrics response exceeded 4 MiB")
        selected = defaultdict(list)
        for line in payload.decode().splitlines():
            if line.startswith(("# HELP ", "# TYPE ")):
                fields = line.split(maxsplit=3)
                if len(fields) >= 3 and fields[2] in METRICS:
                    result["raw_lines"].append(line)
                continue
            match = PROMETHEUS_SAMPLE.fullmatch(line)
            if not match or match["name"] not in METRICS:
                continue
            result["raw_lines"].append(line)
            value = float(match["value"])
            selected[match["name"]].append({
                "labels": match["labels"] or "",
                "value": value if math.isfinite(value) else None,
            })
        result["values"] = dict(selected)
        if not selected:
            result["error"] = "No selected vLLM metrics were present"
    except (OSError, HTTPException, ValueError) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    finally:
        connection.close()
    result["completed_ns"] = time.monotonic_ns()
    return result


def nvidia_query(binary, flag, timeout):
    started = time.monotonic_ns()
    result = {"started_ns": started}
    if binary is None:
        result["error"] = "nvidia-smi is unavailable"
    else:
        try:
            command = [binary, flag, "--format=csv,noheader,nounits"]
            receipt = subprocess.run(
                command, capture_output=True, text=True, errors="replace", timeout=timeout,
            )
            result.update(returncode=receipt.returncode, stdout=receipt.stdout, stderr=receipt.stderr)
            if receipt.returncode:
                result["error"] = f"nvidia-smi exited {receipt.returncode}"
        except (OSError, subprocess.TimeoutExpired) as error:
            result["error"] = f"{type(error).__name__}: {error}"
    result["completed_ns"] = time.monotonic_ns()
    return result


def query_rows(receipt, width):
    if "error" in receipt:
        return []
    return [tuple(field.strip() for field in row)
            for row in csv.reader(receipt["stdout"].splitlines()) if len(row) == width]


def numeric_field(value):
    return int(value) if value.isdecimal() else None


def process_info(pid):
    info = {"pid": pid, "parent_pid": None, "rss_kib": None}
    if pid is None:
        return info
    try:
        with Path(f"/proc/{pid}/status").open(encoding="utf-8") as stream:
            for line in stream:
                key, _, value = line.partition(":")
                if key == "PPid":
                    info["parent_pid"] = int(value.strip())
                if key == "VmRSS":
                    info["rss_kib"] = int(value.split()[0])
    except (OSError, ValueError):
        pass
    return info


def belongs_to_process(candidate, leader):
    if leader is None:
        return False
    if candidate == leader:
        return True
    try:
        if os.getpgid(leader) == leader and os.getpgid(candidate) == leader:
            return True
    except ProcessLookupError:
        return False
    except OSError:
        pass
    visited = {0, 1}
    while candidate is not None and candidate not in visited:
        if candidate == leader:
            return True
        visited.add(candidate)
        candidate = process_info(candidate)["parent_pid"]
    return False


def gpu_memory(binary, workers, processes, timeout):
    device_query = nvidia_query(
        binary, "--query-gpu=index,uuid,pci.bus_id,memory.used,memory.total", timeout,
    )
    process_query = nvidia_query(
        binary, "--query-compute-apps=pid,gpu_uuid,used_gpu_memory", timeout,
    )
    devices = [{"index": numeric_field(index), "uuid": uuid, "pci_bus_id": bus,
                "used_mib": numeric_field(used), "total_mib": numeric_field(total)}
               for index, uuid, bus, used, total in query_rows(device_query, 5)
               if uuid.startswith("GPU-")]
    compute_processes = [{"pid": int(pid), "gpu_uuid": uuid, "used_mib": numeric_field(used)}
                         for pid, uuid, used in query_rows(process_query, 3) if pid.isdecimal()]
    if not devices and "error" not in device_query:
        device_query["error"] = "No parseable GPU device records"
    assignments = {}
    api_processes = {}
    for worker, token in workers.items():
        process = processes.get(worker)
        leader = getattr(process, "pid", process)
        api_processes[worker] = process_info(leader)
        apps = [row for row in compute_processes if belongs_to_process(row["pid"], leader)]
        observed = sorted({row["gpu_uuid"] for row in apps})
        specified = [row["uuid"] for row in devices
                     if token.startswith("GPU-") and row["uuid"].startswith(token)]
        if len(observed) == 1 and (not specified or observed == specified):
            status, uuid = "process", observed[0]
        elif observed:
            status, uuid = "ambiguous", None
        elif len(specified) == 1:
            status, uuid = "visible_uuid", specified[0]
        else:
            status, uuid = "unresolved", None
        assignments[worker] = {
            "gpu_uuid": uuid, "mapping": status, "process_gpu_uuids": observed,
            "matching_compute_pids": sorted({row["pid"] for row in apps}),
        }
    return {
        "devices": devices, "compute_processes": compute_processes, "workers": assignments,
        "api_processes": api_processes, "device_query": device_query, "process_query": process_query,
    }


class MemoryMonitor:
    """Write JSONL monitor records. All monotonic times share the lifecycle trace clock."""

    def __init__(self, path, ports, workers, processes, interval=0.2, timeout=3.0):
        if not (math.isfinite(interval) and math.isfinite(timeout) and interval > 0 and timeout > 0):
            raise ValueError("Memory monitor interval and timeout must be positive and finite")
        if set(ports) != set(workers):
            raise ValueError("Memory monitor ports and GPU selections must specify the same workers")
        self.path = Path(path)
        self.ports = dict(ports)
        self.workers = {worker: str(token) for worker, token in workers.items()}
        self.processes = processes
        self.interval = interval
        self.timeout = timeout
        self._smi = shutil.which("nvidia-smi")
        self._stop = Event()
        self._lock = Lock()
        self._phase = "startup"
        self._failure = None

    def __enter__(self):
        self._stream = self.path.open("x", encoding="utf-8")
        try:
            self._write({
                "event": "monitor_config", "ts_ns": time.monotonic_ns(), "wall_ns": time.time_ns(),
                "interval_seconds": self.interval, "timeout_seconds": self.timeout,
                "ports": self.ports, "cuda_visible_devices": self.workers,
                "device_scope": "Whole GPUs visible to nvidia-smi, including other processes",
                "host_scope": "Linux RSS for API server PIDs only",
            })
            self.mark("startup")
            self._thread = Thread(target=self._run, name="lifecycle-memory-monitor", daemon=True)
            self._thread.start()
        except BaseException:
            self._stream.close()
            raise
        return self

    def __exit__(self, error_type, error, traceback):
        self._stop.set()
        self._thread.join()
        self._stream.close()
        if self._failure is not None and error_type is None:
            raise RuntimeError("Memory monitor stopped unexpectedly") from self._failure

    def mark(self, phase):
        """Mark a new scope and return its monotonic nanosecond timestamp."""
        with self._lock:
            stamp = time.monotonic_ns()
            self._phase = phase
            self._write({"event": "monitor_phase", "phase": phase, "ts_ns": stamp, "wall_ns": time.time_ns()})
        return stamp

    def _write(self, row):
        self._stream.write(json.dumps(row, separators=(",", ":"), allow_nan=False) + "\n")
        self._stream.flush()

    def _run(self):
        try:
            with ThreadPoolExecutor(max_workers=len(self.ports) + 1) as pool:
                while not self._stop.is_set():
                    with self._lock:
                        started, wall, phase = time.monotonic_ns(), time.time_ns(), self._phase
                    scrapes = {worker: pool.submit(scheduler_metrics, port, self.timeout)
                               for worker, port in self.ports.items()}
                    gpu = pool.submit(gpu_memory, self._smi, self.workers, dict(self.processes), self.timeout)
                    metrics = {worker: future.result() for worker, future in scrapes.items()}
                    memory = gpu.result()
                    with self._lock:
                        self._write({
                            "event": "memory_sample", "ts_ns": started, "wall_ns": wall,
                            "completed_ns": time.monotonic_ns(), "phase": phase,
                            "phase_at_completion": self._phase, "metrics": metrics, "nvidia": memory,
                        })
                    remainder = self.interval - ((time.monotonic_ns() - started) / 1e9)
                    self._stop.wait(max(0, remainder))
        except Exception as error:
            self._failure = error
            with self._lock:
                self._write({"event": "monitor_error", "phase": self._phase, "ts_ns": time.monotonic_ns(),
                             "error": f"{type(error).__name__}: {error}"})

    def summary(self):
        """Summarize completed same-phase samples. Peak values are sampled lower bounds."""
        phases = {}
        with self._lock, self.path.open(encoding="utf-8") as stream:
            for line in stream:
                row = json.loads(line)
                if row["event"] not in {"monitor_phase", "memory_sample"}:
                    continue
                phase = phases.setdefault(row["phase"], {
                    "samples": 0, "cross_boundary_samples": 0, "gpu_query_success_samples": 0,
                    "gpu_query_error_samples": 0, "gpu_process_query_error_samples": 0,
                    "gpu_used_mib_peak_by_uuid": {}, "gpu_total_mib_by_uuid": {}, "workers": {},
                })
                if row["event"] == "memory_sample":
                    summarize_sample(row, phase)
        return {"file": self.path.name, "interval_seconds": self.interval, "phases": phases}


def record_peak(peaks, key, value):
    if value is not None and (key not in peaks or value > peaks[key]):
        peaks[key] = value


def summarize_sample(row, phase):
    if row["phase"] != row["phase_at_completion"]:
        phase["cross_boundary_samples"] += 1
        return
    phase["samples"] += 1
    nvidia = row["nvidia"]
    phase["gpu_query_error_samples" if "error" in nvidia["device_query"] else "gpu_query_success_samples"] += 1
    phase["gpu_process_query_error_samples"] += "error" in nvidia["process_query"]
    device_peaks = phase["gpu_used_mib_peak_by_uuid"]
    for device in nvidia["devices"]:
        uuid = device["uuid"]
        record_peak(device_peaks, uuid, device["used_mib"])
        if device["total_mib"] is not None:
            phase["gpu_total_mib_by_uuid"][uuid] = device["total_mib"]
    for name, metrics in row["metrics"].items():
        worker = phase["workers"].setdefault(name, {
            "metrics_successful_scrapes": 0, "metrics_error_scrapes": 0,
            "sampled_gpu_uuids": [], "native_metric_peaks": {},
        })
        worker["metrics_error_scrapes" if "error" in metrics else "metrics_successful_scrapes"] += 1
        uuid = nvidia["workers"][name]["gpu_uuid"]
        if uuid is not None and uuid not in worker["sampled_gpu_uuids"]:
            worker["sampled_gpu_uuids"].append(uuid)
        record_peak(worker, "api_rss_kib_peak", nvidia["api_processes"][name]["rss_kib"])
        for metric, series in metrics["values"].items():
            for point in series:
                if point["value"] is None:
                    continue
                key = f"{metric}{{{point['labels']}}}" if point["labels"] else metric
                record_peak(worker["native_metric_peaks"], key, point["value"])
                if metric in {"vllm:num_preemptions", "vllm:num_preemptions_total"}:
                    worker.setdefault("preemptions_first_by_series", {}).setdefault(key, point["value"])
                    worker.setdefault("preemptions_last_by_series", {})[key] = point["value"]


def pool_report(trace, slots, *, start_ns=None, end_ns=None):
    """Recount exact pool checkpoints and hash evictions inside an optional half-open window."""
    if start_ns is not None and end_ns is not None and end_ns < start_ns:
        raise ValueError("KV pool report ends before its start")
    expected = None if isinstance(slots, int) else dict(slots)
    states = defaultdict(list)
    evictions = defaultdict(Counter)
    evicted = {}
    first_reuse = {}

    def included(row):
        stamp = row["ts_ns"]
        return (start_ns is None or start_ns <= stamp) and (end_ns is None or stamp < end_ns)

    for row in trace.select("vllm_gpu_pool_state"):
        if included(row):
            states[row["worker"]].append(row)
    for row in trace.select("vllm_gpu_block_evicted"):
        if included(row):
            evictions[row["worker"]][row["reason"]] += 1
            if row["reason"] == "capacity":
                key = (row["worker"], row["pool_id"], row["block_id"], row["generation"] + 1)
                evicted[key] = row["ts_ns"]
    for row in trace.select("vllm_gpu_block_allocated"):
        if included(row):
            worker, pool, block, generation = (row[field] for field in ("worker", "pool_id", "block_id", "generation"))
            eviction_ns = evicted.get((worker, pool, block, generation))
            if eviction_ns is not None and eviction_ns <= row["ts_ns"] and (
                worker not in first_reuse or eviction_ns < first_reuse[worker]["evicted_ns"]
            ):
                first_reuse[worker] = {
                    "pool_id": pool, "physical_block_id": block,
                    "evicted_generation": generation - 1, "allocated_generation": generation,
                    "evicted_ns": eviction_ns, "allocated_ns": row["ts_ns"],
                }

    workers = states.keys() | evictions.keys() | (expected.keys() if expected is not None else set())
    if expected is not None and workers - expected.keys():
        raise ValueError(f"Unexpected workers in KV pool trace: {', '.join(sorted(workers - expected.keys()))}")
    result = {}
    for worker in sorted(workers):
        configured = expected[worker] if expected is not None else slots
        if type(configured) is not int or configured < 2:
            raise ValueError(f"{worker} has an invalid configured KV pool size")
        rows = states[worker]
        reasons = dict(sorted(evictions[worker].items()))
        if not rows:
            result[worker] = {"status": "unobserved", "configured_slots": configured,
                              "samples": 0, "gpu_evictions_by_reason": reasons}
            continue
        pools = {row["pool_id"] for row in rows}
        for row in rows:
            if any(type(row[field]) is not int or row[field] < 0 for field in SLOT_FIELDS):
                raise ValueError(f"{worker} reported a nonintegral or negative KV pool count")
            if (row["configured_slots"] != configured or row["usable_slots"] != configured - 1
                    or row["referenced_slots"] + row["reusable_slots"] != row["usable_slots"]
                    or row["cached_slots"] > row["usable_slots"]):
                raise ValueError(f"{worker} reported inconsistent KV pool accounting")
        if len(pools) != 1:
            raise ValueError(f"{worker} reported more than one GPU KV pool")
        peak = max(rows, key=lambda row: (row["referenced_slots"], -row["ts_ns"]))
        result[worker] = {
            "status": "observed", "pool_id": peak["pool_id"], "configured_slots": configured,
            "usable_slots": peak["usable_slots"], "samples": len(rows),
            "stages": dict(sorted(Counter(row["stage"] for row in rows).items())),
            "peak_referenced_slots": peak["referenced_slots"], "peak_referenced_ts_ns": peak["ts_ns"],
            "min_reusable_slots": min(row["reusable_slots"] for row in rows),
            "peak_cached_slots": max(row["cached_slots"] for row in rows),
            "first_capacity_reuse": first_reuse.get(worker),
            "gpu_evictions_by_reason": reasons,
        }
    return result
