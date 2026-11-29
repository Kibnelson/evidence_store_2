#!/usr/bin/env python3
"""Run and resume the mixed-size 1P3D experiment on a Slurm node."""

import argparse
from contextlib import contextmanager
import fcntl
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


REPO = Path(__file__).resolve().parents[1]
FIXTURE = REPO / "workloads/kv-pool-concurrency-chat-mixed-v1.json"
ROUTINGS = ("fixed_d0", "least_inflight")
MODES = ("memory", "disk")
TOPOLOGIES = ("per_engine", "shared_engine")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, data):
    with tempfile.TemporaryDirectory(dir=path.parent) as stage:
        staged = Path(stage) / path.name
        staged.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)


@contextmanager
def locked(path):
    with path.open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"A sweep already owns {path.parent}") from error
        yield


def verify_runtime():
    if sys.platform != "linux" or not os.environ.get("SLURM_JOB_ID"):
        raise ValueError("Run inside the four-GPU Slurm allocation")
    runtime = Path(os.environ["EVIDENCESTORE_LIFECYCLE_RUNTIME"]).resolve()
    if Path(sys.prefix).resolve() != runtime / "venv":
        raise ValueError(f"Activate {runtime / 'activate.sh'} before launching the sweep")
    path = runtime / "check/runtime.json"
    receipt = read_json(path)
    if receipt.get("gpu_count") != 4 or receipt.get("nixl", {}).get("backend") != "UCX":
        raise ValueError(f"Expected a verified four-GPU NIXL/UCX runtime in {path}")
    for name in ("vllm", "lmcache"):
        patch = REPO / f"third_party/lifecycle/{name}.patch"
        if receipt["sources"][name]["patch_sha256"] != digest(patch):
            raise ValueError(f"The active runtime has a different {name} patch. Build the reviewed source revision.")
    return path, receipt


def completed(path, campaign, count, routing, mode, topology):
    summary = path / "summary.json"
    if not summary.is_file():
        return False
    try:
        record = read_json(summary)
    except json.JSONDecodeError:
        return False
    if record.get("status") != "passed":
        return False
    expected = {
        "workload": "kv-pool-mixed-chat-v1", "fixture_sha256": campaign["fixture_sha256"],
        "requests_completed": 3 * count, "conversations": count, "pool_requests": 2,
        "decode_routing": routing, "mode": mode, "topology": topology,
        "submission_gap_ms": campaign["submission_gap_ms"],
    }
    if (any(record.get(k) != v for k, v in expected.items())
            or record["gpu_pool"]["p0"]["usable_slots"] != 130
            or not (path / "requests.jsonl").is_file()
            or not any((path / "traces").glob("*.jsonl"))):
        raise ValueError(f"Completed arm differs from the campaign or is missing receipts: {path}")
    events = record["storage"]["event_counts"]
    if (not events.get("vllm_kv_admission_decision")
            or not events.get("vllm_kv_release_applied")):
        raise ValueError(f"Missing admission or release trace receipts at {path}")
    return True


def run_arm(args, batch, campaign, repeat, count, routing, mode, topology):
    repeat_name = f"repeat-{repeat:02d}"
    name = f"pool2-n{count}-{mode}-{topology}"
    path = batch / repeat_name / routing / name
    if completed(path, campaign, count, routing, mode, topology):
        print(f"Verified existing {path.relative_to(batch)}", flush=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    log = path.with_suffix(".launch.log")
    if path.exists() or log.exists():
        attempts = batch / "failed" / repeat_name / routing
        attempts.mkdir(parents=True, exist_ok=True)
        saved = Path(tempfile.mkdtemp(prefix=f"{name}.", dir=attempts))
        for item in (path, log):
            if item.exists():
                item.rename(saved / item.name)
        print(f"Preserved previous attempt in {saved}", flush=True)

    cmd = [sys.executable, "-B", str(REPO / "scripts/lifecycle_concurrency.py"),
           "--fixture", str(FIXTURE), "--pool-requests", "2", "--conversations", str(count),
           "--decode-routing", routing, "--mode", mode, "--topology", topology,
           "--run-dir", str(path), "--submission-gap-ms", str(campaign["submission_gap_ms"]),
           "--port-base", str(args.port_base), "--timeout", str(args.timeout), "--sample-interval", "0.2"]
    disk_attempt = None
    if mode == "disk":
        disk_root = batch / "disk-work"
        disk_root.mkdir(exist_ok=True)
        disk_attempt = Path(tempfile.mkdtemp(prefix=f"{repeat_name}-{routing}-{name}.", dir=disk_root))
        cmd.extend(("--disk-dir", str(disk_attempt / "objects")))

    print(f"Running {path.relative_to(batch)}", flush=True)
    with log.open("x", encoding="utf-8") as stream:
        stream.write(json.dumps(cmd) + "\n")
        stream.flush()
        with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as process:
            for line in process.stdout:
                stream.write(line)
                stream.flush()
                print(line, end="", flush=True)
            if process.wait() != 0:
                raise RuntimeError(f"Arm failed. See {log}")
    if not completed(path, campaign, count, routing, mode, topology):
        raise RuntimeError(f"Missing completed summary in {path}")
    if disk_attempt is not None and args.reclaim_disk:
        shutil.rmtree(disk_attempt)
        print(f"Reclaimed completed arm's disk KV under {disk_attempt}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", type=Path)
    parser.add_argument("--through", type=int, choices=range(1, 7), default=6)
    parser.add_argument("--counts", type=int, choices=range(1, 7), nargs="+", default=list(range(1, 7)))
    parser.add_argument("--routings", choices=ROUTINGS, nargs="+", default=ROUTINGS)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    parser.add_argument("--topologies", choices=TOPOLOGIES, nargs="+", default=TOPOLOGIES)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--submission-gap-ms", type=float, default=0.0)
    parser.add_argument("--port-base", type=int, default=18700)
    parser.add_argument("--timeout", type=float, default=900)
    parser.add_argument("--reclaim-disk", action="store_true", help="Delete only completed arms' disk KV payloads")
    args = parser.parse_args()
    if (args.repeats < 1 or not math.isfinite(args.submission_gap_ms) or args.submission_gap_ms < 0
            or not 1024 <= args.port_base <= 65520 or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error("Use a positive repeat count and timeout, a nonnegative submission gap and a valid port base")
    counts = sorted(set(args.counts))
    if not any(count <= args.through for count in counts):
        parser.error("There are no planned offered counts at or below --through")

    try:
        runtime_path, receipt = verify_runtime()
        campaign = {
            "schema_version": 1, "fixture_sha256": digest(FIXTURE),
            "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
            "runner_sha256": digest(REPO / "scripts/lifecycle_concurrency.py"),
            "runtime": {
                "versions": receipt["versions"], "nixl": receipt["nixl"], "torch_cuda": receipt["torch_cuda"],
                "sources": {name: {field: data[field] for field in ("commit", "patch_sha256")}
                            for name, data in receipt["sources"].items()},
            },
            "submission_gap_ms": args.submission_gap_ms, "counts": counts, "repeats": args.repeats,
            "routings": [item for item in ROUTINGS if item in args.routings],
            "modes": [item for item in MODES if item in args.modes],
            "topologies": [item for item in TOPOLOGIES if item in args.topologies],
        }
        batch = args.batch.resolve()
        batch.mkdir(parents=True, exist_ok=True)
        with locked(batch / ".sweep.lock"):
            manifest = batch / "campaign.json"
            if manifest.exists() and read_json(manifest) != campaign:
                raise ValueError("The campaign plan changed. Use the original options or a fresh batch directory.")
            if not manifest.exists():
                shutil.copyfile(runtime_path, batch / "runtime.json")
                shutil.copyfile(FIXTURE, batch / "workload.json")
                write_json(manifest, campaign)
            for count in counts:
                if count > args.through:
                    break
                for repeat in range(1, args.repeats + 1):
                    for routing in campaign["routings"]:
                        for mode in campaign["modes"]:
                            for topology in campaign["topologies"]:
                                run_arm(args, batch, campaign, repeat, count, routing, mode, topology)
        print(f"Completed planned arms through {args.through} in {batch}")
    except (OSError, ValueError, KeyError, RuntimeError, subprocess.CalledProcessError, KeyboardInterrupt) as error:
        parser.exit(1, f"Mixed sweep stopped: {error}\n")


if __name__ == "__main__":
    main()
