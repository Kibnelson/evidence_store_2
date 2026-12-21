#!/usr/bin/env python3
"""Verify a branch-native per-engine LMCache MP capture and package it for Git."""

import argparse
import csv
from decimal import Decimal
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import tarfile
from tempfile import TemporaryDirectory

from upstream_pd_mp_report import STORAGE_MODES, render, storage_mode, validate_run


RUNS = {1: (5, 2048), 5: (34, 4096), 10: (69, 4096), 20: (147, 4096)}
CAMPAIGN_COUNTS = RUNS.keys() - {1}
DECODERS = ("decode0", "decode1", "decode2")
ENGINES = ("prefill", *DECODERS)
CACHE_ROLES = tuple(f"lmcache_{role}" for role in ENGINES)
WORKERS = (*ENGINES, *CACHE_ROLES)
DEPLOYMENT = "mp_per_engine"
MANIFEST_SHA = "7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f"
COHORT_SHA = "1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d"
NIXL_METRICS = {
    "vllm:nixl_bytes_transferred_sum": "bytes",
    "vllm:nixl_bytes_transferred_count": "transfers",
    "vllm:nixl_num_failed_transfers_total": "failures",
    "vllm:request_success_total": "completed",
}
CACHE_METRICS = {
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
L2_METRICS = {
    "lmcache_mp_l2_store_completed_objects_chunks_total": "store_chunks_completed",
    "lmcache_mp_l2_store_throughput_GB_per_second_count": "store_io_samples",
    "lmcache_mp_l2_prefetch_load_completed_chunks_total": "prefetch_chunks_loaded",
    "lmcache_mp_lookup_hit_l2_tokens_total": "lookup_hit_tokens",
}
PROBE_METRICS = {
    "lmcache_mp_l2_store_completed_objects_chunks_total": "l2_chunks_stored",
    "lmcache_mp_l2_prefetch_load_completed_chunks_total": "l2_chunks_loaded",
    "lmcache_mp_num_chunks_loaded_total": "gpu_chunks_restored",
}
CACHE_MEMORY = "lmcache_mp_l1_memory_usage_bytes"
CACHE_PREFETCH = "lmcache_mp_active_prefetch_jobs"
METRIC_LINE = re.compile(r"^([^\s{#]+)(?:\{([^}]*)\})?\s+(\S+)")
SUCCESS_REASON = re.compile(r'(?:^|,)\s*finished_reason="(?:length|stop)"(?:,|$)')
PROVENANCE = ("source-commit.txt", "launcher-commit.txt", "upstream-pins.tsv", "build-receipt.json",
              "deployment.txt", "gpus.csv", "packages.txt")
CACHE_EVIDENCE = ("topology.tsv", "summary.json", "router.json", *(f"cache-{role}-status.json" for role in ENGINES))
PART_BYTES = 40 * 1024**2


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        checksum = sha256()
        for chunk in iter(lambda: stream.read(1024**2), b""):
            checksum.update(chunk)
    return checksum.hexdigest()


def read_json(path):
    return json.loads(path.read_bytes())


def read_metrics(path, metrics, cache_salt=None):
    totals = {}
    salt_pattern = None if cache_salt is None else re.compile(
        rf'(?:^|,)\s*cache_salt="{re.escape(cache_salt)}"(?:,|$)'
    )
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            match = METRIC_LINE.match(line)
            if not match or match[1] not in metrics:
                continue
            if salt_pattern is not None and not salt_pattern.search(match[2] or ""):
                continue
            field = metrics[match[1]]
            if field == "completed" and not SUCCESS_REASON.search(match[2] or ""):
                continue
            value = Decimal(match[3])
            require(value.is_finite() and value >= 0 and value == int(value), f"Invalid counter in {path}")
            totals[field] = totals.get(field, 0) + int(value)
    return totals


def verify_storage(phase, summary):
    mode = storage_mode(summary)
    path = phase / "storage.json"
    if not path.is_file():
        require("storage_mode" not in summary and mode == "memory", f"Missing storage receipt in {phase}")
        return {role: None for role in ENGINES}

    receipt = read_json(path)
    require(receipt["mode"] == summary["storage_mode"], f"Storage mode differs in {path}")
    adapters = receipt["adapters"]
    require(adapters.keys() == set(ENGINES), f"Storage receipt must describe all four servers in {path}")
    if mode == "memory":
        require(receipt["l2_root"] is None and all(adapter is None for adapter in adapters.values()),
                f"Memory mode must have four DRAM-only caches in {path}")
        return adapters

    root = Path(receipt["l2_root"])
    require(root.is_absolute() and ".." not in root.parts and not root.is_relative_to(phase.parent),
            f"Expected an absolute L2 scratch directory outside the attempt in {path}")
    shared = mode == "shared-l2"
    bases, temp_dirs = set(), set()
    for role, adapter in adapters.items():
        base = Path(adapter["base_path"])
        temp_dir = Path(adapter["relative_tmp_dir"])
        require(adapter["type"] == "fs" and adapter["shared"] is shared
                and base.is_relative_to(root) and ".." not in base.parts
                and len(temp_dir.parts) == 1 and not temp_dir.is_absolute() and temp_dir.name != "..",
                f"Expected a filesystem L2 adapter under {root} for {role} in {path}")
        bases.add(base)
        temp_dirs.add(base / temp_dir)
    require(len(bases) == (1 if shared else len(ENGINES)) and len(temp_dirs) == len(ENGINES),
            f"Wrong number of L2 data or temporary directories for {mode} in {path}")
    usage = summary["l2_disk_usage"]
    require(usage.keys() == {str(base) for base in bases}
            and sum(entry["files"] for entry in usage.values()) > 0
            and sum(entry["bytes"] for entry in usage.values()) > 0,
            f"Expected nonempty L2 data files in the configured directories in {path}")
    return adapters


def verify_per_engine_caches(phase, summary):
    with (phase / "topology.tsv").open(newline="") as stream:
        topology = list(csv.DictReader(stream, delimiter="\t"))
    endpoint_columns = ("api_port", "lmcache_port", "lmcache_http_port")
    require([row["worker"] for row in topology] == list(ENGINES)
            and len({row["gpu"] for row in topology if row["gpu"]}) == 4
            and len({int(row[column]) for row in topology for column in endpoint_columns}) == 12,
            f"Expected four distinct GPU workers and private LMCache endpoints in {phase}")
    adapters = verify_storage(phase, summary)
    statuses = {}
    for role in ENGINES:
        adapter = adapters[role]
        status_paths = [phase / f"cache-{role}-status.json"]
        if "storage_mode" in summary:
            status_paths.append(phase / f"cache-{role}-final-status.json")
        for path in status_paths:
            status = read_json(path)
            storage = status["storage_manager"]
            l2 = storage["l2_adapters"]
            expected_count = int(adapter is not None)
            require(status["is_healthy"] is True and status["engine_type"] == "MPCacheServer"
                    and status["chunk_size"] == 256 and status["p2p_enabled"] is False
                    and len(status["registered_gpu_ids"]) == 1
                    and storage["l1_capacity_bytes_by_backend"] == {"dram": 2 * 1024**3}
                    and storage["num_l2_adapters"] == len(l2) == expected_count,
                    f"Expected a healthy private 2 GiB DRAM cache with {expected_count} L2 adapters in {path}")
            if adapter is not None:
                require(l2[0]["is_healthy"] is True and l2[0]["type"] == "FSL2Adapter"
                        and l2[0]["base_path"] == adapter["base_path"],
                        f"Filesystem L2 status differs from its storage receipt in {path}")
            statuses[role] = status
    return [f"http://127.0.0.1:{row['api_port']}" for row in topology], statuses


def verify_response(path, ids):
    reply = read_json(path)
    choice = reply["choices"][0]
    require(choice["prompt_token_ids"] == ids and reply["usage"]["prompt_tokens"] == len(ids)
            and len(choice["token_ids"]) == 8,
            f"Raw response differs from the frozen prompt or output budget in {path}")
    return reply


def verify_l2_probe(smoke, turn, mode):
    pd = smoke / "pd"
    probe = pd / "l2-probe"
    receipt = read_json(probe / "summary.json")
    adapters = read_json(pd / "storage.json")["adapters"]
    reuse_role = "prefill" if mode == "independent-l2" else "decode0"
    ids = turn["token_ids"]
    chunks = len(ids) // 256
    salt = receipt["cache_salt"]
    require(isinstance(salt, str) and bool(salt), f"Missing isolated probe cache salt in {probe}")
    require(receipt["storage_mode"] == mode and receipt["seed_role"] == "prefill"
            and receipt["seed_path"] == adapters["prefill"]["base_path"]
            and receipt["reuse_role"] == reuse_role and receipt["reuse_path"] == adapters[reuse_role]["base_path"]
            and receipt["prompt_tokens"] == len(ids) and receipt["prompt_sha256"] == turn["prompt_sha256"],
            f"Probe storage, worker, or prompt differs in {probe}")
    seed = verify_response(probe / "seed.json", ids)
    reuse = verify_response(probe / "reuse.json", ids)
    seed_stats = seed["kv_transfer_params"]["cached_token_stats"]
    reuse_stats = reuse["kv_transfer_params"]["cached_token_stats"]
    require(receipt["seed_cached_token_stats"] == seed_stats and receipt["reuse_cached_token_stats"] == reuse_stats
            and seed_stats["num_vllm_cached_tokens"] == seed_stats["num_lmcache_cached_tokens"] == 0
            and reuse_stats["num_vllm_cached_tokens"] == 0
            and reuse_stats["num_lmcache_extra_cached_tokens"] >= chunks * 256
            and receipt["output_token_ids_match"] is True
            and seed["choices"][0]["token_ids"] == reuse["choices"][0]["token_ids"],
            f"Probe did not verify a cold seed and a matching LMCache GPU restore in {probe}")
    for phase, names in (("seed", {"l2_chunks_stored"}), ("reuse", {"l2_chunks_loaded", "gpu_chunks_restored"})):
        metrics = {metric: name for metric, name in PROBE_METRICS.items() if name in names}
        before, after = (read_metrics(probe / f"{phase}-{when}.prom", metrics, salt)
                         for when in ("before", "after"))
        for name in names:
            observed = after.get(name, 0) - before.get(name, 0)
            require(observed == receipt[name] and observed >= chunks,
                    f"Expected at least {chunks} verified probe chunks for {name} in {probe}")
    if mode == "independent-l2":
        cleared = read_json(probe / "clear-l1.json")
        status = read_json(probe / "cleared-l1-status.json")
        reset = read_json(probe / "reset-prefix-cache.json")
        require(cleared["cleared"] == {"tier": "l1"} and status["storage_manager"]["l1_usage"][0] == 0
                and reset["success"] is True,
                f"Expected the prefill DRAM and GPU prefix caches to be cleared in {probe}")


def verify_attempt(attempt, summary, count, job, cohort, expected_pins, mode):
    turns, context = RUNS[count]
    pd = attempt / "pd"
    require(not ((pd / "blend.json").exists() or (pd / "paired-probe.json").exists()),
            f"Prefix report cannot package experimental Blend evidence in {attempt}")
    receipt = read_json(attempt / "build-receipt.json")
    source = (attempt / "source-commit.txt").read_text().strip()
    launcher = (attempt / "launcher-commit.txt").read_text().strip()
    require(re.fullmatch(r"[0-9a-f]{40}", source) and source == launcher == receipt["project_commit"],
            f"Build and launcher commits differ in {attempt}")
    require((receipt["build_mode"], receipt["deployment"], str(receipt["slurm_job_id"]), receipt["host"],
             receipt["torch_cuda"]) == ("source", DEPLOYMENT, str(job), "gpu-grad-01", "13.2")
            and set(receipt["native_extensions"]) == {"vllm", "lmcache"} and "lmcache" in receipt["versions"]
            and re.search(r"(?im)^lmcache\s*(?:[=@]|$)", (attempt / "packages.txt").read_text())
            and (attempt / "deployment.txt").read_text().strip() == DEPLOYMENT,
            f"Expected a branch-native per-engine MP CUDA source build for job {job} in {attempt}")
    pins = {name: {"commit": commit, "tree": tree} for name, commit, tree in (
        line.split("\t") for line in (attempt / "upstream-pins.tsv").read_text().splitlines()
    )}
    require(pins == receipt["upstream_base"] == expected_pins, f"Unexpected source pins in {attempt}")
    with (attempt / "gpus.csv").open(newline="") as stream:
        gpus = list(csv.DictReader(stream, skipinitialspace=True))
    require(len(gpus) == len({row["uuid"] for row in gpus}) == 4
            and all(row["uuid"].startswith("GPU-") and int(row["driver_version"].split(".")[0]) >= 580
                    for row in gpus)
            and {row["compute_cap"] for row in gpus} <= set(receipt["cuda_architectures"].split(";")),
            f"Expected four CUDA GPUs covered by the build in {attempt}")
    require(digest(attempt / "manifest.json") == MANIFEST_SHA and digest(attempt / "cohort.json.gz") == COHORT_SHA,
            f"Frozen input digests differ in {attempt}")
    settings = {
        "deployment": DEPLOYMENT, "num_prefillers": 1, "num_decoders": 3, "routing_policy": "round-robin",
        "model": cohort["model"], "model_revision": cohort["model_revision"], "layout": "chat",
        "cohort_sha256": COHORT_SHA, "max_model_len": context, "gpu_memory_utilization": 0.90,
        "concurrent_conversations": count, "conversations_verified": count, "turns_verified": turns,
        "lmcache_cpu_capacity_gib": 8, "lmcache_cpu_capacity_gib_per_cache": 2, "lmcache_chunk_tokens": 256,
    }
    require(all(summary.get(key) == value for key, value in settings.items()), f"Replay settings differ in {attempt}")
    validate_run(pd / "summary.json", summary, count, per_engine_mp=True)
    require(storage_mode(summary) == mode, f"Expected storage mode {mode} in {attempt}")
    worker_urls, statuses = verify_per_engine_caches(pd, summary)
    prefill, *decoders = worker_urls
    router = read_json(pd / "router.json")
    version = receipt["versions"]["vllm-router"]
    args = router["args"]
    readiness = router["readiness"]
    require(summary["router"] == {"implementation": "vllm-router", "version": version}
            and router["implementation"] == "vllm-router" and router["version"] == version
            and f"vllm-router=={version}" in (attempt / "packages.txt").read_text().splitlines()
            and readiness["prefill"] == {"healthy": 1, "total": 1}
            and readiness["decode"] == {"healthy": 3, "total": 3}
            and "--vllm-pd-disaggregation" in args and "--disable-retries" in args
            and [value for flag, value in zip(args, args[1:]) if flag == "--kv-connector"] == ["nixl"]
            and [value for flag, value in zip(args, args[1:]) if flag == "--policy"] == ["round_robin"]
            and [value for flag, value in zip(args, args[1:]) if flag == "--prefill"] == [prefill]
            and [value for flag, value in zip(args, args[1:]) if flag == "--decode"] == decoders
            and (pd / "router.log").stat().st_size > 0,
            f"Expected a pinned round-robin vLLM Router for the worker endpoints in {attempt}")

    expected = []
    for conversation in cohort["conversations"][:count]:
        identifier = conversation["conversation_id"]
        prompt_receipts = []
        for turn in conversation["turns"]:
            number, ids = turn["turn"], turn["token_ids"]
            prompt_receipts.append({"turn": number, "prompt_tokens": len(ids), "prompt_sha256": turn["prompt_sha256"]})
            path = pd / "conversations" / identifier / f"turn-{number}.json"
            verify_response(path, ids)
        expected.append({"conversation_id": identifier, "turns": prompt_receipts})
    require(summary["conversations"] == expected, f"Ordered prompt receipts differ in {attempt}")

    nixl, completed = summary["decoder_nixl_delta"], summary["decoder_completed_requests"]
    require(nixl.keys() == completed.keys() == set(DECODERS), f"Missing decoder evidence in {attempt}")
    for role in DECODERS:
        before, after = (read_metrics(pd / f"{role}-{phase}.prom", NIXL_METRICS) for phase in ("before", "after"))
        require(before.keys() == after.keys() == set(NIXL_METRICS.values()),
                f"Missing native NIXL counters in {pd}/{role}")
        delta = {key: after[key] - before[key] for key in after}
        replies = delta.pop("completed")
        require(delta == nixl[role] and delta["transfers"] > 0 and delta["bytes"] > 0 and delta["failures"] == 0
                and replies == completed[role] > 0, f"Unverified NIXL or completed requests in {attempt}/{role}")
    summed = {key: sum(nixl[role][key] for role in DECODERS) for key in ("bytes", "transfers", "failures")}
    counts = completed.values()
    require(summary["run_nixl_delta"] == summed and sum(counts) == turns and max(counts) - min(counts) <= 1,
            f"Expected a round-robin split of verified turns and matching aggregate NIXL counters in {attempt}")
    l2_cache = summary.get("l2_delta_by_worker")
    metrics = CACHE_METRICS | {metric: f"l2_{name}" for metric, name in L2_METRICS.items()} | {
        CACHE_MEMORY: CACHE_MEMORY,
        CACHE_PREFETCH: CACHE_PREFETCH,
    }
    cache = summary["lmcache_delta_by_worker"]
    require(cache.keys() == set(ENGINES), f"Expected a cache receipt for every worker in {attempt}")
    drained = True
    for role, endpoint in zip(ENGINES, CACHE_ROLES, strict=True):
        before, after = (read_metrics(pd / f"{endpoint}-{phase}.prom", metrics) for phase in ("before", "after"))
        require(CACHE_MEMORY in before and CACHE_MEMORY in after, f"Missing native LMCache CPU gauge in {pd}/{role}")
        delta = {key: after.get(key, 0) - before.get(key, 0) for key in CACHE_METRICS.values()}
        require(all(value >= 0 for value in delta.values()) and delta == cache[role],
                f"Unverified per-engine LMCache counter deltas in {attempt}/{role}")
        if l2_cache is not None:
            l2_delta = {key: after.get(f"l2_{key}", 0) - before.get(f"l2_{key}", 0) for key in L2_METRICS.values()}
            require(all(value >= 0 for value in l2_delta.values()) and l2_delta == l2_cache[role],
                    f"Unverified filesystem L2 counter deltas in {attempt}/{role}")
        drained &= all(after.get(f"{kind}_requests_submitted", 0) <= after.get(f"{kind}_requests_finished", 0)
                       for kind in ("store", "retrieve")) and after.get(CACHE_PREFETCH, 0) == 0
        if mode != "memory":
            controller = statuses[role]["storage_manager"]["store_controller"]
            drained &= all(controller[key] == 0 for key in ("pending_keys_count", "queued_keys_count",
                                                            "in_flight_task_count"))
    require(cache["prefill"]["chunks_written_to_cpu"] > 0, f"Missing prefill cache stores in {attempt}")
    require(summary["lmcache_transfers_drained"] is drained, f"LMCache drain receipt differs in {attempt}")
    if mode != "memory":
        require(drained and sum(deltas["store_io_samples"] for deltas in l2_cache.values()) > 0,
                f"Expected completed and drained filesystem L2 writes in {attempt}")
    with gzip.open(pd / "native-metrics.jsonl.gz", "rt", encoding="utf-8") as stream:
        snapshots = {}
        for line in stream:
            row = json.loads(line)
            if row["phase"] in ("before", "after"):
                snapshots[row["worker"], row["phase"]] = row["prometheus"]
    for role in WORKERS:
        for phase in ("before", "after"):
            path = pd / f"{role}-{phase}.prom"
            require(snapshots.get((role, phase)) == path.read_text(), f"Timestamped scrape differs from {path}")
    require((attempt / "build.log").stat().st_size > 0, f"Missing build log in {attempt}")
    return receipt, gpus


def write_readme(package, job, attempts, receipt, gpus, archive_name):
    commit = receipt["project_commit"]
    pins = receipt["upstream_base"]
    smoke = attempts[1][1]
    smoke_summary = attempts[1][2]
    mode = storage_mode(smoke_summary)
    campaign = {count: (package / "evidence" / path / "pd/summary.json", summary)
                for count, (_, path, summary) in attempts.items() if count in CAMPAIGN_COUNTS}
    readme = package / "README.md"
    body = render(readme, campaign, {}).partition("\n\n")[2]
    rows = [
        f"# Per-engine LMCache MP 1P+3D on Slurm job {job}", "",
        f"The source build ran on `{receipt['host']}` with four {gpus[0]['name']} GPUs, "
        f"driver `{gpus[0]['driver_version']}`, and CUDA `{receipt['torch_cuda']}`.", "",
        "P and D0–D2 each use their own LMCache MP server with 2 GiB of CPU memory and 256-token chunks.", "",
        f"Storage mode `{mode}`.",
        *([f"[Storage configuration](evidence/{smoke}/pd/storage.json)"] if "storage_mode" in smoke_summary else []),
        "",
        f"[Build and launcher commit](https://github.com/Kibnelson/evidence_store_2/commit/{commit}) · "
        f"[Build receipt](evidence/{smoke}/build-receipt.json) · [Source pins](evidence/{smoke}/upstream-pins.tsv) · "
        f"[GPU inventory](evidence/{smoke}/gpus.csv)", "",
        f"Pinned vLLM at `{pins['vllm']['commit']}` and LMCache at `{pins['lmcache']['commit']}`.", "",
        "## Five-turn PD smoke", "",
        f"D0, D1, and D2 completed {' / '.join(str(smoke_summary['decoder_completed_requests'][role]) for role in DECODERS)} "
        f"requests. NIXL recorded {smoke_summary['run_nixl_delta']['transfers']} transfers and "
        f"{smoke_summary['run_nixl_delta']['failures']} failures. "
        f"[Smoke summary](evidence/{smoke}/pd/summary.json) · "
        f"[Worker topology](evidence/{smoke}/pd/topology.tsv) · "
        f"[Router version and command](evidence/{smoke}/pd/router.json)", "",
        " · ".join(f"[{role} cache status](evidence/{smoke}/pd/cache-{role}-status.json)" for role in ENGINES), "",
    ]
    if mode != "memory":
        probe = read_json(attempts[1][0] / "pd/l2-probe/summary.json")
        rows += [
            "## Separate filesystem L2 smoke probe",
            "",
            f"Prefill stored {probe['l2_chunks_stored']} chunks. "
            f"The `{probe['reuse_role']}` worker read {probe['l2_chunks_loaded']} chunks from the filesystem "
            f"and restored {probe['gpu_chunks_restored']} to its GPU. This probe follows the timed replay.",
            f"[Probe evidence](evidence/{smoke}/pd/l2-probe/summary.json)",
            "",
        ]
    rows += ["## Concurrent campaign", "", body.rstrip(), ""]
    with (attempts[1][0] / "build.log").open(encoding="utf-8", errors="replace") as stream:
        build_tmp = next((line.removeprefix("Build temporary directory ").strip() for line in stream
                          if line.startswith("Build temporary directory ")), "")
    if build_tmp:
        rows += [f"Build temporary directory `{build_tmp}`.", ""]
    rows += ["## Verify and extract the raw archive", "", "The archive keeps the original attempt names, "
             "logs, raw replies, Prometheus captures, and frozen inputs. Each concurrency level has one run.", "",
             "```bash", "if command -v sha256sum >/dev/null; then", "  sha256sum -c SHA256SUMS", "else",
             "  shasum -a 256 -c SHA256SUMS", "fi", "", "mkdir -p raw",
             f"cat {archive_name}.part-* | tar -xzf - -C raw", "```", ""]
    readme.write_text("\n".join(rows), encoding="utf-8")


def campaign_attempts(campaign):
    attempts = {}
    for path in sorted(campaign.glob("results.*/pd/summary.json")):
        summary = read_json(path)
        count = summary["concurrent_conversations"]
        if type(count) is not int or count not in CAMPAIGN_COUNTS or not completed_summary(summary, count):
            continue
        require(count not in attempts, f"Duplicate completed cohort in {path}")
        attempt = path.parents[1]
        attempts[count] = attempt, Path(campaign.name, attempt.name), summary
    require(attempts.keys() == CAMPAIGN_COUNTS,
            f"Expected one completed 5-, 10-, and 20-conversation attempt in {campaign}")
    return attempts


def completed_summary(summary, count):
    turns, context = RUNS[count]
    return (isinstance(summary, dict) and summary.get("deployment") == DEPLOYMENT
            and summary.get("concurrent_conversations") == count
            and summary.get("conversations_verified") == count and summary.get("turns_verified") == turns
            and summary.get("max_model_len") == context)


def discover_attempts(results_dir, mode="memory"):
    campaigns = []
    for campaign in sorted(results_dir.glob("concurrent.*")):
        try:
            attempts = campaign_attempts(campaign)
            modes = {storage_mode(summary) for _, _, summary in attempts.values()}
        except (OSError, KeyError, ValueError, TypeError):
            continue
        if modes == {mode}:
            campaigns.append((campaign, attempts))
    require(campaigns, f"No complete 5-, 10-, and 20-conversation {mode} per-engine MP campaign found in {results_dir}")
    require(len(campaigns) == 1, "Multiple complete per-engine MP campaigns in the supplied job results. "
            + ", ".join(str(path) for path, _ in campaigns))
    campaign, attempts = campaigns[0]
    receipts = [read_json(attempt / "build-receipt.json") for attempt, _, _ in attempts.values()]
    require(all(receipt == receipts[0] for receipt in receipts), f"Build receipts differ in {campaign}")

    smokes = []
    for path in sorted(results_dir.glob("results.*/pd/summary.json")):
        attempt = path.parents[1]
        try:
            summary = read_json(path)
            receipt = read_json(attempt / "build-receipt.json")
        except (OSError, ValueError):
            continue
        if completed_summary(summary, 1) and receipt == receipts[0] and storage_mode(summary) == mode:
            smokes.append(attempt)
    require(smokes, f"No verified five-turn smoke with the same build receipt as {campaign}")
    require(len(smokes) == 1, "Multiple matching per-engine MP smoke attempts in the supplied job results. "
            + ", ".join(map(str, smokes)))
    return smokes[0], campaign


def package_results(smoke, campaign, output, job, mode="memory"):
    smoke, campaign, output = smoke.resolve(), campaign.resolve(), output.resolve()
    require(job > 0, "JOB_ID must be a positive Slurm job ID")
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            f"Output directory must be new or empty: {output}")
    require(not output.is_relative_to(smoke) and not output.is_relative_to(campaign),
            "Output directory must be outside the input captures")
    attempts = campaign_attempts(campaign)
    attempts[1] = smoke, Path(smoke.name), read_json(smoke / "pd/summary.json")
    attempts = dict(sorted(attempts.items()))
    require(digest(smoke / "cohort.json.gz") == COHORT_SHA, "Unexpected frozen cohort SHA-256")
    with gzip.open(smoke / "cohort.json.gz", "rt", encoding="utf-8") as stream:
        cohort = json.load(stream)
    require(len(cohort["conversations"]) == 25 and cohort["layout"] == "chat", "Expected the frozen 25-conversation Chat cohort")
    pins_path = Path(__file__).resolve().parents[1] / "third_party/upstream/sources.tsv"
    expected_pins = {name: {"commit": commit, "tree": tree} for name, commit, tree in (
        line.split("\t") for line in pins_path.read_text().splitlines()
    )}
    reference = verify_attempt(smoke, attempts[1][2], 1, job, cohort, expected_pins, mode)
    for count in (5, 10, 20):
        attempt, _, summary = attempts[count]
        require(verify_attempt(attempt, summary, count, job, cohort, expected_pins, mode) == reference,
                f"Build receipt or GPU inventory differs in {attempt}")
    if mode != "memory":
        roots = {read_json(attempt / "pd/storage.json")["l2_root"] for attempt, _, _ in attempts.values()}
        require(len(roots) == len(attempts), "Every filesystem L2 attempt must use a fresh scratch directory")
        verify_l2_probe(smoke, cohort["conversations"][0]["turns"][0], mode)
    output.parent.mkdir(parents=True, exist_ok=True)
    archive_suffix = str(job) if mode == "memory" else f"{mode}-{job}"
    archive_name = f"mp-per-engine-1p3d-{archive_suffix}.tar.gz"
    with TemporaryDirectory(prefix=".mp-evidence-", dir=output.parent) as temp:
        package = Path(temp) / "package"
        package.mkdir()
        archive = Path(temp) / archive_name
        with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
            for count, (attempt, path, summary) in attempts.items():
                stream.add(attempt, arcname=path.as_posix())
                evidence = package / "evidence" / path
                evidence.mkdir(parents=True)
                for name in PROVENANCE:
                    shutil.copyfile(attempt / name, evidence / name)
                (evidence / "pd").mkdir()
                for name in CACHE_EVIDENCE:
                    shutil.copyfile(attempt / "pd" / name, evidence / "pd" / name)
                if "storage_mode" in summary:
                    shutil.copyfile(attempt / "pd/storage.json", evidence / "pd/storage.json")
                    for role in ENGINES:
                        name = f"cache-{role}-final-status.json"
                        shutil.copyfile(attempt / "pd" / name, evidence / "pd" / name)
                if mode != "memory" and count == 1:
                    probe = evidence / "pd/l2-probe"
                    probe.mkdir()
                    shutil.copyfile(attempt / "pd/l2-probe/summary.json", probe / "summary.json")
        with archive.open("rb") as stream:
            for index, part in enumerate(iter(lambda: stream.read(PART_BYTES), b"")):
                (package / f"{archive_name}.part-{index:03d}").write_bytes(part)
        write_readme(package, job, attempts, *reference, archive_name)
        files = sorted(path for path in package.rglob("*") if path.is_file())
        (package / "SHA256SUMS").write_text("".join(f"{digest(path)}  {path.relative_to(package)}\n" for path in files))
        package.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="Slurm job results directory")
    parser.add_argument("--storage-mode", choices=STORAGE_MODES, default="memory",
                        help="storage mode to publish (default: memory)")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("job_id", type=int)
    args = parser.parse_args()
    try:
        smoke, campaign = discover_attempts(args.results_dir, args.storage_mode)
        print(f"Selected smoke {smoke}", flush=True)
        print(f"Selected campaign {campaign}", flush=True)
        package_results(smoke, campaign, args.output_dir, args.job_id, args.storage_mode)
    except (OSError, KeyError, ValueError, TypeError, IndexError, ArithmeticError, tarfile.TarError) as error:
        parser.exit(1, f"Per-engine MP results verification failed: {error}\n")
    print(f"Verified per-engine MP results and wrote {args.output_dir / 'README.md'}")


if __name__ == "__main__":
    main()
