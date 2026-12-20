#!/usr/bin/env python3
"""Verify a branch-native LMCache P2P capture and package it for Git."""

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

from upstream_pd_p2p_report import render, validate_probe, validate_run


RUNS = {1: (5, 2048), 5: (34, 4096), 10: (69, 4096), 20: (147, 4096)}
CAMPAIGN_COUNTS = RUNS.keys() - {1}
DECODERS = ("decode0", "decode1", "decode2")
ENGINES = ("prefill", *DECODERS)
CACHES = tuple(f"lmcache_{role}" for role in ENGINES)
WORKERS = (*ENGINES, *CACHES)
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
    "lmcache_mp_l2_prefetch_load_completed_chunks_total": "chunks_loaded_from_peer",
}
CACHE_MEMORY = "lmcache_mp_l1_memory_usage_bytes"
CACHE_JOBS = ("lmcache_mp_active_prefetch_jobs", "lmcache_mp_active_p2p_lookup_jobs")
METRIC_LINE = re.compile(r"^([^\s{#]+)(?:\{([^}]*)\})?\s+(\S+)")
SUCCESS_REASON = re.compile(r'(?:^|,)\s*finished_reason="(?:length|stop)"(?:,|$)')
PROVENANCE = ("source-commit.txt", "launcher-commit.txt", "upstream-pins.tsv", "build-receipt.json",
              "deployment.txt", "gpus.csv", "packages.txt")
CACHE_EVIDENCE = ("topology.tsv", "coordinator-instances.json", "summary.json",
                  *(f"cache-{role}-status.json" for role in ENGINES))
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


def read_metrics(path, metrics):
    totals = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            match = METRIC_LINE.match(line)
            if not match or match[1] not in metrics:
                continue
            field = metrics[match[1]]
            if field == "completed" and not SUCCESS_REASON.search(match[2] or ""):
                continue
            value = Decimal(match[3])
            require(value.is_finite() and value >= 0 and value == int(value), f"Invalid counter in {path}")
            totals[field] = totals.get(field, 0) + int(value)
    return totals


def verify_peer_topology(phase):
    with (phase / "topology.tsv").open(newline="") as stream:
        topology = list(csv.DictReader(stream, delimiter="\t"))
    require([row["worker"] for row in topology] == list(ENGINES)
            and len({row["gpu"] for row in topology if row["gpu"]}) == 4
            and len({row["api_port"] for row in topology}) == 4
            and len({row["lmcache_port"] for row in topology}) == 4
            and all(int(row["lmcache_http_port"]) == int(row["lmcache_port"]) + 1 for row in topology),
            f"Expected four distinct GPU workers and LMCache endpoints in {phase}")
    registrations = read_json(phase / "coordinator-instances.json")["instances"]
    instances = {item["instance_id"]: item for item in registrations}
    require(len(registrations) == 4 and instances.keys() == set(ENGINES)
            and all(instances[row["worker"]]["http_port"] == int(row["lmcache_http_port"]) for row in topology),
            f"Coordinator registrations differ from the four-worker topology in {phase}")
    for role in ENGINES:
        status = read_json(phase / f"cache-{role}-status.json")
        peers = set(ENGINES) - {role}
        storage = status["storage_manager"]
        adapters = storage["l2_adapters"]
        require(status["is_healthy"] is True and status["engine_type"] == "MPCacheServer"
                and status["chunk_size"] == 256 and status["p2p_enabled"] is True
                and status["p2p_state"] == "registered" and status["p2p_peer_count"] == len(peers)
                and set(status["p2p_peers"]) == peers and len(status["registered_gpu_ids"]) == 1
                and storage["l1_capacity_bytes_by_backend"] == {"dram": 2 * 1024**3}
                and storage["num_l2_adapters"] == len(adapters) == len(peers)
                and all(adapter["type"] == "P2PL2Adapter" and adapter["write_enabled"] is False
                        for adapter in adapters)
                and {adapter["peer_transfer_channel_server_url"] for adapter in adapters}
                == {instances[peer]["p2p_advertised_url"] for peer in peers},
                f"Expected a healthy 2 GiB DRAM LMCache connected to all three peers in {phase}/{role}")
    return [f"http://127.0.0.1:{row['api_port']}" for row in topology]


def verify_router(attempt, summary, receipt, workers):
    phase = attempt / "pd"
    path = phase / "router.json"
    version = receipt["versions"].get("vllm-router")
    if version is None:
        require("router" not in summary and not path.exists() and not (phase / "router.log").exists(),
                f"Unexpected standalone router evidence for an example-proxy build in {attempt}")
        return
    router = read_json(path)
    args = router["args"]
    readiness = router["readiness"]
    prefill, *decoders = workers
    identity = {"implementation": "vllm-router", "version": version}
    require(summary["router"] == identity
            and all(router[key] == value for key, value in identity.items())
            and f"vllm-router=={version}" in (attempt / "packages.txt").read_text().splitlines()
            and readiness["prefill"] == {"healthy": 1, "total": 1}
            and readiness["decode"] == {"healthy": len(decoders), "total": len(decoders)}
            and "--vllm-pd-disaggregation" in args and "--disable-retries" in args
            and [value for flag, value in zip(args, args[1:]) if flag == "--kv-connector"] == ["nixl"]
            and [value for flag, value in zip(args, args[1:]) if flag == "--policy"] == ["round_robin"]
            and [value for flag, value in zip(args, args[1:]) if flag == "--prefill"] == [prefill]
            and [value for flag, value in zip(args, args[1:]) if flag == "--decode"] == decoders
            and (phase / "router.log").stat().st_size > 0,
            f"Expected a pinned round-robin vLLM Router for the worker endpoints in {attempt}")


def verify_response(path, ids):
    reply = read_json(path)
    choice = reply["choices"][0]
    require(choice["prompt_token_ids"] == ids and reply["usage"]["prompt_tokens"] == len(ids)
            and len(choice["token_ids"]) == 8,
            f"Raw response differs from the frozen prompt or output budget in {path}")
    return reply


def verify_probe(smoke, summary, turn):
    probe = smoke / "cache-probe"
    verify_peer_topology(probe)
    path = probe / "summary.json"
    receipt = read_json(path)
    validate_probe(path, receipt, summary)
    require(receipt["manifest_sha256"] == MANIFEST_SHA
            and receipt["reuse_cached_token_stats"]["num_lmcache_extra_cached_tokens"] >= 512,
            f"Unexpected smoke manifest or reuse token count in {probe}")
    seed = verify_response(probe / "seed.json", turn["token_ids"])
    reuse = verify_response(probe / "reuse.json", turn["token_ids"])
    require(seed["choices"][0]["token_ids"] == reuse["choices"][0]["token_ids"]
            and seed["kv_transfer_params"]["cached_token_stats"] == receipt["seed_cached_token_stats"]
            and reuse["kv_transfer_params"]["cached_token_stats"] == receipt["reuse_cached_token_stats"],
            f"Direct probe replies differ from the verified cache receipt in {probe}")
    probe_counts = (
        ("seed-before", "seed-store", "store_requests_completed", "completed_seed_stores"),
        ("reuse-before", "reuse-after", "chunks_loaded_to_gpu", "chunks_restored_to_reuse_gpu"),
        ("peer-before", "peer-after", "chunks_loaded_from_peer", "chunks_loaded_from_peer"),
    )
    for before, after, field, receipt_key in probe_counts:
        counter = next(name for name, key in CACHE_METRICS.items() if key == field)
        initial, final = (read_metrics(probe / f"{snapshot}.prom", {counter: field}).get(field, 0)
                          for snapshot in (before, after))
        require(final - initial == receipt[receipt_key] > 0, f"Native cache probe {field} differs in {probe}")
    return receipt


def verify_attempt(attempt, summary, count, job, cohort, expected_pins):
    turns, context = RUNS[count]
    pd = attempt / "pd"
    receipt = read_json(attempt / "build-receipt.json")
    source = (attempt / "source-commit.txt").read_text().strip()
    launcher = (attempt / "launcher-commit.txt").read_text().strip()
    require(re.fullmatch(r"[0-9a-f]{40}", source) and source == launcher == receipt["project_commit"],
            f"Build and launcher commits differ in {attempt}")
    require((receipt["build_mode"], receipt["deployment"], str(receipt["slurm_job_id"]), receipt["host"],
             receipt["torch_cuda"]) == ("source", "p2p", str(job), "gpu-grad-01", "13.2")
            and set(receipt["native_extensions"]) == {"vllm", "lmcache"} and "lmcache" in receipt["versions"]
            and re.search(r"(?im)^lmcache\s*(?:[=@]|$)", (attempt / "packages.txt").read_text())
            and (attempt / "deployment.txt").read_text().strip() == "p2p",
            f"Expected a branch-native P2P CUDA source build for job {job} in {attempt}")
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
        "deployment": "p2p", "num_prefillers": 1, "num_decoders": 3, "routing_policy": "round-robin",
        "model": cohort["model"], "model_revision": cohort["model_revision"], "layout": "chat",
        "cohort_sha256": COHORT_SHA, "max_model_len": context, "gpu_memory_utilization": 0.90,
        "concurrent_conversations": count, "conversations_verified": count, "turns_verified": turns,
        "lmcache_cpu_capacity_gib": 8, "lmcache_cpu_capacity_gib_per_cache": 2, "lmcache_chunk_tokens": 256,
    }
    require(all(summary.get(key) == value for key, value in settings.items()), f"Replay settings differ in {attempt}")
    validate_run(pd / "summary.json", summary, count, "P2P")
    workers = verify_peer_topology(pd)
    verify_router(attempt, summary, receipt, workers)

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
    metrics = CACHE_METRICS | {name: name for name in (CACHE_MEMORY, *CACHE_JOBS)}
    cache = summary["p2p_lmcache_delta"]
    require(cache.keys() == set(ENGINES), f"Missing per-worker LMCache receipts in {attempt}")
    drained = True
    for role, endpoint in zip(ENGINES, CACHES, strict=True):
        before, after = (read_metrics(pd / f"{endpoint}-{phase}.prom", metrics) for phase in ("before", "after"))
        require(CACHE_MEMORY in before and CACHE_MEMORY in after, f"Missing native LMCache CPU gauge in {pd}/{role}")
        cache_delta = {key: after.get(key, 0) - before.get(key, 0) for key in CACHE_METRICS.values()}
        require(all(value >= 0 for value in cache_delta.values()) and cache_delta == cache[role],
                f"Unverified P2P LMCache counter deltas in {attempt}/{role}")
        drained &= all(after.get(f"{kind}_requests_submitted", 0) <= after.get(f"{kind}_requests_finished", 0)
                       for kind in ("store", "retrieve")) and all(after.get(gauge, 0) == 0 for gauge in CACHE_JOBS)
    require(summary["lmcache_transfers_drained"] is drained, f"P2P drain receipt differs in {attempt}")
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


def write_readme(package, job, attempts, receipt, gpus, archive_name, probe):
    commit = receipt["project_commit"]
    pins = receipt["upstream_base"]
    smoke = attempts[1][1]
    smoke_summary = attempts[1][2]
    probe_path = package / "evidence" / smoke / "cache-probe/summary.json"
    campaign = {count: (package / "evidence" / path / "pd/summary.json", summary)
                for count, (_, path, summary) in attempts.items() if count in CAMPAIGN_COUNTS}
    readme = package / "README.md"
    body = render(readme, {"P2P": campaign}, (probe_path, probe)).partition("\n\n")[2]
    router_link = (f" · [Router version and command](evidence/{smoke}/pd/router.json)"
                   if "router" in smoke_summary else "")
    rows = [
        f"# Branch-native LMCache P2P 1P+3D on Slurm job {job}", "",
        f"The source build ran on `{receipt['host']}` with four {gpus[0]['name']} GPUs, "
        f"driver `{gpus[0]['driver_version']}`, and CUDA `{receipt['torch_cuda']}`.", "",
        "P and D0–D2 each run one LMCache server with 2 GiB of CPU memory and 256-token chunks. "
        "Each server registered the other three peers.", "",
        f"[Build and launcher commit](https://github.com/Kibnelson/evidence_store_2/commit/{commit}) · "
        f"[Build receipt](evidence/{smoke}/build-receipt.json) · [Source pins](evidence/{smoke}/upstream-pins.tsv) · "
        f"[GPU inventory](evidence/{smoke}/gpus.csv)", "",
        f"Pinned vLLM at `{pins['vllm']['commit']}` and LMCache at `{pins['lmcache']['commit']}`.", "",
        "## Five-turn PD smoke", "",
        "The replay started fresh workers and caches after the direct peer probe. "
        f"D0, D1, and D2 completed {' / '.join(str(smoke_summary['decoder_completed_requests'][role]) for role in DECODERS)} "
        f"requests. NIXL recorded {smoke_summary['run_nixl_delta']['transfers']} transfers and "
        f"{smoke_summary['run_nixl_delta']['failures']} failures. "
        f"[Smoke summary](evidence/{smoke}/pd/summary.json) · "
        f"[Peer registrations](evidence/{smoke}/pd/coordinator-instances.json) · "
        f"[Worker topology](evidence/{smoke}/pd/topology.tsv){router_link}", "",
        "## Concurrent campaign", "", body.rstrip(), "",
    ]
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
        try:
            summary = read_json(path)
            count = summary["concurrent_conversations"]
        except (OSError, KeyError, TypeError, ValueError):
            continue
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
    return (isinstance(summary, dict) and summary.get("deployment") == "p2p"
            and summary.get("concurrent_conversations") == count
            and summary.get("conversations_verified") == count and summary.get("turns_verified") == turns
            and summary.get("max_model_len") == context)


def discover_attempts(results_dir):
    campaigns = []
    for campaign in sorted(results_dir.glob("concurrent-1p3d.*")):
        try:
            attempts = campaign_attempts(campaign)
        except (OSError, KeyError, ValueError, TypeError):
            continue
        campaigns.append((campaign, attempts))
    require(campaigns, f"No complete 5-, 10-, and 20-conversation P2P campaign found in {results_dir}")
    require(len(campaigns) == 1, "Multiple complete P2P campaigns in the supplied job results. "
            + ", ".join(str(path) for path, _ in campaigns))
    campaign, attempts = campaigns[0]
    receipts = [read_json(attempt / "build-receipt.json") for attempt, _, _ in attempts.values()]
    require(all(receipt == receipts[0] for receipt in receipts), f"Build receipts differ in {campaign}")

    smokes = []
    for path in sorted(results_dir.glob("smoke-1p3d.*/results.*/pd/summary.json")):
        attempt = path.parents[1]
        try:
            summary = read_json(path)
            receipt = read_json(attempt / "build-receipt.json")
        except (OSError, ValueError):
            continue
        if completed_summary(summary, 1) and receipt == receipts[0] and (attempt / "cache-probe/summary.json").is_file():
            smokes.append(attempt)
    require(smokes, f"No verified five-turn smoke with the same build receipt as {campaign}")
    require(len(smokes) == 1, "Multiple matching P2P smoke attempts in the supplied job results. "
            + ", ".join(map(str, smokes)))
    return smokes[0], campaign


def package_results(smoke, campaign, output, job):
    smoke, campaign, output = smoke.resolve(), campaign.resolve(), output.resolve()
    require(job > 0, "JOB_ID must be a positive Slurm job ID")
    require(not output.exists() or (output.is_dir() and not any(output.iterdir())),
            f"Output directory must be new or empty: {output}")
    require(not output.is_relative_to(smoke) and not output.is_relative_to(campaign),
            "Output directory must be outside the input captures")
    attempts = campaign_attempts(campaign)
    attempts[1] = smoke, Path(smoke.parent.name, smoke.name), read_json(smoke / "pd/summary.json")
    attempts = dict(sorted(attempts.items()))
    require(digest(smoke / "cohort.json.gz") == COHORT_SHA, "Unexpected frozen cohort SHA-256")
    with gzip.open(smoke / "cohort.json.gz", "rt", encoding="utf-8") as stream:
        cohort = json.load(stream)
    require(len(cohort["conversations"]) == 25 and cohort["layout"] == "chat", "Expected the frozen 25-conversation Chat cohort")
    pins_path = Path(__file__).resolve().parents[1] / "third_party/upstream/sources.tsv"
    expected_pins = {name: {"commit": commit, "tree": tree} for name, commit, tree in (
        line.split("\t") for line in pins_path.read_text().splitlines()
    )}
    reference = verify_attempt(smoke, attempts[1][2], 1, job, cohort, expected_pins)
    probe = verify_probe(smoke, attempts[1][2], cohort["conversations"][0]["turns"][0])
    for count in (5, 10, 20):
        attempt, _, summary = attempts[count]
        require(verify_attempt(attempt, summary, count, job, cohort, expected_pins) == reference,
                f"Build receipt or GPU inventory differs in {attempt}")
    output.parent.mkdir(parents=True, exist_ok=True)
    archive_name = f"p2p-1p3d-{job}.tar.gz"
    with TemporaryDirectory(prefix=".p2p-evidence-", dir=output.parent) as temp:
        package = Path(temp) / "package"
        package.mkdir()
        archive = Path(temp) / archive_name
        with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
            for count, (attempt, path, _) in attempts.items():
                stream.add(attempt, arcname=path.as_posix())
                evidence = package / "evidence" / path
                evidence.mkdir(parents=True)
                for name in PROVENANCE:
                    shutil.copyfile(attempt / name, evidence / name)
                for phase in (("pd", "cache-probe") if count == 1 else ("pd",)):
                    (evidence / phase).mkdir()
                    for name in CACHE_EVIDENCE:
                        shutil.copyfile(attempt / phase / name, evidence / phase / name)
                if "router" in attempts[count][2]:
                    shutil.copyfile(attempt / "pd/router.json", evidence / "pd/router.json")
        with archive.open("rb") as stream:
            for index, part in enumerate(iter(lambda: stream.read(PART_BYTES), b"")):
                (package / f"{archive_name}.part-{index:03d}").write_bytes(part)
        write_readme(package, job, attempts, *reference, archive_name, probe)
        files = sorted(path for path in package.rglob("*") if path.is_file())
        (package / "SHA256SUMS").write_text("".join(f"{digest(path)}  {path.relative_to(package)}\n" for path in files))
        package.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, required=True, help="Slurm job results directory")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("job_id", type=int)
    args = parser.parse_args()
    try:
        smoke, campaign = discover_attempts(args.results_dir)
        print(f"Selected smoke {smoke}", flush=True)
        print(f"Selected campaign {campaign}", flush=True)
        package_results(smoke, campaign, args.output_dir, args.job_id)
    except (OSError, KeyError, ValueError, TypeError, IndexError, ArithmeticError, tarfile.TarError) as error:
        parser.exit(1, f"P2P results verification failed: {error}\n")
    print(f"Verified P2P results and wrote {args.output_dir / 'README.md'}")


if __name__ == "__main__":
    main()
