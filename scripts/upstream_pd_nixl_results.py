#!/usr/bin/env python3
"""Verify a branch-native NIXL capture and package the evidence for Git."""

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


RUNS = {1: (5, 2048), 5: (34, 4096), 10: (69, 4096), 20: (147, 4096)}
CAMPAIGN_COUNTS = RUNS.keys() - {1}
DECODERS = ("decode0", "decode1", "decode2")
WORKERS = ("prefill", *DECODERS)
MANIFEST_SHA = "7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f"
COHORT_SHA = "1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d"
METRICS = {
    "vllm:nixl_bytes_transferred_sum": "bytes",
    "vllm:nixl_bytes_transferred_count": "transfers",
    "vllm:nixl_num_failed_transfers_total": "failures",
    "vllm:request_success_total": "completed",
}
METRIC_LINE = re.compile(r"^([^\s{#]+)(?:\{([^}]*)\})?\s+(\S+)")
SUCCESS_REASON = re.compile(r'(?:^|,)\s*finished_reason="(?:length|stop)"(?:,|$)')
PROVENANCE = ("source-commit.txt", "launcher-commit.txt", "upstream-pins.tsv", "build-receipt.json",
              "gpus.csv", "packages.txt")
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


def read_metrics(path):
    totals = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            match = METRIC_LINE.match(line)
            if not match or match[1] not in METRICS:
                continue
            field = METRICS[match[1]]
            if field == "completed" and not SUCCESS_REASON.search(match[2] or ""):
                continue
            value = Decimal(match[3])
            require(value.is_finite() and value >= 0 and value == int(value), f"Invalid counter in {path}")
            totals[field] = totals.get(field, 0) + int(value)
    require(totals.keys() == set(METRICS.values()), f"Missing native counters in {path}")
    return totals


def verify_router(attempt, summary, receipt):
    pd = attempt / "pd"
    path = pd / "router.json"
    version = receipt["versions"].get("vllm-router")
    packages = (attempt / "packages.txt").read_text().splitlines()
    if version is None:
        require("router" not in summary and not path.exists()
                and not any(line.startswith("vllm-router==") for line in packages),
                f"Inconsistent historical router evidence in {attempt}")
        return

    router = read_json(path)
    identity = {"implementation": "vllm-router", "version": version}
    args = router["args"]
    options = list(zip(args, args[1:]))
    prefill = [value for flag, value in options if flag == "--prefill"]
    decoders = [value for flag, value in options if flag == "--decode"]
    ports = [int(value) for flag, value in options if flag == "--port"]
    base = ports[0] - len(WORKERS) if len(ports) == 1 else 0
    require(summary["router"] == identity and all(router[key] == value for key, value in identity.items())
            and f"vllm-router=={version}" in packages
            and router["readiness"]["prefill"] == {"healthy": 1, "total": 1}
            and router["readiness"]["decode"] == {"healthy": 3, "total": 3}
            and "--vllm-pd-disaggregation" in args and "--disable-retries" in args
            and [value for flag, value in options if flag == "--kv-connector"] == ["nixl"]
            and [value for flag, value in options if flag == "--policy"] == ["round_robin"]
            and base >= 1024 and prefill == [f"http://127.0.0.1:{base}"]
            and decoders == [f"http://127.0.0.1:{base + offset}" for offset in range(1, len(WORKERS))]
            and (pd / "router.log").stat().st_size > 0,
            f"Expected a pinned round-robin vLLM Router for all workers in {attempt}")


def verify_attempt(attempt, summary, count, job, cohort, expected_pins):
    turns, context = RUNS[count]
    pd = attempt / "pd"
    receipt = read_json(attempt / "build-receipt.json")
    source = (attempt / "source-commit.txt").read_text().strip()
    launcher = (attempt / "launcher-commit.txt").read_text().strip()
    require(re.fullmatch(r"[0-9a-f]{40}", source) and source == launcher == receipt["project_commit"],
            f"Build and launcher commits differ in {attempt}")
    require((receipt["build_mode"], receipt["deployment"], str(receipt["slurm_job_id"]), receipt["host"],
             receipt["torch_cuda"]) == ("source", "nixl", str(job), "gpu-grad-01", "13.2")
            and set(receipt["native_extensions"]) == {"vllm"} and "lmcache" not in receipt["versions"]
            and not re.search(r"(?im)^lmcache\s*(?:[=@]|$)", (attempt / "packages.txt").read_text()),
            f"Expected a branch-native NIXL-only CUDA source build for job {job} in {attempt}")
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
        "deployment": "nixl", "num_prefillers": 1, "num_decoders": 3, "routing_policy": "round-robin",
        "model": cohort["model"], "model_revision": cohort["model_revision"], "layout": "chat",
        "cohort_sha256": COHORT_SHA, "max_model_len": context, "gpu_memory_utilization": 0.90,
        "concurrent_conversations": count, "conversations_verified": count, "turns_verified": turns,
    }
    require(all(summary.get(key) == value for key, value in settings.items()), f"Replay settings differ in {attempt}")
    verify_router(attempt, summary, receipt)

    expected = []
    for conversation in cohort["conversations"][:count]:
        identifier = conversation["conversation_id"]
        prompt_receipts = []
        for turn in conversation["turns"]:
            number, ids = turn["turn"], turn["token_ids"]
            prompt_receipts.append({"turn": number, "prompt_tokens": len(ids), "prompt_sha256": turn["prompt_sha256"]})
            path = pd / "conversations" / identifier / f"turn-{number}.json"
            reply = read_json(path)
            choice = reply["choices"][0]
            require(choice["prompt_token_ids"] == ids and reply["usage"]["prompt_tokens"] == len(ids)
                    and len(choice["token_ids"]) == 8, f"Raw response differs from the frozen prompt or output budget in {path}")
        expected.append({"conversation_id": identifier, "turns": prompt_receipts})
    require(summary["conversations"] == expected, f"Ordered prompt receipts differ in {attempt}")

    nixl, completed = summary["decoder_nixl_delta"], summary["decoder_completed_requests"]
    require(nixl.keys() == completed.keys() == set(DECODERS), f"Missing decoder evidence in {attempt}")
    for role in DECODERS:
        before, after = (read_metrics(pd / f"{role}-{phase}.prom") for phase in ("before", "after"))
        delta = {key: after[key] - before[key] for key in after}
        replies = delta.pop("completed")
        require(delta == nixl[role] and delta["transfers"] > 0 and delta["bytes"] > 0 and delta["failures"] == 0
                and replies == completed[role] > 0, f"Unverified NIXL or completed requests in {attempt}/{role}")
    summed = {key: sum(nixl[role][key] for role in DECODERS) for key in ("bytes", "transfers", "failures")}
    require(summary["run_nixl_delta"] == summed and sum(completed.values()) == turns,
            f"Decoder totals differ from verified turns or aggregate NIXL counters in {attempt}")
    if "router" in summary:
        require(max(completed.values()) - min(completed.values()) <= 1,
                f"Decoder completions are not balanced by round-robin in {attempt}")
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


def write_readme(package, job, attempts, receipt, gpus, archive_name, failed_logs):
    commit = receipt["project_commit"]
    pins = receipt["upstream_base"]
    first = attempts[1][1]
    router = attempts[1][2].get("router")
    routing = f"vLLM Router `{router['version']}` with `--policy round_robin`" if router else "vLLM's example proxy"
    rows = [
        f"# Branch-native NIXL-only 1P+3D on Slurm job {job}", "",
        f"One prefill and three round-robin decoders ran on {receipt['host']} with four {gpus[0]['name']} GPUs, "
        f"driver `{gpus[0]['driver_version']}`, and CUDA `{receipt['torch_cuda']}`. "
        f"{routing} directed requests to the workers.", "",
        f"[Build and launcher commit](https://github.com/Kibnelson/evidence_store_2/commit/{commit}) · "
        f"[Build receipt](evidence/{first}/build-receipt.json) · [Source pins](evidence/{first}/upstream-pins.tsv) · "
        f"[GPU inventory](evidence/{first}/gpus.csv)"
        + (f" · [Router receipt](evidence/{first}/pd/router.json)" if router else ""), "",
        f"Pinned vLLM commit `{pins['vllm']['commit']}`. Model `{attempts[1][2]['model']}` at "
        f"`{attempts[1][2]['model_revision']}`. Frozen cohort SHA-256 `{COHORT_SHA}`.", "",
        "| Run | Context | Verified turns | D0 replies | D1 replies | D2 replies | NIXL transfers | NIXL bytes | Failures |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for count, (_, path, summary) in attempts.items():
        replies = summary["decoder_completed_requests"]
        totals = summary["run_nixl_delta"]
        label = "Smoke" if count == 1 else f"{count} conversations"
        rows.append(f"| [{label}](evidence/{path}/pd/summary.json) | {summary['max_model_len']:,} | "
                    f"{summary['turns_verified']} | {' | '.join(str(replies[role]) for role in DECODERS)} | "
                    f"{totals['transfers']} | {totals['bytes']:,} | {totals['failures']} |")
    rows += ["", "The linked summaries include each decoder's NIXL counters and native scheduler metrics. "
             "The archive preserves the original attempt names, worker logs, raw responses, Prometheus captures, "
             "and frozen inputs. Each load level was measured once.", ""]
    with (attempts[1][0] / "build.log").open(encoding="utf-8", errors="replace") as stream:
        build_tmp = next((line.removeprefix("Build temporary directory ").strip() for line in stream
                          if line.startswith("Build temporary directory ")), "")
    if build_tmp:
        rows += [f"Build temporary directory `{build_tmp}`.", ""]
    if failed_logs:
        rows += ["The archive also includes the build failure logs "
                 + ", ".join(f"`{path.name}`" for path in failed_logs) + ".", ""]
    rows += ["## Verify and extract the raw archive", "", "Run these commands from the package directory.", "",
             "```bash", "if command -v sha256sum >/dev/null; then", "  sha256sum -c SHA256SUMS", "else",
             "  shasum -a 256 -c SHA256SUMS", "fi", "", "mkdir -p raw",
             f"cat {archive_name}.part-* | tar -xzf - -C raw", "```", ""]
    (package / "README.md").write_text("\n".join(rows), encoding="utf-8")


def campaign_attempts(campaign):
    attempts = {}
    for path in sorted(campaign.glob("results.*/pd/summary.json")):
        summary = read_json(path)
        count = summary["concurrent_conversations"]
        require(type(count) is int and count in CAMPAIGN_COUNTS and count not in attempts,
                f"Unexpected or duplicate cohort in {path}")
        attempt = path.parents[1]
        attempts[count] = attempt, Path(campaign.name, attempt.name), summary
    require(attempts.keys() == CAMPAIGN_COUNTS,
            f"Expected one completed 5-, 10-, and 20-conversation attempt in {campaign}")
    return attempts


def completed_summary(summary, count):
    turns, context = RUNS[count]
    return (isinstance(summary, dict) and summary.get("deployment") == "nixl"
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
        if all(completed_summary(summary, count) for count, (_, _, summary) in attempts.items()):
            campaigns.append((campaign, attempts))
    require(campaigns, f"No complete 5-, 10-, and 20-conversation NIXL campaign found in {results_dir}")
    require(len(campaigns) == 1, "Multiple complete NIXL campaigns. Use explicit smoke and campaign paths. "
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
        if completed_summary(summary, 1) and receipt == receipts[0]:
            smokes.append(attempt)
    require(smokes, f"No verified five-turn smoke with the same build receipt as {campaign}")
    require(len(smokes) == 1, "Multiple matching NIXL smoke attempts. Use explicit smoke and campaign paths. "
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
    for count in (5, 10, 20):
        attempt, _, summary = attempts[count]
        require(verify_attempt(attempt, summary, count, job, cohort, expected_pins) == reference,
                f"Build receipt or GPU inventory differs in {attempt}")
    failed_logs = []
    if smoke.parent.parent == campaign.parent:
        budget = 16 * 1024**2
        for path in sorted(campaign.parent.glob("build-failed.*")):
            if path.is_file() and not path.is_symlink() and 0 < path.stat().st_size <= budget:
                failed_logs.append(path)
                budget -= path.stat().st_size

    output.parent.mkdir(parents=True, exist_ok=True)
    archive_name = f"nixl-1p3d-{job}.tar.gz"
    with TemporaryDirectory(prefix=".nixl-evidence-", dir=output.parent) as temp:
        package = Path(temp) / "package"
        package.mkdir()
        archive = Path(temp) / archive_name
        with tarfile.open(archive, "w:gz", compresslevel=6) as stream:
            for attempt, path, summary in attempts.values():
                stream.add(attempt, arcname=path.as_posix())
                evidence = package / "evidence" / path
                (evidence / "pd").mkdir(parents=True)
                for name in (*PROVENANCE, "pd/summary.json"):
                    shutil.copyfile(attempt / name, evidence / name)
                if "router" in summary:
                    shutil.copyfile(attempt / "pd/router.json", evidence / "pd/router.json")
            for path in failed_logs:
                stream.add(path, arcname=path.name)
        with archive.open("rb") as stream:
            for index, part in enumerate(iter(lambda: stream.read(PART_BYTES), b"")):
                (package / f"{archive_name}.part-{index:03d}").write_bytes(part)
        write_readme(package, job, attempts, *reference, archive_name, failed_logs)
        files = sorted(path for path in package.rglob("*") if path.is_file())
        (package / "SHA256SUMS").write_text("".join(f"{digest(path)}  {path.relative_to(package)}\n" for path in files))
        package.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, help="Slurm job results directory for automatic discovery")
    parser.add_argument("smoke_attempt", type=Path, nargs="?")
    parser.add_argument("campaign", type=Path, nargs="?")
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("job_id", type=int)
    args = parser.parse_args()
    smoke, campaign = args.smoke_attempt, args.campaign
    if args.results_dir is not None and (smoke is not None or campaign is not None):
        parser.error("Use --results-dir or explicit smoke and campaign paths")
    if args.results_dir is None and (smoke is None or campaign is None):
        parser.error("Provide smoke and campaign paths or --results-dir")
    try:
        if args.results_dir is not None:
            smoke, campaign = discover_attempts(args.results_dir)
            print(f"Selected smoke {smoke}", flush=True)
            print(f"Selected campaign {campaign}", flush=True)
        package_results(smoke, campaign, args.output_dir, args.job_id)
    except (OSError, KeyError, ValueError, TypeError, IndexError, ArithmeticError, tarfile.TarError) as error:
        parser.exit(1, f"NIXL results verification failed: {error}\n")
    print(f"Verified NIXL results and wrote {args.output_dir / 'README.md'}")


if __name__ == "__main__":
    main()
