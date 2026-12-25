#!/usr/bin/env python3
"""Publish closed, verified MT-RAG cases while a routing campaign runs."""

import argparse
from base64 import b64encode
from concurrent.futures import ThreadPoolExecutor
import fcntl
from fnmatch import fnmatchcase
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory
import time
from urllib.parse import urlsplit


EVIDENCE = (
    "raw/*", "analysis/*", "pd/replay/mtrag/*",
    "pd/router*.json", "pd/affinity-routes.json", "pd/topology.tsv", "pd/storage.json",
    "pd/cache-*-status.json", "pd/blend-events.jsonl",
    "build-receipt.json", "capture-config.json", "cohort.json.gz", "gpus.csv",
    "launcher-commit.txt", "manifest.json", "packages.txt", "source-commit.txt",
    "upstream-pins.tsv", "workload.json",
)


def aws(*args):
    environment = dict(os.environ, AWS_PAGER="", AWS_CLI_AUTO_PROMPT="off")
    return subprocess.check_output(["aws", *args], env=environment)


def json_object(path):
    if not path.is_file() or path.resolve(strict=True) != path:
        raise ValueError(f"Expected a regular evidence file at {path}")
    value = json.loads(path.read_bytes())
    if not isinstance(value, dict):
        raise ValueError(f"Expected a JSON object in {path}")
    return value


def file_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def key_prefix(uri):
    parts = urlsplit(uri)
    prefix = parts.path.strip("/")
    if (
        parts.scheme != "s3" or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", parts.netloc)
        or not prefix or parts.query or parts.fragment
        or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", key) or key in (".", "..")
               for key in prefix.split("/"))
    ):
        raise ValueError("Pass an S3 URI with a bucket and a dedicated campaign prefix")
    return parts.netloc, prefix


def object_sizes(bucket, prefix):
    result = aws("s3api", "list-objects-v2", "--bucket", bucket, "--prefix", prefix, "--output", "json")
    return {item["Key"]: item["Size"] for item in json.loads(result or b"{}").get("Contents", [])}


def load_case(campaign, receipt):
    if receipt.resolve(strict=True) != receipt or not receipt.is_file():
        raise ValueError(f"Expected a regular campaign receipt at {receipt}")
    verified = json_object(receipt)
    workload = verified["workload"]
    row = workload["first_source_row"]
    cohort, routing = workload["cohort"], verified["routing"]
    if (
        cohort not in ("high_shift", "low_shift") or routing not in ("round_robin", "affinity")
        or type(row) is not int or row <= 0
        or receipt.parent != campaign / cohort / routing / f"row-{row}"
    ):
        raise ValueError(f"Case receipt has an inconsistent identity at {receipt}")
    relative = Path(verified["report"])
    report = campaign / relative
    if (
        relative.is_absolute() or ".." in relative.parts or report.parent.parent != receipt.parent
        or report.resolve(strict=True) != report or not report.is_dir()
    ):
        raise ValueError(f"Case report escapes the verified case at {receipt}")
    manifest_path = report / "raw/manifest.json"
    manifest = json_object(manifest_path)
    analysis = json_object(report / "analysis/analysis.json")
    identity = json_object(campaign / "campaign.json")
    run = manifest["run"]
    if (
        not re.fullmatch(r"[0-9]+-results\.[A-Za-z0-9]+", run)
        or run.split("-", 1)[1] != report.name or analysis["run"] != run
        or not report.parent.name.startswith(run.split("-", 1)[0] + "-attempt.")
        or analysis["manifest_sha256"] != file_sha256(manifest_path) or analysis["acceptance_errors"] != []
        or not {"trace", "nixl-payload"} <= set(analysis["requirements"])
        or manifest.get("case") != "mtrag" or manifest.get("nixl_payload_capture") is not True
        or manifest.get("mtrag_workload") != workload or manifest.get("routing") != routing
        or workload.get("fixture_sha256") != identity["fixture_sha256"]
        or any(manifest[key] != identity[key] for key in ("build_commit", "launcher_commit", "tracing_commit"))
    ):
        raise ValueError(f"Expected accepted full-payload routing evidence in {report}")

    payload_capture = json_object(report / "analysis/nixl-payloads.json")
    inventory = payload_capture["payload_inventory"]
    payloads = list((report / "raw/payloads").glob("*.bf16"))
    shutdown = report / "forced-shutdown-pgids.txt"
    if (
        payload_capture["capture_errors"] != [] or not payloads
        or (shutdown.exists() and shutdown.stat().st_size)
        or any(not path.is_file() or path.resolve() != path for path in payloads)
        or len(payloads) != inventory["unique_files"]
        or sum(path.stat().st_size for path in payloads) != inventory["observed_bytes"]
    ):
        raise ValueError(f"BF16 files differ from the verified capture inventory at {report}")
    return verified, report, run


def capture_files(report):
    """Snapshot an already closed report tree and disallow links or special files."""
    files = {}
    for path in sorted(report.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"Capture contains a symbolic link at {path}")
        if path.is_dir():
            continue
        name = path.relative_to(report).as_posix()
        if not any(fnmatchcase(name, pattern) for pattern in EVIDENCE):
            continue
        if not path.is_file() or not re.fullmatch(r"[A-Za-z0-9_./-]+", name) or name.startswith("-"):
            raise ValueError(f"Cannot publish capture path {path}")
        stat = path.stat()
        files[name] = (stat.st_size, stat.st_mtime_ns, stat.st_ino)
    return files


def s3_checksum(digest):
    return b64encode(bytes.fromhex(digest)).decode("ascii")


def has_checksum(bucket, key, checksum):
    record = json.loads(aws("s3api", "head-object", "--bucket", bucket, "--key", key,
                            "--checksum-mode", "ENABLED", "--output", "json"))
    return record.get("ChecksumSHA256") == checksum


def upload_files(bucket, case_key, sources):
    present = object_sizes(bucket, f"{case_key}/")

    def upload(source):
        name, path, digest = source
        key = f"{case_key}/{name}"
        checksum = s3_checksum(digest)
        if present.get(key) == path.stat().st_size and has_checksum(bucket, key, checksum):
            return
        result = json.loads(aws(
            "s3api", "put-object", "--bucket", bucket, "--key", key, "--body", str(path),
            "--checksum-algorithm", "SHA256", "--checksum-sha256", checksum, "--output", "json",
        ))
        if result.get("ChecksumSHA256") != checksum:
            raise ValueError(f"S3 did not confirm the SHA-256 checksum for {key}")

    with ThreadPoolExecutor(max_workers=6) as workers:
        # Each BF16 file fits in a single PUT, so S3 checks its whole-file digest.
        list(workers.map(upload, sources))


def verify_uploaded_objects(bucket, case_key, uri, marker, files, *, verify_checksums=False):
    checksum_data = aws("s3", "cp", f"{uri}/SHA256SUMS", "-", "--only-show-errors")
    if hashlib.sha256(checksum_data).hexdigest() != marker["sha256sums_sha256"]:
        raise ValueError(f"Published checksum manifest differs from the completion marker at {uri}")
    entries = [line.split("  ", 1) for line in checksum_data.decode("utf-8").splitlines()]
    if len(entries) != marker["file_count"] or sorted(name for _, name in entries) != sorted([*files, "verified.json"]):
        raise ValueError(f"Published checksum manifest names differ from the verified capture at {uri}")
    receipt = aws("s3", "cp", f"{uri}/verified.json", "-", "--only-show-errors")
    if json.loads(receipt) != marker["verified"]:
        raise ValueError(f"Published case receipt differs from the completion marker at {uri}")
    expected = {f"{case_key}/{name}": size for name, (size, _, _) in files.items()}
    expected.update({
        f"{case_key}/SHA256SUMS": len(checksum_data), f"{case_key}/verified.json": len(receipt),
    })
    observed = object_sizes(bucket, f"{case_key}/")
    observed.pop(f"{case_key}/_SUCCESS.json", None)
    if observed != expected:
        raise ValueError(f"S3 object inventory differs from the capture at {uri}")
    if verify_checksums:
        def validate(entry):
            digest, name = entry
            if not has_checksum(bucket, f"{case_key}/{name}", s3_checksum(digest)):
                raise ValueError(f"S3 checksum differs from the published manifest for {uri}/{name}")

        with ThreadPoolExecutor(max_workers=6) as workers:
            list(workers.map(validate, entries))


def upload_case(campaign, receipt, bucket, prefix, conditional_put):
    verified, report, run = load_case(campaign, receipt)
    relative = receipt.parent.relative_to(campaign).as_posix()
    case_key = f"{prefix}/{relative}/{run}"
    uri = f"s3://{bucket}/{case_key}"
    marker_key = f"{case_key}/_SUCCESS.json"
    marker_uri = f"{uri}/_SUCCESS.json"
    identity = {"schema": 1, "run": run, "verified": verified}
    files = capture_files(report)
    if marker_key in object_sizes(bucket, marker_key):
        marker = json.loads(aws("s3", "cp", marker_uri, "-", "--only-show-errors"))
        if {key: marker.get(key) for key in identity} != identity:
            raise ValueError(f"Existing S3 completion marker belongs to different evidence at {marker_uri}")
        verify_uploaded_objects(bucket, case_key, uri, marker, files, verify_checksums=True)
        print(f"Already published {uri}", flush=True)
        return

    print(f"Publishing verified case {relative}/{run} to {uri}", flush=True)
    with TemporaryDirectory(prefix="s3-case-", dir=campaign) as working:
        staging = Path(working)
        local_receipt = staging / "verified.json"
        local_receipt.write_bytes(receipt.read_bytes())
        if json_object(local_receipt) != verified:
            raise ValueError(f"The case receipt changed during publication at {receipt}")
        sources = [(name, report / name, file_sha256(report / name)) for name in files]
        sources.append(("verified.json", local_receipt, file_sha256(local_receipt)))
        sha_lines = [f"{digest}  {name}\n" for name, _, digest in sources]
        hashes = staging / "SHA256SUMS"
        hashes.write_text("".join(sha_lines), encoding="utf-8")
        marker = {
            **identity, "sha256sums_sha256": file_sha256(hashes), "file_count": len(sha_lines),
            "bytes": sum(size for size, _, _ in files.values()) + local_receipt.stat().st_size,
        }
        if capture_files(report) != files:
            raise ValueError(f"Capture files changed during checksumming at {report}")
        upload_files(bucket, case_key, [*sources, ("SHA256SUMS", hashes, marker["sha256sums_sha256"])])
        if capture_files(report) != files:
            raise ValueError(f"Capture files changed during S3 upload at {report}")
        verify_uploaded_objects(bucket, case_key, uri, marker, files)

        completion = staging / "_SUCCESS.json"
        completion.write_text(json.dumps(marker, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        if conditional_put:
            try:
                aws("s3api", "put-object", "--bucket", bucket, "--key", marker_key, "--body", str(completion),
                    "--content-type", "application/json", "--if-none-match", "*")
            except subprocess.CalledProcessError:
                if marker_key not in object_sizes(bucket, marker_key):
                    raise
        elif marker_key not in object_sizes(bucket, marker_key):
            # Older CLI models use the campaign lock and unique native run ID.
            aws("s3", "cp", str(completion), marker_uri, "--only-show-errors")
        if json.loads(aws("s3", "cp", marker_uri, "-", "--only-show-errors")) != marker:
            raise ValueError(f"S3 completion marker failed readback at {marker_uri}")
    print(f"Published {marker_uri}", flush=True)


def watch(args, bucket, prefix):
    if not shutil.which("aws"):
        raise ValueError("Load the AWS CLI before running the publisher")
    completed = set()
    last_progress = time.monotonic()
    with (args.campaign / ".s3-publisher.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        skeleton = aws("s3api", "put-object", "--generate-cli-skeleton", "input")
        conditional_put = "IfNoneMatch" in json.loads(skeleton)
        while True:
            receipts = sorted(args.campaign.glob("*/*/row-*/verified.json"), key=lambda path: path.stat().st_mtime_ns)
            failures = 0
            for receipt in receipts:
                if receipt in completed:
                    continue
                try:
                    upload_case(args.campaign, receipt, bucket, prefix, conditional_put)
                except subprocess.CalledProcessError as error:
                    failures += 1
                    print(f"S3 command exited with status {error.returncode} for {receipt}. "
                          "The verified capture is available for retry.", flush=True)
                    continue
                completed.add(receipt)
                last_progress = time.monotonic()
                if not args.once and len(completed) >= args.expected_cases:
                    print(f"Published {len(completed)} verified cases under s3://{bucket}/{prefix}/", flush=True)
                    return 0
            if args.once:
                print(f"Published or confirmed {len(completed)} verified cases", flush=True)
                return 1 if failures else 0
            if time.monotonic() - last_progress >= args.idle_timeout_seconds:
                raise ValueError(f"No publication progress for {args.idle_timeout_seconds} seconds "
                                 f"after {len(completed)} verified cases; rerun the publisher to continue")
            time.sleep(args.poll_seconds)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=lambda path: Path(path).expanduser().resolve())
    parser.add_argument("s3_prefix", help="Dedicated S3 campaign URI")
    parser.add_argument("--expected-cases", type=int, default=20, help="Stop at this many published cases")
    parser.add_argument("--poll-seconds", type=int, default=30)
    parser.add_argument("--idle-timeout-seconds", type=int, default=3600,
                        help="Exit after this long without a newly published or confirmed case")
    parser.add_argument("--once", action="store_true", help="Publish currently verified cases and exit")
    args = parser.parse_args()
    if min(args.expected_cases, args.poll_seconds, args.idle_timeout_seconds) < 1:
        parser.error("Expected cases and timing values must be positive")
    if not args.campaign.is_dir():
        parser.error(f"Start the campaign before publishing its results from {args.campaign}")
    try:
        return watch(args, *key_prefix(args.s3_prefix))
    except (OSError, TypeError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"S3 publication stopped: {error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
