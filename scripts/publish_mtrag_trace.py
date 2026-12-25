"""Publish the review files for a verified full MT-RAG capture."""

import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import tempfile


BRANCH = "evidence_store_kv_tracing"
GITHUB = "https://github.com/Kibnelson/evidence_store_2.git"
PUSH_URL = "git@github.com:Kibnelson/evidence_store_2.git"
REF = f"refs/heads/{BRANCH}"
REQUIRED_FILES = (
    "analysis/README.md", "analysis/analysis.json", "analysis/coverage.json",
    "analysis/metrics.json", "analysis/nixl-payloads.json", "analysis/tensor-validation.json",
    "analysis/timelines.jsonl", "raw/manifest.json", "raw/install-plan.json",
    "raw/mtrag-inputs.json", "pd/replay/mtrag/summary.json",
    "build-receipt.json", "source-commit.txt", "launcher-commit.txt", "upstream-pins.tsv",
)
OPTIONAL_FILES = (
    "capture-config.json", "gpus.csv", "packages.txt", "pd/router.json",
    "pd/storage.json", "pd/topology.tsv", "pd/blend-events.jsonl",
)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_capture(capture):
    manifest_path = capture / "raw/manifest.json"
    manifest = load(manifest_path)
    run = manifest["run"]
    analysis = load(capture / "analysis/analysis.json")
    payloads = load(capture / "analysis/nixl-payloads.json")
    if (
        not re.fullmatch(r"[0-9]+-results\.[A-Za-z0-9]+", run)
        or run.split("-", 1)[1] != capture.name
        or manifest.get("case") != "mtrag"
        or manifest.get("nixl_payload_capture") is not True
        or analysis["run"] != run
        or analysis["manifest_sha256"] != digest(manifest_path)
        or not {"trace", "nixl-payload"} <= set(analysis["requirements"])
        or analysis["acceptance_errors"] != []
        or payloads["capture_errors"] != []
        or not payloads["operations"]
        or any(row["mismatches"] for row in payloads["operations"])
    ):
        raise ValueError("Expected a passing full MT-RAG analysis tied to this capture")
    shutdown = capture / "forced-shutdown-pgids.txt"
    if shutdown.exists() and shutdown.stat().st_size:
        raise ValueError("This capture recorded a forced shutdown")
    return run, payloads["payload_inventory"]


def checksum_list(root, files):
    return "".join(f"{digest(path)}  {path.relative_to(root)}\n" for path in sorted(files))


def stage_report(capture, report, run, inventory):
    raw = capture / "raw"
    payloads = sorted((raw / "payloads").glob("*.bf16"))
    if (
        any(path.is_symlink() or not path.is_file() for path in payloads)
        or len(payloads) != inventory["unique_files"]
        or sum(path.stat().st_size for path in payloads) != inventory["observed_bytes"]
    ):
        raise ValueError("The available K/V payload files differ from the verified capture inventory")

    files = [capture / name for name in REQUIRED_FILES]
    files.extend(capture / name for name in OPTIONAL_FILES if (capture / name).is_file())
    for pattern in ("raw/health/*.json", "raw/streams/*/*.jsonl", "pd/replay/mtrag/*/*.json",
                    "pd/replay/mtrag/*/*.prom"):
        files.extend(sorted(capture.glob(pattern)))
    for path in files:
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Expected a regular capture file at {path}")
        if path.stat().st_size > 100 * 1024**2:
            raise ValueError(f"Review file exceeds the regular GitHub file limit at {path}")
        destination = report / path.relative_to(capture)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, destination)

    (report / "PAYLOAD_SHA256SUMS").write_text(checksum_list(raw, payloads), encoding="utf-8")
    (report / "README.md").write_text(
        f"# MT-RAG trace {run}\n\n"
        "Start with the [trace report](analysis/README.md), [request timelines](analysis/timelines.jsonl), "
        "[storage and transfer metrics](analysis/metrics.json), and "
        "[K/V row comparisons](analysis/nixl-payloads.json). "
        "The [replay summary](pd/replay/mtrag/summary.json) links the original requests and responses.\n\n"
        f"The original Slurm capture is at `{capture}`. The `raw/payloads/` directory there contains "
        f"{len(payloads)} BF16 files totaling {inventory['observed_bytes']:,} bytes. "
        "The branch carries their [checksums](PAYLOAD_SHA256SUMS).\n\n"
        "Verify the branch files with `sha256sum -c SHA256SUMS` from this directory. "
        "For full re-analysis, copy the original `raw/payloads/` to this report's `raw/` directory "
        "and verify `PAYLOAD_SHA256SUMS` from there. "
        "Run the analyzer from the tracing checkout with `--require trace --require nixl-payload`.\n",
        encoding="utf-8",
    )
    copied = [path for path in report.rglob("*") if path.is_file()]
    (report / "SHA256SUMS").write_text(checksum_list(report, copied), encoding="utf-8")


def git(*arguments, checkout=None):
    return subprocess.check_output(["git", *arguments], cwd=checkout, text=True).strip()


def publish(capture):
    run, inventory = check_capture(capture)
    relative = Path("reports/upstream-pd/kv-tracing") / run
    checkout = Path(tempfile.mkdtemp(prefix=f"publish-{run}-", dir=capture.parent)) / "source"
    print(f"Publication checkout {checkout}", flush=True)
    git("clone", "--depth=1", "--single-branch", "--no-tags", "--branch", BRANCH, GITHUB, str(checkout))
    report = checkout / relative
    if report.exists():
        original = capture / "analysis/analysis.json"
        if digest(report / "analysis/analysis.json") != digest(original):
            raise ValueError(f"The branch already has different evidence at {relative}")
        subprocess.run(["sha256sum", "--status", "-c", "SHA256SUMS"], cwd=report, check=True)
        print(f"Already published {relative} at {git('rev-parse', 'HEAD', checkout=checkout)}")
        return
    stage_report(capture, report, run, inventory)
    subprocess.run(["sha256sum", "--status", "-c", "SHA256SUMS"], cwd=report, check=True)
    git("add", "--", str(relative), checkout=checkout)
    git("diff", "--cached", "--check", checkout=checkout)
    git("commit", "-m", f"Publish full MT-RAG trace report {run}", checkout=checkout)
    commit = git("rev-parse", "HEAD", checkout=checkout)
    git("push", PUSH_URL, f"HEAD:{REF}", checkout=checkout)
    published = git("ls-remote", "--refs", "--exit-code", GITHUB, REF).split()[0]
    if published != commit:
        raise ValueError(f"GitHub branch tip changed after push. Pushed {commit}, read back {published}")
    print(f"Published {relative} to {BRANCH} at {published}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path, help="The completed results.* directory")
    args = parser.parse_args()
    try:
        publish(args.capture.resolve(strict=True))
    except (KeyError, OSError, TypeError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Trace publication failed: {error}\n")


if __name__ == "__main__":
    main()
