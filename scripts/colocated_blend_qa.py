#!/usr/bin/env python3
"""Replay the frozen seeded QA cases against a single colocated replica."""

import argparse
import gzip
import json
import subprocess
from hashlib import sha256
from itertools import takewhile
from pathlib import Path

from colocated_blend_replay import RoutedRequestError, prompt_receipt, routed_turn
from upstream_pd_cohort import MODEL, MODEL_REVISION, write_report


FIXTURE_SHA256 = "f2e4898ac91dc582993b9face5cc03147ea8a348e1f7672417983254e0be48fc"
DATASETS = ("2wikimqa", "musique")
CASE_FIELDS = ("id", "dataset", "source_index", "question", "answers", "warmup")
CHUNK_TOKENS = 256


def load_fixture(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise ValueError(f"Unexpected colocated QA fixture SHA-256 in {path}")
    fixture = json.loads(gzip.decompress(raw))
    expected = {
        "schema_version": 1,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "max_context": 4096,
        "max_output_tokens": 64,
    }
    if any(fixture[key] != value for key, value in expected.items()):
        raise ValueError(f"Unexpected colocated QA settings in {path}")
    for dataset in DATASETS:
        cases = [row for row in fixture["cases"] if row["dataset"] == dataset]
        if [row["warmup"] for row in cases] != [True] + [False] * 10:
            raise ValueError(f"Expected one warmup and ten scored {dataset} questions")
    for row in fixture["cases"]:
        for phase in ("seed", "target"):
            prompt = row[phase]
            ids = prompt["token_ids"]
            if (
                not 0 < len(ids) <= fixture["max_context"] - fixture["max_output_tokens"]
                or prompt_receipt(ids)["prompt_sha256"] != prompt["prompt_sha256"]
            ):
                raise ValueError(f"Invalid {phase} prompt in {row['id']}")
    return fixture


def clear_cache(socket_path, receipt):
    response = subprocess.check_output(
        [
            "curl", "--noproxy", "*", "--unix-socket", str(socket_path),
            "--max-time", "10", "--retry", "3", "--retry-connrefused", "-fsS",
            "--request", "DELETE", "http://localhost/cache/clear?locations=LocalCPUBackend",
        ]
    )
    cleared = json.loads(response)
    write_report(receipt, cleared)
    if cleared["status"] != "success":
        raise ValueError(f"Could not clear InProcess L1. See {receipt}")


def replay_case(args, case, max_tokens):
    label = f"qa/{case['id']}"
    case_dir = args.results / label
    case_dir.mkdir(parents=True)
    clear_cache(args.cache_socket, case_dir / "clear-cache.json")

    blend = args.mode == "blend"
    seed_ids = case["seed"]["token_ids"]
    target_ids = case["target"]["token_ids"]
    matching = takewhile(lambda pair: pair[0] == pair[1], zip(seed_ids, target_ids))
    shared = sum(1 for _ in matching)
    seed_tokens = case["expected_stored_tokens"] if blend else len(seed_ids)
    prefix = shared // CHUNK_TOKENS * CHUNK_TOKENS
    seed = routed_turn(
        args, args.results, f"{label}/seed", {"turn": 1, **case["seed"]},
        proof=dict(cold=True, min_stored=seed_tokens),
        max_tokens=max_tokens, ignore_eos=False,
    )
    target = routed_turn(
        args, args.results, f"{label}/target", {"turn": 2, **case["target"]},
        proof=dict(
            blend=blend,
            min_hit=case["expected_hit_tokens"] if blend else prefix,
            min_restored=case["expected_restored_tokens"] if blend else prefix,
        ),
        max_tokens=max_tokens, ignore_eos=False,
    )
    if not blend and (
        target["lmcache_hit_tokens"] != prefix or target["lmcache_restored_tokens"] != prefix
    ):
        raise ValueError(f"{label} reused more than the shared prefix")
    row = {field: case[field] for field in CASE_FIELDS}
    row.update(seed=seed, target=target)
    state = "warmup" if row["warmup"] else "scored"
    print(
        f"{args.mode} {row['id']} ({state}): worker TTFT {target['worker_ttft_ms']:.2f} ms, "
        f"{target['lmcache_restored_tokens']} KV tokens restored, "
        f"{sum(target['blend_selected_indices'])} selected Blend indices",
        flush=True,
    )
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--mode", choices=("prefix", "blend"), required=True)
    parser.add_argument("--router-port", type=int, required=True)
    parser.add_argument("--worker-port", dest="worker_ports", type=int, nargs=1, required=True)
    parser.add_argument("--cache-socket", type=Path, required=True)
    args = parser.parse_args()
    try:
        fixture = load_fixture(args.fixture)
        summary = {field: fixture[field] for field in (
            "model", "model_revision", "max_context", "max_output_tokens",
            "source_fixture_sha256", "separator_ids",
        )}
        summary.update(
            mode=args.mode, fixture_sha256=FIXTURE_SHA256,
            cases=[
                replay_case(args, case, fixture["max_output_tokens"])
                for case in fixture["cases"]
            ],
        )
        write_report(args.results / "qa-summary.json", summary)
    except (KeyError, OSError, RoutedRequestError, subprocess.CalledProcessError, ValueError) as error:
        parser.exit(1, f"Colocated QA replay failed: {error}\n")


if __name__ == "__main__":
    main()
