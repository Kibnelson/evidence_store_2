"""Replay cache-primed 2WikiMQA and MuSiQue questions through 1P+3D."""

import argparse
import gzip
import json
import re
from hashlib import sha256
from pathlib import Path

from upstream_pd_cohort import MODEL, MODEL_REVISION, write_report
from upstream_pd_mp_blend_cases import MAX_CONTEXT, replay
from upstream_pd_mp_blend_probe import reset_gpu_prefix, token_sha256
from upstream_pd_mp_l2_probe import CHUNK_TOKENS, clear_local_prefixes

DATASETS = {"2wikimqa", "musique"}
OUTPUT_TOKENS = 64


def load_fixture(path):
    raw = path.read_bytes()
    fixture = json.loads(gzip.decompress(raw))
    expected = {
        "schema_version": 1,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "max_context": MAX_CONTEXT,
        "max_output_tokens": OUTPUT_TOKENS,
        "chunk_tokens": CHUNK_TOKENS,
    }
    if any(fixture.get(name) != value for name, value in expected.items()):
        raise ValueError("QA workload settings differ from the pinned runtime")
    warmups, scored, identities = set(), set(), set()
    for row in fixture["cases"]:
        case = row["id"]
        dataset = row["dataset"]
        if (
            not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", case)
            or case in identities
            or dataset not in DATASETS
            or type(row["warmup"]) is not bool
        ):
            raise ValueError(f"Invalid or duplicate QA case {case}")
        identities.add(case)
        if row["warmup"]:
            if dataset in warmups:
                raise ValueError(f"Duplicate warmup for {dataset}")
            warmups.add(dataset)
        else:
            if dataset not in warmups:
                raise ValueError(f"Warmup must precede scored cases for {dataset}")
            scored.add(dataset)
        if (
            not isinstance(row["question"], str)
            or not row["question"].strip()
            or not isinstance(row["answers"], list)
            or not row["answers"]
            or any(not isinstance(answer, str) or not answer.strip() for answer in row["answers"])
        ):
            raise ValueError(f"Missing question or reference answers for {case}")
        for phase in ("seed", "target"):
            prompt = row[phase]
            ids = prompt["token_ids"]
            if (
                not 0 < len(ids) <= MAX_CONTEXT - OUTPUT_TOKENS
                or any(type(token) is not int or token < 0 for token in ids)
                or token_sha256(ids) != prompt["prompt_sha256"]
            ):
                raise ValueError(f"Invalid {phase} tokens in {case}")
        seed = row["seed"]["token_ids"]
        target = row["target"]["token_ids"]
        spans = row["candidate_shifts"]
        if seed == target or len(spans) < 2:
            raise ValueError(f"{case} must contain multiple shifted matches")
        target_end = 0
        for first, second in sorted(spans, key=lambda span: span[1]):
            if (
                type(first) is not int
                or type(second) is not int
                or first < 0
                or first % CHUNK_TOKENS
                or second < target_end
                or first == second
                or first + CHUNK_TOKENS > len(seed)
                or second + CHUNK_TOKENS > len(target)
                or seed[first:first + CHUNK_TOKENS] != target[second:second + CHUNK_TOKENS]
            ):
                raise ValueError(f"Invalid shifted span {(first, second)} in {case}")
            target_end = second + CHUNK_TOKENS
    if scored != DATASETS:
        raise ValueError("Expected scored cases for both 2WikiMQA and MuSiQue")
    return fixture, sha256(raw).hexdigest()


def run(args, fixture, digest):
    output = args.results / "qa"
    output.mkdir()
    trace = args.results / "blend-events.jsonl"
    receipt = {key: fixture[key] for key in (
        "model", "model_revision", "max_context", "max_output_tokens", "chunk_tokens",
    )}
    receipt.update(mode=args.mode, fixture_sha256=digest, cases=[])
    for index, case in enumerate(fixture["cases"], 1):
        identity = case["id"]
        directory = output / identity
        seed = directory / "seed"
        target = directory / "target"
        seed.mkdir(parents=True)
        target.mkdir()
        # Isolate each question from earlier L1 occupancy. Keep the new
        # seed in L1 across its target's separate GPU-only reset below.
        clear_local_prefixes(args.prefill_port, args.prefill_cache_port, seed)
        seed_chunks = max(start // CHUNK_TOKENS + 1 for start, _ in case["candidate_shifts"])
        salt = f"es2-qa-{identity}"
        seed_result = replay(
            args, seed, (index, 1), identity, case["seed"], trace, salt, seed_chunks,
            max_output_tokens=OUTPUT_TOKENS,
        )
        reset_gpu_prefix(args.prefill_port, directory)
        target_result = replay(
            args, target, (index, 2), identity, case["target"], trace, salt, 0,
            max_output_tokens=OUTPUT_TOKENS,
        )
        if target_result["local_prefix_tokens"]:
            raise ValueError(f"{identity}: unexpected P GPU prefix hits after reset")
        for result, request in ((seed_result, seed), (target_result, target)):
            result["response"] = (request / "response.json").relative_to(output).as_posix()
        row = {key: case[key] for key in (
            "id", "dataset", "source_index", "question", "answers", "warmup", "candidate_shifts",
        )}
        row.update(seed=seed_result, target=target_result)
        receipt["cases"].append(row)
        label = "warmup" if case["warmup"] else "scored"
        print(
            f"{args.mode} {identity} ({label}): P TTFT {target_result['prefill_ttft_ms']:.2f} ms, "
            f"{target_result['shifted_chunks']} shifted, {len(target_result['blend_events'])} Blend events",
            flush=True,
        )
    write_report(output / "summary.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixture", type=Path)
    parser.add_argument("results", type=Path, nargs="?")
    parser.add_argument("--router-port", type=int)
    parser.add_argument("--prefill-port", type=int)
    parser.add_argument("--prefill-cache-port", type=int)
    parser.add_argument("--decoder-ports", type=int, nargs=3)
    parser.add_argument("--mode", choices=("prefix", "blend"))
    args = parser.parse_args()
    if args.results is not None and None in (
        args.router_port, args.prefill_port, args.prefill_cache_port, args.decoder_ports, args.mode,
    ):
        parser.error("Replay requires all worker ports and a mode")
    try:
        fixture, digest = load_fixture(args.fixture)
        if args.results is None:
            print(f"Verified {len(fixture['cases'])} QA cases in {args.fixture} ({digest})")
        else:
            run(args, fixture, digest)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.exit(1, f"Paired QA replay failed: {error}\n")


if __name__ == "__main__":
    main()
