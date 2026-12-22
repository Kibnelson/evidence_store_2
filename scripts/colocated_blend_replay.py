#!/usr/bin/env python3
"""Verify round-robin routing and in-process CacheBlend on each replica."""

import argparse
import hashlib
import json
import re
import subprocess
import time
from pathlib import Path
from urllib.error import HTTPError

from prometheus_client.parser import text_string_to_metric_families
from transformers import AutoTokenizer

from upstream_pd_cohort import (
    MODEL,
    MODEL_REVISION,
    OUTPUT_TOKENS,
    fetch_metrics,
    replay_turn,
    write_report,
)
from upstream_pd_replay import HTTP, MANIFEST_SHA, load_turns


SEPARATOR = " # # "
METRICS = {
    "vllm:request_success_total": "completed",
    "vllm:time_to_first_token_seconds_count": "ttft_samples",
    "vllm:time_to_first_token_seconds_sum": "ttft_seconds",
}
STORE_LOG = r"Stored (\d+) out of total \d+ tokens"
HIT_LOG = r"LMCache hit tokens: (\d+), need to load: \d+"
RESTORE_LOG = r"Retrieved (\d+) out of \d+ out of total \d+ tokens"
RECOMPUTE_LOG = r"Number of indices picked: (\d+)"


class RoutedRequestError(RuntimeError):
    """An HTTP failure with a saved response and server log paths."""


def prompt_receipt(token_ids):
    return {
        "token_ids": token_ids,
        "prompt_sha256": hashlib.sha256(
            json.dumps(token_ids, separators=(",", ":")).encode()
        ).hexdigest(),
    }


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


def blend_prompts(tokenizer):
    # Match InProcess SegmentTokenDatabase's separator encoding exactly.
    separator = tokenizer.encode(SEPARATOR)[1:]
    if not separator:
        raise ValueError("The pinned tokenizer produced an empty CacheBlend separator")

    def encode(text):
        return tokenizer.encode(text, add_special_tokens=False)

    header = encode(
        "<|im_start|>system\nAnswer based on the field notes.<|im_end|>\n"
        "<|im_start|>user\n"
    )
    ridge = encode(
        "Ridge station. The instruments measure air temperature and record "
        "wind speed hourly. The weather station has a blue shelter.\n" * 8
    )
    valley = encode(
        "Valley station. The instruments measure rainfall and record surface "
        "water levels hourly. The weather station has a green shelter.\n" * 9
    )
    question = encode(
        "What color is the shelter at the ridge station?"
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    target_question = encode(
        "What color is the shelter at the valley station?"
        "<|im_end|>\n<|im_start|>assistant\n"
    )

    def assemble(chunks):
        tokens = []
        boundaries = []
        for piece in chunks:
            boundaries.append(len(tokens))
            tokens.extend(piece)
            tokens.extend(separator)
        del tokens[-len(separator):]
        # The inserted markers must be the only matches seen by the native
        # segmenter, including possible matches spanning a segment boundary.
        starts = [
            pos
            for pos in range(len(tokens) - len(separator) + 1)
            if tokens[pos : pos + len(separator)] == separator
        ]
        if starts != [pos - len(separator) for pos in boundaries[1:]]:
            raise ValueError("Unexpected CacheBlend separator in the probe prompt")
        return prompt_receipt(tokens), boundaries

    seed, seed_starts = assemble((header, ridge, valley, question))
    target, target_starts = assemble((header, valley, ridge, target_question))
    documents = [
        {
            "name": "ridge",
            "tokens": len(ridge),
            "seed_start": seed_starts[1],
            "target_start": target_starts[2],
        },
        {
            "name": "valley",
            "tokens": len(valley),
            "seed_start": seed_starts[2],
            "target_start": target_starts[1],
        },
    ]
    return {
        "separator": SEPARATOR,
        "separator_ids": separator,
        "seed": seed,
        "target": target,
        "expected_hit_tokens": target_starts[-1] - len(separator),
        "expected_restored_tokens": len(header) + len(ridge) + len(valley),
        "documents": documents,
    }


def snapshot(ports, directory, suffix):
    totals = []
    for index, port in enumerate(ports):
        metrics = fetch_metrics(HTTP, port)
        (directory / f"replica-{index}-{suffix}.prom").write_text(metrics)
        counts = dict.fromkeys(METRICS.values(), 0.0)
        for family in text_string_to_metric_families(metrics):
            for sample in family.samples:
                if sample.name in METRICS:
                    counts[METRICS[sample.name]] += sample.value
        totals.append(counts)
    return totals


def routed_turn(
    args, directory, label, turn, *, proof=None, max_tokens=OUTPUT_TOKENS, ignore_eos=True
):
    output = directory / label
    output.mkdir(parents=True)
    before = snapshot(args.worker_ports, output, "before")
    logs = [directory / f"replica-{index}.log" for index in range(len(args.worker_ports))]
    offsets = [path.stat().st_size for path in logs]
    write_report(output / "prompt.json", turn)
    try:
        receipt = replay_turn(
            HTTP, args.router_port, output / "response.json", turn,
            max_tokens=max_tokens, ignore_eos=ignore_eos,
        )
    except HTTPError as error:
        body = output / "response-error.body"
        with error:
            body.write_bytes(error.read())
        router_log = directory / "router.log"
        write_report(
            output / "response-error.json",
            {
                "status": error.code,
                "reason": error.reason,
                "body": str(body),
                "router_log": str(router_log),
                "replica_logs": [str(path) for path in logs],
            },
        )
        raise RoutedRequestError(
            f"{label} returned HTTP {error.code} ({error.reason}). "
            f"Response body saved in {body}. See {router_log} and "
            f"{directory / 'replica-*.log'}."
        ) from error

    deadline = time.monotonic() + 45
    while True:
        after = snapshot(args.worker_ports, output, "after")
        delta = [
            {name: end[name] - start[name] for name in start}
            for start, end in zip(before, after, strict=True)
        ]
        if any(value < 0 for counts in delta for value in counts.values()):
            raise ValueError(f"{label}: a replica metrics counter decreased")
        completed = sum(row["completed"] for row in delta)
        ttft_samples = sum(row["ttft_samples"] for row in delta)
        if completed > 1 or ttft_samples > 1:
            raise ValueError(f"{label}: expected just one routed request")
        if completed == ttft_samples == 1:
            replica = next(index for index, row in enumerate(delta) if row["completed"])
            if delta[replica]["ttft_samples"] == 1:
                break
        if time.monotonic() >= deadline:
            raise ValueError(f"{label}: could not attribute one request and TTFT sample")
        time.sleep(0.25)

    receipt.update(
        replica=replica,
        worker_ttft_ms=delta[replica]["ttft_seconds"] * 1000,
        response=str((output / "response.json").relative_to(directory)),
    )
    if proof is not None:
        evidence_path = output / "worker.log"
        receipt.update(
            read_cache_proof(logs[replica], offsets[replica], evidence_path, label, **proof),
            worker_evidence=evidence_path.relative_to(directory).as_posix(),
        )
    return receipt


def read_cache_proof(
    log, offset, evidence_path, label, *, min_stored=0, min_hit=0, min_restored=0,
    blend=False, cold=False,
):
    deadline = time.monotonic() + 20
    while True:
        with log.open("rb") as handle:
            handle.seek(offset)
            lines = handle.read().decode("utf-8", errors="replace")
        evidence_path.write_text(lines)
        stored = max(map(int, re.findall(STORE_LOG, lines)), default=0)
        hit = max(map(int, re.findall(HIT_LOG, lines)), default=0)
        restored = max(map(int, re.findall(RESTORE_LOG, lines)), default=0)
        selected = list(map(int, re.findall(RECOMPUTE_LOG, lines)))
        if cold and (hit or restored):
            raise ValueError(f"{label}: the seed had unexpected cache hits")
        if blend is False and any(selected):
            raise ValueError(f"{label}: unexpectedly ran selective recomputation")
        if (
            stored >= min_stored
            and hit >= min_hit
            and restored >= min_restored
            and (blend is not True or any(selected))
        ):
            break
        if time.monotonic() >= deadline:
            raise ValueError(
                f"{label}: missing native cache evidence "
                f"(stored={stored}, hit={hit}, restored={restored}, selected={selected}); "
                f"see {evidence_path}"
            )
        time.sleep(0.25)
    return {
        "lmcache_stored_tokens": stored,
        "lmcache_hit_tokens": hit,
        "lmcache_restored_tokens": restored,
        "blend_selected_indices": selected,
    }


def run(args, tokenizer):
    turns = load_turns(args.manifest, MODEL, MODEL_REVISION)
    proof = blend_prompts(tokenizer)
    write_report(args.results / "blend-prompts.json", proof)
    count = len(args.worker_ports)
    seeds = []
    targets = []
    for index in range(count):
        label = f"seed-{index}"
        seed = routed_turn(
            args, args.results, label, {"turn": 1, **proof["seed"]},
            proof=dict(cold=True, min_stored=proof["expected_restored_tokens"]),
        )
        if any(row["replica"] == seed["replica"] for row in seeds):
            raise ValueError(f"{label}: round robin repeated a worker in the seed cycle")
        seeds.append(seed)
    for index, seed in enumerate(seeds):
        label = f"target-{index}"
        target = routed_turn(
            args, args.results, label, {"turn": 2, **proof["target"]},
            proof=dict(
                blend=True, min_hit=proof["expected_hit_tokens"],
                min_restored=proof["expected_restored_tokens"],
            ),
        )
        if target["replica"] != seed["replica"]:
            raise ValueError(
                f"{label}: round robin did not return to the corresponding seed worker"
            )
        targets.append(target)
        print(
            f"Replica {target['replica']}: restored {target['lmcache_restored_tokens']} tokens "
            f"with {sum(target['blend_selected_indices'])} selected Blend indices, "
            f"seed TTFT {seed['worker_ttft_ms']:.2f} ms, "
            f"target TTFT {target['worker_ttft_ms']:.2f} ms",
            flush=True,
        )
    mtrag = []
    for index, turn in enumerate(turns):
        receipt = routed_turn(args, args.results, f"mtrag-turn-{turn['turn']}", turn)
        if receipt["replica"] != seeds[index % count]["replica"]:
            raise ValueError(f"MT-RAG Turn {turn['turn']}: unexpected round-robin worker")
        mtrag.append(receipt)
        print(
            f"MT-RAG Turn {turn['turn']}: replica {receipt['replica']}, "
            f"TTFT {receipt['worker_ttft_ms']:.2f} ms",
            flush=True,
        )
    write_report(
        args.results / "summary.json",
        {
            "deployment": "colocated_blend",
            "replicas": count,
            "tensor_parallel_size": 1,
            "router_policy": "round_robin",
            "model": MODEL,
            "model_revision": MODEL_REVISION,
            "manifest_sha256": MANIFEST_SHA,
            "blend_documents": proof["documents"],
            "blend_probe": {
                "prompt_receipt": "blend-prompts.json",
                "seeds": seeds,
                "targets": targets,
            },
            "mtrag": {
                "purpose": (
                    "Verifies routed serving with original token IDs. "
                    "The replay omits added Blend separators."
                ),
                "turns": mtrag,
            },
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--router-port", type=int, required=True)
    parser.add_argument("--worker-ports", type=int, nargs="+", required=True)
    args = parser.parse_args()
    if len(args.worker_ports) not in (1, 4) or len(set(args.worker_ports)) != len(
        args.worker_ports
    ):
        parser.error("Provide one or four distinct worker ports")
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL, revision=MODEL_REVISION, local_files_only=True
    )
    try:
        run(args, tokenizer)
    except RoutedRequestError as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    main()
