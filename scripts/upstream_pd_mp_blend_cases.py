"""Replay selected natural MT-RAG prompts and keep complete responses."""

import argparse
import gzip
import json
from hashlib import sha256
from itertools import zip_longest
from pathlib import Path

from upstream_pd_cohort import (
    MODEL,
    MODEL_REVISION,
    check_conversation,
    load_conversations,
    metrics_delta,
    write_report,
)
from upstream_pd_mp_blend_probe import (
    PREFILL_METRICS,
    SHIFTED_CHUNKS,
    WRITTEN_CHUNKS,
    counter,
    decoder_counters,
    events_since,
    reset_gpu_prefix,
    scrape,
    wait_for_metrics,
)
from upstream_pd_mp_l2_probe import CHUNK_TOKENS, GPU_LOADED, clear_local_prefixes, request_json
from upstream_pd_mp_load import cache_drained, counter_deltas

MAX_CONTEXT = 4096
MAX_OUTPUT_TOKENS = 128
REPEAT_THREADS_SHA256 = (
    "bdc01facc2aebdf026fff58dc483977e357178ff9b0a28c2a5b65e49de4e5e62"
)
REPEAT_THREADS = (
    ("cloud-dialog-nodes", "f5a8ca2f2bc12180940167fb920bb018", 9),
    ("west-nile-reporting", "e52ab8d5f61ccdfc3712a2608d8c2aba", 10),
    ("mars-sample-collection", "72ba19c38518da1fc894fc638a2802f7", 9),
)


def cases(conversations):
    def ordered(*numbers):
        streams = [
            [(number, turn["turn"]) for turn in conversations[number]["turns"]]
            for number in numbers
        ]
        return [key for row in zip_longest(*streams) for key in row if key is not None]

    return (
        ("aviation-photography", ordered(1), ()),
        (
            "guinea-pig-turn-1",
            ordered(6),
            (((6, 1), (6, 2), 256, 128), ((6, 1), (6, 4), 256, 995)),
        ),
        ("shared-football-docs", ordered(9, 16), ()),
        ("cross-conversation-shift", [(6, 5), (2, 6)], (((6, 5), (2, 6), 1536, 1038),)),
    )


def load_repeat_threads(path):
    raw = path.read_bytes()
    digest = sha256(raw).hexdigest()
    if digest != REPEAT_THREADS_SHA256:
        raise ValueError(
            "Repeated-passage MT-RAG workload SHA-256 differs from the frozen fixture"
        )
    metadata = json.loads(gzip.decompress(raw))
    if (
        metadata["schema_version"],
        metadata["dataset"],
        metadata["layout"],
        metadata["model"],
        metadata["model_revision"],
    ) != (1, "mtrag", "chat", MODEL, MODEL_REVISION):
        raise ValueError("Unexpected repeated-passage MT-RAG workload")
    conversations = metadata["conversations"]
    if len(conversations) != len(REPEAT_THREADS):
        raise ValueError("Expected the three complete repeated-passage conversations")
    for (_, identity, turns), row in zip(REPEAT_THREADS, conversations, strict=True):
        if row["conversation_id"] != identity or len(row["turns"]) != turns:
            raise ValueError(f"Expected conversation {identity} with {turns} turns")
        check_conversation(row, MAX_CONTEXT - MAX_OUTPUT_TOKENS)
    return conversations, digest


def repeat_cases(conversations):
    for number, (case, _, turns) in enumerate(REPEAT_THREADS, 1):
        candidates = conversations[number]["candidate_shifts"]
        yield (
            case,
            [(number, turn) for turn in range(1, turns + 1)],
            [
                (
                    (number, shift["seed"]["turn"]),
                    (number, shift["target"]["turn"]),
                    shift["seed"]["span"][0],
                    shift["target"]["span"][0],
                )
                for shift in candidates
            ],
        )


def replay(
    args, output, key, identity, turn, trace, salt, seed_chunks,
    *, max_output_tokens=MAX_OUTPUT_TOKENS,
):
    ids = turn["token_ids"]
    if len(ids) + max_output_tokens > MAX_CONTEXT:
        raise ValueError(
            f"{output}: prompt plus generation exceeds {MAX_CONTEXT} tokens"
        )
    payload = {
        "model": MODEL,
        "prompt": ids,
        "cache_salt": salt,
        "add_special_tokens": False,
        "return_token_ids": True,
        "stream": False,
        "temperature": 0,
        "max_tokens": max_output_tokens,
    }
    write_report(output / "request.json", payload)
    trace_offset = trace.stat().st_size if trace.is_file() else 0
    p_before = scrape(args.prefill_port, output / "prefill-before.prom")
    mp_before = scrape(args.prefill_cache_port, output / "lmcache-prefill-before.prom")
    d_before = decoder_counters(args.decoder_ports, output, "before")
    response = request_json(
        args.router_port,
        "/v1/completions",
        output / "response.json",
        timeout=180,
        payload=payload,
    )
    choice = response["choices"][0]
    usage = response["usage"]
    completion_tokens = len(choice["token_ids"])
    if (
        choice["prompt_token_ids"] != ids
        or usage["prompt_tokens"] != len(ids)
        or completion_tokens != usage["completion_tokens"]
        or completion_tokens > max_output_tokens
    ):
        raise ValueError(f"{output}: prompt or completion token counts differ")

    p_after = wait_for_metrics(
        args.prefill_port,
        output / "prefill-after.prom",
        lambda sample: (
            counter_deltas(p_before, sample, PREFILL_METRICS).get("ttft_samples", 0)
            >= 1
        ),
        f"{output}: missing P TTFT sample",
    )
    prefill = counter_deltas(p_before, p_after, PREFILL_METRICS)
    if prefill["ttft_samples"] != 1:
        raise ValueError(f"{output}: expected one P TTFT sample, got {prefill}")

    writes_before = counter(mp_before, WRITTEN_CHUNKS, salt=salt)
    mp_after = wait_for_metrics(
        args.prefill_cache_port,
        output / "lmcache-prefill-after.prom",
        lambda sample: (
            cache_drained(sample)
            and counter(sample, WRITTEN_CHUNKS, salt=salt) - writes_before
            >= seed_chunks
        ),
        f"{output}: P cache transfers did not drain or the seed did not commit {seed_chunks} chunks",
    )
    shifted = counter(mp_after, SHIFTED_CHUNKS) - counter(mp_before, SHIFTED_CHUNKS)
    restored = counter(mp_after, GPU_LOADED, salt=salt) - counter(
        mp_before, GPU_LOADED, salt=salt
    )
    events = events_since(trace, trace_offset)
    if min(shifted, restored) < 0 or (args.mode == "prefix" and (shifted or events)):
        raise ValueError(f"{output}: unexpected Blend or LMCache counters")

    d_after = decoder_counters(args.decoder_ports, output, "after")
    transfers = [
        metrics_delta(before, after)
        for before, after in zip(d_before, d_after, strict=True)
    ]
    nixl = {
        name: sum(delta[name] for delta in transfers)
        for name in ("transfers", "bytes", "failures")
    }
    if nixl["transfers"] != 1 or not nixl["bytes"]:
        raise ValueError(f"{output}: expected one nonempty NIXL handoff, got {nixl}")
    return {
        "conversation": key[0],
        "conversation_id": identity,
        "turn": key[1],
        "prompt_sha256": turn["prompt_sha256"],
        "prompt_tokens": len(ids),
        "completion_tokens": completion_tokens,
        "finish_reason": choice["finish_reason"],
        "prefill_ttft_ms": prefill["ttft_seconds_sum"] * 1000,
        "local_prefix_tokens": int(prefill.get("local_prefix_tokens", 0)),
        "external_prefix_tokens": int(prefill.get("external_prefix_tokens", 0)),
        "mp_chunks_restored": restored,
        "mp_chunks_committed": counter(mp_after, WRITTEN_CHUNKS, salt=salt)
        - writes_before,
        "shifted_chunks": shifted,
        "blend_events": events,
        "nixl_transfers": nixl["transfers"],
        "nixl_bytes": nixl["bytes"],
        "nixl_failures": nixl["failures"],
    }


def run(args):
    warm_threads = args.workload == "warm-repeat-threads"
    if args.workload in ("repeat-threads", "warm-repeat-threads"):
        selected, cohort_digest = load_repeat_threads(args.cohort)
        select_cases = repeat_cases
    else:
        selected, cohort_digest = load_conversations(
            args.manifest, args.cohort, 20, MAX_CONTEXT
        )
        select_cases = cases
    conversations = dict(enumerate(selected, 1))
    output = args.results / "targeted"
    output.mkdir()
    trace = args.results / "blend-events.jsonl"
    report = {
        "mode": args.mode,
        "model": MODEL,
        "cohort_sha256": cohort_digest,
        "max_model_len": MAX_CONTEXT,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "temperature": 0,
        "cases": [],
    }
    if warm_threads:
        report["warmup_turns"] = 1

    def tokens(key):
        conversation, turn = key
        return conversations[conversation]["turns"][turn - 1]["token_ids"]

    for case, keys, shifts in select_cases(conversations):
        seed = keys[0]
        seed_chunks = 0
        candidates = []
        case_order = {key: index for index, key in enumerate(keys)}
        for source, target, source_start, target_start in shifts:
            source_span = [source_start, source_start + CHUNK_TOKENS]
            target_span = [target_start, target_start + CHUNK_TOKENS]
            source_chunk = tokens(source)[slice(*source_span)]
            if (
                case_order[source] >= case_order[target]
                or source_start < 0
                or source_start % CHUNK_TOKENS != 0
                or target_start < 0
                or source_start == target_start
                or len(source_chunk) != CHUNK_TOKENS
                or source_chunk != tokens(target)[slice(*target_span)]
            ):
                raise ValueError(
                    f"{case}: frozen prompts differ from the expected shifted span"
                )
            # The cold first request must commit its seed. Subsequent turns can
            # preserve previously committed chunks, so wait for their stores
            # to drain without requiring new writes.
            if source == seed:
                seed_chunks = max(seed_chunks, source_span[1] // CHUNK_TOKENS)
            candidates.append(
                {
                    "seed": {
                        "conversation": source[0],
                        "turn": source[1],
                        "span": source_span,
                    },
                    "target": {
                        "conversation": target[0],
                        "turn": target[1],
                        "span": target_span,
                    },
                }
            )
        if warm_threads:
            seed_chunks = len(tokens(seed)) // CHUNK_TOKENS
        print(f"{args.mode}: {case}, {len(keys)} requests", flush=True)
        receipts = []
        for key in keys:
            number, turn = key
            row = conversations[number]
            directory = output / case / f"c{number:02d}-t{turn:02d}"
            directory.mkdir(parents=True)
            warming = warm_threads and key == seed
            if warming:
                clear_local_prefixes(args.prefill_port, args.prefill_cache_port, directory)
            receipt = replay(
                args,
                directory,
                key,
                row["conversation_id"],
                row["turns"][turn - 1],
                trace,
                f"es2-targeted-{case}",
                seed_chunks if key == seed else 0,
            )
            if warming:
                reset_gpu_prefix(args.prefill_port, directory.parent)
            elif warm_threads and turn == 2 and receipt["local_prefix_tokens"]:
                raise ValueError(f"{case}: unexpected P GPU prefix hits after the Turn 1 reset")
            receipt["response"] = (
                (directory / "response.json").relative_to(output).as_posix()
            )
            receipts.append(receipt)
            label = " (warmup)" if warming else ""
            print(
                f"  Conversation #{number}, Turn {turn}{label}: {receipt['shifted_chunks']} shifted, "
                f"{len(receipt['blend_events'])} Blend event(s)",
                flush=True,
            )
        report["cases"].append(
            {"id": case, "candidate_shifts": candidates, "turns": receipts}
        )
    write_report(output / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("cohort", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--router-port", type=int, required=True)
    parser.add_argument("--prefill-port", type=int, required=True)
    parser.add_argument("--prefill-cache-port", type=int, required=True)
    parser.add_argument("--decoder-ports", type=int, nargs=3, required=True)
    parser.add_argument("--mode", choices=("prefix", "blend"), required=True)
    parser.add_argument(
        "--workload", choices=("targeted", "repeat-threads", "warm-repeat-threads"), default="targeted"
    )
    args = parser.parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.exit(1, f"Targeted MT-RAG replay failed: {error}\n")


if __name__ == "__main__":
    main()
