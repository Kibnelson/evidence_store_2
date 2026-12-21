"""Exercise an exact prefix and a shifted non-prefix KV hit in one PD request."""

import argparse
import json
import time
from pathlib import Path
from secrets import token_hex

from prometheus_client.parser import text_string_to_metric_families
from upstream_pd_cohort import (
    MODEL,
    MODEL_REVISION,
    OUTPUT_TOKENS,
    fetch_metrics,
    metrics_delta,
    nixl_counters,
    write_report,
)
from upstream_pd_mp_l2_probe import CHUNK_TOKENS, complete, request_json
from upstream_pd_replay import HTTP, load_turns


def counter(port, name, evidence):
    payload = fetch_metrics(HTTP, port)
    evidence.write_text(payload, encoding="utf-8")
    return int(
        sum(
            sample.value
            for family in text_string_to_metric_families(payload)
            for sample in family.samples
            if sample.name in (name, f"{name}_total")
        )
    )


def wait_for_delta(port, name, evidence, before, minimum):
    deadline = time.monotonic() + 45
    while True:
        actual = counter(port, name, evidence) - before
        if actual >= minimum:
            return actual
        if time.monotonic() >= deadline:
            raise ValueError(f"{name} rose by {actual}, expected at least {minimum}")
        time.sleep(1)


def decoder_counters(ports, output, phase):
    totals = []
    for index, port in enumerate(ports):
        payload = fetch_metrics(HTTP, port)
        evidence = output / f"decode{index}-{phase}.prom"
        evidence.write_text(payload, encoding="utf-8")
        totals.append(nixl_counters(payload, evidence))
    return totals


def probe(args):
    output = args.results / "blend-probe"
    output.mkdir()
    config = json.loads((args.results / "blend.json").read_text(encoding="utf-8"))
    trace = args.results / config["trace"]
    tokens = load_turns(args.manifest, MODEL, MODEL_REVISION)[0]["token_ids"]
    middle = 2 * CHUNK_TOKENS
    insert_size = 80
    if len(tokens) <= middle + insert_size or tokens[CHUNK_TOKENS] == tokens[middle]:
        raise ValueError("Frozen prompt cannot seed the shifted-chunk probe")
    shifted = CHUNK_TOKENS + insert_size
    moved_span = [shifted, shifted + CHUNK_TOKENS]
    target = tokens[:CHUNK_TOKENS] + tokens[middle : middle + insert_size]
    target += tokens[CHUNK_TOKENS:middle] + tokens[middle + insert_size :]
    salt = f"es2-blend-{token_hex(16)}"

    fingerprints = "lmcache_blend_fingerprints_registered"
    before = counter(args.prefill_cache_port, fingerprints, output / "seed-before.prom")
    _, seed_stats = complete(args.prefill_port, output / "seed.json", tokens, salt)
    if seed_stats["num_vllm_cached_tokens"] or seed_stats["num_lmcache_cached_tokens"]:
        raise ValueError(f"Expected a cold seed, got {seed_stats}")
    seeded_chunks = wait_for_delta(
        args.prefill_cache_port, fingerprints, output / "seed-after.prom", before, 2
    )

    trace_size = trace.stat().st_size if trace.exists() else 0
    before_decode = decoder_counters(args.decoder_ports, output, "before")
    shifted_chunks = "lmcache_blend_scatter_shifted_chunks"
    scattered_before = counter(
        args.prefill_cache_port, shifted_chunks, output / "reuse-before.prom"
    )
    reply = request_json(
        args.router_port,
        "/v1/completions",
        output / "reuse.json",
        timeout=180,
        payload={
            "model": MODEL,
            "prompt": target,
            "cache_salt": salt,
            "add_special_tokens": False,
            "return_token_ids": True,
            "stream": False,
            "temperature": 0,
            "max_tokens": OUTPUT_TOKENS,
            "ignore_eos": True,
        },
    )
    choice = reply["choices"][0]
    if (
        choice["prompt_token_ids"] != target
        or reply["usage"]["prompt_tokens"] != len(target)
        or len(choice["token_ids"]) != OUTPUT_TOKENS
    ):
        raise ValueError("Router returned unexpected prompt or output tokens")

    if not trace.is_file():
        raise ValueError("Prefill did not emit any Blend evidence")
    with trace.open("rb") as stream:
        stream.seek(trace_size)
        events = [json.loads(row) for row in stream]
    candidates = [event for event in events if event.get("event") == "prefill_blended"]
    if len(candidates) != 1:
        raise ValueError(f"Expected one blended prefill, got {candidates}")
    event = candidates[0]
    matched = event["matched_tokens"]
    selected = min(matched, max(1, int(matched * config["recompute_ratio"])))
    expected_active = len(target) - event["prefix_tokens"] - matched + selected
    if (
        event["prefix_tokens"] < CHUNK_TOKENS
        or moved_span not in event["matched_spans"]
        or matched <= 0
        or event["selected_matched_tokens"] != selected
        or event["recomputed_tokens_after_check_layer"] != expected_active
        or event["layers"] <= event["check_layer"] + 1
    ):
        raise ValueError(
            f"Expected an exact prefix and shifted Blend recompute, got {event}"
        )
    shifted_count = wait_for_delta(
        args.prefill_cache_port,
        shifted_chunks,
        output / "reuse-after.prom",
        scattered_before,
        1,
    )
    after_decode = decoder_counters(args.decoder_ports, output, "after")
    handoff = [
        metrics_delta(before, after)
        for before, after in zip(before_decode, after_decode, strict=True)
    ]
    if (
        sum(row["transfers"] for row in handoff) != 1
        or sum(row["bytes"] for row in handoff) <= 0
    ):
        raise ValueError(f"Expected one nonempty NIXL transfer, got {handoff}")

    reference_trace_size = trace.stat().st_size
    reference, reference_stats = complete(
        args.prefill_port,
        output / "full-prefill-reference.json",
        target,
        f"es2-blend-reference-{token_hex(16)}",
    )
    if (
        reference_stats["num_vllm_cached_tokens"]
        or reference_stats["num_lmcache_cached_tokens"]
    ):
        raise ValueError(f"Expected a cold reference, got {reference_stats}")
    with trace.open("rb") as stream:
        stream.seek(reference_trace_size)
        if any(json.loads(row).get("event") == "prefill_blended" for row in stream):
            raise ValueError("Expected the cold reference to use full prefill")
    write_report(
        output / "summary.json",
        {
            "source_span": [CHUNK_TOKENS, middle],
            "destination_span": moved_span,
            "seeded_chunks": seeded_chunks,
            "shifted_chunks_restored": shifted_count,
            "prefill_evidence": event,
            "nixl_by_decoder": handoff,
            "reference_output_token_ids_match": choice["token_ids"] == reference,
        },
    )
    print(
        f"MP Blend probe passed with {event['prefix_tokens']} prefix tokens, "
        f"{shifted_count} shifted cache chunk(s), and one NIXL handoff."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--prefill-port", type=int, required=True)
    parser.add_argument("--prefill-cache-port", type=int, required=True)
    parser.add_argument("--router-port", type=int, required=True)
    parser.add_argument("--decoder-ports", type=int, nargs=3, required=True)
    args = parser.parse_args()
    try:
        probe(args)
    except (KeyError, IndexError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"MP Blend probe failed: {error}\n")


if __name__ == "__main__":
    main()
