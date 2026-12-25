"""Exercise the same shifted prompt with prefix-only or Blend prefill."""

import argparse
import hashlib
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
from upstream_pd_mp_l2_probe import CHUNK_TOKENS, GPU_LOADED, complete, request_json
from upstream_pd_mp_load import counter_deltas
from upstream_pd_replay import HTTP, load_turns

WRITTEN_CHUNKS = "lmcache_mp_l1_write_chunks_total"
FINGERPRINTS = "lmcache_blend_fingerprints_registered"
SHIFTED_CHUNKS = "lmcache_blend_scatter_shifted_chunks"
PREFILL_METRICS = {
    "vllm:prefix_cache_hits_total": "local_prefix_tokens",
    "vllm:external_prefix_cache_hits_total": "external_prefix_tokens",
    "vllm:time_to_first_token_seconds_count": "ttft_samples",
    "vllm:time_to_first_token_seconds_sum": "ttft_seconds_sum",
}


def scrape(port, evidence):
    payload = fetch_metrics(HTTP, port)
    evidence.write_text(payload, encoding="utf-8")
    return payload


def counter(payload, name, *, salt=None):
    return int(
        sum(
            sample.value
            for family in text_string_to_metric_families(payload)
            for sample in family.samples
            if sample.name in (name, f"{name}_total")
            and (salt is None or sample.labels.get("cache_salt") == salt)
        )
    )


def wait_for_metrics(port, evidence, ready, message):
    deadline = time.monotonic() + 45
    while True:
        payload = scrape(port, evidence)
        if ready(payload):
            return payload
        if time.monotonic() >= deadline:
            raise ValueError(message)
        time.sleep(1)


def reset_gpu_prefix(port, output):
    deadline = time.monotonic() + 45
    while True:
        reply = request_json(
            port,
            "/reset_prefix_cache?reset_external=false",
            output / "reset-prefix-cache.json",
            payload={},
        )
        if reply["success"] is True:
            return
        if time.monotonic() >= deadline:
            raise ValueError(
                "Could not reset prefill GPU prefix cache while preserving MP"
            )
        time.sleep(1)


def decoder_counters(ports, output, phase):
    totals = []
    for index, port in enumerate(ports):
        evidence = output / f"decode{index}-{phase}.prom"
        totals.append(nixl_counters(scrape(port, evidence), evidence))
    return totals


def events_since(trace, offset):
    if not trace.is_file():
        return []
    with trace.open("rb") as stream:
        stream.seek(offset)
        events = [json.loads(row) for row in stream]
    return [event for event in events if event.get("event") == "prefill_blended"]


def token_sha256(tokens):
    return hashlib.sha256(
        json.dumps(tokens, separators=(",", ":")).encode()
    ).hexdigest()


def probe(args):
    output = args.results / "blend-probe"
    output.mkdir()
    blend = args.mode == "blend"
    config_path = args.results / "blend.json"
    if blend != config_path.is_file():
        raise ValueError("Probe mode disagrees with the launcher's Blend configuration")
    config = json.loads(config_path.read_text(encoding="utf-8")) if blend else {}
    trace = args.results / config.get("trace", "blend-events.jsonl")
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

    seed_before = scrape(args.prefill_cache_port, output / "seed-before.prom")
    written_before = counter(seed_before, WRITTEN_CHUNKS, salt=salt)
    fingerprints_before = counter(seed_before, FINGERPRINTS)
    _, seed_stats, _ = complete(args.prefill_port, output / "seed.json", tokens, salt)
    if seed_stats["num_vllm_cached_tokens"] or seed_stats["num_lmcache_cached_tokens"]:
        raise ValueError(f"Expected a cold seed, got {seed_stats}")
    # The earlier smoke uses the same tokens. A fresh salt requires new KV
    # writes, while the Blend matcher can reuse its existing fingerprints.
    # The shifted scatter and model event below verify that the index works.
    seed_after = wait_for_metrics(
        args.prefill_cache_port,
        output / "seed-after.prom",
        lambda payload: (
            counter(payload, WRITTEN_CHUNKS, salt=salt) - written_before >= 2
        ),
        f"The seed did not commit two MP chunks under {salt}. "
        f"See {output / 'seed-after.prom'}",
    )
    seeded_chunks = counter(seed_after, WRITTEN_CHUNKS, salt=salt) - written_before
    seeded_fingerprints = counter(seed_after, FINGERPRINTS) - fingerprints_before
    print(
        f"MP seed committed {seeded_chunks} chunks under the probe salt "
        f"with {seeded_fingerprints} new fingerprint registrations.",
        flush=True,
    )

    if args.reset_gpu_prefix:
        reset_gpu_prefix(args.prefill_port, output)

    trace_size = trace.stat().st_size if trace.exists() else 0
    p_before = scrape(args.prefill_port, output / "prefill-before.prom")
    before_decode = decoder_counters(args.decoder_ports, output, "before")
    mp_before = scrape(args.prefill_cache_port, output / "reuse-before.prom")
    shifted_before = counter(mp_before, SHIFTED_CHUNKS)
    restored_before = counter(mp_before, GPU_LOADED, salt=salt)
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

    p_after = wait_for_metrics(
        args.prefill_port,
        output / "prefill-after.prom",
        lambda payload: (
            counter_deltas(p_before, payload, PREFILL_METRICS).get("ttft_samples", 0)
            >= 1
        ),
        "Prefill did not emit a TTFT sample for the probe request",
    )
    prefill = counter_deltas(p_before, p_after, PREFILL_METRICS)
    local = int(prefill["local_prefix_tokens"])
    external = int(prefill["external_prefix_tokens"])
    prefix_tokens = local + external
    if prefix_tokens != CHUNK_TOKENS or prefill["ttft_samples"] != 1:
        raise ValueError(
            f"Expected one request with a {CHUNK_TOKENS}-token prefix, got {prefill}"
        )
    if args.reset_gpu_prefix and (local != 0 or external != CHUNK_TOKENS):
        raise ValueError(
            f"Expected MP to supply the whole prefix after the GPU reset, got {prefill}"
        )

    candidates = events_since(trace, trace_size)
    if len(candidates) != int(blend):
        mp_after = scrape(args.prefill_cache_port, output / "reuse-after.prom")
        shifted_count = counter(mp_after, SHIFTED_CHUNKS) - shifted_before
        raise ValueError(
            f"Expected {int(blend)} blended prefill event, got {candidates}. "
            f"MP reported {shifted_count} shifted chunks, "
            f"with {fingerprints_before} fingerprints registered before seeding."
        )
    event = candidates[0] if blend else None
    recompute_rows = len(target) - prefix_tokens
    if event is not None:
        matched = event["matched_tokens"]
        selected = min(matched, max(1, int(matched * config["recompute_ratio"])))
        recompute_rows = len(target) - prefix_tokens - matched + selected
        if (
            event["prefix_tokens"] != prefix_tokens
            or moved_span not in event["matched_spans"]
            or matched <= 0
            or event["selected_matched_tokens"] != selected
            or event["recomputed_tokens_after_check_layer"] != recompute_rows
            or event["layers"] <= event["check_layer"] + 1
        ):
            raise ValueError(
                f"Expected an exact prefix and shifted Blend recompute, got {event}"
            )

    mp_after = wait_for_metrics(
        args.prefill_cache_port,
        output / "reuse-after.prom",
        lambda payload: (
            counter(payload, SHIFTED_CHUNKS) - shifted_before >= int(blend)
            and counter(payload, GPU_LOADED, salt=salt) - restored_before
            >= int(args.reset_gpu_prefix)
        ),
        "MP did not emit the expected shifted-chunk or GPU-restore counters",
    )
    shifted_count = counter(mp_after, SHIFTED_CHUNKS) - shifted_before
    restored_chunks = counter(mp_after, GPU_LOADED, salt=salt) - restored_before
    if not blend and shifted_count != 0:
        raise ValueError(f"Prefix control recorded {shifted_count} shifted chunks")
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

    reference_trace_size = trace.stat().st_size if trace.exists() else 0
    reference, reference_stats, _ = complete(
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
    if events_since(trace, reference_trace_size):
        raise ValueError("Expected the cold reference to use full prefill")
    write_report(
        output / "summary.json",
        {
            "mode": args.mode,
            "seed_sha256": token_sha256(tokens),
            "prompt_tokens": len(target),
            "prompt_sha256": token_sha256(target),
            "source_span": [CHUNK_TOKENS, middle],
            "destination_span": moved_span,
            "seeded_chunks": seeded_chunks,
            "seeded_fingerprints": seeded_fingerprints,
            "fingerprints_registered_before_seed": fingerprints_before,
            "gpu_prefix_reset": args.reset_gpu_prefix,
            "prefill_prefix": {
                "local_prefix_tokens": local,
                "external_prefix_tokens": external,
            },
            "prefill_ttft": {
                "samples": int(prefill["ttft_samples"]),
                "seconds_sum": prefill["ttft_seconds_sum"],
            },
            "mp_chunks_restored": restored_chunks,
            "shifted_chunks_restored": shifted_count,
            "recompute_rows_after_check_layer": recompute_rows,
            "prefill_evidence": event,
            "nixl_by_decoder": handoff,
            "reference_output_token_ids_match": choice["token_ids"] == reference,
        },
    )
    print(
        f"MP {args.mode} probe passed with {prefix_tokens} prefix tokens, "
        f"{shifted_count} shifted cache chunk(s), and one NIXL handoff."
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--mode", choices=("prefix", "blend"), default="blend")
    parser.add_argument("--reset-gpu-prefix", action="store_true")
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
