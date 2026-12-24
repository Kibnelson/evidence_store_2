#!/usr/bin/env python3
"""Verify one frozen prompt is restored from filesystem L2 to a worker's GPU."""

import argparse
import json
from pathlib import Path
from secrets import token_hex
import time
from urllib.request import Request

from prometheus_client.parser import text_string_to_metric_families

from upstream_pd_cohort import MODEL, MODEL_REVISION, OUTPUT_TOKENS, fetch_metrics, write_report
from upstream_pd_replay import HTTP, load_turns


CHUNK_TOKENS = 256
L2_STORED = "lmcache_mp_l2_store_completed_objects_chunks_total"
L2_LOADED = "lmcache_mp_l2_prefetch_load_completed_chunks_total"
L1_STORED = "lmcache_mp_l1_write_chunks_total"
GPU_LOADED = "lmcache_mp_num_chunks_loaded_total"


def request_json(port, endpoint, evidence, *, payload=None, timeout=10):
    body = json.dumps(payload).encode() if payload is not None else None
    request = Request(f"http://127.0.0.1:{port}{endpoint}", body, {"Content-Type": "application/json"})
    with HTTP.open(request, timeout=timeout) as response:
        raw = response.read()
    evidence.write_bytes(raw)
    return json.loads(raw)


def complete(port, evidence, ids, cache_salt):
    reply = request_json(
        port, "/v1/completions", evidence, timeout=180,
        payload={
            "model": MODEL,
            "prompt": ids,
            "cache_salt": cache_salt,
            "add_special_tokens": False,
            "return_token_ids": True,
            "stream": False,
            "temperature": 0,
            "max_tokens": OUTPUT_TOKENS,
            "ignore_eos": True,
            "kv_transfer_params": {"cached_token_stats": True},
        },
    )
    choice = reply["choices"][0]
    if choice["prompt_token_ids"] != ids or reply["usage"]["prompt_tokens"] != len(ids):
        raise ValueError(f"{evidence.name} returned different prompt tokens")
    if len(choice["token_ids"]) != OUTPUT_TOKENS:
        raise ValueError(f"{evidence.name} returned a different number of output tokens")
    return choice["token_ids"], reply["kv_transfer_params"]["cached_token_stats"]


def counters(port, evidence, names, cache_salt):
    payload = fetch_metrics(HTTP, port)
    evidence.write_text(payload, encoding="utf-8")
    totals = dict.fromkeys(names, 0)
    for family in text_string_to_metric_families(payload):
        for sample in family.samples:
            if sample.name in totals and sample.labels.get("cache_salt") == cache_salt:
                totals[sample.name] += int(sample.value)
    return totals


def wait_for_chunks(port, evidence, before, cache_salt, minimum, *, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        after = counters(port, evidence, before, cache_salt)
        delta = {name: after[name] - value for name, value in before.items()}
        if all(value >= minimum for value in delta.values()):
            return delta
        if time.monotonic() >= deadline:
            raise ValueError(f"{evidence.name}: wanted at least {minimum} probe chunks per counter, got {delta}")
        time.sleep(1)


def clear_local_prefixes(gpu_port, cache_port, output, *, timeout=60):
    deadline = time.monotonic() + timeout
    while True:
        receipt = request_json(cache_port, "/cache/clear", output / "clear-l1.json",
                               payload={"tier": "l1", "force": False})
        if receipt.get("cleared") != {"tier": "l1"}:
            raise ValueError(f"Expected an L1-only clear, got {receipt}")
        status = request_json(cache_port, "/status", output / "cleared-l1-status.json")
        reset = request_json(gpu_port, "/reset_prefix_cache?reset_external=false",
                             output / "reset-prefix-cache.json", payload={})
        used_bytes = status["storage_manager"]["l1_usage"][0]
        gpu_reset = reset.get("success")
        if used_bytes == 0 and gpu_reset is True:
            return
        if time.monotonic() >= deadline:
            raise ValueError(
                f"Cache clear timed out in {output} with {used_bytes} L1 bytes remaining "
                f"and GPU prefix reset success={gpu_reset}"
            )
        time.sleep(1)


def probe(args):
    storage = json.loads((args.results / "storage.json").read_text(encoding="utf-8"))
    if storage["mode"] != args.storage_mode:
        raise ValueError("Storage receipt differs from requested probe mode")
    disk = args.storage_mode != "memory"
    shared_mp = args.shared_mp
    if shared_mp and (
        args.prefill_cache_port != args.decoder_cache_port or storage.get("mp_layout") != "shared"
    ):
        raise ValueError("Shared MP control requires the same cache server on both workers")
    if not disk and not shared_mp:
        raise ValueError("The memory control requires a shared MP deployment")
    output = args.results / ("shared-mp-probe" if shared_mp else "l2-probe")
    output.mkdir()
    turn = load_turns(args.manifest, MODEL, MODEL_REVISION)[0]
    ids = turn["token_ids"]
    chunks = len(ids) // CHUNK_TOKENS
    cache_salt = f"l2-probe-{token_hex(16)}"
    seed_metric = L2_STORED if disk else L1_STORED
    seed_before = counters(args.prefill_cache_port, output / "seed-before.prom", (seed_metric,), cache_salt)
    seed_ids, seed_stats = complete(args.prefill_port, output / "seed.json", ids, cache_salt)
    if seed_stats["num_vllm_cached_tokens"] != 0 or seed_stats["num_lmcache_cached_tokens"] != 0:
        raise ValueError(f"Expected a cold seed request, got {seed_stats}")
    stored = wait_for_chunks(args.prefill_cache_port, output / "seed-after.prom",
                             seed_before, cache_salt, chunks)

    if shared_mp:
        reuse_role, gpu_port, cache_port = "decode0", args.decoder_port, args.decoder_cache_port
        if disk:
            clear_local_prefixes(gpu_port, cache_port, output)
    elif args.storage_mode == "independent-l2":
        clear_local_prefixes(args.prefill_port, args.prefill_cache_port, output)
        reuse_role, gpu_port, cache_port = "prefill", args.prefill_port, args.prefill_cache_port
    else:
        reuse_role, gpu_port, cache_port = "decode0", args.decoder_port, args.decoder_cache_port

    load_metrics = (L2_LOADED, GPU_LOADED) if disk else (GPU_LOADED,)
    before = counters(cache_port, output / "reuse-before.prom", load_metrics, cache_salt)
    reuse_ids, reuse_stats = complete(gpu_port, output / "reuse.json", ids, cache_salt)
    if (reuse_stats["num_vllm_cached_tokens"] != 0
            or reuse_stats["num_lmcache_extra_cached_tokens"] < chunks * CHUNK_TOKENS):
        raise ValueError(f"Expected a cold GPU to restore the full LMCache prefix, got {reuse_stats}")
    if reuse_ids != seed_ids:
        raise ValueError("Seed and reuse returned different output token IDs")
    loads = wait_for_chunks(cache_port, output / "reuse-after.prom", before, cache_salt, chunks)

    adapters = storage["adapters"]
    receipt = {
        "storage_mode": args.storage_mode,
        "prompt_tokens": len(ids),
        "prompt_sha256": turn["prompt_sha256"],
        "cache_salt": cache_salt,
        "seed_role": "prefill",
        "seed_path": adapters["prefill"]["base_path"] if disk else None,
        "reuse_role": reuse_role,
        "reuse_path": adapters[reuse_role]["base_path"] if disk else None,
        "seed_cached_token_stats": seed_stats,
        "reuse_cached_token_stats": reuse_stats,
        "l1_chunks_stored": stored.get(L1_STORED),
        "l2_chunks_stored": stored.get(L2_STORED),
        "l2_chunks_loaded": loads.get(L2_LOADED),
        "gpu_chunks_restored": loads[GPU_LOADED],
        "output_token_ids_match": True,
    }
    write_report(output / "summary.json", receipt)
    tier = "filesystem L2" if disk else "DRAM L1"
    print(f"MP probe passed: prefill stored {stored[seed_metric]} chunks in {tier}. "
          f"{reuse_role} restored {receipt['gpu_chunks_restored']} chunks to GPU.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("--storage-mode", choices=("memory", "independent-l2", "shared-l2"), required=True)
    parser.add_argument("--shared-mp", action="store_true", help="validate a direct P-to-D MP restore")
    parser.add_argument("--prefill-port", type=int, required=True)
    parser.add_argument("--decoder-port", type=int, required=True)
    parser.add_argument("--prefill-cache-port", type=int, required=True)
    parser.add_argument("--decoder-cache-port", type=int, required=True)
    args = parser.parse_args()
    try:
        probe(args)
    except (KeyError, IndexError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"LMCache L2 probe failed: {error}\n")


if __name__ == "__main__":
    main()
