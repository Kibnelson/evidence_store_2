"""Exercise exact MT-RAG prompts and verify native cache or NIXL evidence."""

import argparse
import hashlib
import json
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from prometheus_client.parser import text_string_to_metric_families


MANIFEST_SHA = "7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f"
CONVERSATION = "1534a095279f2cb888fb0bea17bd70da"
NIXL_METRICS = {
    "vllm:nixl_bytes_transferred_sum": "bytes",
    "vllm:nixl_bytes_transferred_count": "transfers",
    "vllm:nixl_num_failed_transfers_total": "failures",
}
STORE_METRIC = {"lmcache_mp_l0_l1_store_throughput_GB_per_second_count": "stores"}
LOAD_METRIC = {"lmcache_mp_num_chunks_loaded_total": "chunks"}
PEER_LOAD_METRIC = {"lmcache_mp_l2_prefetch_load_completed_chunks_total": "peer chunks"}
HTTP = build_opener(ProxyHandler({}))


def load_turns(path, model, revision):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != MANIFEST_SHA:
        raise SystemExit("Unexpected MT-RAG manifest SHA-256")
    manifest = json.loads(raw)
    turns = manifest["layouts"]["chat"]
    if (manifest["conversation_id"], manifest["model"], manifest["model_revision"]) != (
        CONVERSATION, model, revision
    ) or [(turn["turn"], len(turn["token_ids"])) for turn in turns] != list(
        enumerate([702, 669, 723, 765, 851], 1)
    ):
        raise SystemExit("Unexpected conversation, model revision, or turn lengths")
    for turn in turns:
        encoded = json.dumps(turn["token_ids"], separators=(",", ":")).encode()
        if hashlib.sha256(encoded).hexdigest() != turn["prompt_sha256"]:
            raise SystemExit(f"Turn {turn['turn']} prompt token hash mismatch")
    return turns


def completion(port, result_file, model, ids, *, cache_stats=False):
    payload = {
        "model": model,
        "prompt": ids,
        "add_special_tokens": False,
        "return_token_ids": True,
        "stream": False,
        "temperature": 0,
        "max_tokens": 8,
        "ignore_eos": True,
    }
    if cache_stats:
        payload["kv_transfer_params"] = {"cached_token_stats": True}
    request = Request(
        f"http://127.0.0.1:{port}/v1/completions",
        json.dumps(payload).encode(),
        {"Content-Type": "application/json"},
    )
    with HTTP.open(request, timeout=180) as response:
        body = response.read()
    result_file.write_bytes(body)
    reply = json.loads(body)
    choice = reply["choices"][0]
    if choice["prompt_token_ids"] != ids or reply["usage"]["prompt_tokens"] != len(ids):
        raise SystemExit(f"{result_file.name} returned different prompt tokens")
    if not choice["token_ids"]:
        raise SystemExit(f"{result_file.name} returned no generated tokens")
    return reply


def scrape(port, result_file, names):
    with HTTP.open(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
        payload = response.read().decode("utf-8")
    result_file.write_text(payload, encoding="utf-8")
    totals = {}
    for family in text_string_to_metric_families(payload):
        for sample in family.samples:
            if sample.name in names:
                name = names[sample.name]
                totals[name] = totals.get(name, 0) + int(sample.value)
    return totals


def wait_for_cache_delta(port, outfile, metric, name, baseline):
    deadline = time.monotonic() + 45
    while True:
        after = scrape(port, outfile, metric)
        delta = after.get(name, 0) - baseline.get(name, 0)
        if delta > 0:
            return delta
        if time.monotonic() >= deadline:
            raise SystemExit(f"No positive LMCache {name} delta in {outfile}")
        time.sleep(1)


def probe_cache(args, turn):
    ids = turn["token_ids"]
    before = scrape(args.seed_metrics_port, args.results / "seed-before.prom", STORE_METRIC)
    seed = completion(args.request_port, args.results / "seed.json", args.model, ids,
                      cache_stats=True)
    seed_stats = seed["kv_transfer_params"]["cached_token_stats"]
    if seed_stats["num_vllm_cached_tokens"] != 0 or seed_stats["num_lmcache_cached_tokens"] != 0:
        raise SystemExit("Seed request must start cold on both GPU and LMCache")
    stores = wait_for_cache_delta(args.seed_metrics_port, args.results / "seed-store.prom",
                                  STORE_METRIC, "stores", before)

    before = scrape(args.reuse_metrics_port, args.results / "reuse-before.prom", LOAD_METRIC)
    if args.require_p2p:
        peer_before = scrape(args.reuse_metrics_port, args.results / "peer-before.prom",
                             PEER_LOAD_METRIC)
    reuse = completion(args.decode_port, args.results / "reuse.json", args.model, ids,
                       cache_stats=True)
    reuse_stats = reuse["kv_transfer_params"]["cached_token_stats"]
    if reuse_stats["num_vllm_cached_tokens"] != 0 or reuse_stats["num_lmcache_extra_cached_tokens"] < 512:
        raise SystemExit(f"Expected a cold GPU and at least 512 LMCache tokens on B: {reuse_stats}")
    if seed["choices"][0]["token_ids"] != reuse["choices"][0]["token_ids"]:
        raise SystemExit("Seed and reuse generated different token IDs")
    chunks = wait_for_cache_delta(args.reuse_metrics_port, args.results / "reuse-after.prom",
                                   LOAD_METRIC, "chunks", before)
    report = {
        "prompt_tokens": len(ids),
        "prompt_sha256": turn["prompt_sha256"],
        "seed_cached_token_stats": seed_stats,
        "reuse_cached_token_stats": reuse_stats,
        "completed_seed_stores": stores,
        "chunks_restored_to_reuse_gpu": chunks,
        "output_token_ids_match": True,
    }
    if args.require_p2p:
        # The P2P branch launches no other L2 adapters on the receiving server.
        report["chunks_loaded_from_peer"] = wait_for_cache_delta(
            args.reuse_metrics_port, args.results / "peer-after.prom",
            PEER_LOAD_METRIC, "peer chunks", peer_before,
        )
    return report


def read_nixl(args, filename):
    totals = scrape(args.decode_port, args.results / filename, NIXL_METRICS)
    if set(totals) != set(NIXL_METRICS.values()):
        raise SystemExit(f"Missing native decoder NIXL metrics in {filename}")
    return totals


def replay_pd(args, turns):
    before = read_nixl(args, "decode-before.prom")
    verified = []
    for turn in turns:
        number, ids = turn["turn"], turn["token_ids"]
        completion(args.request_port, args.results / f"turn-{number}.json", args.model, ids)
        verified.append({"turn": number, "prompt_tokens": len(ids), "prompt_sha256": turn["prompt_sha256"]})
        print(f"Turn {number} verified: {len(ids)} prompt tokens", flush=True)
        if number == 1:
            deadline = time.monotonic() + 30
            while True:
                cold = read_nixl(args, "decode-after-turn-1.prom")
                if cold["failures"] != before["failures"]:
                    raise SystemExit("NIXL reported a failed transfer on Turn 1")
                if cold["bytes"] > before["bytes"] and cold["transfers"] > before["transfers"]:
                    break
                if time.monotonic() >= deadline:
                    raise SystemExit("No positive decoder NIXL transfer delta on cold Turn 1")
                time.sleep(1)
    time.sleep(2)
    after = read_nixl(args, "decode-after.prom")
    if after["failures"] != before["failures"]:
        raise SystemExit("NIXL reported a failed transfer during replay")
    return {
        "turns": verified,
        "cold_turn_nixl_delta": {key: cold[key] - before[key] for key in before},
        "run_nixl_delta": {key: after[key] - before[key] for key in before},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("request_port", type=int)
    parser.add_argument("decode_port", type=int)
    parser.add_argument("model")
    parser.add_argument("revision")
    parser.add_argument("--seed-metrics-port", type=int)
    parser.add_argument("--reuse-metrics-port", type=int)
    parser.add_argument("--require-p2p", action="store_true")
    args = parser.parse_args()
    if (args.seed_metrics_port is None) != (args.reuse_metrics_port is None):
        parser.error("set both cache metrics ports for a cache probe")
    if args.require_p2p and args.seed_metrics_port is None:
        parser.error("--require-p2p needs the cache probe metrics ports")
    turns = load_turns(args.manifest, args.model, args.revision)
    evidence = (probe_cache(args, turns[0]) if args.seed_metrics_port is not None
                else replay_pd(args, turns))
    report = {
        "conversation_id": CONVERSATION,
        "layout": "chat",
        "model": args.model,
        "model_revision": args.revision,
        "manifest_sha256": MANIFEST_SHA,
        **evidence,
    }
    router_path = args.results / "router.json"
    if args.seed_metrics_port is None and router_path.is_file():
        router = json.loads(router_path.read_text())
        report["router"] = {key: router[key] for key in ("implementation", "version")}
    output = json.dumps(report, indent=2) + "\n"
    (args.results / "summary.json").write_text(output, encoding="utf-8")
    print(output, end="")


if __name__ == "__main__":
    main()
