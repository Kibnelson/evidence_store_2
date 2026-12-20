#!/usr/bin/env python3
"""Verify the frozen MT-RAG smoke turn sequence or an ordered CLAPNQ cohort."""

import argparse
import gzip
import hashlib
import json
import re
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from prometheus_client.parser import text_string_to_metric_families


PILOT_SHA256 = "7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f"
PILOT_ID = "1534a095279f2cb888fb0bea17bd70da"
PILOT_LENGTHS = (702, 669, 723, 765, 851)
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
OUTPUT_TOKENS = 8
CHECKPOINTS = (5, 10, 15, 20)
METRIC_NAMES = {
    "vllm:nixl_bytes_transferred_sum": "bytes",
    "vllm:nixl_bytes_transferred_count": "transfers",
    "vllm:nixl_num_failed_transfers_total": "failures",
}


def check_conversation(conversation, max_prompt_tokens):
    identifier = conversation["conversation_id"]
    if not re.fullmatch(r"[0-9a-f]{32}", identifier):
        raise ValueError(f"Invalid conversation ID: {identifier!r}")
    turns = conversation["turns"]
    if not turns or [turn["turn"] for turn in turns] != list(range(1, len(turns) + 1)):
        raise ValueError(f"Missing or unordered turns for {identifier}")
    for turn in turns:
        tokens = turn["token_ids"]
        if not tokens or len(tokens) > max_prompt_tokens or any(
            type(token) is not int or token < 0 for token in tokens
        ):
            raise ValueError(f"Invalid token IDs or prompt length for {identifier} turn {turn['turn']}")
        digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode()).hexdigest()
        if digest != turn["prompt_sha256"]:
            raise ValueError(f"Prompt token hash mismatch for {identifier} turn {turn['turn']}")


def load_conversations(manifest_path, cohort_path, count, max_context):
    raw = manifest_path.read_bytes()
    manifest_digest = hashlib.sha256(raw).hexdigest()
    if manifest_digest != PILOT_SHA256:
        raise ValueError("Unexpected MT-RAG smoke manifest SHA-256")
    manifest = json.loads(raw)
    turns = manifest["layouts"]["chat"]
    if (manifest["conversation_id"], manifest["model"], manifest["model_revision"]) != (
        PILOT_ID, MODEL, MODEL_REVISION
    ) or tuple(len(turn["token_ids"]) for turn in turns) != PILOT_LENGTHS:
        raise ValueError("Unexpected smoke conversation, model revision, or turn lengths")

    pilot = {"conversation_id": PILOT_ID, "turns": turns}
    if count == 1 and cohort_path is None:
        check_conversation(pilot, max_context - OUTPUT_TOKENS)
        return [pilot], manifest_digest
    if cohort_path is None:
        raise ValueError("Provide the frozen CLAPNQ cohort for a multi-conversation run")

    raw = cohort_path.read_bytes()
    cohort = json.loads(gzip.decompress(raw))
    if (cohort["schema_version"], cohort["dataset"], cohort["domain"], cohort["layout"],
        cohort["model"], cohort["model_revision"]) != (
        1, "mtrag", "clapnq", "chat", MODEL, MODEL_REVISION
    ):
        raise ValueError("Unexpected CLAPNQ cohort schema, layout, or model revision")

    conversations = cohort["conversations"][:count]
    if len(conversations) != count or len({row["conversation_id"] for row in conversations}) != count:
        raise ValueError(f"Expected {count} distinct CLAPNQ conversations")
    for conversation in conversations:
        check_conversation(conversation, max_context - OUTPUT_TOKENS)
    first = conversations[0]
    if first["conversation_id"] != PILOT_ID or [turn["token_ids"] for turn in first["turns"]] != [
        turn["token_ids"] for turn in turns
    ]:
        raise ValueError("The cohort's first conversation differs from the smoke manifest")
    return conversations, hashlib.sha256(raw).hexdigest()


def fetch_metrics(http, port):
    with http.open(f"http://127.0.0.1:{port}/metrics", timeout=10) as response:
        return response.read().decode("utf-8")


def nixl_counters(payload, source):
    totals = {}
    for family in text_string_to_metric_families(payload):
        for sample in family.samples:
            if sample.name in METRIC_NAMES:
                name = METRIC_NAMES[sample.name]
                totals[name] = totals.get(name, 0) + int(sample.value)
    if totals.keys() != set(METRIC_NAMES.values()):
        raise ValueError(f"Missing native NIXL metrics in {source}")
    return totals


def decode_metrics(http, port, output):
    payload = fetch_metrics(http, port)
    output.write_text(payload)
    return nixl_counters(payload, output.name)


def metrics_delta(before, after):
    delta = {key: after[key] - before[key] for key in before}
    if any(value < 0 for value in delta.values()):
        raise ValueError("Decoder NIXL counters reset during replay")
    if delta["failures"]:
        raise ValueError("NIXL reported a failed transfer during the replay")
    return delta


def cold_turn_delta(http, port, output, before):
    deadline = time.monotonic() + 30
    while True:
        delta = metrics_delta(before, decode_metrics(http, port, output))
        if delta["bytes"] and delta["transfers"]:
            return delta
        if time.monotonic() >= deadline:
            raise ValueError("No positive decoder NIXL transfer delta on the cold first turn")
        time.sleep(1)


def replay_turn(http, port, output, turn, *, timeout=180, require_full_output=False):
    ids = turn["token_ids"]
    payload = dict(model=MODEL, prompt=ids, add_special_tokens=False, return_token_ids=True,
                   stream=False, temperature=0, max_tokens=OUTPUT_TOKENS, ignore_eos=True)
    request = Request(f"http://127.0.0.1:{port}/v1/completions",
                      json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with http.open(request, timeout=timeout) as response:
        body = response.read()
    output.write_bytes(body)
    completion = json.loads(body)
    choice = completion["choices"][0]
    if choice["prompt_token_ids"] != ids or completion["usage"]["prompt_tokens"] != len(ids):
        raise ValueError(f"{output} returned different prompt tokens")
    if not choice["token_ids"]:
        raise ValueError(f"{output} returned no decode tokens")
    if require_full_output and len(choice["token_ids"]) != OUTPUT_TOKENS:
        raise ValueError(f"{output} returned a different number of decode tokens")
    return {"turn": turn["turn"], "prompt_tokens": len(ids), "prompt_sha256": turn["prompt_sha256"]}


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)


def read_router_identity(results):
    path = results / "router.json"
    if not path.is_file():
        return None
    receipt = json.loads(path.read_text())
    return {key: receipt[key] for key in ("implementation", "version")}


def replay(args):
    conversations, input_digest = load_conversations(
        args.manifest, args.cohort, args.conversations, args.max_context
    )
    http = build_opener(ProxyHandler({}))
    results = args.results
    before = decode_metrics(http, args.decode_port, results / "decode-before.prom")
    verified = []
    report = {"layout": "chat", "model": MODEL, "model_revision": MODEL_REVISION}
    router = read_router_identity(results)
    if router is not None:
        report["router"] = router
    count = len(conversations)
    for index, conversation in enumerate(conversations, 1):
        identifier = conversation["conversation_id"]
        output = results if count == 1 else results / "conversations" / identifier
        output.mkdir(parents=True, exist_ok=True)
        turns = []
        for turn in conversation["turns"]:
            number = turn["turn"]
            receipt = replay_turn(http, args.proxy_port, output / f"turn-{number}.json", turn)
            turns.append(receipt)
            label = f"Conversation {index}/{count}, turn" if count > 1 else "Turn"
            print(f"{label} {number} verified: {receipt['prompt_tokens']} prompt tokens", flush=True)
            if index == 1 and number == 1:
                report["cold_turn_nixl_delta"] = cold_turn_delta(
                    http, args.decode_port, results / "decode-after-turn-1.prom", before
                )
        verified.append({"conversation_id": identifier, "turns": turns})
        if index in CHECKPOINTS or index == count:
            time.sleep(2)
            metrics_file = "decode-after.prom" if count == 1 else f"decode-after-{index:02d}.prom"
            report["run_nixl_delta"] = metrics_delta(
                before, decode_metrics(http, args.decode_port, results / metrics_file)
            )
            if count == 1:
                report.update(verified[0], manifest_sha256=input_digest)
            else:
                report.update(
                    cohort_sha256=input_digest,
                    max_model_len=args.max_context,
                    conversations_verified=index,
                    turns_verified=sum(len(row["turns"]) for row in verified),
                    conversations=verified,
                )
                write_report(results / f"checkpoint-{index:02d}.json", report)
                print(f"Checkpoint {index}: {report['turns_verified']} turns verified", flush=True)
    write_report(results / "summary.json", report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("results", type=Path)
    parser.add_argument("proxy_port", type=int)
    parser.add_argument("decode_port", type=int)
    parser.add_argument("--cohort", type=Path)
    parser.add_argument("--conversations", type=int, choices=(1, *CHECKPOINTS), default=1)
    parser.add_argument("--max-context", type=int, required=True)
    args = parser.parse_args()
    try:
        replay(args)
    except (OSError, ValueError, KeyError, IndexError, TypeError) as error:
        parser.exit(1, f"MT-RAG replay failed: {error}\n")


if __name__ == "__main__":
    main()
