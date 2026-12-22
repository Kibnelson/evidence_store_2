#!/usr/bin/env python3
"""Verify and replay the frozen MT-RAG cohort used for upstream PD comparisons."""

import gzip
import hashlib
import json
import re
from urllib.request import Request

from prometheus_client.parser import text_string_to_metric_families


PILOT_SHA256 = "7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f"
COHORT_SHA256 = "1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d"
PILOT_ID = "1534a095279f2cb888fb0bea17bd70da"
PILOT_LENGTHS = (702, 669, 723, 765, 851)
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
OUTPUT_TOKENS = 8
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

    raw = cohort_path.read_bytes()
    cohort_digest = hashlib.sha256(raw).hexdigest()
    if cohort_digest != COHORT_SHA256:
        raise ValueError("Unexpected frozen CLAPNQ cohort SHA-256")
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
    return conversations, cohort_digest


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


def metrics_delta(before, after):
    delta = {key: after[key] - before[key] for key in before}
    if any(value < 0 for value in delta.values()):
        raise ValueError("Decoder NIXL counters reset during replay")
    if delta["failures"]:
        raise ValueError("NIXL reported a failed transfer during the replay")
    return delta


def replay_turn(
    http, port, output, turn, *, timeout=180, max_tokens=OUTPUT_TOKENS, ignore_eos=True
):
    ids = turn["token_ids"]
    payload = dict(model=MODEL, prompt=ids, add_special_tokens=False, return_token_ids=True,
                   stream=False, temperature=0, max_tokens=max_tokens, ignore_eos=ignore_eos)
    request = Request(f"http://127.0.0.1:{port}/v1/completions",
                      json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with http.open(request, timeout=timeout) as response:
        body = response.read()
    output.write_bytes(body)
    completion = json.loads(body)
    choice = completion["choices"][0]
    if choice["prompt_token_ids"] != ids or completion["usage"]["prompt_tokens"] != len(ids):
        raise ValueError(f"{output} returned different prompt tokens")
    decoded = len(choice["token_ids"])
    if not 0 < decoded <= max_tokens or (ignore_eos and decoded != max_tokens):
        raise ValueError(f"{output} returned an unexpected number of decode tokens")
    if decoded != completion["usage"]["completion_tokens"]:
        raise ValueError(f"{output} decode token count differs from usage")
    return {"turn": turn["turn"], "prompt_tokens": len(ids), "prompt_sha256": turn["prompt_sha256"]}


def write_report(path, report):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(report, indent=2) + "\n")
    temporary.replace(path)
