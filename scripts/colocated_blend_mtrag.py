#!/usr/bin/env python3
"""Replay warm MT-RAG threads against one colocated cache replica."""

import argparse
import gzip
import json
import subprocess
from hashlib import sha256
from pathlib import Path

from colocated_blend_replay import RoutedRequestError, clear_cache, routed_turn
from upstream_pd_cohort import MODEL, MODEL_REVISION, check_conversation, write_report


FIXTURE_SHA256 = "ffe69c678310f75a3acadc8574dffa96b3653cfccd0149351426fb6ad73deae7"
SOURCE_FIXTURE_SHA256 = "bdc01facc2aebdf026fff58dc483977e357178ff9b0a28c2a5b65e49de4e5e62"
THREADS = (
    ("cloud-dialog-nodes", "f5a8ca2f2bc12180940167fb920bb018", 9),
    ("west-nile-reporting", "e52ab8d5f61ccdfc3712a2608d8c2aba", 10),
    ("mars-sample-collection", "72ba19c38518da1fc894fc638a2802f7", 9),
)


def load_fixture(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != FIXTURE_SHA256:
        raise ValueError(f"Unexpected colocated MT-RAG fixture SHA-256 in {path}")
    fixture = json.loads(gzip.decompress(raw))
    expected = {
        "schema_version": 1,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "max_context": 4096,
        "max_output_tokens": 128,
        "source_fixture_sha256": SOURCE_FIXTURE_SHA256,
    }
    if any(fixture[key] != value for key, value in expected.items()):
        raise ValueError(f"Unexpected colocated MT-RAG settings in {path}")
    conversations = fixture["conversations"]
    identities = tuple(
        (row["id"], row["conversation_id"], len(row["turns"])) for row in conversations
    )
    if identities != THREADS:
        raise ValueError(f"Expected the same three complete MT-RAG threads in {path}")
    for row in conversations:
        check_conversation(row, fixture["max_context"] - fixture["max_output_tokens"])
    return fixture


def replay_conversation(args, conversation, max_tokens):
    label = f"mtrag/{conversation['id']}"
    directory = args.results / label
    directory.mkdir(parents=True)
    clear_cache(args.cache_socket, directory / "clear-cache.json")
    blend = args.mode == "blend"
    receipts = []

    for turn in conversation["turns"]:
        number = turn["turn"]
        warmup = number == 1
        if warmup:
            stored = turn["expected_stored_tokens"] if blend else len(turn["token_ids"])
            proof = {"cold": True, "min_stored": stored}
        else:
            # An earlier missing segment can limit native reuse for a later turn.
            # The Blend arm records both misses and recomputation.
            proof = {"blend": None if blend else False}
        receipt = routed_turn(
            args, args.results, f"{label}/turn-{number:02d}", turn,
            proof=proof, max_tokens=max_tokens, ignore_eos=False,
        )
        receipt.update(
            warmup=warmup,
            source_prompt_sha256=turn["source_prompt_sha256"],
            leading_candidate_passages=turn["leading_candidate_passages"],
            leading_scaffold_tokens=turn["leading_scaffold_tokens"],
        )
        receipts.append(receipt)
        phase = " (warmup)" if warmup else ""
        print(
            f"{args.mode} {conversation['id']} turn {number}{phase}: "
            f"worker TTFT {receipt['worker_ttft_ms']:.2f} ms, "
            f"{receipt['lmcache_restored_tokens']} KV tokens restored, "
            f"{sum(receipt['blend_selected_indices'])} selected Blend indices",
            flush=True,
        )

    row = {key: conversation[key] for key in ("id", "conversation_id", "label")}
    row["turns"] = receipts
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
        settings = {key: fixture[key] for key in (
            "model", "model_revision", "max_context", "max_output_tokens",
            "source_fixture_sha256", "separator_ids",
        )}
        summary = {
            **settings, "mode": args.mode, "fixture_sha256": FIXTURE_SHA256,
            "conversations": [
                replay_conversation(args, row, fixture["max_output_tokens"])
                for row in fixture["conversations"]
            ],
        }
        write_report(args.results / "mtrag-summary.json", summary)
    except (KeyError, OSError, RoutedRequestError, subprocess.CalledProcessError, ValueError) as error:
        parser.exit(1, f"Colocated MT-RAG replay failed: {error}\n")


if __name__ == "__main__":
    main()
