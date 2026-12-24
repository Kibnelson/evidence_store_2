"""Freeze a GenerativeAgents all-gather trace using the upstream gate geometry."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

SOURCE = (
    "https://raw.githubusercontent.com/joonspk-research/generative_agents/"
    "fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/"
    "environment/frontend_server/static_dirs/assets/the_ville/agent_history_init_n25.csv"
)
SOURCE_SHA256 = "8ece7515e24c18a7ada70f767791735beebb3e1ac03d3210057e2fa6e802cba9"
SHARED_HISTORIES = ("Isabella Rodriguez", "Maria Lopez", "Klaus Mueller", "Latoya Williams")
PRIVATE_HISTORIES = ("Rajiv Patel", "Francisco Lopez", "Hailey Johnson", "Arthur Burton", "Ryan Park")
QUESTION = "What should the agent do next today?"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("history_csv", type=Path)
    parser.add_argument("tokenizer_json", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()

    from tokenizers import Tokenizer

    project = Path(__file__).resolve().parents[1]
    recipe = project / "third_party/checkouts/knlp/tools/reproduce/tokendance"
    sys.path.insert(0, str(recipe / "harness"))
    import generate_all_gather_trace as upstream

    profile = json.loads((recipe / "profile.json").read_text())
    if digest(args.history_csv.read_bytes()) != SOURCE_SHA256:
        raise SystemExit("The GenerativeAgents CSV differs from the pinned source.")
    tokenizer_sha = profile["model_files"]["tokenizer.json"]
    if digest(args.tokenizer_json.read_bytes()) != tokenizer_sha:
        raise SystemExit("The tokenizer differs from the pinned Qwen model.")

    tokenizer = Tokenizer.from_file(str(args.tokenizer_json))
    with args.history_csv.open(encoding="utf-8", newline="") as stream:
        histories = {
            row["Name"]: "\n".join(part.strip() for part in row["Whisper"].split(";") if part.strip())
            for row in csv.DictReader(stream)
        }

    selected = SHARED_HISTORIES + PRIVATE_HISTORIES
    content = {name: tokenizer.encode(histories[name], add_special_tokens=False).ids for name in selected}
    question = tokenizer.encode(QUESTION, add_special_tokens=False).ids
    config = upstream.TraceConfig(
        case="same_order_different_offsets", agents=5, shared_fraction=0.8,
        alignment="unaligned", block_size=32, qps=2, mode="prefill_focus",
    )
    records, manifest = upstream.generate_trace(config)
    shared = {
        segment["segment_id"]: content[name][:segment["length"]]
        for segment, name in zip(
            (segment for segment in records[0]["segments"] if segment["shareable"]),
            SHARED_HISTORIES,
            strict=True,
        )
    }

    for record, name in zip(records, PRIVATE_HISTORIES, strict=True):
        private_offset = 0
        for segment in record["segments"]:
            length = segment["length"]
            if segment["kind"] == "private_history":
                ids = content[name][private_offset:private_offset + length]
                private_offset += length
            elif segment["shareable"]:
                ids = shared[segment["segment_id"]]
            else:
                ids = question
            if len(ids) != length:
                raise SystemExit(f"Insufficient tokens for segment {segment['segment_id']}")
            record["prompt_token_ids"][segment["token_start"]:segment["token_end"]] = ids
            segment["content_sha256"] = upstream._content_sha256(ids)
        record["task_query"]["label"] = QUESTION

    oracle = upstream.compute_structural_overlap(records, config.block_size)
    if oracle != manifest["oracle"]:
        raise SystemExit("The dataset trace changes the upstream structural overlap oracle.")
    trace = upstream._serialize_jsonl(records).encode("utf-8")
    manifest["generator"] = "scripts/tokendance_generative_agents.py"
    manifest["trace_sha256"] = digest(trace)
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")

    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "trace.jsonl").write_bytes(trace)
    (args.output / "manifest.json").write_bytes(manifest_bytes)
    provenance = {
        "workload": "Smallville public starting memories in a controlled all-gather round",
        "source": SOURCE,
        "source_sha256": SOURCE_SHA256,
        "source_license": "Apache-2.0",
        "source_license_url": "https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/LICENSE",
        "source_paper": "https://arxiv.org/abs/2304.03442",
        "tokenizer_model": "Qwen/Qwen2.5-0.5B-Instruct",
        "tokenizer_revision": profile["model_revision"],
        "tokenizer_sha256": tokenizer_sha,
        "shared_histories_in_order": SHARED_HISTORIES,
        "private_histories_in_request_order": PRIVATE_HISTORIES,
        "task_query": QUESTION,
        "upstream_trace_sha256": profile["trace_sha256"],
        "trace_sha256": digest(trace),
        "manifest_sha256": digest(manifest_bytes),
    }
    (args.output / "provenance.json").write_text(
        json.dumps(provenance, indent=2) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
