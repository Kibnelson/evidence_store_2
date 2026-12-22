#!/usr/bin/env python3
"""Freeze the three MP MT-RAG threads with native InProcess passage segments."""

import argparse
import gzip
import json
import re
from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer

from colocated_blend_qa_prepare import (
    MAX_CONTEXT,
    MODEL,
    MODEL_REVISION,
    SEPARATOR,
    TOKENIZER_SHA256,
    assemble,
    checked_bytes,
    encode,
)


MP_FIXTURE_SHA256 = "bdc01facc2aebdf026fff58dc483977e357178ff9b0a28c2a5b65e49de4e5e62"
MAX_OUTPUT_TOKENS = 128
THREADS = (
    ("cloud-dialog-nodes", "f5a8ca2f2bc12180940167fb920bb018", 9),
    ("west-nile-reporting", "e52ab8d5f61ccdfc3712a2608d8c2aba", 10),
    ("mars-sample-collection", "72ba19c38518da1fc894fc638a2802f7", 9),
)
INSTRUCTION = "Answer each question using the supplied evidence."
EVIDENCE_HEADER = "\n\nEvidence:\n"
DOCUMENT = re.compile(r"\[Document (\d+)\]\n(.*?)\n\[/Document\]", re.S)


def prompt_parts(tokenizer, row):
    ids = row["token_ids"]
    serialized = json.dumps(ids, separators=(",", ":")).encode()
    decoded = tokenizer.decode(ids, skip_special_tokens=False)
    if (
        sha256(serialized).hexdigest() != row["prompt_sha256"]
        or encode(tokenizer, decoded) != ids
    ):
        raise ValueError(f"Turn {row['turn']} differs from the pinned source prompt")

    header, delimiter, evidence = decoded.partition(EVIDENCE_HEADER)
    if not delimiter or not header.startswith(INSTRUCTION):
        raise ValueError(f"Unexpected evidence header at turn {row['turn']}")
    history = header.removeprefix(INSTRUCTION)
    docs = list(DOCUMENT.finditer(evidence))
    if [m.group(1) for m in docs] != list("12345"):
        raise ValueError(f"Expected five ranked passages at turn {row['turn']}")
    actual = [sha256(m.group(2).encode()).hexdigest() for m in docs]
    expected = [passage["text_sha256"] for passage in row["passages"]]
    if actual != expected or len(set(actual)) != len(actual):
        raise ValueError(f"Passage text differs from the source at turn {row['turn']}")

    # Separate rank labels from bodies so a passage keeps the same cache key as
    # its rank changes. Retain the archived history after the evidence so a
    # changing conversation prefix does not hide reuse at the start of that list.
    parts = [INSTRUCTION + delimiter]
    end = 0
    for document in docs:
        parts.extend((evidence[end:document.start(2)], document.group(2)))
        end = document.end(2)
    current_question = evidence[docs[-1].end():]
    if not current_question.startswith("\nQuestion: ") or not current_question.endswith("\nAnswer:"):
        raise ValueError(f"Unexpected question suffix at turn {row['turn']}")
    parts.append(evidence[end:docs[-1].end()] + history + current_question)
    return [encode(tokenizer, part) for part in parts], actual


def prepare_thread(tokenizer, original, spec, separator):
    slug, identity, turns = spec
    if original["conversation_id"] != identity or [row["turn"] for row in original["turns"]] != list(
        range(1, turns + 1)
    ):
        raise ValueError(f"Expected {turns} turns for {slug} ({identity})")

    thread = {"id": slug, "conversation_id": identity, "label": original["label"], "turns": []}
    previous_offsets = {}
    for row in original["turns"]:
        turn = row["turn"]
        parts, passages = prompt_parts(tokenizer, row)
        prompt, starts = assemble(slug, f"turn {turn}", parts, separator)
        if len(prompt["token_ids"]) + MAX_OUTPUT_TOKENS > MAX_CONTEXT:
            raise ValueError(f"{slug} turn {turn} exceeds the context budget")
        offsets = dict(zip(passages, starts[2:-1:2], strict=True))
        candidates = [passage for passage in passages if passage in previous_offsets]
        leading = []
        for passage in passages:
            if passage not in previous_offsets:
                break
            leading.append(passage)
        shifted = sum(any(pos != offsets[passage] for pos in previous_offsets[passage]) for passage in leading)
        thread["turns"].append(
            {
                "turn": turn,
                **prompt,
                "source_prompt_sha256": row["prompt_sha256"],
                "expected_stored_tokens": sum(map(len, parts)),
                "leading_scaffold_tokens": sum(map(len, parts[:2])),
                "candidate_passages": len(candidates),
                "leading_candidate_passages": len(leading),
                "shifted_leading_candidate_passages": shifted,
            }
        )
        for passage, offset in offsets.items():
            previous_offsets.setdefault(passage, set()).add(offset)
    return thread


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--mp-fixture", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_str(checked_bytes(args.tokenizer, TOKENIZER_SHA256).decode())
    separator = tokenizer.encode(SEPARATOR).ids[1:]
    if not separator:
        raise ValueError("The pinned tokenizer produced an empty Blend delimiter")
    original = json.loads(gzip.decompress(checked_bytes(args.mp_fixture, MP_FIXTURE_SHA256)))
    if (original["schema_version"], original["layout"], original["model"], original["model_revision"]) != (
        1, "chat", MODEL, MODEL_REVISION
    ):
        raise ValueError("Unexpected MP fixture schema, layout or model")
    fixture = {
        "schema_version": 1,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "max_context": MAX_CONTEXT,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "source_fixture_sha256": MP_FIXTURE_SHA256,
        "source_provenance": original["provenance"],
        "separator_ids": separator,
        "conversations": [
            prepare_thread(tokenizer, row, spec, separator)
            for row, spec in zip(original["conversations"], THREADS, strict=True)
        ],
    }
    encoded = json.dumps(fixture, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    with args.output.open("wb") as output:
        with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as stream:
            stream.write(encoded)
    print(f"Wrote {sum(len(thread['turns']) for thread in fixture['conversations'])} turns to {args.output}")


if __name__ == "__main__":
    main()
