#!/usr/bin/env python3
"""Freeze the MP QA case selection with native InProcess passage delimiters."""

import argparse
import gzip
import json
from hashlib import sha256
from pathlib import Path

from tokenizers import Tokenizer

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
MP_FIXTURE_SHA256 = "4f8512c2ea8ff0d0060d62d476cf123e1fb407230f91f9b70041f0c05be8e795"
AUTHOR_COMMIT = "55ad02675939f783a38d579393527d218a7fd581"
SOURCES = {
    "2wikimqa": (
        "wikimqa_s.json",
        "1973abd15e28a185f98b785282d431f937e13bab92e243458f2250114258bbfe",
    ),
    "musique": (
        "musique_s.json",
        "d679da1dad32b7f3645de9db0d7a1aaa7e679eb76ed48c02c4688137e5ce6674",
    ),
}
CASE_METADATA = ("id", "dataset", "source_index", "question", "answers", "warmup")
MAX_CONTEXT = 4096
MAX_OUTPUT_TOKENS = 64
SEPARATOR = " # # "


def checked_bytes(path, digest):
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"{path} differs from the pinned input")
    return data


def encode(tokenizer, text):
    return tokenizer.encode(text, add_special_tokens=False).ids


def assemble(case_id, phase, parts, separator):
    if any(not part for part in parts):
        raise ValueError(f"{case_id} {phase} has an empty Blend segment")
    token_ids = []
    starts = []
    for part in parts:
        starts.append(len(token_ids))
        token_ids.extend(part)
        token_ids.extend(separator)
    del token_ids[-len(separator):]

    observed = [
        index
        for index in range(len(token_ids) - len(separator) + 1)
        if token_ids[index:index + len(separator)] == separator
    ]
    boundaries = [start - len(separator) for start in starts[1:]]
    if observed != boundaries:
        raise ValueError(f"{case_id} {phase} has an unexpected Blend delimiter")
    if len(token_ids) + MAX_OUTPUT_TOKENS > MAX_CONTEXT:
        raise ValueError(f"{case_id} {phase} exceeds the context budget ({len(token_ids)} tokens)")
    encoded = json.dumps(token_ids, separators=(",", ":")).encode()
    return {"token_ids": token_ids, "prompt_sha256": sha256(encoded).hexdigest()}, starts


def prepare_case(tokenizer, separator, original, source):
    case = {field: original[field] for field in CASE_METADATA}
    question = case["question"]
    answers = source["answers"]
    if case["dataset"] == "2wikimqa":
        answers = [answer for aliases in answers for answer in aliases]
    if source["question"] != question or answers != case["answers"]:
        raise ValueError(f"{case['id']} question or answers differ from the pinned source")

    passages = [
        "\n".join(filter(None, (row["title"], row["text"])))
        for row in source["ctxs"][:6]
    ]
    if len(passages) != 6 or any(not passage for passage in passages):
        raise ValueError(f"{case['id']} needs six nonempty passages")
    header = (
        "<|im_start|>system\nAnswer the question using the supplied passages. "
        "Give only the answer, in at most five words.<|im_end|>\n"
        "<|im_start|>user\nPassages:\n"
    )
    suffix = f"Question: {question}<|im_end|>\n<|im_start|>assistant\n"
    # Keep the measured question suffix cold even though the two prompts
    # share all passage segments. InProcess stops lookup at the first miss.
    seed_suffix = "\n\nRead the passages in this order. " + suffix
    target_suffix = "\n\n" + suffix
    header_ids = encode(tokenizer, header)
    documents = [encode(tokenizer, passage) for passage in passages]
    seed_order = original["seed_document_order"]
    target_order = original["target_document_order"]
    if seed_order != [2, 3, 4, 5, 6, 1] or target_order != [1, 2, 3, 4, 5, 6]:
        raise ValueError(f"{case['id']} has unexpected passage ordering")
    case.update(seed_document_order=seed_order, target_document_order=target_order)
    starts = {}
    for phase, order, ending in (
        ("seed", seed_order, seed_suffix),
        ("target", target_order, target_suffix),
    ):
        part_ids = [header_ids, *(documents[rank - 1] for rank in order), encode(tokenizer, ending)]
        # Preserve all six ranked source passages in both token streams.
        case[phase], offsets = assemble(case["id"], phase, part_ids, separator)
        starts[phase] = dict(zip(order, offsets[1:-1], strict=True))
        if phase == "seed":
            case["expected_stored_tokens"] = sum(map(len, part_ids))
        else:
            case["expected_hit_tokens"] = offsets[-1] - len(separator)
    if not all(starts["seed"][rank] != starts["target"][rank] for rank in target_order):
        raise ValueError(f"{case['id']} contains a passage that did not move")
    case["expected_restored_tokens"] = len(header_ids) + sum(map(len, documents))
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--mp-fixture", type=Path, required=True)
    parser.add_argument("--wikimqa", type=Path, required=True)
    parser.add_argument("--musique", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    tokenizer = Tokenizer.from_str(checked_bytes(args.tokenizer, TOKENIZER_SHA256).decode())
    separator = tokenizer.encode(SEPARATOR).ids[1:]
    if not separator:
        raise ValueError("The pinned tokenizer produced an empty Blend delimiter")
    original = json.loads(gzip.decompress(checked_bytes(args.mp_fixture, MP_FIXTURE_SHA256)))
    inputs = {"2wikimqa": args.wikimqa, "musique": args.musique}
    rows = {
        name: json.loads(checked_bytes(inputs[name], source[1]))
        for name, source in SOURCES.items()
    }
    fixture = {
        "schema_version": 1,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "max_context": MAX_CONTEXT,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "source_fixture_sha256": MP_FIXTURE_SHA256,
        "separator_ids": separator,
        "sources": {
            name: {
                "url": f"https://github.com/YaoJiayi/CacheBlend/blob/{AUTHOR_COMMIT}/inputs/{filename}",
                "sha256": digest,
            }
            for name, (filename, digest) in SOURCES.items()
        },
        "cases": [
            prepare_case(
                tokenizer, separator, case, rows[case["dataset"]][case["source_index"] - 1]
            )
            for case in original["cases"]
        ],
    }
    encoded = json.dumps(fixture, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    with args.output.open("wb") as output:
        with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as stream:
            stream.write(encoded)
    print(f"Wrote {len(fixture['cases'])} cases to {args.output}")


if __name__ == "__main__":
    main()
