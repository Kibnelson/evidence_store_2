#!/usr/bin/env python3
"""Freeze a paired 4K replay from the CacheBlend QA example inputs."""

import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
import json
from pathlib import Path
import re

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
AUTHOR_COMMIT = "55ad02675939f783a38d579393527d218a7fd581"
INPUTS = {
    "2wikimqa": (
        "wikimqa_s.json",
        "1973abd15e28a185f98b785282d431f937e13bab92e243458f2250114258bbfe",
    ),
    "musique": (
        "musique_s.json",
        "d679da1dad32b7f3645de9db0d7a1aaa7e679eb76ed48c02c4688137e5ce6674",
    ),
}
MAX_CONTEXT = 4096
MAX_OUTPUT_TOKENS = 64
CHUNK_TOKENS = 256
PASSAGES = 6
CASES_PER_DATASET = 11
MAX_PROMPT_TOKENS = MAX_CONTEXT - MAX_OUTPUT_TOKENS
TARGET_ORDER = (1, 2, 3, 4, 5, 6)
SEED_ORDER = (2, 3, 4, 5, 6, 1)


def checked_bytes(path, digest):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"{path} differs from the pinned source")
    return raw


def normalize(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def prompt(tokenizer, question, passages, order):
    evidence = "\n\n".join(passages[i - 1] for i in order)
    # Render the pinned Qwen chat template for a system and a user message.
    text = (
        "<|im_start|>system\nAnswer the question using the supplied passages. "
        "Give only the answer, in at most five words.<|im_end|>\n"
        f"<|im_start|>user\nPassages:\n{evidence}\n\nQuestion: {question}"
        "<|im_end|>\n<|im_start|>assistant\n"
    )
    ids = tokenizer.encode(text, add_special_tokens=False).ids
    digest = sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    return {"token_ids": ids, "prompt_sha256": digest}


def candidate_shifts(seed, target):
    """Find disjoint, exact source chunks that move outside the common prefix."""
    sources = defaultdict(list)
    for offset in range(0, len(seed) - CHUNK_TOKENS + 1, CHUNK_TOKENS):
        sources[tuple(seed[offset : offset + CHUNK_TOKENS])].append(offset)

    prefix_end = 0
    for source_token, target_token in zip(seed, target):
        if source_token != target_token:
            break
        prefix_end += 1

    matches = []
    target_offset = prefix_end
    while target_offset <= len(target) - CHUNK_TOKENS:
        key = tuple(target[target_offset : target_offset + CHUNK_TOKENS])
        source_offsets = sources.get(key, ())
        source_offset = next((i for i in source_offsets if i != target_offset), None)
        if source_offset is None:
            target_offset += 1
        else:
            matches.append([source_offset, target_offset])
            target_offset += CHUNK_TOKENS
    return matches


def prepare_dataset(tokenizer, dataset, path):
    filename, digest = INPUTS[dataset]
    rows = json.loads(checked_bytes(path, digest))
    source = {
        "url": (
            f"https://github.com/YaoJiayi/CacheBlend/blob/{AUTHOR_COMMIT}/inputs/{filename}"
        ),
        "sha256": digest,
        "rows": len(rows),
        "fits": 0,
        "reference_in_passages": 0,
        "eligible": 0,
    }
    cases = []
    for source_index, row in enumerate(rows, 1):
        question = row["question"]
        answers = row["answers"]
        if dataset == "2wikimqa":
            answers = [answer for aliases in answers for answer in aliases]
        passages = [
            "\n".join(filter(None, (context["title"], context["text"])))
            for context in row["ctxs"][:PASSAGES]
        ]
        seed = prompt(tokenizer, question, passages, SEED_ORDER)
        target = prompt(tokenizer, question, passages, TARGET_ORDER)
        if max(len(seed["token_ids"]), len(target["token_ids"])) > MAX_PROMPT_TOKENS:
            continue
        source["fits"] += 1

        evidence = [f" {normalize(passage)} " for passage in passages]
        answer_forms = [normalize(answer) for answer in answers]
        if not any(
            form and f" {form} " in text for form in answer_forms for text in evidence
        ):
            continue
        source["reference_in_passages"] += 1

        matches = candidate_shifts(seed["token_ids"], target["token_ids"])
        if len(matches) < 2:
            continue
        source["eligible"] += 1
        if len(cases) == CASES_PER_DATASET:
            continue
        cases.append(
            {
                "id": f"{dataset}-{source_index:03d}",
                "dataset": dataset,
                "source_index": source_index,
                "question": question,
                "answers": answers,
                "warmup": not cases,
                "seed_document_order": SEED_ORDER,
                "target_document_order": TARGET_ORDER,
                "seed": seed,
                "target": target,
                "candidate_shifts": matches,
            }
        )
    if len(cases) != CASES_PER_DATASET:
        raise ValueError(f"{dataset} has only {len(cases)} eligible cases")
    return source, cases


def main():
    from tokenizers import Tokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--tokenizer", type=Path, required=True, help="pinned Qwen tokenizer.json"
    )
    parser.add_argument("--wikimqa", type=Path, required=True, help="author wikimqa_s.json")
    parser.add_argument("--musique", type=Path, required=True, help="author musique_s.json")
    parser.add_argument("--output", type=Path, required=True, help="output gzip JSON")
    args = parser.parse_args()

    tokenizer = Tokenizer.from_str(checked_bytes(args.tokenizer, TOKENIZER_SHA256).decode())
    result = {
        "schema_version": 1,
        "model": MODEL,
        "model_revision": MODEL_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA256,
        "max_context": MAX_CONTEXT,
        "max_output_tokens": MAX_OUTPUT_TOKENS,
        "chunk_tokens": CHUNK_TOKENS,
        "sources": {},
        "cases": [],
    }
    for dataset, path in (("2wikimqa", args.wikimqa), ("musique", args.musique)):
        result["sources"][dataset], cases = prepare_dataset(tokenizer, dataset, path)
        result["cases"].extend(cases)
    encoded = (
        json.dumps(result, ensure_ascii=False, separators=(",", ":")).encode() + b"\n"
    )
    with args.output.open("wb") as output:
        with gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as stream:
            stream.write(encoded)
    print(f"Wrote {len(result['cases'])} cases to {args.output}")


if __name__ == "__main__":
    main()
