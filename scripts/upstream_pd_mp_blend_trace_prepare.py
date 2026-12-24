#!/usr/bin/env python3
"""Freeze the five document-first MT-RAG requests from the tracing plan."""

import argparse
import gzip
from hashlib import sha256
from itertools import takewhile
import json
from pathlib import Path
from urllib.request import urlopen


MODEL = "Qwen/Qwen3-4B-Instruct-2507"
MODEL_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
TOKENIZER_SHA256 = "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4"
TOKENIZER_CONFIG_SHA256 = "a62ff0a2472a0fa1b8eaabcb57c59b58afa42a22831dc141400b6e0cf2b65ce3"
SOURCE_COMMIT = "e0970de1b1207c2a9506adf238e6e1a22037e38a"
SOURCE_FOLDER = "mtrag-human/generation_tasks"
SOURCE_URL = f"https://raw.githubusercontent.com/IBM/mt-rag-benchmark/{SOURCE_COMMIT}/{SOURCE_FOLDER}"
RAG_SHA256 = "5d5201da9fabd072fd8f6b8d051bfaafa7ef031e76722a4920c66e94cede1873"
REFERENCE_SHA256 = "b3dde4076f9f692a99513e424a0a39f57591dbe45600a4c1017aaa7a7edcfaac"
CONVERSATION = "1534a095279f2cb888fb0bea17bd70da"
COLLECTION = "mt-rag-clapnq-elser-512-100-20240503"
ROUNDS = (238, 239, 240, 241, 242)
PASSAGE_ORDERS = ("ABCDE", "CBDAE", "DAFGC", "CBDAG", "ACBDH")
MTRAG_OUTPUT_TOKENS = 128
BLOCK_SIZE = 16
CHUNK_SIZE = 256
SYNTHETIC_RANGES = {
    "A": (1000, 1256), "B": (2000, 2256), "U": (3000, 3256),
    "X": (4000, 4008), "V": (5000, 5248),
}


def token_sha256(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode("ascii")).hexdigest()


def verify(raw, expected, label):
    actual = sha256(raw).hexdigest()
    if actual != expected:
        raise ValueError(f"{label}: expected SHA-256 {expected}, got {actual}")
    return raw


def source_rows(path, filename, expected):
    if path is None:
        with urlopen(f"{SOURCE_URL}/{filename}", timeout=45) as response:
            raw = response.read()
    else:
        raw = (path / SOURCE_FOLDER / filename).read_bytes()
    rows = verify(raw, expected, filename).splitlines()
    if len(rows) != 842:
        raise ValueError(f"Unexpected record count in {filename}")
    return [json.loads(rows[number - 1]) for number in ROUNDS]


def rendered_turn(number, turn, row, reference, aliases, tokenizer, template):
    task = f"{CONVERSATION}<::>{turn}"
    history = reference["input"]
    if (
        row["task_id"] != task or reference["task_id"] != task
        or row["conversation_id"] != CONVERSATION or row["Collection"] != COLLECTION
        or int(row["turn"]) != turn or len(row["contexts"]) != 5
        or len(history) != 2 * turn - 1 or row["input"] != history
    ):
        raise ValueError(f"IBM round {number} differs from the tracing-plan conversation")

    passages, evidence, order = [], [], []
    for rank, context in enumerate(row["contexts"], 1):
        passage_id, text = context["document_id"], context["text"]
        text_digest = sha256(text.encode("utf-8")).hexdigest()
        letter, known_digest = aliases.setdefault(
            passage_id, (chr(ord("A") + len(aliases)), text_digest)
        )
        if text_digest != known_digest:
            raise ValueError(f"Passage {passage_id} changes content between rounds")
        order.append(letter)
        passages.append({"rank": rank, "passage_id": passage_id, "letter": letter, "text_sha256": text_digest})
        evidence.append(f"[Document {rank}]\n{text}\n[/Document]\n")
    order = "".join(order)
    if order != PASSAGE_ORDERS[turn - 1]:
        raise ValueError(f"Round {number}: unexpected document order {order}")

    messages = [{"role": "system", "content": "Answer each question using the supplied evidence.\n\nEvidence:\n"
                                              + "".join(evidence)}]
    for index, message in enumerate(history):
        expected = "agent" if index % 2 else "user"
        if message["speaker"] != expected:
            raise ValueError(f"Unexpected speaker at round {number}: {message['speaker']}")
        messages.append({"role": "assistant" if expected == "agent" else "user", "content": message["text"]})

    prompt = template.render(messages=messages, tools=None, add_generation_prompt=True)
    ids = tokenizer.encode(prompt, add_special_tokens=False).ids
    return {"round": number, "turn": turn, "task_id": task, "passage_order": order, "passages": passages,
            "messages": messages, "prompt_text": prompt, "token_ids": ids, "prompt_sha256": token_sha256(ids)}


def freeze(source, tokenizer_path, tokenizer_config):
    from jinja2 import Environment
    from tokenizers import Tokenizer, __version__

    tokenizer_bytes = verify(tokenizer_path.read_bytes(), TOKENIZER_SHA256, tokenizer_path)
    config_bytes = verify(tokenizer_config.read_bytes(), TOKENIZER_CONFIG_SHA256, tokenizer_config)
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    template = Environment().from_string(json.loads(config_bytes)["chat_template"])
    special_ids = {token for token, added in tokenizer.get_added_tokens_decoder().items() if added.special}
    for start, end in SYNTHETIC_RANGES.values():
        if any(tokenizer.id_to_token(token) is None or token in special_ids for token in range(start, end)):
            raise ValueError(f"Synthetic token interval [{start}, {end}) includes invalid or special IDs")

    rag = source_rows(source, "RAG.jsonl", RAG_SHA256)
    reference = source_rows(source, "reference.jsonl", REFERENCE_SHA256)
    aliases = {}
    turns = [rendered_turn(number, turn, row, ref, aliases, tokenizer, template)
             for turn, (number, row, ref) in enumerate(zip(ROUNDS, rag, reference, strict=True), 1)]
    seen = set()
    earlier_orders = []
    for turn in turns:
        order = turn["passage_order"]
        turn["earlier_passage_slots"] = sum(letter in seen for letter in order)
        turn["matching_passage_prefix_slots"] = max(
            (sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(previous, order)))
             for previous in earlier_orders), default=0,
        )
        seen.update(order)
        earlier_orders.append(order)

    repeats = sum(turn["earlier_passage_slots"] for turn in turns)
    prefix = sum(turn["matching_passage_prefix_slots"] for turn in turns)
    if (repeats, prefix) != (17, 5):
        raise ValueError(f"Passage counts differ from the tracing plan: {repeats} repeats, {prefix} prefix")
    return {
        "schema_version": 1, "dataset": "mtrag", "model": MODEL, "model_revision": MODEL_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA256, "tokenizer_config_sha256": TOKENIZER_CONFIG_SHA256,
        "tokenizers_version": __version__, "conversation_id": CONVERSATION, "collection": COLLECTION,
        "source": {"commit": SOURCE_COMMIT, "url": SOURCE_URL, "RAG.jsonl": RAG_SHA256,
                   "reference.jsonl": REFERENCE_SHA256, "round_numbering": "one-based JSONL row"},
        "synthetic_token_ranges_verified": SYNTHETIC_RANGES,
        "passage_counts": {"follow_up_slots": 20, "repeated_slots": repeats,
                           "matching_prefix_slots": prefix, "repeated_outside_prefix_slots": repeats - prefix},
        "max_output_tokens": MTRAG_OUTPUT_TOKENS, "turns": turns,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mt-rag", type=Path, help="read a local pinned IBM checkout instead of downloading")
    parser.add_argument("--tokenizer", type=Path, required=True, help="pinned Qwen tokenizer.json")
    parser.add_argument("--tokenizer-config", type=Path, help="pinned Qwen tokenizer_config.json beside tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        fixture = freeze(args.mt_rag, args.tokenizer, args.tokenizer_config or args.tokenizer.with_name("tokenizer_config.json"))
        data = (json.dumps(fixture, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with args.output.open("xb") as file, gzip.GzipFile(filename="", fileobj=file, mode="wb", mtime=0) as stream:
            stream.write(data)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Could not freeze tracing workload: {error}\n")
    print(f"Frozen {args.output} with {len(fixture['turns'])} turns and prompt lengths "
          f"{[len(turn['token_ids']) for turn in fixture['turns']]}")


if __name__ == "__main__":
    main()
