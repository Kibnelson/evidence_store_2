#!/usr/bin/env python3
"""Freeze ten native MT-RAG conversations for the decoder-affinity replay."""

import argparse
from collections import defaultdict
from fractions import Fraction
import gzip
from hashlib import sha256
from itertools import takewhile
import json
from pathlib import Path

from upstream_pd_mp_blend_trace_prepare import (
    CHUNK_SIZE,
    MODEL,
    MODEL_REVISION,
    MTRAG_OUTPUT_TOKENS,
    RAG_SHA256,
    REFERENCE_SHA256,
    SOURCE_COMMIT,
    SOURCE_FOLDER,
    SOURCE_URL,
    TOKENIZER_CONFIG_SHA256,
    TOKENIZER_SHA256,
    token_sha256,
    verify,
)


MAX_CONTEXT_TOKENS = 4096
MAX_CONTROL_SHIFTED_CHUNKS = 2
HIGH_ROUNDS = ((510, 518), (408, 414), (131, 136), (549, 557), (85, 92))
SYSTEM_PREFIX = "Answer each question using the supplied evidence.\n\nEvidence:\n"
MODES = ("any_prior", "preceding_turn", "same_decoder_round_robin", "first_turn")


def source_records(root, filename, expected):
    contents = verify((root / SOURCE_FOLDER / filename).read_bytes(), expected, filename)
    rows = [json.loads(line) for line in contents.splitlines()]
    if len(rows) != 842 or len({row["task_id"] for row in rows}) != len(rows):
        raise ValueError(f"Unexpected records in {filename}")
    return rows


def render_turn(number, row, reference, tokenizer, template):
    turn = int(row["turn"])
    task = row["task_id"]
    conversation = row["conversation_id"]
    history = reference["input"]
    speakers = ["agent" if index % 2 else "user" for index in range(2 * turn - 1)]
    if (
        task != f"{conversation}<::>{turn}" or task != reference["task_id"]
        or row["Collection"] != reference["Collection"] or row["input"] != history
        or [message["speaker"] for message in history] != speakers or len(row["contexts"]) != 5
    ):
        raise ValueError(f"Invalid pinned MT-RAG task at row {number}")

    system = SYSTEM_PREFIX
    passages = []
    body_chars = []
    for rank, context in enumerate(row["contexts"], 1):
        passage_id, text = context["document_id"], context["text"]
        system += f"[Document {rank}]\n"
        start = len(system)
        system += text
        body_chars.append((start, len(system), passage_id))
        system += "\n[/Document]\n"
        passages.append({
            "rank": rank, "passage_id": passage_id, "text_sha256": sha256(text.encode("utf-8")).hexdigest(),
        })

    messages = [{"role": "system", "content": system}]
    messages.extend({
        "role": "assistant" if speaker == "agent" else "user", "content": message["text"],
    } for speaker, message in zip(speakers, history, strict=True))
    prompt = template.render(messages=messages, tools=None, add_generation_prompt=True)
    encoding = tokenizer.encode(prompt, add_special_tokens=False)
    system_start = prompt.index(SYSTEM_PREFIX)
    bodies = []
    for start, end, document in body_chars:
        rows = [
            index for index, (left, right) in enumerate(encoding.offsets)
            if system_start + start <= left < right <= system_start + end
        ]
        if rows:
            if rows != list(range(rows[0], rows[-1] + 1)):
                raise ValueError(f"Discontinuous document body tokens at row {number}")
            bodies.append((rows[0], rows[-1] + 1, document))

    return {
        "round": number, "turn": turn, "task_id": task, "passages": passages,
        "messages": messages, "prompt_text": prompt, "token_ids": encoding.ids,
        "prompt_sha256": token_sha256(encoding.ids),
    }, bodies


def score_shifts(turns_and_bodies):
    """Count disjoint exact shifted windows with an MP-aligned source."""
    sources = defaultdict(list)
    priors = []
    for turn, bodies in turns_and_bodies:
        tokens = tuple(turn["token_ids"])
        number = turn["turn"]
        prefix = max((
            sum(1 for _ in takewhile(lambda pair: pair[0] == pair[1], zip(previous, tokens)))
            for previous in priors
        ), default=0)
        counts = dict.fromkeys(MODES, 0)
        end_by_scope = dict.fromkeys(MODES, 0)
        for start, end, document in bodies:
            for offset in range(max(start, prefix), end - CHUNK_SIZE + 1):
                window = tokens[offset:offset + CHUNK_SIZE]
                for source_turn, source_offset in sources.get((document, window), ()):
                    if source_offset == offset:
                        continue
                    gap = number - source_turn
                    scopes = (True, gap == 1, gap % 3 == 0, source_turn == 1)
                    for scope, qualifies in zip(MODES, scopes, strict=True):
                        if qualifies and offset >= end_by_scope[scope]:
                            counts[scope] += 1
                            end_by_scope[scope] = offset + CHUNK_SIZE
        turn["shifted_chunks"] = counts
        priors.append(tokens)

        for start, end, document in bodies:
            aligned_start = (start + CHUNK_SIZE - 1) // CHUNK_SIZE * CHUNK_SIZE
            # The source must have a complete chunk before the final prompt token.
            aligned_end = min(end, len(tokens) - 1) - CHUNK_SIZE + 1
            for offset in range(aligned_start, aligned_end, CHUNK_SIZE):
                key = document, tokens[offset:offset + CHUNK_SIZE]
                sources[key].append((number, offset))


def collect(rag, references, tokenizer, template):
    grouped = {}
    for number, row in enumerate(rag, 1):
        turn = render_turn(number, row, references[row["task_id"]], tokenizer, template)
        conversation_id = row["conversation_id"]
        collection = row["Collection"]
        record = grouped.setdefault(conversation_id, {
            "conversation_id": conversation_id, "collection": collection, "turns_and_bodies": [],
        })
        if record["collection"] != collection:
            raise ValueError(f"Collection changes within {conversation_id}")
        record["turns_and_bodies"].append(turn)

    conversations = []
    if len(grouped) != 110:
        raise ValueError("Expected 110 pinned MT-RAG conversations")
    for record in grouped.values():
        paired_turns = record.pop("turns_and_bodies")
        turns = [turn for turn, _ in paired_turns]
        if [turn["turn"] for turn in turns] != list(range(1, len(turns) + 1)):
            raise ValueError(f"Missing or unordered turns in {record['conversation_id']}")
        # Keep every archived turn and reserve the full generation allowance.
        lengths = [len(turn["token_ids"]) for turn in turns]
        if max(lengths) + MTRAG_OUTPUT_TOKENS > MAX_CONTEXT_TOKENS:
            continue
        score_shifts(paired_turns)
        conversations.append({
            **record,
            "domain": record["collection"].split("-")[2].removeprefix("ibm"),
            "rounds": [turns[0]["round"], turns[-1]["round"]],
            "total_prompt_tokens": sum(lengths), "max_prompt_tokens": max(lengths),
            "shifted_chunks": {scope: sum(turn["shifted_chunks"][scope] for turn in turns) for scope in MODES},
            "turns": turns,
        })
    return conversations


def select(conversations):
    by_span = {tuple(item["rounds"]): item for item in conversations}
    high = [by_span[span] for span in HIGH_ROUNDS]
    if any(
        [turn["round"] for turn in item["turns"]] != list(range(start, end + 1))
        or item["shifted_chunks"]["any_prior"] <= MAX_CONTROL_SHIFTED_CHUNKS
        for (start, end), item in zip(HIGH_ROUNDS, high, strict=True)
    ):
        raise ValueError("A selected native conversation changed or is no longer high-shift")

    used = {item["conversation_id"] for item in high}
    controls = []
    for pair_id, anchor in enumerate(high, 1):
        anchor_tokens = anchor["total_prompt_tokens"]
        anchor_turns = len(anchor["turns"])
        eligible = [item for item in conversations if (
            item["conversation_id"] not in used and item["collection"] == anchor["collection"]
            and item["shifted_chunks"]["any_prior"] <= MAX_CONTROL_SHIFTED_CHUNKS
        )]
        if not eligible:
            raise ValueError(f"No low-shift control for {anchor['conversation_id']}")

        def match_key(control):
            tokens = control["total_prompt_tokens"]
            turns = len(control["turns"])
            return (
                abs(anchor_turns - turns), abs(anchor_tokens - tokens),
                abs(Fraction(anchor_tokens, anchor_turns) - Fraction(tokens, turns)),
                control["conversation_id"],
            )

        low = min(eligible, key=match_key)
        used.add(low["conversation_id"])
        anchor.update(pair_id=pair_id, cohort="high_shift")
        low.update(pair_id=pair_id, cohort="low_shift")
        controls.append(low)
    return high + controls


def freeze(source, tokenizer_path, tokenizer_config):
    from jinja2 import Environment
    from tokenizers import Tokenizer, __version__

    tokenizer_bytes = verify(tokenizer_path.read_bytes(), TOKENIZER_SHA256, tokenizer_path)
    config_bytes = verify(tokenizer_config.read_bytes(), TOKENIZER_CONFIG_SHA256, tokenizer_config)
    tokenizer = Tokenizer.from_str(tokenizer_bytes.decode("utf-8"))
    template = Environment().from_string(json.loads(config_bytes)["chat_template"])
    rag = source_records(source, "RAG.jsonl", RAG_SHA256)
    references = {row["task_id"]: row for row in source_records(source, "reference.jsonl", REFERENCE_SHA256)}
    return {
        "schema_version": 1, "dataset": "mtrag", "layout": "document-first-native-chat",
        "model": MODEL, "model_revision": MODEL_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA256, "tokenizer_config_sha256": TOKENIZER_CONFIG_SHA256,
        "tokenizers_version": __version__,
        "max_context_tokens": MAX_CONTEXT_TOKENS, "max_output_tokens": MTRAG_OUTPUT_TOKENS,
        "source": {
            "commit": SOURCE_COMMIT, "url": SOURCE_URL, "RAG.jsonl": RAG_SHA256,
            "reference.jsonl": REFERENCE_SHA256, "round_numbering": "one-based JSONL row",
        },
        "selection": {
            "high_rounds": HIGH_ROUNDS, "max_control_shifted_chunks": MAX_CONTROL_SHIFTED_CHUNKS,
            "control_collection": "exact pinned MT-RAG collection",
            "control_tiebreak": ["turn-count difference", "total prompt token difference",
                                 "mean prompt token difference", "conversation ID"],
            "candidate_chunk_tokens": CHUNK_SIZE,
            "candidate_rules": (
                "Disjoint exact token windows within the same original document body, shifted beyond the "
                "longest earlier prompt prefix. Source windows start on a 256-token prompt boundary and end "
                "before that prompt's final token. Same-decoder counts assume sequential three-way round robin."
            ),
        },
        "conversations": select(collect(rag, references, tokenizer, template)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mt-rag", type=Path, required=True, help="Local pinned IBM MT-RAG checkout")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Pinned Qwen tokenizer.json")
    parser.add_argument("--tokenizer-config", type=Path, help="Pinned Qwen tokenizer_config.json beside tokenizer")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        cohort = freeze(args.mt_rag, args.tokenizer, args.tokenizer_config or args.tokenizer.with_name("tokenizer_config.json"))
        data = (json.dumps(cohort, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8")
        with args.output.open("xb") as output, gzip.GzipFile(filename="", fileobj=output, mode="wb", mtime=0) as stream:
            stream.write(data)
    except (KeyError, OSError, ValueError) as error:
        parser.exit(1, f"Could not freeze MT-RAG affinity cohort: {error}\n")
    print(f"Frozen {len(cohort['conversations'])} native conversations in {args.output}")


if __name__ == "__main__":
    main()
