"""Compare paired colocated MT-RAG replays using the saved native receipts."""

import argparse
import json
import re
from pathlib import Path
from statistics import mean
from urllib.parse import quote

from colocated_blend_qa_report import (
    MODES,
    SETTINGS,
    label,
    nonnegative_int,
    read_json,
    read_replay,
    table,
)


PAIRED_TURN_FIELDS = (
    "turn",
    "warmup",
    "prompt_sha256",
    "source_prompt_sha256",
    "leading_scaffold_tokens",
    "leading_candidate_passages",
)


def load_arm(campaign, mode):
    paths = sorted((campaign / mode).glob("results.*/colocated/mtrag-summary.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one completed {mode} MT-RAG arm in {campaign}")
    path = paths[0]
    summary = read_json(path)
    if summary["mode"] != mode or not summary["conversations"]:
        raise ValueError(f"Unexpected mode or missing conversations in {path}")
    settings = {key: summary[key] for key in SETTINGS}
    conversations, identities, responses = {}, set(), set()
    for thread in summary["conversations"]:
        identity = thread["id"]
        conversation_id = thread["conversation_id"]
        if (
            not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", identity)
            or identity in conversations
            or not re.fullmatch(r"[0-9a-f]{32}", conversation_id)
            or conversation_id in identities
            or not thread["label"].strip()
            or len(thread["turns"]) < 2
        ):
            raise ValueError(f"Invalid conversation {identity!r} in {path}")
        identities.add(conversation_id)
        turns = []
        for number, receipt in enumerate(thread["turns"], start=1):
            scaffold = receipt["leading_scaffold_tokens"]
            candidates = receipt["leading_candidate_passages"]
            if (
                type(receipt["turn"]) is not int
                or receipt["turn"] != number
                or receipt["warmup"] is not (number == 1)
                or not re.fullmatch(r"[0-9a-f]{64}", receipt["source_prompt_sha256"])
                or not nonnegative_int(scaffold)
                or scaffold > receipt["prompt_tokens"]
                or not nonnegative_int(candidates)
                or (receipt["warmup"] and candidates)
            ):
                raise ValueError(f"Invalid source receipt for {identity} turn {number}")
            turn = read_replay(campaign, path, receipt, settings, mode)
            if turn["response"] in responses:
                raise ValueError(f"Response reused across turns in {path}")
            responses.add(turn["response"])
            evidence = (path.parent / receipt["worker_evidence"]).resolve()
            if not evidence.is_relative_to(path.parent) or not evidence.is_file():
                raise ValueError(f"Missing native worker evidence for {identity} turn {number}")
            turn.update(
                turn=number,
                warmup=receipt["warmup"],
                source_prompt_sha256=receipt["source_prompt_sha256"],
                leading_scaffold_tokens=scaffold,
                leading_candidate_passages=candidates,
                blend_passage_reuse=(
                    turn["blend_active"] and turn["lmcache_restored_tokens"] > scaffold
                ),
                worker_evidence=evidence.relative_to(campaign).as_posix(),
            )
            turns.append(turn)
        conversations[identity] = (conversation_id, thread["label"], turns)
    return path, settings, conversations


def summarize(turns):
    targets = [turn for turn in turns if not turn["warmup"]]
    return {
        "measured_turns": len(targets),
        "mean_ttft_ms": mean(turn["worker_ttft_ms"] for turn in targets),
        "kv_tokens_restored": sum(turn["lmcache_restored_tokens"] for turn in targets),
        "native_blend_active": sum(turn["blend_active"] for turn in targets),
        "blend_passage_reuse": sum(turn["blend_passage_reuse"] for turn in targets),
    }


def render(comparison, summaries):
    lines = [
        "# Colocated Prefix and CacheBlend on warm MT-RAG conversations",
        "",
        f"[Prefix summary]({quote(summaries[0])}) · [Blend summary]({quote(summaries[1])}) "
        "· [Structured comparison](comparison.json)",
        "",
        (
            "Both modes replayed the same frozen turns in order. Turn 1 warmed the cache in each "
            "conversation. The aggregates cover Turns 2 onward. Worker TTFT includes work on the "
            "colocated replica up to its first token. Blend activity requires a KV restore and a "
            "positive native recomputation selection count. Passage reuse also requires more restored "
            "tokens than the fixed scaffold preceding the first passage. Leading passage candidates "
            "are the initial consecutive passages that appeared in earlier turns."
        ),
        "",
    ]
    rows = []
    threads = [(thread["label"], thread["metrics"]) for thread in comparison["conversations"]]
    for title, metrics in threads + [("All conversations", comparison["metrics"])]:
        prefix, blend = (metrics[mode] for mode in MODES)
        rows.append(
            (
                label(title),
                blend["measured_turns"],
                f"{prefix['mean_ttft_ms']:.2f}",
                f"{blend['mean_ttft_ms']:.2f}",
                prefix["kv_tokens_restored"],
                blend["kv_tokens_restored"],
                blend["native_blend_active"],
                blend["blend_passage_reuse"],
            )
        )
    lines.extend(
        table(
            (
                "Conversation",
                "Measured turns per mode",
                "Prefix mean TTFT (ms)",
                "Blend mean TTFT (ms)",
                "Prefix restored tokens",
                "Blend restored tokens",
                "Blend active turns",
                "Blend turns with passage reuse",
            ),
            rows,
        )
    )
    for thread in comparison["conversations"]:
        lines.extend([f"## {label(thread['label'])}", ""])
        rows = []
        for index in range(len(thread["modes"]["prefix"])):
            for mode in MODES:
                turn = thread["modes"][mode][index]
                counts = ", ".join(map(str, turn["blend_selected_indices"])) or "—"
                rows.append(
                    (
                        f"{turn['turn']} · Warmup" if turn["warmup"] else turn["turn"],
                        mode.title(),
                        f"{turn['worker_ttft_ms']:.2f}",
                        turn["leading_candidate_passages"],
                        turn["lmcache_restored_tokens"],
                        counts,
                        f"[Answer]({quote(turn['response'])}) · "
                        f"[Worker log]({quote(turn['worker_evidence'])})",
                    )
                )
        lines.extend(
            table(
                (
                    "Turn", "Mode", "Worker TTFT (ms)", "Leading passage candidates", "Restored tokens",
                    "Blend selections", "Evidence",
                ),
                rows,
            )
        )
    return "\n".join(lines).rstrip() + "\n"


def compare(campaign):
    campaign = campaign.resolve()
    prefix_path, settings, prefix = load_arm(campaign, "prefix")
    blend_path, blend_settings, blend = load_arm(campaign, "blend")
    if settings != blend_settings or list(prefix) != list(blend):
        raise ValueError("Prefix and Blend used different fixtures, settings, or conversation order")
    conversations = []
    for identity, (conversation_id, title, prefix_turns) in prefix.items():
        other_id, other_title, blend_turns = blend[identity]
        if (
            (conversation_id, title) != (other_id, other_title)
            or len(prefix_turns) != len(blend_turns)
            or any(
                left[key] != right[key]
                for left, right in zip(prefix_turns, blend_turns, strict=True)
                for key in PAIRED_TURN_FIELDS
            )
        ):
            raise ValueError(f"Prefix and Blend replayed different turns in {identity}")
        modes = {"prefix": prefix_turns, "blend": blend_turns}
        conversations.append(
            {
                "id": identity,
                "conversation_id": conversation_id,
                "label": title,
                "metrics": {mode: summarize(turns) for mode, turns in modes.items()},
                "modes": modes,
            }
        )
    comparison = {
        "settings": settings,
        "metrics": {
            mode: summarize(turn for thread in conversations for turn in thread["modes"][mode])
            for mode in MODES
        },
        "conversations": conversations,
    }
    summaries = [path.relative_to(campaign).as_posix() for path in (prefix_path, blend_path)]
    output = campaign / "README.md"
    (campaign / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    output.write_text(render(comparison, summaries), encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    try:
        output = compare(args.campaign)
    except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Paired colocated MT-RAG report failed: {error}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
