"""Compare paired 2WikiMQA and MuSiQue runs from their saved answers and receipts."""

import argparse
import json
import re
import string
from collections import Counter
from math import ceil
from pathlib import Path
from statistics import mean, median

from upstream_pd_mp_blend_case_report import (
    MODES,
    check_provenance,
    checked_count,
    fenced_text,
    link,
    markdown_label,
    read_json,
    read_turn,
    table,
)

DATASETS = {"2wikimqa": "2WikiMQA", "musique": "MuSiQue"}
SETTINGS = (
    "model",
    "model_revision",
    "max_context",
    "max_output_tokens",
    "chunk_tokens",
    "fixture_sha256",
)
CASE_FIELDS = (
    "id",
    "dataset",
    "source_index",
    "question",
    "answers",
    "warmup",
    "candidate_shifts",
)
PUNCTUATION = str.maketrans("", "", string.punctuation)
ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(text):
    words = ARTICLES.sub(" ", text.lower().translate(PUNCTUATION))
    return words.split()


def score_answer(text, references):
    prediction = normalize(text)
    exact_matches, f1_scores = [], []
    for reference in references:
        gold = normalize(reference)
        exact = int(prediction == gold)
        overlap = sum((Counter(prediction) & Counter(gold)).values())
        f1 = 2 * overlap / (len(prediction) + len(gold)) if overlap else exact
        exact_matches.append(exact)
        f1_scores.append(f1)
    return max(exact_matches), max(f1_scores)


def load_arm(campaign, mode):
    summaries = sorted((campaign / mode).glob("results.*/pd/qa/summary.json"))
    if len(summaries) != 1:
        raise ValueError(f"Expected one completed {mode} QA arm in {campaign}")
    path = summaries[0]
    summary = read_json(path)
    if summary["mode"] != mode or not summary["cases"]:
        raise ValueError(f"Unexpected mode or missing cases in {path}")
    settings = {field: summary[field] for field in SETTINGS}
    cases = {}
    response_paths = set()
    for row in summary["cases"]:
        metadata = {field: row[field] for field in CASE_FIELDS}
        case_id = metadata["id"]
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in cases
            or metadata["dataset"] not in DATASETS
            or not isinstance(metadata["question"], str)
            or not metadata["question"].strip()
            or not isinstance(metadata["answers"], list)
            or not metadata["answers"]
            or any(
                not isinstance(answer, str) or not answer.strip()
                for answer in metadata["answers"]
            )
            or type(metadata["warmup"]) is not bool
        ):
            raise ValueError(f"Invalid QA case in {path}: {case_id!r}")
        turns = {
            phase: read_turn(path.parent.resolve(), row[phase], mode)
            for phase in ("seed", "target")
        }
        for turn in turns.values():
            if (
                turn.response_path.resolve() in response_paths
                or len(turn.prompt_ids) + settings["max_output_tokens"]
                > settings["max_context"]
                or len(turn.output_ids) > settings["max_output_tokens"]
                or turn.receipt["nixl_transfers"] != 1
            ):
                raise ValueError(f"Invalid QA replay in {turn.response_path}")
            response_paths.add(turn.response_path.resolve())
        if turns["target"].receipt["prefill_ttft_ms"] is None:
            raise ValueError(f"Missing prefill TTFT in {turns['target'].response_path}")
        cases[case_id] = (metadata, turns)
    return path, settings, cases


def validate_pair(prefix, blend, chunk_tokens):
    metadata, turns = prefix
    other_metadata, other_turns = blend
    if metadata != other_metadata or any(
        (turn.key, turn.model, turn.prompt_ids)
        != (
            other_turns[phase].key,
            other_turns[phase].model,
            other_turns[phase].prompt_ids,
        )
        for phase, turn in turns.items()
    ):
        raise ValueError(f"Prefix and Blend differ in the paired case {metadata['id']}")
    seed, target = turns["seed"].prompt_ids, turns["target"].prompt_ids
    candidates = metadata["candidate_shifts"]
    if not candidates:
        raise ValueError(f"Missing shifted candidates in {metadata['id']}")
    for source_start, target_start in candidates:
        source = seed[source_start : source_start + chunk_tokens]
        shifted = target[target_start : target_start + chunk_tokens]
        if (
            min(source_start, target_start) < 0
            or source_start % chunk_tokens
            or source_start == target_start
            or len(source) != chunk_tokens
            or source != shifted
        ):
            raise ValueError(f"Invalid candidate shift in {metadata['id']}")


def measure(turns, metadata, chunk_tokens, campaign):
    seed, target = turns["seed"], turns["target"]
    row = target.receipt
    events = row["blend_events"]
    exact, f1 = score_answer(target.text, metadata["answers"])
    matched_spans = [span for event in events for span in event["matched_spans"]]
    return {
        "seed_response": seed.response_path.relative_to(campaign).as_posix(),
        "target_response": target.response_path.relative_to(campaign).as_posix(),
        "prompt_sha256": row["prompt_sha256"],
        "prompt_tokens": len(target.prompt_ids),
        "output_tokens": len(target.output_ids),
        "finish_reason": target.finish_reason,
        "prefill_ttft_ms": row["prefill_ttft_ms"],
        "local_prefix_tokens": row["local_prefix_tokens"],
        "external_prefix_tokens": row["external_prefix_tokens"],
        "seed_mp_chunks_committed": seed.receipt["mp_chunks_committed"],
        "mp_chunks_restored": row["mp_chunks_restored"],
        "shifted_chunks": row["shifted_chunks"],
        "candidate_spans_used": sum(
            any(
                start <= target_start and target_start + chunk_tokens <= end
                for start, end in matched_spans
            )
            for _, target_start in metadata["candidate_shifts"]
        ),
        "blend_events": len(events),
        "matched_rows": sum(event["matched_tokens"] for event in events),
        "matched_rows_selected": sum(
            event["selected_matched_tokens"] for event in events
        ),
        "later_layer_rows": sum(
            event["recomputed_tokens_after_check_layer"] for event in events
        ),
        "nixl_transfers": row["nixl_transfers"],
        "nixl_failures": row["nixl_failures"],
        "exact_match": exact,
        "f1": f1,
    }


def aggregate(samples):
    ttft = sorted(row["prefill_ttft_ms"] for row in samples)
    return {
        "targets": len(samples),
        "prefill_ttft_mean_ms": mean(ttft),
        "prefill_ttft_median_ms": median(ttft),
        "prefill_ttft_p95_ms": ttft[ceil(0.95 * len(ttft)) - 1],
        "mean_exact_match": mean(row["exact_match"] for row in samples),
        "mean_f1": mean(row["f1"] for row in samples),
        "targets_with_blend": sum(
            row["shifted_chunks"] > 0 and row["blend_events"] > 0 for row in samples
        ),
        "shifted_chunks": sum(row["shifted_chunks"] for row in samples),
        "later_layer_rows_avoided": sum(
            row["matched_rows"] - row["matched_rows_selected"] for row in samples
        ),
        "length_limited": sum(row["finish_reason"] == "length" for row in samples),
    }


def render_campaign(campaign, prefix_path, blend_path, comparison, case_turns):
    lines = [
        "# Seeded 2WikiMQA and MuSiQue prefix and Blend replay",
        "",
        (
            f"{link('Prefix run receipt', prefix_path, campaign)} · "
            f"{link('Blend run receipt', blend_path, campaign)} · [Structured comparison](comparison.json)"
        ),
        "",
        (
            "Each question starts with an empty prefill GPU prefix cache and LMCache L1. "
            "Each mode seeds the same passages, then answers the same question with those passages reordered. "
            "Only scored target requests enter the averages. Prefill TTFT includes the time to look up and load KV. "
            "P95 uses the nearest observed rank. Blend engagement requires both a shifted restore and a model event."
        ),
        "",
        (
            "EM and token-overlap F1 use the best reference per answer after lowercasing and removing "
            "punctuation and English articles. Scores describe these selected 4K cases."
        ),
        "",
    ]
    aggregate_rows = []
    for dataset, arms in comparison["datasets"].items():
        for mode, row in arms.items():
            aggregate_rows.append(
                [
                    DATASETS[dataset],
                    mode.title(),
                    row["targets"],
                    f"{row['prefill_ttft_mean_ms']:.2f} / {row['prefill_ttft_median_ms']:.2f} / {row['prefill_ttft_p95_ms']:.2f}",
                    f"{row['mean_exact_match']:.1%}",
                    f"{row['mean_f1']:.1%}",
                    row["targets_with_blend"],
                    row["shifted_chunks"],
                    row["later_layer_rows_avoided"],
                    row["length_limited"],
                ]
            )
    lines.extend(
        table(
            (
                "Dataset",
                "Mode",
                "Targets",
                "P TTFT mean / median / p95 (ms)",
                "EM",
                "F1",
                "Targets with Blend",
                "Shifted chunks",
                "Later-layer rows avoided",
                "Length limited",
            ),
            aggregate_rows,
        )
    )
    lines.extend(["## Per-question results", ""])
    for case in comparison["cases"]:
        case_id = case["id"]
        label = f"{DATASETS[case['dataset']]} · {markdown_label(case_id)}"
        lines.extend(
            [
                f"### {label}" + (" · Warmup" if case["warmup"] else ""),
                "",
                f"**Question** {markdown_label(case['question'])}",
                "",
                "**References** " + " · ".join(map(markdown_label, case["answers"])),
                "",
                f"Expected shifted candidates from token matching · {len(case['candidate_shifts'])}",
                "",
            ]
        )
        per_case = []
        for mode, row in case["modes"].items():
            per_case.append(
                [
                    mode.title(),
                    f"{row['prefill_ttft_ms']:.2f}",
                    row["exact_match"],
                    f"{row['f1']:.3f}",
                    row["seed_mp_chunks_committed"],
                    row["mp_chunks_restored"],
                    f"{row['shifted_chunks']} / {row['candidate_spans_used']}",
                    f"{row['blend_events']} / {row['matched_rows']} / {row['matched_rows_selected']}",
                    f"{row['local_prefix_tokens']} / {row['external_prefix_tokens']}",
                    f"{row['output_tokens']} / {markdown_label(row['finish_reason'] or '—')}",
                    link("Seed", campaign / row["seed_response"], campaign)
                    + " · "
                    + link("Target", campaign / row["target_response"], campaign),
                ]
            )
        lines.extend(
            table(
                (
                    "Mode",
                    "P TTFT (ms)",
                    "EM",
                    "F1",
                    "Seed MP chunks committed",
                    "Ordinary MP restores",
                    "Shifted chunks / candidate spans used",
                    "Blend events / matched / selected",
                    "Local / external prefix tokens",
                    "Output tokens / finish reason",
                    "Raw responses",
                ),
                per_case,
            )
        )
        lines.extend(["<details>", "<summary>Model answers</summary>", ""])
        for mode, turn in case_turns[case_id].items():
            lines.extend([f"**{mode.title()}**", "", *fenced_text(turn.text)])
        lines.extend(["</details>", ""])
    return "\n".join(lines).rstrip() + "\n"


def compare(campaign):
    campaign = campaign.resolve()
    prefix_path, settings, prefix = load_arm(campaign, "prefix")
    blend_path, blend_settings, blend = load_arm(campaign, "blend")
    if settings != blend_settings or list(prefix) != list(blend):
        raise ValueError(
            "Prefix and Blend used different fixtures, settings, or case order"
        )
    check_provenance(prefix_path, blend_path)
    chunk_tokens = checked_count(
        settings["chunk_tokens"], "chunk tokens", campaign, minimum=1
    )
    cases = []
    case_turns = {}
    for case_id, prefix_case in prefix.items():
        blend_case = blend[case_id]
        validate_pair(prefix_case, blend_case, chunk_tokens)
        metadata, prefix_turns = prefix_case
        _, blend_turns = blend_case
        cases.append(
            {
                **metadata,
                "modes": {
                    mode: measure(turns, metadata, chunk_tokens, campaign)
                    for mode, turns in zip(
                        MODES, (prefix_turns, blend_turns), strict=True
                    )
                },
            }
        )
        case_turns[case_id] = {
            "prefix": prefix_turns["target"],
            "blend": blend_turns["target"],
        }

    totals = {}
    for dataset, label in DATASETS.items():
        scored = [
            case["modes"]
            for case in cases
            if case["dataset"] == dataset and not case["warmup"]
        ]
        if not scored:
            raise ValueError(f"No scored targets from {label}")
        totals[dataset] = {
            mode: aggregate([sample[mode] for sample in scored]) for mode in MODES
        }
    comparison = {"settings": settings, "datasets": totals, "cases": cases}
    markdown = render_campaign(
        campaign, prefix_path, blend_path, comparison, case_turns
    )
    (campaign / "comparison.json").write_text(
        json.dumps(comparison, indent=2) + "\n", encoding="utf-8"
    )
    output = campaign / "README.md"
    output.write_text(markdown, encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    try:
        output = compare(args.campaign)
    except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Paired QA report failed: {error}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
