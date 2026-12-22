"""Compare paired colocated QA runs from saved responses and native receipts."""

import argparse
import json
import re
import string
from collections import Counter
from hashlib import sha256
from html import escape
from math import ceil, isfinite
from pathlib import Path
from statistics import mean, median
from urllib.parse import quote

MODES = ("prefix", "blend")
DATASETS = {"2wikimqa": "2WikiMQA", "musique": "MuSiQue"}
SETTINGS = (
    "fixture_sha256",
    "source_fixture_sha256",
    "separator_ids",
    "model",
    "model_revision",
    "max_context",
    "max_output_tokens",
)
CASE_FIELDS = ("id", "dataset", "source_index", "question", "answers", "warmup")
KV_METRICS = ("lmcache_stored_tokens", "lmcache_hit_tokens", "lmcache_restored_tokens")
PUNCTUATION = str.maketrans("", "", string.punctuation)
ARTICLES = re.compile(r"\b(a|an|the)\b")


def normalize(text):
    return ARTICLES.sub(" ", text.lower().translate(PUNCTUATION)).split()


def score_answer(text, references):
    prediction = normalize(text)
    exact, f1 = 0, 0.0
    for reference in references:
        gold = normalize(reference)
        match = int(prediction == gold)
        overlap = sum((Counter(prediction) & Counter(gold)).values())
        exact = max(exact, match)
        f1 = max(f1, 2 * overlap / (len(prediction) + len(gold)) if overlap else match)
    return exact, f1


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def nonnegative_int(value):
    return type(value) is int and value >= 0


def read_replay(campaign, summary, receipt, settings, mode):
    relative = Path(receipt["response"])
    path = (summary.parent / relative).resolve()
    if relative.is_absolute() or not path.is_relative_to(summary.parent):
        raise ValueError(f"Response path escapes its QA arm in {summary}")
    reply = read_json(path)
    if len(reply["choices"]) != 1:
        raise ValueError(f"Expected one completion in {path}")
    choice = reply["choices"][0]
    prompt, output = choice["prompt_token_ids"], choice["token_ids"]
    if (
        not isinstance(prompt, list)
        or not prompt
        or not isinstance(output, list)
        or not all(nonnegative_int(token) for token in prompt + output)
        or not isinstance(choice["text"], str)
    ):
        raise ValueError(f"Invalid completion tokens or text in {path}")
    digest = sha256(json.dumps(prompt, separators=(",", ":")).encode()).hexdigest()
    if (
        digest != receipt["prompt_sha256"]
        or len(prompt) != receipt["prompt_tokens"]
        or len(prompt) != reply["usage"]["prompt_tokens"]
        or len(output) != reply["usage"]["completion_tokens"]
        or len(prompt) + settings["max_output_tokens"] > settings["max_context"]
        or len(output) > settings["max_output_tokens"]
    ):
        raise ValueError(
            f"Completion differs from its prompt receipt or token budget in {path}"
        )
    ttft = receipt["worker_ttft_ms"]
    indices = receipt["blend_selected_indices"]
    if (
        type(ttft) not in (float, int)
        or not isfinite(ttft)
        or ttft < 0
        or any(not nonnegative_int(receipt[key]) for key in KV_METRICS)
        or not isinstance(indices, list)
        or not all(nonnegative_int(value) for value in indices)
        or (mode == "prefix" and any(indices))
    ):
        raise ValueError(
            f"Invalid native TTFT or LMCache evidence for {mode} in {path}"
        )
    return {
        "response": path.relative_to(campaign).as_posix(),
        "prompt_sha256": digest,
        "prompt_tokens": len(prompt),
        "output_tokens": len(output),
        "finish_reason": choice["finish_reason"],
        "answer": choice["text"],
        "worker_ttft_ms": ttft,
        **{key: receipt[key] for key in KV_METRICS},
        "blend_selected_indices": indices,
        "blend_active": receipt["lmcache_restored_tokens"] > 0 and any(indices),
    }


def load_arm(campaign, mode):
    paths = sorted((campaign / mode).glob("results.*/colocated/qa-summary.json"))
    if len(paths) != 1:
        raise ValueError(f"Expected one completed {mode} arm in {campaign}")
    path = paths[0]
    summary = read_json(path)
    if summary["mode"] != mode or not summary["cases"]:
        raise ValueError(f"Unexpected mode or empty case list in {path}")
    settings = {key: summary[key] for key in SETTINGS}
    cases, responses = {}, set()
    for case in summary["cases"]:
        metadata = {key: case[key] for key in CASE_FIELDS}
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
                not isinstance(value, str) or not value.strip()
                for value in metadata["answers"]
            )
            or type(metadata["warmup"]) is not bool
        ):
            raise ValueError(f"Invalid QA case {case_id!r} in {path}")
        replays = {}
        for phase in ("seed", "target"):
            replay = read_replay(campaign, path, case[phase], settings, mode)
            if replay["response"] in responses:
                raise ValueError(f"Response reused across cases in {path}")
            responses.add(replay["response"])
            replays[phase] = replay
        exact, f1 = score_answer(replays["target"]["answer"], metadata["answers"])
        replays["target"].update(exact_match=exact, f1=f1)
        cases[case_id] = (metadata, replays)
    return path, settings, cases


def summarize(targets):
    times = sorted(row["worker_ttft_ms"] for row in targets)
    return {
        "targets": len(times),
        "ttft_mean_ms": mean(times),
        "ttft_median_ms": median(times),
        "ttft_p95_ms": times[ceil(0.95 * len(times)) - 1],
        "mean_em": mean(row["exact_match"] for row in targets),
        "mean_f1": mean(row["f1"] for row in targets),
        "native_blend_active": sum(row["blend_active"] for row in targets),
        "length_limited": sum(row["finish_reason"] == "length" for row in targets),
    }


def table(headings, rows):
    def row(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return [row(headings), row(["---"] * len(headings)), *map(row, rows), ""]


def label(value):
    return (
        escape(value, quote=False)
        .replace("|", "\\|")
        .replace("\n", " ")
        .replace("\r", " ")
    )


def render(comparison, summaries):
    lines = [
        "# Colocated prefix and CacheBlend on 2WikiMQA and MuSiQue",
        "",
        (
            f"[Prefix summary]({quote(summaries[0])}) · [Blend summary]({quote(summaries[1])}) "
            "· [Structured comparison](comparison.json)"
        ),
        "",
        (
            "Both arms used the same seed and reordered target prompts. The tables aggregate scored targets. "
            "TTFT comes from the serving worker's native metric and p95 uses the nearest observed rank. "
            "LMCache token counts and Blend selections come from native worker logs. Blend active requires both "
            "restored tokens and a positive selection count."
        ),
        "",
        (
            "EM and token-overlap F1 use the best matching reference after lowercasing and removing punctuation "
            "and English articles. Scores describe the selected questions."
        ),
        "",
    ]
    lines.extend(
        table(
            (
                "Dataset",
                "Mode",
                "Targets",
                "Mean / median / p95 TTFT (ms)",
                "EM",
                "F1",
                "Blend active",
                "Length limited",
            ),
            (
                [
                    DATASETS[dataset],
                    mode.title(),
                    row["targets"],
                    f"{row['ttft_mean_ms']:.2f} / {row['ttft_median_ms']:.2f} / {row['ttft_p95_ms']:.2f}",
                    f"{row['mean_em']:.1%}",
                    f"{row['mean_f1']:.1%}",
                    row["native_blend_active"],
                    row["length_limited"],
                ]
                for dataset, arms in comparison["datasets"].items()
                for mode, row in arms.items()
            ),
        )
    )
    for case in comparison["cases"]:
        warmup = " · Warmup" if case["warmup"] else ""
        lines.extend(
            [
                f"## {DATASETS[case['dataset']]} · {label(case['id'])}{warmup}",
                "",
                f"**Question** {label(case['question'])}",
                "",
                "**References** " + " · ".join(map(label, case["answers"])),
                "",
            ]
        )
        rows = []
        for mode, receipt in case["modes"].items():
            seed, target = receipt["seed"], receipt["target"]
            selection_counts = (
                ", ".join(map(str, target["blend_selected_indices"])) or "—"
            )
            rows.append(
                [
                    mode.title(),
                    f"{target['worker_ttft_ms']:.2f}",
                    target["exact_match"],
                    f"{target['f1']:.3f}",
                    seed["lmcache_stored_tokens"],
                    target["lmcache_hit_tokens"],
                    target["lmcache_restored_tokens"],
                    selection_counts,
                    f"{target['output_tokens']} / {label(target['finish_reason'] or '—')}",
                    f"[Seed]({quote(seed['response'])}) · [Target]({quote(target['response'])})",
                ]
            )
        lines.extend(
            table(
                (
                    "Mode",
                    "Target TTFT (ms)",
                    "EM",
                    "F1",
                    "Seed KV tokens stored",
                    "Target KV hit tokens",
                    "Target KV tokens restored",
                    "Blend selection counts",
                    "Output tokens / finish",
                    "Raw responses",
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
        raise ValueError(
            "Prefix and Blend used different fixtures, settings, or case order"
        )
    cases = []
    for case_id, (metadata, prefix_requests) in prefix.items():
        blend_metadata, blend_requests = blend[case_id]
        if metadata != blend_metadata or any(
            request["prompt_sha256"] != blend_requests[phase]["prompt_sha256"]
            for phase, request in prefix_requests.items()
        ):
            raise ValueError(
                f"Prefix and Blend replayed different prompts in {case_id}"
            )
        cases.append(
            {**metadata, "modes": {"prefix": prefix_requests, "blend": blend_requests}}
        )
    datasets = {}
    for dataset in DATASETS:
        scored = [
            case for case in cases if case["dataset"] == dataset and not case["warmup"]
        ]
        if not scored:
            raise ValueError(f"Missing scored cases for {dataset}")
        datasets[dataset] = {
            mode: summarize([case["modes"][mode]["target"] for case in scored])
            for mode in MODES
        }
    comparison = {"settings": settings, "datasets": datasets, "cases": cases}
    summaries = [
        path.relative_to(campaign).as_posix() for path in (prefix_path, blend_path)
    ]
    markdown = render(comparison, summaries)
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
        parser.exit(1, f"Paired colocated QA report failed: {error}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
