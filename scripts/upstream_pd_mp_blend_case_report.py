"""Compare matched prefix and Blend responses and native reuse receipts."""

import argparse
import csv
import json
import re
from dataclasses import dataclass
from hashlib import sha256
from html import escape
from math import isfinite
from pathlib import Path
from statistics import mean
from urllib.parse import quote

MODES = ("prefix", "blend")
WORKERS = ("prefill", "decode0", "decode1", "decode2")
OPTIONAL_COUNTERS = (
    "local_prefix_tokens",
    "external_prefix_tokens",
    "mp_chunks_restored",
    "nixl_bytes",
)
RUN_SETTINGS = (
    "model",
    "cohort_sha256",
    "max_model_len",
    "max_output_tokens",
    "temperature",
)


@dataclass
class Turn:
    receipt: dict
    response_path: Path
    prompt_ids: list[int]
    output_ids: list[int]
    text: str
    model: str | None
    finish_reason: str | None

    @property
    def key(self):
        return tuple(
            self.receipt[field] for field in ("conversation", "conversation_id", "turn")
        )


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_count(value, field, context, *, minimum=0):
    if type(value) is not int or value < minimum:
        raise ValueError(f"Invalid {field} in {context}: {value!r}")
    return value


def checked_ids(values, field, path, *, allow_empty=False):
    if (
        not isinstance(values, list)
        or (not allow_empty and not values)
        or any(type(value) is not int or value < 0 for value in values)
    ):
        raise ValueError(f"Invalid {field} in {path}")
    return values


def digest(ids):
    return sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def read_turn(targeted, receipt, mode):
    relative = Path(receipt["response"])
    path = targeted / relative
    if (
        relative.is_absolute()
        or ".." in relative.parts
        or not path.resolve().is_relative_to(targeted)
    ):
        raise ValueError(f"Response path must remain in {targeted}: {relative}")
    reply = read_json(path)
    if len(reply["choices"]) != 1:
        raise ValueError(f"Expected one completion choice in {path}")
    choice = reply["choices"][0]
    prompt = checked_ids(choice["prompt_token_ids"], "prompt token IDs", path)
    output = checked_ids(
        choice["token_ids"], "generated token IDs", path, allow_empty=True
    )
    if (
        len(prompt)
        != checked_count(
            receipt["prompt_tokens"], "prompt token count", path, minimum=1
        )
        or digest(prompt) != receipt["prompt_sha256"]
    ):
        raise ValueError(f"The saved prompt differs from its receipt in {path}")
    if "usage" in reply and (
        len(prompt) != reply["usage"]["prompt_tokens"]
        or len(output) != reply["usage"]["completion_tokens"]
    ):
        raise ValueError(f"The served token counts disagree with usage in {path}")
    if not isinstance(choice["text"], str):
        raise TypeError(f"Missing completion text in {path}")
    finish_reason = choice.get("finish_reason")
    if finish_reason is not None and not isinstance(finish_reason, str):
        raise ValueError(f"Invalid finish reason in {path}")
    if "completion_tokens" in receipt and len(output) != checked_count(
        receipt["completion_tokens"], "completion token count", path
    ):
        raise ValueError(
            f"The saved completion token count differs from its receipt in {path}"
        )
    if "finish_reason" in receipt and finish_reason != receipt["finish_reason"]:
        raise ValueError(f"The saved finish reason differs from its receipt in {path}")

    checked_count(receipt["conversation"], "conversation index", path)
    checked_count(receipt["turn"], "turn", path, minimum=1)
    if (
        not isinstance(receipt["conversation_id"], str)
        or not receipt["conversation_id"]
    ):
        raise ValueError(f"Missing conversation ID in {path}")
    ttft = receipt["prefill_ttft_ms"]
    if ttft is not None and (
        type(ttft) not in (int, float) or not isfinite(ttft) or ttft < 0
    ):
        raise ValueError(f"Invalid prefill TTFT in {path}")
    checked_count(receipt["shifted_chunks"], "shifted chunks", path)
    checked_count(receipt["nixl_transfers"], "NIXL transfers", path)
    if checked_count(receipt["nixl_failures"], "NIXL failures", path):
        raise ValueError(f"NIXL reported a failed transfer for {path}")
    for field in OPTIONAL_COUNTERS:
        if field in receipt:
            checked_count(receipt[field], field, path)
    events = receipt["blend_events"]
    if not isinstance(events, list) or (
        mode == "prefix" and (events or receipt["shifted_chunks"])
    ):
        raise ValueError(f"Unexpected shifted or Blend activity in {path}")
    for event in events:
        matched = checked_count(
            event["matched_tokens"], "Blend matched tokens", path, minimum=1
        )
        selected = checked_count(
            event["selected_matched_tokens"], "Blend selected tokens", path
        )
        if event["event"] != "prefill_blended" or selected > matched:
            raise ValueError(f"Invalid Blend model event in {path}")
    return Turn(
        receipt, path, prompt, output, choice["text"], reply.get("model"), finish_reason
    )


def load_arm(campaign, mode):
    summaries = sorted((campaign / mode).glob("results.*/pd/targeted/summary.json"))
    if len(summaries) != 1:
        raise ValueError(f"Expected one completed {mode} targeted run in {campaign}")
    summary_path = summaries[0]
    summary = read_json(summary_path)
    if summary["mode"] != mode or not summary["cases"]:
        raise ValueError(f"Unexpected mode or missing cases in {summary_path}")
    warmup_turns = checked_count(
        summary.get("warmup_turns", 0), "warmup turns", summary_path
    )
    if warmup_turns > 1:
        raise ValueError(f"Expected zero or one warmup turn in {summary_path}")
    cases, candidate_shifts, responses = {}, {}, set()
    for case in summary["cases"]:
        case_id = case["id"]
        if (
            not isinstance(case_id, str)
            or not case_id
            or case_id in cases
            or not case["turns"]
        ):
            raise ValueError(f"Unexpected case in {summary_path}: {case_id!r}")
        turns, conversation_ids, latest_turns = [], {}, {}
        for receipt in case["turns"]:
            turn = read_turn(summary_path.parent.resolve(), receipt, mode)
            index, conversation_id, number = turn.key
            if (
                conversation_ids.setdefault(index, conversation_id) != conversation_id
                or number <= latest_turns.get(index, 0)
                or turn.response_path.resolve() in responses
            ):
                raise ValueError(
                    f"Duplicate or out-of-order request in {summary_path}: {turn.key}"
                )
            latest_turns[index] = number
            responses.add(turn.response_path.resolve())
            turns.append(turn)
        if warmup_turns and (
            len(turns) < 2
            or len(conversation_ids) != 1
            or any(
                turn.receipt["turn"] != expected
                for expected, turn in enumerate(turns, 1)
            )
        ):
            raise ValueError(
                f"Expected one ordered conversation with Turn 1 and later turns in {case_id}"
            )
        cases[case_id] = turns
        candidate_shifts[case_id] = case.get("candidate_shifts", [])
    settings = {field: summary.get(field) for field in RUN_SETTINGS}
    settings["warmup_turns"] = warmup_turns
    return summary_path, cases, candidate_shifts, settings


def topology(path):
    with path.open(encoding="utf-8", newline="") as stream:
        workers = [
            (row["worker"], row["gpu"])
            for row in csv.DictReader(stream, delimiter="\t")
        ]
    if (
        tuple(role for role, _ in workers) != WORKERS
        or len({gpu for _, gpu in workers}) != len(WORKERS)
        or any(not gpu for _, gpu in workers)
    ):
        raise ValueError(f"Expected one prefill and three decode GPUs in {path}")
    return workers


def check_provenance(prefix, blend):
    receipts = []
    for name in (
        "build-receipt.json",
        "source-commit.txt",
        "launcher-commit.txt",
        "gpus.csv",
        "pd/topology.tsv",
        "pd/prefill-scheduler.txt",
    ):
        paths = [summary.parents[2] / name for summary in (prefix, blend)]
        if not any(path.is_file() for path in paths):
            continue
        if not all(path.is_file() for path in paths):
            raise ValueError(f"Expected matching {name} receipts in both arms")
        comparable = topology if name.endswith("topology.tsv") else Path.read_bytes
        if comparable(paths[0]) != comparable(paths[1]):
            raise ValueError(f"Prefix and Blend differ in {name}")
        receipts.extend(paths)
    return receipts


def link(label, path, campaign):
    return f"[{label}]({quote(path.relative_to(campaign).as_posix())})"


def markdown_label(value):
    value = escape(value.replace("\r", " ").replace("\n", " "), quote=False)
    return re.sub(r"([\\`*_{}\[\]()#!|])", r"\\\1", value)


def fenced_text(value):
    fence = "~" * max(
        3, 1 + max((len(run) for run in re.findall(r"~+", value)), default=0)
    )
    return [fence, value, fence, ""]


def table(headings, rows):
    return [
        "| " + " | ".join(headings) + " |",
        "| " + " | ".join("---" for _ in headings) + " |",
        *("| " + " | ".join(map(str, row)) + " |" for row in rows),
        "",
    ]


def event_totals(turn):
    events = turn.receipt["blend_events"]
    matched = sum(event["matched_tokens"] for event in events)
    selected = sum(event["selected_matched_tokens"] for event in events)
    return len(events), matched, selected


def aggregate_row(mode, turns):
    receipts = [turn.receipt for turn in turns]
    ttft = [
        row["prefill_ttft_ms"] for row in receipts if row["prefill_ttft_ms"] is not None
    ]
    events, matched, selected = map(sum, zip(*(event_totals(turn) for turn in turns)))
    optional = {
        field: format_count(sum(row[field] for row in receipts))
        if all(field in row for row in receipts)
        else "—"
        for field in OPTIONAL_COUNTERS
    }
    return [
        mode.title(),
        len(turns),
        sum(row["shifted_chunks"] > 0 for row in receipts),
        f"{optional['local_prefix_tokens']} / {optional['external_prefix_tokens']}",
        optional["mp_chunks_restored"],
        sum(row["shifted_chunks"] for row in receipts),
        f"{events} / {matched} / {selected}",
        f"{sum(row['nixl_transfers'] for row in receipts)} / {sum(row['nixl_failures'] for row in receipts)}",
        optional["nixl_bytes"],
        f"{mean(ttft):.2f} ({len(ttft)})" if ttft else "—",
    ]


def aggregate_table(prefix, blend):
    return table(
        (
            "Mode",
            "Turns",
            "Turns with shifts",
            "Local / external prefix tokens",
            "MP GPU chunks",
            "Shifted chunks",
            "Blend events / matched / selected tokens",
            "NIXL transfers / failures",
            "NIXL bytes",
            "Mean P TTFT ms (samples)",
        ),
        (
            aggregate_row(mode, turns)
            for mode, turns in zip(MODES, (prefix, blend), strict=True)
        ),
    )


def format_count(value):
    return "—" if value is None else f"{value:,}"


def format_ttft(turn):
    metric = turn.receipt["prefill_ttft_ms"]
    return "—" if metric is None else f"{metric:.2f}"


def count_pair(first, second, field):
    return f"{format_count(first.receipt.get(field))} / {format_count(second.receipt.get(field))}"


def candidate_rows(candidates, turns):
    by_key = {
        (turn.receipt["conversation"], turn.receipt["turn"]): turn for turn in turns
    }
    rows = []
    for candidate in candidates:
        seed, target = candidate["seed"], candidate["target"]
        source = by_key[seed["conversation"], seed["turn"]]
        destination = by_key[target["conversation"], target["turn"]]
        start, end = seed["span"]
        first, last = target["span"]
        if (
            not 0 <= start < end <= len(source.prompt_ids)
            or not 0 <= first < last <= len(destination.prompt_ids)
            or source.prompt_ids[start:end] != destination.prompt_ids[first:last]
        ):
            raise ValueError(
                f"Candidate span token IDs differ in {destination.response_path}"
            )
        matched = any(
            matched_start <= first < last <= matched_end
            for event in destination.receipt["blend_events"]
            for matched_start, matched_end in event.get("matched_spans", [])
        )
        rows.append(
            [
                f"{seed['conversation']} · {seed['turn']}",
                f"[{start}, {end})",
                f"{target['conversation']} · {target['turn']}",
                f"[{first}, {last})",
                "Yes" if matched else "No",
            ]
        )
    return rows


def render_case(case_id, prefix, blend, candidates, campaign, *, warmup_turns=0):
    paired = list(zip(prefix, blend, strict=True))
    if any(
        (a.key, a.prompt_ids, a.model) != (b.key, b.prompt_ids, b.model)
        for a, b in paired
    ):
        raise ValueError(
            f"Prefix and Blend used different ordered prompts in {case_id}"
        )
    scored = paired[warmup_turns:]
    count = len(scored)
    token_matches = sum(a.output_ids == b.output_ids for a, b in scored)
    text_matches = sum(a.text == b.text for a, b in scored)
    turn_description = "scored turns" if warmup_turns else "turns"
    lines = [
        f"## {markdown_label(case_id)}",
        "",
        (
            f"Matched input prompts on **{count} {turn_description}**. Exact output token IDs agreed on "
            f"**{token_matches}/{count}** turns. Exact response text agreed on **{text_matches}/{count}** turns."
        ),
        "",
    ]
    lines.extend(aggregate_table(prefix[warmup_turns:], blend[warmup_turns:]))
    output_rows, reuse_rows, responses = [], [], []
    for position, (a, b) in enumerate(paired):
        index, conversation_id, number = a.key
        turn_label = f"{number} (warmup)" if position < warmup_turns else str(number)
        output_match = a.output_ids == b.output_ids
        text_match = a.text == b.text
        prefix_match = next(
            (
                i
                for i, (first, second) in enumerate(zip(a.output_ids, b.output_ids))
                if first != second
            ),
            min(len(a.output_ids), len(b.output_ids)),
        )
        events, matched, selected = event_totals(b)
        reasons = f"{markdown_label(a.finish_reason or '—')} / {markdown_label(b.finish_reason or '—')}"
        output_rows.append(
            [
                index,
                markdown_label(conversation_id),
                turn_label,
                len(a.prompt_ids),
                f"{len(a.output_ids)} / {len(b.output_ids)}",
                reasons,
                "Yes" if output_match else "No",
                prefix_match,
                "Yes" if text_match else "No",
            ]
        )
        reuse_rows.append(
            [
                index,
                turn_label,
                f"{format_ttft(a)} / {format_ttft(b)}",
                count_pair(a, b, "local_prefix_tokens"),
                count_pair(a, b, "external_prefix_tokens"),
                count_pair(a, b, "mp_chunks_restored"),
                count_pair(a, b, "shifted_chunks"),
                f"{events} / {matched} / {selected}",
                count_pair(a, b, "nixl_transfers"),
                count_pair(a, b, "nixl_bytes"),
            ]
        )
        responses.extend([f"### Conversation {index} · turn {turn_label}", ""])
        for mode, turn in zip(MODES, (a, b), strict=True):
            timing = (
                f"{format_ttft(turn)} ms"
                if turn.receipt["prefill_ttft_ms"] is not None
                else "unavailable"
            )
            responses.extend(
                [
                    (
                        f"**{mode.title()}** · Prefill TTFT {timing} · "
                        f"{link('Raw response', turn.response_path, campaign)}"
                    ),
                    "",
                    *fenced_text(turn.text),
                ]
            )
    lines.extend(
        table(
            (
                "Conversation",
                "Source ID",
                "Turn",
                "Prompt tokens",
                "Output tokens P / B",
                "Finish reason P / B",
                "Token IDs match",
                "Common output prefix tokens",
                "Text matches",
            ),
            output_rows,
        )
    )
    lines.extend(
        table(
            (
                "Conversation",
                "Turn",
                "P TTFT ms P / B",
                "Local prefix tokens P / B",
                "External prefix tokens P / B",
                "MP GPU chunks P / B",
                "Shifted chunks P / B",
                "Blend events / matched / selected tokens",
                "NIXL transfers P / B",
                "NIXL bytes P / B",
            ),
            reuse_rows,
        )
    )
    if candidates:
        lines.extend(
            table(
                (
                    "Seed conversation · turn",
                    "Seed token span",
                    "Target conversation · turn",
                    "Target token span",
                    "Target span in Blend model trace",
                ),
                candidate_rows(candidates, blend),
            )
        )
    return lines + responses


def compare(campaign):
    campaign = campaign.resolve()
    prefix_path, prefix, prefix_candidates, prefix_settings = load_arm(
        campaign, "prefix"
    )
    blend_path, blend, blend_candidates, blend_settings = load_arm(campaign, "blend")
    if (
        list(prefix) != list(blend)
        or prefix_candidates != blend_candidates
        or prefix_settings != blend_settings
    ):
        raise ValueError(
            "Prefix and Blend used different ordered cases, candidate spans, or run settings"
        )
    warmup_turns = prefix_settings["warmup_turns"]
    provenance = check_provenance(prefix_path, blend_path)
    lines = [
        "# Targeted MT-RAG prefix and Blend comparison",
        "",
        f"{link('Prefix run receipt', prefix_path, campaign)} · {link('Blend run receipt', blend_path, campaign)}",
        "",
        (
            "P / B denotes prefix / Blend. Shifted chunk counts come from the cache receipts. "
            "Matched and selected token counts come from executed Blend model events. "
            "P TTFT is prefill time to first token in milliseconds."
        ),
        "",
    ]
    if blend_settings["max_output_tokens"] is not None:
        lines.extend(
            [
                (
                    f"Both arms allowed up to {blend_settings['max_output_tokens']} output tokens per turn. "
                    "The finish reason records whether each response stopped or reached the token limit."
                ),
                "",
            ]
        )
    if provenance:
        lines.extend(
            [
                "The paired provenance receipts matched. "
                + " · ".join(
                    link(
                        f"{path.relative_to(campaign).parts[0].title()} {path.name}",
                        path,
                        campaign,
                    )
                    for path in provenance
                ),
                "",
            ]
        )
    if warmup_turns:
        lines.extend(
            [
                "## All scored turns",
                "",
                (
                    "Each conversation starts with P's LMCache L1 and GPU prefix cache "
                    "empty. Turn 1 warms LMCache. The runner clears P's GPU prefix again "
                    "before Turn 2 and keeps LMCache warm. Both arms use the same frozen "
                    "conversation histories. Measured turns can populate the cache for "
                    "subsequent turns. The aggregates cover Turns 2 onward."
                ),
                "",
            ]
        )
        lines.extend(
            aggregate_table(
                [turn for turns in prefix.values() for turn in turns[warmup_turns:]],
                [turn for turns in blend.values() for turn in turns[warmup_turns:]],
            )
        )
    for case in prefix:
        if len(prefix[case]) != len(blend[case]):
            raise ValueError(f"Prefix and Blend used different turn counts in {case}")
        lines.extend(
            render_case(
                case,
                prefix[case],
                blend[case],
                blend_candidates[case],
                campaign,
                warmup_turns=warmup_turns,
            )
        )
    output = campaign / "README.md"
    output.write_text("\n".join(lines).rstrip() + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    try:
        output = compare(args.campaign)
    except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"Targeted prefix and Blend report failed: {error}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
