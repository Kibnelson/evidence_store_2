"""Compare matched prefix and Blend concurrent MT-RAG runs."""

import argparse
from pathlib import Path

from upstream_pd_mp_blend_probe import SHIFTED_CHUNKS, counter, events_since
from upstream_pd_mp_report import (
    COHORTS,
    collect_mp,
    count,
    link,
    mean_ms,
    ordered_receipts,
    render,
    table,
    validate_context,
)


def compare(campaign):
    prefix = collect_mp(campaign / "prefix", COHORTS)
    blend = collect_mp(campaign / "blend", COHORTS)
    output = campaign / "README.md"
    lines = [
        "# Concurrent MT-RAG with prefix and Blend",
        "",
        (
            "Both modes used the same frozen conversations, 1P+3D round-robin routing, "
            "four private 2 GiB DRAM caches, and one active prefill sequence. "
            "Each cohort and mode started fresh workers. Turns within each conversation "
            "were sent in order."
        ),
        "",
        (
            f"{link('Prefix native metrics', campaign / 'prefix/README.md', output)} · "
            f"{link('Blend native metrics', campaign / 'blend/README.md', output)}"
        ),
        "",
    ]
    rows = []
    blend_rows = []
    for cohort in COHORTS:
        prefix_path, control = prefix[cohort]
        blend_path, experiment = blend[cohort]
        validate_context(control, experiment, blend_path)
        if ordered_receipts(control) != ordered_receipts(experiment):
            raise ValueError(f"{blend_path}: prefix and Blend used different prompts")
        for name in ("router", "gpu_memory_utilization"):
            if control[name] != experiment[name]:
                raise ValueError(
                    f"{blend_path}: prefix and Blend used different {name}"
                )
        for receipt in (
            "build-receipt.json",
            "launcher-commit.txt",
            "gpus.csv",
            "pd/prefill-scheduler.txt",
        ):
            if (prefix_path.parents[1] / receipt).read_bytes() != (
                blend_path.parents[1] / receipt
            ).read_bytes():
                raise ValueError(f"{blend_path}: prefix and Blend differ in {receipt}")

        for mode, (path, summary) in (
            ("Prefix", prefix[cohort]),
            ("Blend", blend[cohort]),
        ):
            pd = path.parent
            if summary["storage_mode"] != "memory" or (pd / "blend.json").is_file() != (
                mode == "Blend"
            ):
                raise ValueError(f"{path}: unexpected storage or Blend mode")
            nixl = summary["run_nixl_delta"]
            p = summary["engine_metrics_delta"]["prefill"]
            waiting = summary["peak_native_gauges"]["prefill"].get(
                "vllm:num_requests_waiting"
            )
            rows.append(
                [
                    cohort,
                    link(mode, path, output),
                    summary["turns_verified"],
                    count(waiting),
                    mean_ms(p, "queue"),
                    mean_ms(p, "ttft"),
                    f"{nixl['transfers']} / {nixl['failures']}",
                    f"{nixl['bytes'] / 2**30:.2f}",
                ]
            )
            before = (pd / "lmcache_prefill-before.prom").read_text()
            after = (pd / "lmcache_prefill-after.prom").read_text()
            shifted = counter(after, SHIFTED_CHUNKS) - counter(before, SHIFTED_CHUNKS)
            events = events_since(pd / "blend-events.jsonl", 0)
            if shifted < 0 or (mode == "Prefix" and (shifted or events)):
                raise ValueError(
                    f"{path}: inconsistent shifted KV or model trace evidence"
                )
            selected = sum(event["selected_matched_tokens"] for event in events)
            avoided = sum(
                event["matched_tokens"] - event["selected_matched_tokens"]
                for event in events
            )
            p_cache = summary["lmcache_delta_by_worker"]["prefill"]
            blend_rows.append(
                [
                    cohort,
                    mode,
                    p_cache["chunks_loaded_to_gpu"],
                    shifted,
                    len(events),
                    count(selected),
                    count(avoided),
                ]
            )

    lines.extend(
        table(
            [
                "Conversations",
                "Mode",
                "Turns",
                "Peak P waiting",
                "Mean P queue (ms) · samples",
                "Mean P TTFT (ms) · samples",
                "NIXL transfers / failures",
                "NIXL GiB",
            ],
            rows,
        )
    )
    lines.extend(["## Prefill KV reuse", ""])
    lines.extend(
        table(
            [
                "Conversations",
                "Mode",
                "Ordinary MP GPU chunks restored",
                "Shifted chunks restored",
                "Blend model events",
                "Matched rows selected",
                "Later-layer rows avoided",
            ],
            blend_rows,
        )
    )
    lines.append(
        "Shifted restores come from P's LMCache counters. Model events count executed "
        "selective recomputation and sum the matched rows kept per later layer across those requests. "
        "These cohorts use the original MT-RAG prompts. Actual shifted reuse depends on cache contents "
        "and on request order."
    )
    for mode, runs in (("prefix", prefix), ("blend", blend)):
        report = campaign / mode / "README.md"
        report.write_text(render(report, runs, {}) + "\n", encoding="utf-8")
    output.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("campaign", type=Path)
    args = parser.parse_args()
    try:
        output = compare(args.campaign)
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Prefix and Blend report failed: {error}\n")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
