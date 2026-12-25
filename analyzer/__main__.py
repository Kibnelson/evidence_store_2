"""Analyze a closed KV trace without the serving environment."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
import uuid

from .analysis import acceptance_errors, analyze
from .controls import REQUIREMENTS as CONTROL_REQUIREMENTS, check_control
from .mp_phases import mp_memory_activity
from .mtrag_routing import check_mtrag_routing
from .reader import load_run, mtrag_input_bindings, read_object
from .tensors import check_synthetic_samples, validate_samples
from .transfer_payloads import check_payload_capture


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def analyzer_digest():
    digest = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        digest.update(source.name.encode())
        digest.update(source.read_bytes())
    return digest.hexdigest()


def write_report(path, manifest, coverage, metrics, tensors, payload_capture, errors):
    nixl = metrics["nixl"]
    blend = metrics["blend"]
    payload = nixl["exact_completed_payload_bytes"]
    accounting = nixl["operation_accounting"]
    reconciled = accounting["reconciled_request_payload_subtotal_bytes"]
    device_writes = sum(
        row["event"] == "kv_write" and row.get("phase") == "completed" for row in metrics["device_kv_records"]
    )
    lines = [
        "# Offline KV trace", "",
        f"Run `{manifest['run']}` used schema `{manifest['schema']}`.", "",
        "| Evidence | Observed |", "| --- | ---: |",
        f"| Writers with complete, closed streams | {sum(row['complete'] for row in coverage['writers'].values())} / {len(coverage['writers'])} |",
        f"| Matching P and D input arrays linked by NIXL publication | {metrics['paired_input_count']} |",
        f"| Completed NIXL operations | {nixl['observed_completions']} |",
        f"| Failed NIXL operations | {nixl['observed_failures']} |",
        f"| Submitted NIXL operations with unknown completion | {nixl['unknown_completions']} |",
        f"| Verified notification-only NIXL requests | {nixl['verified_zero_payload_requests']} |",
        f"| NIXL requests with unknown coverage | {nixl['unreconciled_requests']} |",
        f"| Observed completion telemetry subtotal in bytes | {nixl['known_completed_payload_bytes']} |",
        f"| Completed NIXL operations outside reconciled requests | {len(accounting['unbound_completed_operations'])} |",
        f"| Bytes reconciled to decoder requests | {reconciled if reconciled is not None else 'Unknown'} |",
        f"| Exact completed NIXL bytes | {payload if payload is not None else 'Unknown'} |",
        f"| Observed LMCache lookup records | {len(metrics['cache_lookup_records'])} |",
        f"| Observed LMCache storage records | {len(metrics['storage_records'])} |",
        f"| Per-key filesystem operation receipts | {len(metrics['filesystem_operations'])} |",
        f"| MP transfers with closed phase batches | {sum(row['phase_batch_closed'] for row in metrics['mp_copy_phases'])} |",
        f"| Model KV write completion receipts | {device_writes} |",
        f"| Shifted Blend applications linked to completed handoffs | {len(blend['confirmed_shifted_handoffs'])} |",
        f"| Captured K/V sample groups | {len(tensors['comparisons'])} |",
        "", "## Exact content recurrence", "",
        "Matches compare earlier inputs from the same prefill writer. Matching token spans describe content recurrence. Storage hits, tensor equality, and completed movement require their own records.",
        "", "| Prefill input | Prompt tokens | Longest earlier prefix | Repeated suffix tokens | Shifted suffix tokens |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for row in metrics["content"]["recurrence"]:
        lines.append(
            f"| {row['req']} | {row['prompt_tokens']} | {row['longest_earlier_prefix']} | "
            f"{row['repeated_suffix_tokens']} | {row['shifted_suffix_tokens']} |"
        )
    routing = metrics.get("mtrag_routing")
    if routing:
        decoders = ", ".join(row["decoder"] for row in routing["requests"])
        lines += [
            "", "## Observed decoder routing", "",
            f"`{routing['policy']}` evidence is **{routing['status']}**.",
            f"Decoder sequence is {decoders or 'unavailable'}.",
        ]
    warm_probe = tensors.get("warm_probe")
    if warm_probe is not None:
        lines += [
            "", "## Layer 0 K/V warm validation", "",
            f"Validation status is **{warm_probe['state']}**. The sample covers P target and D after "
            "`[264, 272)` and the prior D range `[256, 264)`.", "",
            "| Component | D before equal / tested | D after equal / tested |",
            "| --- | ---: | ---: |",
        ]
        for component, comparisons in warm_probe["components"].items():
            cells = [
                f"{item['byte_equal_rows']} / {item['tested_rows']}" if item["state"] == "compared" else "Unknown"
                for item in (comparisons["before"], comparisons["after"])
            ]
            lines.append(f"| {component} | {cells[0]} | {cells[1]} |")
    lines += [
        "", "[Metrics and exact ranges](metrics.json) · [Request timelines](timelines.jsonl) · "
        "[Trace coverage](coverage.json) · [Tensor validation](tensor-validation.json)",
    ]
    if errors:
        lines += ["", "## Acceptance failures", "", *(f"- {error}" for error in errors)]
    if payload_capture is not None:
        operations = payload_capture["operations"]
        matched = sum(not operation["mismatches"] for operation in operations)
        captured = sum(operation["valid_payload_bytes"] for operation in operations)
        lines += [
            "", "## Full NIXL K/V capture", "",
            f"{matched} of {nixl['observed_completions']} completed transfers have byte-equal P and D payloads.",
            f"The decoder payload files contain {captured:,} valid K/V bytes.",
            "Earlier row fingerprint matches describe reuse candidates. Their device residency remains unverified.",
            "", "[Ordered payload comparisons](nixl-payloads.json)",
        ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--min-match-tokens", type=int, default=16)
    parser.add_argument(
        "--require", action="append",
        choices=("trace", "partial-nixl", "blend", "kv-samples", "nixl-payload", *sorted(CONTROL_REQUIREMENTS)),
        default=[],
    )
    parser.add_argument("--probe-receipt", type=Path, help="Serving receipt for direct shared-MP controls")
    args = parser.parse_args()
    if args.min_match_tokens <= 0:
        parser.error("--min-match-tokens must be positive")
    raw, output = args.raw.resolve(), args.output.resolve()
    if output == raw or raw in output.parents:
        parser.error("--output must be outside the immutable raw run")
    control_requirements = CONTROL_REQUIREMENTS.intersection(args.require)
    handoff_requirements = [item for item in args.require if item not in CONTROL_REQUIREMENTS]
    if control_requirements and handoff_requirements:
        parser.error("Check direct MP controls separately from routed NIXL runs")
    if args.probe_receipt and not control_requirements:
        parser.error("--probe-receipt applies to direct MP controls")
    try:
        manifest, digest, rows, coverage = load_run(raw)
        metrics, timelines = analyze(rows, coverage, args.min_match_tokens, manifest=manifest)
        metrics.update(mp_memory_activity(rows))
        metrics["mtrag_inputs"] = mtrag_input_bindings(raw, rows, coverage["writers"])
        routing = check_mtrag_routing(manifest, metrics["mtrag_inputs"], timelines)
        if routing is not None:
            metrics["mtrag_routing"] = routing
            coverage["fields"]["mtrag_decoder_routing"] = routing["status"]
        device_events = {"device_kv_pool", "kv_write", "kv_mutation", "kv_write_unobserved"}
        metrics["device_kv_records"] = [row for row in rows if row["event"] in device_events]
        coverage["fields"]["model_kv_write_completion"] = (
            "observed" if any(
                row["event"] == "kv_write" and row.get("phase") == "completed" for row in metrics["device_kv_records"]
            ) else "unobserved"
        )
        tensors = validate_samples(raw, rows, coverage)
        require_samples = "kv-samples" in handoff_requirements
        if require_samples and "partial-nixl" not in handoff_requirements:
            handoff_requirements.append("partial-nixl")
        errors = acceptance_errors(manifest, coverage, metrics, timelines, handoff_requirements)
        if routing is not None and handoff_requirements:
            errors.extend(routing["errors"])
        if require_samples or manifest.get("tensor_sampling") is True:
            tensors["warm_probe"] = check_synthetic_samples(manifest, tensors, metrics, timelines)
            if require_samples:
                errors.extend(tensors["warm_probe"]["failures"])
        payload_capture = None
        if "nixl-payload" in handoff_requirements or manifest.get("nixl_payload_capture") is True:
            payload_capture, payload_errors = check_payload_capture(raw, manifest, rows, coverage, metrics, timelines)
            coverage["fields"]["full_nixl_payload"] = "incomplete" if payload_errors else "observed"
            if "nixl-payload" in handoff_requirements:
                errors.extend(payload_errors)
        receipt_digest = None
        if control_requirements:
            receipt = read_object(args.probe_receipt) if args.probe_receipt else None
            if args.probe_receipt:
                receipt_digest = hashlib.sha256(args.probe_receipt.read_bytes()).hexdigest()
            errors, metrics["control"] = check_control(
                manifest, coverage, metrics, rows, receipt, control_requirements,
            )
        output.mkdir(parents=True, exist_ok=False)
        write_json(output / "analysis.json", {
            "analysis": uuid.uuid4().hex, "run": manifest["run"],
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "manifest_sha256": digest, "analyzer_sha256": analyzer_digest(),
            "min_match_tokens": args.min_match_tokens, "requirements": args.require,
            "probe_receipt_sha256": receipt_digest,
            "acceptance_errors": errors,
        })
        write_json(output / "coverage.json", coverage)
        write_json(output / "metrics.json", metrics)
        write_json(output / "tensor-validation.json", tensors)
        if payload_capture is not None:
            write_json(output / "nixl-payloads.json", payload_capture)
        with (output / "timelines.jsonl").open("w", encoding="utf-8") as stream:
            for row in timelines:
                stream.write(json.dumps(row, sort_keys=True) + "\n")
        write_report(output / "README.md", manifest, coverage, metrics, tensors, payload_capture, errors)
    except (OSError, ValueError) as error:
        parser.exit(2, f"Trace analysis failed: {error}\n")
    print(f"Trace analysis written to {output}")
    for error in errors:
        print(error, file=sys.stderr)
    return 1 if errors else 0


if __name__ == "__main__":
    raise SystemExit(main())
