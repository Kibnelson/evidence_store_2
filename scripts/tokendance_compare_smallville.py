"""Independently compare the completed recovery arms of a Smallville capture."""

import argparse
import json
from pathlib import Path
import sys


REFERENCE_ARMS = ("ordinary", "serial_oracle", "collective_forward", "collective_reverse")
CAPTURE_ASSETS = {
    "runner": "harness/run_online_collective_lockstep_gate.py",
    "common": "harness/collective_gate_common.py",
    "accepted_serial_runner": "harness/run_online_serial_pic_gate.py",
    "numerical_instrumentation": "harness/numerical_instrumentation.py",
    "lmcache_config": "lmcache-current.yaml",
}


def tokens_by_sequence(observations):
    outputs = {}
    for row in observations:
        sequence = row["sequence_index"]
        if sequence in outputs:
            raise ValueError(f"Duplicate observed sequence {sequence}")
        outputs[sequence] = {
            "request": row["trace_request_id"],
            "output": row["output_token_ids"],
            "cached_prompt_tokens": row["num_cached_tokens"],
        }
    if set(outputs) != set(range(5)):
        raise ValueError("Expected one seed and four probe observations.")
    return outputs


def generated_outputs(tokens):
    return {sequence: (row["request"], row["output"]) for sequence, row in tokens.items()}


def compare(capture, verifier, pins, assets, lmcache_source=None):
    paths = {
        arm: capture / "arms" / f"{index:02d}-{arm}" / "artifacts/result.json"
        for index, arm in enumerate(REFERENCE_ARMS)
    }
    if not all(path.is_file() for path in paths.values()):
        raise ValueError("The ordinary, serial, collective-forward, and collective-reverse arms must be complete.")

    results = {arm: verifier._load(path, arm) for arm, path in paths.items()}
    ordinary = results["ordinary"]
    baseline = verifier._identity(ordinary)
    ordinary_hash = verifier._sha256(paths["ordinary"])
    compiled = ordinary["runtime"]["lmcache_compiled_extensions"]
    if set(compiled) != {"lmcache_native", "cuda_ops"}:
        raise ValueError("The ordinary case lacks the expected LMCache extensions.")

    tokens = {}
    for arm, result in results.items():
        verifier.validate_sources(result["source"], "a5000")
        verifier.validate_current_runtime(result["runtime"], "a5000")
        if (
            verifier._identity(result) != baseline
            or result["runtime"]["lmcache_compiled_extensions"] != compiled
        ):
            raise ValueError(f"{arm} identity differs from ordinary.")
        if (
            result["inputs"]["trace"]["sha256"] != pins["trace_sha256"]
            or result["inputs"]["manifest"]["sha256"] != pins["manifest_sha256"]
        ):
            raise ValueError(f"{arm} is bound to a different trace.")
        for field, asset in CAPTURE_ASSETS.items():
            if result["inputs"][field]["sha256"] != assets[asset]:
                raise ValueError(f"{arm} has a different {field} digest.")
        if arm != "ordinary" and result["inputs"]["baseline_result"]["sha256"] != ordinary_hash:
            raise ValueError(f"{arm} is bound to a different ordinary result.")
        tokens[arm] = tokens_by_sequence(result["observations"])

    forward = results["collective_forward"]
    reverse = results["collective_reverse"]
    serial_masks = verifier._mask_map_from_serial(results["serial_oracle"])
    forward_masks = verifier._mask_map_from_group(forward)
    reverse_masks = verifier._mask_map_from_group(reverse)
    same_masks = len(serial_masks) == 4 and serial_masks == forward_masks == reverse_masks
    semantic = verifier._semantic_group(forward)
    order_stable = semantic == verifier._semantic_group(reverse)
    serial_tokens = generated_outputs(tokens["serial_oracle"])
    same_tokens = all(
        serial_tokens == generated_outputs(tokens[arm])
        for arm in ("collective_forward", "collective_reverse")
    )
    families = {
        arm: verifier._load_numerical_family(paths[arm], results[arm], arm)
        for arm in verifier.NUMERICAL_ARMS
    }
    numerical = verifier._compare_numerical_families(
        families["ordinary"], families["serial_oracle"], families["collective_forward"]
    )
    members = numerical["members"]
    report = {
        "comparison": "serial-versus-collective recovery",
        "scope": "four completed recovery cases, excluding the full eight-case verdict",
        "verified_arms": {arm: verifier._sha256(path) for arm, path in paths.items()},
        "trace_sha256": pins["trace_sha256"],
        "members": len(members),
        "forward_reverse_order_stable": order_stable,
        "serial_collective_masks_equal": same_masks,
        "serial_collective_generated_tokens_equal": same_tokens,
        "serial_collective_kv_bitwise_equal": all(
            row[name]["serial_collective_exact"] for row in members.values() for name in ("key", "value")
        ),
        "maximum_serial_collective_logit_error": max(
            row["raw_logits"]["serial_collective_delta"]["max_abs"] for row in members.values()
        ),
        "maximum_ordinary_serial_logit_error": max(
            row["raw_logits"]["ordinary_serial_delta"]["max_abs"] for row in members.values()
        ),
        "recovery_comparison_pass": (
            same_masks and order_stable and same_tokens and numerical["lockstep_primary_pass"]
        ),
        "partition_failure": partition_failure(capture, verifier, tokens),
    }
    if lmcache_source is not None:
        if not report["recovery_comparison_pass"]:
            raise ValueError("The offline family measurement requires verified serial and collective recovery parity.")
        from contract import source_identity
        from tokendance_measure_family import measure_family

        report["master_mirror"] = measure_family(
            families["collective_forward"], semantic, lmcache_source,
            pins["source_pairs"]["a5000"]["lmcache"], source_identity,
        )
    return report


def partition_failure(capture, verifier, tokens):
    artifacts = capture / "arms/06-incompatible_partition/artifacts"
    receipt_path = artifacts / "failure.json"
    if not receipt_path.is_file():
        return None
    status = json.loads((artifacts / "status.json").read_text())
    if status["status"] != "failed" or status["failure_sha256"] != verifier._sha256(receipt_path):
        raise ValueError("The incompatible-partition failure differs from its status receipt.")
    receipt = json.loads(receipt_path.read_text())
    ledger = artifacts / "events.jsonl"
    if receipt["events_sha256"] != verifier._sha256(ledger):
        raise ValueError("The incompatible-partition ledger differs from the failure receipt.")
    with ledger.open() as stream:
        events = (json.loads(line) for line in stream)
        partition = tokens_by_sequence(row for row in events if row.get("action") == "gate.request.complete")
    mismatches = []
    for sequence, row in sorted(partition.items()):
        ordinary = tokens["ordinary"][sequence]
        serial = tokens["serial_oracle"][sequence]
        if row["request"] != ordinary["request"] or row["request"] != serial["request"]:
            raise ValueError(f"Incompatible-partition sequence {sequence} has a different request ID.")
        if row["output"] != ordinary["output"]:
            mismatches.append({
                "sequence": sequence,
                "cached_prompt_tokens": row["cached_prompt_tokens"],
                "ordinary": ordinary["output"],
                "serial": serial["output"],
                "incompatible_partition": row["output"],
            })
    return {"message": receipt["message"], "ordinary_token_mismatches": mismatches}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    parser.add_argument(
        "--measure-family",
        type=Path,
        metavar="PINNED_LMCACHE_SOURCE",
        help="measure offline Master–Mirror storage from the verified forward capture",
    )
    args = parser.parse_args()
    attempt = args.attempt.resolve()
    if not (attempt / "capture/trace/provenance.json").is_file():
        parser.error("Supply a Smallville attempt directory containing the frozen workload provenance.")

    sys.path.insert(0, str(attempt / "harness/harness"))
    import verify_online_collective_lockstep_gate as verifier
    from contract import profile, validate_assets, validate_trace

    validate_assets()
    validate_trace(attempt / "capture/trace")
    assets = json.loads((attempt / "harness/assets.json").read_text())
    provenance = attempt / "capture/trace/provenance.json"
    if verifier._sha256(provenance) != assets["workload/provenance.json"]:
        raise ValueError("Captured workload provenance differs from the harness asset.")
    report = compare(attempt / "capture", verifier, profile(), assets, args.measure_family)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
