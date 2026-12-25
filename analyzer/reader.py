"""Read immutable trace records and check each writer's sequence coverage."""

from hashlib import sha256
import json

from schema import STREAMS, validate_record

PREFILL_ROLES = {"p", "prefill"}
DECODE_ROLES = {"d", "decode", "decoder"}


def role_name(value):
    if not isinstance(value, str):
        return None
    value = value.lower()
    if value in PREFILL_ROLES:
        return "prefill"
    if value in DECODE_ROLES or numbered_decoder(value):
        return "decode"
    return value


def numbered_decoder(value):
    for prefix in ("decode", "decoder", "d"):
        if value.startswith(prefix) and value[len(prefix):].isdigit():
            return True
    return False


def is_count(value):
    return type(value) is int and value >= 0


def semantically_invalid_constant(value):
    raise ValueError(f"Invalid JSON value {value}")


def read_object(path):
    value = json.loads(path.read_bytes(), parse_constant=semantically_invalid_constant)
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def mtrag_input_bindings(raw, rows, writers):
    """Bind workload text to the decoder by native response ID and exact token hash."""
    path = raw / "mtrag-inputs.json"
    if not path.is_file():
        return None
    receipt = read_object(path)
    requests = receipt.get("requests")
    if not isinstance(requests, list):
        raise ValueError("MT-RAG input receipts must contain a request list")
    bindings = []
    for item in requests:
        if not isinstance(item, dict) or not isinstance(item.get("response_id"), str):
            raise ValueError("MT-RAG input receipt lacks a native response ID")
        matching = [
            row for row in rows
            if row["event"] == "input" and role_name(writers[row["src"]]["role"]) == "decode"
            and row.get("external_req_id") == item["response_id"]
            and isinstance(row.get("tokens"), list)
            and sha256(json.dumps(row["tokens"], separators=(",", ":")).encode("ascii")).hexdigest()
            == item.get("prompt_sha256")
        ]
        binding = {
            "round": item.get("round"), "response_id": item["response_id"],
            "decode_request": matching[0].get("req") if len(matching) == 1 else None,
            "status": "exact_response_id_and_prompt_tokens" if len(matching) == 1 else "unresolved",
        }
        if "routing" in item:
            binding["routing"] = item["routing"]
        bindings.append(binding)
    result = {"receipt": path.name, "fixture_sha256": receipt.get("fixture_sha256"), "bindings": bindings}
    for key in ("routing_policy", "conversation_id"):
        if key in receipt:
            result[key] = receipt[key]
    return result


def load_run(raw):
    manifest_path = raw / "manifest.json"
    manifest = read_object(manifest_path)
    schema = manifest.get("schema")
    if not isinstance(schema, str) or schema.split(".", 1)[0] != "1":
        raise ValueError("Unsupported or missing trace schema")
    if not isinstance(manifest.get("run"), str) or not manifest["run"]:
        raise ValueError("Trace manifest has no run ID")
    digest = sha256(manifest_path.read_bytes()).hexdigest()
    health = {}
    issues = []
    expected = manifest.get("writers", ())
    if isinstance(expected, dict):
        expected = list(expected)
    expected_sources = {
        row.get("src") if isinstance(row, dict) else row
        for row in expected
        if isinstance(row, str)
        or (isinstance(row, dict) and isinstance(row.get("src"), str))
    } if isinstance(expected, (list, tuple)) else set()
    for path in sorted((raw / "health").glob("*.json")):
        try:
            status = read_object(path)
            source = status["src"]
            if not isinstance(source, str) or not source:
                raise ValueError("invalid src")
            if source in health:
                raise ValueError(f"duplicate health record for {source}")
            health[source] = status
        except (KeyError, ValueError) as exc:
            issues.append({"kind": "invalid_health", "file": path.name, "reason": str(exc)})

    rows = {}
    conflicts = set()
    for path in sorted((raw / "streams").glob("*/*.jsonl")):
        if path.stem not in STREAMS:
            continue
        for number, line in enumerate(path.read_bytes().splitlines(), 1):
            try:
                row = json.loads(line, parse_constant=semantically_invalid_constant)
                validate_record(row)
                source, sequence = row["src"], row["seq"]
                if (
                    source != path.parent.name
                    or row.get("run", manifest["run"]) != manifest["run"]
                ):
                    raise ValueError("invalid event envelope")
            except (KeyError, ValueError) as exc:
                issues.append({
                    "kind": "invalid_record", "file": path.relative_to(raw).as_posix(),
                    "line": number, "reason": str(exc),
                })
                continue
            key = source, sequence
            if key in rows and rows[key] != row:
                conflicts.add(key)
            rows.setdefault(key, row)
    for source, sequence in sorted(conflicts):
        issues.append({"kind": "conflicting_sequence", "src": source, "seq": sequence})
        del rows[source, sequence]

    present = {source for source, _ in rows} | {source for source, _ in conflicts}
    sources = {}
    for source in sorted(present | health.keys() | expected_sources):
        status = health.get(source)
        sequences = sorted(seq for src, seq in rows if src == source)
        final = status.get("seq") if status else None
        dropped = status.get("dropped") if status else None
        errors = status.get("write_errors") if status else None
        missing = max(final - len(sequences), 0) if is_count(final) else None
        closed = bool(status and status.get("closed") is True)
        complete = (
            closed and is_count(final) and len(sequences) == final
            and all(index == seq for index, seq in enumerate(sequences, 1))
            and is_count(dropped) and dropped == 0 and is_count(errors) and errors == 0
        )
        sources[source] = {
            "role": status.get("role") if status else None,
            "worker": status.get("worker") if status else None,
            "closed": closed, "complete": complete, "final_seq": final,
            "records": len(sequences), "missing_sequences": missing,
            "dropped": dropped, "write_errors": errors,
        }
    complete = bool(sources) and not issues and all(row["complete"] for row in sources.values())
    expected_roles = manifest.get("expected_roles", ())
    observed_roles = {row["role"] for row in sources.values() if isinstance(row["role"], str)}
    role_coverage = {
        value: "observed" if value in observed_roles else "unobserved"
        for value in expected_roles if isinstance(value, str)
    } if isinstance(expected_roles, (tuple, list)) else {}
    coverage = {"complete": complete, "writers": sources, "issues": issues, "roles": role_coverage}
    return manifest, digest, [rows[key] for key in sorted(rows)], coverage
