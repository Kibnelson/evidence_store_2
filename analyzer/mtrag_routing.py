"""Verify decoder continuity using native inputs and NIXL-linked attempts."""

from collections import defaultdict


DECODERS = ("decode0", "decode1", "decode2")


def check_mtrag_routing(manifest, inputs, timelines):
    """Check the intended policy against each conversation's observed decoder order."""
    workload = manifest.get("mtrag_workload")
    if workload is None:
        return None

    policy = manifest.get("routing")
    result = {"policy": policy, "status": "unverified", "requests": [], "errors": []}
    errors = result["errors"]
    count = manifest.get("expected_request_count")
    rounds = workload.get("rounds") if isinstance(workload, dict) else None
    if (
        policy not in ("round_robin", "affinity")
        or manifest.get("case") != "mtrag"
        or manifest.get("decoders") != len(DECODERS)
        or type(count) is not int or count < 2
        or not isinstance(rounds, list) or len(rounds) != count
        or any(type(row) is not int or row <= 0 for row in rounds)
        or rounds != sorted(set(rounds))
        or workload.get("expected_request_count") != count
    ):
        errors.append("The MT-RAG route check requires one frozen conversation and a declared 1P3D policy.")
        return result

    bindings = inputs.get("bindings", []) if inputs else []
    if (
        len(bindings) != count
        or [row["round"] for row in bindings] != rounds
        or not workload.get("fixture_sha256")
        or inputs.get("fixture_sha256") != workload["fixture_sha256"]
        or not workload.get("conversation_id")
        or inputs.get("conversation_id") != workload["conversation_id"]
        or inputs.get("routing_policy") != policy
    ):
        errors.append("The MT-RAG input receipts differ from the frozen conversation or its turn order.")
        return result

    attempts = defaultdict(list)
    for row in timelines:
        attempts[row["decode_req"]].append(row)

    prefill_inputs = []
    observed = []
    used_requests = set()
    for index, bound in enumerate(bindings):
        decode = bound["decode_request"]
        matches = attempts[decode]
        if bound["status"] != "exact_response_id_and_prompt_tokens" or len(matches) != 1 or decode in used_requests:
            errors.append(f"MT-RAG row {bound['round']} lacks a unique native decoder request.")
            continue
        used_requests.add(decode)
        row = matches[0]
        actor, prefill = row.get("decoder_actor"), row.get("prefill_input")
        role = actor.get("role") if actor else None
        if (
            role not in DECODERS or actor.get("worker") != role
            or row["input_arrays_match"] is not True or not prefill
        ):
            errors.append(f"MT-RAG row {bound['round']} lacks a paired native input and decoder identity.")
            continue
        ingress = "single_decoder" if policy == "affinity" and index else "round_robin"
        dispatch = bound.get("routing")
        if (
            not isinstance(dispatch, dict) or dispatch.get("decoder") != role
            or dispatch.get("policy") != policy or dispatch.get("ingress") != ingress
            or dispatch.get("verified") is not True or dispatch.get("response_id") != bound["response_id"]
            or type(dispatch.get("router_port")) is not int or not 0 < dispatch["router_port"] <= 65535
        ):
            errors.append(f"MT-RAG row {bound['round']} has inconsistent router and native decoder evidence.")
            continue
        observed.append(role)
        prefill_inputs.append(prefill)
        result["requests"].append({
            "round": bound["round"], "decoder": role, "decode_request": decode,
            "prefill_input": prefill, "ingress": ingress, "router_port": dispatch["router_port"],
        })
    if errors:
        return result

    if any(a["src"] != b["src"] or a["seq"] >= b["seq"] for a, b in zip(prefill_inputs, prefill_inputs[1:])):
        errors.append("Native prefill input order differs from the frozen conversation.")
    ports = [row["router_port"] for row in result["requests"]]
    if policy == "affinity" and (len(set(ports[1:])) != 1 or ports[0] == ports[1]):
        errors.append("Affinity requires a separate listener for the decoder chosen on the first turn.")
    if policy == "round_robin" and len(set(ports)) != 1:
        errors.append("Round robin requires one ingress listener throughout the conversation.")
    if policy == "affinity" and any(role != observed[0] for role in observed):
        errors.append("Affinity changed the decoder after the first turn.")
    if policy == "round_robin" and (
        len(set(observed[:len(DECODERS)])) != min(count, len(DECODERS))
        or any(a != b for a, b in zip(observed, observed[len(DECODERS):]))
    ):
        errors.append("The observed round-robin decoder sequence did not cycle through the workers.")
    result["first_decoder"] = observed[0]
    result["status"] = "verified" if not errors else "unverified"
    return result
