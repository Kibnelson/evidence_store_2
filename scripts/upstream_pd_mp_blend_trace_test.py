#!/usr/bin/env python3
"""Replay the tracing plan through a running Blend PD router."""

import argparse
import gzip
import json
from pathlib import Path
import re
from time import monotonic_ns, time_ns
from urllib.error import HTTPError
from urllib.request import Request
from uuid import uuid4, uuid5

from upstream_pd_cohort import write_report
from upstream_pd_mp_blend_probe import SHIFTED_CHUNKS, WRITTEN_CHUNKS, counter, events_since, scrape, wait_for_metrics
from upstream_pd_mp_blend_trace_prepare import (
    BLOCK_SIZE, CHUNK_SIZE, CONVERSATION, MODEL, MODEL_REVISION, MTRAG_OUTPUT_TOKENS,
    PASSAGE_ORDERS, ROUNDS, SOURCE_COMMIT, SYNTHETIC_RANGES, TOKENIZER_SHA256, token_sha256, verify,
)
from upstream_pd_mp_load import cache_drained
from upstream_pd_replay import HTTP


ROOT = Path(__file__).resolve().parents[1]
MTRAG_FIXTURE = ROOT / "workloads/upstream_pd_mp_blend_trace_mtrag.json.gz"
MTRAG_FIXTURE_SHA256 = "c12b0d8b3da7a423093b2a6d9b75825cac4228d295bfe6ef527648b749adf9a1"
FULL_MTRAG_FIXTURE = ROOT / "workloads/upstream_pd_mtrag_affinity.json.gz"
FULL_MTRAG_FIXTURE_SHA256 = "45b756d6a02a16073302df5dc789a78724506c62c475e0e42117543267bc8e05"
SYNTHETIC_OUTPUT_TOKENS = 4
SOURCE_SPAN = (256, 512)
TARGET_SPAN = (264, 520)
PD_RESPONSE_ID = re.compile(
    r"chatcmpl-___prefill_addr_127\.0\.0\.1:[0-9]+___decode_addr_127\.0\.0\.1:([0-9]+)_[0-9a-f]{32}"
)


def synthetic_rows():
    def flatten(labels):
        return [token for label in labels for token in range(*SYNTHETIC_RANGES[label])]

    seed, target = flatten("ABU"), flatten("AXBV")
    if (len(seed) != 768 or len(target) != 768 or seed[:256] != target[:256]
            or seed[256:] == target[256:] or seed[slice(*SOURCE_SPAN)] != target[slice(*TARGET_SPAN)]):
        raise ValueError("The synthetic prompt tokens differ from the tracing plan")
    return [{"id": label, "token_ids": ids, "prompt_sha256": token_sha256(ids)}
            for label, ids in (("R1", seed), ("R2", target))]


def load_mtrag(path):
    data = verify(path.read_bytes(), MTRAG_FIXTURE_SHA256, path)
    fixture = json.loads(gzip.decompress(data))
    turns = fixture["turns"]
    if (fixture["schema_version"] != 1 or fixture["conversation_id"] != CONVERSATION
            or fixture["model"] != MODEL or fixture["model_revision"] != MODEL_REVISION
            or fixture["tokenizer_sha256"] != TOKENIZER_SHA256 or fixture["source"]["commit"] != SOURCE_COMMIT
            or fixture["max_output_tokens"] != MTRAG_OUTPUT_TOKENS
            or tuple(row["round"] for row in turns) != ROUNDS
            or tuple(row["passage_order"] for row in turns) != PASSAGE_ORDERS
            or any(token_sha256(row["token_ids"]) != row["prompt_sha256"] for row in turns)):
        raise ValueError("Unexpected frozen MT-RAG workload")
    return fixture


def select_full_mtrag(path, selector):
    raw = verify(path.read_bytes(), FULL_MTRAG_FIXTURE_SHA256, path)
    fixture = json.loads(gzip.decompress(raw))
    if (fixture["schema_version"] != 1 or fixture["dataset"] != "mtrag"
            or fixture["layout"] != "document-first-native-chat"
            or fixture["model"] != MODEL or fixture["model_revision"] != MODEL_REVISION
            or fixture["tokenizer_sha256"] != TOKENIZER_SHA256 or fixture["source"]["commit"] != SOURCE_COMMIT
            or fixture["max_output_tokens"] != MTRAG_OUTPUT_TOKENS):
        raise ValueError("Unexpected model or generation limit in the full MT-RAG workload")
    selected = [conversation for conversation in fixture["conversations"]
                if selector in (conversation["conversation_id"], str(conversation["turns"][0]["round"]))]
    if len(selected) != 1:
        raise ValueError(f"Expected one frozen MT-RAG conversation for {selector!r}")
    conversation = selected[0]
    conversation_id = conversation["conversation_id"]
    turns = conversation["turns"]
    rounds = [row["round"] for row in turns]
    lengths = [len(row["token_ids"]) for row in turns]
    first, last = conversation["rounds"]
    if (len(turns) < 2 or rounds != list(range(first, last + 1))
            or sum(lengths) != conversation["total_prompt_tokens"] or max(lengths) != conversation["max_prompt_tokens"]
            or any(row["turn"] != turn or row["task_id"] != f"{conversation_id}<::>{turn}"
                   or token_sha256(row["token_ids"]) != row["prompt_sha256"]
                   for turn, row in enumerate(turns, 1))
            or min(lengths) == 0 or max(lengths) + MTRAG_OUTPUT_TOKENS > fixture["max_context_tokens"]):
        raise ValueError("Unexpected turn order, token hash, or context length in the full MT-RAG workload")
    metadata = {
        **{key: conversation[key] for key in (
            "conversation_id", "collection", "domain", "pair_id", "cohort", "shifted_chunks",
        )},
        "source": fixture["source"], "fixture_sha256": FULL_MTRAG_FIXTURE_SHA256,
        "first_source_row": rounds[0], "rounds": rounds, "expected_request_count": len(turns),
        "prompt_tokens": sum(lengths), "max_prompt_tokens": max(lengths),
        "max_output_tokens": MTRAG_OUTPUT_TOKENS, "max_context_tokens": fixture["max_context_tokens"],
    }
    return turns, metadata


def submit(router, directory, row, phase, request_id, cache_salt):
    ids = row["token_ids"]
    synthetic = phase == "synthetic"
    endpoint = "/v1/completions" if synthetic else "/v1/chat/completions"
    maximum = SYNTHETIC_OUTPUT_TOKENS if synthetic else MTRAG_OUTPUT_TOKENS
    payload = {
        "model": MODEL, "request_id": request_id, "cache_salt": cache_salt, "return_token_ids": True,
        "add_special_tokens": False, "temperature": 0, "max_tokens": maximum, "stream": False,
    }
    if synthetic:
        payload.update(prompt=ids, ignore_eos=True)
    else:
        payload.update(messages=row["messages"], add_generation_prompt=True, return_prompt_text=True)
    write_report(directory / "request.json", payload)
    write_report(directory / "input.json", {**row, "request_id": request_id, "endpoint": endpoint})

    request = Request(f"http://127.0.0.1:{router}{endpoint}", json.dumps(payload).encode("utf-8"),
                      {"Content-Type": "application/json", "X-Request-Id": request_id})
    wall_start, started = time_ns(), monotonic_ns()
    try:
        with HTTP.open(request, timeout=180) as response:
            body, status = response.read(), response.status
            returned_header = response.headers.get("X-Request-Id")
    except HTTPError as error:
        (directory / "response.json").write_bytes(error.read())
        raise ValueError(f"{row['id']}: router returned HTTP {error.code}; see {directory / 'response.json'}") from error
    ended = monotonic_ns()
    (directory / "response.json").write_bytes(body)
    reply = json.loads(body)
    write_report(directory / "http.json", {
        "request_id": request_id, "response_id": reply.get("id"), "response_x_request_id": returned_header,
        "http_status": status, "wall_start_ns": wall_start, "started_ns": started, "ended_ns": ended,
    })

    if len(reply["choices"]) != 1:
        raise ValueError(f"{row['id']}: expected one completion")
    choice = reply["choices"][0]
    observed_prompt = choice["prompt_token_ids"] if synthetic else reply["prompt_token_ids"]
    output = choice["token_ids"]
    returned_text = reply.get("prompt_text")
    if (observed_prompt != ids or reply["usage"]["prompt_tokens"] != len(ids)
            or (not synthetic and returned_text is not None and returned_text != row["prompt_text"])):
        raise ValueError(f"{row['id']}: router served a different prompt from {directory / 'input.json'}")
    if (not isinstance(output, list) or any(type(token) is not int or token < 0 for token in output)
            or len(output) != reply["usage"]["completion_tokens"] or len(output) > maximum
            or (synthetic and len(output) != maximum)):
        raise ValueError(f"{row['id']}: unexpected output tokens in {directory / 'response.json'}")
    return {
        "id": row["id"], **{key: row[key] for key in ("round", "turn", "task_id") if key in row},
        "request_id": request_id, "response_id": reply.get("id"), "response_x_request_id": returned_header,
        "endpoint": endpoint, "prompt_sha256": row["prompt_sha256"], "prompt_tokens": len(ids),
        "completion_tokens": len(output), "completion_sha256": token_sha256(output),
        "finish_reason": choice.get("finish_reason"), "http_elapsed_ms": (ended - started) / 1e6,
        **{kind: f"{row['id']}/{kind}.json" for kind in ("input", "request", "response", "http")},
    }


def replay(args, phase, rows, metadata):
    output = args.output / phase
    output.mkdir()
    instance = uuid4()
    salt = f"es2-trace-{phase}-{instance.hex}"
    requests = []
    observed_decoders = []
    for row in rows:
        request_id = uuid5(instance, row["id"]).hex
        directory = output / row["id"]
        directory.mkdir()
        trace = args.blend_events
        trace_offset = trace.stat().st_size if trace is not None and trace.exists() else 0
        before = scrape(args.prefill_cache_port, directory / "prefill-cache-before.prom")
        seed = phase == "synthetic" and row["id"] == "R1"
        required = SOURCE_SPAN[1] // CHUNK_SIZE if seed else 0
        before_committed = counter(before, WRITTEN_CHUNKS, salt=salt)
        if seed and before_committed:
            raise ValueError("The synthetic seed cache namespace was already populated")
        router_port = args.router_port
        expected_decoder = None
        affinity_followup = bool(observed_decoders and args.route_policy == "affinity")
        if affinity_followup:
            expected_decoder = observed_decoders[0]
            router_port = args.affinity_router_port[expected_decoder]
        elif args.decoder_port and len(observed_decoders) >= len(args.decoder_port):
            expected_decoder = observed_decoders[len(requests) % len(args.decoder_port)]
        info = submit(router_port, directory, row, phase, request_id, salt)
        if args.decoder_port:
            response_id = info["response_id"]
            match = PD_RESPONSE_ID.fullmatch(response_id) if isinstance(response_id, str) else None
            worker_port = int(match[1]) if match else None
            decoder = args.decoder_port.index(worker_port) if worker_port in args.decoder_port else None
            verified = decoder is not None and (
                decoder == expected_decoder if expected_decoder is not None else decoder not in observed_decoders
            )
            routing = {
                "policy": args.route_policy,
                "ingress": "single_decoder" if affinity_followup else "round_robin",
                "router_port": router_port, "response_id": response_id,
                "decoder_api_port": worker_port, "decoder": f"decode{decoder}" if decoder is not None else None,
                "expected_decoder": f"decode{expected_decoder}" if expected_decoder is not None else None,
                "verified": verified, "evidence": "vllm_router_response_id",
            }
            write_report(directory / "route.json", routing)
            if not verified:
                raise ValueError(f"{row['id']}: unexpected decoder route. See {directory / 'route.json'}")
            info["routing"] = routing
            observed_decoders.append(decoder)
        after = wait_for_metrics(
            args.prefill_cache_port, directory / "prefill-cache-after.prom",
            lambda sample: (cache_drained(sample)
                            and counter(sample, WRITTEN_CHUNKS, salt=salt) - before_committed >= required),
            f"{row['id']}: LMCache did not drain and commit the required {required} seed chunks",
        )
        committed = counter(after, WRITTEN_CHUNKS, salt=salt) - before_committed
        shifted = counter(after, SHIFTED_CHUNKS) - counter(before, SHIFTED_CHUNKS)
        if min(committed, shifted) < 0:
            raise ValueError(f"{row['id']}: LMCache counters reset during the request")
        events = events_since(trace, trace_offset) if trace is not None else None
        info.update(l1_chunks_committed=committed, seed_minimum_l1_chunks=required,
                    shifted_chunks=shifted, blend_events=events,
                    prefill_cache_before=f"{row['id']}/prefill-cache-before.prom",
                    prefill_cache_after=f"{row['id']}/prefill-cache-after.prom")
        requests.append(info)
        observed = f" via {info['routing']['decoder']}" if "routing" in info else ""
        print(f"{phase} {row['id']}{observed} · {info['prompt_tokens']} prompt tokens, "
              f"{info['completion_tokens']} output tokens, {committed} L1 commits, {shifted} shifted chunks", flush=True)
    write_report(output / "summary.json", {
        "schema_version": 1, "phase": phase, "model": MODEL, "model_revision": MODEL_REVISION,
        "tokenizer_sha256": TOKENIZER_SHA256, "block_tokens": BLOCK_SIZE, "chunk_tokens": CHUNK_SIZE,
        "cache_salt": salt, "requests": requests, **metadata,
    })
    return output / "summary.json"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("synthetic", "mtrag", "both"))
    parser.add_argument("--output", type=Path)
    parser.add_argument("--router-port", type=int)
    parser.add_argument("--prefill-cache-port", type=int)
    parser.add_argument("--mtrag-fixture", type=Path)
    selector = parser.add_mutually_exclusive_group()
    selector.add_argument("--conversation", metavar="ID_OR_FIRST_ROW", help="replay a complete frozen conversation")
    selector.add_argument("--describe-conversation", metavar="ID_OR_FIRST_ROW", help="print selection metadata and exit")
    parser.add_argument("--route-policy", choices=("round_robin", "affinity"), default="round_robin")
    parser.add_argument("--decoder-port", type=int, action="append", default=[], help="repeat in decode0–decode2 order")
    parser.add_argument("--affinity-router-port", type=int, action="append", default=[],
                        help="repeat in the same order as --decoder-port")
    parser.add_argument("--blend-events", type=Path, help="existing P Blend model trace path")
    parser.add_argument("--trace-inputs", type=Path, help="save frozen MT-RAG API input receipts with the raw trace")
    args = parser.parse_args()
    try:
        if args.describe_conversation is not None:
            _, metadata = select_full_mtrag(args.mtrag_fixture or FULL_MTRAG_FIXTURE, args.describe_conversation)
            print(json.dumps(metadata, sort_keys=True))
            return
        for flag in ("phase", "output", "router_port", "prefill_cache_port"):
            if getattr(args, flag) is None:
                parser.error(f"--{flag.replace('_', '-')} is required for a replay")
        routed = args.route_policy == "affinity" or bool(args.decoder_port or args.affinity_router_port)
        if args.phase != "mtrag" and (args.trace_inputs is not None or args.conversation is not None or routed):
            parser.error("Conversation selection, tracing receipts, and route policy apply only to --phase mtrag")
        if args.conversation is not None or routed:
            if len(args.decoder_port) != 3:
                parser.error("Pass three --decoder-port values in decoder order")
            expected_routers = 3 if args.route_policy == "affinity" else 0
            if len(args.affinity_router_port) != expected_routers:
                parser.error("Pass three --affinity-router-port values for affinity and omit them for round robin")
            ports = [args.router_port, args.prefill_cache_port, *args.decoder_port, *args.affinity_router_port]
            if len(ports) != len(set(ports)) or any(not 1 <= port <= 65535 for port in ports):
                parser.error("Replay requires distinct valid router, decoder, and cache ports")

        turns, metadata = None, {}
        if args.conversation is not None:
            turns, metadata = select_full_mtrag(args.mtrag_fixture or FULL_MTRAG_FIXTURE, args.conversation)
        elif args.phase in {"mtrag", "both"}:
            fixture = load_mtrag(args.mtrag_fixture or MTRAG_FIXTURE)
            turns = fixture["turns"]
            metadata = {
                "fixture_sha256": MTRAG_FIXTURE_SHA256,
                **{key: fixture[key] for key in ("source", "conversation_id", "collection", "passage_counts")},
            }
        if routed:
            metadata["routing_policy"] = args.route_policy
        args.output.mkdir(parents=True, exist_ok=True)
        if args.phase in {"synthetic", "both"}:
            path = replay(args, "synthetic", synthetic_rows(), {
                "fixture": "Tracing plan v4, page 27", "token_ranges": SYNTHETIC_RANGES,
                "planned_shift": {"source": {"id": "R1", "span": SOURCE_SPAN},
                                  "target": {"id": "R2", "span": TARGET_SPAN}},
            })
            print(f"Wrote {path}", flush=True)
        if turns is not None:
            rows = [{"id": f"round-{row['round']}", **row} for row in turns]
            path = replay(args, "mtrag", rows, metadata)
            if args.trace_inputs is not None:
                served = json.loads(path.read_text())["requests"]
                write_report(args.trace_inputs, {
                    "fixture_sha256": metadata["fixture_sha256"],
                    **({"routing_policy": args.route_policy, "conversation_id": metadata["conversation_id"]}
                       if routed else {}),
                    "requests": [
                        {
                            "id": info["id"], "round": info["round"], "client_request_id": info["request_id"],
                            "response_id": info["response_id"], "prompt_sha256": info["prompt_sha256"],
                            "messages": row["messages"], "rendered_prompt": row["prompt_text"],
                            **({"routing": info["routing"]} if routed else {}),
                        }
                        for row, info in zip(rows, served, strict=True)
                    ],
                })
            print(f"Wrote {path}", flush=True)
    except (IndexError, KeyError, OSError, TypeError, ValueError) as error:
        parser.exit(1, f"The trace replay stopped: {error}\n")


if __name__ == "__main__":
    main()
