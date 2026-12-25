#!/usr/bin/env python3
"""Run and summarize a paired MT-RAG routing campaign on an existing runtime."""

import argparse
import fcntl
import gzip
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
from tempfile import mkdtemp

from upstream_pd_mp_blend_trace_test import FULL_MTRAG_FIXTURE, select_full_mtrag


GIB = 1024**3
BYTES_PER_PROMPT_TOKEN = 2 * 36 * 2 * 8 * 128 * 2
ROUTES = ("round_robin", "affinity")
COHORTS = ("high_shift", "low_shift")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_file(path, content):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def write_json(path, value):
    write_file(path, json.dumps(value, indent=2, sort_keys=True) + "\n")


def commit(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def selected_workloads(cohort, conversation):
    fixture = json.loads(gzip.decompress(FULL_MTRAG_FIXTURE.read_bytes()))
    return [
        select_full_mtrag(FULL_MTRAG_FIXTURE, row["conversation_id"])[1]
        for row in fixture["conversations"]
        if (cohort == "all" or row["cohort"] == cohort)
        and (conversation is None or row["turns"][0]["round"] == conversation)
    ]


def case_metrics(report, workload, policy):
    if (report / "forced-shutdown-pgids.txt").exists() and (report / "forced-shutdown-pgids.txt").stat().st_size:
        raise ValueError(f"Serving processes required a forced shutdown in {report}")
    analysis = read_json(report / "analysis/analysis.json")
    metrics = read_json(report / "analysis/metrics.json")
    payloads = read_json(report / "analysis/nixl-payloads.json")
    config = read_json(report / "raw/manifest.json")
    routing = metrics["mtrag_routing"]
    if (
        analysis["acceptance_errors"] != []
        or not {"trace", "nixl-payload"} <= set(analysis["requirements"])
        or routing["status"] != "verified"
        or routing["policy"] != policy
        or config["mtrag_workload"] != workload
        or [row["round"] for row in routing["requests"]] != workload["rounds"]
    ):
        raise ValueError(f"Trace verification or decoder routing failed in {report}")
    return {
        "decoder_sequence": [row["decoder"] for row in routing["requests"]],
        "nixl_bytes": metrics["nixl"]["exact_completed_payload_bytes"],
        "nixl_operations": metrics["nixl"]["observed_completions"],
        "shifted_blend_handoffs": len(metrics["blend"]["confirmed_shifted_handoffs"]),
        "historical_matching_rows": sum(
            "earlier_fingerprint_match" in row for operation in payloads["operations"]
            for row in operation["received_rows"]
        ),
    }


def run_case(args, job, workload, policy):
    row = workload["first_source_row"]
    case = args.campaign / workload["cohort"] / policy / f"row-{row}"
    case.mkdir(parents=True, exist_ok=True)
    verified = case / "verified.json"
    if verified.is_file():
        saved = read_json(verified)
        if (saved["workload"] != workload or saved["routing"] != policy
                or not (args.campaign / saved["report"] / "analysis/analysis.json").is_file()):
            raise ValueError(f"Existing case receipt differs from the campaign in {case}")
        print(f"Using verified {policy} case at IBM row {row}", flush=True)
        return

    budget = workload["prompt_tokens"] * BYTES_PER_PROMPT_TOKEN
    if shutil.disk_usage(case).free < budget:
        raise ValueError(f"Full P/D capture for row {row} can need {budget / GIB:.2f} GiB at {case}")
    attempt = Path(mkdtemp(prefix=f"{job}-attempt.", dir=case))
    print(f"IBM row {row} · {policy} · {workload['expected_request_count']} turns · "
          f"{budget / GIB:.2f} GiB P/D budget · {attempt}", flush=True)
    env = os.environ | {
        "ES2_PD_DECODERS": "3",
        "ES2_PD_BLEND": "1",
        "ES2_PD_BLEND_RECOMPUTE_RATIO": "0.15",
        "ES2_PD_GPU_MEMORY_UTILIZATION": "0.90",
        "ES2_PD_STORAGE_MODE": "independent-l2",
        "ES2_PD_L2_ROOT": str(args.l2_root / workload["cohort"] / policy / f"row-{row}"),
        "ES2_PD_ROUTING": policy,
        "ES2_PD_MTRAG_CONVERSATION": str(row),
        "ES2_KVTRACE_TENSOR_SAMPLES": "0",
        "ES2_KVTRACE_CHECKOUT": str(args.tracing),
        "ES2_KVTRACE_NIXL_PAYLOAD": "1",
        "ES2_KVTRACE_NIXL_PAYLOAD_MAX_BYTES": str(budget),
    }
    launcher = Path(__file__).resolve().with_name("upstream_pd_smoke.sh")
    subprocess.run(
        ["bash", str(launcher), str(args.manifest), str(args.runtime), str(attempt), "--trace-mtrag"],
        env=env, check=True,
    )
    reports = list(attempt.glob("results.*"))
    if len(reports) != 1:
        raise ValueError(f"Expected one isolated results directory in {attempt}")
    report = reports[0]
    subprocess.run(
        [str(args.runtime / "venv/bin/python"), "-B", "-m", "analyzer", str(report / "raw"),
         "--output", str(report / "analysis"), "--require", "trace", "--require", "nixl-payload"],
        cwd=args.tracing, check=True,
    )
    write_json(verified, {
        "routing": policy, "workload": workload, "report": str(report.relative_to(args.campaign)),
        **case_metrics(report, workload, policy),
    })


def summarize(campaign):
    cases = [read_json(path) for path in campaign.glob("*/*/row-*/verified.json")]
    cases.sort(key=lambda case: (case["workload"]["pair_id"], case["workload"]["cohort"], case["routing"]))
    write_json(campaign / "summary.json", {"verified_cases": cases})
    lines = [
        "# Full MT-RAG routing captures", "",
        "| IBM first row | Cohort | Policy | Decoder sequence | NIXL MiB | Shifted Blend handoffs | Earlier equal rows |",
        "| ---: | --- | --- | --- | ---: | ---: | ---: |",
    ]
    for case in cases:
        row = case["workload"]["first_source_row"]
        route = ", ".join(case["decoder_sequence"])
        lines.append(f"| [{row}]({case['report']}/analysis/README.md) | {case['workload']['cohort']} | "
                     f"{case['routing']} | {route} | {case['nixl_bytes'] / 1024**2:.2f} | "
                     f"{case['shifted_blend_handoffs']} | {case['historical_matching_rows']} |")
    lines.extend(["", "Earlier equal rows are historical candidates. Decoder residency and incremental "
                  "DAGKV transfer savings require additional evidence.", ""])
    write_file(campaign / "README.md", "\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("manifest", "runtime", "tracing", "campaign", "l2_root"):
        parser.add_argument(name, type=lambda path: Path(path).expanduser().resolve())
    parser.add_argument("--cohort", choices=("all", *COHORTS), default="all")
    parser.add_argument("--routing", choices=("both", *ROUTES), default="both")
    parser.add_argument("--conversation", type=int, help="Run only the conversation with this first IBM row")
    args = parser.parse_args()
    try:
        job = os.environ.get("SLURM_JOB_ID", "")
        if not job.isdecimal() or socket.gethostname().split(".")[0] != "gpu-grad-01":
            raise ValueError("Run inside the four-GPU Slurm allocation on gpu-grad-01")
        marker = args.runtime / "runtime-ready"
        if not marker.is_file():
            raise ValueError(f"Existing source runtime is missing at {args.runtime}")
        workloads = selected_workloads(args.cohort, args.conversation)
        if not workloads:
            raise ValueError("No frozen conversations match the requested selection")
        routes = ROUTES if args.routing == "both" else (args.routing,)
        identity = {
            "fixture_sha256": workloads[0]["fixture_sha256"],
            "runtime": str(args.runtime), "build_commit": marker.read_text().strip(),
            "l2_root": str(args.l2_root),
            "launcher_commit": commit(Path(__file__).resolve().parent.parent),
            "tracing_commit": commit(args.tracing),
        }
        args.campaign.mkdir(parents=True, exist_ok=True)
        with (args.campaign / ".campaign.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            settings = args.campaign / "campaign.json"
            if settings.exists() and read_json(settings) != identity:
                raise ValueError("Use the original runtime, L2 root, launcher, and trace revision to resume a campaign")
            if not settings.exists():
                write_json(settings, identity)
            for cohort in COHORTS:
                for policy in routes:
                    for workload in workloads:
                        if workload["cohort"] == cohort:
                            run_case(args, job, workload, policy)
                            summarize(args.campaign)
        print(f"Routing campaign summary {args.campaign / 'README.md'}", flush=True)
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Routing campaign stopped: {error}\n")


if __name__ == "__main__":
    main()
