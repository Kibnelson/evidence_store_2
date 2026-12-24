# EvidenceStore 2 upstream PD with per-engine LMCache MP

For the isolated Blend trace experiment, follow the [KV tracing runbook](docs/kv-tracing-runbook.md).

This branch runs one prefill worker (P) and three decode workers (D0–D2). Each worker's `LMCacheMPConnector` connects to its own node-local `lmcache server` with a private 2 GiB DRAM L1. The `NixlConnector` in each worker's `MultiConnector` handles the current request's P-to-D handoff. [Pinned LMCache PD guide](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst#L20-L48) · [vLLM NIXL guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md)

Standalone `vllm-router` routes requests to P and rotates among D0–D2 with `--policy round_robin`. The published NIXL-only, shared MP, and P2P benchmark runs used vLLM's earlier example proxy. [vLLM Router PD guide](https://github.com/vllm-project/router#prefill-decode-disaggregation) · [Published benchmark reports](docs/upstream-pd-mtrag-runbook.md#published-reports)

This branch adds an opt-in experiment that loads matching non-prefix KV in bulk from MP and selectively recomputes tokens on P. The default launcher uses the prefix path. The Blend review describes the code ported from the earlier Full Blend run, the new MP integration, and the GPU smoke evidence. [Bulk MP and in-process Blend](docs/mp-bulk-blend-review.md)

## Storage modes

Set `ES2_PD_STORAGE_MODE` before running the storage smoke and sweep. All modes use the same four server processes and 8 GiB total DRAM. [Run commands](docs/upstream-pd-mtrag-runbook.md#storage-only-smoke)

| Mode | Filesystem L2 |
| --- | --- |
| `memory` (default) | DRAM L1 only |
| `independent-l2` | One private L2 directory per server under the shared mount |
| `shared-l2` | One common L2 directory that all four servers can read and write |

LMCache uses its upstream `fs` adapter for L2. With shared L2, a server can restore KV that another server wrote to the common directory. Each server uses a separate temporary write directory before it publishes a file by atomic rename. The KV files reside on the shared filesystem and the server may use the operating system's page cache. [Pinned LMCache filesystem L2 guide](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/l2_storage/fs.rst)

**GPU validation.** Job 33018 passed the `memory` smoke and all three cohorts. The GPU smoke for each new L2 mode is pending. [Job 33018 report](https://github.com/Kibnelson/evidence_store_2/blob/b32517d5359882812960f8b5cdb89df920591eb4/reports/upstream-pd/mp-per-engine-1p3d-33018/README.md)

| Component | Tracked source files | Verified upstream pin |
| --- | --- | --- |
| vLLM | `third_party/checkouts/vllm` | [`b24eda7127a9c5c317f699db3f580135eec7322b`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) |
| LMCache | `third_party/checkouts/lmcache` | [`bb3d7b6e935ae95811e72adf7741a97e816784b3`](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3) |

## Source snapshots

Git tracks the complete vLLM and LMCache source trees in this project. A project clone includes both trees and the frozen MT-RAG workloads. The upstream URLs, commits, and tree IDs are recorded as provenance. [Upstream source provenance](third_party/UPSTREAM.md)

For an optional source audit, verify the tracked snapshots from a clean project checkout.

```bash
bash scripts/upstream_pd_sources.sh verify
```

The build uses the tracked source directories inside one disposable EvidenceStore clone. The original upstream commits and tree IDs are recorded in the build receipt. Use a separate project branch for experimental source edits. [Source integrity rules](AGENTS.md)

## Repository additions

- The build script compiles vLLM and LMCache from their tracked sources in a job-local Python 3.12 and CUDA 13.2 environment. It installs the upstream `vllm-router==0.1.17` package in that environment and runs `uv pip check`. The LMCache pin includes an official upstream change that lifts the OpenTelemetry version caps. [Build script](scripts/upstream_pd_build.sh) · [LMCache upstream dependency change](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3)
- The launcher sets one loopback gRPC endpoint and one HTTP metrics endpoint per cache server. It configures 256-token chunks, L1 LRU eviction, GPU↔LMCache copies over CUDA IPC, prompt-only offload, and the selected L2 paths. Filesystem L2 sharing works directly through the common directory. [Launcher](scripts/upstream_pd_smoke.sh)
- The vLLM and LMCache source trees match the commits above byte-for-byte. The optional source audit checks their Git tree IDs and clean working files. [Source integrity rules](AGENTS.md)

## Slurm smoke test

Run on `gpu-grad-01` with four allocated GPUs and `ES2_PD_DECODERS=3`. The Blend checkout, source build, and virtual environment live under `/home/slurm/llminference/$(id -un)/es2-upstream-pd/mp-per-engine/blend-runtime/<job>/`. Model and package downloads are shared in `common/`. The launcher writes reports under `mp-per-engine/results/<job>/` and uses local `/tmp` for short serving IPC paths.

Follow Steps 1–5 for a fresh build and the matched prefix and Blend test in memory mode. If you want to run the prefix storage sweep afterward, use the same runtime. Each attempt starts fresh workers, cache servers, and a router. The L2 smoke also tests a disk store and GPU restore with a separate salted prompt after the measured replay. [MT-RAG runbook](docs/upstream-pd-mtrag-runbook.md)

- `pd/topology.tsv` and the four `pd/cache-*-status.json` files verify that each worker has a distinct, healthy 2 GiB L1 endpoint. `pd/storage.json` records the mode and L2 adapter and path for each server.
- `pd/summary.json` verifies the prompts and records completed requests, NIXL transfers, bytes, and failures for D0–D2. For L2 modes, `pd/l2-probe/summary.json` contains the separate store and restore check.
- `pd/router.json` records the router version and routing configuration. `pd/router.log` contains router startup and runtime logs.
- `build-receipt.json` records deployment `mp_per_engine` and the installed router version. `packages.txt` captures installed package versions. The source and launcher receipts identify the project commits and pinned upstream trees.

Step 6 replays 5, 10, and 20 concurrent conversations in the selected mode. The report combines native queue and GPU KV metrics with lookup, CPU store, and GPU restore evidence for all four LMCache servers. The L2 reports add filesystem I/O counters and the final on-disk footprint. [Concurrent replay and reporting](docs/upstream-pd-mtrag-runbook.md#6-run-5-10-and-20-concurrent-conversations) · [Storage comparison](docs/upstream-pd-mtrag-runbook.md#7-review-the-results)

Step 8 publishes the completed 1P+3D report and checksummed smoke and sweep evidence to a job-specific results branch. Verify the GitHub readback before reclaiming the job files. [Publish and verify the report](docs/upstream-pd-mtrag-runbook.md#8-publish-the-report-to-github-and-verify-a-fresh-pull)
