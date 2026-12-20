# EvidenceStore 2 upstream PD with per-engine LMCache MP

This branch runs one prefill worker (P) and three decode workers (D0–D2). Each worker's `LMCacheMPConnector` connects to its own node-local `lmcache server` with a 2 GiB RAM cache. There are four separate servers, and each worker reuses KV from its own server across requests. The `NixlConnector` in each worker's `MultiConnector` handles the current request's P-to-D handoff. [Pinned LMCache PD guide](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst#L20-L48) · [vLLM NIXL guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md)

Standalone `vllm-router` routes requests to P and rotates among D0–D2 with `--policy round_robin`. The four caches provide 8 GiB total host RAM. The published NIXL-only, shared MP, and P2P benchmark runs used vLLM's earlier example proxy. [vLLM Router PD guide](https://github.com/vllm-project/router#prefill-decode-disaggregation) · [Published benchmark reports](docs/upstream-pd-mtrag-runbook.md#published-reports)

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
- The launcher sets one loopback gRPC endpoint and one HTTP metrics endpoint per cache server. It configures 256-token chunks, LRU eviction, GPU↔LMCache copies over CUDA IPC, and prompt-only offload. Each server has zero L2 adapters. The topology has no coordinator or P2P links. [Launcher](scripts/upstream_pd_smoke.sh)
- The vLLM and LMCache source trees match the commits above byte-for-byte. The optional source audit checks their Git tree IDs and clean working files. [Source integrity rules](AGENTS.md)

## Slurm smoke test

Run on `gpu-grad-01` with four allocated GPUs and `ES2_PD_DECODERS=3`. The EvidenceStore checkout and its runtime live under `/tmp/$(id -un)/es2-upstream-pd/<job>/mp-per-engine`. Model and package downloads are shared in `/home/slurm/llminference/$(id -un)/es2-upstream-pd/common/`. Temporary build files and results go under `mp-per-engine/build-tmp/<job>/` and `mp-per-engine/results/<job>/` on that shared mount.

The runbook builds the runtime, then runs a fixed five-turn MT-RAG Chat conversation in the same allocation. Each smoke and sweep attempt starts fresh workers, cache servers, and a router. [MT-RAG runbook](docs/upstream-pd-mtrag-runbook.md)

- `pd/topology.tsv` and the four `pd/cache-*-status.json` files verify that each worker has a distinct, healthy 2 GiB cache endpoint.
- `pd/summary.json` verifies all five frozen prompts and records completed requests, NIXL transfers, bytes, and failures for D0–D2. Direct reuse from another worker's private CPU cache is unavailable in this deployment.
- `pd/router.json` records the router version and routing configuration. `pd/router.log` contains router startup and runtime logs.
- `build-receipt.json` records deployment `mp_per_engine` and the installed router version. `packages.txt` captures installed package versions. The source and launcher receipts identify the project commits and pinned upstream trees.

Step 6 replays 5, 10, and 20 concurrent conversations. The report combines native queue and GPU KV metrics with lookup, CPU store, and GPU restore evidence for all four LMCache servers. [Concurrent replay and reporting](docs/upstream-pd-mtrag-runbook.md#6-run-5-10-and-20-concurrent-conversations)

Step 8 publishes the completed 1P+3D report and checksummed smoke and sweep evidence to a job-specific results branch. Verify the GitHub readback before reclaiming the job files. [Publish and verify the report](docs/upstream-pd-mtrag-runbook.md#8-publish-the-report-to-github-and-verify-a-fresh-pull)
