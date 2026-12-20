# EvidenceStore 2 upstream PD with shared LMCache MP

This branch runs one prefill worker (P) and one or three decode workers. The workers' `LMCacheMPConnector` instances connect to one node-local `lmcache server` and share its 8 GiB CPU cache. The `NixlConnector` in each worker's `MultiConnector` handles the current request's P-to-D KV transfer. [LMCache MP deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/deployment.rst#L121-L127) · [vLLM NIXL guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md)

The shared-server wiring follows LMCache's general MP topology. The LMCache PD guide documents `MultiConnector` with one server per worker and is also the reference for the separate-server topology on `evidence_store_2_upstream_pd_p2p`. [LMCache PD guide](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst#L20-L48)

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

- The build script compiles vLLM and LMCache from their tracked sources in a job-local Python 3.12 and CUDA 13.2 environment, installs the `vllm-router==0.1.17` wheel, and runs `uv pip check`. The LMCache pin includes an official upstream change that lifts the OpenTelemetry version caps. [Build script](scripts/upstream_pd_build.sh) · [vLLM Router release](https://github.com/vllm-project/router/releases/tag/v0.1.17)
- The launcher sets one loopback gRPC endpoint for all workers, an 8 GiB CPU cache, and 256-token LMCache chunks. It selects CUDA IPC for GPU↔LMCache copies and disables generated-answer offload for the smoke test. Standalone vLLM Router dispatches requests in PD mode with explicit `--policy round_robin`. NIXL handles the PD handoff.
- The vLLM and LMCache source trees match the commits above byte-for-byte. The optional source audit checks their Git tree IDs and clean working files. [Source integrity rules](AGENTS.md)

## Slurm smoke test

Run on `gpu-grad-01` with four allocated GPUs and `ES2_PD_DECODERS=3` for 1P+3D. The two-GPU deployment uses `ES2_PD_DECODERS=1`. The EvidenceStore checkout and its runtime live under `/tmp/$(id -un)/es2-upstream-pd/<job>/mp`. Model and package downloads are shared in `/home/slurm/llminference/$(id -un)/es2-upstream-pd/common/`. Temporary build intermediates go under `mp/build-tmp/<job>/` and results go under `mp/results/<job>/` on that shared mount.

The [MT-RAG runbook](docs/upstream-pd-mtrag-runbook.md) builds the runtime first and then runs a fixed five-turn Chat conversation in the same allocation. The launcher starts fresh processes for each check.

- `cache-probe/summary.json` verifies a store from engine A and a load from the shared server into engine B’s cold GPU. B must report at least 512 LMCache hit tokens, zero GPU prefix hits, and the same generated token IDs as A.
- `pd/summary.json` verifies all five frozen MT-RAG prompts and positive NIXL transfers with zero failures. For 1P+3D, it records completed requests and NIXL traffic for D0, D1, and D2.
- `pd/router.json` records the router version, arguments, and worker readiness. `build-receipt.json`, `source-commit.txt`, and `upstream-pins.tsv` record the runtime and source revisions. [Replay and pass checks](scripts/upstream_pd_replay.py)

The source build and both smoke checks passed on `gpu-grad-01` in job `31926`, which used vLLM's example proxy. The cache probe restored 512 tokens in two chunks into the cold decode GPU. The five-turn PD replay recorded five NIXL transfers with zero failures.

Step 6 of the runbook replays 5, 10, and 20 concurrent conversations. The report combines native queue and GPU KV metrics with shared LMCache lookup, CPU store, and GPU restore evidence. It can also compare against the matching NIXL-only cohort. [Concurrent replay and reporting](docs/upstream-pd-mtrag-runbook.md#6-run-5-10-and-20-concurrent-conversations)

Step 8 publishes the completed 1P+3D report, smoke probe, and checksummed raw evidence to a job-specific results branch. Verify the GitHub readback before reclaiming the job files. [Publish and verify the report](docs/upstream-pd-mtrag-runbook.md#8-publish-the-report-to-github-and-verify-a-fresh-pull)

Job `31926` completed all three load levels. The shared cache found CPU matches at each level and recorded zero GPU restores during concurrent PD. [Shared MP and NIXL-only results](reports/upstream-pd/mp-concurrent-31926/README.md)
