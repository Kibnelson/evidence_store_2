# EvidenceStore 2 upstream PD with LMCache P2P

Run one vLLM prefill worker with one or three decode workers. Each worker connects through `LMCacheMPConnector` to its own LMCache server. The servers register with one coordinator and can read matching KV from their peers' CPU caches. vLLM's `NixlConnector` handles the current request's direct prefill-to-decode handoff. [Upstream PD deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst) · [Upstream P2P setup](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/p2p.rst)

| Component | Tracked source files | Upstream commit |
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

## Upstream PD runtime and EvidenceStore configuration

| Area | Upstream implementation | EvidenceStore configuration |
| --- | --- | --- |
| PD handoff and routing | vLLM's scheduler, `MultiConnector`, `NixlConnector`, and standalone vLLM Router | Starts workers under Slurm and assigns GPUs and loopback ports. Uses `vllm-router==0.1.17` with explicit `--policy round_robin`. The concurrent replay uses a 4,096-token context, a 0.90 GPU memory setting, prefix caching, eager execution, and the default scheduler limits. [Pinned router](https://github.com/vllm-project/router/tree/v0.1.17) · [Launcher](scripts/upstream_pd_smoke.sh) |
| Cache and peer reads | LMCache's `LMCacheMPConnector`, server, coordinator, and P2P read path | Starts one cache per worker and checks peer discovery. Sets an 8 GiB total budget, 256-token chunks, LRU, and CUDA IPC. Enables prompt KV caching and disables generated-answer offload. [Cache launcher](scripts/upstream_pd_p2p.sh) |
| Build and startup | Pinned vLLM and LMCache source and installed CUDA and NIXL dependencies | Builds in a job-local Python environment and supplies CUDA library paths. Four-GPU startup uses serial tokenization and one thread each for Rayon, OpenMP, MKL, and OpenBLAS by default and disables optional vLLM usage reporting. [Build script](scripts/upstream_pd_build.sh) · [Launcher](scripts/upstream_pd_smoke.sh) |
| Replay and evidence | vLLM completion API and native vLLM, NIXL, and LMCache counters | Replays frozen MT-RAG prompts, checks returned token IDs, samples the native Prometheus endpoints, and generates the comparison report. [Replay client](scripts/upstream_pd_p2p_load.py) · [Report generator](scripts/upstream_pd_p2p_report.py) |

The pinned vLLM and LMCache source trees match upstream byte for byte in the job `31960` runtime source commit, the four-GPU launcher commit `aa0a288`, and the current branch. Attempts save the upstream tree IDs, runtime source commit, and launcher commit in `upstream-pins.tsv`, `source-commit.txt`, and `launcher-commit.txt`. [Source integrity rules](AGENTS.md)

## Slurm smoke test

Use four GPUs on `gpu-grad-01` for the 1P+3D baseline. The EvidenceStore checkout and its runtime live under `/tmp/$(id -un)/es2-upstream-pd/<job>/p2p`. The shared mount at `/home/slurm/llminference/$(id -un)/es2-upstream-pd/` holds model and package downloads, `p2p/build-tmp/<job>/`, and `p2p/results/<job>/`. [Start at Step 1](docs/upstream-pd-mtrag-runbook.md#1-allocate-four-gpus-for-lmcache-p2p)

The [MT-RAG runbook](docs/upstream-pd-mtrag-runbook.md) builds the runtime first and then runs a fixed five-turn Chat conversation in the same allocation. The peer check verifies reuse over localhost on one node.

- `cache-probe/summary.json` verifies a cold peer hit after the servers register and discover each other. D0 must report at least 512 LMCache hit tokens and zero GPU prefix hits, with chunks read from P's cache and loaded into D0's GPU. P and D0 must generate the same token IDs.
- `pd/summary.json` verifies all five frozen MT-RAG prompts. The 1P+3D smoke records positive NIXL transfers and a 2 / 2 / 1 completion split across the three decoders with zero failures. It starts fresh workers and caches, then waits for all four workers to be healthy on the router. `pd/router.json` and `pd/router.log` record the router configuration, readiness, and logs.
- `build-receipt.json`, `source-commit.txt`, and `upstream-pins.tsv` record the runtime and the source revisions. [Replay and pass checks](scripts/upstream_pd_replay.py)

The historical P2P jobs below used vLLM's example proxy. The source build completed in job `31960`. Job `32099` reused it on the same node and passed the P2P probe and all five PD turns. Decode restored two peer chunks covering 512 tokens into its cold GPU. The five-turn PD phase recorded five NIXL transfers with zero failures.

Step 6 replays 5, 10, and 20 concurrent conversations with the same worker count and prompts used for NIXL-only and shared MP. It collects native metrics from each LMCache server and vLLM worker. [Concurrent P2P replay and reporting](docs/upstream-pd-mtrag-runbook.md#6-run-5-10-and-20-concurrent-conversations)

Job `32099` passed all three load levels. D staged peer KV in CPU memory at every level, and direct NIXL byte totals matched the earlier 1P + 1D runs exactly. [P2P, shared MP, and NIXL-only results](reports/upstream-pd/p2p-concurrent-32099/README.md)

Step 8 publishes the 1P+3D report and checksummed raw archive to a job-specific results branch. After GitHub readback, Step 9 reclaims the job files and Step 10 compares the three published branch runs. The runbook also gives commands for the earlier 1P+1D topology. [Publish and verify](docs/upstream-pd-mtrag-runbook.md#8-publish-the-report-to-github-and-verify-a-fresh-pull) · [Two-GPU instructions](docs/upstream-pd-mtrag-runbook.md#1-prefill-and-1-decoder)
