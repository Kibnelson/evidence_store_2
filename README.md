# EvidenceStore 2 upstream PD with LMCache P2P

Run one vLLM prefill worker and one decode worker on two GPUs. Each worker connects through `LMCacheMPConnector` to its own LMCache server. The two servers register with one coordinator and can read matching KV from each other's CPU cache. vLLM's `NixlConnector` handles the current request's direct prefill-to-decode handoff. [Upstream PD deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst) · [Upstream P2P setup](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/p2p.rst)

| Component | Tracked source files | Upstream commit |
| --- | --- | --- |
| vLLM | `third_party/checkouts/vllm` | [`b24eda7127a9c5c317f699db3f580135eec7322b`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) |
| LMCache | `third_party/checkouts/lmcache` | [`bb3d7b6e935ae95811e72adf7741a97e816784b3`](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3) |

## Source snapshots

Git tracks the complete vLLM and LMCache source trees in this project. A project clone or bundle checkout includes both trees. The upstream URLs, commits, and tree IDs are recorded as provenance. [Upstream source provenance](third_party/UPSTREAM.md)

For an optional source audit, verify the tracked snapshots from a clean project checkout.

```bash
bash scripts/upstream_pd_sources.sh verify
```

The build uses the tracked source directories inside one disposable EvidenceStore clone. The original upstream commits and tree IDs are recorded in the build receipt. Use a separate project branch for experimental source edits. [Source integrity rules](AGENTS.md)

## Repository additions

- The build script compiles vLLM and LMCache from their tracked sources in a job-local Python 3.12 and CUDA 13.2 environment and runs `uv pip check`. The LMCache pin includes an official upstream change that lifts the OpenTelemetry version caps. [Build script](scripts/upstream_pd_build.sh) · [LMCache upstream dependency change](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3)
- The P2P helper starts one coordinator and two loopback LMCache servers with distinct gRPC and peer ports. Each server has a 4 GiB CPU cache and uses 256-token chunks. The launcher selects CUDA IPC for local GPU↔LMCache copies and disables generated-answer offload. [P2P helper](scripts/upstream_pd_p2p.sh)
- The vLLM and LMCache source trees match the commits above byte-for-byte. The optional source audit checks their Git tree IDs and clean working files. [Source integrity rules](AGENTS.md)

## Slurm smoke test

Run on `gpu-grad-01` with two allocated GPUs. The one EvidenceStore checkout and its runtime live under `/tmp/$(id -un)/es2-upstream-pd/<job>/p2p`. Model and package downloads are shared in `/home/slurm/llminference/$(id -un)/es2-upstream-pd/common/`. Attempt logs and metrics go under `p2p/results/<job>/` on that shared mount.

The [MT-RAG runbook](docs/upstream-pd-mtrag-runbook.md) builds the runtime first and then runs a fixed five-turn Chat conversation in the same allocation. The peer check verifies reuse over localhost on one node.

- `cache-probe/summary.json` verifies a cold peer hit. The two servers must register and discover each other. Engine B must report at least 512 LMCache hit tokens and zero GPU prefix hits, with chunks read from the peer and loaded into B’s GPU. A and B must generate the same token IDs.
- `pd/summary.json` verifies all five frozen MT-RAG prompts and a positive NIXL transfer with zero failures on the first cold turn. The launcher starts fresh workers and cache servers for this phase.
- `build-receipt.json`, `source-commit.txt`, and `upstream-pins.tsv` record the runtime and the source revisions. [Replay and pass checks](scripts/upstream_pd_replay.py)

The source build completed in job `31960`. Job `32099` reused it on the same node and passed the P2P probe and all five PD turns. Decode restored two peer chunks covering 512 tokens into its cold GPU. The five-turn PD phase recorded five NIXL transfers with zero failures.

Step 6 replays 5, 10, and 20 concurrent conversations with the same worker count and prompts used for NIXL-only and shared MP. It collects native metrics from both LMCache servers and both vLLM workers. [Concurrent P2P replay and reporting](docs/upstream-pd-mtrag-runbook.md#6-run-5-10-and-20-concurrent-conversations)

Job `32099` passed all three load levels. D staged peer KV in CPU memory at every level, and direct NIXL byte totals matched the earlier 1P + 1D runs exactly. [P2P, shared MP, and NIXL-only results](reports/upstream-pd/p2p-concurrent-32099/README.md)

Step 8 runs one prefill worker and three decode workers on four GPUs, with round-robin decode routing and four 2 GiB CPU caches. The smoke and concurrent sweeps record native request completions and NIXL transfers for each decoder. [Four-GPU P2P runbook](docs/upstream-pd-mtrag-runbook.md#8-run-p2p-with-one-prefill-and-three-decode-workers)
