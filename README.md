# EvidenceStore 2 upstream PD with LMCache P2P

Run one vLLM prefill worker and one decode worker on two GPUs. Each worker connects through `LMCacheMPConnector` to its own LMCache server. The two servers register with one coordinator and can read matching KV from each other's CPU cache. vLLM's `NixlConnector` handles the current request's direct prefill-to-decode handoff. [Upstream PD deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst) · [Upstream P2P setup](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/p2p.rst)

| Component | Tracked source files | Upstream commit |
| --- | --- | --- |
| vLLM | `third_party/checkouts/vllm` | [`b24eda7127a9c5c317f699db3f580135eec7322b`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) |
| LMCache | `third_party/checkouts/lmcache` | [`bb3d7b6e935ae95811e72adf7741a97e816784b3`](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3) |

## Source snapshots

Git tracks the complete vLLM and LMCache source trees in this project. A project clone or bundle checkout includes both trees. The upstream URLs, commits, and tree IDs are recorded as provenance. [Upstream source provenance](third_party/UPSTREAM.md)

Verify the tracked source snapshots from the project root.

```bash
bash scripts/upstream_pd_sources.sh verify
```

The build helper reconstructs detached scratch checkouts at the exact upstream commits. Each scratch checkout has an empty Git remote list. Use a separate project branch for any edits to the tracked source files. [Source integrity rules](AGENTS.md)

## Repository additions

- The Slurm launcher builds a job-local Python 3.12 and CUDA 13.2 environment from detached scratch checkouts of the pinned sources and runs `uv pip check`. The LMCache pin includes an official upstream change that lifts the OpenTelemetry version caps. [Launcher](scripts/upstream_pd_smoke.sh) · [LMCache upstream dependency change](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3)
- The P2P helper starts one coordinator and two loopback LMCache servers with distinct gRPC and peer ports. Each server has a 4 GiB CPU cache and uses 256-token chunks. The launcher selects CUDA IPC for local GPU↔LMCache copies and disables generated-answer offload. [P2P helper](scripts/upstream_pd_p2p.sh)
- The vLLM and LMCache source trees match the commits above byte-for-byte. The launcher checks their Git tree IDs and clean status before and after execution. [Source integrity rules](AGENTS.md)

## Slurm smoke test

Stage on `gpu-teach-01` and run the smoke test on `gpu-grad-01`. The workspace is `/home/slurm/llminference/$(id -un)/es2-upstream-pd`. The checkout is prepared under `p2p/sources/<commit>/`. The launcher reuses model and package downloads from `common/`, builds under `p2p/jobs/<job>/`, and writes evidence under `p2p/results/<job>/`.

Follow the [MT-RAG runbook](docs/upstream-pd-mtrag-runbook.md) through shared staging, a compatible GPU allocation, and replay. The peer check verifies functional reuse over localhost on one node.

- `cache-probe/summary.json` verifies a cold peer hit. The two servers must register and discover each other. Engine B must report at least 512 LMCache hit tokens and zero GPU prefix hits, with chunks read from the peer and loaded into B’s GPU. A and B must generate the same token IDs.
- `pd/summary.json` verifies all five frozen MT-RAG prompts and a positive NIXL transfer with zero failures on the first cold turn. The launcher starts fresh workers and cache servers for this phase.
- `sources-before.txt` and `sources-after.txt` record the verified tracked source snapshots. [Replay and pass checks](scripts/upstream_pd_replay.py)

Bundle checkout, source integrity, command syntax, and smoke-test logic have been checked locally. Live Slurm GPU validation is pending.
