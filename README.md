# EvidenceStore 2 upstream PD with shared LMCache MP

This branch runs one prefill worker (P) and one decode worker (D) on two GPUs. Both workers' `LMCacheMPConnector` instances connect to one node-local `lmcache server` and share its CPU cache. The `NixlConnector` in each worker's `MultiConnector` handles the current request's P-to-D KV transfer. [LMCache MP deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/deployment.rst#L121-L127) · [vLLM NIXL guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md)

The shared-server wiring follows LMCache's general MP topology. The LMCache PD guide documents `MultiConnector` with one server per worker and is also the reference for the separate-server topology on `evidence_store_2_upstream_pd_p2p`. [LMCache PD guide](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst#L20-L48)

| Component | Tracked source files | Verified upstream pin |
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
- The launcher sets one loopback gRPC endpoint for both workers, an 8 GiB CPU cache, and 256-token LMCache chunks. It selects CUDA IPC for GPU↔LMCache copies and disables generated-answer offload for the smoke test. NIXL handles the PD handoff.
- The vLLM and LMCache source trees match the commits above byte-for-byte. The launcher checks their Git tree IDs and clean status before and after execution. [Source integrity rules](AGENTS.md)

## Slurm smoke test

Stage on `gpu-teach-01` and run the smoke test on `gpu-grad-01`. The workspace is `/home/slurm/llminference/$(id -un)/es2-upstream-pd`. The checkout is prepared under `mp/sources/<commit>/`. The launcher reuses model and package downloads from `common/`, builds under `mp/jobs/<job>/`, and writes evidence under `mp/results/<job>/`.

Follow the [MT-RAG runbook](docs/upstream-pd-mtrag-runbook.md) through shared staging, a compatible GPU allocation, and replay. The launcher starts fresh processes for each check.

- `cache-probe/summary.json` verifies a store from engine A and a load from the shared server into engine B’s cold GPU. B must report at least 512 LMCache hit tokens, zero GPU prefix hits, and the same generated token IDs as A.
- `pd/summary.json` verifies all five frozen MT-RAG prompts and a positive NIXL transfer with zero failures on the first cold turn.
- `sources-before.txt` and `sources-after.txt` record the verified tracked source snapshots. [Replay and pass checks](scripts/upstream_pd_replay.py)

Bundle checkout, source integrity, command syntax, and smoke-test logic have been checked locally. Live Slurm GPU validation is pending.
