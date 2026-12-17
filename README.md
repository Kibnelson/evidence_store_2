# EvidenceStore 2 upstream PD

This branch is the **NIXL-only** baseline for disaggregated prefill and decode (PD). A prefill worker produces prompt KV and one decode worker pulls it through vLLM's `NixlConnector`. The run uses one GPU per worker. LMCache is pinned for source reference and stays unloaded. [Pinned vLLM NIXL deployment guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md#basic-usage-on-the-same-host)

| Component | Tracked source files | Verified upstream pin |
| --- | --- | --- |
| vLLM | `third_party/checkouts/vllm` | [`b24eda7127a9c5c317f699db3f580135eec7322b`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) |
| LMCache | `third_party/checkouts/lmcache` | [`042d47abdef0d460cf2cb0d5720e8a59280cda8a`](https://github.com/LMCache/LMCache/commit/042d47abdef0d460cf2cb0d5720e8a59280cda8a) |

## Source snapshots

Git tracks the complete vLLM and LMCache source trees in this project. A project clone includes both trees and the frozen MT-RAG workloads. The upstream URLs, commits, and tree IDs are recorded as provenance. [Upstream source provenance](third_party/UPSTREAM.md)

For an optional source audit, verify the tracked snapshots from a clean project checkout.

```bash
bash scripts/upstream_pd_sources.sh verify
```

The build uses the tracked source directories inside one disposable EvidenceStore clone. The original upstream commits and tree IDs are recorded in the build receipt. Use a separate project branch for experimental source edits. [Source integrity rules](AGENTS.md)

## Repository additions

- The build script compiles vLLM from its tracked source in a job-local Python 3.12 and CUDA 13.2 environment and checks the installed dependencies. [Build script](scripts/upstream_pd_build.sh)
- The smoke launcher starts two vLLM processes and the upstream vLLM proxy on loopback. It configures NIXL 1.5.2 over UCX and sets the handoff to fail if the decoder cannot load the KV.
- The vLLM and LMCache source trees match the commits above byte-for-byte. The optional source audit checks their Git tree IDs and clean working files. [Source integrity rules](AGENTS.md)

## Slurm smoke test

Run on `gpu-grad-01` with two allocated GPUs. The one EvidenceStore checkout and its runtime live under `/tmp/$(id -un)/es2-upstream-pd/<job>/nixl`. Model and package downloads are shared in `/home/slurm/llminference/$(id -un)/es2-upstream-pd/common/`. Attempt logs and metrics go under `nixl/results/<job>/` on that shared mount.

The [MT-RAG runbook](docs/upstream-pd-mtrag-runbook.md) builds the runtime first and then runs a fixed five-turn Chat conversation in the same allocation. The serial replay supports checkpoints at 5, 10, 15, and 20 distinct conversations. The concurrent sweep starts 5, 10, 20, or 25 conversations together per load level and captures the native vLLM metrics from both workers.

The four-GPU baseline uses one prefill worker and three round-robin decoders. It runs the five-turn smoke before the matched 5-, 10-, and 20-conversation loads and records NIXL transfers and completed requests for each decoder. [Four-GPU runbook](docs/upstream-pd-mtrag-runbook.md#8-run-nixl-with-one-prefill-and-three-decode-workers)

In the printed results directory, `summary.json` should report five matching prompt token sequences, generated tokens for every turn, and positive decoder NIXL bytes and transfers with zero failures on the cold first turn. `build-receipt.json`, `source-commit.txt`, `launcher-commit.txt`, and `upstream-pins.tsv` record the runtime and source revisions.

Slurm job `31883` passed all five smoke turns with a source build and the NVRTC and FlashInfer linker settings that the current launchers supply.
