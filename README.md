# EvidenceStore 2 upstream PD

This branch is the **NIXL-only** baseline for disaggregated prefill and decode (PD). One prefill worker produces prompt KV, and the selected decode worker pulls it through vLLM's `NixlConnector`. Each worker uses one GPU. [Pinned vLLM NIXL deployment guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md#basic-usage-on-the-same-host)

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

- The build script compiles vLLM from its tracked source in a job-local Python 3.12 and CUDA 13.2 environment, installs the `vllm-router==0.1.17` wheel, and checks the installed dependencies. [Build script](scripts/upstream_pd_build.sh)
- The smoke launcher starts one prefill process, the requested decode processes, and the standalone vLLM Router on loopback. It waits for every worker to be healthy and uses `--policy round_robin` for decode. It configures NIXL 1.5.2 over UCX and sets the handoff to fail if a decoder cannot load the KV.
- The vLLM and LMCache source trees match the commits above byte-for-byte. The optional source audit checks their Git tree IDs and clean working files. [Source integrity rules](AGENTS.md)

## Slurm smoke test

The four-GPU baseline uses one prefill worker and three round-robin decoders on `gpu-grad-01`. Start at Step 1 for the allocation, Git checkout, workload staging, source build, smoke, and the matched 5-, 10-, and 20-conversation loads. [Four-GPU runbook](docs/upstream-pd-mtrag-runbook.md#1-allocate-four-gpus-for-nixl)

The checkout and runtime live under `/tmp/$(id -un)/es2-upstream-pd/<job>/nixl`. The shared mount keeps model and package downloads in `common/` and attempts in `nixl/results/<job>/` under `/home/slurm/llminference/$(id -un)/es2-upstream-pd/`.

Each four-GPU attempt writes `pd/summary.json` with verified turns, NIXL transfers, and completions for each decoder. `pd/router.json` records the router release, launch arguments, and worker readiness. `build-receipt.json`, `source-commit.txt`, `launcher-commit.txt`, and `upstream-pins.tsv` record the runtime and source revisions.

The two-GPU workflow also supports serial checkpoints and concurrent cohorts. Slurm job `31883` passed its five-turn smoke with the source build, the NVRTC and FlashInfer linker settings, and vLLM's example proxy. [Two-GPU instructions](docs/upstream-pd-mtrag-runbook.md#1-prefill-and-1-decoder)
