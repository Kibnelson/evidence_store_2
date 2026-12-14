# EvidenceStore 2 upstream PD

This branch is the **NIXL-only** baseline for disaggregated prefill and decode (PD). A prefill worker produces prompt KV and one decode worker pulls it through vLLM's `NixlConnector`. The run uses one GPU per worker. LMCache is pinned for source reference and stays unloaded. [Pinned vLLM NIXL deployment guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md#basic-usage-on-the-same-host)

Both source checkouts match their official upstream commits and trees.

| Component | Checkout | Verified upstream pin |
| --- | --- | --- |
| vLLM | `third_party/checkouts/vllm` | [`b24eda7127a9c5c317f699db3f580135eec7322b`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) |
| LMCache | `third_party/checkouts/lmcache` | [`042d47abdef0d460cf2cb0d5720e8a59280cda8a`](https://github.com/LMCache/LMCache/commit/042d47abdef0d460cf2cb0d5720e8a59280cda8a) |

Initialize and verify the pinned checkouts from this branch.

```sh
git submodule update --init --checkout
git submodule status
git -C third_party/checkouts/vllm status --short
git -C third_party/checkouts/lmcache status --short
```

Each `status --short` command prints nothing when its checkout is clean. The upstream guides cover how to launch vLLM with separate prefill and decode workers and configure the LMCache connector. [vLLM PD guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/disagg_prefill.md) · [LMCache PD guide](https://github.com/LMCache/LMCache/blob/042d47abdef0d460cf2cb0d5720e8a59280cda8a/docs/source/mp/disaggregated_prefill.rst)

## Repository additions

- The Slurm runbook stages the branch and the checksum-verified MT-RAG manifest, builds a job-local Python 3.12 and CUDA 13.2 environment from a scratch clone of vLLM, and checks the installed dependencies.
- It launches two vLLM processes and the upstream vLLM proxy on loopback. It configures NIXL 1.5.2 over UCX and sets the handoff to fail if the decoder cannot load the KV.
- The vLLM and LMCache source trees match the commits above byte-for-byte. The runbook checks their Git tree IDs and clean status before and after execution. [Source integrity rules](AGENTS.md)

## Slurm smoke test

Stage on `gpu-teach-01` and run the smoke test on `gpu-grad-01`. The workspace is `/home/slurm/llminference/$(id -un)/es2-upstream-pd`. The checkout is prepared under `nixl/sources/<commit>/`. The launcher reuses model and package downloads from `common/`, builds under `nixl/jobs/<job>/`, and writes evidence under `nixl/results/<job>/`.

Follow the [MT-RAG runbook](docs/upstream-pd-mtrag-runbook.md) through shared staging, a compatible GPU allocation, and replay. The launcher replays five frozen prompts from one Chat conversation through the native PD proxy. [Launcher](scripts/upstream_pd_smoke.sh)

In the printed results directory, `summary.json` should report five matching prompt token sequences, generated tokens for every turn, and positive decoder NIXL bytes and transfers with zero failures on the cold first turn. `sources-before.txt` and `sources-after.txt` record both clean upstream checkouts.

Bundle checkout, source integrity, command syntax, and smoke-test logic have been checked locally. Live Slurm GPU validation is pending.
