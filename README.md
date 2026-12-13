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

## Runbook

- [Run one MT-RAG conversation through upstream PD on Slurm](docs/upstream-pd-mtrag-runbook.md). The smoke test uses vLLM’s native NIXL handoff with one prefill GPU and one decode GPU.
- [Source integrity rules](AGENTS.md). Keep both upstream checkouts at their verified commits and build in scratch.
