# EvidenceStore 2 upstream PD with shared LMCache MP

This branch runs one prefill worker (P) and one decode worker (D) on two GPUs. Both workers' `LMCacheMPConnector` instances connect to one node-local `lmcache server` and share its CPU cache. The `NixlConnector` in each worker's `MultiConnector` handles the current request's P-to-D KV transfer. [LMCache MP deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/deployment.rst#L121-L127) · [vLLM NIXL guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md)

The shared-server wiring follows LMCache's general MP topology. The LMCache PD guide documents `MultiConnector` with one server per worker and is also the reference for the separate-server topology on `evidence_store_2_upstream_pd_p2p`. [LMCache PD guide](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst#L20-L48)

| Component | Checkout | Verified upstream pin |
| --- | --- | --- |
| vLLM | `third_party/checkouts/vllm` | [`b24eda7127a9c5c317f699db3f580135eec7322b`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) |
| LMCache | `third_party/checkouts/lmcache` | [`bb3d7b6e935ae95811e72adf7741a97e816784b3`](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3) |

This LMCache revision removes the earlier OpenTelemetry upper bounds so the two pinned projects can resolve their declared dependencies together. The runbook verifies the installed environment and both clean source trees. [LMCache upstream dependency change](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3)

- [Slurm smoke test with one MT-RAG conversation](docs/upstream-pd-mtrag-runbook.md)
- [Upstream source integrity rules](AGENTS.md)
