# EvidenceStore 2 upstream PD with LMCache P2P

Run one vLLM prefill worker and one decode worker on two GPUs. Each worker connects through `LMCacheMPConnector` to its own LMCache server. The two servers register with one coordinator and can read matching KV from each other's CPU cache. vLLM's `NixlConnector` handles the current request's direct prefill-to-decode handoff. [Upstream PD deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst) · [Upstream P2P setup](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/p2p.rst)

| Component | Checkout | Upstream commit |
| --- | --- | --- |
| vLLM | `third_party/checkouts/vllm` | [`b24eda7127a9c5c317f699db3f580135eec7322b`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) |
| LMCache | `third_party/checkouts/lmcache` | [`bb3d7b6e935ae95811e72adf7741a97e816784b3`](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3) |

The LMCache pin includes the upstream change that allows the OpenTelemetry versions required by the pinned vLLM. The runbook verifies both Git trees before and after the test. It builds from scratch copies and uses the upstream connectors and proxy. [Source integrity rules](AGENTS.md) · [Upstream dependency change](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3)

Follow the [two-GPU Slurm runbook](docs/upstream-pd-mtrag-runbook.md) to verify both a cold LMCache peer read and the five-turn NIXL PD replay.
