# EvidenceStore TokenDance

Run TokenDance on one RTX A5000 on `gpu-grad-01` with the frozen GenerativeAgents Smallville workload. The experiment compares serial and collective KV recovery and measures offline Master–Mirror storage from the saved tensors. [GenerativeAgents runbook](docs/tokendance-generative-agents-runbook.md) · [TokenDance paper](https://arxiv.org/pdf/2604.03143)

EvidenceStore tracks the pinned knlp, vLLM, and LMCache source trees. The launcher recreates them as independent, detached checkouts with their own Git objects. [Source provenance](third_party/UPSTREAM.md) · [Workload provenance](workloads/tokendance-generative-agents/provenance.json)

The Smallville recovery comparison passed. The full eight-case replay stopped on a mixed-partition token mismatch. [Observed GenerativeAgents results](docs/tokendance-generative-agents-runbook.md#observed-generativeagents-results)
