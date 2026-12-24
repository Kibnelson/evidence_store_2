# EvidenceStore TokenDance

This branch packages the published TokenDance LocalCPU shared-update experiment for one GPU. It includes a CPU trace check, an RTX A5000 qualification for `gpu-grad-01`, and the published H100 profile. The GPU harness tests serial and collective KV recovery, numerical equivalence, and fallback behavior. [Single-GPU runbook](docs/tokendance-1gpu-runbook.md) · [TokenDance paper](https://arxiv.org/pdf/2604.03143)

The pinned knlp, vLLM, and LMCache trees are tracked here. The runbook creates independent local checkouts with detached HEADs at the original commits. The checkouts have their own Git objects and contain no upstream remotes. The scripts in this branch handle source staging and runtime setup. [Source provenance](third_party/UPSTREAM.md)

The eight-case synthetic correctness suite passed on one RTX A5000 on `gpu-grad-01`. The 1P+3D experiment is a subsequent step. [RTX A5000 result](docs/tokendance-1gpu-runbook.md#verified-rtx-a5000-result) · [GenerativeAgents workload runbook](docs/tokendance-generative-agents-runbook.md)
