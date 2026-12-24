# EvidenceStore TokenDance

This branch packages the published TokenDance LocalCPU shared-update experiment for one GPU. It includes a CPU trace check and the current CUDA H100 reference profile. The GPU harness tests serial and collective KV recovery, numerical equivalence, and fallback behavior. [Single-GPU runbook](docs/tokendance-1gpu-runbook.md) · [TokenDance paper](https://arxiv.org/pdf/2604.03143)

The pinned knlp, vLLM, and LMCache trees are tracked here. The runbook creates independent local checkouts with detached HEADs at the original commits. The checkouts have their own Git objects and contain no upstream remotes. The scripts in this branch handle source staging and runtime setup. [Source provenance](third_party/UPSTREAM.md)

RTX A5000 qualification and the 1P+3D experiment are subsequent steps.
