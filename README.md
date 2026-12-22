# EvidenceStore colocated CacheBlend

Branch `evidence_store_2_upstream_pd_naive_blend` runs one complete vLLM model replica per GPU. Each `TP=1` worker owns a 2 GiB in-process LMCache in host RAM and performs its own CacheBlend, prefill, and decode. vLLM Router sends requests to the workers over HTTP using round robin. The runtime needs neither a separate LMCache server nor a NIXL handoff.

| GPU allocation | Deployment |
| --- | --- |
| 4 GPUs | Four independent workers behind the same router. The smoke checks round-robin routing and CacheBlend on every worker. |
| 1 GPU | One worker behind the router. The smoke checks CacheBlend and serving on that worker. |

EvidenceStore tracks the official vLLM, LMCache Core, and LMCache InProcess source trees. The project-owned worker adapter registers the model, adapts the standard RoPE call, and copies packed NHD pages into and out of the layerwise engine's separate K and V buffers. LMCache's upstream layerwise engine handles lookup and selective recomputation. The build installs vLLM Router `0.1.17` as a pinned dependency. [Source receipts](third_party/UPSTREAM.md) · [Upstream InProcess example](https://github.com/LMCache/LMCache_inprocess/blob/ad47085138cc38cdb67bffb88234ce8fdda9d8b3/examples/inprocess/blend/README.md)

A project connector adapts the pinned vLLM scheduler's metadata to the upstream InProcess adapter. vLLM reports resumed requests as new entries and keeps continuing requests in the cached batch. [Scheduler adapter](es2_naive_blend/connector.py)

Choose either allocation path in the colocated runbook. [Four GPUs](docs/upstream-pd-mtrag-runbook.md#four-gpu-path) · [One GPU](docs/upstream-pd-mtrag-runbook.md#one-gpu-path)
