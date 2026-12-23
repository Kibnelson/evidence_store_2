# EvidenceStore colocated CacheBlend

Branch `evidence_store_2_upstream_pd_naive_blend` runs one complete vLLM model replica per GPU. Each `TP=1` worker owns a 2 GiB in-process LMCache in host RAM and performs its own CacheBlend, prefill, and decode. vLLM Router sends requests to the workers over HTTP using round robin. The runtime needs neither a separate LMCache server nor a NIXL handoff.

| GPU allocation | Deployment |
| --- | --- |
| 4 GPUs | Four independent workers behind the same router. The smoke checks round-robin routing and CacheBlend on every worker. |
| 1 GPU | One worker behind the router. The smoke checks CacheBlend and serving on that worker. |

EvidenceStore tracks the official vLLM, LMCache Core, and LMCache InProcess source trees. The project-owned worker adapter registers the model, adapts the standard RoPE call, and copies packed NHD pages into and out of the layerwise engine's separate K and V buffers. LMCache's upstream layerwise engine handles lookup and selective recomputation. The build installs vLLM Router `0.1.17` as a pinned dependency. [Source receipts](third_party/UPSTREAM.md) · [Upstream InProcess example](https://github.com/LMCache/LMCache_inprocess/blob/ad47085138cc38cdb67bffb88234ce8fdda9d8b3/examples/inprocess/blend/README.md)

A project connector adapts the pinned vLLM scheduler's metadata to the upstream InProcess adapter. vLLM reports resumed requests as new entries and keeps continuing requests in the cached batch. [Scheduler adapter](es2_naive_blend/connector.py)

## Run the smoke and benchmarks

1. Start an allocation on `gpu-grad-01`. Choose four GPUs for the routed smoke or one GPU for a single-replica smoke. [Four-GPU allocation](docs/upstream-pd-mtrag-runbook.md#four-gpu-path) · [One-GPU allocation](docs/upstream-pd-mtrag-runbook.md#one-gpu-path)
2. In a fresh allocation, stage the source and build it in Steps 2–3. Leave `ES2_COLOCATED_BUILD_JOB` unset for this build. If you select an earlier compatible build, go directly to Step 4. [Stage and build](docs/upstream-pd-mtrag-runbook.md#2-clone-evidencestore-and-stage-mt-rag) · [Reuse an earlier build](docs/upstream-pd-mtrag-runbook.md#reuse-an-earlier-build)
3. Run Step 4 once for the chosen allocation. When it prints `Colocated Blend smoke passed`, continue to the benchmark you want. [Routed smoke](docs/upstream-pd-mtrag-runbook.md#4-run-the-routed-smoke) · [Verify results](docs/upstream-pd-mtrag-runbook.md#5-verify-the-result)
4. Run the paired benchmark command with `workload=qa` for 2WikiMQA and MuSiQue, or `workload=mtrag` for the three warm MT-RAG conversations. Both examples select one assigned GPU so the warm cache stays with the requests. [Paired command](docs/upstream-pd-mtrag-runbook.md#7-compare-prefix-and-blend-on-2wikimqa-and-musique) · [MT-RAG example](docs/upstream-pd-mtrag-runbook.md#8-compare-prefix-and-blend-on-mt-rag-conversations)

Job `33144` passed the four-replica smoke and the paired QA benchmark. Job `33089` passed the one-replica smoke and paired QA. The paired MT-RAG GPU result is still pending. [Four-replica result](docs/upstream-pd-mtrag-runbook.md#verified-four-gpu-smoke-for-job-33144) · [One-replica result](docs/upstream-pd-mtrag-runbook.md#verified-one-gpu-smoke-for-job-33089) · [QA repeat](docs/upstream-pd-mtrag-runbook.md#verified-qa-repeat-for-job-33144)

## Pause and resume

If job `33144` is still open, wait for the current command to return to the original interactive Slurm shell, then run `exit` to release the GPUs. Check the allocation from the login node with `squeue -j 33144`.

Keep `colocated-runtime/33144`, `colocated/results/33144`, and `common/` in place under `/home/slurm/llminference/$(id -un)/es2-upstream-pd`. These contain the build, completed reports, and shared runtime dependencies.

To resume the pending MT-RAG benchmark, open a new allocation on `gpu-grad-01`. One GPU with compute capability 8.6 is enough. Inside that allocation select build `33144`, then run the Step 8 example with `workload=mtrag`. The benchmark uses the existing launcher and writes its new report under the new Slurm job ID. [Allocation command](docs/upstream-pd-mtrag-runbook.md#one-gpu-path) · [Resume MT-RAG](docs/upstream-pd-mtrag-runbook.md#8-compare-prefix-and-blend-on-mt-rag-conversations)

```bash
export ES2_COLOCATED_BUILD_JOB=33144
```
