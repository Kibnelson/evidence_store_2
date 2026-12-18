# Branch-native LMCache P2P 1P+3D on Slurm job 32143

The source build ran on `gpu-grad-01` with four NVIDIA RTX A5000 GPUs, driver `595.71.05`, and CUDA `13.2`.

P and D0–D2 each run one LMCache server with 2 GiB of CPU memory and 256-token chunks. Each server registered the other three peers.

[Build and launcher commit](https://github.com/Kibnelson/evidence_store_2/commit/e80029dd1f46512856af317aa9d16e643a8bba1c) · [Build receipt](evidence/smoke-1p3d.yxeWNj/results.nftmWE/build-receipt.json) · [Source pins](evidence/smoke-1p3d.yxeWNj/results.nftmWE/upstream-pins.tsv) · [GPU inventory](evidence/smoke-1p3d.yxeWNj/results.nftmWE/gpus.csv)

Pinned vLLM at `b24eda7127a9c5c317f699db3f580135eec7322b` and LMCache at `bb3d7b6e935ae95811e72adf7741a97e816784b3`.

## Five-turn PD smoke

The replay started fresh workers and caches after the direct peer probe. D0, D1, and D2 completed 2 / 2 / 1 requests. NIXL recorded 5 transfers and 0 failures. [Smoke summary](evidence/smoke-1p3d.yxeWNj/results.nftmWE/pd/summary.json) · [Peer registrations](evidence/smoke-1p3d.yxeWNj/results.nftmWE/pd/coordinator-instances.json) · [Worker topology](evidence/smoke-1p3d.yxeWNj/results.nftmWE/pd/topology.tsv)

## Concurrent campaign

One prefill GPU and 3 decode GPUs serve the cohort with round-robin decode routing. Each conversation sends its turns in order.
Model `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, chat layout, 4,096-token context. Frozen cohort SHA-256 `1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d`.

## NIXL handoff

The P2P replay uses NIXL and LMCacheMP through vLLM's MultiConnector. NIXL totals come from native decoder counters.

| Conversations | Deployment | Verified turns | NIXL transfers | NIXL bytes | NIXL GiB | Failures | P2P minus baseline (bytes) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [5](evidence/concurrent-1p3d.xMIBjp/results.rrKEHg/pd/summary.json) | P2P | 34 | 34 | 5,954,863,104 | 5.55 | 0 | — |
| [10](evidence/concurrent-1p3d.xMIBjp/results.Vf1p6N/pd/summary.json) | P2P | 69 | 69 | 12,155,092,992 | 11.32 | 0 | — |
| [20](evidence/concurrent-1p3d.xMIBjp/results.8yOMJy/pd/summary.json) | P2P | 147 | 147 | 26,461,863,936 | 24.64 | 0 | — |

## Decode routing and NIXL by worker

Completed requests come from each decoder's native success counter.

| Conversations | Deployment | Decoder | Completed requests | NIXL transfers | NIXL bytes | NIXL GiB | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | D0 | 12 | 12 | 2,066,743,296 | 1.92 | 0 |
| 5 | P2P | D1 | 11 | 11 | 2,019,557,376 | 1.88 | 0 |
| 5 | P2P | D2 | 11 | 11 | 1,868,562,432 | 1.74 | 0 |
| 10 | P2P | D0 | 23 | 23 | 3,803,185,152 | 3.54 | 0 |
| 10 | P2P | D1 | 23 | 23 | 4,595,908,608 | 4.28 | 0 |
| 10 | P2P | D2 | 23 | 23 | 3,755,999,232 | 3.50 | 0 |
| 20 | P2P | D0 | 49 | 49 | 8,691,646,464 | 8.09 | 0 |
| 20 | P2P | D1 | 49 | 49 | 8,955,887,616 | 8.34 | 0 |
| 20 | P2P | D2 | 49 | 49 | 8,814,329,856 | 8.21 | 0 |

## LMCache activity

Each P2P worker has its own LMCache server. Peer chunks count transfers into the receiving server's CPU cache. GPU restores count LMCache loads from a server to a GPU. CPU writes can include peer chunks admitted to the local cache. Store samples count completed GPU-to-CPU transfers with measured payload.

| Conversations | Deployment | Cache server | Lookups | Local CPU lookup-hit tokens | Store samples | Chunks written to CPU | Peer chunks staged in CPU | Chunks restored to GPU | Chunks evicted from CPU | CPU budget GiB | Peak CPU GiB | Transfer drain status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 34 | 0 | 33 | 124 | 0 | 0 | 79 | 2 | 1.90 | Drained |
| 5 | P2P | D0 | 12 | 0 | 3 | 48 | 33 | 0 | 9 | 2 | 1.69 | Drained |
| 5 | P2P | D1 | 11 | 0 | 3 | 49 | 31 | 0 | 9 | 2 | 1.72 | Drained |
| 5 | P2P | D2 | 11 | 0 | 2 | 44 | 34 | 0 | 0 | 2 | 1.55 | Drained |
| 10 | P2P | P | 69 | 0 | 68 | 229 | 0 | 0 | 191 | 2 | 1.97 | Drained |
| 10 | P2P | D0 | 23 | 0 | 4 | 83 | 61 | 0 | 38 | 2 | 1.93 | Drained |
| 10 | P2P | D1 | 23 | 0 | 5 | 111 | 89 | 0 | 68 | 2 | 1.86 | Drained |
| 10 | P2P | D2 | 23 | 0 | 4 | 87 | 71 | 0 | 46 | 2 | 1.86 | Drained |
| 20 | P2P | P | 147 | 0 | 129 | 471 | 0 | 0 | 428 | 2 | 1.97 | Drained |
| 20 | P2P | D0 | 49 | 0 | 29 | 202 | 81 | 0 | 157 | 2 | 1.90 | Drained |
| 20 | P2P | D1 | 49 | 0 | 18 | 217 | 134 | 0 | 177 | 2 | 1.79 | Drained |
| 20 | P2P | D2 | 49 | 0 | 19 | 205 | 116 | 0 | 163 | 2 | 1.90 | Drained |

## Peak sampled worker gauges

Peaks are per metric and can come from different scrapes.

| Conversations | Deployment | Worker | Running | Waiting | Capacity wait | Deferred | KV fetch in progress | GPU KV use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 2 | 5 | 0 | 5 | 0 | 14.2% |
| 5 | P2P | D0 | 2 | 3 | 0 | 3 | 3 | 4.7% |
| 5 | P2P | D1 | 2 | 3 | 0 | 3 | 3 | 5.1% |
| 5 | P2P | D2 | 2 | 3 | 0 | 3 | 2 | 2.9% |
| 10 | P2P | P | 3 | 10 | 0 | 10 | 0 | 23.3% |
| 10 | P2P | D0 | 4 | 5 | 0 | 5 | 5 | 8.5% |
| 10 | P2P | D1 | 3 | 4 | 0 | 4 | 4 | 7.4% |
| 10 | P2P | D2 | 2 | 5 | 0 | 5 | 5 | 6.4% |
| 20 | P2P | P | 3 | 19 | 0 | 19 | 0 | 48.4% |
| 20 | P2P | D0 | 3 | 11 | 0 | 11 | 11 | 19.6% |
| 20 | P2P | D1 | 7 | 9 | 0 | 9 | 9 | 16.3% |
| 20 | P2P | D2 | 2 | 10 | 0 | 10 | 10 | 12.6% |

## Worker prefix and latency counters

Means use native histogram deltas, with sample counts in parentheses. TTFT starts at arrival at that worker. External prefix totals include all connectors.

| Conversations | Deployment | Worker | Local prefix tokens | External prefix tokens | Mean queue (ms) · samples | Mean TTFT (ms) · samples |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 9,152 | 0 | 60.2 (34) | 231.2 (34) |
| 5 | P2P | D0 | 3,648 | 13,595 | 1,175.5 (12) | 1,242.4 (12) |
| 5 | P2P | D1 | 1,536 | 13,283 | 1,307.7 (11) | 1,380.6 (11) |
| 5 | P2P | D2 | 960 | 12,363 | 998.8 (11) | 1,061.7 (11) |
| 10 | P2P | P | 22,656 | 0 | 132.3 (69) | 367.7 (69) |
| 10 | P2P | D0 | 4,672 | 25,050 | 2,891.9 (23) | 2,961.2 (23) |
| 10 | P2P | D1 | 3,072 | 30,478 | 2,513.9 (23) | 2,583.4 (23) |
| 10 | P2P | D2 | 6,656 | 24,670 | 2,999.3 (23) | 3,072.2 (23) |
| 20 | P2P | P | 45,568 | 0 | 198.6 (147) | 432.9 (147) |
| 20 | P2P | D0 | 7,680 | 57,411 | 7,841.4 (49) | 7,900.6 (49) |
| 20 | P2P | D1 | 9,408 | 59,036 | 5,421.3 (49) | 5,487.4 (49) |
| 20 | P2P | D2 | 10,176 | 58,111 | 5,850.0 (49) | 5,915.5 (49) |

## Direct P2P cache probe

The smoke probe seeds one prompt on P and repeats it on a cold D0 GPU. The probe has its own peer and GPU restore counters. The concurrent replay sends requests through the PD proxy.

| Evidence | Prompt tokens | Seed stores | Peer chunks staged in D0 CPU | Chunks restored to D0 GPU | Extra LMCache tokens at D0 | Output tokens match |
| --- | --- | --- | --- | --- | --- | --- |
| [Probe summary](evidence/smoke-1p3d.yxeWNj/results.nftmWE/cache-probe/summary.json) | 702 | 1 | 2 | 2 | 512 | Yes |

Build temporary directory `/home/slurm/llminference/nbore/es2-upstream-pd/p2p/build-tmp/32143`.

## Verify and extract the raw archive

The archive keeps the original attempt names, logs, raw replies, Prometheus captures, and frozen inputs. Each concurrency level has one run.

```bash
if command -v sha256sum >/dev/null; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi

mkdir -p raw
cat p2p-1p3d-32143.tar.gz.part-* | tar -xzf - -C raw
```
