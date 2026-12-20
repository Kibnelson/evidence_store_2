# Per-engine LMCache MP 1P+3D on Slurm job 33018

The source build ran on `gpu-grad-01` with four NVIDIA RTX A5000 GPUs, driver `595.71.05`, and CUDA `13.2`.

P and D0–D2 each use their own LMCache MP server with 2 GiB of CPU memory and 256-token chunks.

[Build and launcher commit](https://github.com/Kibnelson/evidence_store_2/commit/20ea5a75a27b8d0eb5b66eca89d7fa752c018aa7) · [Build receipt](evidence/results.JW2DKn/build-receipt.json) · [Source pins](evidence/results.JW2DKn/upstream-pins.tsv) · [GPU inventory](evidence/results.JW2DKn/gpus.csv)

Pinned vLLM at `b24eda7127a9c5c317f699db3f580135eec7322b` and LMCache at `bb3d7b6e935ae95811e72adf7741a97e816784b3`.

## Five-turn PD smoke

D0, D1, and D2 completed 2 / 2 / 1 requests. NIXL recorded 5 transfers and 0 failures. [Smoke summary](evidence/results.JW2DKn/pd/summary.json) · [Worker topology](evidence/results.JW2DKn/pd/topology.tsv) · [Router version and command](evidence/results.JW2DKn/pd/router.json)

[prefill cache status](evidence/results.JW2DKn/pd/cache-prefill-status.json) · [decode0 cache status](evidence/results.JW2DKn/pd/cache-decode0-status.json) · [decode1 cache status](evidence/results.JW2DKn/pd/cache-decode1-status.json) · [decode2 cache status](evidence/results.JW2DKn/pd/cache-decode2-status.json)

## Concurrent campaign

The replay starts the selected conversations together and sends each conversation's turns in order.
One prefill worker and 3 decode workers use round-robin routing through `vllm-router==0.1.17`. Each worker has its own 2 GiB LMCache CPU cache with 256-token chunks. Total cache capacity is 8 GiB. Each server serves only its own engine.
Model `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Layout `chat` and context limit 4,096 tokens.
Frozen cohort SHA-256 `1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d`.

## Concurrent PD

| Conversations | Verified turns | Prompt tokens | NIXL transfers | NIXL GiB | NIXL failures | Cache transfers drained |
| --- | --- | --- | --- | --- | --- | --- |
| [5](evidence/concurrent.yyxwC5/results.zQlgK6/pd/summary.json) | 34 | 45,385 | 34 | 5.59 | 0 | Yes |
| [10](evidence/concurrent.yyxwC5/results.PKeMRX/pd/summary.json) | 69 | 94,598 | 69 | 11.67 | 0 | Yes |
| [20](evidence/concurrent.yyxwC5/results.0evosM/pd/summary.json) | 147 | 201,822 | 147 | 24.69 | 0 | Yes |

## Decode routing and NIXL by worker

| Conversations | Deployment | Decoder | Completed requests | NIXL transfers | NIXL bytes | NIXL failures |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | Per-engine MP | D0 | 12 | 12 | 2,057,306,112 | 0 |
| 5 | Per-engine MP | D1 | 11 | 11 | 2,123,366,400 | 0 |
| 5 | Per-engine MP | D2 | 11 | 11 | 1,821,376,512 | 0 |
| 10 | Per-engine MP | D0 | 23 | 23 | 4,284,481,536 | 0 |
| 10 | Per-engine MP | D1 | 23 | 23 | 4,227,858,432 | 0 |
| 10 | Per-engine MP | D2 | 23 | 23 | 4,020,240,384 | 0 |
| 20 | Per-engine MP | D0 | 49 | 49 | 8,767,143,936 | 0 |
| 20 | Per-engine MP | D1 | 49 | 49 | 9,276,751,872 | 0 |
| 20 | Per-engine MP | D2 | 49 | 49 | 8,465,154,048 | 0 |

The PD replay uses both NIXL and LMCacheMP through vLLM's MultiConnector. NIXL totals come from decoder counter deltas.

## LMCache activity by engine

Each row comes from that worker's LMCache server. A lookup hit records availability in its CPU cache. The GPU load counter records completed restores. Store samples count completed transfers with measured payload. CPU writes and GPU loads count chunks.

| Conversations | Worker | Store samples | Chunks loaded to GPU | Lookups | Lookup tokens requested | Lookup tokens hit | Chunks written to CPU | Chunks evicted from CPU | Peak CPU GiB | Peak CPU use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P | 33 | 0 | 34 | 33,792 | 0 | 118 | 78 | 1.90 | 94.9% |
| 5 | D0 | 12 | 0 | 12 | 12,544 | 0 | 49 | 9 | 1.55 | 77.3% |
| 5 | D1 | 11 | 0 | 11 | 13,056 | 0 | 51 | 10 | 1.51 | 75.6% |
| 5 | D2 | 11 | 0 | 11 | 10,752 | 0 | 42 | 0 | 1.48 | 73.8% |
| 10 | P | 64 | 0 | 69 | 67,840 | 0 | 224 | 179 | 1.97 | 98.4% |
| 10 | D0 | 22 | 0 | 23 | 25,856 | 0 | 97 | 52 | 1.93 | 96.7% |
| 10 | D1 | 22 | 0 | 23 | 25,088 | 0 | 91 | 49 | 1.97 | 98.4% |
| 10 | D2 | 21 | 0 | 23 | 24,832 | 0 | 87 | 48 | 1.90 | 94.9% |
| 20 | P | 136 | 0 | 147 | 148,992 | 0 | 463 | 421 | 1.97 | 98.4% |
| 20 | D0 | 46 | 0 | 49 | 53,504 | 0 | 193 | 150 | 1.97 | 98.4% |
| 20 | D1 | 44 | 0 | 49 | 58,112 | 0 | 200 | 160 | 1.97 | 98.4% |
| 20 | D2 | 46 | 0 | 49 | 51,456 | 0 | 187 | 145 | 1.93 | 96.7% |

## Peak sampled worker gauges

Each cell is the highest sampled value for that gauge. Peaks in a row can come from different scrapes.

| Conversations | Deployment | Worker | Running | Waiting | Capacity wait | Deferred | KV fetch queued | KV fetch in progress | KV fetch complete, waiting | GPU KV use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | Per-engine MP | P | 3 | 2 | 0 | 2 | 0 | 0 | 0 | 9.7% |
| 5 | Per-engine MP | D0 | 2 | 2 | 0 | 2 | 0 | 2 | 2 | 2.8% |
| 5 | Per-engine MP | D1 | 1 | 2 | 0 | 2 | 0 | 2 | 2 | 3.6% |
| 5 | Per-engine MP | D2 | 2 | 2 | 0 | 2 | 0 | 2 | 0 | 4.2% |
| 10 | Per-engine MP | P | 3 | 6 | 0 | 6 | 0 | 0 | 0 | 25.7% |
| 10 | Per-engine MP | D0 | 2 | 5 | 0 | 5 | 0 | 5 | 2 | 8.9% |
| 10 | Per-engine MP | D1 | 1 | 4 | 0 | 4 | 0 | 4 | 2 | 7.8% |
| 10 | Per-engine MP | D2 | 3 | 4 | 0 | 4 | 1 | 4 | 1 | 7.7% |
| 20 | Per-engine MP | P | 4 | 14 | 2 | 14 | 0 | 0 | 0 | 45.0% |
| 20 | Per-engine MP | D0 | 3 | 12 | 0 | 12 | 1 | 12 | 2 | 15.1% |
| 20 | Per-engine MP | D1 | 4 | 8 | 0 | 8 | 1 | 8 | 3 | 14.9% |
| 20 | Per-engine MP | D2 | 4 | 11 | 0 | 11 | 1 | 11 | 1 | 18.6% |

## Per-engine MP worker prefix and latency counters

Means use each worker's native histogram sum and sample-count deltas. The sample count appears in parentheses. TTFT starts when the request arrives at that worker.

| Conversations | Worker | Local prefix tokens | External prefix tokens | Mean queue (ms) · samples | Mean TTFT (ms) · samples |
| --- | --- | --- | --- | --- | --- |
| 5 | P | 9,152 | 0 | 40.2 (34) | 217.4 (34) |
| 5 | D0 | 2,176 | 13,514 | 798.8 (12) | 871.1 (12) |
| 5 | D1 | 1,728 | 14,105 | 1,219.5 (11) | 1,285.2 (11) |
| 5 | D2 | 1,920 | 11,942 | 1,149.1 (11) | 1,226.1 (11) |
| 10 | P | 22,656 | 0 | 46.6 (69) | 266.8 (69) |
| 10 | D0 | 4,544 | 28,240 | 3,047.4 (23) | 3,115.9 (23) |
| 10 | D1 | 4,224 | 27,954 | 2,684.2 (23) | 2,761.8 (23) |
| 10 | D2 | 3,072 | 26,564 | 2,318.6 (23) | 2,379.4 (23) |
| 20 | P | 45,568 | 0 | 105.6 (147) | 391.4 (147) |
| 20 | D0 | 11,456 | 57,773 | 5,674.9 (49) | 5,732.5 (49) |
| 20 | D1 | 8,320 | 61,330 | 5,118.8 (49) | 5,185.2 (49) |
| 20 | D2 | 7,168 | 55,775 | 6,920.9 (49) | 6,984.7 (49) |

Build temporary directory `/home/slurm/llminference/nbore/es2-upstream-pd/mp-per-engine/build-tmp/33018`.

## Verify and extract the raw archive

The archive keeps the original attempt names, logs, raw replies, Prometheus captures, and frozen inputs. Each concurrency level has one run.

```bash
if command -v sha256sum >/dev/null; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi

mkdir -p raw
cat mp-per-engine-1p3d-33018.tar.gz.part-* | tar -xzf - -C raw
```
