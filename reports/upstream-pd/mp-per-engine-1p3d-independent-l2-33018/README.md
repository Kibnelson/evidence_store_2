# Per-engine LMCache MP 1P+3D on Slurm job 33018

The source build ran on `gpu-grad-01` with four NVIDIA RTX A5000 GPUs, driver `595.71.05`, and CUDA `13.2`.

P and D0–D2 each use their own LMCache MP server with 2 GiB of CPU memory and 256-token chunks.

Storage mode `independent-l2`.
[Storage configuration](evidence/results.0ZuhWm/pd/storage.json)

[Build and launcher commit](https://github.com/Kibnelson/evidence_store_2/commit/80f77d1bc4e13861e0af0e2e5a5b6127d7bab44d) · [Build receipt](evidence/results.0ZuhWm/build-receipt.json) · [Source pins](evidence/results.0ZuhWm/upstream-pins.tsv) · [GPU inventory](evidence/results.0ZuhWm/gpus.csv)

Pinned vLLM at `b24eda7127a9c5c317f699db3f580135eec7322b` and LMCache at `bb3d7b6e935ae95811e72adf7741a97e816784b3`.

## Five-turn PD smoke

D0, D1, and D2 completed 2 / 2 / 1 requests. NIXL recorded 5 transfers and 0 failures. [Smoke summary](evidence/results.0ZuhWm/pd/summary.json) · [Worker topology](evidence/results.0ZuhWm/pd/topology.tsv) · [Router version and command](evidence/results.0ZuhWm/pd/router.json)

[prefill cache status](evidence/results.0ZuhWm/pd/cache-prefill-status.json) · [decode0 cache status](evidence/results.0ZuhWm/pd/cache-decode0-status.json) · [decode1 cache status](evidence/results.0ZuhWm/pd/cache-decode1-status.json) · [decode2 cache status](evidence/results.0ZuhWm/pd/cache-decode2-status.json)

## Separate filesystem L2 smoke probe

Prefill stored 2 chunks. The `prefill` worker read 2 chunks from the filesystem and restored 2 to its GPU. This probe follows the timed replay.
[Probe evidence](evidence/results.0ZuhWm/pd/l2-probe/summary.json)

## Concurrent campaign

The replay starts the selected conversations together and sends each conversation's turns in order.
One prefill worker and 3 decode workers use round-robin routing through `vllm-router==0.1.17`. Each worker has its own 2 GiB LMCache CPU cache with 256-token chunks. Total cache capacity is 8 GiB. Each server serves only its own engine.
Storage mode `independent-l2`. Each server uses its own DRAM cache and filesystem L2 directory.
Model `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Layout `chat` and context limit 4,096 tokens.
Frozen cohort SHA-256 `1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d`.

## Concurrent PD

| Conversations | Verified turns | Prompt tokens | NIXL transfers | NIXL GiB | NIXL failures | Cache transfers drained |
| --- | --- | --- | --- | --- | --- | --- |
| [5](evidence/concurrent.PkT45S/results.hXuP5u/pd/summary.json) | 34 | 45,385 | 34 | 5.62 | 0 | Yes |
| [10](evidence/concurrent.PkT45S/results.VUsbtb/pd/summary.json) | 69 | 94,598 | 69 | 11.69 | 0 | Yes |
| [20](evidence/concurrent.PkT45S/results.v6uBZ3/pd/summary.json) | 147 | 201,822 | 147 | 25.02 | 0 | Yes |

## Decode routing and NIXL by worker

| Conversations | Deployment | Decoder | Completed requests | NIXL transfers | NIXL bytes | NIXL failures |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | Per-engine MP | D0 | 12 | 12 | 1,962,934,272 | 0 |
| 5 | Per-engine MP | D1 | 11 | 11 | 2,028,994,560 | 0 |
| 5 | Per-engine MP | D2 | 11 | 11 | 2,047,868,928 | 0 |
| 10 | Per-engine MP | D0 | 23 | 23 | 4,303,355,904 | 0 |
| 10 | Per-engine MP | D1 | 23 | 23 | 4,369,416,192 | 0 |
| 10 | Per-engine MP | D2 | 23 | 23 | 3,878,682,624 | 0 |
| 20 | Per-engine MP | D0 | 49 | 49 | 8,427,405,312 | 0 |
| 20 | Per-engine MP | D1 | 49 | 49 | 9,276,751,872 | 0 |
| 20 | Per-engine MP | D2 | 49 | 49 | 9,163,505,664 | 0 |

The PD replay uses both NIXL and LMCacheMP through vLLM's MultiConnector. NIXL totals come from decoder counter deltas.

## LMCache activity by engine

Each row comes from that worker's LMCache server. A lookup hit records availability in its CPU cache. The GPU load counter records completed restores. Store samples count completed transfers with measured payload. CPU writes and GPU loads count chunks.

| Conversations | Worker | Store samples | Chunks loaded to GPU | Lookups | Lookup tokens requested | Lookup tokens hit | Chunks written to CPU | Chunks evicted from CPU | Peak CPU GiB | Peak CPU use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P | 34 | 0 | 34 | 33,792 | 0 | 129 | 89 | 1.93 | 96.7% |
| 5 | D0 | 12 | 0 | 12 | 11,520 | 0 | 45 | 0 | 1.58 | 79.1% |
| 5 | D1 | 11 | 0 | 11 | 12,544 | 0 | 49 | 9 | 1.72 | 86.1% |
| 5 | D2 | 11 | 0 | 11 | 12,544 | 0 | 49 | 9 | 1.72 | 86.1% |
| 10 | P | 61 | 0 | 69 | 67,840 | 0 | 217 | 176 | 1.97 | 98.4% |
| 10 | D0 | 22 | 0 | 23 | 26,624 | 0 | 96 | 57 | 1.97 | 98.4% |
| 10 | D1 | 20 | 0 | 23 | 26,368 | 0 | 85 | 40 | 1.93 | 96.7% |
| 10 | D2 | 22 | 0 | 23 | 22,784 | 0 | 82 | 39 | 1.83 | 91.4% |
| 20 | P | 138 | 0 | 147 | 148,992 | 0 | 495 | 450 | 1.97 | 98.4% |
| 20 | D0 | 42 | 0 | 49 | 51,456 | 0 | 172 | 132 | 1.97 | 98.4% |
| 20 | D1 | 43 | 0 | 49 | 57,600 | 0 | 197 | 153 | 1.93 | 96.7% |
| 20 | D2 | 46 | 0 | 49 | 56,576 | 0 | 208 | 169 | 1.97 | 98.4% |

## Filesystem L2 activity by engine

Completed stores can include chunks already present on disk. A write sample records an L2 store task that wrote bytes. L2 reads fill the server's DRAM cache. GPU restores are reported above.

| Conversations | Worker | L2 chunks resolved by store | L2 write samples | L2 chunks read into DRAM | L2 lookup hit tokens |
| --- | --- | --- | --- | --- | --- |
| 5 | P | 100 | 30 | 0 | 0 |
| 5 | D0 | 35 | 10 | 0 | 0 |
| 5 | D1 | 49 | 11 | 0 | 0 |
| 5 | D2 | 49 | 11 | 0 | 0 |
| 10 | P | 139 | 43 | 0 | 0 |
| 10 | D0 | 81 | 20 | 0 | 0 |
| 10 | D1 | 81 | 20 | 0 | 0 |
| 10 | D2 | 80 | 22 | 0 | 0 |
| 20 | P | 271 | 81 | 0 | 0 |
| 20 | D0 | 166 | 41 | 0 | 0 |
| 20 | D1 | 155 | 36 | 0 | 0 |
| 20 | D2 | 155 | 38 | 0 | 0 |

## Filesystem L2 footprint

File counts and logical sizes include each L2 directory once after the replay. The observation is taken before any separate smoke probe.

| Conversations | L2 data files | Logical L2 GiB |
| --- | --- | --- |
| 5 | 243 | 8.543 |
| 10 | 381 | 13.395 |
| 20 | 776 | 27.281 |

## Peak sampled worker gauges

Each cell is the highest sampled value for that gauge. Peaks in a row can come from different scrapes.

| Conversations | Deployment | Worker | Running | Waiting | Capacity wait | Deferred | KV fetch queued | KV fetch in progress | KV fetch complete, waiting | GPU KV use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | Per-engine MP | P | 3 | 2 | 0 | 2 | 0 | 0 | 0 | 8.9% |
| 5 | Per-engine MP | D0 | 2 | 2 | 0 | 2 | 0 | 2 | 2 | 2.9% |
| 5 | Per-engine MP | D1 | 1 | 2 | 0 | 2 | 1 | 2 | 2 | 4.4% |
| 5 | Per-engine MP | D2 | 2 | 2 | 0 | 2 | 0 | 2 | 1 | 2.5% |
| 10 | Per-engine MP | P | 4 | 7 | 0 | 7 | 0 | 0 | 0 | 23.3% |
| 10 | Per-engine MP | D0 | 2 | 4 | 0 | 4 | 1 | 4 | 0 | 6.1% |
| 10 | Per-engine MP | D1 | 3 | 5 | 0 | 5 | 1 | 5 | 2 | 9.2% |
| 10 | Per-engine MP | D2 | 2 | 5 | 0 | 5 | 1 | 5 | 3 | 7.7% |
| 20 | Per-engine MP | P | 4 | 17 | 0 | 17 | 0 | 0 | 0 | 44.5% |
| 20 | Per-engine MP | D0 | 5 | 11 | 0 | 11 | 1 | 11 | 2 | 13.4% |
| 20 | Per-engine MP | D1 | 3 | 10 | 0 | 10 | 1 | 10 | 4 | 14.9% |
| 20 | Per-engine MP | D2 | 3 | 9 | 0 | 9 | 1 | 9 | 2 | 15.9% |

## Per-engine MP worker prefix and latency counters

Means use each worker's native histogram sum and sample-count deltas. The sample count appears in parentheses. TTFT starts when the request arrives at that worker.

| Conversations | Worker | Local prefix tokens | External prefix tokens | Mean queue (ms) · samples | Mean TTFT (ms) · samples |
| --- | --- | --- | --- | --- | --- |
| 5 | P | 9,152 | 0 | 204.3 (34) | 410.9 (34) |
| 5 | D0 | 960 | 13,017 | 868.1 (12) | 939.4 (12) |
| 5 | D1 | 3,584 | 13,374 | 1,081.8 (11) | 1,150.1 (11) |
| 5 | D2 | 1,024 | 13,426 | 748.2 (11) | 808.7 (11) |
| 10 | P | 22,656 | 0 | 243.1 (69) | 481.3 (69) |
| 10 | D0 | 3,776 | 28,536 | 2,803.0 (23) | 2,860.0 (23) |
| 10 | D1 | 3,968 | 28,859 | 2,810.7 (23) | 2,875.6 (23) |
| 10 | D2 | 3,968 | 25,491 | 2,321.9 (23) | 2,389.9 (23) |
| 20 | P | 45,568 | 0 | 224.4 (147) | 487.0 (147) |
| 20 | D0 | 10,432 | 55,542 | 5,847.1 (49) | 5,901.9 (49) |
| 20 | D1 | 8,128 | 61,434 | 6,599.7 (49) | 6,660.4 (49) |
| 20 | D2 | 5,952 | 60,334 | 5,532.1 (49) | 5,598.2 (49) |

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
cat mp-per-engine-1p3d-independent-l2-33018.tar.gz.part-* | tar -xzf - -C raw
```
