# Branch-native shared LMCache MP 1P+3D on Slurm job 32128

The source build ran on `gpu-grad-01` with four NVIDIA RTX A5000 GPUs, driver `595.71.05`, and CUDA `13.2`.

[Build and launcher commit](https://github.com/Kibnelson/evidence_store_2/commit/c1a544be8b2b679fb7657cb336f0124f0589b78d) · [Build receipt](evidence/results.C2l7gQ/build-receipt.json) · [Source pins](evidence/results.C2l7gQ/upstream-pins.tsv) · [GPU inventory](evidence/results.C2l7gQ/gpus.csv)

Pinned vLLM at `b24eda7127a9c5c317f699db3f580135eec7322b` and LMCache at `bb3d7b6e935ae95811e72adf7741a97e816784b3`.

## Five-turn PD smoke

The replay started fresh workers and a fresh shared cache after the direct probe. D0, D1, and D2 completed 2 / 2 / 1 requests. NIXL recorded 5 transfers and 0 failures. [Smoke summary](evidence/results.C2l7gQ/pd/summary.json) · [Shared cache status](evidence/results.C2l7gQ/pd/cache-lmcache-status.json) · [Worker topology](evidence/results.C2l7gQ/pd/topology.tsv)

## Concurrent campaign

The replay starts the selected conversations together and sends each conversation's turns in order.
One prefill worker and 3 decode workers use round-robin decode routing and share a single 8 GiB LMCache server.
Model `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Layout `chat` and context limit 4,096 tokens.
Frozen cohort SHA-256 `1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d`.

## Concurrent PD

| Conversations | Verified turns | Prompt tokens | NIXL transfers | NIXL GiB | NIXL failures |
| --- | --- | --- | --- | --- | --- |
| [5](evidence/concurrent.4Mi80a/results.pvgmDx/pd/summary.json) | 34 | 45,385 | 34 | 5.62 | 0 |
| [10](evidence/concurrent.4Mi80a/results.y5bqBI/pd/summary.json) | 69 | 94,598 | 69 | 11.58 | 0 |
| [20](evidence/concurrent.4Mi80a/results.Z0IDcd/pd/summary.json) | 147 | 201,822 | 147 | 24.74 | 0 |

## Decode routing and NIXL by worker

| Conversations | Deployment | Decoder | Completed requests | NIXL transfers | NIXL bytes | NIXL failures |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | Shared MP | D0 | 12 | 12 | 2,066,743,296 | 0 |
| 5 | Shared MP | D1 | 11 | 11 | 2,076,180,480 | 0 |
| 5 | Shared MP | D2 | 11 | 11 | 1,887,436,800 | 0 |
| 10 | Shared MP | D0 | 23 | 23 | 4,114,612,224 | 0 |
| 10 | Shared MP | D1 | 23 | 23 | 3,963,617,280 | 0 |
| 10 | Shared MP | D2 | 23 | 23 | 4,359,979,008 | 0 |
| 20 | Shared MP | D0 | 49 | 49 | 8,804,892,672 | 0 |
| 20 | Shared MP | D1 | 49 | 49 | 9,040,822,272 | 0 |
| 20 | Shared MP | D2 | 49 | 49 | 8,719,958,016 | 0 |

The PD replay uses both NIXL and LMCacheMP through vLLM's MultiConnector. NIXL totals come from decoder counter deltas.

## Shared LMCache server

These native counter deltas aggregate the activity of all workers. Cache lookups can occur alongside NIXL handoff. Store samples count completed transfers with measured payload. CPU writes and GPU loads count chunks.

| Conversations | Store samples | Chunks loaded to GPU | Lookups | Lookup tokens requested | Lookup tokens hit | Chunks written to CPU | Chunks evicted from CPU | Peak CPU GiB | Peak CPU use | Transfers drained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 35 | 0 | 68 | 70,656 | 24,320 | 132 | 0 | 4.64 | 58.0% | Yes |
| 10 | 73 | 0 | 138 | 143,104 | 49,152 | 261 | 111 | 6.50 | 81.3% | Yes |
| 20 | 183 | 0 | 294 | 311,552 | 87,296 | 616 | 457 | 7.45 | 93.2% | Yes |

### Shared-server transfers by worker

Worker attribution joins native exporter IDs to vLLM startup logs. The shared-server totals above also include traffic with no matched worker ID.

| Conversations | Worker | Store samples | Chunks loaded to GPU |
| --- | --- | --- | --- |
| 5 | P | 35 | 0 |
| 5 | D0 | 0 | 0 |
| 5 | D1 | 0 | 0 |
| 5 | D2 | 0 | 0 |
| 5 | Unattributed | 0 | 0 |
| 10 | P | 73 | 0 |
| 10 | D0 | 0 | 0 |
| 10 | D1 | 0 | 0 |
| 10 | D2 | 0 | 0 |
| 10 | Unattributed | 0 | 0 |
| 20 | P | 171 | 0 |
| 20 | D0 | 7 | 0 |
| 20 | D1 | 2 | 0 |
| 20 | D2 | 3 | 0 |
| 20 | Unattributed | 0 | 0 |

## Peak sampled worker gauges

Each cell is the highest sampled value for that gauge. Peaks in a row can come from different scrapes.

| Conversations | Deployment | Worker | Running | Waiting | Capacity wait | Deferred | KV fetch queued | KV fetch in progress | KV fetch complete, waiting | GPU KV use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | Shared MP | P | 2 | 5 | 0 | 5 | 0 | 0 | 0 | 10.3% |
| 5 | Shared MP | D0 | 2 | 3 | 0 | 3 | 0 | 3 | 0 | 3.8% |
| 5 | Shared MP | D1 | 2 | 3 | 0 | 3 | 0 | 3 | 0 | 4.4% |
| 5 | Shared MP | D2 | 2 | 2 | 0 | 2 | 0 | 2 | 1 | 2.9% |
| 10 | Shared MP | P | 3 | 10 | 1 | 10 | 0 | 0 | 0 | 24.4% |
| 10 | Shared MP | D0 | 2 | 4 | 0 | 4 | 1 | 4 | 3 | 8.3% |
| 10 | Shared MP | D1 | 2 | 6 | 0 | 6 | 0 | 6 | 1 | 7.3% |
| 10 | Shared MP | D2 | 1 | 5 | 0 | 5 | 0 | 5 | 2 | 7.7% |
| 20 | Shared MP | P | 3 | 12 | 8 | 5 | 0 | 0 | 0 | 46.7% |
| 20 | Shared MP | D0 | 5 | 9 | 0 | 9 | 1 | 9 | 3 | 15.7% |
| 20 | Shared MP | D1 | 7 | 10 | 0 | 10 | 1 | 10 | 0 | 15.7% |
| 20 | Shared MP | D2 | 3 | 10 | 0 | 10 | 1 | 10 | 0 | 13.0% |

## Shared MP worker prefix and latency counters

Means use each worker's native histogram sum and sample-count deltas. The sample count appears in parentheses. TTFT starts when the request arrives at that worker.

| Conversations | Worker | Local prefix tokens | External prefix tokens | Mean queue (ms) · samples | Mean TTFT (ms) · samples |
| --- | --- | --- | --- | --- | --- |
| 5 | P | 9,152 | 0 | 40.4 (34) | 239.8 (34) |
| 5 | D0 | 1,216 | 13,622 | 989.2 (12) | 1,055.7 (12) |
| 5 | D1 | 1,472 | 13,707 | 1,113.7 (11) | 1,196.6 (11) |
| 5 | D2 | 2,944 | 12,424 | 824.8 (11) | 894.8 (11) |
| 10 | P | 22,656 | 0 | 82.2 (69) | 315.0 (69) |
| 10 | D0 | 4,672 | 26,984 | 2,496.8 (23) | 2,571.2 (23) |
| 10 | D1 | 5,056 | 26,250 | 2,784.5 (23) | 2,859.4 (23) |
| 10 | D2 | 2,752 | 28,884 | 2,836.2 (23) | 2,907.9 (23) |
| 20 | P | 45,568 | 0 | 153.3 (147) | 445.4 (147) |
| 20 | D0 | 7,104 | 58,061 | 6,008.8 (49) | 6,073.8 (49) |
| 20 | D1 | 9,920 | 59,660 | 6,098.2 (49) | 6,158.1 (49) |
| 20 | D2 | 9,536 | 57,541 | 5,212.4 (49) | 5,272.3 (49) |

## Direct shared-cache smoke probe

The probe sent one prompt directly to P and repeated it on the cold D0 GPU. The concurrent PD runs used the proxy and have their own counters.

| Evidence | Prompt tokens | Completed seed stores | Extra LMCache tokens at decode | Chunks restored to decode GPU | Matching output token IDs |
| --- | --- | --- | --- | --- | --- |
| [Probe summary](evidence/results.C2l7gQ/cache-probe/summary.json) | 702 | 1 | 512 | 2 | Yes |

Build temporary directory `/home/slurm/llminference/nbore/es2-upstream-pd/mp/build-tmp/32128`.

## Verify and extract the raw archive

The archive keeps the original attempt names, logs, raw replies, Prometheus captures, and frozen inputs. Each concurrency level has one run.

```bash
if command -v sha256sum >/dev/null; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi

mkdir -p raw
cat mp-1p3d-32128.tar.gz.part-* | tar -xzf - -C raw
```
