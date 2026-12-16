# Concurrent PD with shared LMCache MP

The replay starts the selected conversations together and sends each conversation's turns in order.
Model `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Layout `chat` and context limit 4,096 tokens.
Frozen cohort SHA-256 `1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d`.

## Concurrent PD

| Conversations | Verified turns | Prompt tokens | NIXL transfers | NIXL GiB | NIXL failures |
| --- | --- | --- | --- | --- | --- |
| [5](raw/concurrent.GCy918/results.BIRMs7/pd/summary.json) | 34 | 45,385 | 34 | 5.13 | 0 |
| [10](raw/concurrent.GCy918/results.A7w6Tc/pd/summary.json) | 69 | 94,598 | 69 | 10.35 | 0 |
| [20](raw/concurrent.GCy918/results.Qa8bZR/pd/summary.json) | 147 | 201,822 | 147 | 22.30 | 0 |

The PD replay uses both NIXL and LMCacheMP through vLLM's MultiConnector. NIXL totals come from decoder counter deltas.

## Shared LMCache server

These native counter deltas aggregate the activity of P and D. Cache lookups can occur alongside NIXL handoff. Store samples count completed transfers with measured payload. CPU writes and GPU loads count chunks.

| Conversations | Store samples | Chunks loaded to GPU | Lookups | Lookup tokens requested | Lookup tokens hit | Chunks written to CPU | Chunks evicted from CPU | Peak CPU GiB | Peak CPU use | Transfers drained |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | 40 | 0 | 68 | 67,584 | 19,968 | 132 | 0 | 4.64 | 58.0% | Yes |
| 10 | 75 | 0 | 138 | 135,680 | 41,216 | 261 | 111 | 6.75 | 84.4% | Yes |
| 20 | 165 | 0 | 294 | 296,960 | 82,944 | 584 | 421 | 7.10 | 88.8% | Yes |

### Shared-server transfers by worker

Worker attribution joins native exporter IDs to vLLM startup logs. The shared-server totals above also include traffic with no matched worker ID.

| Conversations | Worker | Store samples | Chunks loaded to GPU |
| --- | --- | --- | --- |
| 5 | P | 40 | 0 |
| 5 | D | 0 | 0 |
| 5 | Unattributed | 0 | 0 |
| 10 | P | 75 | 0 |
| 10 | D | 0 | 0 |
| 10 | Unattributed | 0 | 0 |
| 20 | P | 163 | 0 |
| 20 | D | 2 | 0 |
| 20 | Unattributed | 0 | 0 |

## Matched NIXL-only replay

For each row, the cohort SHA-256, ordered prompt receipts, model revision, layout, and context limit match across deployments. A negative byte change means the shared MP run transferred fewer bytes over NIXL.

| Conversations | NIXL-only transfers | Shared MP transfers | NIXL-only GiB | Shared MP NIXL GiB | Byte change | NIXL-only failures | Shared MP failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [5](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/05-conversations/summary.json) | 34 | 34 | 5.13 | 5.13 | 0 | 0 | 0 |
| [10](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/10-conversations/summary.json) | 69 | 69 | 10.35 | 10.35 | 0 | 0 | 0 |
| [20](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/20-conversations/summary.json) | 147 | 147 | 22.30 | 22.30 | 0 | 0 | 0 |

## Peak sampled worker gauges

Each cell is the highest sampled value for that gauge. Peaks in a row can come from different scrapes.

| Conversations | Deployment | Worker | Running | Waiting | Capacity wait | Deferred | KV fetch queued | KV fetch in progress | KV fetch complete, waiting | GPU KV use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | Shared MP | P | 3 | 2 | 0 | 2 | 0 | 0 | 0 | 7.6% |
| 5 | Shared MP | D | 3 | 5 | 0 | 5 | 0 | 5 | 0 | 7.6% |
| 10 | Shared MP | P | 4 | 10 | 0 | 10 | 0 | 0 | 0 | 20.2% |
| 10 | Shared MP | D | 4 | 10 | 0 | 10 | 2 | 10 | 3 | 15.8% |
| 20 | Shared MP | P | 5 | 16 | 0 | 16 | 0 | 0 | 0 | 46.5% |
| 20 | Shared MP | D | 3 | 20 | 0 | 20 | 3 | 20 | 4 | 34.3% |
| 5 | NIXL only | P | 3 | 2 | 2 | 0 | Unavailable | Unavailable | Unavailable | 8.6% |
| 5 | NIXL only | D | 3 | 5 | 0 | 5 | 0 | 5 | 1 | 7.8% |
| 10 | NIXL only | P | 4 | 6 | 6 | 0 | Unavailable | Unavailable | Unavailable | 22.9% |
| 10 | NIXL only | D | 5 | 10 | 0 | 10 | 0 | 10 | 10 | 16.4% |
| 20 | NIXL only | P | 4 | 14 | 14 | 0 | Unavailable | Unavailable | Unavailable | 47.7% |
| 20 | NIXL only | D | 11 | 20 | 0 | 20 | 0 | 20 | 3 | 34.5% |

## Shared MP worker prefix and latency counters

Means use each worker's native histogram sum and sample-count deltas. The sample count appears in parentheses. TTFT starts when the request arrives at that worker.

| Conversations | Worker | Local prefix tokens | External prefix tokens | Mean queue (ms) · samples | Mean TTFT (ms) · samples |
| --- | --- | --- | --- | --- | --- |
| 5 | P | 9,152 | 0 | 97.9 (34) | 366.5 (34) |
| 5 | D | 9,152 | 36,233 | 964.6 (34) | 1,032.0 (34) |
| 10 | P | 22,656 | 0 | 140.0 (69) | 412.5 (69) |
| 10 | D | 21,440 | 73,158 | 2,139.1 (69) | 2,211.4 (69) |
| 20 | P | 45,568 | 0 | 244.2 (147) | 555.1 (147) |
| 20 | D | 44,352 | 157,470 | 4,670.3 (147) | 4,732.8 (147) |

## Direct shared-cache smoke probe

The probe sent one prompt directly to P and repeated it on a cold decode GPU. The concurrent PD runs used the proxy and have their own counters.

| Evidence | Prompt tokens | Completed seed stores | Extra LMCache tokens at decode | Chunks restored to decode GPU | Matching output token IDs |
| --- | --- | --- | --- | --- | --- |
| [Probe summary](raw/results.va6uTc/cache-probe/summary.json) | 702 | 1 | 512 | 2 | Yes |

## Archived captures

[Original cluster archive](mp-concurrent-31926.tar.gz) · [SHA-256 checksums](SHA256SUMS) · [Cluster-generated report](raw/concurrent.GCy918/README.md)

| Concurrent conversations | Native metrics from P, D, and LMCache |
| ---: | --- |
| 5 | [Timestamped scrapes](raw/concurrent.GCy918/results.BIRMs7/pd/native-metrics.jsonl.gz) |
| 10 | [Timestamped scrapes](raw/concurrent.GCy918/results.A7w6Tc/pd/native-metrics.jsonl.gz) |
| 20 | [Timestamped scrapes](raw/concurrent.GCy918/results.Qa8bZR/pd/native-metrics.jsonl.gz) |
