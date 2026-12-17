# Concurrent PD with LMCache P2P

One prefill GPU and one decode GPU serve a concurrent cohort. Each conversation sends its turns in order.
Model `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, chat layout, 4,096-token context. Frozen cohort SHA-256 `1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d`.

## NIXL handoff

The P2P replay uses NIXL and LMCacheMP through vLLM's MultiConnector. NIXL counters come from D.

Each baseline matches the cohort SHA-256, ordered conversation and prompt receipts, model, revision, layout, and context limit.

| Conversations | Deployment | Verified turns | NIXL transfers | NIXL bytes | NIXL GiB | Failures | P2P minus baseline (bytes) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [5](raw/concurrent.BSIWFy/results.ldorRT/pd/summary.json) | P2P | 34 | 34 | 5,511,315,456 | 5.13 | 0 | — |
| [5](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/05-conversations/summary.json) | NIXL only | 34 | 34 | 5,511,315,456 | 5.13 | 0 | +0 |
| [5](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/raw/concurrent.GCy918/results.BIRMs7/pd/summary.json) | Shared MP | 34 | 34 | 5,511,315,456 | 5.13 | 0 | +0 |
| [10](raw/concurrent.BSIWFy/results.GxCCsM/pd/summary.json) | P2P | 69 | 69 | 11,117,002,752 | 10.35 | 0 | — |
| [10](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/10-conversations/summary.json) | NIXL only | 69 | 69 | 11,117,002,752 | 10.35 | 0 | +0 |
| [10](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/raw/concurrent.GCy918/results.A7w6Tc/pd/summary.json) | Shared MP | 69 | 69 | 11,117,002,752 | 10.35 | 0 | +0 |
| [20](raw/concurrent.BSIWFy/results.GtYxSy/pd/summary.json) | P2P | 147 | 147 | 23,942,135,808 | 22.30 | 0 | — |
| [20](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/20-conversations/summary.json) | NIXL only | 147 | 147 | 23,942,135,808 | 22.30 | 0 | +0 |
| [20](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/raw/concurrent.GCy918/results.Qa8bZR/pd/summary.json) | Shared MP | 147 | 147 | 23,942,135,808 | 22.30 | 0 | +0 |

## LMCache activity

Each P2P worker has its own LMCache server. Peer chunks count transfers into the receiving server's CPU cache. GPU restores count LMCache loads from a server to a GPU. CPU writes can include peer chunks admitted to the local cache. Store samples count completed GPU-to-CPU transfers with measured payload.
The Shared MP row gives the combined totals from one server.

| Conversations | Deployment | Cache server | Lookups | Local CPU lookup-hit tokens | Store samples | Chunks written to CPU | Peer chunks staged in CPU | Chunks restored to GPU | Chunks evicted from CPU | CPU budget GiB | Peak CPU GiB | Transfer drain status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 34 | 0 | 39 | 132 | 0 | 0 | 42 | 4 | 3.80 | Drained |
| 5 | P2P | D | 34 | 0 | 16 | 132 | 69 | 0 | 56 | 4 | 3.34 | Drained |
| 10 | P2P | P | 69 | 0 | 76 | 261 | 0 | 0 | 178 | 4 | 3.76 | Drained |
| 10 | P2P | D | 69 | 1,024 | 31 | 261 | 135 | 0 | 173 | 4 | 3.66 | Drained |
| 20 | P2P | P | 147 | 0 | 153 | 527 | 0 | 0 | 447 | 4 | 3.97 | Drained |
| 20 | P2P | D | 147 | 0 | 72 | 564 | 284 | 0 | 474 | 4 | 3.94 | Drained |
| 5 | Shared MP | P + D | 68 | 19,968 | 40 | 132 | — | 0 | 0 | 8 | 4.64 | Drained |
| 10 | Shared MP | P + D | 138 | 41,216 | 75 | 261 | — | 0 | 111 | 8 | 6.75 | Drained |
| 20 | Shared MP | P + D | 294 | 82,944 | 165 | 584 | — | 0 | 421 | 8 | 7.10 | Drained |

## Peak sampled worker gauges

Peaks are per metric and can come from different scrapes.

| Conversations | Deployment | Worker | Running | Waiting | Capacity wait | Deferred | KV fetch in progress | GPU KV use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 3 | 5 | 0 | 5 | 0 | 7.3% |
| 5 | P2P | D | 5 | 5 | 0 | 5 | 5 | 7.3% |
| 5 | NIXL only | P | 3 | 2 | 2 | 0 | Unavailable | 8.6% |
| 5 | NIXL only | D | 3 | 5 | 0 | 5 | 5 | 7.8% |
| 5 | Shared MP | P | 3 | 2 | 0 | 2 | 0 | 7.6% |
| 5 | Shared MP | D | 3 | 5 | 0 | 5 | 5 | 7.6% |
| 10 | P2P | P | 3 | 10 | 1 | 10 | 0 | 21.4% |
| 10 | P2P | D | 9 | 10 | 0 | 10 | 10 | 16.6% |
| 10 | NIXL only | P | 4 | 6 | 6 | 0 | Unavailable | 22.9% |
| 10 | NIXL only | D | 5 | 10 | 0 | 10 | 10 | 16.4% |
| 10 | Shared MP | P | 4 | 10 | 0 | 10 | 0 | 20.2% |
| 10 | Shared MP | D | 4 | 10 | 0 | 10 | 10 | 15.8% |
| 20 | P2P | P | 4 | 19 | 3 | 19 | 0 | 45.4% |
| 20 | P2P | D | 5 | 20 | 0 | 20 | 20 | 35.3% |
| 20 | NIXL only | P | 4 | 14 | 14 | 0 | Unavailable | 47.7% |
| 20 | NIXL only | D | 11 | 20 | 0 | 20 | 20 | 34.5% |
| 20 | Shared MP | P | 5 | 16 | 0 | 16 | 0 | 46.5% |
| 20 | Shared MP | D | 3 | 20 | 0 | 20 | 20 | 34.3% |

## Worker prefix and latency counters

Means use native histogram deltas, with sample counts in parentheses. TTFT starts at arrival at that worker. External prefix totals include all connectors.

| Conversations | Deployment | Worker | Local prefix tokens | External prefix tokens | Mean queue (ms) · samples | Mean TTFT (ms) · samples |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 9,152 | 0 | 89.3 (34) | 364.4 (34) |
| 5 | P2P | D | 9,152 | 36,233 | 1,022.5 (34) | 1,087.3 (34) |
| 5 | Shared MP | P | 9,152 | 0 | 97.9 (34) | 366.5 (34) |
| 5 | Shared MP | D | 9,152 | 36,233 | 964.6 (34) | 1,032.0 (34) |
| 10 | P2P | P | 22,656 | 0 | 142.1 (69) | 405.8 (69) |
| 10 | P2P | D | 21,440 | 73,158 | 2,151.9 (69) | 2,210.9 (69) |
| 10 | Shared MP | P | 22,656 | 0 | 140.0 (69) | 412.5 (69) |
| 10 | Shared MP | D | 21,440 | 73,158 | 2,139.1 (69) | 2,211.4 (69) |
| 20 | P2P | P | 45,568 | 0 | 254.3 (147) | 565.3 (147) |
| 20 | P2P | D | 44,352 | 157,470 | 4,559.9 (147) | 4,618.4 (147) |
| 20 | Shared MP | P | 45,568 | 0 | 244.2 (147) | 555.1 (147) |
| 20 | Shared MP | D | 44,352 | 157,470 | 4,670.3 (147) | 4,732.8 (147) |

## Direct P2P cache probe

The smoke probe seeds one prompt on P and repeats it on a cold D GPU. The probe has its own peer and GPU restore counters. The concurrent replay sends requests through the PD proxy.

| Evidence | Prompt tokens | Seed stores | Peer chunks staged in D CPU | Chunks restored to D GPU | Extra LMCache tokens at D | Output tokens match |
| --- | --- | --- | --- | --- | --- | --- |
| [Probe summary](raw/results.pXIMc9/cache-probe/summary.json) | 702 | 1 | 2 | 2 | 512 | Yes |

## Archived captures

[Original cluster archive](p2p-concurrent-32099.tar.gz) · [SHA-256 checksums](SHA256SUMS) · [Cluster-generated report](raw/concurrent.BSIWFy/README.md)

| Concurrent conversations | Native metrics from P, D, and both LMCache servers |
| ---: | --- |
| 5 | [Timestamped scrapes](raw/concurrent.BSIWFy/results.ldorRT/pd/native-metrics.jsonl.gz) |
| 10 | [Timestamped scrapes](raw/concurrent.BSIWFy/results.GxCCsM/pd/native-metrics.jsonl.gz) |
| 20 | [Timestamped scrapes](raw/concurrent.BSIWFy/results.GtYxSy/pd/native-metrics.jsonl.gz) |
