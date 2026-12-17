# Concurrent PD with LMCache P2P

One prefill GPU and one decode GPU serve a concurrent cohort. Each conversation sends its turns in order.
Model `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, chat layout, 4,096-token context. Frozen cohort SHA-256 `1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d`.

## NIXL handoff

The P2P replay uses NIXL and LMCacheMP through vLLM's MultiConnector. NIXL counters come from D.

| Conversations | Deployment | Verified turns | NIXL transfers | NIXL bytes | NIXL GiB | Failures | P2P minus baseline (bytes) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [5](results.ldorRT/pd/summary.json) | P2P | 34 | 34 | 5,511,315,456 | 5.13 | 0 | — |
| [10](results.GxCCsM/pd/summary.json) | P2P | 69 | 69 | 11,117,002,752 | 10.35 | 0 | — |
| [20](results.GtYxSy/pd/summary.json) | P2P | 147 | 147 | 23,942,135,808 | 22.30 | 0 | — |

## LMCache activity

Each P2P worker has its own LMCache server. Peer chunks count transfers into the receiving server's CPU cache. GPU restores count LMCache loads from a server to a GPU. Lookup hits count matching tokens and can occur alongside NIXL handoff. Store samples count completed transfers with measured payload.
The Shared MP row gives the combined totals from one server. Each column is an aggregate of the run.

| Conversations | Deployment | Cache server | Lookups | Lookup hit tokens | Store samples | Chunks written to CPU | Peer chunks staged in CPU | Chunks restored to GPU | Chunks evicted from CPU | CPU budget GiB | Peak CPU GiB | Transfer drain status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 34 | 0 | 39 | 132 | 0 | 0 | 42 | 4 | 3.80 | Drained |
| 5 | P2P | D | 34 | 0 | 16 | 132 | 69 | 0 | 56 | 4 | 3.34 | Drained |
| 10 | P2P | P | 69 | 0 | 76 | 261 | 0 | 0 | 178 | 4 | 3.76 | Drained |
| 10 | P2P | D | 69 | 1,024 | 31 | 261 | 135 | 0 | 173 | 4 | 3.66 | Drained |
| 20 | P2P | P | 147 | 0 | 153 | 527 | 0 | 0 | 447 | 4 | 3.97 | Drained |
| 20 | P2P | D | 147 | 0 | 72 | 564 | 284 | 0 | 474 | 4 | 3.94 | Drained |

## Peak sampled worker gauges

Peaks are per metric and can come from different scrapes.

| Conversations | Deployment | Worker | Running | Waiting | Capacity wait | Deferred | KV fetch in progress | GPU KV use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 3 | 5 | 0 | 5 | 0 | 7.3% |
| 5 | P2P | D | 5 | 5 | 0 | 5 | 5 | 7.3% |
| 10 | P2P | P | 3 | 10 | 1 | 10 | 0 | 21.4% |
| 10 | P2P | D | 9 | 10 | 0 | 10 | 10 | 16.6% |
| 20 | P2P | P | 4 | 19 | 3 | 19 | 0 | 45.4% |
| 20 | P2P | D | 5 | 20 | 0 | 20 | 20 | 35.3% |

## Worker prefix and latency counters

Means use native histogram deltas, with sample counts in parentheses. TTFT starts at arrival at that worker. External prefix totals include all connectors.

| Conversations | Deployment | Worker | Local prefix tokens | External prefix tokens | Mean queue (ms) · samples | Mean TTFT (ms) · samples |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 9,152 | 0 | 89.3 (34) | 364.4 (34) |
| 5 | P2P | D | 9,152 | 36,233 | 1,022.5 (34) | 1,087.3 (34) |
| 10 | P2P | P | 22,656 | 0 | 142.1 (69) | 405.8 (69) |
| 10 | P2P | D | 21,440 | 73,158 | 2,151.9 (69) | 2,210.9 (69) |
| 20 | P2P | P | 45,568 | 0 | 254.3 (147) | 565.3 (147) |
| 20 | P2P | D | 44,352 | 157,470 | 4,559.9 (147) | 4,618.4 (147) |

## Direct P2P cache probe

The smoke probe seeds one prompt on P and repeats it on a cold D GPU. The probe has its own peer and GPU restore counters. The concurrent replay sends requests through the PD proxy.

| Evidence | Prompt tokens | Seed stores | Peer chunks staged in D CPU | Chunks restored to D GPU | Extra LMCache tokens at D | Output tokens match |
| --- | --- | --- | --- | --- | --- | --- |
| [Probe summary](../results.pXIMc9/cache-probe/summary.json) | 702 | 1 | 2 | 2 | 512 | Yes |
