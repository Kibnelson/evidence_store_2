# Earlier 1P+3D comparison on Slurm job 32101

The three deployments ran in job `32101` using the P2P source build `35f200a` from job `31960`. P2P used launcher `aa0a288`. NIXL-only and shared MP used launcher `61c44d7`. The links lead to the original summary JSON.

One prefill GPU and 3 decode GPUs serve the cohort with round-robin decode routing. Each conversation sends its turns in order.
Model `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`, chat layout, 4,096-token context. Frozen cohort SHA-256 `1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d`.

## NIXL handoff

The P2P replay uses NIXL and LMCacheMP through vLLM's MultiConnector. NIXL totals come from native decoder counters.

Each baseline matches the cohort SHA-256, ordered conversation and prompt receipts, model, revision, layout, context limit, PD topology, and routing policy.

| Conversations | Deployment | Verified turns | NIXL transfers | NIXL bytes | NIXL GiB | Failures | P2P minus baseline (bytes) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [5](evidence/p2p/05-conversations/summary.json) | P2P | 34 | 34 | 6,134,169,600 | 5.71 | 0 | — |
| [5](evidence/nixl/05-conversations/summary.json) | NIXL only | 34 | 34 | 6,134,169,600 | 5.71 | 0 | +0 |
| [5](evidence/mp/05-conversations/summary.json) | Shared MP | 34 | 34 | 6,200,229,888 | 5.77 | 0 | -66,060,288 |
| [10](evidence/p2p/10-conversations/summary.json) | P2P | 69 | 69 | 12,485,394,432 | 11.63 | 0 | — |
| [10](evidence/nixl/10-conversations/summary.json) | NIXL only | 69 | 69 | 12,570,329,088 | 11.71 | 0 | -84,934,656 |
| [10](evidence/mp/10-conversations/summary.json) | Shared MP | 69 | 69 | 12,183,404,544 | 11.35 | 0 | +301,989,888 |
| [20](evidence/p2p/20-conversations/summary.json) | P2P | 147 | 147 | 26,452,426,752 | 24.64 | 0 | — |
| [20](evidence/nixl/20-conversations/summary.json) | NIXL only | 147 | 147 | 26,556,235,776 | 24.73 | 0 | -103,809,024 |
| [20](evidence/mp/20-conversations/summary.json) | Shared MP | 147 | 147 | 26,593,984,512 | 24.77 | 0 | -141,557,760 |

## Decode routing and NIXL by worker

Completed requests come from each decoder's native success counter.

| Conversations | Deployment | Decoder | Completed requests | NIXL transfers | NIXL bytes | NIXL GiB | Failures |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | D0 | 12 | 12 | 2,274,361,344 | 2.12 | 0 |
| 5 | P2P | D1 | 11 | 11 | 1,849,688,064 | 1.72 | 0 |
| 5 | P2P | D2 | 11 | 11 | 2,010,120,192 | 1.87 | 0 |
| 5 | NIXL only | D0 | 12 | 12 | 2,264,924,160 | 2.11 | 0 |
| 5 | NIXL only | D1 | 11 | 11 | 1,925,185,536 | 1.79 | 0 |
| 5 | NIXL only | D2 | 11 | 11 | 1,944,059,904 | 1.81 | 0 |
| 5 | Shared MP | D0 | 12 | 12 | 2,434,793,472 | 2.27 | 0 |
| 5 | Shared MP | D1 | 11 | 11 | 1,689,255,936 | 1.57 | 0 |
| 5 | Shared MP | D2 | 11 | 11 | 2,076,180,480 | 1.93 | 0 |
| 10 | P2P | D0 | 23 | 23 | 4,124,049,408 | 3.84 | 0 |
| 10 | P2P | D1 | 23 | 23 | 3,916,431,360 | 3.65 | 0 |
| 10 | P2P | D2 | 23 | 23 | 4,444,913,664 | 4.14 | 0 |
| 10 | NIXL only | D0 | 23 | 23 | 4,293,918,720 | 4.00 | 0 |
| 10 | NIXL only | D1 | 23 | 23 | 4,218,421,248 | 3.93 | 0 |
| 10 | NIXL only | D2 | 23 | 23 | 4,057,989,120 | 3.78 | 0 |
| 10 | Shared MP | D0 | 23 | 23 | 4,086,300,672 | 3.81 | 0 |
| 10 | Shared MP | D1 | 23 | 23 | 4,208,984,064 | 3.92 | 0 |
| 10 | Shared MP | D2 | 23 | 23 | 3,888,119,808 | 3.62 | 0 |
| 20 | P2P | D0 | 49 | 49 | 9,154,068,480 | 8.53 | 0 |
| 20 | P2P | D1 | 49 | 49 | 8,474,591,232 | 7.89 | 0 |
| 20 | P2P | D2 | 49 | 49 | 8,823,767,040 | 8.22 | 0 |
| 20 | NIXL only | D0 | 49 | 49 | 8,814,329,856 | 8.21 | 0 |
| 20 | NIXL only | D1 | 49 | 49 | 8,842,641,408 | 8.24 | 0 |
| 20 | NIXL only | D2 | 49 | 49 | 8,899,264,512 | 8.29 | 0 |
| 20 | Shared MP | D0 | 49 | 49 | 8,606,711,808 | 8.02 | 0 |
| 20 | Shared MP | D1 | 49 | 49 | 8,521,777,152 | 7.94 | 0 |
| 20 | Shared MP | D2 | 49 | 49 | 9,465,495,552 | 8.82 | 0 |

## LMCache activity

Each P2P worker has its own LMCache server. Peer chunks count transfers into the receiving server's CPU cache. GPU restores count LMCache loads from a server to a GPU. CPU writes can include peer chunks admitted to the local cache. Store samples count completed GPU-to-CPU transfers with measured payload.
The Shared MP row gives the combined totals from one server.

| Conversations | Deployment | Cache server | Lookups | Local CPU lookup-hit tokens | Store samples | Chunks written to CPU | Peer chunks staged in CPU | Chunks restored to GPU | Chunks evicted from CPU | CPU budget GiB | Peak CPU GiB | Transfer drain status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 34 | 0 | 35 | 132 | 0 | 0 | 92 | 2 | 1.97 | Drained |
| 5 | P2P | D0 | 12 | 0 | 5 | 54 | 29 | 0 | 9 | 2 | 1.62 | Drained |
| 5 | P2P | D1 | 11 | 0 | 5 | 43 | 19 | 0 | 0 | 2 | 1.51 | Drained |
| 5 | P2P | D2 | 11 | 0 | 3 | 48 | 33 | 0 | 9 | 2 | 1.51 | Drained |
| 10 | P2P | P | 69 | 0 | 64 | 232 | 0 | 0 | 189 | 2 | 1.93 | Drained |
| 10 | P2P | D0 | 23 | 0 | 7 | 98 | 66 | 0 | 57 | 2 | 1.69 | Drained |
| 10 | P2P | D1 | 23 | 0 | 12 | 92 | 50 | 0 | 55 | 2 | 1.65 | Drained |
| 10 | P2P | D2 | 23 | 0 | 11 | 92 | 42 | 0 | 47 | 2 | 1.79 | Drained |
| 20 | P2P | P | 147 | 0 | 129 | 446 | 0 | 0 | 406 | 2 | 1.97 | Drained |
| 20 | P2P | D0 | 49 | 0 | 30 | 205 | 78 | 0 | 163 | 2 | 1.97 | Drained |
| 20 | P2P | D1 | 49 | 0 | 20 | 198 | 118 | 0 | 158 | 2 | 1.83 | Drained |
| 20 | P2P | D2 | 49 | 0 | 24 | 204 | 104 | 0 | 160 | 2 | 1.90 | Drained |
| 5 | Shared MP | P + D0 + D1 + D2 | 68 | 21,248 | 34 | 132 | — | 0 | 0 | 8 | 4.64 | Drained |
| 10 | Shared MP | P + D0 + D1 + D2 | 138 | 38,400 | 72 | 261 | — | 0 | 110 | 8 | 6.54 | Drained |
| 20 | Shared MP | P + D0 + D1 + D2 | 294 | 64,512 | 189 | 642 | — | 0 | 486 | 8 | 6.68 | Drained |

## Peak sampled worker gauges

Peaks are per metric and can come from different scrapes.

| Conversations | Deployment | Worker | Running | Waiting | Capacity wait | Deferred | KV fetch in progress | GPU KV use |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 2 | 2 | 0 | 2 | 0 | 11.4% |
| 5 | P2P | D0 | 2 | 2 | 0 | 2 | 2 | 3.8% |
| 5 | P2P | D1 | 2 | 2 | 0 | 2 | 2 | 2.5% |
| 5 | P2P | D2 | 1 | 3 | 0 | 3 | 3 | 3.6% |
| 5 | NIXL only | P | 3 | 1 | 1 | 0 | Unavailable | 9.9% |
| 5 | NIXL only | D0 | 1 | 3 | 0 | 3 | 3 | 3.9% |
| 5 | NIXL only | D1 | 1 | 2 | 0 | 2 | 2 | 2.5% |
| 5 | NIXL only | D2 | 1 | 2 | 0 | 2 | 2 | 4.1% |
| 5 | Shared MP | P | 2 | 2 | 0 | 2 | 0 | 10.8% |
| 5 | Shared MP | D0 | 1 | 2 | 0 | 2 | 2 | 3.5% |
| 5 | Shared MP | D1 | 2 | 3 | 0 | 3 | 3 | 4.4% |
| 5 | Shared MP | D2 | 2 | 2 | 0 | 2 | 2 | 4.4% |
| 10 | P2P | P | 3 | 7 | 0 | 7 | 0 | 22.5% |
| 10 | P2P | D0 | 2 | 5 | 0 | 5 | 5 | 7.2% |
| 10 | P2P | D1 | 2 | 4 | 0 | 4 | 4 | 4.5% |
| 10 | P2P | D2 | 1 | 7 | 0 | 7 | 7 | 8.6% |
| 10 | NIXL only | P | 4 | 5 | 5 | 0 | Unavailable | 23.3% |
| 10 | NIXL only | D0 | 3 | 5 | 0 | 5 | 5 | 6.6% |
| 10 | NIXL only | D1 | 3 | 6 | 0 | 6 | 6 | 9.0% |
| 10 | NIXL only | D2 | 4 | 8 | 0 | 8 | 8 | 9.0% |
| 10 | Shared MP | P | 4 | 7 | 0 | 7 | 0 | 25.9% |
| 10 | Shared MP | D0 | 2 | 5 | 0 | 5 | 5 | 8.3% |
| 10 | Shared MP | D1 | 3 | 4 | 0 | 4 | 4 | 7.5% |
| 10 | Shared MP | D2 | 3 | 4 | 0 | 4 | 4 | 6.2% |
| 20 | P2P | P | 4 | 19 | 0 | 19 | 0 | 43.5% |
| 20 | P2P | D0 | 5 | 12 | 0 | 12 | 12 | 16.6% |
| 20 | P2P | D1 | 4 | 10 | 0 | 10 | 10 | 13.6% |
| 20 | P2P | D2 | 2 | 9 | 0 | 9 | 9 | 13.0% |
| 20 | NIXL only | P | 4 | 16 | 16 | 0 | Unavailable | 51.2% |
| 20 | NIXL only | D0 | 4 | 10 | 0 | 10 | 10 | 15.8% |
| 20 | NIXL only | D1 | 4 | 11 | 0 | 11 | 11 | 15.2% |
| 20 | NIXL only | D2 | 6 | 9 | 0 | 9 | 9 | 10.8% |
| 20 | Shared MP | P | 4 | 13 | 3 | 10 | 0 | 44.4% |
| 20 | Shared MP | D0 | 2 | 9 | 0 | 9 | 9 | 11.9% |
| 20 | Shared MP | D1 | 5 | 9 | 0 | 9 | 9 | 15.8% |
| 20 | Shared MP | D2 | 3 | 8 | 0 | 8 | 8 | 15.7% |

## Worker prefix and latency counters

Means use native histogram deltas, with sample counts in parentheses. TTFT starts at arrival at that worker. External prefix totals include all connectors.

| Conversations | Deployment | Worker | Local prefix tokens | External prefix tokens | Mean queue (ms) · samples | Mean TTFT (ms) · samples |
| --- | --- | --- | --- | --- | --- | --- |
| 5 | P2P | P | 9,152 | 0 | 55.4 (34) | 239.7 (34) |
| 5 | P2P | D0 | 2,752 | 15,040 | 1,150.1 (12) | 1,211.0 (12) |
| 5 | P2P | D1 | 512 | 12,194 | 1,212.0 (11) | 1,280.0 (11) |
| 5 | P2P | D2 | 1,664 | 13,223 | 1,180.4 (11) | 1,242.4 (11) |
| 5 | NIXL only | P | 9,152 | 0 | 1.3 (34) | 217.9 (34) |
| 5 | NIXL only | D0 | 2,752 | 14,864 | 947.1 (12) | 1,007.0 (12) |
| 5 | NIXL only | D1 | 1,472 | 12,745 | 537.0 (11) | 611.6 (11) |
| 5 | NIXL only | D2 | 704 | 12,848 | 831.6 (11) | 902.0 (11) |
| 5 | Shared MP | P | 9,152 | 0 | 58.3 (34) | 263.9 (34) |
| 5 | Shared MP | D0 | 1,472 | 16,109 | 696.4 (12) | 759.2 (12) |
| 5 | Shared MP | D1 | 1,856 | 11,052 | 1,331.9 (11) | 1,407.7 (11) |
| 5 | Shared MP | D2 | 1,152 | 13,744 | 954.0 (11) | 1,014.6 (11) |
| 10 | P2P | P | 22,656 | 0 | 101.0 (69) | 330.6 (69) |
| 10 | P2P | D0 | 4,992 | 27,208 | 2,669.7 (23) | 2,725.8 (23) |
| 10 | P2P | D1 | 3,968 | 25,879 | 1,814.4 (23) | 1,881.8 (23) |
| 10 | P2P | D2 | 3,200 | 29,351 | 3,917.8 (23) | 3,998.3 (23) |
| 10 | NIXL only | P | 22,656 | 0 | 34.3 (69) | 334.2 (69) |
| 10 | NIXL only | D0 | 3,456 | 28,347 | 1,921.6 (23) | 1,990.6 (23) |
| 10 | NIXL only | D1 | 4,544 | 27,810 | 2,116.4 (23) | 2,188.5 (23) |
| 10 | NIXL only | D2 | 3,584 | 26,857 | 2,564.8 (23) | 2,652.7 (23) |
| 10 | Shared MP | P | 22,656 | 0 | 52.4 (69) | 278.6 (69) |
| 10 | Shared MP | D0 | 4,608 | 27,077 | 2,893.7 (23) | 2,957.7 (23) |
| 10 | Shared MP | D1 | 5,120 | 27,757 | 2,427.1 (23) | 2,488.5 (23) |
| 10 | Shared MP | D2 | 4,480 | 25,556 | 2,162.6 (23) | 2,230.2 (23) |
| 20 | P2P | P | 45,568 | 0 | 186.7 (147) | 434.7 (147) |
| 20 | P2P | D0 | 10,176 | 60,428 | 7,181.3 (49) | 7,240.0 (49) |
| 20 | P2P | D1 | 10,752 | 55,866 | 6,405.0 (49) | 6,468.1 (49) |
| 20 | P2P | D2 | 6,400 | 58,200 | 5,096.7 (49) | 5,163.3 (49) |
| 20 | NIXL only | P | 45,568 | 0 | 98.3 (147) | 438.6 (147) |
| 20 | NIXL only | D0 | 9,600 | 58,165 | 5,747.6 (49) | 5,807.1 (49) |
| 20 | NIXL only | D1 | 9,280 | 58,542 | 5,384.6 (49) | 5,444.5 (49) |
| 20 | NIXL only | D2 | 7,744 | 58,491 | 3,500.3 (49) | 3,564.5 (49) |
| 20 | Shared MP | P | 45,568 | 0 | 175.1 (147) | 481.5 (147) |
| 20 | Shared MP | D0 | 9,856 | 56,906 | 5,124.1 (49) | 5,185.0 (49) |
| 20 | Shared MP | D1 | 10,176 | 56,016 | 5,652.4 (49) | 5,708.3 (49) |
| 20 | Shared MP | D2 | 6,336 | 62,532 | 6,046.3 (49) | 6,112.7 (49) |

## Direct P2P cache probe

The smoke probe seeds one prompt on P and repeats it on a cold D0 GPU. The probe has its own peer and GPU restore counters. The concurrent replay sends requests through the PD proxy.

| Evidence | Prompt tokens | Seed stores | Peer chunks staged in D0 CPU | Chunks restored to D0 GPU | Extra LMCache tokens at D0 | Output tokens match |
| --- | --- | --- | --- | --- | --- | --- |
| [Probe summary](evidence/p2p/smoke/cache-probe.json) | 702 | 1 | 2 | 2 | 512 | Yes |

## Smoke evidence

[NIXL-only smoke](evidence/nixl/smoke/summary.json) · [Shared MP smoke](evidence/mp/smoke/summary.json) · [P2P smoke](evidence/p2p/smoke/summary.json) · [P2P probe](evidence/p2p/smoke/cache-probe.json) · [Shared MP probe](evidence/mp/smoke/cache-probe.json)
