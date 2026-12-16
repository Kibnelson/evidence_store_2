# Shared LMCache MP and NIXL-only replay

Shared LMCache found matching KV in CPU at every load level. **Neither worker restored any chunks from LMCache during concurrent PD.** The separate direct cache probe restored 512 tokens into a cold GPU, showing that the restore path worked when selected.

Jobs `31926` (shared MP) and `31883` (NIXL only) used the same two RTX A5000 GPUs, driver `595.71.05`, Qwen3-4B-Instruct-2507 revision, frozen MT-RAG Chat cohort, and 4,096-token context limit. Each load level started fresh workers and sent the selected conversations together. Each conversation sent its turns in order. The MP run added one shared 8 GiB CPU cache with 256-token chunks and LRU eviction. [MP runbook](../../../docs/upstream-pd-mtrag-runbook.md#6-run-5-10-and-20-concurrent-conversations) · [NIXL-only measurements](https://github.com/Kibnelson/evidence_store_2/blob/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883/README.md)

[Native metrics and matched summaries](native-metrics.md) · [Download the full capture archive](mp-concurrent-31926.tar.gz) · [SHA-256 checksums](SHA256SUMS)

## Shared CPU cache activity

| Concurrent conversations | Verified turns | CPU lookup-hit tokens | Chunks written to CPU | CPU chunks evicted | Chunks restored to GPU | Peak CPU cache use |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 34 | 19,968 | 132 | 0 | 0 | 4.64 GiB (58.0%) |
| 10 | 69 | 41,216 | 261 | 111 | 0 | 6.75 GiB (84.4%) |
| 20 | 147 | 82,944 | 584 | 421 | 0 | 7.10 GiB (88.8%) |

- The server completed 68, 138, and 294 lookups, or two per verified turn in aggregate. Lookup-hit tokens count matches the server found. The restore counter measures how many chunks actually moved from shared CPU memory into a GPU.
- P accounted for 40, 75, and 163 store samples. D accounted for zero at 5 and 10 conversations and two at 20. A store sample can cover multiple chunks. The server reported drained transfers at the end of every load level.
- Evictions count chunks removed from the shared CPU tier. A key can be written and evicted more than once. CPU eviction totals and sampled GPU KV occupancy measure different tiers.

## NIXL handoff and worker queues

| Concurrent conversations | NIXL transfers in each deployment | NIXL bytes in each deployment | P mean queue, NIXL only → MP (ms) | D mean queue, NIXL only → MP (ms) | D mean TTFT, NIXL only → MP (ms) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 34 | 5,511,315,456 | 6.6 → 97.9 | 874.4 → 964.6 | 937.4 → 1,032.0 |
| 10 | 69 | 11,117,002,752 | 51.1 → 140.0 | 2,050.1 → 2,139.1 | 2,133.4 → 2,211.4 |
| 20 | 147 | 23,942,135,808 | 152.9 → 244.2 | 4,399.6 → 4,670.3 | 4,455.9 → 4,732.8 |

Both deployments recorded zero NIXL failures. Their transfer counts and byte totals match exactly at all three load levels. GPU-local prefix hit counts also match on each worker. At 20 conversations, D counted 44,352 GPU-local prefix tokens and 157,470 tokens from the peer prefill worker in each deployment. Those two counts account for all 201,822 prompt tokens at that load level.

At 20 conversations, P on shared MP showed up to 16 deferred waiters and zero sampled capacity waiters. P on NIXL only showed up to 14 capacity waiters and zero sampled deferred waiters. D reached 20 deferred waiters in both runs.

The pinned vLLM connector queries both connectors and can defer admission while a lookup is pending. When both offer KV, the configured order gives NIXL priority. This lets LMCache lookups and offloads happen alongside the NIXL handoff. The sampled deferrals and queue differences come from one run per configuration. Per-request timing would be needed to assign those differences to connector lookups. [Pinned connector selection](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/vllm/distributed/kv_transfer/kv_connector/v1/multi_connector.py#L492-L539)

## Direct shared-cache probe

The probe sent the same 702-token prompt directly to P and then to D. D started with zero GPU-local prefix hits and loaded **two 256-token chunks** from the shared CPU cache. Both responses returned identical generated token IDs. The concurrent PD runs used the proxy and fresh cache processes.

## Evidence

- The archived MP campaign preserves the native scrapes and per-turn receipts from `mp/results/31926/concurrent.GCy918` on the cluster. Its three attempt directories are `results.BIRMs7`, `results.A7w6Tc`, and `results.Qa8bZR`.
- The local MP and NIXL summaries match on ordered prompt receipts and the full decoder NIXL counter deltas. The before-and-after native scrapes include D's prefix token counts by source. [Published NIXL-only report and receipts](https://github.com/Kibnelson/evidence_store_2/tree/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883)

## Raw files

The three attempt directories contain every returned turn, worker logs, Prometheus snapshots, and the timestamped native scrapes. The archive also contains the direct cache probe and the five-turn PD smoke run.

| Concurrent conversations | Attempt files | Original summary | Shared LMCache snapshots | Decoder snapshots | Full native time series |
| ---: | --- | --- | --- | --- | --- |
| 5 | [Browse](raw/concurrent.GCy918/results.BIRMs7/) | [JSON](raw/concurrent.GCy918/results.BIRMs7/pd/summary.json) | [Before](raw/concurrent.GCy918/results.BIRMs7/pd/lmcache-before.prom) · [After](raw/concurrent.GCy918/results.BIRMs7/pd/lmcache-after.prom) | [Before](raw/concurrent.GCy918/results.BIRMs7/pd/decode-before.prom) · [After](raw/concurrent.GCy918/results.BIRMs7/pd/decode-after.prom) | [JSONL gzip](raw/concurrent.GCy918/results.BIRMs7/pd/native-metrics.jsonl.gz) |
| 10 | [Browse](raw/concurrent.GCy918/results.A7w6Tc/) | [JSON](raw/concurrent.GCy918/results.A7w6Tc/pd/summary.json) | [Before](raw/concurrent.GCy918/results.A7w6Tc/pd/lmcache-before.prom) · [After](raw/concurrent.GCy918/results.A7w6Tc/pd/lmcache-after.prom) | [Before](raw/concurrent.GCy918/results.A7w6Tc/pd/decode-before.prom) · [After](raw/concurrent.GCy918/results.A7w6Tc/pd/decode-after.prom) | [JSONL gzip](raw/concurrent.GCy918/results.A7w6Tc/pd/native-metrics.jsonl.gz) |
| 20 | [Browse](raw/concurrent.GCy918/results.Qa8bZR/) | [JSON](raw/concurrent.GCy918/results.Qa8bZR/pd/summary.json) | [Before](raw/concurrent.GCy918/results.Qa8bZR/pd/lmcache-before.prom) · [After](raw/concurrent.GCy918/results.Qa8bZR/pd/lmcache-after.prom) | [Before](raw/concurrent.GCy918/results.Qa8bZR/pd/decode-before.prom) · [After](raw/concurrent.GCy918/results.Qa8bZR/pd/decode-after.prom) | [JSONL gzip](raw/concurrent.GCy918/results.Qa8bZR/pd/native-metrics.jsonl.gz) |

[Direct cache probe files](raw/results.va6uTc/cache-probe/) · [Original cluster report](raw/concurrent.GCy918/README.md)

Verify the downloaded archive and unpacked files from this report directory.

```bash
sha256sum -c SHA256SUMS
```
