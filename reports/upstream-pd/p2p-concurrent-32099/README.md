# P2P, shared MP, and NIXL-only PD replay

The **1 prefill + 1 decode P2P sweep passed** at all three load levels. D fetched matching KV from P's LMCache into its CPU cache at every level. The concurrent runs recorded **zero LMCache-to-GPU restores** and exactly the same direct NIXL transfer counts and bytes as shared MP and NIXL only.

The three deployments used the same frozen MT-RAG Chat cohort, Qwen3-4B-Instruct-2507 revision, and 4,096-token context. The cache budgets were 8 GiB in one shared MP server and 4 GiB in each of the two P2P servers. Each load level started fresh workers and caches. [P2P runbook](../../../docs/upstream-pd-mtrag-runbook.md#6-run-5-10-and-20-concurrent-conversations) · [Shared MP and NIXL-only report](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/README.md)

[Native metrics and matched receipts](native-metrics.md) · [Full capture archive](p2p-concurrent-32099.tar.gz) · [SHA-256 checksums](SHA256SUMS)

## KV movement and eviction

| Concurrent conversations | Verified turns | P → D peer chunks staged in D CPU | P2P LMCache → GPU chunks | P2P CPU evictions P / D | NIXL transfers in each deployment | NIXL bytes in each deployment |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5 | 34 | 69 | 0 | 42 / 56 | 34 | 5,511,315,456 |
| 10 | 69 | 135 | 0 | 178 / 173 | 69 | 11,117,002,752 |
| 20 | 147 | 284 | 0 | 447 / 474 | 147 | 23,942,135,808 |

- D's server fetched the peer chunks from P's CPU cache. P's server recorded zero fetches from D. The local CPU lookup counter and the peer-load counter measure distinct stages, so zero local CPU hit tokens can occur alongside a successful peer read.
- L1 write counts can include peer chunks admitted into CPU memory. The peer count can overlap the L1 write count. [LMCache prefetch controller](../../../third_party/checkouts/lmcache/lmcache/v1/distributed/storage_controllers/prefetch_controller.py#L1734-L1745) · [L1 write counter](../../../third_party/checkouts/lmcache/lmcache/v1/mp_observability/subscribers/metrics/l1.py#L46-L54)
- P2P recorded CPU evictions at five conversations, when shared MP recorded zero. At 20, P2P's two CPU caches peaked at 3.97 and 3.94 GiB of their respective 4 GiB budgets. Shared MP peaked at 7.10 GiB of its 8 GiB budget. These peaks are sampled separately. [Shared MP native metrics](https://github.com/Kibnelson/evidence_store_2/blob/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926/native-metrics.md)
- The direct P2P smoke probe repeated a 702-token prompt on a cold decode GPU. It read two peer chunks into D's CPU and restored both chunks, covering 512 tokens, to the GPU. The seed and reuse requests generated identical token IDs. All five separate PD smoke turns passed with zero NIXL failures.

## Mean worker queue time

| Concurrent conversations | NIXL-only P / D (ms) | Shared MP P / D (ms) | P2P P / D (ms) |
| ---: | ---: | ---: | ---: |
| 5 | 6.6 / 874.4 | 97.9 / 964.6 | 89.3 / 1,022.5 |
| 10 | 51.1 / 2,050.1 | 140.0 / 2,139.1 | 142.1 / 2,151.9 |
| 20 | 152.9 / 4,399.6 | 244.2 / 4,670.3 | 254.3 / 4,559.9 |

At 20 conversations, P2P's mean decode queue was 110.4 ms shorter than shared MP and 160.3 ms longer than NIXL only. These values come from one run per deployment and load level. Per-request timing would be needed to attribute the differences to peer-cache lookup or NIXL.

The direct probe proves that peer KV can reach the decode GPU. In the matched concurrent PD workload, the observed peer reads added CPU staging activity while direct GPU handoff volume stayed constant. A 1P + 3D replay would test a different question about reuse when requests can land on different decoders.

## Evidence

- Job `32099` reported the P2P results from `/home/slurm/llminference/nbore/es2-upstream-pd/p2p/results/32099/concurrent.BSIWFy/README.md`. The 5-, 10-, and 20-conversation attempts are `results.ldorRT`, `results.GxCCsM`, and `results.GtYxSy`. The direct probe is in `results.pXIMc9/cache-probe`.
- The archived summaries agree on the ordered prompt receipts and exact NIXL counter deltas at all three load levels. The Prometheus snapshots preserve the CPU cache and GPU worker counters. [NIXL-only archive](https://github.com/Kibnelson/evidence_store_2/tree/0355f354d062f702b2718f9fcb36f7079f77966d/reports/upstream-pd/nixl-concurrent-31883) · [Shared MP archive](https://github.com/Kibnelson/evidence_store_2/tree/5836c73174870238dd57b2b0073d49b278862e9f/reports/upstream-pd/mp-concurrent-31926)

## Raw files

Each attempt includes per-turn responses, worker and coordinator logs, both LMCache servers' status and Prometheus snapshots, and the full timestamped scrapes. The capture archive also includes the direct cache probe and the five-turn PD smoke.

| Concurrent conversations | Attempt files | Original summary | Prefill LMCache | Decode LMCache | Native time series |
| ---: | --- | --- | --- | --- | --- |
| 5 | [Browse](raw/concurrent.BSIWFy/results.ldorRT/) | [JSON](raw/concurrent.BSIWFy/results.ldorRT/pd/summary.json) | [Before](raw/concurrent.BSIWFy/results.ldorRT/pd/lmcache_prefill-before.prom) · [After](raw/concurrent.BSIWFy/results.ldorRT/pd/lmcache_prefill-after.prom) | [Before](raw/concurrent.BSIWFy/results.ldorRT/pd/lmcache_decode-before.prom) · [After](raw/concurrent.BSIWFy/results.ldorRT/pd/lmcache_decode-after.prom) | [JSONL gzip](raw/concurrent.BSIWFy/results.ldorRT/pd/native-metrics.jsonl.gz) |
| 10 | [Browse](raw/concurrent.BSIWFy/results.GxCCsM/) | [JSON](raw/concurrent.BSIWFy/results.GxCCsM/pd/summary.json) | [Before](raw/concurrent.BSIWFy/results.GxCCsM/pd/lmcache_prefill-before.prom) · [After](raw/concurrent.BSIWFy/results.GxCCsM/pd/lmcache_prefill-after.prom) | [Before](raw/concurrent.BSIWFy/results.GxCCsM/pd/lmcache_decode-before.prom) · [After](raw/concurrent.BSIWFy/results.GxCCsM/pd/lmcache_decode-after.prom) | [JSONL gzip](raw/concurrent.BSIWFy/results.GxCCsM/pd/native-metrics.jsonl.gz) |
| 20 | [Browse](raw/concurrent.BSIWFy/results.GtYxSy/) | [JSON](raw/concurrent.BSIWFy/results.GtYxSy/pd/summary.json) | [Before](raw/concurrent.BSIWFy/results.GtYxSy/pd/lmcache_prefill-before.prom) · [After](raw/concurrent.BSIWFy/results.GtYxSy/pd/lmcache_prefill-after.prom) | [Before](raw/concurrent.BSIWFy/results.GtYxSy/pd/lmcache_decode-before.prom) · [After](raw/concurrent.BSIWFy/results.GtYxSy/pd/lmcache_decode-after.prom) | [JSONL gzip](raw/concurrent.BSIWFy/results.GtYxSy/pd/native-metrics.jsonl.gz) |

[Direct peer probe](raw/results.pXIMc9/cache-probe/summary.json) · [Five-turn PD smoke](raw/results.pXIMc9/pd/summary.json) · [Original cluster report](raw/concurrent.BSIWFy/README.md)

Run the checksum check from this directory in a checkout of the branch.

```bash
sha256sum -c SHA256SUMS
```

## Source and configuration

Job `32099` reused the completed runtime from job `31960`. The raw attempts preserve the runtime commit, launcher commit, GPU inventory, and build logs. [Build receipt](raw/concurrent.BSIWFy/results.ldorRT/build-receipt.json) · [Runtime commit](raw/concurrent.BSIWFy/results.ldorRT/source-commit.txt) · [Launcher commit](raw/concurrent.BSIWFy/results.ldorRT/launcher-commit.txt) · [Upstream source pins](raw/concurrent.BSIWFy/results.ldorRT/upstream-pins.tsv)

[P2P server launcher](../../../scripts/upstream_pd_p2p.sh) · [PD launcher](../../../scripts/upstream_pd_smoke.sh) · [Concurrent replay client](../../../scripts/upstream_pd_p2p_load.py) · [Report generator](../../../scripts/upstream_pd_p2p_report.py) · [Frozen cohort](../../../workloads/upstream_pd_clapnq_25.json.gz)
