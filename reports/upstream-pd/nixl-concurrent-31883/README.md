# Concurrent NIXL replay on Slurm job 31883

Each run started a fresh prefill/decode pair on two NVIDIA RTX A5000 GPUs on gpu-grad-01. The client started the selected prefix of the frozen MT-RAG CLAPNQ Chat cohort together, then sent each conversation's turns in order. The workers used the vLLM scheduler defaults, a 4,096-token context, prefix caching, eager execution, and a 0.90 GPU memory setting. The engine logs report a 93,568-token GPU KV cache on each worker.

- [Runtime source commit](https://github.com/Kibnelson/evidence_store_2/commit/6ff68dcb480a7862577afe23d1d26fca6949f774) and [build receipt](common/build-receipt.json)
- Replay launcher commit bfeb689eb2be987d6f6f51e65f971580ffba18de in [launcher-commit.txt](common/launcher-commit.txt)
- [GPU inventory](common/gpus.csv), [source pins](common/upstream-pins.tsv), [packages](common/packages.txt), and [build log](common/build.log)
- [Frozen CLAPNQ cohort](common/cohort.json.gz) and [smoke manifest](common/manifest.json)

## Native metrics and verified turns

| Concurrent conversations | Original attempt | Verified turns | P peak waiting | P peak KV use | D peak waiting | D peak KV use | NIXL GiB | Transfer failures |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [5](05-conversations/summary.json) | results.RShyZG | 34 | 2 | 8.6% | 5 | 7.8% | 5.13 | 0 |
| [10](10-conversations/summary.json) | results.n1zACe | 69 | 6 | 22.9% | 10 | 16.4% | 10.35 | 0 |
| [20](20-conversations/summary.json) | results.oO2S0G | 147 | 14 | 47.7% | 20 | 34.5% | 22.30 | 0 |

All 250 replies returned the exact frozen prompt tokens and eight generated token IDs. The means below use native histogram sum and count deltas. TTFT is measured from arrival at the worker shown in the column. Each worker's histogram count matched the verified turn count in its run.

| Concurrent conversations | Mean P queue (ms) | Mean D queue (ms) | Mean P TTFT (ms) | Mean D TTFT (ms) |
| ---: | ---: | ---: | ---: | ---: |
| 5 | 6.6 | 874.4 | 401.8 | 937.4 |
| 10 | 51.1 | 2,050.1 | 428.4 | 2,133.4 |
| 20 | 152.9 | 4,399.6 | 524.8 | 4,455.9 |

Prefill's peak capacity-wait counts were 2, 6, and 14. Decode's peak deferred counts were 5, 10, and 20. One scrape at 20 conversations showed 20 decode requests in KV fetch, zero running, and 22.38% of decode's usable KV slots occupied. These are aggregate observations from one run per load level with nested conversation sets.

Each attempt directory includes the original summary, per-turn responses, server logs, and native Prometheus output. The compressed JSON Lines capture contains timestamped scrapes from P and D. Plain Prometheus files give the before and after snapshots for each worker.

From this directory, run:

    sha256sum -c SHA256SUMS
