# MT-RAG trace 33348-results.X8qAA1

Start with the [trace report](analysis/README.md), [request timelines](analysis/timelines.jsonl), [storage and transfer metrics](analysis/metrics.json), and [K/V row comparisons](analysis/nixl-payloads.json). The [replay summary](pd/replay/mtrag/summary.json) links the original requests and responses.

The original Slurm capture is at `/home/slurm/llminference/nbore/es2-upstream-pd/kv-tracing/results/33348/mtrag.full.yQzHAs/results.X8qAA1`. The `raw/payloads/` directory there contains 10 BF16 files totaling 998,866,944 bytes. The branch carries their [checksums](PAYLOAD_SHA256SUMS).

Verify the branch files with `sha256sum -c SHA256SUMS` from this directory. For full re-analysis, copy the original `raw/payloads/` to this report's `raw/` directory and verify `PAYLOAD_SHA256SUMS` from there. Run the analyzer from the tracing checkout with `--require trace --require nixl-payload`.
