# Colocated Blend branch rules

- Keep `third_party/checkouts/vllm`, `third_party/checkouts/lmcache`, and `third_party/checkouts/lmcache_inprocess` as complete Git-tracked snapshots of the upstream trees recorded in [source provenance](third_party/UPSTREAM.md).
- Use the upstream URLs as provenance. The runbook clones and builds from EvidenceStore in job-specific scratch. Keep manifests, source builds, download caches, and results on the Slurm shared filesystem. Serving IPC uses node-local temporary storage.
- Compiling may create local artifacts in the disposable checkout. Preserve the tracked upstream files. Run `bash scripts/upstream_pd_sources.sh verify` when you need a source audit of a clean checkout.
- Put experimental changes to the tracked source files on a separate project branch. Commit those changes in the project repository so they remain separate from this upstream baseline.
