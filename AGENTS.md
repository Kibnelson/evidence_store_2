# Upstream PD branch rules

- Keep `third_party/checkouts/vllm` and `third_party/checkouts/lmcache` as complete Git-tracked snapshots of the upstream trees recorded in [source provenance](third_party/UPSTREAM.md).
- Use the upstream URLs as provenance. Clone EvidenceStore once per deployment and Slurm allocation and build from its tracked source directories in job-specific scratch. Follow the Blend runbook for the shared build location. Serving IPC stays on the GPU node.
- Compiling may create local artifacts in the disposable checkout. Preserve the tracked upstream files. Run `bash scripts/upstream_pd_sources.sh verify` when you need a source audit of a clean checkout.
- Put experimental changes to the tracked source files on a separate project branch. Commit those changes in the project repository so they remain separate from this upstream baseline.
