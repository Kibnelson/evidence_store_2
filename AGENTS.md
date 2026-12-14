# Upstream PD branch rules

- Keep `third_party/checkouts/vllm` and `third_party/checkouts/lmcache` as complete Git-tracked snapshots of the upstream trees recorded in [source provenance](third_party/UPSTREAM.md).
- Use the upstream URLs as provenance. Stage the source files from the project clone or bundle, and keep build artifacts in job scratch.
- Verify the tracked snapshots with `bash scripts/upstream_pd_sources.sh verify` before running. The launcher builds from detached scratch checkouts at the exact upstream commits with empty Git remote lists. Preserve local edits and investigate if verification fails.
- Put experimental changes to the tracked source files on a separate project branch. Commit those changes in the project repository so they remain separate from this upstream baseline.
