# Upstream PD branch rules

- Keep `third_party/checkouts/vllm` and `third_party/checkouts/lmcache` at the verified upstream commits and trees listed in the README. Keep both gitlinks and the official submodule URLs fixed on this branch.
- Do not patch the upstream code, add trace hooks, write build artifacts into the checkouts, or add other source checkouts to this branch. Use separate scratch space for builds, environments, inputs, and results.
- Verify both checkouts are detached and clean at the expected commits before and after each run. Stop and investigate any mismatch. Preserve local changes if a checkout fails verification.
- Keep experiment code changes in the lifecycle worktree. Runbook updates may document how to launch and verify the pinned upstream code.
