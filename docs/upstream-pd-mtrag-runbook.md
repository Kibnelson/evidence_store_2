# MT-RAG smoke test for upstream PD with LMCache P2P

Use two Slurm GPUs on `gpu-grad-01`. Each of the two vLLM workers has its own LMCache server with a CPU cache. Both servers discover each other through one coordinator. The smoke uses localhost to test peer KV reads on one node. Cross-node RDMA throughput requires a separate multi-node test. [Upstream localhost P2P test](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/p2p.rst#L216-L289)

The workload is CLAPNQ conversation `1534a095279f2cb888fb0bea17bd70da` from MT-RAG. Its five frozen Chat prompts contain 702, 669, 723, 765, and 851 tokens. Each saved prompt contains the prior reference answers. The smoke submits the saved token IDs with the same Qwen3-4B model revision as the archived run. [Published MT-RAG manifest](https://github.com/Kibnelson/evidence_store_2/blob/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

## 1. Stage the branch and workload

Run from the `evidence_store_2_upstream_pd_p2p` worktree on your workstation. This uses the committed branch and a `gh` login with access to the archived manifest. The Git bundle keeps the branch runnable before it is published.

```bash
(
  set -euo pipefail
  umask 077
  stage="$(mktemp -d "${TMPDIR:-/tmp}/es2-upstream-pd-p2p.XXXXXX")"
  git bundle create "$stage/upstream-pd-p2p.bundle" evidence_store_2_upstream_pd_p2p
  gh api -H 'Accept: application/vnd.github.raw+json' \
    'repos/Kibnelson/evidence_store_2/contents/reports/lifecycle/mtrag-30750-nixl/manifest.json?ref=cdc7799812611f408781ec4c8570619dab301b9d' \
    > "$stage/manifest.json"
  (
    cd "$stage"
    printf '%s  manifest.json\n' 7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f |
      shasum -a 256 -c -
    shasum -a 256 upstream-pd-p2p.bundle manifest.json > SHA256SUMS
  )
  login="${ES2_SLURM_LOGIN:-nbore@teach-node-09.cs.mcgill.ca}"
  ssh "$login" 'umask 077; mkdir -p "$HOME/es2-upstream-pd-p2p-inputs"'
  scp "$stage/upstream-pd-p2p.bundle" "$stage/manifest.json" "$stage/SHA256SUMS" \
    "$login:es2-upstream-pd-p2p-inputs/"
)
```

## 2. Request two GPUs

Start a tmux session on `teach-node-09` so you can reconnect to the allocation.

```bash
tmux new-session -A -s es2-upstream-pd-p2p /bin/bash -il
```

Inside that session, load Slurm and start the job.

```bash
module unload slurm 2>/dev/null || true
module load slurm &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=2 -c 16 --mem=96G -t 04:00:00 --pty /bin/bash -l
```

## 3. Build and run the smoke

Run inside the allocation. The first run needs `uv`, a CUDA 13.2-capable driver, access to the pinned upstream sources and model, and node-local storage for the environment and model. The run directory is printed and each attempt starts with fresh cache servers and workers. Set `ES2_PD_PORT_BASE` to an unused loopback port range if other jobs already use the default ports. [Pinned vLLM installation guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/getting_started/installation/gpu.cuda.inc.md#install-specific-revisions)

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the two-GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01
  root="/tmp/$(id -un)/es2-upstream-pd-p2p-$SLURM_JOB_ID"
  inputs="$HOME/es2-upstream-pd-p2p-inputs"
  source_dir="$root/source"
  branch=evidence_store_2_upstream_pd_p2p
  mkdir -p "$root"
  df -h "$root"
  (cd "$inputs" && sha256sum -c SHA256SUMS)
  if [[ ! -d "$source_dir/.git" ]]; then
    git clone --single-branch --no-tags --branch "$branch" \
      "$inputs/upstream-pd-p2p.bundle" "$source_dir"
  fi
  read -r expected _ < <(git bundle list-heads "$inputs/upstream-pd-p2p.bundle" "refs/heads/$branch")
  if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$expected" ]]; then
    printf 'Local checkout differs from the staged bundle. Use a fresh job scratch directory.\n' >&2
    exit 1
  fi
  cd "$source_dir"
  bash scripts/upstream_pd_smoke.sh "$inputs/manifest.json" "$root"
)
```

## 4. Read the result

1. **LMCache peer read.** The coordinator and two cache servers start first. Each server must report `p2p_state=registered` and exactly one peer, the other server. The smoke sends the first 702-token prompt directly to a fresh worker A. After A has populated its LMCache, the same prompt goes to cold worker B. These workers use `LMCacheMPConnector`. A starts with zero LMCache hits. B must report at least 512 LMCache tokens and zero local GPU hits. Its LMCache must record chunks read from the peer and chunks loaded into the engine. The two responses must return identical generated token IDs. [Upstream cold-peer check](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/p2p.rst#L256-L289) · [Upstream prefetch metrics](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/design/v1/mp_observability/METRICS.md#L193-L200)
2. **Native PD handoff.** Fresh workers and cache processes then run `MultiConnector` with `NixlConnector` and `LMCacheMPConnector` against the five frozen prompts via the pinned vLLM proxy. All five turn responses must return their original prompt IDs. Positive decoder NIXL transfers and bytes with zero failures on cold turn 1 show that prefill's KV reached decode. [Upstream PD connector setup](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst#L66-L88) · [Pinned proxy](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py)
3. **Evidence and source integrity.** Open `cache-probe/summary.json` for the peer-read proof and `pd/summary.json` for the five-turn replay. The final check reports both upstream source trees at the expected detached commits and clean before and after the run. The results directory also contains the cache status, coordinator membership, responses, metrics and process logs.
