# Test upstream PD with shared LMCache MP on Slurm

Run one prefill worker, one decode worker, and one LMCache MP server on `gpu-grad-01`. The workers use `MultiConnector`. NIXL transfers the current prompt's KV from P to D. Both workers' MP connectors use the same LMCache endpoint for CPU offload and prefix reuse. [LMCache MP deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/deployment.rst#L121-L127) · [Pinned PD proxy](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py)

The input is frozen CLAPNQ Chat conversation `1534a095279f2cb888fb0bea17bd70da`, using Qwen3-4B-Instruct-2507 at revision `cdbee75f17c01a7cc42f958dc650907174af0554`. Its five prompts contain **702, 669, 723, 765, and 851 tokens**. The replay uses the exact token IDs and preset reference answers in the manifest. [Archived MT-RAG manifest](https://github.com/Kibnelson/evidence_store_2/blob/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

## 1. Stage the branch and workload

Run on your workstation from the `evidence_store_2_upstream_pd_mp` worktree. Use a GitHub CLI login with access to the archived MT-RAG result. The bundle stages the committed branch even when it is available only locally.

```bash
(
  set -euo pipefail
  umask 077
  stage="$(mktemp -d "${TMPDIR:-/tmp}/es2-upstream-pd-mp.XXXXXX")"
  git bundle create "$stage/upstream-pd.bundle" evidence_store_2_upstream_pd_mp
  gh api -H 'Accept: application/vnd.github.raw+json' \
    'repos/Kibnelson/evidence_store_2/contents/reports/lifecycle/mtrag-30750-nixl/manifest.json?ref=cdc7799812611f408781ec4c8570619dab301b9d' \
    > "$stage/manifest.json"
  (
    cd "$stage"
    printf '%s  manifest.json\n' 7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f |
      shasum -a 256 -c -
    shasum -a 256 upstream-pd.bundle manifest.json > SHA256SUMS
  )
  login="${ES2_SLURM_LOGIN:-nbore@teach-node-09.cs.mcgill.ca}"
  ssh "$login" 'umask 077; mkdir -p "$HOME/es2-upstream-pd-mp-inputs"'
  scp "$stage/upstream-pd.bundle" "$stage/manifest.json" "$stage/SHA256SUMS" \
    "$login:es2-upstream-pd-mp-inputs/"
)
```

## 2. Request two GPUs

Run on the login host. The build uses node-local `/tmp` and needs space for the CUDA environment, source clones, model, and download caches.

```bash
module load slurm
srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
  --gpus=2 -c 16 --mem=96G -t 04:00:00 --pty /bin/bash -l
```

## 3. Build and run

Run on the assigned GPU node. The smoke script builds in the job's scratch directory from clean pinned upstream checkouts. It needs `uv`, public upstream source access, the CUDA 13.2 runtime, and access to the pinned model. Set `ES2_PD_PORT_BASE` if the default loopback port range is busy. [Pinned vLLM CUDA install guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/getting_started/installation/gpu.cuda.inc.md#install-specific-revisions)

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the two-GPU Slurm allocation}"
  inputs="$HOME/es2-upstream-pd-mp-inputs"
  root="/tmp/$(id -un)/es2-upstream-pd-mp-$SLURM_JOB_ID"
  source_dir="$root/source"
  branch=evidence_store_2_upstream_pd_mp
  mkdir -p "$root"
  (cd "$inputs" && sha256sum -c SHA256SUMS)
  if [[ ! -d "$source_dir/.git" && ! -f "$source_dir/.git" ]]; then
    git clone --single-branch --no-tags --branch "$branch" \
      "$inputs/upstream-pd.bundle" "$source_dir"
  fi
  read -r expected _ < <(git bundle list-heads "$inputs/upstream-pd.bundle" "refs/heads/$branch")
  if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$expected" ]]; then
    printf 'Local checkout differs from the staged bundle. Use a fresh job scratch directory.\n' >&2
    exit 1
  fi
  cd "$source_dir"
  for component in vllm lmcache; do
    checkout="third_party/checkouts/$component"
    if [[ ! -e "$checkout/.git" ]]; then
      git submodule update --init --checkout -- "$checkout"
    fi
  done
  bash scripts/upstream_pd_smoke.sh "$inputs/manifest.json" "$root"
)
```

## 4. Check both transfer paths

- In the PD replay, verify all five turns return the exact prompt token IDs and generated tokens. Decoder NIXL metrics must show a positive transfer on the first cold turn and zero failures.
- The shared LMCache server's `/status` should show both GPU registrations. The cache probe verifies a GPU-to-CPU store before requesting the cached prefix. [LMCache status API](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/http_api.rst#L403-L428)
- The separate LMCache-only probe warms Turn 1 on engine A, then sends the same prompt to a fresh engine B. A positive count of chunks loaded to B's GPU confirms reuse across engines. Both engines connect to the same MP server. The NIXL transfer counts from the PD replay establish the separate request handoff. [LMCache successful chunk-load metric](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/observability/metrics.rst#L681-L694)
- Open `cache-probe/summary.json` for the shared-cache proof and `pd/summary.json` for the five-turn replay. The results directory also contains the source verification reports, responses, logs, and raw metrics. Both submodules should report their pinned commits and clean trees before and after the run.
