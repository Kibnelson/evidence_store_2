# Test upstream PD with LMCache P2P on Slurm

Run one prefill and one decode worker on two GPUs, each with its own LMCache server. A coordinator lets the two servers discover each other for peer KV reads. The five-turn PD replay uses NIXL for the current request’s handoff. The peer probe exercises the localhost path for functional validation. [Pinned PD deployment](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/disaggregated_prefill.rst) · [Pinned localhost P2P setup](https://github.com/LMCache/LMCache/blob/bb3d7b6e935ae95811e72adf7741a97e816784b3/docs/source/mp/p2p.rst#L216-L289)

All three smoke tests replay the same five frozen Chat turns from MT-RAG CLAPNQ conversation `1534a095279f2cb888fb0bea17bd70da`. The prompt lengths are **702, 669, 723, 765, and 851 tokens**. The prompts include the prior reference answers and use the archived Qwen3-4B model revision. [Published MT-RAG manifest](https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

## Workspace layout

The runbook creates `/home/slurm/llminference/$(id -un)/es2-upstream-pd` with this layout.

```text
es2-upstream-pd/
  common/          frozen manifest, model files, uv downloads and Python installs
  nixl/
    sources/<commit>/ staged project and pinned upstream checkouts
    jobs/<job>/    NIXL-only build files and environment
    results/<job>/ logs, metrics, prompt responses and source receipts
  mp/
    sources/<commit>/ staged project and pinned upstream checkouts
    jobs/<job>/    shared LMCache MP runtime
    results/<job>/ shared LMCache MP results
  p2p/
    sources/<commit>/ staged project and pinned upstream checkouts
    jobs/<job>/    LMCache peer-to-peer runtime
    results/<job>/ LMCache peer-to-peer results
```

The common directory is reused across deployments. The staged checkout is tied to the Git commit and can be reused by a different Slurm job that sees the same mount. Each launcher uses a short private directory in `/tmp` for process sockets and transient files and removes it when the run exits.

## 1. Start tmux and allocate two GPUs for the smoke test

If you are staging from an existing `gpu-teach-01` shell, do Steps 2 and 3 now. Those steps require the shared mount and Git access. Return to this step on `teach-node-09` when you are ready for a GPU run on `gpu-grad-01`.

On `teach-node-09`, start or attach to a tmux session.

```bash
tmux new-session -A -s es2-upstream-pd-p2p /bin/bash -il
```

Inside tmux, load Slurm and check the node. The example requests one GPU for P, one for D, and 48 GiB of host memory. Check `RealMemory` and the available resources in the node report.

```bash
module unload slurm 2>/dev/null || true
module load slurm &&
  command -v srun &&
  scontrol -o show node gpu-grad-01 &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=2 -c 16 --mem=48G -t 04:00:00 --pty /bin/bash -l
```

At the `gpu-grad-01` prompt, confirm the allocation, driver, and visibility of the shared workspace. Check that `findmnt` reports the same `/home/slurm/llminference` mount you used to stage the source.

```bash
printf 'Host %s | job %s | GPUs %s\n' \
  "$(hostname -s)" "${SLURM_JOB_ID:-unset}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv
findmnt -T /home/slurm/llminference -no TARGET,FSTYPE,OPTIONS
df -h /home/slurm/llminference
```

**Driver preflight.** The pinned runtime uses CUDA 13.2. CUDA 13.x requires NVIDIA driver branch 580 or newer, and CUDA 13.2 ships with an R595 driver. The prior CUDA 13.2 runs on `gpu-grad-01` used driver `595.71.05`. Use `gpu-teach-01` for file staging with its current `555.42.06` driver. The GPU launcher checks the driver before building. [NVIDIA CUDA compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/latest/minor-version-compatibility.html) · [CUDA 13.2 release notes](https://docs.nvidia.com/cuda/archive/13.2.0/cuda-toolkit-release-notes/index.html)

Detach with `Ctrl+b`, then `d`. Reattach from `teach-node-09` with `tmux attach-session -t es2-upstream-pd-p2p`.

## 2. Stage the branch on the shared filesystem

Run this on a node that can see `/home/slurm/llminference`. The step creates a checkout named for the selected Git commit so a later GPU allocation can use it. For an unpublished branch, load the [Git bundle](#bundle-staging) first. Published branches can be cloned over HTTPS.

```bash
(
  set -euo pipefail
  umask 077
  branch=evidence_store_2_upstream_pd_p2p
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/p2p"
  mkdir -p "$workspace/common" "$deployment/sources"
  exec 8>"$deployment/.stage.lock"
  flock -n 8
  df -h "$workspace"

  clone_options=(--single-branch --no-tags --branch "$branch")
  if [[ -n "${ES2_PD_SOURCE_BUNDLE:-}" ]]; then
    remote="$(realpath -e "$ES2_PD_SOURCE_BUNDLE")"
    refs="$(git bundle list-heads "$remote" "refs/heads/$branch")"
  else
    remote=https://github.com/Kibnelson/evidence_store_2.git
    clone_options+=(--depth=1)
    if refs="$(git ls-remote --exit-code "$remote" "refs/heads/$branch")"; then
      :
    else
      status=$?
      if [[ "$status" == 2 ]]; then
        printf 'Branch %s is absent on GitHub. Publish it or use Bundle staging below.\n' "$branch" >&2
      else
        printf 'Could not read %s from %s. Check GitHub access or use Bundle staging.\n' "$branch" "$remote" >&2
      fi
      exit "$status"
    fi
  fi
  read -r expected _ <<< "$refs"
  [[ "$expected" =~ ^[0-9a-f]{40}$ ]]
  source_dir="$deployment/sources/$expected"

  if [[ ! -d "$source_dir/.git" ]]; then
    git clone "${clone_options[@]}" "$remote" "$source_dir"
  fi
  if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$expected" ]]; then
    printf 'The checkout %s differs from the selected branch tip.\n' "$source_dir" >&2
    exit 1
  fi
  stage="$(mktemp "$deployment/source.commit.XXXXXX")"
  trap 'rm -f -- "$stage"' EXIT
  printf '%s\n' "$expected" > "$stage"
  mv -- "$stage" "$deployment/source.commit"
  git -C "$source_dir" log -1 --oneline
  printf 'Selected checkout %s\n' "$source_dir"
)
```

## 3. Verify the upstream checkouts and stage the prompts

The two submodules come from their official repositories and are pinned by the branch. The run checks the exact commits and tree IDs again before building. The first run fetches the manifest from its archived GitHub commit. Each deployment checks the SHA-256 of the copy in `common` before marking its checkout ready. You can then exit the staging allocation. The checkout and manifest remain on the shared mount. [Source integrity rules](../AGENTS.md)

```bash
(
  set -euo pipefail
  umask 077
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/p2p"
  exec 8>"$deployment/.stage.lock"
  flock -n 8
  read -r commit < "$deployment/source.commit"
  [[ "$commit" =~ ^[0-9a-f]{40}$ ]]
  source_dir="$deployment/sources/$commit"
  cd "$source_dir"
  test "$(git rev-parse HEAD)" = "$commit"
  git diff --exit-code HEAD -- .gitmodules
  for component in vllm lmcache; do
    checkout="third_party/checkouts/$component"
    if [[ ! -e "$checkout/.git" ]]; then
      git submodule update --init --checkout --depth=1 -- "$checkout"
    fi
    test "$(git -C "$checkout" rev-parse HEAD)" = "$(git rev-parse "HEAD:$checkout")"
    test -z "$(git -C "$checkout" status --porcelain=v1 --untracked-files=all --ignored=matching)"
    if git -C "$checkout" symbolic-ref -q HEAD >/dev/null; then
      printf '%s must be detached at the pinned commit.\n' "$checkout" >&2
      exit 1
    fi
  done
  git submodule status

  manifest="$workspace/common/manifest.json"
  sha=7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f
  if [[ ! -e "$manifest" ]]; then
    stage="$(mktemp "$workspace/common/manifest.XXXXXX")"
    trap 'rm -f -- "$stage"' EXIT
    if [[ -n "${ES2_PD_MANIFEST:-}" ]]; then
      cp -- "$ES2_PD_MANIFEST" "$stage"
    else
      curl -fLsS --retry 3 --max-time 60 \
        'https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json' \
        -o "$stage"
    fi
    printf '%s  %s\n' "$sha" "$stage" | sha256sum -c -
    mv -- "$stage" "$manifest"
  fi
  printf '%s  %s\n' "$sha" "$manifest" | sha256sum -c -
  stage="$(mktemp "$deployment/ready.commit.XXXXXX")"
  trap 'rm -f -- "$stage"' EXIT
  printf '%s\n' "$commit" > "$stage"
  mv -- "$stage" "$deployment/ready.commit"
  printf 'Ready for handoff: %s\n' "$source_dir"
)
```

## 4. Build and run the smoke test

Run in the GPU allocation from Step 1. A checkout prepared in Steps 2 and 3 on another node is ready to use once the same mount is visible. The first run needs `uv`, access to the pinned CUDA 13.2 wheels and model, a C/C++ compiler for the LMCache build, and enough workspace space for downloads, the runtime, and the model. The launcher builds in the job directory and shares downloads through `common`. It defaults to 90% GPU memory utilization and one active sequence to fit the two-GPU smoke on the smaller cards. Set `ES2_PD_GPU_MEMORY_UTILIZATION` before launching if the allocation needs a different budget. A retry on the same allocation reuses a completed runtime and starts fresh processes. Set `ES2_PD_PORT_BASE` to a free loopback range if the default is busy. [Launcher](../scripts/upstream_pd_smoke.sh) · [Pinned CUDA install guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/getting_started/installation/gpu.cuda.inc.md#install-specific-revisions)

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/p2p"
  root="$deployment/jobs/$SLURM_JOB_ID"
  if ! cmp -s "$deployment/source.commit" "$deployment/ready.commit"; then
    printf 'Staged sources are missing or incomplete on this node. Verify the mount and Steps 2 and 3.\n' >&2
    exit 1
  fi
  read -r commit < "$deployment/ready.commit"
  [[ "$commit" =~ ^[0-9a-f]{40}$ ]]
  cd "$deployment/sources/$commit"
  test "$(git rev-parse HEAD)" = "$commit"
  git diff --exit-code HEAD --
  mkdir -p "$root" "$deployment/results/$SLURM_JOB_ID"
  options="$(findmnt -T "$root" -no OPTIONS)"
  case ",$options," in
    *,noexec,*) printf "The job filesystem must allow execution.\n" >&2; exit 1 ;;
  esac
  bash scripts/upstream_pd_smoke.sh "$workspace/common/manifest.json" "$root" \
    "$deployment/results/$SLURM_JOB_ID"
)
```

## 5. Read the results

Paste the results directory printed by the launcher. Keep the `results` variable in this shell for Step 6.

```bash
read -r -p 'Results directory: ' results
cat "$results/cache-probe/summary.json" "$results/pd/summary.json"
cat "$results/source-commit.txt" "$results/gpus.csv"
cat "$results/sources-before.txt" "$results/sources-after.txt"
```

- Both LMCache servers register and discover each other. After engine A seeds the first prompt, engine B has zero GPU prefix hits and at least 512 LMCache hit tokens. The metrics show chunks read from the peer and loaded into B’s GPU. A and B generate the same token IDs.
- Fresh workers replay all five turns and show positive NIXL bytes and transfers with zero failures on the first turn.
- Both source receipts show clean, detached checkouts at the expected upstream commits.

If a check fails, inspect the logs and metrics in the same results directory. A retry runs Step 4 again in the current allocation.

## 6. Keep the results and release the allocation

The results are already saved in this deployment’s `results/<job>/` directory. Each attempt includes its manifest, exact project commit, GPU information, source receipts, logs, and metrics. Once you have checked the evidence, you can reclaim this job’s build and environment directory. The staged sources, shared downloads, and results persist. The command prompts before removing it. Run `exit` from the GPU shell when you are done.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the allocation}"
  case "$(hostname -s)" in gpu-grad-01|gpu-teach-01) ;; *) exit 1 ;; esac
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  deployment="$workspace/p2p"
  root="$deployment/jobs/$SLURM_JOB_ID"
  results="$(realpath -e "${results:?Set results in Step 5}")"
  test "$(dirname "$results")" = "$(realpath -e "$deployment/results/$SLURM_JOB_ID")"
  test -s "$results/sources-after.txt"
  printf 'Keeping results at %s\n' "$results"
  du -xhd1 "$root"
  cd "$workspace"
  exec 9>"$root/.smoke.lock"
  flock -n 9
  rm -rI -- "$root"
  df -h "$workspace"
)
```

## Bundle staging

If the branch is unpublished or GitHub cloning is unavailable on the staging node, prepare this bundle on your workstation. The upload goes through the login node into `$HOME/es2-upstream-pd-inputs`, which serves as a transfer inbox. Steps 2 and 3 put the checkout and manifest in `/home/slurm/llminference` from inside the staging shell.

```bash
(
  set -euo pipefail
  umask 077
  stage="$(mktemp -d "${TMPDIR:-/tmp}/es2-upstream-pd-p2p.XXXXXX")"
  git bundle create "$stage/source.bundle" evidence_store_2_upstream_pd_p2p
  curl -fLsS --retry 3 --max-time 60 'https://raw.githubusercontent.com/Kibnelson/evidence_store_2/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json' -o "$stage/manifest.json"
  (
    cd "$stage"
    printf '%s  manifest.json\n' 7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f |
      shasum -a 256 -c -
    shasum -a 256 source.bundle manifest.json > SHA256SUMS
  )
  login="${ES2_SLURM_LOGIN:-nbore@teach-node-09.cs.mcgill.ca}"
  tar -czf - -C "$stage" source.bundle manifest.json SHA256SUMS |
    ssh "$login" '
      set -eu
      umask 077
      inbox="$HOME/es2-upstream-pd-inputs"
      mkdir -p "$inbox"
      upload="$(mktemp -d "$inbox/.incoming.XXXXXX")"
      trap "rm -rf -- \"\$upload\"" EXIT
      tar -xzf - -C "$upload"
      (cd "$upload" && sha256sum -c SHA256SUMS)
      mv -- "$upload/source.bundle" "$upload/manifest.json" "$upload/SHA256SUMS" "$inbox/"
      printf "Verified bundle inbox %s\n" "$inbox"
    '
)
```

After the upload prints `Verified bundle inbox`, verify the files from the staging shell, export both paths, and return to Step 2. The GPU job uses the staged checkout and does not need these exports.

```bash
(
  set -euo pipefail
  cd "$HOME/es2-upstream-pd-inputs"
  sha256sum -c SHA256SUMS
) &&
  export ES2_PD_SOURCE_BUNDLE="$HOME/es2-upstream-pd-inputs/source.bundle" \
    ES2_PD_MANIFEST="$HOME/es2-upstream-pd-inputs/manifest.json"
```
