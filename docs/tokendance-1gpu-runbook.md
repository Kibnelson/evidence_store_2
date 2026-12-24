# TokenDance single-GPU reference runbook

This branch runs the `knlp` LocalCPU shared-update experiment. One request seeds KV for shared prompt segments, and four related requests reuse those segments at different token positions. The GPU run compares serial recovery with collective recovery and checks the fallback cases. [Published harness](../third_party/checkouts/knlp/tools/reproduce/tokendance/README.md) · [TokenDance paper](https://arxiv.org/pdf/2604.03143)

## 1. Check out the EvidenceStore branch

Open a checkout of `evidence_store_2_tokendance_1gpu` on a filesystem accessible from your compute environment. If the branch is already checked out locally, run the verification from that directory. The launchers recreate three detached local checkouts under `$work/sources` without fetching component repositories. [Source pins](../third_party/upstream/sources.tsv)

```bash
git branch --show-current
bash scripts/tokendance_sources.sh verify
```

For a fresh checkout, clone the branch from EvidenceStore on GitHub.

```bash
git clone --depth=1 --single-branch --no-tags \
  --branch evidence_store_2_tokendance_1gpu \
  https://github.com/Kibnelson/evidence_store_2.git evidence_store_2_tokendance_1gpu
cd evidence_store_2_tokendance_1gpu
bash scripts/tokendance_sources.sh verify
```

## 2. Validate the CPU trace

Run from the checkout with Python 3.10 or newer and GNU Make. Set `work` to an absolute, writable directory outside the checkout. Use the same path in both shells if you want to keep the CPU and GPU outputs together. On the cluster, the shared directory below can be reused across allocations. Locally, use a path such as `$HOME/es2-tokendance-1gpu`.

```bash
work="/home/slurm/llminference/$(id -un)/es2-tokendance-1gpu"
bash scripts/tokendance_reference.sh cpu "$work"
```

The CPU result validates the exact five-request trace and its overlap oracle. Its `result.json` records `kind: synthetic_trace_only` and `executed_kv_reuse: false`.

## 3. Allocate one H100 and prepare the runtime

### Open a login-node session

A tmux session is optional. Use it if you want the interactive Slurm session to stay open when your SSH connection drops. Start tmux on the login node before requesting the GPU.

```bash
tmux new-session -A -s es2-tokendance-1gpu
```

To detach, press `Ctrl+B`, then `d`. To return, reconnect to the same login node and run `tmux attach-session -t es2-tokendance-1gpu`.

### Request exactly one H100

From the login shell, load Slurm and find a node and partition with an H100 that matches the published profile. The profile expects one visible `sm_90` GPU with 85,017,493,504 bytes reported by PyTorch. The RTX A5000 on `gpu-grad-01` requires a separate profile.

```bash
module load slurm
sinfo -N -o '%N %P %G %f'
```

Set `h100_node` and `h100_partition` from that listing. If your site requires an account and QoS, include the values approved for the H100 partition. The request below allocates one GPU on one node for up to 12 hours.

```bash
srun --partition="${h100_partition:?Set the H100 partition}" \
  --nodelist="${h100_node:?Set the H100 node}" \
  --nodes=1 --ntasks=1 --gpus=1 --cpus-per-task=16 \
  --mem=48G --time=12:00:00 --pty /bin/bash -l
```

In the new GPU shell, check the job ID and GPU model before preparing the runtime.

```bash
printf 'Host %s | job %s | CUDA_VISIBLE_DEVICES=%s\n' \
  "$(hostname -s)" "${SLURM_JOB_ID:?Run inside the Slurm allocation}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,compute_cap --format=csv
```

### Prepare the pinned CUDA runtime

Inside the allocation, start the pinned OCI image with GPU support using the cluster's container runtime. Make the checkout and `work` directory visible at the same paths for prep and execution. The image needs Git, GNU Make, Python 3, `uv`, a GCC/C++ toolchain, libnuma development headers, and the CUDA 13.0 compiler, development headers, and CCCL headers. Set `CUDA_HOME` to that toolkit path. The H100 profile pins Python 3.13.15, PyTorch `2.13.0+cu130`, the vLLM wheel and extension digests, and `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`. [Runtime and model pins](../third_party/checkouts/knlp/tools/reproduce/tokendance/profile.json)

From the checkout inside the image, run the following. `KMESH_IMAGE_DIGEST` declares the image reference to the harness. Launch the actual pinned image through the site's container runtime.

```bash
work="/home/slurm/llminference/$(id -un)/es2-tokendance-1gpu"
export KMESH_IMAGE_DIGEST='nvcr.io/nvidia/cuda@sha256:121b25126d81cddeae4c048aa46e94050514ca6b8609a124027b38073e7ef4b6'
export CUDA_HOME="${CUDA_HOME:?Set CUDA_HOME to the CUDA 13.0 toolkit}"
export PATH="$CUDA_HOME/bin:$PATH"
"$CUDA_HOME/bin/nvcc" --version
bash scripts/tokendance_reference.sh prepare-h100 "$work"
```

Preparation uses the committed component sources, installs the locked binary packages, builds the LMCache native extension, and downloads the pinned model files. H100 execution uses the verified local model files.

## 4. Run and review the eight GPU cases

In the same image and checkout with the same `work` and `KMESH_IMAGE_DIGEST` values, run the complete reference harness.

```bash
bash scripts/tokendance_reference.sh run-h100 "$work"
```

The cases are full recomputation, serial recovery, collective recovery in forward and reverse order, cold miss, zero sharing, incompatible grouping, and injected sibling failure. Check for a successful exit and review `verified.json`, `SHA256SUMS`, and `report.json` alongside the preflight and case artifacts. If the command exits with an error, check `failure.json` and the captured step logs. The independent verifier requires bitwise serial and collective K/V agreement and zero maximum absolute logit difference. The full-recomputation comparison is a separate numerical diagnostic. `codec/codec.json` reports the offline Master–Mirror round trip and encoded size. The harness synchronizes the GPU and saves tensors, so its timings are diagnostic.

## RTX A5000 and 1P+3D status

RTX A5000 (`sm_86`) needs a separately qualified single-GPU profile. The published RTX 4090 (`sm_89`) profile uses other fork pins and GPU geometry. This branch packages the current H100 pair. The 1P+3D experiment is pending and would apply collective recovery on the prefill worker before testing the NIXL handoff to three decoders.
