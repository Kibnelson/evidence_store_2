# TokenDance single-GPU reference runbook

This branch runs the `knlp` LocalCPU shared-update experiment. One request seeds KV for shared prompt segments, and four related requests reuse those segments at different token positions. The GPU run compares serial recovery with collective recovery and checks the fallback cases. [Published harness](../third_party/checkouts/knlp/tools/reproduce/tokendance/README.md) · [TokenDance paper](https://arxiv.org/pdf/2604.03143)

Use Steps 1–4 for the RTX A5000 on `gpu-grad-01`. Start the allocation from the login node, then do the checkout, CPU check, build, and replay inside the allocation. Step 5 covers the published H100 profile.

## 1. Allocate one RTX A5000 on gpu-grad-01

### Open a login-node session

A tmux session is optional. Use it if you want the interactive Slurm session to stay open when your SSH connection drops. Start tmux on the login node before requesting the GPU.

```bash
tmux new-session -A -s es2-tokendance-1gpu
```

To detach, press `Ctrl+B`, then `d`. To return, reconnect to the same login node and run `tmux attach-session -t es2-tokendance-1gpu`.

### Open the GPU allocation

On `teach-node-09`, run this inside tmux or in your login shell. The request uses one node, one task, and **one GPU** for up to 12 hours.

```bash
module load slurm &&
  srun -p all -A oana2026 -q research12h \
    --nodes=1 --ntasks=1 --nodelist=gpu-grad-01 --gpus=1 \
    --cpus-per-task=16 --mem=48G --time=12:00:00 --pty /bin/bash -l
```

Inside the allocation, check the host, job, and card. The A5000 profile requires exactly one CUDA-visible NVIDIA RTX A5000 with compute capability 8.6.

```bash
printf 'Host %s | job %s | CUDA_VISIBLE_DEVICES=%s\n' \
  "$(hostname -s)" "${SLURM_JOB_ID:?Run inside the Slurm allocation}" "${CUDA_VISIBLE_DEVICES:-unset}"
nvidia-smi --query-gpu=name,memory.total,compute_cap,driver_version --format=csv
```

## 2. Check out the EvidenceStore branch

Run this step from the GPU shell. If you already cloned the branch into your home directory, open the existing checkout and verify the tracked sources. The launchers recreate independent detached checkouts of knlp, vLLM, and LMCache from this repository's Git objects. [Source pins](../third_party/upstream/sources.tsv)

```bash
test -n "${SLURM_JOB_ID:?Run inside the Slurm allocation}" &&
  cd "$HOME/evidence_store_2_tokendance_1gpu" &&
  git pull --ff-only &&
  bash scripts/tokendance_sources.sh verify
```

For a fresh checkout, run this from the GPU shell.

```bash
test -n "${SLURM_JOB_ID:?Run inside the Slurm allocation}" &&
  git clone --depth=1 --single-branch --no-tags \
    --branch evidence_store_2_tokendance_1gpu \
    https://github.com/Kibnelson/evidence_store_2.git "$HOME/evidence_store_2_tokendance_1gpu" &&
  cd "$HOME/evidence_store_2_tokendance_1gpu" &&
  bash scripts/tokendance_sources.sh verify
```

## 3. Validate the CPU trace inside the allocation

The CPU check regenerates the published five-request synthetic trace, verifies its cache-overlap counts and file digests, and runs the upstream unit tests. It needs Python 3.10 or newer and GNU Make. The result records `kind: synthetic_trace_only` and `executed_kv_reuse: false`.

```bash
work="/home/slurm/llminference/$(id -un)/es2-tokendance-1gpu"
test -n "${SLURM_JOB_ID:?Run inside the Slurm allocation}" &&
  bash scripts/tokendance_reference.sh cpu "$work"
```

After `CPU reference passed`, continue to Step 4 in the same GPU shell.

## 4. Build and run TokenDance on the RTX A5000

Run both commands inside the allocation. The build uses Git, GNU Make, Python 3, `uv`, a C++ compiler, and the libnuma development files available on the node. It installs the locked Python environment and a private CUDA 13.0.3 development toolkit under `$work/a5000`. It checks BF16 on the current card, records the exact memory PyTorch reports, builds LMCache for `sm_86`, and verifies the pinned vLLM wheel and model files.

```bash
cd "$HOME/evidence_store_2_tokendance_1gpu"
work="/home/slurm/llminference/$(id -un)/es2-tokendance-1gpu"
bash scripts/tokendance_reference.sh prepare-a5000 "$work"
```

The build prints and saves its compiler log under `$work/results/a5000-build.*`. If compilation fails, read the first compiler diagnostic in that file. You can rerun preparation in the same work directory to reuse the environment and completed build objects.

After `a5000 reference runtime ready`, run the eight-case suite.

```bash
bash scripts/tokendance_reference.sh run-a5000 "$work"
```

The suite uses the published workload and numerical acceptance criteria. It derives the A5000 profile in a per-run copy of the harness, under `$work/results/a5000.*/harness`. That profile requires the GPU name, architecture, and exact memory recorded during preparation with the same locked package and vLLM extension checks. Its launcher points KMesh's model, tokenizer, and served model name checks at the verified snapshot under `$work/a5000/model`. The pinned revision and hashes of all seven model files are verified before the cases start. [EvidenceStore A5000 patch](../scripts/tokendance_a5000.patch)

### Review the capture

The command prints the attempt directory. The run passes when all eight cases and the independent verifier complete. Review `capture/verified.json`, `capture/report.json`, and `capture/codec/codec.json`. On failure, the launcher prints the failing stage and its log path. Preflight errors appear in `capture/preflight.log`. The verifier requires bitwise serial and collective K/V agreement, zero maximum absolute logit difference, and passing fallback controls. The synchronized captures are for correctness.

### Verified RTX A5000 result

On December 23, 2026, one RTX A5000 on `gpu-grad-01` passed the full eight-case synthetic correctness suite at EvidenceStore commit `820f3a11`.

| Check | Result |
| --- | --- |
| Shared-update requests checked | 4 |
| Serial and collective KV | Bitwise equal |
| Maximum serial–collective logit difference | 0.0 |
| Forward/reverse ordering and fallback controls | Passed |
| Maximum ordinary–serial logit difference | 0.58984375 in the separate recomputation diagnostic |

The ordinary-versus-recovery output diagnostic passed. Its numerical diagnostic returned `false`. The qualified claim is single-GPU serial-versus-collective correctness for this synthetic workload.

Cluster capture `/home/slurm/llminference/nbore/es2-tokendance-1gpu/results/a5000.2FK7la/capture`. The run reported SHA-256 `8596839b7f567317864b69d19d3e404f3a1e110878e1ffb5004730e93b7b2155` for `verified.json`.

The [GenerativeAgents workload runbook](tokendance-generative-agents-runbook.md) uses this prepared A5000 runtime with the Smallville-derived trace.

## 5. Published H100 profile

Use the optional login-node tmux setup in Step 1, then request an H100 below. Run Steps 2 and 3 from the H100 allocation before preparing the pinned runtime.

### Request exactly one H100

From the login shell, load Slurm and find a node and partition with an H100 that matches the published profile. The profile expects one visible `sm_90` GPU with 85,017,493,504 bytes reported by PyTorch. For the RTX A5000 use Steps 1–4.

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

Inside the allocation, start the pinned OCI image with GPU support using the cluster's container runtime. Make the checkout and `work` directory visible at the same paths for prep and execution. Provide writable storage at `/scratch/hf` inside the image for the snapshot path required by the published profile. The image needs Git, GNU Make, Python 3, `uv`, a GCC/C++ toolchain, libnuma development headers, and the CUDA 13.0 compiler, development headers, and CCCL headers. Set `CUDA_HOME` to that toolkit path. The H100 profile pins Python 3.13.15, PyTorch `2.13.0+cu130`, the vLLM wheel and extension digests, and `Qwen/Qwen2.5-0.5B-Instruct` at `7ae557604adf67be50417f59c2c2f167def9a775`. [Runtime and model pins](../third_party/checkouts/knlp/tools/reproduce/tokendance/profile.json)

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

### Run and review the eight GPU cases

In the same image and checkout with the same `work` and `KMESH_IMAGE_DIGEST` values, run the complete reference harness.

```bash
bash scripts/tokendance_reference.sh run-h100 "$work"
```

The cases are full recomputation, serial recovery, collective recovery in forward and reverse order, cold miss, zero sharing, incompatible grouping, and injected sibling failure. Check for a successful exit and review `verified.json`, `SHA256SUMS`, and `report.json` alongside the preflight and case artifacts. If the command exits with an error, check `failure.json` and the captured step logs. The independent verifier requires bitwise serial and collective K/V agreement and zero maximum absolute logit difference. The full-recomputation comparison is a separate numerical diagnostic. `codec/codec.json` reports the offline Master–Mirror round trip and encoded size. The harness synchronizes the GPU and saves tensors, so its timings are diagnostic.

## 1P+3D status

This branch runs one colocated GPU. A future 1P+3D experiment would exercise collective recovery on the prefill worker and test KV handoff to three decoders.
