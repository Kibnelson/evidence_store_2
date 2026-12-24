# TokenDance with GenerativeAgents on one RTX A5000

This runbook uses the frozen **GenerativeAgents Smallville** workload. Starting memories from the public Smallville dataset supply five 512-token prompts. One request seeds KV and four siblings reuse the same 416 tokens at different offsets. Start the allocation from the login node, then complete the remaining steps inside it. [Original Smallville memories](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/environment/frontend_server/static_dirs/assets/the_ville/agent_history_init_n25.csv) · [Fixture provenance](../workloads/tokendance-generative-agents/provenance.json) · [How shared KV and Master–Mirror storage work](#how-shared-kv-and-mastermirror-storage-work)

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

Run this step inside the allocation. If you already cloned the branch into your home directory, open the existing checkout and verify the tracked sources. The launcher stages knlp, vLLM, and LMCache as independent detached checkouts from EvidenceStore’s pinned trees. [Source pins](../third_party/upstream/sources.tsv)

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

## 3. Prepare the A5000 runtime

From the checkout inside the allocation, build the runtime on first use. This installs the pinned Python environment and CUDA 13.0.3 toolkit, builds LMCache for `sm_86`, and verifies the pinned model files.

```bash
work="/home/slurm/llminference/$(id -un)/es2-tokendance-1gpu"

if [[ -s "$work/a5000/ready" ]]; then
  printf 'Using the existing A5000 runtime at %s\n' "$work/a5000"
else
  bash scripts/tokendance_reference.sh prepare-a5000 "$work"
fi
```

The first build prints `a5000 reference runtime ready` when it finishes. Compiler logs are saved under `$work/results/a5000-build.*`.

## 4. Run GenerativeAgents

In the same shell, run the eight-case correctness suite on the Smallville trace. The command saves the console output and sets `attempt` from the result path printed by this run.

```bash
mkdir -p "$work/results"
run_log="$(mktemp "$work/results/generative-agents-replay.XXXXXX")"
run_status=0
(
  set -o pipefail
  bash scripts/tokendance_reference.sh run-a5000 "$work" --generative-agents 2>&1 |
    tee "$run_log"
) || run_status=$?
attempt="$(sed -n 's/^a5000-generative-agents reference results //p' "$run_log")"
printf 'Replay exit status %s\nAttempt directory %s\n' "$run_status" "$attempt"
```

A full pass writes `capture/verified.json` and `capture/report.json`. If a case fails, the launcher prints the case name and its log path. Continue to Step 5 when the ordinary, serial, collective-forward, and collective-reverse cases have finished. Step 5 can check their saved tensors even if a later control stopped the suite.

## 5. Verify recovery and measure Master–Mirror storage

Use the attempt from Step 4. The independent comparison verifies the four completed cases and checks serial-versus-collective KV, logits, masks, and generated tokens. The offline codec tries each recovered sibling as Master, then decodes the smallest family to verify bitwise restoration.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the Slurm allocation}"
  : "${attempt:?Run Step 4 in this shell first}"
  cd "$HOME/evidence_store_2_tokendance_1gpu"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 "$work/a5000/venv/bin/python" \
    scripts/tokendance_compare_smallville.py "$attempt" \
    --measure-family "$work/a5000/sources/lmcache" | tee "$attempt/master-mirror.json"
)
```

Read `recovery_comparison_pass` for the comparison of the four completed cases. The `master_mirror` section reports dense and encoded family bytes, per-Mirror storage, and the number of aligned 32-token shared blocks with changes. The replay exit status appears in Step 4. This report covers the completed recovery cases and offline storage.

## How shared KV and Master–Mirror storage work

1. **Compute and cache cold content.** The engine prefills text that has no cached KV and can save the computed KV for later lookup. This cached content can supply reuse before a Master–Mirror family is formed.
2. **Find shared segments in new requests.** In the paper, the application inserts `<TTSEP>` between logical segments such as an agent's private history, each prior-round update, and the current task. TokenDance hashes each segment's token sequence, so identical updates can hit the cache at different prompt offsets. [Paper §4.1](https://arxiv.org/html/2604.03143v1#S4.SS1)
3. **Recover KV with CacheBlend.** CacheBlend provides position-independent recovery. It corrects cached keys for the new positions with RoPE and selects tokens to recompute. TokenDance batches this work for compatible requests. The segment boundaries come from the application. [Paper §4.2](https://arxiv.org/html/2604.03143v1#S4.SS2)
4. **Choose the Master and store the Mirrors.** The recovery plan typically chooses the request with the lowest total deviation from the shared content. TokenDance adds a layer around LMCache's storage backend. It writes the Master as full KV through that backend and saves each Mirror as a reference to the Master plus the changed key and value blocks. The paper uses 32-token blocks for its storage analysis. A logical segment can span several such blocks. [Paper §4.3](https://arxiv.org/html/2604.03143v1#S4.SS3) · [Implementation §5](https://arxiv.org/html/2604.03143v1#S5) · [Figure 12](https://arxiv.org/html/2604.03143v1#S6.SS4)

**Example** Two agents receive the same updates after different private histories.

```text
Agent A history <TTSEP> Update X <TTSEP> Update Y <TTSEP> Task
Agent B history <TTSEP> Update X <TTSEP> Update Y <TTSEP> Task
```

The two copies of `Update X` have the same token hash. If its KV is already cached, both requests can reuse it, with recovery accounting for their respective offsets.

**Smallville fixture** The seed warms KV for four shared segments totaling 416 tokens. Each sibling carries segment start and end positions in request metadata. The GPU replay stores and retrieves KV through LMCache's LocalCPU backend. After the GPU capture, Step 5 uses the pinned LMCache codec to try each recovered sibling as Master. The codec stores changed key and value rows and summarizes them in 32-token windows. [Frozen trace and provenance](../workloads/tokendance-generative-agents/provenance.json)

## Observed GenerativeAgents results

### Recovery

Capture `a5000-generative-agents.6Nq1UM` on `gpu-grad-01` completed the ordinary, serial, collective-forward, collective-reverse, cold-miss, and zero-sharing arms. The incompatible-partition arm formed the expected two groups, and the two cold requests reported zero cache tokens and matched ordinary output. Warm request 2 reported 441 cached prompt tokens and emitted token `576` in the mixed batch. Ordinary and the four-sibling serial arm both emitted `3555`. The strict output-parity check stopped the suite before the sibling-failure arm and full verifier.

The independent comparison of the saved ordinary, serial, collective-forward, and collective-reverse cases passed on December 23, 2026.

| Check | Result |
| --- | --- |
| Measured siblings | 4 |
| Forward collective KV vs. serial PIC | Bitwise equal |
| Maximum serial–collective logit difference | 0.0 |
| Generated tokens, recovery masks, and forward/reverse ordering | Matched |
| Maximum ordinary–serial logit difference | 1.921875 |
| Full eight-case gate | Stopped on the mixed-partition token mismatch |

The verified comparison covers the warmed all-gather round. Attributing the mixed-partition mismatch requires a serial PIC comparison with the same two warm and two cold requests in one batch.

### Master–Mirror storage

On capture `a5000-generative-agents.6Nq1UM`, the first recovered member was both the reference Master and the selected Master. The four-member family used **17,498,112 payload bytes** (16.69 MiB) versus **25,165,824 dense bytes** (24 MiB). That is **1.44× compression** or **30.47% smaller** before the family header and framing.

The reported Mirror for `agent-004` used **3,738,381 attributable bytes** versus **6,291,456 dense bytes**, or **1.68×**. Its payload was 1,179,648 bytes of dense private KV and 2,555,904 bytes of shared key replacements. Shared values matched the Master bitwise. All 13 aligned shared blocks contained changed keys. The codec aligned the shared content across offsets while preserving the captured, position-rotated keys.

### Comparison with the paper

Figure 11 reports **1.31× at five agents and QPS 1** and a peak of **2.57× at ten agents and QPS 1** for collective versus serial per-request recovery. The paper's evaluation uses an A100 80 GB with Qwen2.5-7B and 14B. Our Smallville correctness replay uses an RTX A5000 with Qwen2.5-0.5B-Instruct and four measured siblings after a seed. Its QPS field describes the fixture. The runner submits a local batch and writes synchronized tensor captures, so this run compares numerical parity. Figure 12’s per-Mirror ratios and this run’s offline whole-family codec ratio use different denominators. [Paper §6.1](https://arxiv.org/html/2604.03143v1#S6.SS1) · [Paper §6.3 and Figure 11](https://arxiv.org/html/2604.03143v1#S6.SS3) · [Paper §6.4 and Figure 12](https://arxiv.org/html/2604.03143v1#S6.SS4)

## Regenerate the frozen inputs

The run command uses the checked-in trace. To regenerate it from the public histories and compare the files, run this from the checkout after preparing the A5000 runtime.

```bash
(
  set -euo pipefail
  work="/home/slurm/llminference/$(id -un)/es2-tokendance-1gpu"
  fixture="workloads/tokendance-generative-agents"
  python="$work/a5000/venv/bin/python"
  stage="$(mktemp -d "$work/smallville-inputs.XXXXXX")"
  url="$("$python" -c 'import json,sys; print(json.load(open(sys.argv[1]))["source"])' "$fixture/provenance.json")"
  curl --fail --silent --show-error --location "$url" -o "$stage/histories.csv"
  PYTHONDONTWRITEBYTECODE=1 "$python" scripts/tokendance_generative_agents.py \
    "$stage/histories.csv" "$work/a5000/model/tokenizer.json" "$stage/fixture"
  for file in trace.jsonl manifest.json provenance.json; do
    cmp "$stage/fixture/$file" "$fixture/$file"
  done
)
```

The converter retains the upstream prompt lengths, shared segment lengths, and offsets. It verifies the input CSV and tokenizer hashes and requires the derived trace's structural overlap oracle to match the upstream fixture. [Generator](../scripts/tokendance_generative_agents.py) · [Dataset license](../workloads/tokendance-generative-agents/LICENSE)
