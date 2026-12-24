# TokenDance Smallville replay on one RTX A5000

This replay uses public starting memories from the original Generative Agents project’s Smallville `agent_history_init_n25.csv`. EvidenceStore turns the memories into one frozen All-Gather round with five 512-token prompts. One request seeds KV and four siblings reuse the same 416 tokens at different prompt offsets. The shared blocks are drawn from four public histories to stand in for gathered outputs. The public artifact used here is the simulator’s starter histories. The paper describes a separate replay of application requests. The fixture records the data source, commit, and input hashes. [Original Smallville memories](https://github.com/joonspk-research/generative_agents/blob/fe05a71d3e4ed7d10bf68aa4eda6dd995ec070f4/environment/frontend_server/static_dirs/assets/the_ville/agent_history_init_n25.csv) · [Fixture provenance](../workloads/tokendance-generative-agents/provenance.json)

## 1. Open the GPU shell and checkout

Use an active one-GPU allocation on `gpu-grad-01`. To start from scratch, follow Steps 1 and 2 of the [single-GPU runbook](tokendance-1gpu-runbook.md). An existing A5000 runtime in the same work directory can serve this replay.

## 2. Run the Smallville fixture

Run this in the Slurm GPU shell. Preparation runs only when the A5000 runtime has yet to be built in this work directory.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the RTX A5000 allocation}"
  cd "$HOME/evidence_store_2_tokendance_1gpu"
  git pull --ff-only

  work="/home/slurm/llminference/$(id -un)/es2-tokendance-1gpu"
  if [[ ! -s "$work/a5000/ready" ]]; then
    bash scripts/tokendance_reference.sh prepare-a5000 "$work"
  fi
  bash scripts/tokendance_reference.sh run-a5000 "$work" --generative-agents
)
```

## 3. Read the result

Use the attempt path printed under `$work/results/a5000-generative-agents.*`. Read `capture/verified.json` and `capture/report.json` for the eight-case result. The independent verifier checks serial and collective K/V bitwise, requires zero maximum absolute logit difference, and checks request ordering and fallback controls. `capture/codec/codec.json` reports dense and encoded bytes for an offline family round trip.

Figure 11 reports **1.31× at five agents and QPS 1** and a peak of **2.57× at ten agents and QPS 1** for collective versus serial per-request recovery. The paper's evaluation uses an A100 80 GB with Qwen2.5-7B and 14B. Our Smallville correctness replay uses an RTX A5000 with Qwen2.5-0.5B-Instruct and four measured siblings after a seed. Its QPS field describes the fixture. The runner submits a local batch and writes synchronized tensor captures, so this run compares numerical parity. Figure 12’s per-Mirror ratios and this run’s offline whole-family codec ratio use different denominators. [Paper §6.1](https://arxiv.org/html/2604.03143v1#S6.SS1) · [Paper §6.3 and Figure 11](https://arxiv.org/html/2604.03143v1#S6.SS3) · [Paper §6.4 and Figure 12](https://arxiv.org/html/2604.03143v1#S6.SS4)

### First A5000 run and recovery comparison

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

Use the saved capture to reproduce the independent comparison on the CPU inside the allocation. The command writes `comparison-only.json` alongside the failed capture.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the RTX A5000 allocation}"
  cd "$HOME/evidence_store_2_tokendance_1gpu"
  git pull --ff-only
  work="/home/slurm/llminference/$(id -un)/es2-tokendance-1gpu"
  attempt="$work/results/a5000-generative-agents.6Nq1UM"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 "$work/a5000/venv/bin/python" \
    scripts/tokendance_compare_smallville.py "$attempt" | tee "$attempt/comparison-only.json"
)
```

## Measure Master–Mirror storage on the saved capture

Use the four verified recovered KV tensors from collective forward. One becomes the dense Master and three become Mirrors. The measurement tries each member as Master, reports the codec size for each choice, and decodes the smallest family to verify bitwise recovery. It uses the saved capture and runs on the CPU inside the allocation.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the Slurm allocation}"
  cd "$HOME/evidence_store_2_tokendance_1gpu"
  git pull --ff-only
  work="/home/slurm/llminference/$(id -un)/es2-tokendance-1gpu"
  attempt="$work/results/a5000-generative-agents.6Nq1UM"
  CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 "$work/a5000/venv/bin/python" \
    scripts/tokendance_compare_smallville.py "$attempt" \
    --measure-family "$work/a5000/sources/lmcache" | tee "$attempt/master-mirror.json"
)
```

The `master_mirror` report shows dense and encoded bytes for the whole family, the bytes attributable to each Mirror, and how many aligned 32-token shared blocks contain changed K or V values. The codec counts and stores changed rows separately for K and V. The 32-token count is a separate diagnostic. The tensors contain the serving model's position-rotated keys, and the measurement aligns shared spans by content while retaining the captured values.

The four dense caches total **24 MiB**. The codec keeps one full Master and 96 private token rows per Mirror. Even with zero shared differences and zero metadata, this layout can compress a single Mirror by at most **5.33×** and the whole four-cache family by at most **2.56×**. Figure 12's **11.2× and 17.5×** are per-Mirror ratios from a longer GenerativeAgents round with a different model and storage implementation. The offline measurement leaves the eight-case gate result in place. [TokenDance Figure 12](https://arxiv.org/html/2604.03143v1#S6.SS4)

### Observed Smallville storage result

On capture `a5000-generative-agents.6Nq1UM`, the first recovered member was both the reference Master and the selected Master. The four-member family used **17,498,112 payload bytes** (16.69 MiB) versus **25,165,824 dense bytes** (24 MiB). That is **1.44× compression** or **30.47% smaller** before the family header and framing.

The reported Mirror for `agent-004` used **3,738,381 attributable bytes** versus **6,291,456 dense bytes**, or **1.68×**. Its payload was 1,179,648 bytes of dense private KV and 2,555,904 bytes of shared key replacements. Shared values matched the Master bitwise. All 13 aligned shared blocks contained changed keys. The codec aligned the shared content across offsets while preserving the captured, position-rotated keys.

The comparison-only verifier also confirmed bitwise serial-versus-collective KV equality and a maximum logit difference of 0.0. Those are recovery checks. Master–Mirror describes storage across different requests within the recovered family.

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
