# Trace MT-RAG on McGill Slurm

Use the `evidence_store_2_upstream_pd_mp_per_engine_blend_trace_test` deployment branch and the separate `evidence_store_kv_tracing` tools branch. This run uses **one prefill GPU, three decode GPUs, and one private LMCache MP server per engine**. The router uses round robin. The launcher records the build, launch, and tracing revisions.

| Component | v4 plan examples | Experimental source |
| --- | --- | --- |
| vLLM | v0.32.0 | [`b24eda7127a9`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) |
| LMCache | v0.5.7.post1 | [`bb3d7b6e935a`](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3) |

The frozen MT-RAG workload sends five aviation turns in order, using the supplied passages before the archived dialogue history. It includes repeated text at shifted positions. The offline fixture check found zero eligible shifted 256-token source chunks, so a successful run may show zero Blend restores. [Pinned IBM MT-RAG rows](https://github.com/IBM/mt-rag-benchmark/blob/e0970de1b1207c2a9506adf238e6e1a22037e38a/mtrag-human/generation_tasks/RAG.jsonl#L238-L242)

## 1. Allocate four GPUs

On `teach-node-09`, start or attach to the tmux session.

```bash
tmux new-session -A -s es2-kvtrace-mtrag /bin/bash -il
```

Inside tmux, request four RTX A5000s on `gpu-grad-01`.

```bash
module load slurm &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=4 -c 16 --mem=192G -t 12:00:00 --pty /bin/bash -l
```

Wait for the `gpu-grad-01` prompt before starting Step 2.

## 2. Clone both branches inside the allocation

Run this on `gpu-grad-01`.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01
  mountpoint -q /home/slurm/llminference
  printf 'Slurm job %s, CUDA devices %s\n' "$SLURM_JOB_ID" "${CUDA_VISIBLE_DEVICES:-unset}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/$SLURM_JOB_ID"
  mkdir -p "$root" "$workspace/common"
  remote=https://github.com/Kibnelson/evidence_store_2.git
  git clone --depth=1 --single-branch --no-tags \
    --branch evidence_store_2_upstream_pd_mp_per_engine_blend_trace_test "$remote" "$root/source"
  git clone --depth=1 --single-branch --no-tags \
    --branch evidence_store_kv_tracing "$remote" "$root/tracing"
  git -C "$root/source" log -1 --oneline
  git -C "$root/tracing" log -1 --oneline
  cd "$root/source"
  bash scripts/upstream_pd_sources.sh verify
  exec 8>"$workspace/common/.manifest.lock"
  flock 8
  manifest="$workspace/common/manifest.json"
  sha=7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f
  if [[ ! -e "$manifest" ]]; then
    stage="$(mktemp "$workspace/common/manifest.XXXXXX")"
    trap 'rm -f -- "$stage"' EXIT
    cp workloads/upstream_pd_mtrag_smoke.json "$stage"
    printf '%s  %s\n' "$sha" "$stage" | sha256sum -c -
    mv -- "$stage" "$manifest"
  fi
  printf '%s  %s\n' "$sha" "$manifest" | sha256sum -c -
)
```

## 3. Build the runtime

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/$SLURM_JOB_ID"
  cd "$root/source"
  ES2_PD_DECODERS=3 ES2_PD_BUILD_TMPDIR="$root/tmp" \
    bash scripts/upstream_pd_build.sh "$root" "$workspace/common"
  cat "$root/build-receipt.json"
)
```

## 4. Run MT-RAG in the selected tracing mode

Set `mode` at the top of the block. Start with `full` to validate K/V movement. All three modes replay the same five MT-RAG requests with Blend, round-robin 1P+3D routing, and private filesystem L2 directories. Rerun this step to switch modes using the existing build.

| `mode` | Evidence collected | Analyzer checks |
| --- | --- | --- |
| `full` | Trace events, GPU write events, and valid K/V payloads at both ends of each NIXL handoff, with a 2 GiB capture budget | Trace coverage and payload verification |
| `events` | Request, NIXL, scheduler allocation, Blend, and LMCache storage events | Trace coverage |
| `off` | Regular replay output, including request and response files and LMCache metrics | None |

In `full` mode, P copies valid rows before publishing its blocks and each decoder copies received rows before decode can update them. Device synchronization, GPU-to-host copies, and filesystem writes can add latency. This mode also disables async scheduling on the decoders. `events` uses a background writer and still adds tracing overhead. Use `off` for baseline timings. The replay's `http_elapsed_ms` covers the full HTTP response. Measuring TTFT requires a first-token metric.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  mode=full  # Choose full, events, or off.
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/$SLURM_JOB_ID"
  trace_checkout="$root/tracing"
  capture_payload=0
  requirements=(--require trace)
  case "$mode" in
    full) capture_payload=1; requirements+=(--require nixl-payload) ;;
    events) ;;
    off) trace_checkout= ;;
    *) printf 'Choose full, events, or off.\n' >&2; exit 2 ;;
  esac
  launcher="${ES2_KVTRACE_LAUNCHER:-$root/source}"
  if [[ "$launcher" != "$root/source" && "$launcher" != "$root/trace-launcher" ]]; then
    printf 'Launcher belongs to another runtime. Unset ES2_KVTRACE_LAUNCHER and retry.\n' >&2
    exit 1
  fi
  parent="$workspace/kv-tracing/results/$SLURM_JOB_ID"
  mkdir -p "$parent"
  attempt="$(mktemp -d "$parent/mtrag.$mode.XXXXXX")"
  printf 'MT-RAG attempt (%s) %s\n' "$mode" "$attempt"
  ES2_PD_DECODERS=3 ES2_PD_BLEND=1 ES2_PD_STORAGE_MODE=independent-l2 \
    ES2_PD_L2_ROOT="$workspace/kv-tracing/l2/$SLURM_JOB_ID" \
    ES2_KVTRACE_TENSOR_SAMPLES=0 ES2_KVTRACE_NIXL_PAYLOAD="$capture_payload" \
    ES2_KVTRACE_NIXL_PAYLOAD_MAX_BYTES=2147483648 ES2_KVTRACE_CHECKOUT="$trace_checkout" \
    bash "$launcher/scripts/upstream_pd_smoke.sh" \
      "$workspace/common/manifest.json" "$root" "$attempt" --trace-mtrag
  reports=("$attempt"/results.*)
  test "${#reports[@]}" = 1
  report="${reports[0]}"
  test ! -s "$report/forced-shutdown-pgids.txt"
  printf 'MT-RAG replay summary %s\n' "$report/pd/replay/mtrag/summary.json"
  if [[ -n "$trace_checkout" ]]; then
    cd "$trace_checkout"
    "$root/venv/bin/python" -B -m analyzer "$report/raw" --output "$report/analysis" \
      "${requirements[@]}"
    cat "$report/analysis/README.md"
  fi
)
```

## 5. Review the capture

- All modes save the replay summary, rendered prompts, and raw HTTP responses in `pd/replay/mtrag/`.
- `full` and `events` also save the frozen messages and rendered prompts in `raw/mtrag-inputs.json`. The analyzer binds the text receipt by exact response ID and prompt tokens, recording unresolved bindings explicitly.
- `raw/install-plan.json`, `raw/health/`, and `analysis/coverage.json` identify the active hooks, delivered and missing events, and writer closure.
- `analysis/metrics.json` and `analysis/timelines.jsonl` show paired engine inputs and decoder assignments from the NIXL handoff evidence. In the metrics, `filesystem_operations` tracks writes, existing-file skips, reads, and deletions. `mp_copy_phases` tracks native phase timings. In `full` mode, `device_kv_records` includes observed model writes and block mutations.
- In `full` mode, `analysis/nixl-payloads.json` joins the saved P and D bytes by native publication, read operation, and ordered block IDs. The analyzer checks each slot against its native allocation records and checks the total size of the payload files against the capture budget. It compares valid rows at each layer and excludes padding from row fingerprints. NIXL completion bytes account for the physical blocks carried by the transfer.
- Earlier matching fingerprints identify candidates for reuse. A recorded overwrite or slot reassignment invalidates an earlier candidate. Measuring avoidable bytes also requires proving that the earlier rows were still valid on the same device when the later transfer was posted.

L2 writes and reads appear as the workload uses them. An L1 hit can satisfy an object without a filesystem read. Use the saved event receipts to establish the actual path for each read. The earlier shared-MP force-restore control on job `33343` is separate evidence for the filesystem path.

## 6. Compare round robin and conversation affinity

The routing campaign uses ten complete, original IBM MT-RAG conversations. Each high-shift conversation has a control with the same collection and turn count and a close prompt-token total. Both policies replay the same 39 high-shift turns and 39 control turns. [Frozen cohort and matching criteria](workloads/upstream_pd_mtrag_affinity.json.gz)

| Pair | High-shift IBM rows | Control IBM rows | Turns each |
| --- | --- | --- | ---: |
| 1 | 510–518 | 540–548 | 9 |
| 2 | 408–414 | 524–530 | 7 |
| 3 | 131–136 | 504–509 | 6 |
| 4 | 549–557 | 56–64 | 9 |
| 5 | 85–92 | 185–192 | 8 |

Each conversation starts fresh P, D0–D2, and LMCache processes. The first turn warms the cache for its subsequent turns. `round_robin` sends each turn through the router that serves all three decoders. `affinity` sends the first turn through that same router, then sends every later turn through a native PD router listener bound to the decoder that served the first turn. All listeners use the same P. The replay checks every returned decoder ID and the analyzer verifies the sequence against the native engine trace.

Use the existing source runtime from build job `33347` on `gpu-grad-01`. If that allocation ended, request four GPUs in Step 1. Inside the new allocation, update the tracing tools and clone or update a separate launcher checkout.

```bash
(
  set -euo pipefail
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  test "$(hostname -s)" = gpu-grad-01
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/33347"
  launcher="$root/trace-launcher"
  test -s "$root/runtime-ready"
  GIT_LFS_SKIP_SMUDGE=1 git -C "$root/tracing" pull --ff-only
  if [[ -d "$launcher/.git" ]]; then
    git -C "$launcher" pull --ff-only
  else
    git clone --depth=1 --single-branch --no-tags \
      --branch evidence_store_2_upstream_pd_mp_per_engine_blend_trace_test \
      https://github.com/Kibnelson/evidence_store_2.git "$launcher"
  fi
)
```

Run the campaign from the GPU shell. `--routing both` replays both policies and `--cohort all` includes the controls. This runs high-shift round robin and affinity first, then the two control arms. To verify one conversation under both policies before running the cohort, append `--conversation 510` to the command. Rerun the full command afterward to continue the same campaign.

```bash
(
  set -euo pipefail
  umask 077
  : "${SLURM_JOB_ID:?Run inside the four-GPU allocation}"
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  root="$workspace/kv-tracing/runtime/33347"
  launcher="$root/trace-launcher"
  campaign_job="$SLURM_JOB_ID"  # Set this to the original job ID when resuming.
  campaign="$workspace/kv-tracing/results/$campaign_job/mtrag-routing"
  "$root/venv/bin/python" -B "$launcher/scripts/upstream_pd_mtrag_routing_campaign.py" \
    "$workspace/common/manifest.json" "$root" "$root/tracing" "$campaign" \
    "$workspace/kv-tracing/l2/$campaign_job/mtrag-routing" \
    --routing both --cohort all
)
```

The campaign computes a full P/D payload budget from each conversation's prompt-token count. Allow up to about 110 GiB for valid BF16 payloads across both policies, plus filesystem L2 and trace files. Each case saves its actual decoder sequence, exact NIXL bytes, linked shifted Blend applications, and historical row fingerprint matches. The campaign `README.md` links each passing result. Rerunning skips verified cases and creates a new attempt for a failed or interrupted case.

Use the original campaign directory and L2 root with the same launcher, tracing, and runtime revisions to resume in a new allocation. The campaign measures the effect of the routing policy on native NIXL traffic, including ordinary prefix reuse. Historical row matches remain candidates until decoder residency is established. The affinity campaign still needs a live GPU validation.

### Optional live publication to S3

If `aws` is unavailable on the McGill host, install AWS CLI v2 under the shared workspace.

```bash
dagkv_tools="/home/slurm/llminference/$(id -un)/es2-upstream-pd/kv-tracing/tools"
(
  set -euo pipefail
  umask 077
  if [[ ! -x "$dagkv_tools/bin/aws" ]]; then
    mkdir -p "$dagkv_tools/bin" || exit
    stage="$(mktemp -d "$dagkv_tools/aws-install.XXXXXX")" || exit
    trap 'rm -rf -- "$stage"' EXIT
    curl --fail --location --silent --show-error \
      https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip \
      -o "$stage/awscliv2.zip" &&
      unzip -q "$stage/awscliv2.zip" -d "$stage" &&
      "$stage/aws/install" --install-dir "$dagkv_tools/aws-cli" --bin-dir "$dagkv_tools/bin"
  fi
) && export PATH="$dagkv_tools/bin:$PATH" && aws --version
```

The binary is available from hosts with access to that shared workspace. Use the AWS profile authorized for the campaign prefix. Verify access with `aws s3api list-objects-v2 --bucket fuzzydedupe --prefix evidence_store_dagkv/ --max-keys 1`. [AWS CLI installation guide](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)

Run the publisher in a second shell with access to `/home/slurm/llminference` and AWS CLI credentials authorized for the S3 prefix. Enter the original campaign job ID from Step 6. The publisher can join an active campaign and uploads each case after the analyzer verifies it. It reads the campaign files in place and uploads the complete raw capture, including both P and D K/V payloads, along with the analysis, replay receipts, and provenance. Readers use their own authorized AWS CLI credentials for the same prefix.

```bash
(
  set -euo pipefail
  umask 077
  read -r -p 'Original campaign Slurm job ID: ' campaign_job
  [[ "$campaign_job" =~ ^[0-9]+$ ]]
  workspace="/home/slurm/llminference/$(id -un)/es2-upstream-pd"
  campaign="$workspace/kv-tracing/results/$campaign_job/mtrag-routing"
  prefix="s3://fuzzydedupe/evidence_store_dagkv/job-$campaign_job"
  export PATH="$workspace/kv-tracing/tools/bin:$PATH"
  stage="$(mktemp -d "$workspace/kv-tracing/publisher-$campaign_job.XXXXXX")"
  publisher="$stage/source"
  git clone --depth=1 --filter=blob:none --sparse --single-branch --no-tags \
    --branch evidence_store_2_upstream_pd_mp_per_engine_blend_trace_test \
    https://github.com/Kibnelson/evidence_store_2.git "$publisher"
  git -C "$publisher" sparse-checkout set scripts
  python3 -B "$publisher/scripts/upstream_pd_mtrag_publish_s3.py" \
    "$campaign" "$prefix" --expected-cases 20
)
```

Use `--expected-cases 2` for the single-conversation test with both routing policies. To upload the cases already verified and return, replace `--expected-cases 20` with `--once`. Each completed case has its own marker at `<prefix>/<cohort>/<policy>/row-<first-source-row>/<native-run-id>/_SUCCESS.json`. The publisher writes the marker after S3 confirms the evidence checksums and inventory. Restart it with the original campaign and prefix to continue publication. It exits after one hour without a newly published case by default. Budget local storage for the full campaign as described above.

List completed cases from an authorized reader shell while the campaign runs.

```bash
(
  set -euo pipefail
  read -r -p 'Original campaign Slurm job ID: ' campaign_job
  [[ "$campaign_job" =~ ^[0-9]+$ ]]
  prefix="s3://fuzzydedupe/evidence_store_dagkv/job-$campaign_job"
  aws s3 ls "$prefix/" --recursive |
    awk '$4 ~ /\/_SUCCESS\.json$/ {print "s3://fuzzydedupe/" $4}'
)
```

Paste a marker URI from that list to download and verify a case. Open the downloaded `analysis/README.md` for its results.

```bash
(
  set -euo pipefail
  umask 077
  read -r -p 'Completed case _SUCCESS.json URI: ' marker
  [[ "$marker" == s3://fuzzydedupe/evidence_store_dagkv/job-*/*/_SUCCESS.json ]]
  case_uri="${marker%/_SUCCESS.json}"
  review="$(mktemp -d "${TMPDIR:-/tmp}/mtrag-case.XXXXXX")"
  aws s3 cp "$marker" "$review/_SUCCESS.json" --only-show-errors
  aws s3 cp "$case_uri/SHA256SUMS" "$review/SHA256SUMS" --only-show-errors
  cd "$review"
  python3 -B - "$case_uri" <<'PY'
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
import re
import subprocess
import sys

marker = json.loads(Path("_SUCCESS.json").read_bytes())
inventory = Path("SHA256SUMS").read_bytes()
if sha256(inventory).hexdigest() != marker["sha256sums_sha256"]:
    raise SystemExit("SHA256SUMS does not match the case marker")
names = []
for line in inventory.decode("utf-8").splitlines():
    digest, name = line.split("  ", 1)
    path = Path(name)
    if (not re.fullmatch(r"[0-9a-f]{64}", digest)
            or not re.fullmatch(r"[A-Za-z0-9_./-]+", name)
            or path.is_absolute() or not path.parts or path.as_posix() != name
            or ".." in path.parts or name.startswith("-") or name in ("SHA256SUMS", "_SUCCESS.json")):
        raise SystemExit("Invalid path or digest in SHA256SUMS")
    names.append(name)
if len(names) != marker["file_count"] or len(set(names)) != len(names):
    raise SystemExit("SHA256SUMS file count does not match the case marker")

def download(name):
    Path(name).parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["aws", "s3", "cp", f"{sys.argv[1]}/{name}", name, "--only-show-errors"], check=True)

with ThreadPoolExecutor(max_workers=6) as workers:
    list(workers.map(download, names))
PY
  if command -v sha256sum >/dev/null; then
    sha256sum -c SHA256SUMS
  else
    shasum -a 256 -c SHA256SUMS
  fi
  printf 'Verified case %s\n' "$review/analysis/README.md"
)
```

## Retry with the existing build

If a launcher or tracing update is available while the allocation is still open, keep the built source checkout at its recorded commit. Use a separate launcher checkout and update the tracing checkout. The launcher checks that its upstream source trees match the existing build.

```bash
if (
  set -u
  : "${SLURM_JOB_ID:?Run inside the GPU allocation}"
  root="/home/slurm/llminference/$(id -un)/es2-upstream-pd/kv-tracing/runtime/$SLURM_JOB_ID"
  if [[ ! -s "$root/runtime-ready" ]]; then
    printf 'Build the runtime for this allocation in Step 3.\n' >&2
    exit 1
  fi
  git -C "$root/tracing" pull --ff-only || exit $?
  launcher="$root/trace-launcher"
  if [[ -d "$launcher/.git" ]]; then
    git -C "$launcher" pull --ff-only
  else
    git clone --depth=1 --single-branch --no-tags \
      --branch evidence_store_2_upstream_pd_mp_per_engine_blend_trace_test \
      https://github.com/Kibnelson/evidence_store_2.git "$launcher"
  fi
); then
  export ES2_KVTRACE_LAUNCHER="/home/slurm/llminference/$(id -un)/es2-upstream-pd/kv-tracing/runtime/$SLURM_JOB_ID/trace-launcher"
fi
```

Return to Step 4. Each attempt writes a new results directory under the current job.
