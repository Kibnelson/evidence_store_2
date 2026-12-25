#!/usr/bin/env bash
set -euo pipefail
set +m
umask 077

case "$#:${4:-}" in
  3:|5:--concurrent|4:--blend-cases|4:--repeat-threads|4:--warm-repeat-threads|4:--qa-datasets|4:--trace-synthetic|4:--trace-mtrag|4:--trace-shared-mp) ;;
  *)
    printf 'Usage: %s MANIFEST JOB_DIR RESULTS_DIR [--concurrent 5|10|20 | --blend-cases | --repeat-threads | --warm-repeat-threads | --qa-datasets | --trace-synthetic | --trace-mtrag | --trace-shared-mp]\n' "$0" >&2
    exit 2 ;;
esac
run_kind="${4:-smoke}"
conversations="${5:-1}"
targeted=0
trace_case=
mp_layout=per_engine
decoders=3
cohort_file=upstream_pd_clapnq_25.json.gz
targeted_workload=targeted
case "$run_kind" in
  --blend-cases) targeted=1 ;;
  --repeat-threads|--warm-repeat-threads)
    targeted=1
    cohort_file=upstream_pd_mtrag_three_repeat.json.gz
    targeted_workload="${run_kind#--}" ;;
  --qa-datasets)
    targeted=1
    cohort_file=upstream_pd_blend_qa.json.gz
    targeted_workload=qa ;;
  --trace-synthetic) trace_case=synthetic; decoders=1; mp_layout=shared ;;
  --trace-shared-mp) trace_case=shared-mp; decoders=1; mp_layout=shared ;;
  --trace-mtrag) trace_case=mtrag ;;
esac
routing="${ES2_PD_ROUTING:-round_robin}"
mtrag_conversation="${ES2_PD_MTRAG_CONVERSATION:-}"
case "$routing:$trace_case" in
  round_robin:*|affinity:mtrag) ;;
  *) printf 'Use ES2_PD_ROUTING=round_robin, or affinity with --trace-mtrag.\n' >&2; exit 2 ;;
esac
if [[ -n "$mtrag_conversation" && ( "$trace_case" != mtrag || ! "$mtrag_conversation" =~ ^[1-9][0-9]*$ ) ]]; then
  printf 'Use ES2_PD_MTRAG_CONVERSATION with --trace-mtrag and a positive first source row.\n' >&2
  exit 2
fi
if [[ "$routing" == affinity && -z "$mtrag_conversation" ]]; then
  printf 'Affinity requires ES2_PD_MTRAG_CONVERSATION.\n' >&2
  exit 2
fi
case "$run_kind:$conversations" in
  smoke:1|--trace-synthetic:1|--trace-shared-mp:1)
    max_context=2048
    scheduler_args=(--max-model-len "$max_context" --max-num-seqs 1 --max-num-batched-tokens 2048) ;;
  --concurrent:5|--concurrent:10|--concurrent:20|--blend-cases:1|--repeat-threads:1|--warm-repeat-threads:1|--qa-datasets:1|--trace-mtrag:1)
    max_context=4096
    scheduler_args=(--max-model-len "$max_context") ;;
  *) printf 'Unsupported concurrent conversation count: %s\n' "$conversations" >&2; exit 2 ;;
esac
storage_mode="${ES2_PD_STORAGE_MODE:-memory}"
case "$storage_mode" in
  memory|independent-l2|shared-l2) ;;
  *) printf 'ES2_PD_STORAGE_MODE must be memory, independent-l2, or shared-l2.\n' >&2; exit 2 ;;
esac
if [[ "$targeted" == 1 && "$storage_mode" != memory ]]; then
  printf 'The targeted Blend cases use memory storage.\n' >&2
  exit 2
fi
default_blend=0
if [[ -n "$trace_case" ]]; then default_blend=1; fi
blend="${ES2_PD_BLEND:-$default_blend}"
case "$blend" in
  0|1) ;;
  *) printf 'ES2_PD_BLEND must be 0 or 1.\n' >&2; exit 2 ;;
esac
blend_probe="${ES2_PD_BLEND_PROBE:-0}"
case "$trace_case:$blend:$storage_mode" in
  :*|synthetic:*:memory|mtrag:1:memory|mtrag:1:independent-l2|shared-mp:*:memory|shared-mp:*:independent-l2) ;;
  *) printf 'MT-RAG tracing requires Blend with memory or independent-l2.\n' >&2; exit 2 ;;
esac
nixl_payload="${ES2_KVTRACE_NIXL_PAYLOAD:-0}"
nixl_payload_max="${ES2_KVTRACE_NIXL_PAYLOAD_MAX_BYTES:-2147483648}"
case "$nixl_payload:$trace_case" in
  0:*) ;;
  1:mtrag)
    if [[ -z "${ES2_KVTRACE_CHECKOUT:-}" || ! "$nixl_payload_max" =~ ^[1-9][0-9]{0,10}$ ]]; then
      printf 'Full KV capture requires a tracing checkout and a positive byte budget.\n' >&2
      exit 2
    fi ;;
  *) printf 'Full KV capture is available with --trace-mtrag.\n' >&2; exit 2 ;;
esac
if [[ -n "${ES2_KVTRACE_CHECKOUT:-}" && -z "$trace_case" ]]; then
  printf 'Select --trace-synthetic, --trace-mtrag, or --trace-shared-mp to enable capture.\n' >&2
  exit 2
fi
tensor_samples="${ES2_KVTRACE_TENSOR_SAMPLES:-0}"
case "$tensor_samples:$trace_case" in
  0:*) ;;
  1:synthetic)
    if [[ -z "${ES2_KVTRACE_CHECKOUT:-}" ]]; then
      printf 'Tensor sampling requires ES2_KVTRACE_CHECKOUT.\n' >&2
      exit 2
    fi ;;
  *) printf 'Use ES2_KVTRACE_TENSOR_SAMPLES=1 only with the synthetic trace.\n' >&2; exit 2 ;;
esac
case "$blend_probe:$run_kind" in
  0:*|1:smoke) ;;
  *) printf 'ES2_PD_BLEND_PROBE=1 is available for the smoke test.\n' >&2; exit 2 ;;
esac
match_blend_prefill="${ES2_PD_MATCH_BLEND_PREFILL:-0}"
case "$match_blend_prefill" in
  0|1) ;;
  *) printf 'ES2_PD_MATCH_BLEND_PREFILL must be 0 or 1.\n' >&2; exit 2 ;;
esac
prefill_args=("${scheduler_args[@]}")
if [[ "$blend" == 1 || "$blend_probe" == 1 || "$match_blend_prefill" == 1 || "$targeted" == 1 || -n "$trace_case" ]]; then
  prefill_args=(--max-model-len "$max_context" --max-num-seqs 1
    --max-num-batched-tokens "$max_context" --no-enable-chunked-prefill --no-async-scheduling
    --attention-backend FLASH_ATTN)
fi
: "${SLURM_JOB_ID:?Run inside the GPU allocation}"
if [[ "${ES2_PD_DECODERS:-$decoders}" != "$decoders" ]]; then
  printf 'This run requires ES2_PD_DECODERS=%s.\n' "$decoders" >&2
  exit 2
fi
worker_roles=(prefill decode0)
if [[ "$decoders" == 3 ]]; then worker_roles+=(decode1 decode2); fi
worker_count="${#worker_roles[@]}"
host="$(hostname -s)"
case "$host" in
  gpu-grad-01|gpu-teach-01) ;;
  *) printf 'Run on gpu-grad-01 or gpu-teach-01. Found %s.\n' "$host" >&2; exit 1 ;;
esac
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
driver_major="${driver%%.*}"
if ! [[ "$driver_major" =~ ^[0-9]+$ ]] || (( driver_major < 580 )); then
  printf 'CUDA 13.2 requires NVIDIA driver branch 580 or newer. Found %s on %s.\n' "$driver" "$host" >&2
  exit 1
fi
IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU assignment}"
if (( ${#gpus[@]} != worker_count )) ||
  [[ "$(printf '%s\n' "${gpus[@]}" | sed '/^$/d' | sort -u | wc -l)" -ne "$worker_count" ]]; then
  printf 'Expected %s distinct Slurm GPU devices\n' "$worker_count" >&2
  exit 1
fi
launcher_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
mode="$(cat "$launcher_dir/deployment")"
if [[ "$mode" != mp_per_engine ]]; then
  printf 'Run from the per-engine LMCache MP branch checkout.\n' >&2
  exit 2
fi
manifest="$(realpath "$1")"
manifest_sha=7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f
printf '%s  %s\n' "$manifest_sha" "$manifest" | sha256sum -c -
common="$(dirname "$manifest")"
root="$(cd "$2" && pwd -P)"
source_dir="$root/source"
mkdir -p "$3"
results_dir="$(cd "$3" && pwd -P)"
l2_parent=
if [[ "$storage_mode" != memory ]]; then
  : "${ES2_PD_L2_ROOT:?Set ES2_PD_L2_ROOT to the job directory on the shared filesystem}"
  mkdir -p -- "$ES2_PD_L2_ROOT"
  l2_parent="$(cd "$ES2_PD_L2_ROOT" && pwd -P)"
  case "$l2_parent/" in
    "$results_dir/"*)
      printf 'ES2_PD_L2_ROOT must be outside the results directory.\n' >&2
      exit 2 ;;
  esac
fi
exec 9>"$root/.smoke.lock"
flock -n 9
export PATH="$HOME/.local/bin:$PATH"
command -v curl setsid nvidia-smi
df -h "$root"

project_commit="$(git -C "$source_dir" rev-parse HEAD)"
launcher_commit="$(git -C "$launcher_dir" rev-parse HEAD)"
venv="$root/venv"
python="$venv/bin/python"
if [[ ! -r "$root/runtime-ready" || "$(<"$root/runtime-ready")" != "$project_commit" ||
      ! -s "$root/build-receipt.json" || ! -s "$root/build.log" || ! -s "$root/packages.txt" ||
      ! -x "$python" || ! -x "$venv/bin/vllm" || ! -x "$venv/bin/lmcache" ||
      ! -x "$venv/bin/vllm-router" ]]; then
  printf 'Build the runtime for source commit %s in %s before running the smoke test.\n' \
    "$project_commit" "$root" >&2
  exit 1
fi
if [[ "$launcher_dir" != "$source_dir" ]]; then
  built_sources="$(git -C "$source_dir" rev-parse "$project_commit:third_party/checkouts")"
  launcher_sources="$(git -C "$launcher_dir" rev-parse "$launcher_commit:third_party/checkouts")"
  if [[ "$built_sources" != "$launcher_sources" || "$mode" != "$(cat "$source_dir/deployment")" ]]; then
    printf 'Use a launcher with the same deployment and upstream source trees as the built runtime.\n' >&2
    exit 1
  fi
fi

report="$(mktemp -d "$results_dir/results.XXXXXX")"
printf 'Results directory %s\n' "$report"
l2_root=
if [[ -n "$l2_parent" ]]; then
  l2_root="$(mktemp -d "$l2_parent/${report##*/}.XXXXXX")"
  printf 'L2 directory %s\n' "$l2_root"
fi
pids=()
serving_pids=()
cache_server_pids=()
ipc_dir=
stop_trace_processes() {
  local signal="$1" i pid
  shift
  local -a group_pids=("$@")
  local deadline=$((SECONDS + 30))
  for ((i=${#group_pids[@]}-1; i>=0; i--)); do
    kill "-$signal" -- "${group_pids[i]}" 2>/dev/null || true
  done
  for pid in "$@"; do
    while kill -0 -- "-$pid" 2>/dev/null && (( SECONDS < deadline )); do sleep 1; done
    if kill -0 -- "-$pid" 2>/dev/null; then
      printf '%s\n' "$pid" >> "$report/forced-shutdown-pgids.txt"
      kill -KILL -- "-$pid" 2>/dev/null || true
    fi
  done
}
stop_processes() {
  local i pid
  if [[ -z "${pids[0]:-}" ]]; then return 0; fi
  if [[ -n "$trace_case" ]]; then
    # Let vLLM's frontend stop EngineCore while LMCache is still reachable.
    if [[ -n "${serving_pids[0]:-}" ]]; then stop_trace_processes TERM "${serving_pids[@]}"; fi
    # Uvicorn replays the signal after teardown. SIGINT lets Python run atexit.
    if [[ -n "${cache_server_pids[0]:-}" ]]; then stop_trace_processes INT "${cache_server_pids[@]}"; fi
  else
    for ((i=${#pids[@]}-1; i>=0; i--)); do kill -TERM -- "-${pids[i]}" 2>/dev/null || true; done
  fi
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  pids=()
}
cleanup() {
  local status=$?
  trap - EXIT
  stop_processes
  if [[ -n "$ipc_dir" ]]; then rm -rf -- "$ipc_dir"; fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '%s\n' "$project_commit" > "$report/source-commit.txt"
printf '%s\n' "$launcher_commit" > "$report/launcher-commit.txt"
printf '%s\n' "$mode" > "$report/deployment.txt"
cp -- "$root/build-receipt.json" "$root/build.log" "$root/packages.txt" "$report/"
cp -- "$source_dir/third_party/upstream/sources.tsv" "$report/upstream-pins.tsv"
cp -- "$manifest" "$report/manifest.json"
workload_receipt=
if [[ -n "$mtrag_conversation" ]]; then
  workload_receipt="$report/workload.json"
  "$python" -B "$launcher_dir/scripts/upstream_pd_mp_blend_trace_test.py" \
    --describe-conversation "$mtrag_conversation" > "$workload_receipt"
  "$python" -B - "$workload_receipt" "$mtrag_conversation" "$max_context" "$nixl_payload" "$nixl_payload_max" <<'PY'
import json
import sys
from pathlib import Path

path, conversation, context, capture, budget = sys.argv[1:]
workload = json.loads(Path(path).read_text())
if workload["first_source_row"] != int(conversation):
    raise SystemExit("The workload receipt does not identify the selected conversation")
if workload["max_prompt_tokens"] + workload["max_output_tokens"] > int(context):
    raise SystemExit(f"The selected conversation exceeds the {context}-token engine context")
if capture == "1":
    # Two endpoints, 36 layers, K and V, eight 128-value heads, and two bytes per BF16 value.
    required = workload["prompt_tokens"] * 2 * 36 * 2 * 8 * 128 * 2
    if required > int(budget):
        raise SystemExit(f"Set ES2_KVTRACE_NIXL_PAYLOAD_MAX_BYTES to at least {required} for this conversation")
PY
  cp -- "$launcher_dir/workloads/upstream_pd_mtrag_affinity.json.gz" "$report/cohort.json.gz"
else
  cp -- "$launcher_dir/workloads/$cohort_file" "$report/cohort.json.gz"
fi
if [[ "$targeted_workload" == qa ]]; then
  "$python" -B "$launcher_dir/scripts/upstream_pd_mp_blend_qa.py" "$report/cohort.json.gz"
fi
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv | tee "$report/gpus.csv"

unset PYTHONPATH PYTHONHOME VLLM_PRECOMPILED_WHEEL_LOCATION VLLM_DOCKER_BUILD_CONTEXT \
  KVTRACE_DIR KVTRACE_ROLE KVTRACE_WORKER KVTRACE_PLAN KVTRACE_TENSOR_SAMPLES \
  KVTRACE_NIXL_PAYLOAD KVTRACE_NIXL_PAYLOAD_MAX_BYTES KVTRACE_GPU_WRITES
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR="$root/tmp"
export HF_HOME="$common/huggingface" HF_HUB_CACHE="$common/huggingface/hub"
export XDG_CACHE_HOME="$root/cache"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
mkdir -p "$TMPDIR"
CUDA_HOME="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')"
export CUDA_HOME CUDA_INC_PATH="$CUDA_HOME/include/cccl" PATH="$venv/bin:$CUDA_HOME/bin:$PATH"
# FlashInfer searches lib64 by default, while the CUDA wheels install in lib.
export FLASHINFER_EXTRA_LDFLAGS="${FLASHINFER_EXTRA_LDFLAGS:+$FLASHINFER_EXTRA_LDFLAGS }-L$CUDA_HOME/lib"
"$python" - "$worker_count" "$root/build-receipt.json" "$mode" <<'PY'
import json
import sys
from importlib.metadata import version
from pathlib import Path

import torch

import lmcache.cuda_ops
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector

count = int(sys.argv[1])
if torch.version.cuda != "13.2" or torch.cuda.device_count() != count:
    raise SystemExit(f"Expected CUDA 13.2 and {count} visible GPUs")
receipt = json.loads(Path(sys.argv[2]).read_text())
if receipt.get("deployment") != sys.argv[3]:
    raise SystemExit("Build receipt must match the per-engine LMCache MP deployment")
if receipt["versions"].get("vllm-router") != version("vllm-router"):
    raise SystemExit("Installed vllm-router differs from the build receipt")
built = set(receipt["cuda_architectures"].split(";"))
visible = {".".join(map(str, torch.cuda.get_device_capability(i))) for i in range(count)}
if not visible <= built:
    raise SystemExit(f"Runtime build targets {sorted(built)}, but allocation needs {sorted(visible)}")
PY

base="${ES2_PD_PORT_BASE:-18780}"
engine_port_count=$((2 + 7 * worker_count))
port_count=$engine_port_count
if [[ "$routing" == affinity ]]; then
  port_count=$((engine_port_count + 2 * decoders))
fi
if ! [[ "$base" =~ ^[1-9][0-9]{0,4}$ ]] || (( base < 1024 || base + port_count > 65536 )); then
  printf 'ES2_PD_PORT_BASE must be an integer from 1024 through %s\n' "$((65536 - port_count))" >&2
  exit 1
fi
"$python" - "$base" "$port_count" <<'PY'
import socket
import sys

base, count = map(int, sys.argv[1:])
for port in range(base, base + count):
    with socket.socket() as sock:
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            sys.exit(f"Port {port}: {error}. Set ES2_PD_PORT_BASE to a free range.")
PY

# Unix sockets need short node-local paths. Bulk build and runtime data stay in the job directory.
ipc_dir="$(mktemp -d /tmp/es2pd.XXXXXX)"
export VLLM_RPC_BASE_PATH="$ipc_dir" TMPDIR="$ipc_dir"
gpu_memory="${ES2_PD_GPU_MEMORY_UTILIZATION:-0.90}"
if [[ "$blend" == 1 ]]; then
  blend_plugins="$ipc_dir/python"
  plugin_meta="$blend_plugins/es2_mp_blend-0.1.0.dist-info"
  mkdir -p "$plugin_meta"
  printf 'Metadata-Version: 2.1\nName: es2-mp-blend\nVersion: 0.1.0\n' > "$plugin_meta/METADATA"
  printf '[vllm.general_plugins]\nes2_mp_blend = es2_mp_blend:register_connector\n' > "$plugin_meta/entry_points.txt"
fi

model=Qwen/Qwen3-4B-Instruct-2507
revision=cdbee75f17c01a7cc42f958dc650907174af0554
trace_checkout=
if [[ -n "${ES2_KVTRACE_CHECKOUT:-}" ]]; then
  trace_checkout="$(cd "$ES2_KVTRACE_CHECKOUT" && pwd -P)"
  if [[ -n "$(git -C "$trace_checkout" status --porcelain)" ]]; then
    printf 'Capture requires a clean tracing checkout.\n' >&2
    exit 1
  fi
  trace_commit="$(git -C "$trace_checkout" rev-parse HEAD)"
  "$python" -B - "$report/capture-config.json" "$trace_case" "$decoders" "$model" "$revision" \
    "$gpu_memory" "$launcher_commit" "$project_commit" "$trace_commit" "$blend" \
    "$mp_layout" "$storage_mode" "${ES2_PD_BLEND_RECOMPUTE_RATIO:-0.15}" \
    "$tensor_samples" "$nixl_payload" "$nixl_payload_max" "$routing" "$workload_receipt" <<'PY'
import json
import sys
from pathlib import Path

(
    path, case, decoders, model, revision, gpu_memory, launcher, build, tracing,
    blend, mp_layout, storage, ratio, samples, payload, payload_max,
    routing, workload_receipt,
) = sys.argv[1:]
decoders = int(decoders)
engines = ["prefill", *(f"decode{i}" for i in range(decoders))]
servers = engines[:1] if mp_layout == "shared" else engines
workload = json.loads(Path(workload_receipt).read_text()) if workload_receipt else None
expected = 5 if case == "mtrag" else (3 if case == "shared-mp" and storage == "independent-l2" else 2)
metadata = {
    "case": case, "mode": "capture", "blend": blend == "1",
    "tensor_sampling": samples == "1",
    "nixl_payload_capture": payload == "1",
    "nixl_payload_max_bytes": int(payload_max) if payload == "1" else None,
    "gpu_write_capture": payload == "1",
    "blend_recompute_ratio": float(ratio) if blend == "1" else None,
    "expected_request_count": workload["expected_request_count"] if workload else expected,
    "model": model, "model_revision": revision, "tokenizer_revision": revision,
    "launcher_commit": launcher, "build_commit": build, "tracing_commit": tracing,
    "router": "vllm-router-0.1.17", "routing": routing,
    "router_dispatch": "unsupported",
    "tensor_parallel_size": 1, "decoders": decoders, "kv_format": "BF16",
    "initial_state": "fresh_processes", "l1_size_gib_per_server": 2,
    "mp_layout": mp_layout, "storage": storage, "gpu_memory_utilization": float(gpu_memory),
    "gpu_block_tokens": 16, "lmcache_chunk_tokens": 256,
    "expected_roles": engines + [f"lmcache-{actor}" for actor in servers],
}
if workload is not None:
    metadata["mtrag_workload"] = workload
Path(path).write_text(json.dumps(metadata, indent=2) + "\n")
PY
  PYTHONPATH="$trace_checkout" "$python" -B -m collector init "$report/raw" \
    --run "${SLURM_JOB_ID}-${report##*/}" --metadata "$report/capture-config.json"
  PYTHONPATH="$trace_checkout" "$python" -B -m installer stage \
    --deployment "$source_dir" --raw "$report/raw" --overlay "$ipc_dir/kvtrace"
fi
export VLLM_KV_CACHE_LAYOUT=HND VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
export UCX_NET_DEVICES=all VLLM_LOG_STATS_INTERVAL=1
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
if [[ "$storage_mode" == independent-l2 && "$conversations" == 1 && "$trace_case" != mtrag ]]; then
  # The direct proof resets P's GPU prefix cache after the measured replay.
  export VLLM_SERVER_DEV_MODE=1
fi

launch_process() {
  local actor="$1"
  shift
  setsid "$@" > "$results/$actor.log" 2>&1 9>&- &
  last_pid=$!
  pids+=("$last_pid")
  case "$actor" in
    lmcache-*) cache_server_pids+=("$last_pid") ;;
    *) serving_pids+=("$last_pid") ;;
  esac
}

trace_env() {
  local actor="$1" existing_pythonpath="${2:-}"
  trace_environment=()
  if [[ -n "$trace_checkout" ]]; then
    trace_environment=("KVTRACE_DIR=$report/raw" "KVTRACE_ROLE=$actor"
      "KVTRACE_WORKER=$actor" "KVTRACE_PLAN=$report/raw/install-plan.json"
      "PYTHONPATH=$ipc_dir/kvtrace:$trace_checkout${existing_pythonpath:+:$existing_pythonpath}")
  elif [[ -n "$existing_pythonpath" ]]; then
    trace_environment=("PYTHONPATH=$existing_pythonpath")
  fi
}

wait_http() {
  local pid="$1" port="$2" path="$3" actor="$4" deadline=$((SECONDS + 900))
  until curl --noproxy '*' --max-time 2 -fs "http://127.0.0.1:$port/$path" >/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
      printf '%s failed to start. See %s/%s.log\n' "$actor" "$results" "$actor" >&2
      return 1
    fi
    sleep 2
  done
}

launch_engine() {
  local actor="$1" gpu="$2" port="$3" cache_port="$4" role="$5" side_port="$6" internal_port="$7"
  local cache_config connector cache_connector=LMCacheMPConnector pythonpath=
  local cache_module=lmcache.integration.vllm.lmcache_mp_connector cache_extra=
  local -a engine_args=("${scheduler_args[@]}")
  local -a trace_environment=()
  local -a engine_env=("CUDA_VISIBLE_DEVICES=$gpu" "VLLM_PORT=$internal_port"
    "VLLM_NIXL_SIDE_CHANNEL_PORT=$side_port")
  if [[ "$actor" == prefill ]]; then
    engine_args=("${prefill_args[@]}")
    if [[ "$blend_probe" == 1 || "$targeted_workload" == qa || "$targeted_workload" == warm-repeat-threads ]]; then
      engine_env+=(VLLM_SERVER_DEV_MODE=1)
    fi
  fi
  if [[ "$blend" == 1 && "$actor" == prefill ]]; then
    cache_connector=EvidenceStoreMPBlendConnector
    cache_module=es2_mp_blend.connector
    cache_extra=",\"es2.blend.recompute_ratio\":$blend_ratio"
    engine_args+=(
      --model-class-overrides '{"Qwen3ForCausalLM":"es2_mp_blend.model:EvidenceStoreQwen3ForCausalLM"}')
    pythonpath="$launcher_dir:$blend_plugins"
    engine_env+=("ES2_PD_BLEND_TRACE_FILE=$results/blend-events.jsonl")
    if [[ -n "${VLLM_PLUGINS+x}" ]]; then
      engine_env+=("VLLM_PLUGINS=${VLLM_PLUGINS:+$VLLM_PLUGINS,}es2_mp_blend")
    fi
  fi
  if [[ -n "$trace_case" ]]; then
    engine_args+=(--block-size 16 --dtype bfloat16)
    engine_env+=("VLLM_WORKER_SHUTDOWN_TIMEOUT_SECONDS=20")
  fi
  if [[ "$tensor_samples" == 1 || "$nixl_payload" == 1 ]]; then
    engine_args+=(--distributed-executor-backend uni)
    if [[ "$actor" != prefill ]]; then
      engine_args+=(--no-async-scheduling --attention-backend FLASH_ATTN)
    fi
  fi
  if [[ "$tensor_samples" == 1 ]]; then
    engine_env+=("KVTRACE_TENSOR_SAMPLES=1")
  fi
  if [[ "$nixl_payload" == 1 ]]; then
    engine_env+=("KVTRACE_NIXL_PAYLOAD=1" "KVTRACE_NIXL_PAYLOAD_MAX_BYTES=$nixl_payload_max" "KVTRACE_GPU_WRITES=1")
  fi
  trace_env "$actor" "$pythonpath"
  cache_config="{\"kv_connector\":\"$cache_connector\",\"kv_connector_module_path\":\"$cache_module\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.host\":\"grpc://127.0.0.1\",\"lmcache.mp.port\":$cache_port,\"lmcache.mp.use_vmm_api\":false,\"lmcache.mp.save_decode_cache\":false$cache_extra}}"
  connector="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\"},$cache_config]}}"
  launch_process "$actor" env "${engine_env[@]}" "${trace_environment[@]}" \
    "$venv/bin/vllm" serve "$model" --host 127.0.0.1 --port "$port" \
    --revision "$revision" --tokenizer-revision "$revision" \
    --tensor-parallel-size 1 "${engine_args[@]}" --gpu-memory-utilization "$gpu_memory" \
    --enforce-eager --enable-prefix-caching --kv-transfer-config "$connector"
}

results="$report/pd"
mkdir "$results"
printf '%s\n' "${prefill_args[@]}" > "$results/prefill-scheduler.txt"
if [[ "$blend_probe" == 1 ]]; then
  printf '{"blend": %s, "reset_gpu_prefix": true}\n' "$blend" > "$results/paired-probe.json"
fi
blend_ratio=
if [[ "$blend" == 1 ]]; then
  blend_ratio="$("$python" -B - "$results/blend.json" "${ES2_PD_BLEND_RECOMPUTE_RATIO:-0.15}" \
    "$launcher_dir/es2_mp_blend" <<'PY'
import hashlib
import json
import sys
from pathlib import Path

receipt, ratio_text, source = sys.argv[1:]
try:
    ratio = float(ratio_text)
except ValueError:
    ratio = 0.0
if not 0 < ratio <= 1:
    raise SystemExit("ES2_PD_BLEND_RECOMPUTE_RATIO must be a number in (0, 1].")
source = Path(source)
files = sorted(source.glob("*.py"))
config = {
    "role": "prefill",
    "retrieval": "bulk",
    "model_architecture": "Qwen3ForCausalLM",
    "model_class": "es2_mp_blend.model:EvidenceStoreQwen3ForCausalLM",
    "connector": "EvidenceStoreMPBlendConnector",
    "recompute_ratio": ratio,
    "prefix_caching": True,
    "chunked_prefill": False,
    "async_scheduling": False,
    "max_num_seqs": 1,
    "attention_backend": "FLASH_ATTN",
    "kv_layout": "HND",
    "trace": "blend-events.jsonl",
    "source_sha256": {file.name: hashlib.sha256(file.read_bytes()).hexdigest() for file in files},
}
Path(receipt).write_text(json.dumps(config, indent=2) + "\n")
print(ratio)
PY
)"
fi
"$python" -B - "$results/storage.json" "$storage_mode" "$l2_root" "$mp_layout" "${worker_roles[@]}" <<'PY'
import json
import sys
from pathlib import Path

receipt, mode, root, layout, *workers = sys.argv[1:]
adapters = dict.fromkeys(workers)
if root:
    shared = mode == "shared-l2"
    for worker in workers:
        server = workers[0] if layout == "shared" else worker
        directory = Path(root) / ("shared" if shared else server)
        directory.mkdir(exist_ok=True)
        # Writes become visible by atomic rename. Give concurrent writers
        # separate temporary files even when their final keys match.
        adapters[worker] = {"type": "fs", "base_path": str(directory),
                            "relative_tmp_dir": f".tmp-{server}", "shared": shared}
storage = {"mode": mode, "l2_root": root or None, "mp_layout": layout, "adapters": adapters}
Path(receipt).write_text(json.dumps(storage, indent=2) + "\n")
PY
proxy_port=$base
api_ports=() cache_ports=() cache_metrics_ports=() cache_pids=() engine_pids=()
printf 'worker\tgpu\tapi_port\tlmcache_port\tlmcache_http_port\n' > "$results/topology.tsv"
for i in "${!worker_roles[@]}"; do
  actor="${worker_roles[i]}"
  api_ports[i]=$((base + 2 + 7 * i))
  if [[ "$mp_layout" == shared && "$i" != 0 ]]; then
    cache_ports[i]=${cache_ports[0]}
    cache_metrics_ports[i]=${cache_metrics_ports[0]}
    cache_pids[i]=${cache_pids[0]}
    printf '%s\t%s\t%s\t%s\t%s\n' "$actor" "${gpus[i]}" "${api_ports[i]}" \
      "${cache_ports[i]}" "${cache_metrics_ports[i]}" >> "$results/topology.tsv"
    continue
  fi
  cache_ports[i]=$((api_ports[i] + 3))
  cache_metrics_ports[i]=$((cache_ports[i] + 1))
  cache_args=(--coordinator-url "")
  if [[ "$blend" == 1 && "$actor" == prefill ]]; then
    cache_args+=(--engine-type blend)
  fi
  if [[ -n "$l2_root" ]]; then
    adapter="$("$python" -B -c '
import json
import sys
from pathlib import Path

storage = json.loads(Path(sys.argv[1]).read_text())
print(json.dumps(storage["adapters"][sys.argv[2]]))
' "$results/storage.json" "$actor")"
    cache_args+=(--l2-adapter "$adapter")
  fi
  cache_gpus="${gpus[i]}"
  if [[ "$mp_layout" == shared ]]; then cache_gpus="$CUDA_VISIBLE_DEVICES"; fi
  trace_env "lmcache-$actor"
  launch_process "lmcache-$actor" env "${trace_environment[@]}" CUDA_VISIBLE_DEVICES="$cache_gpus" \
    "$venv/bin/lmcache" server --instance-id "$actor" --host 127.0.0.1 --transport grpc \
    --port "${cache_ports[i]}" --http-host 127.0.0.1 --http-port "${cache_metrics_ports[i]}" \
    --l1-size-gb 2 --chunk-size 256 --eviction-policy LRU "${cache_args[@]}"
  cache_pids[i]=$last_pid
  printf '%s\t%s\t%s\t%s\t%s\n' "$actor" "${gpus[i]}" "${api_ports[i]}" \
    "${cache_ports[i]}" "${cache_metrics_ports[i]}" >> "$results/topology.tsv"
done
for i in "${!worker_roles[@]}"; do
  actor="${worker_roles[i]}"
  wait_http "${cache_pids[i]}" "${cache_metrics_ports[i]}" status "lmcache-$actor"
  port="${api_ports[i]}"
  kv_role=kv_producer
  if (( i > 0 )); then
    kv_role=kv_consumer
  fi
  launch_engine "$actor" "${gpus[i]}" "$port" "${cache_ports[i]}" \
    "$kv_role" "$((port + 1))" "$((port + 2))"
  engine_pids[i]=$last_pid
done
for i in "${!worker_roles[@]}"; do
  actor="${worker_roles[i]}"
  wait_http "${engine_pids[i]}" "${api_ports[i]}" health "$actor"
  curl --noproxy '*' --max-time 10 -fs "http://127.0.0.1:${cache_metrics_ports[i]}/status" \
    > "$results/cache-$actor-status.json"
done

launch_router() {
  local actor="$1" port="$2" metrics_port="$3" decode_port
  shift 3
  local -a args=(--host 127.0.0.1 --port "$port"
    --prometheus-host 127.0.0.1 --prometheus-port "$metrics_port"
    --vllm-pd-disaggregation --kv-connector nixl --policy round_robin
    --intra-node-data-parallel-size 1 --disable-retries
    --prefill "http://127.0.0.1:${api_ports[0]}")
  for decode_port in "$@"; do
    args+=(--decode "http://127.0.0.1:$decode_port")
  done
  launch_process "$actor" "$venv/bin/vllm-router" "${args[@]}"
  "$python" -B - "$last_pid" "$port" "$results" "$actor" "$#" "${args[@]}" <<'PY'
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

pid, port, results, actor, decoders, *args = sys.argv[1:]
decoders = int(decoders)
endpoint = f"http://127.0.0.1:{port}/readiness"
expected = {"prefill": {"healthy": 1, "total": 1},
            "decode": {"healthy": decoders, "total": decoders}}
http = build_opener(ProxyHandler({}))
deadline = time.monotonic() + 900
# A successful response alone does not mean that all workers are available.
while time.monotonic() < deadline:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        raise SystemExit(f"vllm-router exited before all workers were ready. See {results}/{actor}.log")
    try:
        with http.open(endpoint, timeout=2) as response:
            readiness = json.load(response)
        if all(readiness.get(role) == counts for role, counts in expected.items()):
            receipt = {"implementation": "vllm-router", "version": version("vllm-router"),
                       "args": args, "readiness": readiness}
            (Path(results) / f"{actor}.json").write_text(json.dumps(receipt, indent=2) + "\n")
            break
    except (OSError, ValueError):
        pass
    time.sleep(2)
else:
    raise SystemExit(f"vllm-router timed out waiting for all workers. See {results}/{actor}.log")
PY
}
launch_router router "$proxy_port" "$((base + 1))" "${api_ports[@]:1}"
affinity_ports=()
if [[ "$routing" == affinity ]]; then
  # Each listener uses the same prefill and can dispatch only to its one decoder.
  for ((i=0; i<decoders; i++)); do
    port=$((base + engine_port_count + 2 * i))
    affinity_ports+=("$port")
    launch_router "router-decode$i" "$port" "$((port + 1))" "${api_ports[i+1]}"
  done
  "$python" -B - "$results/affinity-routes.json" "$proxy_port" "$decoders" \
    "${api_ports[@]:1}" "${affinity_ports[@]}" <<'PY'
import json
import sys
from pathlib import Path

file, first_router, count, *values = sys.argv[1:]
count = int(count)
routes = {
    f"decode{i}": {"decoder_port": int(decoder_port), "affinity_router_port": int(router_port)}
    for i, (decoder_port, router_port) in enumerate(zip(values[:count], values[count:], strict=True))
}
receipt = {"round_robin_router_port": int(first_router), "decoders": routes}
Path(file).write_text(json.dumps(receipt, indent=2) + "\n")
PY
fi
if [[ "$trace_case" == shared-mp ]]; then
  "$python" -B "$launcher_dir/scripts/upstream_pd_mp_l2_probe.py" "$report/manifest.json" "$results" \
    --shared-mp --storage-mode "$storage_mode" --prefill-port "${api_ports[0]}" \
    --decoder-port "${api_ports[1]}" --prefill-cache-port "${cache_metrics_ports[0]}" \
    --decoder-cache-port "${cache_metrics_ports[1]}"
elif [[ -n "$trace_case" ]]; then
  replay_args=(--phase "$trace_case" --output "$results/replay" --router-port "$proxy_port"
    --prefill-cache-port "${cache_metrics_ports[0]}" --blend-events "$results/blend-events.jsonl")
  if [[ "$trace_case" == mtrag && -n "$trace_checkout" ]]; then
    replay_args+=(--trace-inputs "$report/raw/mtrag-inputs.json")
  fi
  if [[ -n "$mtrag_conversation" ]]; then
    replay_args+=(--conversation "$mtrag_conversation" --route-policy "$routing")
    for port in "${api_ports[@]:1}"; do replay_args+=(--decoder-port "$port"); done
    if [[ "$routing" == affinity ]]; then
      for port in "${affinity_ports[@]}"; do replay_args+=(--affinity-router-port "$port"); done
    fi
  fi
  "$python" -B "$launcher_dir/scripts/upstream_pd_mp_blend_trace_test.py" "${replay_args[@]}"
elif [[ "$targeted" == 1 ]]; then
  case_mode=prefix
  if [[ "$blend" == 1 ]]; then case_mode=blend; fi
  case_args=("$launcher_dir/scripts/upstream_pd_mp_blend_cases.py"
    "$report/manifest.json" "$report/cohort.json.gz" "$results" --workload "$targeted_workload")
  if [[ "$targeted_workload" == qa ]]; then
    case_args=("$launcher_dir/scripts/upstream_pd_mp_blend_qa.py" "$report/cohort.json.gz" "$results")
  fi
  "$python" -B "${case_args[@]}" \
    --router-port "$proxy_port" --prefill-port "${api_ports[0]}" \
    --prefill-cache-port "${cache_metrics_ports[0]}" --decoder-ports "${api_ports[@]:1}" \
    --mode "$case_mode"
else
  "$python" -B "$launcher_dir/scripts/upstream_pd_mp_load.py" "$report/manifest.json" "$results" \
    "$proxy_port" "${api_ports[@]:1}" --prefill-port "${api_ports[0]}" \
    --worker-cache-ports "${cache_metrics_ports[@]}" \
    --cohort "$report/cohort.json.gz" --conversations "$conversations" --max-context "$max_context" \
    --gpu-memory-utilization "$gpu_memory"
fi
if [[ -n "$l2_root" && "$run_kind" == smoke ]]; then
  "$python" -B "$launcher_dir/scripts/upstream_pd_mp_l2_probe.py" "$report/manifest.json" "$results" \
    --storage-mode "$storage_mode" --prefill-port "${api_ports[0]}" --decoder-port "${api_ports[1]}" \
    --prefill-cache-port "${cache_metrics_ports[0]}" --decoder-cache-port "${cache_metrics_ports[1]}"
fi
if [[ "$run_kind" == smoke && ( "$blend" == 1 || "$blend_probe" == 1 ) ]]; then
  probe_args=(--mode prefix)
  if [[ "$blend" == 1 ]]; then probe_args=(--mode blend); fi
  if [[ "$blend_probe" == 1 ]]; then probe_args+=(--reset-gpu-prefix); fi
  "$python" -B "$launcher_dir/scripts/upstream_pd_mp_blend_probe.py" "$report/manifest.json" "$results" \
    --router-port "$proxy_port" --prefill-port "${api_ports[0]}" \
    --prefill-cache-port "${cache_metrics_ports[0]}" \
    --decoder-ports "${api_ports[@]:1}" "${probe_args[@]}"
fi
stop_processes

deployment_label="Upstream per-engine LMCache MP 1P+3D"
if [[ "$blend" == 1 ]]; then
  deployment_label="EvidenceStore per-engine MP Blend 1P+3D"
fi
if [[ -n "$trace_case" ]]; then
  printf '%s replay finished (Blend %s, %s). Results %s\n' "$trace_case" "$blend" "$storage_mode" "$report"
elif [[ "$targeted" == 1 ]]; then
  printf '%s targeted replay passed. Results %s\n' "$deployment_label" "$report"
elif [[ "$run_kind" == smoke ]]; then
  printf '%s smoke passed (five turns, %s). Results %s\n' "$deployment_label" "$storage_mode" "$report"
else
  printf '%s replay passed for %s concurrent conversations (%s). Results %s\n' \
    "$deployment_label" "$conversations" "$storage_mode" "$report"
fi
