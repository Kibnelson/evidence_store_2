#!/usr/bin/env bash
set -euo pipefail
set +m
umask 077

if (( $# < 3 || $# > 4 )); then
  printf 'Usage: %s MANIFEST JOB_DIR RESULTS_DIR [--qa-prefix|--qa-blend|--mtrag-prefix|--mtrag-blend]\n' "$0" >&2
  exit 2
fi
workload=""
cache_mode=""
blend_enabled=true
case "${4:-}" in
  '') ;;
  --qa-prefix|--qa-blend|--mtrag-prefix|--mtrag-blend)
    selection="${4#--}"
    workload="${selection%-*}"
    cache_mode="${selection##*-}"
    if [[ "$cache_mode" == prefix ]]; then blend_enabled=false; fi
    ;;
  *) printf 'Unknown replay option %s\n' "$4" >&2; exit 2 ;;
esac

: "${SLURM_JOB_ID:?Run inside the GPU allocation}"
host="$(hostname -s)"
case "$host" in
  gpu-grad-01|gpu-teach-01) ;;
  *) printf 'Run on gpu-grad-01 or gpu-teach-01. Found %s.\n' "$host" >&2; exit 1 ;;
esac

IFS=, read -r -a gpus <<< "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU assignment}"
worker_count="${#gpus[@]}"
if [[ "$worker_count" != 1 && "$worker_count" != 4 ]] ||
   [[ "$(printf '%s\n' "${gpus[@]}" | sed '/^$/d' | sort -u | wc -l)" -ne "$worker_count" ]]; then
  printf 'Expected one or four distinct Slurm GPU devices.\n' >&2
  exit 1
fi
if [[ -n "$workload" && "$worker_count" != 1 ]]; then
  printf 'Warm-cache replay requires one GPU so each request goes to the same replica.\n' >&2
  exit 2
fi
driver="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | sort -u)"
driver_major="${driver%%.*}"
if ! [[ "$driver_major" =~ ^[0-9]+$ ]] || (( driver_major < 580 )); then
  printf 'CUDA 13.2 requires NVIDIA driver branch 580 or newer. Found %s on %s.\n' "$driver" "$host" >&2
  exit 1
fi

launcher_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
mode="$(cat "$launcher_dir/deployment")"
if [[ "$mode" != colocated_blend ]]; then
  printf 'Run from the colocated Blend branch checkout.\n' >&2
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
exec 9>"$root/.smoke.lock"
flock -n 9

project_commit="$(git -C "$source_dir" rev-parse HEAD)"
launcher_commit="$(git -C "$launcher_dir" rev-parse HEAD)"
venv="$root/venv"
python="$venv/bin/python"
if [[ ! -r "$root/runtime-ready" || "$(<"$root/runtime-ready")" != "$project_commit" ||
      ! -s "$root/build-receipt.json" || ! -s "$root/build.log" || ! -s "$root/packages.txt" ||
      ! -x "$python" || ! -x "$venv/bin/vllm" || ! -x "$venv/bin/vllm-router" ]]; then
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
results="$report/colocated"
mkdir -p "$results"
printf 'Results directory %s\n' "$report"
printf '%s\n' "$project_commit" > "$report/source-commit.txt"
printf '%s\n' "$launcher_commit" > "$report/launcher-commit.txt"
printf '%s\n' "$mode" > "$report/deployment.txt"
cp -- "$root/build-receipt.json" "$root/build.log" "$root/packages.txt" "$report/"
cp -- "$source_dir/third_party/upstream/sources.tsv" "$report/upstream-pins.tsv"
cp -- "$manifest" "$report/manifest.json"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv | tee "$report/gpus.csv"

pids=()
ipc_dir=""
cleanup() {
  local status=$? i pid
  trap - EXIT
  for ((i=${#pids[@]}-1; i>=0; i--)); do kill -TERM -- "-${pids[i]}" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  if [[ -n "$ipc_dir" ]]; then rm -rf -- "$ipc_dir"; fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

unset PYTHONPATH PYTHONHOME VLLM_PRECOMPILED_WHEEL_LOCATION VLLM_DOCKER_BUILD_CONTEXT
ipc_dir="$(mktemp -d /tmp/es2-colocated.XXXXXX)"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR="$ipc_dir"
export HF_HOME="$common/huggingface" HF_HUB_CACHE="$common/huggingface/hub"
export XDG_CACHE_HOME="$root/cache"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
CUDA_HOME="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')"
export CUDA_HOME CUDA_INC_PATH="$CUDA_HOME/include/cccl" PATH="$venv/bin:$CUDA_HOME/bin:$PATH"
export FLASHINFER_EXTRA_LDFLAGS="${FLASHINFER_EXTRA_LDFLAGS:+$FLASHINFER_EXTRA_LDFLAGS }-L$CUDA_HOME/lib"
export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
export VLLM_LOG_STATS_INTERVAL=1 VLLM_KV_CACHE_LAYOUT=NHD
command -v curl setsid nvidia-smi

"$python" - "$worker_count" "$root/build-receipt.json" "$mode" <<'PY'
import json
import sys
from importlib.metadata import version
from pathlib import Path

import torch
from lmcache.inprocess.integration.vllm.vllm_v1_adapter import (
    LMCacheConnectorV1Impl as InProcessConnector,
)
from lmcache.integration.vllm.vllm_v1_adapter import LMCacheConnectorV1Impl

count = int(sys.argv[1])
if torch.version.cuda != "13.2" or torch.cuda.device_count() != count:
    raise SystemExit(f"Expected CUDA 13.2 and {count} visible GPUs")
receipt = json.loads(Path(sys.argv[2]).read_text())
if receipt.get("deployment") != sys.argv[3]:
    raise SystemExit("Build receipt must match the colocated Blend deployment")
if LMCacheConnectorV1Impl is not InProcessConnector:
    raise SystemExit("The vLLM connector does not resolve to LMCache InProcess")
packages = ("torch", "vllm", "lmcache", "lmcache_inprocess", "vllm-router")
for package in packages:
    installed = version(package)
    if receipt["versions"].get(package) != installed:
        raise SystemExit(f"Installed {package} {installed} differs from the build receipt")
built = set(receipt["cuda_architectures"].split(";"))
visible = {".".join(map(str, torch.cuda.get_device_capability(i))) for i in range(count)}
if not visible <= built:
    raise SystemExit(f"Runtime build targets {sorted(built)}, but allocation needs {sorted(visible)}")
PY

base="${ES2_COLOCATED_PORT_BASE:-18780}"
port_count=$((2 + 4 * worker_count))
if ! [[ "$base" =~ ^[1-9][0-9]{0,4}$ ]] || (( base < 1024 || base + port_count > 65536 )); then
  printf 'ES2_COLOCATED_PORT_BASE must be an integer from 1024 through %s.\n' "$((65536 - port_count))" >&2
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
            sys.exit(f"Port {port}: {error}. Set ES2_COLOCATED_PORT_BASE to a free range.")
PY

launch_process() {
  local actor="$1"
  shift
  setsid "$@" > "$results/$actor.log" 2>&1 9>&- &
  last_pid=$!
  pids+=("$last_pid")
}

wait_http() {
  local pid="$1" port="$2" actor="$3" deadline=$((SECONDS + 900))
  until curl --noproxy '*' --max-time 2 -fs "http://127.0.0.1:$port/health" >/dev/null; do
    if ! kill -0 "$pid" 2>/dev/null || (( SECONDS >= deadline )); then
      printf '%s failed to start. See %s/%s.log\n' "$actor" "$results" "$actor" >&2
      return 1
    fi
    sleep 2
  done
}

cache_config="$results/lmcache.yaml"
cat > "$cache_config" <<'YAML'
chunk_size: 256
local_cpu: true
max_local_cpu_size: 2
use_layerwise: true
blend_special_str: ' # # '
blend_check_layers: [1]
blend_recompute_ratios: [0.15]
save_unfull_chunk: true
enable_async_loading: false
enable_controller: false
enable_p2p: false
enable_pd: false
YAML
printf 'enable_blending: %s\n' "$blend_enabled" >> "$cache_config"
if [[ -n "$workload" ]]; then
  cat >> "$cache_config" <<YAML
internal_api_server_enabled: true
internal_api_server_include_index_list: [1]
internal_api_server_port_start: 6999
internal_api_server_socket_path_prefix: '$ipc_dir/lmcache'
YAML
else
  printf 'internal_api_server_enabled: false\n' >> "$cache_config"
fi
unset LMCACHE_ENABLE_BLENDING LMCACHE_INTERNAL_API_SERVER_ENABLED \
  LMCACHE_INTERNAL_API_SERVER_INCLUDE_INDEX_LIST LMCACHE_INTERNAL_API_SERVER_PORT_START \
  LMCACHE_INTERNAL_API_SERVER_SOCKET_PATH_PREFIX

model=Qwen/Qwen3-4B-Instruct-2507
revision=cdbee75f17c01a7cc42f958dc650907174af0554
# LMCache's segment tokenizer receives the model path and loads from there.
model_path="$("$python" - "$model" "$revision" "$results/model.json" <<'PY'
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

model, revision, receipt = sys.argv[1:]
path = snapshot_download(repo_id=model, revision=revision)
Path(receipt).write_text(json.dumps({"model": model, "revision": revision, "path": path}, indent=2) + "\n")
print(path)
PY
)"
gpu_memory="${ES2_COLOCATED_GPU_MEMORY_UTILIZATION:-0.90}"
connector='{"kv_connector":"ColocatedBlendConnector","kv_connector_module_path":"es2_naive_blend.connector","kv_role":"kv_both"}'
worker_args=(--tensor-parallel-size 1 --dtype bfloat16 --max-model-len 4096
  --max-num-seqs 1 --max-num-batched-tokens 4096 --no-enable-prefix-caching
  --no-enable-chunked-prefill --no-async-scheduling --enforce-eager --attention-backend FLASH_ATTN
  --disable-hybrid-kv-cache-manager
  --worker-cls es2_naive_blend.worker.BlendWorker --gpu-memory-utilization "$gpu_memory"
  --kv-transfer-config "$connector")
printf '%s\n' "${worker_args[@]}" > "$results/worker-args.txt"
printf 'worker\tgpu\tapi_port\n' > "$results/topology.tsv"
worker_ports=() worker_urls=() worker_pids=()
for i in "${!gpus[@]}"; do
  actor="replica-$i"
  port=$((base + 2 + 4 * i))
  worker_ports+=("$port")
  worker_urls+=("http://127.0.0.1:$port")
  worker_ipc="$ipc_dir/$i"
  mkdir -p "$worker_ipc"
  launch_process "$actor" env CUDA_VISIBLE_DEVICES="${gpus[i]}" VLLM_HOST_IP=127.0.0.1 \
    VLLM_PORT="$((port + 1))" VLLM_RPC_BASE_PATH="$worker_ipc" \
    LMCACHE_CONFIG_FILE="$cache_config" LMCACHE_LOG_LEVEL=DEBUG PYTHONPATH="$launcher_dir" \
    "$venv/bin/vllm" serve "$model_path" --host 127.0.0.1 --port "$port" \
    --served-model-name "$model" "${worker_args[@]}"
  worker_pids+=("$last_pid")
  printf '%s\t%s\t%s\n' "$actor" "${gpus[i]}" "$port" >> "$results/topology.tsv"
done
for i in "${!worker_ports[@]}"; do
  wait_http "${worker_pids[i]}" "${worker_ports[i]}" "replica-$i"
done

router_args=(--host 127.0.0.1 --port "$base" --prometheus-host 127.0.0.1
  --prometheus-port "$((base + 1))" --policy round_robin --intra-node-data-parallel-size 1
  --disable-retries --worker-urls "${worker_urls[@]}")
launch_process router "$venv/bin/vllm-router" "${router_args[@]}"
"$python" -B - "$last_pid" "$base" "$results" "$worker_count" "${router_args[@]}" <<'PY'
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

pid, port, out, count, *args = sys.argv[1:]
count = int(count)
http = build_opener(ProxyHandler({}))
root = f"http://127.0.0.1:{port}"
expected_urls = set(args[args.index("--worker-urls") + 1 :])
deadline = time.monotonic() + 120

while time.monotonic() < deadline:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        raise SystemExit(f"vllm-router exited before readiness. See {out}/router.log")
    try:
        with http.open(f"{root}/readiness", timeout=2) as response:
            readiness = json.load(response)
        with http.open(f"{root}/workers", timeout=2) as response:
            workers = json.load(response)["workers"]
        healthy_urls = {
            entry["url"]
            for entry in workers
            if entry["is_healthy"] is True and entry["worker_type"] == "regular"
        }
        if (
            readiness["healthy_workers"] == readiness["total_workers"] == count
            and len(workers) == count
            and healthy_urls == expected_urls
        ):
            receipt = {
                "implementation": "vllm-router",
                "version": version("vllm-router"),
                "args": args,
                "readiness": readiness,
                "workers": workers,
            }
            (Path(out) / "router.json").write_text(json.dumps(receipt, indent=2) + "\n")
            break
    except (OSError, ValueError, KeyError):
        pass
    time.sleep(2)
else:
    raise SystemExit(f"vllm-router did not register all {count} regular replicas. See {out}/router.log")
PY

if [[ -n "$workload" ]]; then
  "$python" -B "$launcher_dir/scripts/colocated_blend_$workload.py" \
    "$launcher_dir/workloads/colocated_blend_$workload.json.gz" "$results" \
    --mode "$cache_mode" --router-port "$base" --worker-port "${worker_ports[0]}" \
    --cache-socket "$ipc_dir/lmcache_7000"
  case "$workload" in
    qa) workload_name=QA ;;
    mtrag) workload_name=MT-RAG ;;
  esac
  printf 'Colocated %s %s passed. Results %s\n' "$cache_mode" "$workload_name" "$report"
else
  "$python" -B "$launcher_dir/scripts/colocated_blend_replay.py" "$report/manifest.json" "$results" \
    --router-port "$base" --worker-ports "${worker_ports[@]}"
  printf 'Colocated Blend smoke passed. Results %s\n' "$report"
fi
