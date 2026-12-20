#!/usr/bin/env bash
set -euo pipefail
set +m
umask 077

if [[ $# != 3 && ( $# != 5 || "$4" != --concurrent ) ]]; then
  printf 'Usage: %s MANIFEST JOB_DIR RESULTS_DIR [--concurrent 5|10|20]\n' "$0" >&2
  exit 2
fi
conversations="${5:-1}"
case "${4:-smoke}:$conversations" in
  smoke:1)
    phases=(cache-probe pd)
    max_context=2048
    scheduler_args=(--max-model-len "$max_context" --max-num-seqs 1 --max-num-batched-tokens 2048) ;;
  --concurrent:5|--concurrent:10|--concurrent:20)
    phases=(pd)
    max_context=4096
    scheduler_args=(--max-model-len "$max_context") ;;
  *) printf 'Unsupported concurrent conversation count: %s\n' "$conversations" >&2; exit 2 ;;
esac
: "${SLURM_JOB_ID:?Run inside the GPU allocation}"
num_decoders="${ES2_PD_DECODERS:-1}"
case "$num_decoders" in
  1) worker_roles=(prefill decode) ;;
  3) worker_roles=(prefill decode0 decode1 decode2) ;;
  *) printf 'ES2_PD_DECODERS must be 1 or 3\n' >&2; exit 2 ;;
esac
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
launcher_mode="$(cat "$launcher_dir/deployment")"
mode="${ES2_PD_DEPLOYMENT:-$launcher_mode}"
case "$mode" in
  mp|p2p) ;;
  nixl) phases=(pd) ;;
  *) printf 'ES2_PD_DEPLOYMENT must be nixl, mp, or p2p\n' >&2; exit 2 ;;
esac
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
export PATH="$HOME/.local/bin:$PATH"
command -v curl setsid nvidia-smi
df -h "$root"

project_commit="$(git -C "$source_dir" rev-parse HEAD)"
launcher_commit="$(git -C "$launcher_dir" rev-parse HEAD)"
venv="$root/venv"
python="$venv/bin/python"
if [[ ! -r "$root/runtime-ready" || "$(<"$root/runtime-ready")" != "$project_commit" ||
      ! -s "$root/build-receipt.json" || ! -s "$root/build.log" || ! -s "$root/packages.txt" ||
      ! -x "$python" || ! -x "$venv/bin/vllm" || ! -x "$venv/bin/vllm-router" ||
      ( "$mode" != nixl && ! -x "$venv/bin/lmcache" ) ]]; then
  printf 'Build the runtime for source commit %s in %s before running the smoke test.\n' \
    "$project_commit" "$root" >&2
  exit 1
fi
if [[ "$launcher_dir" != "$source_dir" ]]; then
  built_sources="$(git -C "$source_dir" rev-parse "$project_commit:third_party/checkouts")"
  launcher_sources="$(git -C "$launcher_dir" rev-parse "$launcher_commit:third_party/checkouts")"
  if [[ "$built_sources" != "$launcher_sources" || "$launcher_mode" != "$(cat "$source_dir/deployment")" ]]; then
    printf 'Use a launcher with the same deployment and upstream source trees as the built runtime.\n' >&2
    exit 1
  fi
fi

report="$(mktemp -d "$results_dir/results.XXXXXX")"
printf 'Results directory %s\n' "$report"
pids=()
ipc_dir=
stop_processes() {
  local i pid
  if [[ -z "${pids[0]:-}" ]]; then return 0; fi
  for ((i=${#pids[@]}-1; i>=0; i--)); do kill -TERM -- "-${pids[i]}" 2>/dev/null || true; done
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
if [[ "$conversations" != 1 || "$num_decoders" != 1 ]]; then
  cp -- "$launcher_dir/workloads/upstream_pd_clapnq_25.json.gz" "$report/cohort.json.gz"
fi
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv | tee "$report/gpus.csv"

unset PYTHONPATH PYTHONHOME VLLM_PRECOMPILED_WHEEL_LOCATION VLLM_DOCKER_BUILD_CONTEXT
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

if sys.argv[3] != "nixl":
    import lmcache.cuda_ops
    from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector

count = int(sys.argv[1])
if torch.version.cuda != "13.2" or torch.cuda.device_count() != count:
    raise SystemExit(f"Expected CUDA 13.2 and {count} visible GPUs")
receipt = json.loads(Path(sys.argv[2]).read_text())
if receipt["versions"].get("vllm-router") != version("vllm-router"):
    raise SystemExit("Installed vllm-router differs from the build receipt")
built = set(receipt["cuda_architectures"].split(";"))
visible = {".".join(map(str, torch.cuda.get_device_capability(i))) for i in range(count)}
if not visible <= built:
    raise SystemExit(f"Runtime build targets {sorted(built)}, but allocation needs {sorted(visible)}")
PY

base="${ES2_PD_PORT_BASE:-18780}"
phase_ports=$((3 + 7 * worker_count))
total_ports=$((phase_ports * ${#phases[@]}))
if ! [[ "$base" =~ ^[1-9][0-9]{0,4}$ ]] || (( base < 1024 || base + total_ports > 65536 )); then
  printf 'ES2_PD_PORT_BASE must be an integer from 1024 through %s\n' "$((65536 - total_ports))" >&2
  exit 1
fi
"$python" - "$base" "$total_ports" <<'PY'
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

model=Qwen/Qwen3-4B-Instruct-2507
revision=cdbee75f17c01a7cc42f958dc650907174af0554
export VLLM_KV_CACHE_LAYOUT=HND VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
export UCX_NET_DEVICES=all VLLM_LOG_STATS_INTERVAL=1
if (( num_decoders == 3 )); then
  # Four workers share one Slurm CPU allocation during engine startup.
  export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
  export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-1}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
  export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
fi

launch_process() {
  local actor="$1"
  shift
  setsid "$@" > "$results/$actor.log" 2>&1 9>&- &
  last_pid=$!
  pids+=("$last_pid")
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

start_router() {
  local port
  local -a router_args=(--host 127.0.0.1 --port "$proxy_port"
    --prometheus-host 127.0.0.1 --prometheus-port "$((base + phase_ports - 1))"
    --vllm-pd-disaggregation --kv-connector nixl --policy round_robin
    --intra-node-data-parallel-size 1 --disable-retries
    --prefill "http://127.0.0.1:${api_ports[0]}")
  for port in "${api_ports[@]:1}"; do
    router_args+=(--decode "http://127.0.0.1:$port")
  done
  launch_process router "$venv/bin/vllm-router" "${router_args[@]}"
  "$python" -B - "$last_pid" "$proxy_port" "$results" "$num_decoders" "${router_args[@]}" <<'PY'
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

pid, port, results, decoders, *args = sys.argv[1:]
endpoint = f"http://127.0.0.1:{port}/readiness"
expected = {"prefill": {"healthy": 1, "total": 1}, "decode": {"healthy": int(decoders), "total": int(decoders)}}
http = build_opener(ProxyHandler({}))
deadline = time.monotonic() + 900
# The router can report HTTP 200 before all configured decoders are available.
while time.monotonic() < deadline:
    try:
        os.kill(int(pid), 0)
    except ProcessLookupError:
        raise SystemExit(f"vllm-router exited before all workers were ready. See {results}/router.log")
    try:
        with http.open(endpoint, timeout=2) as response:
            readiness = json.load(response)
        if all(readiness.get(role) == counts for role, counts in expected.items()):
            receipt = {"implementation": "vllm-router", "version": version("vllm-router"),
                       "args": args, "readiness": readiness}
            (Path(results) / "router.json").write_text(json.dumps(receipt, indent=2) + "\n")
            break
    except (OSError, ValueError):
        pass
    time.sleep(2)
else:
    raise SystemExit(f"vllm-router timed out waiting for all workers. See {results}/router.log")
PY
}

start_shared_mp() {
  local port="${cache_ports[0]}" i
  for i in "${!cache_ports[@]}"; do cache_ports[i]="$port"; done
  launch_process lmcache "$venv/bin/lmcache" server \
    --host 127.0.0.1 --transport grpc --port "$port" --http-host 127.0.0.1 \
    --http-port "$((port + 1))" --l1-size-gb 8 --chunk-size 256 --eviction-policy LRU
  wait_http "$last_pid" "$((port + 1))" status lmcache
}

launch_engine() {
  local actor="$1" gpu="$2" port="$3" cache_port="$4" role="$5" side_port="$6" internal_port="$7"
  local cache_config connector nixl_config
  nixl_config="{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\"}"
  connector="$nixl_config"
  if [[ "$mode" != nixl ]]; then
    cache_config="{\"kv_connector\":\"LMCacheMPConnector\",\"kv_connector_module_path\":\"lmcache.integration.vllm.lmcache_mp_connector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.host\":\"grpc://127.0.0.1\",\"lmcache.mp.port\":$cache_port,\"lmcache.mp.use_vmm_api\":false,\"lmcache.mp.save_decode_cache\":false}}"
    connector="$cache_config"
    if [[ "$phase" == pd ]]; then
      connector="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"connectors\":[$nixl_config,$cache_config]}}"
    fi
  fi
  launch_process "$actor" env CUDA_VISIBLE_DEVICES="$gpu" VLLM_PORT="$internal_port" \
    VLLM_NIXL_SIDE_CHANNEL_PORT="$side_port" \
    "$venv/bin/vllm" serve "$model" --host 127.0.0.1 --port "$port" \
    --revision "$revision" --tokenizer-revision "$revision" \
    --tensor-parallel-size 1 "${scheduler_args[@]}" --gpu-memory-utilization "$gpu_memory" \
    --enforce-eager --enable-prefix-caching --kv-transfer-config "$connector"
}

if [[ "$mode" == p2p ]]; then
  source "$launcher_dir/scripts/upstream_pd_p2p.sh"
fi
peer_probe=()
if [[ "$mode" == p2p ]]; then peer_probe=(--require-p2p); fi
for phase in "${phases[@]}"; do
  results="$report/$phase"
  mkdir "$results"
  api_ports=() cache_ports=()
  for i in "${!worker_roles[@]}"; do
    api_ports[i]=$((base + 2 + 7 * i))
    cache_ports[i]=$((api_ports[i] + 3))
  done
  case "$mode" in
    p2p) start_p2p ;;
    mp) start_shared_mp ;;
    nixl) for i in "${!cache_ports[@]}"; do cache_ports[i]=-; done ;;
  esac
  proxy_port=$base
  engine_pids=() cache_metrics_ports=()
  printf 'worker\tgpu\tapi_port\tlmcache_port\tlmcache_http_port\n' > "$results/topology.tsv"
  for i in "${!worker_roles[@]}"; do
    actor="${worker_roles[i]}"
    kv_role=kv_consumer
    if (( i == 0 )); then kv_role=kv_producer; fi
    launch_engine "$actor" "${gpus[i]}" "${api_ports[i]}" "${cache_ports[i]}" \
      "$kv_role" "$((api_ports[i] + 1))" "$((api_ports[i] + 2))"
    engine_pids[i]=$last_pid
    if [[ "$mode" == nixl ]]; then
      cache_metrics_ports[i]=-
    else
      cache_metrics_ports[i]=$((cache_ports[i] + 1))
    fi
    printf '%s\t%s\t%s\t%s\t%s\n' "$actor" "${gpus[i]}" "${api_ports[i]}" \
      "${cache_ports[i]}" "${cache_metrics_ports[i]}" >> "$results/topology.tsv"
  done
  for i in "${!worker_roles[@]}"; do
    actor="${worker_roles[i]}"
    wait_http "${engine_pids[i]}" "${api_ports[i]}" health "$actor"
    if [[ "$mode" == p2p ]]; then
      curl --noproxy '*' --max-time 10 -fs "http://127.0.0.1:${cache_metrics_ports[i]}/status" \
        > "$results/cache-$actor-status.json"
    fi
  done
  if [[ "$mode" == mp ]]; then
    curl --noproxy '*' --max-time 10 -fs "http://127.0.0.1:${cache_metrics_ports[0]}/status" \
      > "$results/cache-lmcache-status.json"
  fi
  if [[ "$phase" == cache-probe ]]; then
    "$python" -B "$launcher_dir/scripts/upstream_pd_replay.py" "$manifest" "$results" \
      "${api_ports[0]}" "${api_ports[1]}" "$model" "$revision" \
      --seed-metrics-port "${cache_metrics_ports[0]}" --reuse-metrics-port "${cache_metrics_ports[1]}" \
      "${peer_probe[@]}"
  else
    start_router
    if [[ "$conversations" == 1 && "$num_decoders" == 1 ]]; then
      "$python" -B "$launcher_dir/scripts/upstream_pd_replay.py" "$manifest" "$results" \
        "$proxy_port" "${api_ports[1]}" "$model" "$revision"
    else
      deployment_args=(--deployment "$mode")
      case "$mode" in
        p2p) deployment_args+=(--prefill-cache-port "${cache_metrics_ports[0]}"
          --decode-cache-port "${cache_metrics_ports[@]:1}") ;;
        mp) deployment_args+=(--shared-cache-port "${cache_metrics_ports[0]}") ;;
      esac
      "$python" -B "$launcher_dir/scripts/upstream_pd_p2p_load.py" "$report/manifest.json" "$results" \
        "$proxy_port" "${api_ports[@]:1}" --prefill-port "${api_ports[0]}" \
        "${deployment_args[@]}" \
        --cohort "$report/cohort.json.gz" --conversations "$conversations" --max-context "$max_context" \
        --gpu-memory-utilization "$gpu_memory"
    fi
  fi
  stop_processes
  base=$((base + phase_ports))
done
if [[ "$conversations" == 1 ]]; then
  printf 'Upstream %s PD smoke passed. Results %s\n' "$mode" "$report"
else
  printf 'Upstream %s PD replay passed for %s concurrent conversations. Results %s\n' "$mode" "$conversations" "$report"
fi
