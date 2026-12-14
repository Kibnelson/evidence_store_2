#!/usr/bin/env bash
set -euo pipefail
set +m
umask 077

if [[ $# != 3 ]]; then
  printf 'Usage: %s MANIFEST JOB_DIR RESULTS_DIR\n' "$0" >&2
  exit 2
fi
: "${SLURM_JOB_ID:?Run inside the two-GPU Slurm allocation}"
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
IFS=, read -r p_gpu d_gpu extra_gpu <<< "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU assignment}"
if [[ -z "$p_gpu" || -z "$d_gpu" || -n "$extra_gpu" || "$p_gpu" == "$d_gpu" ]]; then
  printf 'Expected two distinct Slurm GPU devices\n' >&2
  exit 1
fi
source_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
mode="$(cat "$source_dir/deployment")"
case "$mode" in mp|p2p) ;; *) exit 2 ;; esac
manifest="$(realpath "$1")"
manifest_sha=7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f
printf '%s  %s\n' "$manifest_sha" "$manifest" | sha256sum -c -
common="$(dirname "$manifest")"
mkdir -p "$2" "$3"
root="$(cd "$2" && pwd -P)"
results_dir="$(cd "$3" && pwd -P)"
exec 9>"$root/.smoke.lock"
flock -n 9
export PATH="$HOME/.local/bin:$PATH"
command -v uv curl setsid nvidia-smi
df -h "$root"

vllm_pin=b24eda7127a9c5c317f699db3f580135eec7322b
lmcache_pin=bb3d7b6e935ae95811e72adf7741a97e816784b3
vllm_url=https://github.com/vllm-project/vllm.git
lmcache_url=https://github.com/LMCache/LMCache.git
git -C "$source_dir" diff --exit-code HEAD -- .gitmodules third_party/checkouts
test "$(git -C "$source_dir" config --file .gitmodules --get submodule.vllm.url)" = "$vllm_url"
test "$(git -C "$source_dir" config --file .gitmodules --get submodule.lmcache.url)" = "$lmcache_url"
for component in vllm lmcache; do
  rel="third_party/checkouts/$component"
  if [[ ! -e "$source_dir/$rel/.git" ]]; then
    git -C "$source_dir" submodule update --init --checkout -- "$rel"
  fi
done
verify_checkout() {
  local rel="third_party/checkouts/$1" pin="$2" tree="$3" url="$4" checkout
  checkout="$source_dir/$rel"
  if [[ "$(git -C "$source_dir" ls-files --stage -- "$rel")" != "160000 $pin 0"$'\t'"$rel" ||
        "$(git -C "$source_dir" rev-parse "HEAD:$rel")" != "$pin" ||
        "$(git -C "$source_dir" config --file .gitmodules --get "submodule.$1.url")" != "$url" ||
        "$(git -C "$checkout" rev-parse --show-toplevel)" != "$checkout" ||
        "$(git -C "$checkout" rev-parse HEAD)" != "$pin" ||
        "$(git -C "$checkout" rev-parse 'HEAD^{tree}')" != "$tree" ||
        -n "$(git -C "$checkout" status --porcelain=v1 --untracked-files=all --ignored=matching)" ]] ||
     git -C "$checkout" symbolic-ref -q HEAD >/dev/null; then
    printf 'Source verification failed in %s\n' "$checkout" >&2
    return 1
  fi
  printf '%s %s %s clean detached\n' "$rel" "$pin" "$tree"
}
verify_sources() {
  verify_checkout vllm "$vllm_pin" 02eb2d498f23077281956678e4123b5283ac751a \
    "$vllm_url" &&
  verify_checkout lmcache "$lmcache_pin" 9f21e82dd5254208b32c650a481c65be3b28ea07 \
    "$lmcache_url"
}
report="$(mktemp -d "$results_dir/results.XXXXXX")"
printf 'Results directory %s\n' "$report"
pids=()
ipc_dir=
stop_processes() {
  local i pid
  for ((i=${#pids[@]}-1; i>=0; i--)); do kill -TERM -- "-${pids[i]}" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  pids=()
}
cleanup() {
  local status=$?
  trap - EXIT
  stop_processes
  if [[ -n "$ipc_dir" ]]; then rm -rf -- "$ipc_dir"; fi
  if ! verify_sources > "$report/sources-after.txt"; then status=1; fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
verify_sources | tee "$report/sources-before.txt"
git -C "$source_dir" rev-parse HEAD > "$report/source-commit.txt"
cp -- "$manifest" "$report/manifest.json"
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv | tee "$report/gpus.csv"

unset PYTHONPATH PYTHONHOME VLLM_PRECOMPILED_WHEEL_LOCATION VLLM_DOCKER_BUILD_CONTEXT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR="$root/tmp"
export UV_CACHE_DIR="$common/uv-cache" UV_PYTHON_INSTALL_DIR="$common/uv-python"
export UV_PYTHON_CACHE_DIR="$common/uv-python-cache"
export HF_HOME="$common/huggingface" HF_HUB_CACHE="$common/huggingface/hub"
export XDG_CACHE_HOME="$root/cache"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
mkdir -p "$TMPDIR"
venv="$root/venv"
python="$venv/bin/python"
build_vllm="$root/build-vllm"
build_lmcache="$root/build-lmcache"
for component in vllm lmcache; do
  build="$root/build-$component"
  if [[ ! -d "$build/.git" ]]; then
    git clone --no-local "$source_dir/third_party/checkouts/$component" "$build"
  fi
  if git -C "$build" symbolic-ref -q HEAD >/dev/null; then
    git -C "$build" checkout --detach
  fi
done
verify_builds() {
  test "$(git -C "$build_vllm" rev-parse HEAD)" = "$vllm_pin" &&
    test "$(git -C "$build_lmcache" rev-parse HEAD)" = "$lmcache_pin" &&
    git -C "$build_vllm" diff --exit-code HEAD -- &&
    git -C "$build_lmcache" diff --exit-code HEAD --
}
verify_builds
if [[ ! -f "$root/runtime-ready" ]]; then
  (
    uv --no-config venv --python 3.12.14 "$venv"
    VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT="$vllm_pin" \
      VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 uv --no-config pip install \
      --python "$python" --torch-backend=cu132 --editable "$build_vllm"
    "$venv/bin/vllm" download-kernels
    uv --no-config pip install --python "$python" 'cuda-toolkit[nvcc,cccl]==13.2.1' \
      -r "$build_lmcache/requirements/build.txt"
    cuda_home="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')"
    "$cuda_home/bin/nvcc" --version
    if [[ ! -e "$cuda_home/lib/libcudart.so" ]]; then
      test -f "$cuda_home/lib/libcudart.so.13"
      ln -s libcudart.so.13 "$cuda_home/lib/libcudart.so"
    fi
    cc=gcc cxx=g++
    if command -v gcc-13 g++-13 >/dev/null; then cc=gcc-13 cxx=g++-13; fi
    cuda_arches="$("$python" - <<'PY'
import torch

if torch.cuda.device_count() != 2:
    raise SystemExit("Expected two visible GPUs for the LMCache build")
capabilities = {torch.cuda.get_device_capability(index) for index in range(2)}
print(";".join(f"{major}.{minor}" for major, minor in sorted(capabilities)))
PY
)"
    CUDA_HOME="$cuda_home" CUDA_INC_PATH="$cuda_home/include/cccl" PATH="$cuda_home/bin:$PATH" \
      CC="$cc" CXX="$cxx" TORCH_CUDA_ARCH_LIST="$cuda_arches" MAX_JOBS=4 \
      BUILD_WITH_CUDA=1 NO_GPU_EXT=0 LMCACHE_CUDA_MAJOR=13 \
      uv --no-config pip install --python "$python" --no-build-isolation --torch-backend=cu132 \
      "$build_lmcache" 'nixl==1.5.2' 'nixl-cu13==1.5.2'
    uv --no-config pip check --python "$python"
  ) 2>&1 | tee "$report/runtime.log"
  verify_builds
  touch "$root/runtime-ready"
fi
uv --no-config pip check --python "$python"
uv --no-config pip freeze --python "$python" > "$report/packages.txt"
CUDA_HOME="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')"
export CUDA_HOME CUDA_INC_PATH="$CUDA_HOME/include/cccl" PATH="$CUDA_HOME/bin:$PATH"
"$python" - <<'PY'
import torch

import lmcache.cuda_ops
from lmcache.integration.vllm.lmcache_mp_connector import LMCacheMPConnector

if torch.version.cuda != "13.2" or torch.cuda.device_count() != 2:
    raise SystemExit("Expected CUDA 13.2 and two visible GPUs")
PY

base="${ES2_PD_PORT_BASE:-18780}"
if ! [[ "$base" =~ ^[1-9][0-9]{0,4}$ ]] || (( base < 1024 || base > 65496 )); then
  printf 'ES2_PD_PORT_BASE must be an integer from 1024 through 65496\n' >&2
  exit 1
fi
"$python" - "$base" <<'PY'
import socket
import sys

for port in range(int(sys.argv[1]), int(sys.argv[1]) + 40):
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

start_shared_mp() {
  p_cache_port=$((base + 7))
  d_cache_port=$p_cache_port
  launch_process lmcache "$venv/bin/lmcache" server \
    --host 127.0.0.1 --transport grpc --port "$p_cache_port" --http-host 127.0.0.1 \
    --http-port "$((p_cache_port + 1))" --l1-size-gb 8 --chunk-size 256 --eviction-policy LRU
  wait_http "$last_pid" "$((p_cache_port + 1))" status lmcache
}

launch_engine() {
  local actor="$1" gpu="$2" port="$3" cache_port="$4" role="$5" side_port="$6" internal_port="$7"
  local cache_config connector
  cache_config="{\"kv_connector\":\"LMCacheMPConnector\",\"kv_connector_module_path\":\"lmcache.integration.vllm.lmcache_mp_connector\",\"kv_role\":\"kv_both\",\"kv_connector_extra_config\":{\"lmcache.mp.host\":\"grpc://127.0.0.1\",\"lmcache.mp.port\":$cache_port,\"lmcache.mp.use_vmm_api\":false,\"lmcache.mp.save_decode_cache\":false}}"
  connector="$cache_config"
  if [[ "$phase" == pd ]]; then
    connector="{\"kv_connector\":\"MultiConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\",\"kv_connector_extra_config\":{\"connectors\":[{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\"},$cache_config]}}"
  fi
  launch_process "$actor" env CUDA_VISIBLE_DEVICES="$gpu" VLLM_PORT="$internal_port" \
    VLLM_NIXL_SIDE_CHANNEL_PORT="$side_port" \
    "$venv/bin/vllm" serve "$model" --host 127.0.0.1 --port "$port" \
    --revision "$revision" --tokenizer-revision "$revision" \
    --tensor-parallel-size 1 --max-model-len 2048 --max-num-seqs 1 \
    --max-num-batched-tokens 2048 --gpu-memory-utilization "$gpu_memory" \
    --enforce-eager --enable-prefix-caching --kv-transfer-config "$connector"
}

if [[ "$mode" == p2p ]]; then
  source "$source_dir/scripts/upstream_pd_p2p.sh"
fi
peer_probe=()
if [[ "$mode" == p2p ]]; then peer_probe=(--require-p2p); fi
for phase in cache-probe pd; do
  results="$report/$phase"
  mkdir "$results"
  if [[ "$mode" == p2p ]]; then start_p2p; else start_shared_mp; fi
  p_port=$base d_port=$((base + 1)) proxy_port=$((base + 2))
  launch_engine prefill "$p_gpu" "$p_port" "$p_cache_port" kv_producer "$((base + 3))" "$((base + 5))"
  p_pid=$last_pid
  launch_engine decode "$d_gpu" "$d_port" "$d_cache_port" kv_consumer "$((base + 4))" "$((base + 6))"
  wait_http "$last_pid" "$d_port" health decode
  wait_http "$p_pid" "$p_port" health prefill
  curl --noproxy '*' --max-time 10 -fs "http://127.0.0.1:$((p_cache_port + 1))/status" \
    > "$results/cache-prefill-status.json"
  curl --noproxy '*' --max-time 10 -fs "http://127.0.0.1:$((d_cache_port + 1))/status" \
    > "$results/cache-decode-status.json"
  if [[ "$phase" == cache-probe ]]; then
    "$python" -B "$source_dir/scripts/upstream_pd_replay.py" "$manifest" "$results" \
      "$p_port" "$d_port" "$model" "$revision" \
      --seed-metrics-port "$((p_cache_port + 1))" --reuse-metrics-port "$((d_cache_port + 1))" \
      "${peer_probe[@]}"
  else
    proxy="$source_dir/third_party/checkouts/vllm/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py"
    launch_process proxy "$python" -B "$proxy" --host 127.0.0.1 --port "$proxy_port" \
      --prefiller-hosts 127.0.0.1 --prefiller-ports "$p_port" \
      --decoder-hosts 127.0.0.1 --decoder-ports "$d_port"
    wait_http "$last_pid" "$proxy_port" healthcheck proxy
    "$python" -B "$source_dir/scripts/upstream_pd_replay.py" "$manifest" "$results" \
      "$proxy_port" "$d_port" "$model" "$revision"
  fi
  stop_processes
  base=$((base + 20))
done
verify_builds
verify_sources | tee "$report/sources-after.txt"
printf 'Upstream %s cache and PD smoke passed. Results %s\n' "$mode" "$report"
