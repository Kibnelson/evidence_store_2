#!/usr/bin/env bash
set -euo pipefail
set +m
umask 077

if [[ $# != 3 && ( $# != 5 || ( "$4" != --conversations && "$4" != --concurrent ) ) ]]; then
  printf 'Usage: %s MANIFEST JOB_DIR RESULTS_DIR [--conversations 5|10|15|20 | --concurrent 5|10|15|20|25]\n' "$0" >&2
  exit 2
fi
mode="${4:---conversations}"
conversations="${5:-1}"
case "$mode:$conversations" in
  --conversations:1) max_context=2048 ;;
  --conversations:5|--conversations:10|--conversations:15|--conversations:20) max_context=4096 ;;
  --concurrent:5|--concurrent:10|--concurrent:15|--concurrent:20|--concurrent:25) max_context=4096 ;;
  *) printf 'Unsupported conversation count for %s: %s\n' "$mode" "$conversations" >&2; exit 2 ;;
esac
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
test -n "$p_gpu" && test -n "$d_gpu" && test -z "$extra_gpu" && test "$p_gpu" != "$d_gpu" || {
  printf 'Expected two distinct Slurm GPU devices\n' >&2
  exit 1
}
export PATH="$HOME/.local/bin:$PATH"
command -v curl setsid nvidia-smi
launcher_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
manifest="$(realpath -e "$1")"
manifest_sha=7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f
printf '%s  %s\n' "$manifest_sha" "$manifest" | sha256sum -c -
common="$(dirname "$manifest")"
root="$(cd "$2" && pwd -P)"
source_dir="$root/source"
mkdir -p "$3"
results_dir="$(cd "$3" && pwd -P)"
mkdir -p "$root/tmp"
exec 9>"$root/.smoke.lock"
flock -n 9
df -h "$root"

project_commit="$(git -C "$source_dir" rev-parse HEAD)"
launcher_commit="$(git -C "$launcher_dir" rev-parse HEAD)"
venv="$root/venv"
python="$venv/bin/python"
if [[ ! -r "$root/runtime-ready" || "$(<"$root/runtime-ready")" != "$project_commit" ||
      ! -s "$root/build-receipt.json" || ! -s "$root/build.log" || ! -s "$root/packages.txt" ||
      ! -x "$python" || ! -x "$venv/bin/vllm" ]]; then
  printf 'Build the runtime for source commit %s in %s before running the smoke test.\n' \
    "$project_commit" "$root" >&2
  exit 1
fi
if [[ "$launcher_dir" != "$source_dir" ]]; then
  built_sources="$(git -C "$source_dir" rev-parse "$project_commit:third_party/checkouts")"
  launcher_sources="$(git -C "$launcher_dir" rev-parse "$launcher_commit:third_party/checkouts")"
  if [[ "$built_sources" != "$launcher_sources" ]]; then
    printf 'The launcher and built runtime use different upstream source trees.\n' >&2
    exit 1
  fi
fi

results="$(mktemp -d "$results_dir/results.XXXXXX")"
printf 'Results directory %s\n' "$results"
pids=()
ipc_dir=
cleanup() {
  local status=$? pid
  trap - EXIT
  for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
  for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
  if [[ -n "$ipc_dir" ]]; then rm -rf -- "$ipc_dir"; fi
  exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
printf '%s\n' "$project_commit" > "$results/source-commit.txt"
printf '%s\n' "$launcher_commit" > "$results/launcher-commit.txt"
cp -- "$root/build-receipt.json" "$root/build.log" "$root/packages.txt" "$results/"
cp -- "$source_dir/third_party/upstream/sources.tsv" "$results/upstream-pins.tsv"
cp -- "$manifest" "$results/manifest.json"
replay_args=(--conversations "$conversations" --max-context "$max_context")
client=upstream_pd_nixl_replay.py
cohort=upstream_pd_clapnq_20.json.gz
scheduler_args=(--max-model-len "$max_context")
if [[ "$mode" == --concurrent ]]; then
  client=upstream_pd_nixl_load.py
  cohort=upstream_pd_clapnq_25.json.gz
else
  scheduler_args+=(--max-num-seqs 1 --max-num-batched-tokens "$max_context")
fi
if [[ "$conversations" != 1 ]]; then
  cp -- "$launcher_dir/workloads/$cohort" "$results/cohort.json.gz"
  replay_args+=(--cohort "$results/cohort.json.gz")
fi
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv | tee "$results/gpus.csv"

unset PYTHONPATH PYTHONHOME VLLM_PRECOMPILED_WHEEL_LOCATION VLLM_DOCKER_BUILD_CONTEXT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR="$root/tmp"
export HF_HOME="$common/huggingface" HF_HUB_CACHE="$common/huggingface/hub"
export XDG_CACHE_HOME="$root/cache"
CUDA_HOME="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')"
export CUDA_HOME CUDA_INC_PATH="$CUDA_HOME/include/cccl" PATH="$venv/bin:$CUDA_HOME/bin:$PATH"
# FlashInfer searches lib64 by default, while the CUDA wheels install in lib.
export FLASHINFER_EXTRA_LDFLAGS="${FLASHINFER_EXTRA_LDFLAGS:+$FLASHINFER_EXTRA_LDFLAGS }-L$CUDA_HOME/lib"

base="${ES2_PD_PORT_BASE:-18780}"
if ! [[ "$base" =~ ^[1-9][0-9]{0,4}$ ]] || (( base < 1024 || base > 65529 )); then
  printf 'ES2_PD_PORT_BASE must be an integer from 1024 through 65529\n' >&2
  exit 1
fi
p_port=$base d_port=$((base + 1)) proxy_port=$((base + 2))
if [[ "$mode" == --concurrent ]]; then
  replay_args+=(--prefill-port "$p_port")
fi
"$venv/bin/python" - "$base" <<'PY'
import socket
import sys

for port in range(int(sys.argv[1]), int(sys.argv[1]) + 7):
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
launch_engine() {
  local actor="$1" gpu="$2" port="$3" role="$4" side_port="$5" internal_port="$6"
  CUDA_VISIBLE_DEVICES="$gpu" VLLM_PORT="$internal_port" VLLM_NIXL_SIDE_CHANNEL_PORT="$side_port" \
    setsid "$venv/bin/vllm" serve "$model" --host 127.0.0.1 --port "$port" \
    --revision "$revision" --tokenizer-revision "$revision" \
    --tensor-parallel-size 1 "${scheduler_args[@]}" --gpu-memory-utilization "$gpu_memory" \
    --enforce-eager --enable-prefix-caching \
    --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\"}" \
    > "$results/$actor.log" 2>&1 9>&- &
  pids+=("$!")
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
launch_engine prefill "$p_gpu" "$p_port" kv_producer "$((base + 3))" "$((base + 5))"
launch_engine decode "$d_gpu" "$d_port" kv_consumer "$((base + 4))" "$((base + 6))"
wait_http "${pids[0]}" "$p_port" health prefill
wait_http "${pids[1]}" "$d_port" health decode
proxy="$source_dir/third_party/checkouts/vllm/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py"
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
setsid "$venv/bin/python" -B "$proxy" --host 127.0.0.1 --port "$proxy_port" \
  --prefiller-hosts 127.0.0.1 --prefiller-ports "$p_port" \
  --decoder-hosts 127.0.0.1 --decoder-ports "$d_port" > "$results/proxy.log" 2>&1 9>&- &
pids+=("$!")
wait_http "${pids[2]}" "$proxy_port" healthcheck proxy

"$python" -B "$launcher_dir/scripts/$client" \
  "$results/manifest.json" "$results" "$proxy_port" "$d_port" "${replay_args[@]}"

if [[ "$mode" == --concurrent ]]; then
  printf 'Upstream PD replay passed for %s concurrent conversations. Results %s\n' "$conversations" "$results"
elif [[ "$conversations" == 1 ]]; then
  cat "$results/summary.json"
  printf 'Upstream PD smoke passed. Results %s\n' "$results"
else
  printf 'Upstream PD replay passed for %s conversations. Results %s\n' "$conversations" "$results"
fi
