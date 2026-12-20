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
: "${SLURM_JOB_ID:?Run inside the GPU allocation}"
num_decoders="${ES2_PD_DECODERS:-1}"
case "$num_decoders" in
  1) worker_roles=(prefill decode) ;;
  3) worker_roles=(prefill decode0 decode1 decode2) ;;
  *) printf 'ES2_PD_DECODERS must be 1 or 3\n' >&2; exit 2 ;;
esac
worker_count="${#worker_roles[@]}"
if [[ "$num_decoders" == 3 && "$mode" == --conversations && "$conversations" != 1 ]]; then
  printf 'Use the smoke test or --concurrent with three decoders.\n' >&2
  exit 2
fi
host="$(hostname -s)"
case "$host" in
  gpu-grad-01|gpu-teach-01) ;;
  *) printf 'Run on gpu-grad-01 or gpu-teach-01. Found %s.\n' "$host" >&2; exit 1 ;;
esac
if [[ "$num_decoders" == 3 && "$host" != gpu-grad-01 ]]; then
  printf 'Run the four-GPU replay on gpu-grad-01. Found %s.\n' "$host" >&2
  exit 1
fi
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
      ! -x "$python" || ! -x "$venv/bin/vllm" || ! -x "$venv/bin/vllm-router" ]]; then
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

report="$(mktemp -d "$results_dir/results.XXXXXX")"
printf 'Results directory %s\n' "$report"
results="$report"
if [[ "$num_decoders" == 3 ]]; then
  results="$report/pd"
  mkdir "$results"
fi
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
printf '%s\n' "$project_commit" > "$report/source-commit.txt"
printf '%s\n' "$launcher_commit" > "$report/launcher-commit.txt"
cp -- "$root/build-receipt.json" "$root/build.log" "$root/packages.txt" "$report/"
cp -- "$source_dir/third_party/upstream/sources.tsv" "$report/upstream-pins.tsv"
cp -- "$manifest" "$report/manifest.json"
replay_args=(--conversations "$conversations" --max-context "$max_context")
client=upstream_pd_nixl_replay.py
cohort=upstream_pd_clapnq_20.json.gz
scheduler_args=(--max-model-len "$max_context")
if [[ "$mode" == --concurrent || "$num_decoders" == 3 ]]; then
  client=upstream_pd_nixl_load.py
  cohort=upstream_pd_clapnq_25.json.gz
fi
if [[ "$mode" != --concurrent ]]; then
  scheduler_args+=(--max-num-seqs 1 --max-num-batched-tokens "$max_context")
fi
if [[ "$conversations" != 1 || "$num_decoders" == 3 ]]; then
  cp -- "$launcher_dir/workloads/$cohort" "$report/cohort.json.gz"
  replay_args+=(--cohort "$report/cohort.json.gz")
fi
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total,compute_cap --format=csv | tee "$report/gpus.csv"

unset PYTHONPATH PYTHONHOME VLLM_PRECOMPILED_WHEEL_LOCATION VLLM_DOCKER_BUILD_CONTEXT
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR="$root/tmp"
export HF_HOME="$common/huggingface" HF_HUB_CACHE="$common/huggingface/hub"
export XDG_CACHE_HOME="$root/cache"
CUDA_HOME="$("$python" -c 'import sysconfig; print(sysconfig.get_path("purelib") + "/nvidia/cu13")')"
export CUDA_HOME CUDA_INC_PATH="$CUDA_HOME/include/cccl" PATH="$venv/bin:$CUDA_HOME/bin:$PATH"
# FlashInfer searches lib64 by default, while the CUDA wheels install in lib.
export FLASHINFER_EXTRA_LDFLAGS="${FLASHINFER_EXTRA_LDFLAGS:+$FLASHINFER_EXTRA_LDFLAGS }-L$CUDA_HOME/lib"
"$python" - "$worker_count" "$root/build-receipt.json" <<'PY'
import json
import sys
from importlib.metadata import version
from pathlib import Path

receipt = json.loads(Path(sys.argv[2]).read_text())
if receipt["versions"].get("vllm-router") != version("vllm-router"):
    raise SystemExit("Installed vllm-router differs from the build receipt")

count = int(sys.argv[1])
if count == 2:
    sys.exit(0)

import torch

if torch.version.cuda != "13.2" or torch.cuda.device_count() != count:
    raise SystemExit(f"Expected PyTorch CUDA 13.2 and {count} visible GPUs")
if receipt["deployment"] != "nixl":
    raise SystemExit("Use a runtime built by the NIXL branch")
built = set(receipt["cuda_architectures"].split(";"))
visible = {".".join(map(str, torch.cuda.get_device_capability(i))) for i in range(count)}
if not visible <= built:
    raise SystemExit(f"Runtime build targets {sorted(built)}, but allocation needs {sorted(visible)}")
PY

base="${ES2_PD_PORT_BASE:-18780}"
port_count=$((2 + 3 * worker_count))
if ! [[ "$base" =~ ^[1-9][0-9]{0,4}$ ]] || (( base < 1024 || base + port_count > 65536 )); then
  printf 'ES2_PD_PORT_BASE must be an integer from 1024 through %s\n' "$((65536 - port_count))" >&2
  exit 1
fi
proxy_port=$((base + worker_count))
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
if [[ "$mode" == --concurrent || "$num_decoders" == 3 ]]; then
  replay_args+=(--prefill-port "$base" --gpu-memory-utilization "$gpu_memory")
fi

model=Qwen/Qwen3-4B-Instruct-2507
revision=cdbee75f17c01a7cc42f958dc650907174af0554
export VLLM_KV_CACHE_LAYOUT=HND VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
export UCX_NET_DEVICES=all VLLM_LOG_STATS_INTERVAL=1
if [[ "$num_decoders" == 3 ]]; then
  # Four workers share one Slurm CPU allocation during engine startup.
  export TOKENIZERS_PARALLELISM="${TOKENIZERS_PARALLELISM:-false}"
  export RAYON_NUM_THREADS="${RAYON_NUM_THREADS:-1}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
  export VLLM_NO_USAGE_STATS="${VLLM_NO_USAGE_STATS:-1}"
fi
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
api_ports=()
for i in "${!worker_roles[@]}"; do
  role=kv_consumer
  if (( i == 0 )); then role=kv_producer; fi
  api_ports[i]=$((base + i))
  launch_engine "${worker_roles[i]}" "${gpus[i]}" "${api_ports[i]}" "$role" \
    "$((proxy_port + 1 + i))" "$((proxy_port + 1 + worker_count + i))"
done
for i in "${!worker_roles[@]}"; do
  wait_http "${pids[i]}" "${api_ports[i]}" health "${worker_roles[i]}"
done
export NO_PROXY="127.0.0.1,localhost${NO_PROXY:+,$NO_PROXY}"
router_args=(--host 127.0.0.1 --port "$proxy_port"
  --prometheus-host 127.0.0.1 --prometheus-port "$((base + port_count - 1))"
  --vllm-pd-disaggregation --kv-connector nixl --policy round_robin
  --intra-node-data-parallel-size 1 --disable-retries
  --prefill "http://127.0.0.1:${api_ports[0]}")
for port in "${api_ports[@]:1}"; do
  router_args+=(--decode "http://127.0.0.1:$port")
done
setsid "$venv/bin/vllm-router" "${router_args[@]}" > "$results/router.log" 2>&1 9>&- &
pids+=("$!")
"$python" -B - "${pids[worker_count]}" "$proxy_port" "$results" "$num_decoders" "${router_args[@]}" <<'PY'
import json
import os
import sys
import time
from importlib.metadata import version
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

pid, port, results, decoders, *args = sys.argv[1:]
endpoint = f"http://127.0.0.1:{port}/readiness"
expected = {"prefill": {"healthy": 1, "total": 1},
            "decode": {"healthy": int(decoders), "total": int(decoders)}}
http = build_opener(ProxyHandler({}))
deadline = time.monotonic() + 900
# The router can return HTTP 200 before every decoder is available.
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

"$python" -B "$launcher_dir/scripts/$client" \
  "$report/manifest.json" "$results" "$proxy_port" "${api_ports[@]:1}" "${replay_args[@]}"

if [[ "$mode" == --concurrent ]]; then
  printf 'Upstream PD replay passed for %s concurrent conversations. Results %s\n' "$conversations" "$report"
elif [[ "$conversations" == 1 ]]; then
  cat "$results/summary.json"
  printf 'Upstream PD smoke passed. Results %s\n' "$report"
else
  printf 'Upstream PD replay passed for %s conversations. Results %s\n' "$conversations" "$results"
fi
