# Upstream PD smoke test with one MT-RAG conversation

Run one vLLM prefill worker (P) and one decode worker (D) on two GPUs on `gpu-grad-01`. Use the pinned upstream proxy and vLLM’s `NixlConnector` with its default UCX backend. Both upstream source checkouts are verified. LMCache stays unloaded for this native NIXL baseline. [Pinned NIXL guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/features/nixl_connector_usage.md) · [Pinned proxy](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/tests/v1/kv_connector/nixl_integration/toy_proxy_server.py)

Replay the five frozen Chat prompts from CLAPNQ conversation `1534a095279f2cb888fb0bea17bd70da`. In turn order they contain **702, 669, 723, 765, and 851 tokens**. The saved prompts already contain the prior reference answers. Each turn uses those exact token IDs with the same Qwen3-4B model revision as the archived run. [Published MT-RAG manifest](https://github.com/Kibnelson/evidence_store_2/blob/cdc7799812611f408781ec4c8570619dab301b9d/reports/lifecycle/mtrag-30750-nixl/manifest.json)

## 1. Stage the branch and workload

Run from the `evidence_store_2_upstream_pd` worktree on your workstation. This stages the committed source pins and the manifest through the cluster home directory. Use a `gh` login with access to the archived result. The Git bundle lets you run while the branch is local.

```bash
(
  set -euo pipefail
  umask 077
  stage="$(mktemp -d "${TMPDIR:-/tmp}/es2-upstream-pd.XXXXXX")"
  git bundle create "$stage/upstream-pd.bundle" evidence_store_2_upstream_pd
  gh api -H 'Accept: application/vnd.github.raw+json' \
    'repos/Kibnelson/evidence_store_2/contents/reports/lifecycle/mtrag-30750-nixl/manifest.json?ref=cdc7799812611f408781ec4c8570619dab301b9d' \
    > "$stage/manifest.json"
  (
    cd "$stage"
    printf '%s  manifest.json\n' 7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f |
      shasum -a 256 -c -
    shasum -a 256 upstream-pd.bundle manifest.json > SHA256SUMS
  )
  login="${ES2_SLURM_LOGIN:-nbore@teach-node-09.cs.mcgill.ca}"
  ssh "$login" 'umask 077; mkdir -p "$HOME/es2-upstream-pd-inputs"'
  scp "$stage/upstream-pd.bundle" "$stage/manifest.json" "$stage/SHA256SUMS" \
    "$login:es2-upstream-pd-inputs/"
)
```

## 2. Start a two-GPU allocation

On `teach-node-09`, start or attach to a persistent terminal. Inside it load Slurm and request the two GPUs. The build and model use node-local `/tmp`. The first run needs space for the CUDA environment, the downloaded model, and the package cache. Check the free space before starting the build.

```bash
tmux new-session -A -s es2-upstream-pd /bin/bash -il
```

```bash
module unload slurm 2>/dev/null || true
module load slurm &&
  srun -p all -A oana2026 -q research12h -N 1 -w gpu-grad-01 \
    --gpus=2 -c 16 --mem=96G -t 04:00:00 --pty /bin/bash -l
```

## 3. Verify sources, build, and run

Run the following block inside the GPU allocation. It requires `uv` and network access to fetch the upstream source pins, the matching CUDA 13.2 runtime and the pinned model. The job-specific runtime can be reused if you rerun the block. Each smoke attempt starts fresh workers and writes to a new results directory. Set `ES2_PD_PORT_BASE` if the default loopback ports are busy. [Pinned vLLM installation guide](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/docs/getting_started/installation/gpu.cuda.inc.md#install-specific-revisions)

```bash
(
  set -euo pipefail
  set +m
  umask 077
  : "${SLURM_JOB_ID:?Run inside the two-GPU Slurm allocation}"
  test "$(hostname -s)" = gpu-grad-01
  IFS=, read -r p_gpu d_gpu extra_gpu <<< "${CUDA_VISIBLE_DEVICES:?Missing Slurm GPU assignment}"
  test -n "$p_gpu" && test -n "$d_gpu" && test -z "$extra_gpu" && test "$p_gpu" != "$d_gpu" || {
    printf 'Expected two distinct Slurm GPU devices\n' >&2
    exit 1
  }
  export PATH="$HOME/.local/bin:$PATH"
  command -v uv
  nvidia-smi --query-gpu=uuid,name,driver_version --format=csv

  root="/tmp/$(id -un)/es2-upstream-pd-$SLURM_JOB_ID"
  inputs="$HOME/es2-upstream-pd-inputs"
  source_dir="$root/source"
  branch=evidence_store_2_upstream_pd
  mkdir -p "$root" "$root/tmp"
  df -h "$root"
  (cd "$inputs" && sha256sum -c SHA256SUMS)
  if [[ ! -d "$source_dir/.git" ]]; then
    git clone --single-branch --no-tags --branch "$branch" \
      "$inputs/upstream-pd.bundle" "$source_dir"
  fi
  read -r expected _ < <(git bundle list-heads "$inputs/upstream-pd.bundle" "refs/heads/$branch")
  if [[ "$(git -C "$source_dir" rev-parse HEAD)" != "$expected" ]]; then
    printf 'Local checkout differs from the staged bundle. Use a fresh job scratch directory.\n' >&2
    exit 1
  fi
  vllm_pin=b24eda7127a9c5c317f699db3f580135eec7322b
  lmcache_pin=042d47abdef0d460cf2cb0d5720e8a59280cda8a
  git -C "$source_dir" diff --exit-code HEAD -- .gitmodules
  for component in vllm lmcache; do
    rel="third_party/checkouts/$component"
    if [[ ! -e "$source_dir/$rel/.git" ]]; then
      git -C "$source_dir" submodule update --init --checkout -- "$rel"
    fi
  done
  verify_checkout() {
    local rel="$1" pin="$2" tree="$3" checkout="$source_dir/$1"
    if [[ "$(git -C "$source_dir" ls-files --stage -- "$rel")" != "160000 $pin 0"$'\t'"$rel" ||
          "$(git -C "$source_dir" rev-parse "HEAD:$rel")" != "$pin" ||
          "$(git -C "$checkout" rev-parse --show-toplevel)" != "$checkout" ||
          "$(git -C "$checkout" rev-parse HEAD)" != "$pin" ||
          "$(git -C "$checkout" rev-parse 'HEAD^{tree}')" != "$tree" ||
          -n "$(git -C "$checkout" status --porcelain=v1 --untracked-files=all --ignored=matching)" ]] ||
       git -C "$checkout" symbolic-ref -q HEAD >/dev/null; then
      printf 'Source verification failed for %s\n' "$checkout" >&2
      return 1
    fi
    printf '%s %s %s clean detached\n' "$rel" "$pin" "$tree"
  }
  verify_sources() {
    verify_checkout third_party/checkouts/vllm "$vllm_pin" 02eb2d498f23077281956678e4123b5283ac751a &&
      verify_checkout third_party/checkouts/lmcache "$lmcache_pin" a24b9ee5ff143fc3bf946407d0f2a4c4f96f36b3
  }

  results="$(mktemp -d "$root/results.XXXXXX")"
  printf 'Results directory %s\n' "$results"
  pids=()
  cleanup() {
    local status=$? pid
    trap - EXIT
    for pid in "${pids[@]}"; do kill -TERM -- "-$pid" 2>/dev/null || true; done
    for pid in "${pids[@]}"; do wait "$pid" 2>/dev/null || true; done
    if ! verify_sources > "$results/sources-after.txt"; then status=1; fi
    exit "$status"
  }
  trap cleanup EXIT
  trap 'exit 130' INT
  trap 'exit 143' TERM
  verify_sources | tee "$results/sources-before.txt"

  unset PYTHONPATH PYTHONHOME VLLM_PRECOMPILED_WHEEL_LOCATION VLLM_DOCKER_BUILD_CONTEXT
  export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 TMPDIR="$root/tmp"
  export UV_CACHE_DIR="$root/uv-cache" UV_PYTHON_INSTALL_DIR="$root/uv-python"
  export HF_HOME="$root/huggingface" HF_HUB_CACHE="$root/huggingface/hub"
  export XDG_CACHE_HOME="$root/cache"
  build="$root/build-vllm"
  venv="$root/venv"
  if [[ ! -d "$build/.git" ]]; then
    git clone --no-local "$source_dir/third_party/checkouts/vllm" "$build"
    git -C "$build" checkout --detach "$vllm_pin"
  fi
  check_build() {
    test "$(git -C "$build" rev-parse HEAD)" = "$vllm_pin"
    git -C "$build" diff --exit-code HEAD --
  }
  check_build
  if [[ ! -f "$root/runtime-ready" ]]; then
    (
      uv --no-config venv --python 3.12.14 "$venv"
      VLLM_USE_PRECOMPILED=1 VLLM_PRECOMPILED_WHEEL_COMMIT="$vllm_pin" \
        VLLM_PRECOMPILED_WHEEL_VARIANT=cu132 uv --no-config pip install \
        --python "$venv/bin/python" --torch-backend=cu132 --editable "$build"
      "$venv/bin/vllm" download-kernels
      uv --no-config pip install --python "$venv/bin/python" 'nixl==1.5.2' 'nixl-cu13==1.5.2'
      uv --no-config pip check --python "$venv/bin/python"
    ) 2>&1 | tee "$results/runtime.log"
    check_build
    touch "$root/runtime-ready"
  fi

  base="${ES2_PD_PORT_BASE:-18780}"
  [[ "$base" =~ ^[1-9][0-9]{0,4}$ ]] && (( base >= 1024 && base <= 65529 ))
  p_port=$base d_port=$((base + 1)) proxy_port=$((base + 2))
  "$venv/bin/python" - "$base" <<'PY'
import socket
import sys

for port in range(int(sys.argv[1]), int(sys.argv[1]) + 7):
    with socket.socket() as sock:
        try:
            sock.bind(("127.0.0.1", port))
        except OSError as error:
            sys.exit(f"Port {port}: {error}. Set ES2_PD_PORT_BASE to a free range.")
PY

  model=Qwen/Qwen3-4B-Instruct-2507
  revision=cdbee75f17c01a7cc42f958dc650907174af0554
  export VLLM_KV_CACHE_LAYOUT=HND VLLM_NIXL_SIDE_CHANNEL_HOST=127.0.0.1
  export UCX_NET_DEVICES=all VLLM_LOG_STATS_INTERVAL=1
  launch_engine() {
    local actor="$1" gpu="$2" port="$3" role="$4" side_port="$5" internal_port="$6"
    CUDA_VISIBLE_DEVICES="$gpu" VLLM_PORT="$internal_port" VLLM_NIXL_SIDE_CHANNEL_PORT="$side_port" \
      setsid "$venv/bin/vllm" serve "$model" --host 127.0.0.1 --port "$port" \
      --revision "$revision" --tokenizer-revision "$revision" \
      --tensor-parallel-size 1 --max-model-len 2048 --gpu-memory-utilization 0.65 \
      --enforce-eager --enable-prefix-caching \
      --kv-transfer-config "{\"kv_connector\":\"NixlConnector\",\"kv_role\":\"$role\",\"kv_load_failure_policy\":\"fail\"}" \
      > "$results/$actor.log" 2>&1 &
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
    --decoder-hosts 127.0.0.1 --decoder-ports "$d_port" > "$results/proxy.log" 2>&1 &
  pids+=("$!")
  wait_http "${pids[2]}" "$proxy_port" healthcheck proxy

  "$venv/bin/python" -B - "$inputs/manifest.json" "$results" "$proxy_port" "$d_port" \
    "$model" "$revision" <<'PY'
import hashlib
import json
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, Request, build_opener

from prometheus_client.parser import text_string_to_metric_families

manifest_path, results_path, proxy_port, decode_port, model, revision = sys.argv[1:]
results = Path(results_path)
raw = Path(manifest_path).read_bytes()
manifest_digest = hashlib.sha256(raw).hexdigest()
if manifest_digest != "7b1b9360bc5be717b50387e197c10db8d1255574aabea76380994dee7d24136f":
    sys.exit("Unexpected MT-RAG manifest SHA-256")
manifest = json.loads(raw)
conversation = "1534a095279f2cb888fb0bea17bd70da"
turns = manifest["layouts"]["chat"]
if (manifest["conversation_id"], manifest["model"], manifest["model_revision"]) != (
    conversation, model, revision
) or [(turn["turn"], len(turn["token_ids"])) for turn in turns] != list(
    enumerate([702, 669, 723, 765, 851], 1)
):
    sys.exit("Unexpected conversation, model revision, or turn lengths")

http = build_opener(ProxyHandler({}))
metric_names = {
    "vllm:nixl_bytes_transferred_sum": "bytes",
    "vllm:nixl_bytes_transferred_count": "transfers",
    "vllm:nixl_num_failed_transfers_total": "failures",
}


def decode_metrics(filename):
    with http.open(f"http://127.0.0.1:{decode_port}/metrics", timeout=10) as response:
        payload = response.read().decode("utf-8")
    (results / filename).write_text(payload)
    totals = {}
    for family in text_string_to_metric_families(payload):
        for sample in family.samples:
            if sample.name in metric_names:
                name = metric_names[sample.name]
                totals[name] = totals.get(name, 0) + int(sample.value)
    if set(totals) != set(metric_names.values()):
        sys.exit(f"Missing native NIXL metrics in {filename}")
    return totals


before = decode_metrics("decode-before.prom")
verified_turns = []
for turn in turns:
    number, ids = turn["turn"], turn["token_ids"]
    if hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest() != turn["prompt_sha256"]:
        sys.exit(f"Turn {number} prompt token hash mismatch")
    payload = dict(model=model, prompt=ids, add_special_tokens=False, return_token_ids=True,
                   stream=False, temperature=0, max_tokens=8, ignore_eos=True)
    request = Request(f"http://127.0.0.1:{proxy_port}/v1/completions",
                      json.dumps(payload).encode(), {"Content-Type": "application/json"})
    with http.open(request, timeout=180) as response:
        body = response.read()
    (results / f"turn-{number}.json").write_bytes(body)
    completion = json.loads(body)
    choice = completion["choices"][0]
    if choice["prompt_token_ids"] != ids or completion["usage"]["prompt_tokens"] != len(ids):
        sys.exit(f"Turn {number} returned different prompt tokens")
    if not choice["token_ids"]:
        sys.exit(f"Turn {number} returned no decode tokens")
    verified_turns.append({"turn": number, "prompt_tokens": len(ids),
                           "prompt_sha256": turn["prompt_sha256"]})
    print(f"Turn {number} verified: {len(ids)} prompt tokens", flush=True)
    if number == 1:
        deadline = time.monotonic() + 30
        while True:
            cold = decode_metrics("decode-after-turn-1.prom")
            if cold["failures"] != before["failures"]:
                sys.exit("NIXL reported a failed transfer on Turn 1")
            if cold["bytes"] > before["bytes"] and cold["transfers"] > before["transfers"]:
                break
            if time.monotonic() >= deadline:
                sys.exit("No positive decoder NIXL transfer delta on cold Turn 1")
            time.sleep(1)

time.sleep(2)
after = decode_metrics("decode-after.prom")
if after["failures"] != before["failures"]:
    sys.exit("NIXL reported a failed transfer during the replay")
report = {"conversation_id": conversation, "layout": "chat", "turns": verified_turns,
          "model": model, "model_revision": revision, "manifest_sha256": manifest_digest,
          "cold_turn_nixl_delta": {key: cold[key] - before[key] for key in before},
          "run_nixl_delta": {key: after[key] - before[key] for key in before}}
(results / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
PY

  check_build
  verify_sources | tee "$results/sources-after.txt"
  cat "$results/summary.json"
  printf 'Upstream PD smoke passed. Results %s\n' "$results"
)
```

## 4. Read the result

- All five turn responses should return the exact prompt token IDs and generated tokens. `summary.json` reports the per-turn prompt lengths and hashes.
- `cold_turn_nixl_delta` should show positive bytes and transfers with zero failures. This is measured on D before Turn 2 starts. Later turns may reuse KV on D’s GPU. `run_nixl_delta` covers all five turns. [Pinned metric definitions](https://github.com/vllm-project/vllm/blob/b24eda7127a9c5c317f699db3f580135eec7322b/vllm/distributed/kv_transfer/kv_connector/v1/nixl/stats.py#L216-L258)
- `sources-before.txt` and `sources-after.txt` should show both detached, clean upstream commits and trees. The logs, raw decoder metrics snapshots, and five responses are in the printed results directory. Copy that directory to durable storage before releasing the allocation if you want to keep the evidence.
