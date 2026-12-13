# Sourced by upstream_pd_smoke.sh. All listeners stay on the allocated node.

start_p2p() {
  local p_http=$((base + 8)) d_http=$((base + 12)) coordinator=$((base + 15))
  local coordinator_pid p_cache_pid d_cache_pid
  local -a server_args=(
    server --host 127.0.0.1 --transport grpc --http-host 127.0.0.1
    --chunk-size 256 --l1-size-gb 4 --eviction-policy LRU --l1-align-bytes 65536
    --coordinator-url "http://127.0.0.1:$coordinator" --coordinator-advertise-ip 127.0.0.1
  )
  p_cache_port=$((base + 7))
  d_cache_port=$((base + 11))

  launch_process coordinator "$venv/bin/lmcache" coordinator --host 127.0.0.1 --port "$coordinator"
  coordinator_pid=$last_pid
  wait_http "$coordinator_pid" "$coordinator" instances coordinator

  launch_process lmcache-prefill "$venv/bin/lmcache" "${server_args[@]}" \
    --instance-id prefill --port "$p_cache_port" --http-port "$p_http" \
    --p2p-advertise-url "127.0.0.1:$((base + 9))" --p2p-rpc-port "$((base + 10))"
  p_cache_pid=$last_pid
  launch_process lmcache-decode "$venv/bin/lmcache" "${server_args[@]}" \
    --instance-id decode --port "$d_cache_port" --http-port "$d_http" \
    --p2p-advertise-url "127.0.0.1:$((base + 13))" --p2p-rpc-port "$((base + 14))"
  d_cache_pid=$last_pid
  wait_http "$p_cache_pid" "$p_http" status lmcache-prefill
  wait_http "$d_cache_pid" "$d_http" status lmcache-decode

  "$python" - "$results" "$p_http" "$d_http" "$coordinator" <<'PY'
import json
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

results = Path(sys.argv[1])
statuses = (("prefill", sys.argv[2], "decode"), ("decode", sys.argv[3], "prefill"))
opener = build_opener(ProxyHandler({}))


def fetch(port, path):
    with opener.open(f"http://127.0.0.1:{port}/{path}", timeout=3) as response:
        return json.load(response)


deadline = time.monotonic() + 90
while True:
    ready = []
    for name, port, expected_peer in statuses:
        try:
            status = fetch(port, "status")
        except (OSError, ValueError) as error:
            status = {"error": str(error)}
        (results / f"lmcache-{name}-status.json").write_text(json.dumps(status, indent=2) + "\n")
        ready.append(
            status.get("p2p_state") == "registered"
            and status.get("p2p_peer_count") == 1
            and status.get("p2p_peers") == [expected_peer]
        )
    if all(ready):
        instances = fetch(sys.argv[4], "instances")
        (results / "coordinator-instances.json").write_text(json.dumps(instances, indent=2) + "\n")
        break
    if time.monotonic() >= deadline:
        sys.exit(f"LMCache peers did not register. See the status JSON and LMCache logs in {results}.")
    time.sleep(1)
PY
}
