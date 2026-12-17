# Sourced by upstream_pd_smoke.sh. All listeners stay on the allocated node.

start_p2p() {
  local coordinator=$((base + 1)) l1_size_gib=$((8 / (1 + num_decoders)))
  local index role cache_port http_port
  local -a cache_pids=() status_args=()
  local -a server_args=(
    server --host 127.0.0.1 --transport grpc --http-host 127.0.0.1
    --chunk-size 256 --l1-size-gb "$l1_size_gib" --eviction-policy LRU --l1-align-bytes 65536
    --coordinator-url "http://127.0.0.1:$coordinator" --coordinator-advertise-ip 127.0.0.1
  )

  launch_process coordinator "$venv/bin/lmcache" coordinator --host 127.0.0.1 --port "$coordinator"
  wait_http "$last_pid" "$coordinator" instances coordinator

  for index in "${!worker_roles[@]}"; do
    role="${worker_roles[index]}"
    cache_port="${cache_ports[index]}"
    http_port=$((cache_port + 1))
    launch_process "lmcache-$role" "$venv/bin/lmcache" "${server_args[@]}" \
      --instance-id "$role" --port "$cache_port" --http-port "$http_port" \
      --p2p-advertise-url "127.0.0.1:$((cache_port + 2))" --p2p-rpc-port "$((cache_port + 3))"
    cache_pids[index]=$last_pid
    status_args+=("$role" "$http_port")
  done
  for index in "${!worker_roles[@]}"; do
    wait_http "${cache_pids[index]}" "$((cache_ports[index] + 1))" status "lmcache-${worker_roles[index]}"
  done

  "$python" - "$results" "$coordinator" "${status_args[@]}" <<'PY'
import json
import sys
import time
from pathlib import Path
from urllib.request import ProxyHandler, build_opener

results = Path(sys.argv[1])
coordinator_port = sys.argv[2]
http_ports = dict(zip(sys.argv[3::2], sys.argv[4::2], strict=True))
opener = build_opener(ProxyHandler({}))


def fetch(port, path):
    with opener.open(f"http://127.0.0.1:{port}/{path}", timeout=3) as response:
        return json.load(response)


deadline = time.monotonic() + 90
while True:
    ready = []
    for name, port in http_ports.items():
        try:
            status = fetch(port, "status")
        except (OSError, ValueError) as error:
            status = {"error": str(error)}
        (results / f"lmcache-{name}-status.json").write_text(json.dumps(status, indent=2) + "\n")
        expected_peers = http_ports.keys() - {name}
        peers = status.get("p2p_peers")
        ready.append(
            status.get("p2p_state") == "registered"
            and status.get("p2p_peer_count") == len(expected_peers)
            and isinstance(peers, list)
            and len(peers) == len(expected_peers)
            and all(isinstance(peer, str) for peer in peers)
            and set(peers) == expected_peers
        )
    if all(ready):
        instances = fetch(coordinator_port, "instances")
        (results / "coordinator-instances.json").write_text(json.dumps(instances, indent=2) + "\n")
        break
    if time.monotonic() >= deadline:
        sys.exit(f"LMCache peers did not register. See the status JSON and LMCache logs in {results}.")
    time.sleep(1)
PY
}
