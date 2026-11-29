"""Trace-backed LMCache residency for the routing experiment's whole prompt objects."""

from bisect import bisect_right
from collections import defaultdict


class StorageResidency:
    """Count observed full chunks on the selected P and D cache servers.

    Successful store and retrieve receipts link a physical object ID to an exact
    frozen token prefix. This identity can identify an earlier copy of the same
    prefix in the trace. The CPU state comes from L1 residency and eviction
    receipts. Disk state starts at the completed write and persists through the
    measured window, which uses a fresh disk tier without L2 eviction. A disk
    read gives a server and object ID. It does not identify the triggering
    request. Chunks without a unique prefix association are outside the count.
    """

    def __init__(self, trace, fixture, requests, topology):
        if topology not in {"shared", "shared_engine", "per_engine"}:
            raise ValueError(f"Unexpected LMCache topology: {topology}")
        self.shared = topology in {"shared", "shared_engine"}
        chunk, block = fixture["chunk_size"], fixture["block_size"]
        if chunk <= 0 or block <= 0 or chunk % block:
            raise ValueError("LMCache chunk size must be a multiple of the GPU block size")
        self._chunk_size = chunk
        self._blocks_per_chunk = chunk // block

        prefixes = {}
        for case in fixture["conversations"]:
            for turn in case["layouts"]["chat"]:
                tokens = turn["token_ids"]
                prefixes[turn["request_key"]] = [
                    tuple(tokens[:end]) for end in range(chunk, len(tokens) + 1, chunk)
                ]

        request_ids = {}
        servers_by_request = {}
        for request in requests:
            key = request["request_key"]
            p_server = self.server("p0")
            d_server = self.server(request["decode_worker"])
            request_ids[request["p_request_id"]] = (key, p_server)
            request_ids[request["d_request_id"]] = (key, d_server)
            servers_by_request[key] = tuple(dict.fromkeys((p_server, d_server)))

        by_object = defaultdict(set)
        self._stores = defaultdict(list)
        for operation in ("store", "retrieve"):
            for row in trace.select(f"lmcache_{operation}_completed", success=True):
                if row["request_id"] not in request_ids:
                    continue
                key, server = request_ids[row["request_id"]]
                if row["worker"] != server:
                    raise ValueError(f"Unexpected LMCache server for {row['request_id']}")
                for obj in row["objects"]:
                    start, end = obj["token_start"], obj["token_end"]
                    index, remainder = divmod(start, chunk)
                    if 0 <= index < len(prefixes[key]) and remainder == 0 and end == start + chunk:
                        identity = server, obj["object_id"]
                        by_object[identity].add(prefixes[key][index])
                        if operation == "store":
                            self._stores[identity].append((row["ts_ns"], key))

        by_prefix = defaultdict(set)
        self._ends = {}
        for (server, object_id), candidates in by_object.items():
            if len(candidates) == 1:
                prefix, = candidates
                by_prefix[server, prefix].add(object_id)
                self._ends[server, object_id] = len(prefix)
        self._objects = {
            key: {server: set().union(*(by_prefix[server, prefix] for prefix in prefixes[key]))
                  for server in servers}
            for key, servers in servers_by_request.items()
        }

        self._events = defaultdict(list)
        self._disk = {}
        l1 = defaultdict(list)
        for event in ("lmcache_l1_resident", "lmcache_l1_evicted",
                      "lmcache_disk_write_completed", "lmcache_disk_read_completed"):
            for row in trace.select(event):
                identity = row["worker"], row["object_id"]
                if identity not in by_object or len(by_object[identity]) != 1:
                    continue
                stamp = row["ts_ns"]
                self._events[identity].append(row)
                if event == "lmcache_disk_write_completed":
                    self._disk[identity] = min(stamp, self._disk.get(identity, stamp))
                elif event.startswith("lmcache_l1_"):
                    tag = row.get("l1_tag", "_default")
                    l1[identity, tag].append((stamp, event == "lmcache_l1_resident"))
        self._cpu = defaultdict(list)
        for (identity, _), history in l1.items():
            history.sort(key=lambda event: event[0])
            stamps, states = zip(*history)
            self._cpu[identity].append((stamps, states))

    def server(self, worker):
        return "lmcache" if self.shared else f"lmcache-{worker}"

    def at(self, request_key, stamp):
        """Return CPU and disk block equivalents as of the host trace timestamp."""
        result = {}
        for server, objects in self._objects[request_key].items():
            cpu, disk = 0, 0
            for object_id in objects:
                identity = server, object_id
                for stamps, states in self._cpu.get(identity, ()):
                    index = bisect_right(stamps, stamp) - 1
                    cpu += index >= 0 and states[index]
                written = self._disk.get(identity)
                disk += written is not None and written <= stamp
            result[server] = cpu * self._blocks_per_chunk, disk * self._blocks_per_chunk
        return result

    def events(self, request_key):
        """Return timestamp-ordered residency and disk rows for matching objects."""
        rows = []
        for server, objects in self._objects[request_key].items():
            for object_id in objects:
                identity = server, object_id
                end = self._ends[identity]
                rows.extend({**row, "token_start": end - self._chunk_size,
                             "token_end": end} for row in self._events.get(identity, ()))
        return sorted(rows, key=lambda row: row["ts_ns"])

    def unambiguous_store(self, request_key, event):
        identity = event["worker"], event["object_id"]
        return {key for stamp, key in self._stores[identity] if stamp <= event["ts_ns"]} == {request_key}
