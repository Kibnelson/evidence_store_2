"""Reconcile native MP gather and staging samples without summing copy stages."""

from collections import defaultdict
from math import isfinite

from .analysis import reference
from .reader import is_count

PHASE_NAME = {0: "kernel", 1: "staging"}
DIRECTION_NAME = {0: "host_to_device", 1: "device_to_host"}
STORAGE_ACTIVITY = frozenset({
    "l1.write.reserved", "l1.allocation.failed", "l1.eviction.loop_tick",
    "l2.store.submitted", "l2.store.completed", "l2.prefetch.lookup.submitted", "l2.prefetch.load.submitted",
    "l2.prefetch.load.completed", "l2.load_task.submitted", "l2.load_task.completed", "l2.prefetch.failed",
    "l2.keys.evicted", "sm.capacity.changed", "sm.write.reserved", "sm.write.finished",
})


def _phase_sample(sample):
    if not isinstance(sample, list) or len(sample) != 8:
        return None
    phase, direction, device, elapsed, nbytes, transfer, start, end = sample
    if (
        not is_count(phase) or phase not in PHASE_NAME
        or not is_count(direction) or direction not in DIRECTION_NAME
        or not is_count(device) or not is_count(nbytes) or nbytes == 0
        or not isinstance(transfer, str) or not transfer
        or not all(type(value) in (int, float) and isfinite(value) for value in (elapsed, start, end))
        or elapsed <= 0 or start > end
    ):
        return None
    return {
        "transfer_key": transfer, "phase": PHASE_NAME[phase], "direction": DIRECTION_NAME[direction],
        "device_index": device, "elapsed_ms": elapsed, "section_bytes": nbytes,
        "native_start_s": start, "native_end_s": end,
    }


def mp_memory_activity(rows):
    transfers, phases, closed = defaultdict(list), defaultdict(list), defaultdict(list)
    storage = []
    for row in rows:
        event, payload = row.get("native_type"), row.get("payload")
        if not isinstance(payload, dict):
            continue
        source = row["src"]
        if event in STORAGE_ACTIVITY:
            storage.append({"type": event, "evidence": reference(row), "sid": row.get("sid"), "payload": payload})
        if event in ("mp.store.start", "mp.retrieve.start", "mp.store.end", "mp.retrieve.end"):
            key = payload.get("transfer_key")
            if isinstance(key, str) and key:
                transfers[source, key].append(row)
        if event == "mp.transfer.phase_samples":
            samples = payload.get("samples")
            for data in samples if isinstance(samples, list) else ():
                sample = _phase_sample(data)
                if sample:
                    phases[source, sample["transfer_key"]].append({**sample, "evidence": reference(row)})
            ended = payload.get("ended_transfer_key")
            if isinstance(ended, str) and ended:
                closed[source, ended].append(reference(row))

    copies = []
    for source, key in sorted(transfers.keys() | phases.keys() | closed.keys()):
        identity = (source, key)
        events = transfers[identity]
        starts = [row for row in events if row["native_type"].endswith(".start")]
        endings = [row for row in events if row["native_type"].endswith(".end")]
        start = starts[0] if len(starts) == 1 else None
        end = endings[0] if len(endings) == 1 else None
        opened_and_closed = (
            start is not None and end is not None
            and start["native_type"][:-6] == end["native_type"][:-4]
            and start.get("sid") == end.get("sid") and start["seq"] < end["seq"]
            and all(start["payload"].get(field) == end["payload"].get(field)
                    for field in ("engine_id", "device", "model_name"))
        )
        batch_endings, sections = closed[identity], phases[identity]
        timed = (
            opened_and_closed and len(batch_endings) == 1 and batch_endings[0]["seq"] > end["seq"]
            and all(section["evidence"]["seq"] <= batch_endings[0]["seq"] for section in sections)
        )
        copies.append({
            "src": source, "transfer_key": key, "sid": end.get("sid") if end else start.get("sid") if start else None,
            "start": reference(start) if start else None, "end": reference(end) if end else None,
            "native_end": end["payload"] if end else None, "native_lifecycle_matched": opened_and_closed,
            "phase_batch_endings": batch_endings, "phase_samples": sections,
            "phase_batch_closed": timed, "section_bytes_are_additive": False,
        })
    return {"mp_copy_phases": copies, "storage_controller_events": storage}
