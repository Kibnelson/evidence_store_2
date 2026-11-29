"""Count GPU slots with verified prompt KV for each focused lifecycle request."""

from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import accumulate


def slot_identity(worker, block):
    return worker, block["pool_id"], block["block_id"], block["generation"]


class GpuResidency:
    """Index prompt copies from the first matching receipt in each request.

    A covered block needs evidence for all of its prompt tokens, including
    just the prompt portion of a final partial block. The report follows
    physical generations on P and the chosen decoder. A cached slot stays
    visible after release until eviction or reuse. A later lookup establishes
    a prefix match at its trace timestamp.
    """

    def __init__(self, trace, requests, block_size=16):
        self.block_size = block_size
        self.endings = {}
        for row in (*trace.select("vllm_gpu_block_evicted"),
                    *trace.select("vllm_gpu_block_released", ref_count=0, prefix_resident=False)):
            slot = slot_identity(row["worker"], row)
            self.endings[slot] = min(self.endings.get(slot, row["ts_ns"]), row["ts_ns"])
        self.allocations = defaultdict(list)
        for row in trace.select("vllm_gpu_block_allocated"):
            worker, pool, number, generation = slot_identity(row["worker"], row)
            self.allocations[worker, pool, number].append((generation, row["ts_ns"]))

        self.histories = {}
        for request in requests:
            p = self._history(trace, request, "p0", request["p_request_id"])
            d = self._history(trace, request, request["decode_worker"], request["d_request_id"])
            self.histories[request["request_key"]] = p, d

    def _history(self, trace, request, worker, request_id):
        limit = request["prompt_tokens"]
        covers = defaultdict(list)

        def cover(block, start, end, stamp):
            if block is not None and block["block_id"] > 0 and start < min(end, limit):
                slot = slot_identity(worker, block)
                covers[slot, start // self.block_size].append((stamp, start, min(end, limit)))

        def cover_prefix(groups, tokens, stamp):
            for group in groups:
                for logical, block in enumerate(group):
                    start = logical * self.block_size
                    if start >= tokens:
                        break
                    cover(block, start, min(start + self.block_size, tokens), stamp)

        for row in trace.select("vllm_prefix_lookup", worker=worker, request_id=request_id):
            cover_prefix(row["local_blocks"], row["local_tokens"], row["ts_ns"])
        for row in trace.select("vllm_external_kv_ready", worker=worker, request_id=request_id, success=True):
            cover_prefix(row["blocks"], row["computed_tokens"], row["ts_ns"])
        if worker == request["decode_worker"]:
            for transfer in request.get("transfers", ()):
                for block in transfer["blocks"]:
                    cover(block["d_block"], block["token_start"], block["token_end"], transfer["kv_ready_ns"])

        plans = {row["step"]: row["blocks"]
                 for row in trace.select("vllm_gpu_work_planned", worker=worker, request_id=request_id)}
        for write in trace.select("vllm_gpu_kv_written", worker=worker, request_id=request_id):
            start, end = write["token_start"], min(write["token_end"], limit)
            if start >= end:
                continue
            logical = start // self.block_size
            plan = plans.get(write["step"], ())
            group = write["group"]
            if group >= len(plan) or logical >= len(plan[group]):
                raise ValueError(f"Missing scheduler slot for GPU write {request_id} at token {start}")
            block = plan[group][logical]
            if (block is None or block["block_id"] != write["block_id"]
                    or (end - 1) // self.block_size != logical):
                raise ValueError(f"GPU write differs from the scheduler slot for {request_id} at token {start}")
            cover(block, start, end, write["ts_ns"])

        first_ready = {}
        for (slot, logical), spans in covers.items():
            block_start = logical * self.block_size
            size = min(block_start + self.block_size, limit) - block_start
            tokens = set()
            for stamp, start, end in sorted(spans):
                tokens.update(range(start, end))
                if len(tokens) == size:
                    first_ready[slot] = min(first_ready.get(slot, stamp), stamp)
                    break

        changes = Counter()
        for slot, ready in first_ready.items():
            end = self.endings.get(slot)
            for generation, stamp in self.allocations[slot[:3]]:
                if generation > slot[3] and (end is None or stamp < end):
                    end = stamp
            if end is None or ready < end:
                changes[ready] += 1
                if end is not None:
                    changes[end] -= 1
        stamps = sorted(changes)
        return stamps, list(accumulate(changes[stamp] for stamp in stamps))

    def at(self, request_key, stamp):
        p, d = self.histories[request_key]
        return self._count(p, stamp), self._count(d, stamp)

    @staticmethod
    def _count(history, stamp):
        stamps, counts = history
        index = bisect_right(stamps, stamp) - 1
        return counts[index] if index >= 0 else 0
