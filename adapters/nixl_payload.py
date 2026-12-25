"""Persist complete aligned NIXL payload rows for the opt-in BF16 replay."""

import fcntl
import json
import os
import sys
import uuid
from pathlib import Path

from adapters import records

BLOCK_TOKENS = 16
LAYERS = tuple(range(36))
LAYER_NAMES = tuple(f"model.layers.{layer}.self_attn.attn" for layer in LAYERS)
HEADS, HEAD_DIM = 8, 128
ROW_BYTES = HEADS * HEAD_DIM * 2


def enabled():
    return os.environ.get("KVTRACE_NIXL_PAYLOAD") == "1"


def unsampled(identity, reason):
    return records.emit("tensor_payload", **identity, state="unsampled", reason=reason)


def _payload_directory():
    raw = Path(os.environ["KVTRACE_DIR"])
    if not raw.is_absolute() or raw.resolve() != raw:
        raise ValueError("NIXL payload capture requires an initialized absolute raw path")
    manifest = json.loads((raw / "manifest.json").read_text(encoding="utf-8"))
    budget = int(os.environ["KVTRACE_NIXL_PAYLOAD_MAX_BYTES"])
    if (
        manifest.get("case") != "mtrag" or manifest.get("nixl_payload_capture") is not True
        or manifest.get("nixl_payload_max_bytes") != budget or budget <= 0
        or manifest.get("decoders") != 3 or manifest.get("tensor_parallel_size") != 1
        or manifest.get("model") != "Qwen/Qwen3-4B-Instruct-2507"
        or manifest.get("model_revision") != "cdbee75f17c01a7cc42f958dc650907174af0554"
        or manifest.get("kv_format") != "BF16" or manifest.get("gpu_block_tokens") != BLOCK_TOKENS
    ):
        raise ValueError("NIXL payload capture requires the declared four-GPU BF16 replay and matching budget")
    directory = raw / "payloads"
    directory.mkdir(mode=0o700, exist_ok=True)
    return os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW), budget


def _reserve(directory, amount, limit):
    fd = os.open(".reserved-bytes", os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW, 0o600, dir_fd=directory)
    with os.fdopen(fd, "r+", encoding="ascii") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        reserved = int(stream.read() or 0)
        if reserved < 0 or amount <= 0 or reserved + amount > limit:
            return False
        stream.seek(0)
        stream.write(f"{reserved + amount}\n")
        stream.truncate()
        stream.flush()
        return True


def _write_layers(stream, caches, identities, counts):
    """Copy and write one layer at a time in layer/component/block/row order."""
    import torch

    if sys.byteorder != "little":
        raise ValueError("NIXL payload capture uses little-endian BF16")
    device = caches[0].device
    if any(
        cache.dtype != torch.bfloat16 or cache.device.type != "cuda" or cache.device != device
        or len(cache.shape) != 4 or tuple(cache.shape[1:]) != (HEADS, BLOCK_TOKENS, 2 * HEAD_DIM)
        or max(identities) >= cache.shape[0]
        for cache in caches
    ):
        raise ValueError("The registered FlashAttention layer caches are incompatible")
    indices = torch.tensor(identities, dtype=torch.long, device=device)
    torch.cuda.synchronize(device)
    valid = sum(counts)
    written = 0
    for cache in caches:
        # Preserve the logical head/dimension order and omit the final page's padding.
        packed = cache.index_select(0, indices).transpose(1, 2).reshape(-1, HEADS, 2 * HEAD_DIM)[:valid]
        for component in packed.split(HEAD_DIM, dim=-1):
            payload = (
                component.detach().to(device="cpu", non_blocking=False).contiguous()
                .view(torch.uint8).numpy().tobytes()
            )
            if len(payload) != valid * ROW_BYTES:
                raise ValueError("Unexpected byte count in a BF16 component")
            written += stream.write(payload)
    return written


@records.best_effort
def capture(identity, caches, verify_slots):
    """Capture fully accounted payload bytes under the per-run shared budget."""
    if not enabled():
        return
    slots, blocks, counts = (identity[key] for key in ("slots", "block_ids", "valid_rows_by_block"))
    if (
        len(caches) != len(LAYERS) or len(slots) != len(blocks) or len(blocks) != len(counts)
        or not blocks or len(set(blocks)) != len(blocks)
        or any(type(block) is not int or block <= 0 for block in blocks)
        or any(row != BLOCK_TOKENS for row in counts[:-1])
        or type(counts[-1]) is not int or not 0 < counts[-1] <= BLOCK_TOKENS
        or not verify_slots()
    ):
        unsampled(identity, "registered_payload_or_slot_generations_unverified")
        return

    expected = len(LAYERS) * 2 * sum(counts) * ROW_BYTES
    directory, budget = _payload_directory()
    name = f"{uuid.uuid4().hex}.bf16"
    written = False
    try:
        if not _reserve(directory, expected, budget):
            unsampled(identity, "capture_byte_budget_exhausted")
            return
        fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600, dir_fd=directory)
        try:
            with os.fdopen(fd, "wb") as stream:
                if _write_layers(stream, caches, blocks, counts) != expected:
                    raise ValueError("Incomplete NIXL payload sample")
            if not verify_slots():
                unsampled(identity, "slot_generation_changed_during_payload_copy")
                return
            written = records.emit(
                "tensor_payload", **identity, state="present", sample_ref=f"payloads/{name}",
                payload_bytes=expected, write_complete=True, generation_verified=True,
            )
        finally:
            if not written:
                os.unlink(name, dir_fd=directory)
    finally:
        os.close(directory)
