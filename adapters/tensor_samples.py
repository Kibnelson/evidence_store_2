"""Write bounded BF16 K/V row samples in an opt-in synthetic validation."""

import os
import sys
import uuid
from pathlib import Path

from .records import best_effort, emit

BLOCK_TOKENS = 16
ROW_SHAPE = (8, 128)
ROW_BYTES = 8 * 128 * 2
PHASES = {"p_target", "d_before", "d_after"}


def enabled():
    return os.environ.get("KVTRACE_TENSOR_SAMPLES") == "1"


def _identity(comparison_id, phase, req, layer, rank, span, capture_stage, remote, operation):
    if (
        phase not in PHASES
        or any(not isinstance(value, str) or not value for value in (comparison_id, req, capture_stage))
        or type(layer) is not int or not 0 <= layer < 36
        or type(rank) is not int or rank != 0
        or not isinstance(span, (tuple, list)) or len(span) != 2
        or any(type(value) is not int for value in span)
        or not 0 <= span[0] < span[1]
        or span[0] // BLOCK_TOKENS != (span[1] - 1) // BLOCK_TOKENS
    ):
        raise ValueError("The tensor sample must identify a valid span in one Qwen BF16 block")
    return {
        "comparison_id": comparison_id, "phase": phase, "req": req, "layer": layer,
        "rank": rank, "span": list(span), "capture_stage": capture_stage,
        "remote": remote, "operation": operation,
    }


def _unsampled(identity, reason):
    for component in ("K", "V"):
        emit("sample", **identity, component=component, state="unsampled", reason=reason)


@best_effort
def record_unsampled(*, comparison_id, phase, req, layer, rank, span, capture_stage, reason,
                     remote=None, operation=None):
    if enabled():
        _unsampled(
            _identity(comparison_id, phase, req, layer, rank, span, capture_stage, remote, operation),
            reason,
        )


def _copy_rows(k_rows, v_rows, count):
    import torch

    if sys.byteorder != "little":
        raise ValueError("KV sample validation uses little-endian BF16")
    if any(
        tuple(tensor.shape) != (count, *ROW_SHAPE) or tensor.dtype != torch.bfloat16
        or tensor.device.type != "cuda"
        for tensor in (k_rows, v_rows)
    ) or k_rows.device != v_rows.device:
        raise ValueError("Expected matching CUDA BF16 row views")

    # This bounded diagnostic copy is intentionally outside timed workloads.
    torch.cuda.synchronize(k_rows.device)
    payloads = [
        tensor.detach().to(device="cpu", non_blocking=False).contiguous()
        .view(torch.uint8).numpy().tobytes()
        for tensor in (k_rows, v_rows)
    ]
    if any(len(payload) != count * ROW_BYTES for payload in payloads):
        raise ValueError("Unexpected length for contiguous K/V rows")
    return payloads


def _write_samples(payloads):
    raw = Path(os.environ["KVTRACE_DIR"])
    if not raw.is_absolute() or raw.resolve() != raw or not (raw / "manifest.json").is_file():
        raise ValueError("KV sample path must belong to an initialized raw capture")

    directory = raw / "samples"
    directory.mkdir(mode=0o700, exist_ok=True)
    directory_fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    names = []
    try:
        for payload in payloads:
            name = f"{uuid.uuid4().hex}.bf16"
            fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW, 0o600,
                         dir_fd=directory_fd)
            names.append(name)
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
    except OSError:
        for name in names:
            os.unlink(name, dir_fd=directory_fd)
        raise
    finally:
        os.close(directory_fd)
    return [f"samples/{name}" for name in names]


@best_effort
def capture_rows(*, comparison_id, phase, req, layer, rank, span, slot, k_rows, v_rows,
                 verify_generation, capture_stage, remote=None, operation=None):
    """Save already selected live rows after the caller verifies their write boundary."""
    if not enabled():
        return False

    identity = _identity(comparison_id, phase, req, layer, rank, span, capture_stage, remote, operation)
    if (
        not isinstance(slot, (tuple, list)) or len(slot) != 3
        or not isinstance(slot[0], str) or not slot[0]
        or any(type(value) is not int or value <= 0 for value in slot[1:])
    ):
        _unsampled(identity, "slot_generation_unavailable")
        return False

    generation = verify_generation()
    if type(generation) is not int or generation != slot[2]:
        _unsampled(identity, "slot_generation_unverified_before_copy")
        return False

    payloads = _copy_rows(k_rows, v_rows, span[1] - span[0])
    generation = verify_generation()
    if type(generation) is not int or generation != slot[2]:
        _unsampled(identity, "slot_generation_changed_during_copy")
        return False

    references = _write_samples(payloads)
    saved = True
    for component, reference in zip(("K", "V"), references, strict=True):
        accepted = emit(
            "sample", **identity, component=component, state="present", slot=list(slot),
            format="BF16", row_bytes=ROW_BYTES, sample_ref=reference,
            write_complete=True, generation_verified=True,
        )
        saved = saved and accepted
    return saved
