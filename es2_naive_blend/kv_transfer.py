"""Copy one layer between packed NHD vLLM pages and LMCache's K/V planes."""

import torch


def transfer_packed_nhd(buffer, pages, slots, *, to_paged, token_major=False):
    _, block_size, num_heads, content_size = pages.shape
    head_size = content_size // 2
    planes = buffer.transpose(0, 1) if token_major else buffer
    if (
        content_size % 2
        or planes.shape != (2, slots.numel(), num_heads * head_size)
        or planes.dtype != pages.dtype
        or planes.device != pages.device
        or slots.device != pages.device
    ):
        raise ValueError("Packed NHD KV pages and layerwise transfer buffer disagree")

    # Negative slots are padding and must leave both caches unchanged.
    valid = torch.where(slots >= 0)[0]
    mapped = slots[valid]
    page_ids = mapped // block_size
    page_offsets = mapped % block_size
    if to_paged:
        keys, values = planes[:, valid].reshape(2, valid.numel(), num_heads, head_size)
        pages[page_ids, page_offsets] = torch.cat((keys, values), dim=-1)
    else:
        keys, values = pages[page_ids, page_offsets].split(head_size, dim=-1)
        planes[0, valid] = keys.flatten(1)
        planes[1, valid] = values.flatten(1)


class InProcessDeviceOps:
    """Intercept only the packed NHD case of InProcess's layerwise copy."""

    def __init__(self, native_ops, native_formats):
        self.native_ops = native_ops
        self.packed_nhd = native_formats.EngineKVFormat.NL_X_NB_BS_NH_CS
        self.directions = native_formats.TransferDirection

    def __getattr__(self, name):
        return getattr(self.native_ops, name)

    def single_layer_kv_transfer(
        self, buffer, pages, slots, direction, engine_kv_format, token_major=False
    ):
        if engine_kv_format != self.packed_nhd:
            return self.native_ops.single_layer_kv_transfer(
                buffer, pages, slots, direction, engine_kv_format, token_major
            )
        if direction not in (self.directions.D2H, self.directions.H2D):
            raise ValueError(f"Unexpected layerwise transfer direction {direction}")
        transfer_packed_nhd(
            buffer, pages, slots,
            to_paged=direction == self.directions.H2D,
            token_major=token_major,
        )
