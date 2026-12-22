import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from es2_naive_blend.kv_transfer import InProcessDeviceOps


FORMATS = SimpleNamespace(
    EngineKVFormat=SimpleNamespace(NL_X_NB_BS_NH_CS=13),
    TransferDirection=SimpleNamespace(D2H=1, H2D=0),
)


class PackedNHDTransferTest(unittest.TestCase):
    def test_round_trip_preserves_head_planes_and_padding(self):
        # Distinct values per block, token, head and K/V element. Transpose
        # and padding exercise the strides of a page view, not just shape.
        raw = torch.arange(4 * 2 * 3 * 6, dtype=torch.bfloat16).reshape(4, 2, 3, 6)
        pages = raw.transpose(1, 2)[::2, :, :, :4]
        self.assertFalse(pages.is_contiguous())
        slots = torch.tensor([5, -1, 0, 3, -1])
        restore_slots = torch.tensor([1, -1, 4, 2, -1])
        native = Mock()
        ops = InProcessDeviceOps(native, FORMATS)

        for token_major in (False, True):
            with self.subTest(token_major=token_major):
                shape = (5, 2, 4) if token_major else (2, 5, 4)
                buffer = torch.full(shape, -1.0, dtype=pages.dtype)
                planes = buffer.transpose(0, 1) if token_major else buffer
                ops.single_layer_kv_transfer(
                    buffer, pages, slots, FORMATS.TransferDirection.D2H,
                    FORMATS.EngineKVFormat.NL_X_NB_BS_NH_CS, token_major=token_major,
                )
                expected = torch.full_like(planes, -1)
                expected_raw = raw.clone()
                expected_pages = expected_raw.transpose(1, 2)[::2, :, :, :4]
                restored_raw = raw.clone()
                restored = restored_raw.transpose(1, 2)[::2, :, :, :4]
                for token, (source, target) in enumerate(zip(slots.tolist(), restore_slots.tolist())):
                    if source < 0:
                        continue
                    row = pages[source // 3, source % 3]
                    expected[0, token] = row[:, :2].flatten()
                    expected[1, token] = row[:, 2:].flatten()
                    expected_pages[target // 3, target % 3] = row
                torch.testing.assert_close(planes, expected)

                ops.single_layer_kv_transfer(
                    buffer, restored, restore_slots, FORMATS.TransferDirection.H2D,
                    FORMATS.EngineKVFormat.NL_X_NB_BS_NH_CS, token_major=token_major,
                )
                torch.testing.assert_close(restored_raw, expected_raw)
        native.single_layer_kv_transfer.assert_not_called()

    def test_legacy_layout_uses_original_device_operator(self):
        native = Mock()
        ops = InProcessDeviceOps(native, FORMATS)
        ops.single_layer_kv_transfer("buffer", "pages", "slots", 1, 2)
        native.single_layer_kv_transfer.assert_called_once_with("buffer", "pages", "slots", 1, 2, False)


if __name__ == "__main__":
    unittest.main()
