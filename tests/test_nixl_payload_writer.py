from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, Mock, patch
import json

from adapters import nixl_payload


class NixlPayloadWriterTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.raw = Path(temporary.name).resolve()
        self.expected = 36 * 2 * 18 * nixl_payload.ROW_BYTES
        (self.raw / "manifest.json").write_text(json.dumps({
            "case": "mtrag", "nixl_payload_capture": True, "nixl_payload_max_bytes": self.expected,
            "decoders": 3, "tensor_parallel_size": 1, "model": "Qwen/Qwen3-4B-Instruct-2507",
            "model_revision": "cdbee75f17c01a7cc42f958dc650907174af0554", "kv_format": "BF16",
            "gpu_block_tokens": 16,
        }))
        self.identity = {"block_ids": [5, 9], "valid_rows_by_block": [16, 2],
                         "slots": [["pool", 5, 1], ["pool", 9, 2]]}
        self.caches = [object()] * 36
        engine = patch.dict("os.environ", {
            "KVTRACE_DIR": str(self.raw), "KVTRACE_NIXL_PAYLOAD": "1",
            "KVTRACE_NIXL_PAYLOAD_MAX_BYTES": str(self.expected),
        })
        engine.start()
        self.addCleanup(engine.stop)

    def test_budget_admits_only_one_complete_payload_and_reports_rejection(self):
        def write(stream, caches, blocks, counts):
            self.assertEqual((caches, blocks, counts), (self.caches, [5, 9], [16, 2]))
            return stream.write(b"v" * self.expected)

        with (patch.object(nixl_payload, "_write_layers", side_effect=write) as writer,
              patch.object(nixl_payload.records, "emit", return_value=True) as events):
            nixl_payload.capture(self.identity, self.caches, lambda: True)
            nixl_payload.capture(self.identity, self.caches, lambda: True)
        writer.assert_called_once()
        present, rejected = events.call_args_list
        self.assertEqual(present.kwargs["payload_bytes"], self.expected)
        self.assertEqual(present.kwargs["state"], "present")
        self.assertEqual((self.raw / present.kwargs["sample_ref"]).stat().st_size, self.expected)
        self.assertEqual(rejected.kwargs["reason"], "capture_byte_budget_exhausted")

    def test_generation_change_discards_payload_file(self):
        checks = iter((True, False))
        with (patch.object(nixl_payload, "_write_layers", return_value=self.expected),
              patch.object(nixl_payload.records, "emit", return_value=True) as events):
            nixl_payload.capture(self.identity, self.caches, lambda: next(checks))
        self.assertEqual(events.call_args.kwargs["reason"], "slot_generation_changed_during_payload_copy")
        self.assertEqual(list((self.raw / "payloads").glob("*.bf16")), [])

    def test_layer_copy_writes_k_then_v_in_native_block_order_and_drops_padding(self):
        device = SimpleNamespace(type="cuda")
        bf16 = object()
        torch = SimpleNamespace(
            bfloat16=bf16, long=object(), uint8=object(),
            cuda=SimpleNamespace(synchronize=Mock()),
            tensor=lambda block_ids, **kwargs: block_ids,
        )
        caches = []
        for layer_number in (0, 1):
            packed = MagicMock()
            packed.transpose.return_value = packed
            packed.reshape.return_value = packed
            ordered_rows = [layer_number * 32 + block * 16 + row for block in (5, 3) for row in range(16)]

            def take_rows(span, rows=ordered_rows):
                tensors = [Mock(), Mock()]
                for delta, component in zip((0, 1), tensors):
                    component.detach.return_value = component
                    component.to.return_value = component
                    component.contiguous.return_value = component
                    component.view.return_value = component
                    component.numpy.return_value = component
                    component.tobytes.return_value = b"".join(
                        bytes([row + delta]) * nixl_payload.ROW_BYTES for row in rows[span]
                    )
                return SimpleNamespace(split=lambda head_dim, dim: tensors)

            packed.__getitem__.side_effect = take_rows
            cache = SimpleNamespace(dtype=bf16, device=device, shape=(8, 8, 16, 256),
                                    index_select=Mock(return_value=packed))
            caches.append(cache)
        target = BytesIO()
        with patch.dict("sys.modules", torch=torch):
            size = nixl_payload._write_layers(target, caches, [5, 3], [16, 2])
        expected = [layer * 32 + block * 16 + row + component for layer in (0, 1) for component in (0, 1)
                    for block, count in ((5, 16), (3, 2)) for row in range(count)]
        self.assertEqual(size, len(expected) * nixl_payload.ROW_BYTES)
        self.assertEqual(target.getvalue()[::nixl_payload.ROW_BYTES], bytes(expected))
        for cache in caches:
            cache.index_select.assert_called_once_with(0, [5, 3])
            cache.index_select.return_value.transpose.assert_called_once_with(1, 2)
        torch.cuda.synchronize.assert_called_once_with(device)
