from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from adapters import tensor_samples
from analyzer.tensors import validate_samples


class TensorSampleWriterTests(TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.raw = Path(temporary.name).resolve()
        (self.raw / "manifest.json").write_text("{}")
        self.environment = {
            "KVTRACE_DIR": str(self.raw),
            "KVTRACE_TENSOR_SAMPLES": "1",
        }
        self.capture = {
            "comparison_id": "synthetic-r2", "phase": "p_target", "req": "p2",
            "layer": 0, "rank": 0, "span": (264, 266), "slot": ("p-pool", 1, 7),
            "capture_stage": "native_kv_ready", "remote": "p2",
            "k_rows": object(), "v_rows": object(),
        }
        self.payloads = [b"K" * 4096, b"V" * 4096]

    def test_emitted_component_records_reference_separate_private_files(self):
        with (
            patch.dict("os.environ", self.environment),
            patch.object(tensor_samples, "_copy_rows", return_value=self.payloads) as copy,
            patch.object(tensor_samples, "emit", return_value=True) as emit,
        ):
            self.assertTrue(tensor_samples.capture_rows(**self.capture, verify_generation=lambda: 7))
        copy.assert_called_once_with(self.capture["k_rows"], self.capture["v_rows"], 2)
        events = [
            {"event": call.args[0], "src": "p", "seq": index, **call.kwargs}
            for index, call in enumerate(emit.call_args_list)
        ]
        self.assertEqual([event["component"] for event in events], ["K", "V"])
        for event, payload in zip(events, self.payloads, strict=True):
            path = self.raw / event["sample_ref"]
            self.assertEqual(path.read_bytes(), payload)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
        report = validate_samples(self.raw, events, {"writers": {"p": {"complete": True}}})
        for group in report["comparisons"]:
            self.assertEqual(group["samples"]["p_target"]["state"], "present")
            self.assertEqual(len(group["samples"]["p_target"]["row_sha256"]), 2)

    def test_a_generation_change_discards_copied_rows(self):
        observations = iter((7, 8))
        with (
            patch.dict("os.environ", self.environment),
            patch.object(tensor_samples, "_copy_rows", return_value=self.payloads),
            patch.object(tensor_samples, "emit", return_value=True) as emit,
        ):
            self.assertFalse(tensor_samples.capture_rows(**self.capture, verify_generation=lambda: next(observations)))
        self.assertFalse((self.raw / "samples").exists())
        self.assertEqual(emit.call_count, 2)
        for call in emit.call_args_list:
            self.assertEqual(call.kwargs["state"], "unsampled")
            self.assertEqual(call.kwargs["reason"], "slot_generation_changed_during_copy")

    def test_sample_directory_cannot_redirect_writes(self):
        outside = self.raw / "outside"
        outside.mkdir()
        (self.raw / "samples").symlink_to(outside, target_is_directory=True)
        with patch.dict("os.environ", self.environment):
            with self.assertRaises(OSError):
                tensor_samples._write_samples(self.payloads)
        self.assertEqual(list(outside.iterdir()), [])

    def test_opt_in_disabled_does_not_probe_or_copy_device_rows(self):
        with (
            patch.dict("os.environ", {"KVTRACE_TENSOR_SAMPLES": ""}),
            patch.object(tensor_samples, "_copy_rows") as copy,
            patch.object(tensor_samples, "emit") as emit,
        ):
            self.assertFalse(tensor_samples.capture_rows(**self.capture, verify_generation=self.fail))
        copy.assert_not_called()
        emit.assert_not_called()
