from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analyzer.tensors import validate_samples


class SampleTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.raw = Path(temporary.name).resolve()
        (self.raw / "samples").mkdir()
        self.coverage = {"writers": {"p": {"complete": True}, "d": {"complete": True}}}

    def sample(self, phase, src, req, span, payload):
        reference = f"samples/{phase}.bf16"
        (self.raw / reference).write_bytes(payload)
        return {
            "event": "sample", "comparison_id": "case1-layer0", "seq": 1,
            "phase": phase, "src": src, "req": req, "span": span, "slot": [src, 1, 2],
            "component": "K", "layer": 0, "rank": 0, "format": "BF16",
            "row_bytes": 2, "state": "present", "sample_ref": reference,
            "write_complete": True, "generation_verified": True,
        }

    def test_phase_comparisons_check_exact_rows_and_content_inputs(self):
        events = [
            {"event": "input", "src": "p", "req": "target", "tokens": [1, 2, 3, 4]},
            {"event": "input", "src": "d", "req": "seed", "tokens": [1, 3, 4]},
            {"event": "input", "src": "d", "req": "reuse", "tokens": [1, 2, 3, 4]},
            self.sample("p_target", "p", "target", [2, 4], b"abcd"),
            self.sample("d_before", "d", "seed", [1, 3], b"abXY"),
            self.sample("d_after", "d", "reuse", [2, 4], b"abcd"),
        ]
        [comparison] = validate_samples(self.raw, events, self.coverage)["comparisons"]
        self.assertEqual(comparison["before"]["byte_equal_target_offsets"], [2])
        self.assertTrue(comparison["before"]["token_rows_equal"])
        self.assertFalse(comparison["before"]["preceding_context_equal"])
        self.assertEqual(comparison["after"]["byte_equal_rows"], 2)
        self.assertTrue(comparison["after"]["preceding_context_equal"])
        self.assertEqual(len(comparison["samples"]["d_after"]["row_sha256"][0]), 64)
        (self.raw / "samples/d_after.bf16").write_bytes(b"abXd")
        [changed] = validate_samples(self.raw, events, self.coverage)["comparisons"]
        self.assertEqual(changed["after"]["byte_equal_target_offsets"], [2])

    def test_unknown_generation_and_external_sample_stay_unknown(self):
        events = [
            self.sample("p_target", "p", "target", [2, 4], b"abcd"),
            self.sample("d_before", "d", "seed", [1, 3], b"abcd"),
            self.sample("d_after", "d", "reuse", [2, 4], b"abcd"),
        ]
        events[1]["generation_verified"] = False
        outside = self.raw / "outside.bin"
        outside.write_bytes(b"abcd")
        events[2]["sample_ref"] = "outside.bin"
        [comparison] = validate_samples(self.raw, events, self.coverage)["comparisons"]
        self.assertEqual(comparison["before"]["state"], "unknown")
        self.assertEqual(comparison["after"]["state"], "unknown")


if __name__ == "__main__":
    unittest.main()
