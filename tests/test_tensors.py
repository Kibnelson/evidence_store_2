import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from analyzer.analysis import analyze
from analyzer.mp_evidence import QWEN_REVISION
from analyzer.reader import load_run
from analyzer.tensors import check_synthetic_samples, validate_samples
from test_analyzer import Fixture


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


class SyntheticProbeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.base = Path(temp.name).resolve()
        self.raw = self.base / "raw"
        fixture = Fixture(self.raw)
        fixture.populate()
        self.fixture = fixture
        p, d = fixture.files["p", "events"], fixture.files["d", "events"]
        publish = next(row for row in p if row["event"] == "publish" and row["req"] == "p2")
        seed_done = next(row for row in d if row["event"] == "done" and row["req"] == "d1")
        submit = next(row for row in d if row["event"] == "submit" and row["req"] == "d2")
        ready = next(row for row in d if row["event"] == "ready" and row["req"] == "d2")
        plan = next(row for row in d if row["event"] == "nixl_receive_plan" and row["req"] == "d2")
        descriptor = next(row for row in fixture.files["d", "descriptors"] if row["op"] == "copy2")
        for row in (plan, submit):
            row["local_blocks"] = [[block + 64 for block in row["local_blocks"][0]]]
        descriptor["local_descriptor_ids"] = [descriptor_id + 64 for descriptor_id in descriptor["local_descriptor_ids"]]

        before_slot, after_slot, p_slot = ["d-pool", 80, 1], ["d-pool", 144, 1], ["p-pool", 16, 1]
        self.insert_before(publish, "assign", slot=p_slot)
        self.insert_before(seed_done, "assign", slot=before_slot)
        self.insert_before(submit, "scheduler_indexed_span", req="d1", group=0, span=[256, 272], slot=before_slot)
        self.insert_before(submit, "assign", slot=after_slot)

        self.paths = {}
        for component in ("K", "V"):
            for anchor, phase, req, span, stage, slot in (
                (publish, "p_target", "p2", [264, 272], "prefill_native_publication", p_slot),
                (submit, "d_before", "d1", [256, 264], "decoder_before_nixl_post", before_slot),
                (ready, "d_after", "d2", [264, 272], "decoder_after_native_receive", after_slot),
            ):
                reference = f"samples/{phase}-{component}.bf16"
                self.paths[phase, component] = self.raw / reference
                self.insert_before(
                    anchor, "sample", phase=phase, req=req, span=span, capture_stage=stage, slot=slot,
                    comparison_id="remote2", remote="remote2", operation=None if phase == "p_target" else "copy2",
                    component=component, sample_ref=reference, format="BF16", layer=0, rank=0,
                    row_bytes=2048, write_complete=True, generation_verified=True, state="present",
                )
        fixture.emit("mp", "native_event", native_type="mp.tokens", payload={})
        fixture.write()
        manifest = self.raw / "manifest.json"
        config = json.loads(manifest.read_bytes())
        config.update(tensor_sampling=True, model_revision=QWEN_REVISION, tensor_parallel_size=1, decoders=1)
        manifest.write_text(json.dumps(config))
        (self.raw / "samples").mkdir()
        for (phase, component), path in self.paths.items():
            payload = b"V" if component == "V" else b"K"
            if phase == "d_before":
                payload = b"X"
            path.write_bytes(payload * (8 * 2048))

    def insert_before(self, anchor, kind, **values):
        source, seq = anchor["src"], anchor["seq"]
        for (owner, _), rows in self.fixture.files.items():
            for row in rows:
                if owner == source and row["seq"] >= seq:
                    row["seq"] += 1
        self.fixture.count[source] += 1
        self.fixture.files[source, "events"].append({
            "event": kind, "src": source, "seq": seq, "ns": anchor["ns"], **values,
        })

    def validate(self, *, mutate=None):
        manifest, _, rows, coverage = load_run(self.raw)
        if mutate is not None:
            mutate(rows)
        metrics, timelines = analyze(rows, coverage, 16, manifest=manifest)
        samples = validate_samples(self.raw, rows, coverage)
        return check_synthetic_samples(manifest, samples, metrics, timelines)

    def test_cli_accepts_bounded_same_run_samples_even_if_prior_values_differ(self):
        command = [sys.executable, "-m", "analyzer", str(self.raw), "--output", str(self.base / "analysis"),
                   "--require", "kv-samples"]
        result = subprocess.run(command, capture_output=True, text=True, check=False)
        self.assertEqual(result.returncode, 0, result.stderr)
        report = json.loads((self.base / "analysis" / "tensor-validation.json").read_bytes())
        warm = report["warm_probe"]
        self.assertEqual(warm["state"], "verified")
        self.assertEqual(warm["operation"], "copy2")
        for component in ("K", "V"):
            self.assertEqual(warm["components"][component]["before"]["byte_equal_rows"], 0)
            self.assertEqual(warm["components"][component]["after"]["byte_equal_rows"], 8)

    def test_one_changed_row_fails_delivery_and_retains_component_and_offset(self):
        path = self.paths["d_after", "V"]
        payload = bytearray(path.read_bytes())
        payload[2048 * 3] = 0
        path.write_bytes(payload)
        result = self.validate()
        self.assertEqual(result["state"], "unverified")
        self.assertIn("The layer 0 V decoder result differs from the prefill target.", result["failures"])
        self.assertEqual(result["components"]["V"]["after"]["byte_equal_target_offsets"],
                         [264, 265, 266, 268, 269, 270, 271])
        self.assertEqual(result["components"]["V"]["after"]["byte_different_target_offsets"], [267])

    def test_unrelated_operation_or_recycled_prior_slot_cannot_establish_reuse(self):
        def change_operation(rows):
            sample = next(row for row in rows if row.get("phase") == "d_before")
            sample["operation"] = "copy1"

        def change_generation(rows):
            assignment = next(row for row in rows if row.get("event") == "assign" and row["slot"][1] == 80)
            assignment["slot"][2] = 2

        for mutate in (change_operation, change_generation):
            with self.subTest(change=mutate.__name__):
                result = self.validate(mutate=mutate)
                self.assertEqual(result["state"], "unverified")
                self.assertIn("The layer 0 K sample group lacks a present, generation-bound phase.", result["failures"])

    def test_decoder_sample_captured_after_scheduler_admission_cannot_verify_delivery(self):
        def capture_late(rows):
            ready = next(row for row in rows if row["event"] == "ready" and row["req"] == "d2")
            sample = next(row for row in rows if row.get("phase") == "d_after")
            sample["seq"] = ready["seq"] + 1

        result = self.validate(mutate=capture_late)
        self.assertEqual(result["state"], "unverified")
        self.assertIn("The layer 0 K sample group does not bracket the native handoff.", result["failures"])


if __name__ == "__main__":
    unittest.main()
