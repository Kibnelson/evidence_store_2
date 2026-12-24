import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from analyzer.analysis import acceptance_errors, analyze
from analyzer.reader import load_run


R1 = [*range(1000, 1256), *range(2000, 2256), *range(3000, 3256)]
R2 = [*range(1000, 1256), *range(4000, 4008), *range(2000, 2256), *range(5000, 5248)]


class Fixture:
    def __init__(self, raw):
        self.raw = raw
        self.files = {}
        self.roles = {"p": "prefill", "d": "decode0", "mp": "lmcache-prefill"}
        self.count = {}

    def emit(self, src, event, stream="events", **values):
        seq = self.count.get(src, 0) + 1
        self.count[src] = seq
        self.files.setdefault((src, stream), []).append({
            "src": src, "seq": seq, "ns": sum(self.count.values()), "event": event, **values,
        })

    def populate(self):
        for turn, tokens in enumerate((R1, R2), 1):
            prefill, decode, remote = f"p{turn}", f"d{turn}", f"remote{turn}"
            blocks = list(range(48))
            fetched = blocks if turn == 1 else blocks[16:]
            self.emit("p", "input", "requests", req=prefill, tokens=tokens)
            self.emit("p", "publish", req=prefill, remote=remote, physical_blocks=[blocks])
            self.emit("d", "input", "requests", req=decode, tokens=tokens)
            self.emit("d", "submit", req=decode, op=f"copy{turn}", path="NIXL", remote=remote,
                      remote_blocks=[fetched], descriptor_count=len(fetched))
            self.emit("d", "descriptor", "descriptors", op=f"copy{turn}",
                      local_descriptor_ids=fetched, remote_descriptor_ids=fetched)
            self.emit("d", "done", req=decode, op=f"copy{turn}", ok=True,
                      bytes=1024 * len(fetched), basis="telemetry")

    def write(self, case="synthetic"):
        self.raw.mkdir()
        (self.raw / "health").mkdir()
        (self.raw / "manifest.json").write_text(json.dumps({"schema": "1.0", "run": "test", "case": case}))
        for (src, stream), rows in self.files.items():
            parent = self.raw / "streams" / src
            parent.mkdir(parents=True, exist_ok=True)
            (parent / f"{stream}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        for src, seq in self.count.items():
            (self.raw / "health" / f"{src}.json").write_text(json.dumps({
                "src": src, "role": self.roles[src], "worker": src, "pid": 1, "seq": seq,
                "closed": True, "dropped": 0, "write_errors": 0,
            }))


class AnalyzerTests(unittest.TestCase):
    def setUp(self):
        run = TemporaryDirectory()
        self.addCleanup(run.cleanup)
        self.path = Path(run.name)
        self.fixture = Fixture(self.path / "raw")
        self.fixture.populate()

    def results(self, case="synthetic"):
        self.fixture.write(case)
        manifest, _, rows, coverage = load_run(self.fixture.raw)
        metrics, timelines = analyze(rows, coverage, 16)
        return manifest, coverage, metrics, timelines

    def test_complete_partial_handoff(self):
        manifest, coverage, metrics, timelines = self.results()
        match = metrics["content"]["recurrence"][1]
        self.assertEqual((match["longest_earlier_prefix"], match["shifted_suffix_tokens"]), (256, 256))
        self.assertEqual(match["spans"], [
            {"source_req": "p1", "source_span": [256, 512], "target_span": [264, 520], "shifted": True},
        ])
        self.assertEqual(metrics["paired_input_count"], 2)
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 81920)
        self.assertFalse(metrics["nixl"]["transfers"][0]["partial_native_blocks"])
        self.assertTrue(metrics["nixl"]["transfers"][1]["partial_native_blocks"])
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]), [])

    def test_missing_completion_does_not_remove_other_evidence(self):
        self.fixture.files["d", "events"].pop()
        manifest, coverage, metrics, timelines = self.results()
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["writers"]["d"]["missing_sequences"], 1)
        self.assertEqual(metrics["nixl"]["observed_completions"], 1)
        self.assertEqual(metrics["nixl"]["unknown_completions"], 1)
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
        self.assertTrue(metrics["nixl"]["transfers"][1]["descriptors"])
        self.assertEqual(metrics["paired_input_count"], 2)
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_conflicting_sequence_cannot_complete_transfer(self):
        rows = self.fixture.files["d", "events"]
        rows.append({**rows[-1], "ok": False, "bytes": 0})
        _, coverage, metrics, _ = self.results()
        self.assertIn("conflicting_sequence", {row["kind"] for row in coverage["issues"]})
        self.assertEqual(metrics["nixl"]["transfers"][1]["delivery"], "unknown")

    def test_identical_duplicates_are_kept_once(self):
        rows = self.fixture.files["d", "events"]
        rows.append(rows[-1])
        _, coverage, metrics, _ = self.results()
        self.assertTrue(coverage["complete"])
        self.assertEqual(metrics["nixl"]["observed_completions"], 2)

    def test_cache_provider_drop_preserves_independent_nixl_report(self):
        self.fixture.emit("mp", "provider_drop", provider="lmcache_event_bus", dropped=1)
        manifest, coverage, metrics, timelines = self.results()
        self.assertFalse(coverage["complete"])
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 81920)
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_lookup_is_not_a_transfer_and_input_text_is_not_a_link(self):
        rows = self.fixture.files["d", "events"]
        submit = next(row for row in rows if row.get("op") == "copy2")
        submit.update(remote="missing-publication")
        self.fixture.emit("d", "session", req="d2", sid="find-2")
        self.fixture.emit("mp", "lookup", sid="find-2", key="known-key", hit=True, span=[264, 520])
        _, _, metrics, timelines = self.results()
        row = next(row for row in timelines if row["decode_req"] == "d2")
        self.assertIsNone(row["input_arrays_match"])
        self.assertIsNone(row["prefill_req"])
        self.assertTrue(row["lmcache_lookup"]["decode"][0]["hit"])
        self.assertEqual(metrics["paired_input_count"], 1)

    def test_blend_gate_needs_same_request_and_completed_descriptor(self):
        spans = [[264, 520]]
        self.fixture.emit("p", "session", req="p2", sid="blend", path="blend")
        self.fixture.emit("mp", "blend_scatter", sid="blend", ok=True)
        self.fixture.emit("p", "blend_applied", req="p2", sid="blend", matched_spans=spans,
                          source_spans=[[256, 512]], shifted_chunks=1)
        self.fixture.emit("p", "blend_recompute", req="p2", matched_spans=spans, matched_tokens=256,
                          selected_matched_tokens=38)
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["blend"]), [])
        self.assertEqual(metrics["blend"]["confirmed_shifted_handoffs"][0]["prefill_req"], "p2")
        _, _, rows, restored_coverage = load_run(self.fixture.raw)
        for row in rows:
            if row["event"] == "blend_recompute":
                row["req"] = "p1"
        altered, altered_timelines = analyze(rows, restored_coverage, 16)
        self.assertTrue(acceptance_errors(manifest, restored_coverage, altered, altered_timelines, ["blend"]))

    def test_expected_writer_role_cannot_be_missing(self):
        manifest, coverage, metrics, timelines = self.results()
        coverage["roles"]["lmcache-prefill"] = "unobserved"
        self.assertIn(
            "Missing expected trace roles: lmcache-prefill.",
            acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]),
        )

    def test_cli_preserves_raw_and_repeats_derived_outputs(self):
        self.fixture.write()
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in self.fixture.raw.rglob("*") if path.is_file()}
        for name in ("first", "second"):
            subprocess.run(
                [sys.executable, "-m", "analyzer", str(self.fixture.raw), "--output",
                 str(self.path / name), "--require", "partial-nixl"],
                check=True, capture_output=True,
            )
        for name in ("metrics.json", "timelines.jsonl", "coverage.json"):
            self.assertEqual((self.path / "first" / name).read_bytes(), (self.path / "second" / name).read_bytes())
        self.assertEqual(before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in self.fixture.raw.rglob("*") if path.is_file()})


if __name__ == "__main__":
    unittest.main()
