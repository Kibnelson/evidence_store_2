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
        self.expected_roles = []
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
            self.emit("p", "publish", req=prefill, remote=remote, physical_blocks=[blocks],
                      computed_tokens=768, engine_id="prefill-engine", registration_generation=turn)
            self.emit("d", "input", "requests", req=decode, tokens=tokens)
            self.emit("d", "local_prefix", req=decode, local_tokens=0 if turn == 1 else 256,
                      connector_local_tokens=0 if turn == 1 else 256,
                      phase="before_connector_lookup", source="scheduler_native_prefix",
                      prompt_tokens=768, block_size=16, unit="tokens")
            self.transfer(turn, f"copy{turn}", fetched)

    def transfer(self, turn, op, fetched):
        self.emit("d", "submit", req=f"d{turn}", op=op, path="NIXL", remote=f"remote{turn}",
                  remote_blocks=[fetched], descriptor_count=len(fetched), remote_rank=0, local_rank=0,
                  remote_registration_generation=turn, remote_engine_id="prefill-engine")
        self.emit("d", "descriptor", "descriptors", op=op,
                  local_descriptor_ids=fetched, remote_descriptor_ids=fetched)
        self.emit("d", "done", req=f"d{turn}", op=op, ok=True,
                  bytes=1024 * len(fetched), basis="telemetry")

    def remove_transfer(self, operation):
        for key, rows in self.files.items():
            self.files[key] = [row for row in rows if row.get("op") != operation]
        rows = sorted((row for (src, _), rows in self.files.items() if src == "d" for row in rows),
                      key=lambda row: row["seq"])
        for seq, row in enumerate(rows, 1):
            row["seq"] = seq
        self.count["d"] = len(rows)

    def notify_only(self, turn, *, local=True):
        self.remove_transfer(f"copy{turn}")
        row = next(row for row in self.files["d", "events"]
                   if row["event"] == "local_prefix" and row["req"] == f"d{turn}")
        if local:
            row.update(local_tokens=768, connector_local_tokens=768)
        self.emit("d", "nixl_receive_plan", req=f"d{turn}", remote=f"remote{turn}",
                  kind="scheduled_receive", external_tokens=0, local_computed_block_counts=[48],
                  remote_num_tokens=768, remote_tp_size=1, remote_pp_size=1, remote_dcp_size=1,
                  remote_registration_generation=turn, remote_engine_id="prefill-engine")
        self.emit("d", "nixl_notification", req=f"d{turn}", remote=f"remote{turn}", remote_rank=0,
                  no_payload_posted_for_read=True, ok=True)

    def write(self, case="synthetic"):
        self.raw.mkdir()
        (self.raw / "health").mkdir()
        (self.raw / "manifest.json").write_text(json.dumps({
            "schema": "1.0", "run": "test", "case": case, "expected_roles": self.expected_roles,
        }))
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
        self.assertFalse(metrics["nixl"]["requests"][0]["partial_native_blocks"])
        self.assertTrue(metrics["nixl"]["requests"][1]["partial_native_blocks"])
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]), [])

    def test_two_read_operations_covering_one_request_are_a_full_transfer(self):
        self.fixture.transfer(2, "extra-prefix", list(range(16)))
        manifest, coverage, metrics, timelines = self.results()
        target = metrics["nixl"]["requests"][1]
        self.assertEqual(target["state"], "full_transfer")
        self.assertFalse(target["partial_native_blocks"])
        self.assertEqual(target["completed_remote_block_groups"], [list(range(48))])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_two_disjoint_operations_covering_only_the_exact_suffix_pass(self):
        self.fixture.remove_transfer("copy2")
        self.fixture.transfer(2, "suffix-first", list(range(16, 32)))
        self.fixture.transfer(2, "suffix-last", list(range(32, 48)))
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["requests"][1]["completed_remote_block_groups"], [list(range(16, 48))])
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]), [])

    def test_unrelated_single_block_cannot_establish_the_suffix(self):
        self.fixture.remove_transfer("copy2")
        self.fixture.transfer(2, "one-block", [3])
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["requests"][1]["state"], "partial_transfer")
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_duplicate_block_keeps_the_request_unreconciled(self):
        self.fixture.transfer(2, "duplicate-block", [16])
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["requests"][1]["state"], "unknown")
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_wrong_generation_cannot_select_a_publication(self):
        row = next(row for row in self.fixture.files["d", "events"] if row.get("op") == "copy2")
        row["remote_registration_generation"] = 9
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["requests"][1]["state"], "unknown")
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_exact_suffix_requires_native_local_prefix_evidence(self):
        row = next(row for row in self.fixture.files["d", "events"]
                   if row["event"] == "local_prefix" and row["req"] == "d2")
        row["source"] = "total_prefix_after_connectors"
        manifest, coverage, metrics, timelines = self.results()
        self.assertIsNone(timelines[1]["local_prefix"])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_full_local_notification_retains_the_request_and_zero_payload(self):
        self.fixture.notify_only(1)
        self.fixture.notify_only(2)
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["paired_input_count"], 2)
        self.assertEqual(metrics["nixl"]["observed_submissions"], 0)
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 0)
        self.assertEqual(timelines[1]["nixl_handoff"]["payload_bytes"], 0)
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]), [])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_notification_without_full_local_coverage_keeps_payload_unknown(self):
        self.fixture.notify_only(2, local=False)
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(timelines[1]["prefill_req"], "p2")
        self.assertEqual(timelines[1]["nixl_handoff"]["state"], "unknown")
        self.assertIsNone(timelines[1]["nixl_handoff"]["payload_bytes"])
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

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

    def test_native_storage_and_lookup_have_original_evidence_and_explicit_session(self):
        self.fixture.expected_roles = ["lmcache-prefill"]
        self.fixture.emit("p", "session", req="p2", sid="known-lookup", path="mp")
        self.fixture.emit("mp", "native_event", sid="known-lookup", native_type="mp.lookup",
                          payload={"chunk_hashes": ["candidate"], "chunk_size": 256})
        self.fixture.emit("mp", "native_event", sid="known-lookup", native_type="mp.lookup_prefetch.end",
                          payload={"requested_tokens": 256, "hit_tokens": 256})
        self.fixture.emit("mp", "native_event", native_type="l1.write.finished",
                          payload={"keys": [{"chunk_hash_hex": "known-key"}], "meta": [{"size_bytes": 256}]})
        self.fixture.emit("mp", "native_event", native_type="l1.read.reserved",
                          payload={"keys": [{"chunk_hash_hex": "known-key"}]})
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(coverage["mp_providers"]["lmcache-prefill"]["status"], "observed")
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]), [])
        lookups = next(row["lmcache_lookup"]["prefill"] for row in timelines if row["prefill_req"] == "p2")
        self.assertEqual([row["phase"] for row in lookups], ["candidates", "result"])
        self.assertIsNone(lookups[0]["hit_tokens"])
        self.assertEqual(lookups[1]["hit_tokens"], 256)
        self.assertEqual(lookups[1]["lookup"]["src"], "mp")
        self.assertEqual(metrics["storage_records"][0]["object_bytes"], 256)
        self.assertIsNone(metrics["storage_records"][0]["bytes"])
        self.assertEqual(metrics["storage_access_records"][0]["event"], "read_reservation")

    def test_per_key_prefetch_joins_only_the_same_controller_and_writer(self):
        self.fixture.emit("p", "session", req="p2", sid="known-lookup", path="mp")
        self.fixture.emit("mp", "lookup", controller="cache-index", prefetch_id=13, sid=None,
                          phase="tier_result", key_outcomes=[{"key": "a", "hit": True}])
        self.fixture.emit("mp", "prefetch_submission", controller="cache-index", prefetch_id=13,
                          sid="known-lookup", requested_keys=1)
        self.fixture.emit("mp", "lookup", controller="other-cache-index", prefetch_id=13, sid=None,
                          phase="tier_result", key_outcomes=[{"key": "b", "hit": True}])
        _, _, metrics, timelines = self.results()
        lookups = next(row["lmcache_lookup"]["prefill"] for row in timelines if row["prefill_req"] == "p2")
        self.assertEqual(len(lookups), 1)
        self.assertEqual(lookups[0]["key_outcomes"], [{"key": "a", "hit": True}])
        self.assertIn("prefetch_submission", lookups[0])
        self.assertIsNone(metrics["cache_lookup_records"][1]["sid"])

    def test_incomplete_prefetch_outcomes_stay_unjoined(self):
        self.fixture.emit("mp", "prefetch_submission", controller="cache-index", prefetch_id=13,
                          sid="known-lookup", requested_keys=2)
        self.fixture.emit("mp", "lookup", controller="cache-index", prefetch_id=13, sid=None,
                          phase="tier_result", key_outcomes=[{"key": "a", "hit": True}])
        _, _, metrics, _ = self.results()
        self.assertIsNone(metrics["cache_lookup_records"][0]["sid"])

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

    def test_disabled_mp_writers_do_not_establish_provider_coverage(self):
        self.fixture.expected_roles = [
            "lmcache-prefill", "lmcache-decode0", "lmcache-decode1", "lmcache-decode2",
        ]
        for count, role in enumerate(self.fixture.expected_roles):
            source = f"cache{count}"
            self.fixture.roles[source] = role
            self.fixture.emit(source, "adapter_status", adapter="lmcache.v1.mp_observability.event_bus",
                              verdict="unsupported", reason="event_bus_disabled")
        manifest, coverage, metrics, timelines = self.results()
        self.assertTrue(coverage["complete"])
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 81920)
        self.assertEqual({role: item["status"] for role, item in coverage["mp_providers"].items()},
                         {role: "unobserved" for role in self.fixture.expected_roles})
        self.assertIn(
            f"No LMCache event-provider activity for: {', '.join(sorted(self.fixture.expected_roles))}.",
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
