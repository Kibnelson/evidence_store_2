import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from analyzer.controls import check_control


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.tokens = list(range(702))
        salt = "fixture-salt"
        self.salt = hashlib.sha256(salt.encode()).hexdigest()
        self.keys = [{"chunk_hash_hex": value, "cache_salt": self.salt, "model_name": "fixture",
                      "kv_rank": 0, "object_group_id": 0, "tags": {}}
                     for value in ("abcd", "cdef")]
        self.manifest = {
            "case": "shared-mp", "mp_layout": "shared", "run": "control", "storage": "independent-l2",
            "lmcache_chunk_tokens": 256,
        }
        self.receipt = {
            "trace_run": "control", "storage_mode": "independent-l2", "prompt_tokens": 702,
            "prompt_sha256": hashlib.sha256(json.dumps(self.tokens, separators=(",", ":")).encode()).hexdigest(),
            "seed_external_req_id": "cmpl-seed-0", "reuse_external_req_id": "cmpl-reuse-0",
            "cache_salt": salt, "output_token_ids_match": True,
            "seed_cached_token_stats": {"num_vllm_cached_tokens": 0, "num_lmcache_cached_tokens": 0},
            "reuse_cached_token_stats": {"num_vllm_cached_tokens": 0, "num_lmcache_extra_cached_tokens": 512},
            "l2_chunks_stored": 2, "l2_chunks_loaded": 2, "gpu_chunks_restored": 2,
            "pre_restore_clear": {"l1_used_bytes": 0, "gpu_prefix_reset": True},
            "metadata_touch": {
                "external_req_id": "cmpl-touch-0", "l2_chunks_loaded": 0, "gpu_chunks_restored": 0,
            },
        }
        self.coverage = {"complete": True, "writers": {
            "p": {"role": "prefill"}, "d": {"role": "decode0"}, "mp": {"role": "lmcache-prefill"},
        }}
        self.rows = []
        self.add("p", "input", req="p1", external_req_id="cmpl-seed-0", tokens=self.tokens)
        self.add("p", "input", req="p2", external_req_id="cmpl-touch-0", tokens=self.tokens)
        self.add("d", "input", req="d1", external_req_id="cmpl-reuse-0", tokens=self.tokens)
        self.add("d", "session", req="d1", sid="d1", path="mp")
        self.add("mp", "prefetch_submission", controller="controller1", prefetch_id=1, sid="d1")
        for key in self.keys:
            self.add("mp", "read", access_kind="payload_read", adapter="filesystem1",
                     adapter_task="1", key=key, ok=True, bytes=2, backend="fs",
                     basis="accepted_userspace_read")
        self.add("mp", "l2_load_completed", controller="controller1", prefetch_id=1,
                 adapter="filesystem1", adapter_task="1", keys=self.keys)
        self.add("mp", "native_event", sid="d1", native_type="mp.retrieve.end", payload={
            "cache_salt": self.salt, "num_tokens": 512, "retrieved_count": 2, "total_bytes": 4,
            "transfer_key": "unique-restore", "device": "cuda:1",
        })
        self.add("mp", "access", sid="p2", phase="end_session", access_kind="metadata_touch",
                 keys=self.keys, bytes=0)
        self.metrics = {
            "cache_lookup_records": [{
                "phase": "tier_result", "sid": "d1", "evidence": {"src": "mp"},
                "controller": "controller1", "prefetch_id": 1,
                "key_outcomes": [{"key": key, "hit": True, "source_tier": "L2"} for key in self.keys],
            }],
            "storage_records": [{"event": "store", "tier": "L2", "keys": self.keys, "evidence": {"src": "mp"}}],
        }

    def add(self, src, event, **fields):
        count = len(self.rows) + 1
        self.rows.append({"src": src, "seq": count, "ns": count, "event": event, **fields})

    def validate(self, *requirements):
        return check_control(
            self.manifest, self.coverage, self.metrics, self.rows, self.receipt, set(requirements),
        )

    def test_filesystem_and_metadata_controls_require_bound_receipts(self):
        errors, evidence = self.validate("filesystem-restore", "metadata-touch")
        self.assertEqual(errors, [])
        self.assertEqual(evidence["published_and_retained_keys"], 2)
        self.assertEqual(len(evidence["filesystem_reads"]), 2)
        self.assertEqual(len(evidence["metadata_touches"]), 1)

    def test_receipt_alone_or_wrong_run_cannot_pass(self):
        self.assertTrue(check_control(
            self.manifest, {"complete": False, "writers": {}},
            self.metrics, [], self.receipt, {"filesystem-restore"},
        )[0])
        self.receipt["trace_run"] = "other-run"
        self.assertTrue(self.validate("filesystem-restore")[0])

    def test_cli_rejects_manifest_with_no_writers_even_with_matching_receipt(self):
        with TemporaryDirectory() as directory:
            base = Path(directory)
            raw = base / "raw"
            raw.mkdir()
            (raw / "manifest.json").write_text(json.dumps({"schema": "1.0", **self.manifest}))
            receipt = base / "receipt.json"
            receipt.write_text(json.dumps(self.receipt))
            report = base / "analysis"
            result = subprocess.run(
                [sys.executable, "-m", "analyzer", str(raw), "--output", str(report),
                 "--require", "filesystem-restore", "--probe-receipt", str(receipt)],
                capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 1, result.stderr)
            self.assertIn("complete P, D0", result.stderr)
            self.assertTrue((report / "analysis.json").is_file())

    def test_l1_control_requires_native_gpu_restore_on_decoder(self):
        self.manifest["storage"] = self.receipt["storage_mode"] = "memory"
        self.receipt["l1_chunks_stored"] = 2
        self.metrics["storage_records"][0]["tier"] = "L1"
        for outcome in self.metrics["cache_lookup_records"][0]["key_outcomes"]:
            outcome["source_tier"] = "L1"
        self.assertEqual(self.validate("mp-restore")[0], [])
        next(row for row in self.rows if row["event"] == "native_event")["sid"] = "wrong-decoder"
        self.assertTrue(self.validate("mp-restore")[0])

    def test_unrelated_task_and_generic_access_do_not_satisfy_checks(self):
        next(row for row in self.rows if row["event"] == "read")["adapter_task"] = "other-task"
        next(row for row in self.rows if row["event"] == "access")["access_kind"] = None
        errors, evidence = self.validate("filesystem-restore", "metadata-touch")
        self.assertEqual(len(errors), 2)
        self.assertEqual(len(evidence["filesystem_reads"]), 1)
        self.assertEqual(evidence["metadata_touches"], [])
