import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from analyzer.analysis import analyze, reference
from analyzer.controls import check_control
from analyzer.mp_evidence import QWEN_MODEL, QWEN_REVISION

OBJECT_BYTES = 36 * 1024**2


class ControlTests(unittest.TestCase):
    def setUp(self):
        self.tokens = list(range(702))
        salt = "fixture-salt"
        self.salt = hashlib.sha256(salt.encode()).hexdigest()
        self.keys = [{"chunk_hash_hex": value, "cache_salt": self.salt, "model_name": QWEN_MODEL,
                      "kv_rank": 16_777_472, "object_group_id": 0, "tags": {"revision": QWEN_REVISION}}
                     for value in ("abcd", "cdef")]
        self.manifest = {
            "case": "shared-mp", "mp_layout": "shared", "run": "control", "storage": "independent-l2",
            "lmcache_chunk_tokens": 256, "model": QWEN_MODEL, "model_revision": QWEN_REVISION,
            "tensor_parallel_size": 1, "kv_format": "BF16",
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
        for sid in ("p1", "d1"):
            self.add("mp", "native_event", sid=sid, native_type="mp.tokens", payload={
                "chunk_hashes": [key["chunk_hash_hex"] for key in self.keys],
                "token_chunks": [self.tokens[:256], self.tokens[256:512]],
                "token_offsets": [0, 256], "parent_hashes": [None, self.keys[0]["chunk_hash_hex"]],
            })
        self.add("mp", "prefetch_submission", controller="controller1", prefetch_id=1, sid="d1", requested_keys=2)
        submit = reference(self.rows[-1])
        for key in self.keys:
            self.add("mp", "read", access_kind="payload_read", adapter="filesystem1",
                     adapter_task="1", key=key, ok=True, bytes=OBJECT_BYTES, backend="fs",
                     expected_bytes=OBJECT_BYTES, status="completed",
                     basis="accepted_userspace_read")
        self.add("mp", "l2_load_completed", controller="controller1", prefetch_id=1,
                 adapter="filesystem1", adapter_task="1", keys=self.keys)
        transfer = {
            "transfer_key": "unique-restore", "device": "cuda:1", "engine_id": 2, "model_name": QWEN_MODEL,
        }
        self.add("mp", "native_event", sid="d1", native_type="mp.retrieve.start", payload=transfer)
        self.add("mp", "mp_retrieve_geometry", sid="d1", **transfer,
                 cache_salt=self.salt, start=0, end=512, chunk_size=256, skip_first_n_tokens=0, group_skips=[0],
                 skipped_groups=[], has_unfull_chunk=False, enqueue_ok=True, copied_keys=self.keys,
                 copied_object_bytes=[OBJECT_BYTES, OBJECT_BYTES], unfull_copied_keys=[],
                 total_bytes=2 * OBJECT_BYTES, num_tokens=512, basis="ordinary_lmcache_driven_retrieve")
        self.add("mp", "native_event", sid="d1", native_type="mp.retrieve.end", payload={
            **transfer, "cache_salt": self.salt, "num_tokens": 512,
            "retrieved_count": 2, "total_bytes": 2 * OBJECT_BYTES,
        })
        self.add("mp", "access", sid="p2", phase="end_session", access_kind="metadata_touch",
                 keys=self.keys, bytes=0)
        self.metrics = {
            "cache_lookup_records": [{
                "phase": "tier_result", "sid": "d1", "evidence": {"src": "mp"},
                "controller": "controller1", "prefetch_id": 1, "prefetch_submission": submit,
                "key_outcomes": [{"key": key, "hit": True, "source_tier": "L2"} for key in self.keys],
            }],
            "storage_records": [{
                "event": "store", "tier": "L2", "keys": self.keys, "evidence": {"src": "mp"},
                "objects": [{"key": key, "object_bytes": OBJECT_BYTES} for key in self.keys],
            }],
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
        self.assertEqual(evidence["expected_gpu_restore_bytes"], 72 * 1024**2)
        self.assertEqual(evidence["gpu_restores"][0]["host_object_bytes"], 72 * 1024**2)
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

    def use_memory_control(self):
        self.manifest["storage"] = self.receipt["storage_mode"] = "memory"
        self.receipt["l1_chunks_stored"] = 2
        self.metrics["storage_records"][0]["tier"] = "L1"
        for outcome in self.metrics["cache_lookup_records"][0]["key_outcomes"]:
            outcome["source_tier"] = "L1"

    def test_l1_control_requires_native_gpu_restore_on_decoder(self):
        self.use_memory_control()
        self.assertEqual(self.validate("mp-restore")[0], [])
        self.native("mp.retrieve.end")["sid"] = "wrong-decoder"
        self.assertTrue(self.validate("mp-restore")[0])

    def test_shared_mp_controls_reject_incompatible_packed_ranks(self):
        for requirements in (("filesystem-restore", "metadata-touch"), ("mp-restore",)):
            if requirements == ("mp-restore",):
                self.use_memory_control()
            for rank in (0, 0x02_00_02_00):
                with self.subTest(requirements=requirements, rank=rank):
                    for key in self.keys:
                        key["kv_rank"] = rank
                    errors, evidence = self.validate(*requirements)
                    self.assertTrue(errors)
                    self.assertEqual(evidence["gpu_restores"], [])

    def test_shared_mp_controls_require_even_consistently_tagged_keys_to_match_revision(self):
        for requirements in (("filesystem-restore", "metadata-touch"), ("mp-restore",)):
            if requirements == ("mp-restore",):
                self.use_memory_control()
            for tags in ({}, {"revision": "b" * 40}):
                with self.subTest(requirements=requirements, tags=tags):
                    for key in self.keys:
                        key["tags"] = tags
                    errors, evidence = self.validate(*requirements)
                    self.assertTrue(errors)
                    self.assertEqual(evidence["gpu_restores"], [])

    def test_unrelated_task_and_generic_access_do_not_satisfy_checks(self):
        next(row for row in self.rows if row["event"] == "read")["adapter_task"] = "other-task"
        next(row for row in self.rows if row["event"] == "access")["access_kind"] = None
        errors, evidence = self.validate("filesystem-restore", "metadata-touch")
        self.assertEqual(len(errors), 2)
        self.assertEqual(len(evidence["filesystem_reads"]), 1)
        self.assertEqual(evidence["metadata_touches"], [])

    def native(self, event, sid="d1"):
        return next(row for row in self.rows if row.get("native_type") == event and row["sid"] == sid)

    def test_object_keys_must_match_native_bindings_on_both_requests(self):
        for sid in ("p1", "d1"):
            with self.subTest(sid=sid):
                hashes = self.native("mp.tokens", sid)["payload"]["chunk_hashes"]
                hashes[0] = "bad1"
                self.assertTrue(self.validate("mp-restore")[0])
                hashes[0] = self.keys[0]["chunk_hash_hex"]
        for sid in ("p1", "d1"):
            self.native("mp.tokens", sid)["payload"]["chunk_hashes"][0] = "bad1"
        errors, evidence = self.validate("mp-restore")
        self.assertTrue(errors)
        self.assertEqual(evidence["gpu_restores"], [])

    def test_mp_restore_requires_exact_start_and_completed_bytes(self):
        start = self.native("mp.retrieve.start")
        start["payload"]["transfer_key"] = "wrong-transfer"
        self.assertTrue(self.validate("mp-restore")[0])
        start["payload"]["transfer_key"] = "unique-restore"
        self.native("mp.retrieve.end")["payload"]["total_bytes"] = 1
        self.assertTrue(self.validate("mp-restore")[0])
        self.native("mp.retrieve.end")["payload"]["total_bytes"] = 2 * OBJECT_BYTES
        geometry = next(row for row in self.rows if row["event"] == "mp_retrieve_geometry")
        geometry["skip_first_n_tokens"] = 1
        geometry["group_skips"] = [1]
        self.assertTrue(self.validate("mp-restore")[0])

    def test_filesystem_and_publication_bytes_must_match_object_geometry(self):
        read = next(row for row in self.rows if row["event"] == "read")
        read["bytes"] = 1
        errors, evidence = self.validate("filesystem-restore")
        self.assertTrue(errors)
        self.assertEqual(len(evidence["filesystem_reads"]), 1)
        read["bytes"] = OBJECT_BYTES
        self.metrics["storage_records"][0]["objects"][0]["object_bytes"] = 1
        self.assertTrue(self.validate("filesystem-restore")[0])

    def test_warm_linked_payload_read_disproves_metadata_only(self):
        self.add("p", "session", req="p2", sid="warm-blend", path="blend")
        self.add("mp", "prefetch_submission", controller="controller1", prefetch_id=2, sid="warm-blend")
        self.add("mp", "read", access_kind="payload_read", adapter="filesystem1",
                 adapter_task="2", key=self.keys[0], ok=True, bytes=OBJECT_BYTES, backend="fs",
                 expected_bytes=OBJECT_BYTES, status="completed", basis="accepted_userspace_read")
        self.add("mp", "l2_load_completed", controller="controller1", prefetch_id=2,
                 adapter="filesystem1", adapter_task="2", keys=self.keys[:1])
        errors, evidence = self.validate("filesystem-restore", "metadata-touch")
        self.assertEqual(len(errors), 1)
        self.assertEqual(len(evidence["filesystem_reads"]), 2)
        self.assertEqual(evidence["metadata_touches"], [])

    def test_warm_blend_scatter_disproves_metadata_only(self):
        self.add("p", "session", req="p2", sid="warm-blend", path="blend")
        self.add("mp", "native_event", sid="warm-blend", native_type="cb.scatter.end", payload={"success": 1})
        errors, evidence = self.validate("filesystem-restore", "metadata-touch")
        self.assertEqual(len(errors), 1)
        self.assertEqual(evidence["metadata_touches"], [])

    def test_same_salt_partial_read_with_unknown_owner_disproves_metadata_only(self):
        self.add("mp", "read", adapter="filesystem1", adapter_task="3", key=self.keys[0],
                 ok=False, bytes=1, backend="fs", expected_bytes=OBJECT_BYTES, status="short_read",
                 basis="filesystem_read_attempt")
        self.assertTrue(self.validate("metadata-touch")[0])

    def test_analyzer_joins_raw_publication_and_lookup_records_for_control(self):
        self.coverage.update(issues=[], roles=["prefill", "decode0", "lmcache-prefill"])
        for role, writer in self.coverage["writers"].items():
            writer.update(worker=role, complete=True)
        self.add("mp", "native_event", sid=None, native_type="l2.keys.stored", payload={
            "keys": self.keys, "sizes": [OBJECT_BYTES, OBJECT_BYTES], "backend": "fs",
        })
        self.add("mp", "lookup", phase="tier_result", sid=None, controller="controller1", prefetch_id=1,
                 key_outcomes=self.metrics["cache_lookup_records"][0]["key_outcomes"])
        metrics, _ = analyze(self.rows, self.coverage, 16, manifest=self.manifest)
        self.metrics = metrics
        errors, evidence = self.validate("filesystem-restore", "metadata-touch")
        self.assertEqual(errors, [])
        self.assertEqual(len(evidence["filesystem_reads"]), 2)
