import hashlib
import os
from errno import EIO, ENOENT
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from dataclasses import dataclass
from enum import Enum
from types import SimpleNamespace
from unittest.mock import patch

from adapters import records
from schema.storage import filesystem_operations, link_filesystem_reads, native_storage_records


@dataclass
class ObjectKeyIdentity:
    chunk_hash: bytes
    model_name: str
    kv_rank: int
    object_group_id: int
    cache_salt: str
    tags: dict


@dataclass
class ObjectKey:
    identity: ObjectKeyIdentity


class Backend(Enum):
    DRAM = "dram"


@dataclass
class L1ObjectMeta:
    size_bytes: int
    backend: Backend


class Bitmap(list):
    def test(self, index):
        return self[index]


class Controller:
    pass


def native(name, payload, seq=1, sid=None):
    return {"event": "native_event", "native_type": name, "payload": payload,
            "sid": sid, "src": "cache", "seq": seq, "ns": 500 + seq, "native_wall_s": 10.0}


class StorageRecordTest(unittest.TestCase):
    def setUp(self):
        self.key = records.normalize(ObjectKey(ObjectKeyIdentity(
            b"\x01\x02", "model", 3, 1, "tenant", {"kind": "evidence", "chunk_size": "256"},
        )))

    def test_native_object_identity_and_l1_publication(self):
        payload = {"keys": [self.key], "l1_tag": "cache-a",
                   "meta": [records.normalize(L1ObjectMeta(1024, Backend.DRAM))]}
        row = native("l1.write.finished", payload, seq=3)
        (store,) = native_storage_records([row])
        self.assertEqual(store["event"], "store")
        self.assertEqual(store["status"], "published")
        self.assertEqual((store["src"], store["seq"], store["ns"]), ("cache", 3, 503))
        self.assertEqual(store["keys"], [self.key])
        self.assertEqual(store["l1_tag"], "cache-a")
        self.assertEqual(store["backend"], "dram")
        self.assertEqual(store["object_bytes"], 1024)
        self.assertIsNone(store["bytes"])
        self.assertIsNone(store["sid"])
        self.assertEqual(store["objects"][0]["key"], {
            "chunk_hash_hex": "0102", "model_name": "model", "kv_rank": 3,
            "object_group_id": 1, "cache_salt": hashlib.sha256(b"tenant").hexdigest(),
            "tags": {"kind": "evidence", "chunk_size": "256"},
        })
        self.assertEqual(row["event"], "native_event")

    def test_lock_and_touch_observations_do_not_claim_a_read(self):
        rows = [native(name, {"keys": [self.key], "l1_tag": "a"}) for name in (
            "l1.write_finished_and_read_reserved", "l1.read.reserved", "l1.keys.accessed",
            "l1.read.finished", "l1.keys.evicted",
        )]
        observations = list(native_storage_records(rows))
        self.assertEqual([row["event"] for row in observations],
                         ["store", "read_reservation", "access", "read_release", "evict"])
        self.assertTrue(all(row["bytes"] is None for row in observations))
        self.assertTrue(all(row["backend"] is None for row in observations))
        self.assertTrue(all(row["object_bytes"] is None for row in observations))
        self.assertTrue(all(row["keys"] == [self.key] for row in observations))

    def test_candidate_and_completed_lookups_have_distinct_scope(self):
        candidate, result, blend = native_storage_records([
            native("mp.lookup", {"request_id": "session", "chunk_hashes": ["0102", "0304"],
                                 "chunk_size": 256, "seq_len": 512}, sid="session"),
            native("mp.lookup_prefetch.end", {"hit_tokens": 256, "l1_hit_tokens": 256,
                                              "requested_tokens": 512, "found_count": 1}, sid="session"),
            native("cb.lookup.end", {"hit_tokens": 600, "requested_tokens": 512,
                                     "non_prefix_hit_tokens": 512}, sid="blend-session"),
        ])
        self.assertEqual(candidate["phase"], "candidates")
        self.assertEqual(candidate["candidate_chunk_hashes"], ["0102", "0304"])
        self.assertEqual(result["phase"], "result")
        self.assertEqual(result["sid"], "session")
        self.assertEqual(result["hit_tokens"], 256)
        self.assertEqual(result["unserved_tokens"], 256)
        self.assertIsNone(candidate["hit_tokens"])
        self.assertTrue(all(row["keys"] is None and row["key_outcomes"] is None
                            for row in (candidate, result, blend)))
        self.assertEqual(blend["hit_tokens"], 600)
        self.assertIsNone(blend["unserved_tokens"])

    def test_read_end_and_scoped_key_failures(self):
        done, no_payload, failed, blend = native_storage_records([
            native("mp.retrieve.end", {"retrieved_count": 2, "num_tokens": 256, "total_bytes": 1200}),
            native("mp.retrieve.end", {"retrieved_count": 0, "num_tokens": 0, "total_bytes": 0}),
            native("l1.read.failed", {"during": "l2_store", "reason": "write_locked", "keys": [self.key]}),
            native("cb.retrieve.end", {"success": 1, "worker_id": 2}),
        ])
        self.assertEqual([row["status"] for row in (done, no_payload, failed, blend)],
                         ["completed", "outcome_unknown", "failed", "completed"])
        self.assertEqual(done["bytes"], 1200)
        self.assertEqual(no_payload["native_reported_bytes"], 0)
        self.assertIsNone(no_payload["bytes"])
        self.assertEqual(failed["keys"], [self.key])
        self.assertEqual(failed["during"], "l2_store")
        self.assertIsNone(failed["sid"])
        self.assertIsNone(blend["bytes"])
        self.assertIsNone(blend["keys"])

    def test_l2_policy_and_write_reservations_are_not_residency_events(self):
        rows = [native("l2.keys.stored", {"keys": [self.key], "sizes": [90], "backend": "disk"}),
                native("l2.keys.evicted", {"key_count": 1, "keys": [self.key]}),
                native("l2.keys.deleted", {"keys": [self.key], "backend": "disk"}),
                native("l1.write.reserved", {"keys": [self.key]}),
                native("l1.keys.evicted", {"keys": []})]
        store, removal = native_storage_records(rows)
        self.assertEqual((store["event"], store["object_bytes"]), ("store", 90))
        self.assertEqual((removal["event"], removal["native_type"]), ("evict", "l2.keys.deleted"))

    def test_generic_access_and_explicit_metadata_touch_remain_distinct(self):
        (generic,) = native_storage_records([
            native("l2.keys.accessed", {"keys": [self.key], "backend": "fs"}),
        ])
        self.assertEqual(generic["event"], "access")
        self.assertIsNone(generic["access_kind"])
        self.assertIsNone(generic["bytes"])

        adapter = Controller()
        adapter._backend_name = "fs"

        class Storage:
            def touch_cached_keys(self, keys):
                records.l2_metadata_touch(adapter, keys)

        with patch.object(records, "emit") as emit:
            records.touch_cached_keys(Storage(), "warm-session", "apc_covered_prefix", [self.key])
            records.l2_metadata_touch(adapter, [self.key])
        explicit, unbound = emit.call_args_list
        self.assertEqual(explicit.args, ("access",))
        self.assertEqual(explicit.kwargs["access_kind"], "metadata_touch")
        self.assertEqual(explicit.kwargs["phase"], "apc_covered_prefix")
        self.assertEqual(explicit.kwargs["sid"], "warm-session")
        self.assertEqual(explicit.kwargs["bytes"], 0)
        self.assertIsNone(unbound.kwargs["sid"])

    def test_filesystem_read_keeps_open_identity_and_adapter_task_scope(self):
        with TemporaryDirectory() as directory:
            file = Path(directory) / "kv-page"
            file.write_bytes(b"old payload")
            with file.open("rb") as opened:
                new_file = file.with_suffix(".tmp")
                new_file.write_bytes(b"replacement payload")
                new_file.replace(file)
                observed = records.filesystem_file_identity(opened)
                self.assertEqual(observed["size_bytes"], len(opened.read()))
                self.assertNotEqual(observed["inode"], file.stat().st_ino)
        adapter = Controller()
        controller = Controller()
        other_adapter = Controller()
        with patch.object(records, "emit") as emit:
            records.filesystem_read(self.key, 7, file, observed["size_bytes"],
                                    adapter=adapter, opened_file=observed)
            records.l2_load_completed(controller, 8, adapter, 7, [self.key])
            records.l2_load_completed(controller, 9, other_adapter, 7, [self.key])
        read, completion, other = emit.call_args_list
        self.assertEqual(read.kwargs["adapter"], completion.kwargs["adapter"])
        self.assertNotEqual(read.kwargs["adapter"], other.kwargs["adapter"])
        self.assertEqual(read.kwargs["adapter_task"], completion.kwargs["adapter_task"])
        self.assertEqual(read.kwargs["key"], completion.kwargs["keys"][0])
        self.assertEqual(read.kwargs["basis"], "accepted_userspace_read")
        self.assertEqual(read.kwargs["copy"]["opened_file"], observed)
        self.assertIsNone(read.kwargs["copy"]["generation"])
        self.assertEqual(completion.kwargs["prefetch_id"], 8)

    def test_filesystem_attempts_preserve_short_read_and_error_byte_counts(self):
        adapter = Controller()
        evidence = {"device": 1, "inode": 2, "size_bytes": 4, "mtime_ns": 3, "ctime_ns": 4}
        cases = (
            (8, None, "completed", True, None),
            (4, None, "short_read", False, None),
            (0, FileNotFoundError(ENOENT, "missing"), "not_found", False, ENOENT),
            (None, OSError(EIO, "interrupted"), "failed", False, EIO),
            (8, OSError(EIO, "close failed"), "failed", False, EIO),
        )
        for actual, error, status, ok, number in cases:
            with self.subTest(status=status, actual=actual), patch.object(records, "emit") as emit:
                records.filesystem_read(self.key, 7, Path("fixture"), actual, expected_bytes=8,
                                        adapter=adapter, opened_file=evidence, error=error)
                receipt = emit.call_args.kwargs
                self.assertEqual(receipt["bytes"], actual)
                self.assertEqual(receipt["expected_bytes"], 8)
                self.assertEqual(receipt["status"], status)
                self.assertEqual(receipt["ok"], ok)
                self.assertEqual(receipt["error_number"], number)
                self.assertEqual(receipt["copy"]["opened_file"], evidence)
                self.assertEqual(receipt["basis"],
                                 "accepted_userspace_read" if ok else "filesystem_read_attempt")

    def test_filesystem_publication_links_exact_open_file_within_one_adapter(self):
        adapter = Controller()
        other_adapter = Controller()
        with TemporaryDirectory() as directory, patch.object(records, "emit") as capture:
            path = Path(directory) / "object"
            temporary = path.with_suffix(".tmp")
            with temporary.open("wb") as written:
                written.write(b"payload")
                written.flush()
                temporary.replace(path)
                version = records.filesystem_published_identity([written.fileno()], path)
                self.assertIsNotNone(version)
            records.filesystem_write(adapter, 21, self.key, path, published=True,
                                     expected_bytes=7, opened_file=version)
            records.filesystem_write(adapter, 22, self.key, path, skipped=True)
            with path.open("rb") as loaded:
                start = records.filesystem_file_identity(loaded)
                payload = loaded.read()
                end = records.filesystem_file_identity(loaded)
            records.filesystem_read(self.key, 23, path, len(payload), expected_bytes=7,
                                    adapter=adapter, opened_file=start, closed_file=end)
            records.filesystem_read(self.key, 24, path, len(payload), expected_bytes=7,
                                    adapter=other_adapter, opened_file=start, closed_file=end)
            snapshot = records.filesystem_stat_identity(os.stat(path))
            path.unlink()
            records.filesystem_delete(adapter, self.key, path, path_snapshot=snapshot)
            records.filesystem_delete(adapter, self.key, path, error=FileNotFoundError(ENOENT, "missing"))
        rows = [
            dict(call.kwargs, event=call.args[0], src="cache", seq=index, ns=index)
            for index, call in enumerate(capture.call_args_list, 1)
        ]
        observations = list(filesystem_operations(rows[2:4], rows[:2], rows[4:]))
        store, skip, exact, other, deletion, missing = observations
        self.assertEqual(store["status"], "completed")
        self.assertEqual((store["adapter_task"], store["bytes"]), ("21", 7))
        self.assertEqual((skip["status"], skip["bytes"]), ("skipped_existing", 0))
        self.assertEqual(exact["matching_publication"], store["evidence"])
        self.assertNotEqual(other["copy"]["generation"], store["copy"]["generation"])
        self.assertIsNone(other["matching_publication"])
        self.assertEqual(deletion["copy"]["path_snapshot"], version)
        self.assertIsNone(deletion["copy"]["generation"])
        self.assertEqual((deletion["status"], deletion["bytes"]), ("completed", 0))
        self.assertEqual((missing["status"], missing["bytes"]), ("not_found", 0))

        after_unlink = {**rows[2], "seq": 7}
        [*_, late_read] = filesystem_operations([after_unlink], rows[:1], rows[4:5])
        self.assertIsNone(late_read["matching_publication"])

    def test_filesystem_write_preserves_short_unknown_and_failed_outcomes(self):
        adapter = Controller()
        with TemporaryDirectory() as directory, patch.object(records, "emit") as capture:
            path = Path(directory) / "object"
            path.write_bytes(b"short")
            with path.open("rb") as opened:
                version = records.filesystem_published_identity([opened.fileno()], path)
                replaced = path.with_suffix(".tmp")
                replaced.write_bytes(b"replacement")
                replaced.replace(path)
                self.assertIsNone(records.filesystem_published_identity([opened.fileno()], path))
            records.filesystem_write(adapter, 25, self.key, path, published=True,
                                     expected_bytes=8, opened_file=version)
            records.filesystem_write(adapter, 26, self.key, path, published=True, expected_bytes=8)
            records.filesystem_write(adapter, 27, self.key, path, expected_bytes=8,
                                     error=OSError(EIO, "interrupted"))
            records.filesystem_delete(adapter, self.key, path, error=OSError(EIO, "unlink failed"))
        short, unknown, failed, deletion = [call.kwargs for call in capture.call_args_list]
        self.assertEqual((short["status"], short["bytes"], short["expected_bytes"]), ("short_write", 5, 8))
        self.assertEqual((unknown["status"], unknown["bytes"]), ("published_size_unknown", None))
        self.assertEqual((failed["status"], failed["bytes"]), ("failed", None))
        self.assertEqual((deletion["status"], deletion["error_number"]), ("failed", EIO))

    def test_filesystem_session_link_requires_matching_full_key_and_unique_native_tasks(self):
        read = {"src": "cache", "seq": 3, "ns": 7, "event": "read", "basis": "accepted_userspace_read",
                "backend": "fs", "ok": True, "adapter": "fs-uuid", "adapter_task": "2", "key": self.key}
        completed = {"src": "cache", "seq": 4, "ns": 8, "event": "l2_load_completed",
                     "adapter": "fs-uuid", "adapter_task": "2", "controller": "controller-uuid",
                     "prefetch_id": 11, "keys": [self.key]}
        submitted = {"src": "cache", "seq": 5, "ns": 9, "event": "prefetch_submission",
                     "controller": "controller-uuid", "prefetch_id": 11, "sid": "decode-session"}
        (linked,) = link_filesystem_reads([read], [completed], [submitted])
        self.assertEqual(linked["sid"], "decode-session")
        self.assertEqual(linked["l2_load_completion"], {"src": "cache", "seq": 4, "ns": 8})
        self.assertEqual(linked["prefetch_submission"], {"src": "cache", "seq": 5, "ns": 9})

        unrelated_key = {**self.key, "cache_salt": "other-namespace"}
        for completions, submissions in (
            ([completed, {**completed, "seq": 6}], [submitted]),
            ([completed], [submitted, {**submitted, "seq": 6}]),
            ([{**completed, "keys": [unrelated_key]}], [submitted]),
            ([{**completed, "adapter": "other-fs"}], [submitted]),
            ([{**completed, "src": "other-writer"}], [submitted]),
            ([{**completed, "seq": 2}], [submitted]),
            ([completed], [{**submitted, "controller": "other-controller"}]),
        ):
            (unbound,) = link_filesystem_reads([read], completions, submissions)
            self.assertIs(unbound, read)

        for invalid in ({"ok": False}, {"basis": "filesystem_read_attempt"}, {"status": "short_read"}):
            invalid_read = {**read, **invalid}
            (unbound,) = link_filesystem_reads([invalid_read], [completed], [submitted])
            self.assertIs(unbound, invalid_read)

    def test_prefetch_keys_link_by_controller_and_id_without_using_event_order(self):
        controller = Controller()
        other_controller = Controller()
        keys = [ObjectKey(ObjectKeyIdentity(bytes([i]), "m", i, 2, "tenant", {})) for i in range(4)]
        request = SimpleNamespace(request_id=0, key_groups=[SimpleNamespace(keys=keys)])
        result = SimpleNamespace(hit_cells=[Bitmap([True, True, False, False])],
                                 l1_hit_cells=[Bitmap([True, False, False, False])],
                                 l2_hit_cells=[Bitmap([False, True, False, False])],
                                 found_cells=[Bitmap([True, True, True, False])])
        handle = SimpleNamespace(prefetch_request_id=0, external_request_id="session", total_requested_keys=4)
        with patch.object(records, "emit") as emit:
            records.prefetch_result(controller, request, result, published=True)
            records.prefetch_submission(controller, handle)
            records.prefetch_submission(other_controller, handle)
            records.prefetch_result(controller, request, result, published=False)
        lookup, submission, other = emit.call_args_list
        self.assertEqual(lookup.args, ("lookup",))
        self.assertEqual(submission.args, ("prefetch_submission",))
        self.assertEqual(lookup.kwargs["controller"], submission.kwargs["controller"])
        self.assertNotEqual(lookup.kwargs["controller"], other.kwargs["controller"])
        self.assertEqual(lookup.kwargs["prefetch_id"], submission.kwargs["prefetch_id"])
        self.assertEqual(submission.kwargs["sid"], "session")
        self.assertIsNone(lookup.kwargs["sid"])
        outcomes = lookup.kwargs["key_outcomes"]
        self.assertEqual([row["key"] for row in outcomes], records.normalize(keys))
        self.assertEqual([row["source_tier"] for row in outcomes], ["L1", "L2", None, None])
        self.assertEqual([row["hit"] for row in outcomes], [True, True, False, False])
        self.assertEqual([row["found"] for row in outcomes], [True, True, True, False])
        self.assertTrue(all(row["bytes"] is None and row["backend"] is None for row in outcomes))

    def test_prefetch_empty_result_does_not_invent_lookup_discovery(self):
        key = ObjectKey(ObjectKeyIdentity(b"\x04", "m", 0, 0, "", {}))
        request = SimpleNamespace(request_id=1, key_groups=[SimpleNamespace(keys=[key])])
        result = SimpleNamespace(hit_cells=[Bitmap([False])], l1_hit_cells=[Bitmap([False])],
                                 l2_hit_cells=[Bitmap([False])], found_cells=None)
        with patch.object(records, "emit") as emit:
            records.prefetch_result(Controller(), request, result, published=True)
        (outcome,) = emit.call_args.kwargs["key_outcomes"]
        self.assertFalse(outcome["hit"])
        self.assertIsNone(outcome["found"])

    def test_nixl_unknown_poll_and_completed_without_telemetry(self):
        worker = type("Worker", (), {"tp_rank": 1})()
        with patch.object(records, "emit") as emit:
            for handle, failure in ((1, "poll"), (2, "telemetry")):
                records.nixl_submission(worker, handle, "decode", "prefill", [[1]], [[0]], 0, [1], [0],
                                        remote_registration_generation="gen", remote_engine_id="prefill-engine")
                records.nixl_read_exception(worker, handle, "decode", failure)
            records.nixl_notification("decode", "prefill", 0, True,
                                      remote_registration_generation="gen", remote_engine_id="prefill-engine",
                                      reason="empty_selected_local_read_groups", no_payload_posted_for_read=True,
                                      local_rank=1, awaiting_kvs=True)
        self.assertEqual([call.args[0] for call in emit.call_args_list],
                         ["submit", "descriptor", "nixl_observation_error", "submit", "descriptor",
                          "done", "nixl_notification"])
        self.assertEqual(emit.call_args_list[0].kwargs["remote_registration_generation"], "gen")
        self.assertTrue(emit.call_args_list[-2].kwargs["ok"])
        self.assertIsNone(emit.call_args_list[-2].kwargs["bytes"])
        self.assertTrue(emit.call_args.kwargs["no_payload_posted_for_read"])
