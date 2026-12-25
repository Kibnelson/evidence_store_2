import hashlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adapters import records
from adapters.catalog import CATALOG, NIXL_MODULE, UPSTREAM
from adapters.runtime import VerifiedLoader, attach, pool_assigned, pool_created, pool_index_reset, pool_reference
from installer.__main__ import stage


class AdapterReceipts(unittest.TestCase):
    def test_filesystem_success_labels_userspace_bytes(self):
        with patch.object(records, "emit") as emit:
            records.filesystem_read(b"object", 7, Path("/fixture/file"), 1024)
        self.assertEqual(emit.call_args.args, ("read",))
        self.assertEqual(emit.call_args.kwargs["bytes"], 1024)
        self.assertEqual(emit.call_args.kwargs["basis"], "accepted_userspace_read")
        self.assertIsNone(emit.call_args.kwargs["sid"])

    def test_decoder_prefix_uses_native_result_before_external_lookup(self):
        native = (object(), 263, 128, False)

        class Scheduler:
            block_size = 16

            def _get_local_prefix_cache_hit(self, request, max_cache_hit_length=None):
                return native

            def _handle_blocked_waiting_request(self, request):
                return False

        attach(SimpleNamespace(__name__="vllm.v1.core.sched.scheduler", Scheduler=Scheduler))
        request = SimpleNamespace(request_id="d", num_prompt_tokens=768, num_computed_tokens=0)
        with patch.object(records, "emit") as emit:
            self.assertIs(Scheduler()._get_local_prefix_cache_hit(request, 767), native)
        self.assertEqual(emit.call_args.args, ("local_prefix",))
        self.assertEqual(emit.call_args.kwargs["local_tokens"], 263)
        self.assertEqual(emit.call_args.kwargs["connector_local_tokens"], 256)
        self.assertEqual(emit.call_args.kwargs["phase"], "before_connector_lookup")

    def test_native_receive_plan_distinguishes_scheduled_notify_only_from_abort_cleanup(self):
        class PullScheduler:
            def __init__(self):
                self._reqs_need_recv = {}

            def update_state_after_alloc(self, request, blocks, num_external_tokens):
                self._reqs_need_recv[request.request_id] = (request, (), (16,), False)

            def request_finished(self, request, block_ids):
                self._reqs_need_recv[request.request_id] = (request, [], (), False)
                return False, None

        attach(SimpleNamespace(__name__=NIXL_MODULE + "pull_scheduler",
                               NixlPullConnectorScheduler=PullScheduler))
        scheduler = PullScheduler()
        request = SimpleNamespace(request_id="d", kv_transfer_params={
            "remote_request_id": "p", "remote_registration_generation": 5,
            "remote_num_tokens": 256, "tp_size": 1, "pp_size": 1,
        })
        with patch.object(records, "emit") as emit:
            scheduler.update_state_after_alloc(request, (), num_external_tokens=0)
            scheduler.request_finished(request, ())
        scheduled, aborted = [call.kwargs for call in emit.call_args_list]
        self.assertEqual((scheduled["kind"], aborted["kind"]), ("scheduled_receive", "abort_cleanup"))
        self.assertEqual(scheduled["external_tokens"], 0)
        self.assertIsNone(aborted["external_tokens"])
        self.assertEqual(scheduled["local_computed_block_counts"], [16])
        self.assertEqual(scheduled["remote_registration_generation"], 5)

    def test_mp_session_attaches_only_to_a_submitted_lookup(self):
        class SchedulerAdapter:
            def maybe_submit_lookup_request(self, request_id, packed_token_ids):
                return bool(packed_token_ids)

        attach(SimpleNamespace(__name__="lmcache.integration.vllm.vllm_multi_process_adapter",
                               LMCacheMPSchedulerAdapter=SchedulerAdapter))
        with patch.object(records, "mp_session") as binding:
            self.assertFalse(SchedulerAdapter().maybe_submit_lookup_request("skipped", b""))
            self.assertTrue(SchedulerAdapter().maybe_submit_lookup_request("issued", b"ids"))
        binding.assert_called_once_with("issued")

    def test_memory_lookup_binds_only_the_actual_complete_suffix_tokens(self):
        key = SimpleNamespace(request_id="decoder", model_name="model", cache_salt="control",
                              token_bytes=bytes(range(7)))
        with patch.object(records, "emit") as emit:
            records.mp_lookup_token_binding(key, [b"\x02", b"\x03"], b"\x01", 1, 2, list)
            records.mp_lookup_token_binding(key, [b"\x04"], b"\x03", 3, 2, list)
        emit.assert_called_once()
        fields = emit.call_args.kwargs
        self.assertEqual(fields["sid"], "decoder")
        self.assertEqual(fields["native_type"], "mp.tokens")
        self.assertIsNone(fields["native_wall_s"])
        self.assertEqual(fields["observation"], "reviewed_memory_lookup_suffix")
        self.assertEqual(fields["payload"]["token_offsets"], [2, 4])
        self.assertEqual(fields["payload"]["token_chunks"], [[2, 3], [4, 5]])
        self.assertEqual(fields["payload"]["chunk_hashes"], ["02", "03"])
        self.assertEqual(fields["payload"]["parent_hashes"], ["01", "02"])

    def test_mp_retrieve_geometry_preserves_object_order_sizes_and_unfull_tail(self):
        key = SimpleNamespace(request_id="decoder", cache_salt="control", start=0, end=702)
        first, second, tail = ({"chunk_hash_hex": name} for name in ("aa", "bb", "cc"))
        chunk_bytes = 36 * 1024**2
        with patch.object(records, "emit") as emit:
            records.mp_retrieve_geometry(key, "operation", 7, "cuda:1", "model", 256,
                                         0, [0], set(), True, True, [first, second, tail],
                                         [chunk_bytes, chunk_bytes], 2 * chunk_bytes + 1000, 702)
        fields = emit.call_args.kwargs
        self.assertEqual(emit.call_args.args, ("mp_retrieve_geometry",))
        self.assertEqual(fields["transfer_key"], "operation")
        self.assertEqual(fields["copied_keys"], [first, second])
        self.assertEqual(fields["copied_object_bytes"], [chunk_bytes, chunk_bytes])
        self.assertEqual(fields["unfull_copied_keys"], [tail])
        self.assertEqual(fields["total_bytes"], 2 * chunk_bytes + 1000)
        self.assertTrue(fields["has_unfull_chunk"])
        self.assertTrue(fields["enqueue_ok"])

    def test_scheduler_slot_generation_changes_only_when_reassigned(self):
        pool = SimpleNamespace(medium="GPU", num_gpu_blocks=8, hash_block_size=16,
                               null_block=SimpleNamespace(block_id=0))
        block = SimpleNamespace(pool=lambda: pool, block_id=3, ref_cnt=1)
        with patch.object(records, "emit") as emit:
            pool_created(pool)
            pool_assigned(pool, [block])
            block.ref_cnt = 0
            pool_reference(pool, block, "release")
            pool_index_reset(pool)
            block.ref_cnt = 1
            pool_assigned(pool, [block])
        created, first, released, reset, second = emit.call_args_list
        self.assertEqual(created.kwargs["reserved_null_slot"], 0)
        self.assertEqual(first.kwargs["slot"], [created.kwargs["pool"], 3, 1])
        self.assertEqual(released.kwargs["slot"], first.kwargs["slot"])
        self.assertEqual(released.kwargs["refs"], 0)
        self.assertEqual(reset.args, ("slot_index_reset",))
        self.assertEqual(second.kwargs["slot"], [created.kwargs["pool"], 3, 2])

    def test_nixl_completions_use_exact_operation_and_native_telemetry(self):
        worker = SimpleNamespace(tp_rank=0)
        with patch.object(records, "emit") as emit:
            records.nixl_submission(worker, 18, "decode", "remote", [[9]], [[41]], 0, [20, 21], [500, 501])
            records.nixl_done(worker, 18, "decode", True, SimpleNamespace(totalBytes=1024, descCount=2))
            records.nixl_done(worker, 18, "decode", True)

        submit, descriptors, done = [call.kwargs for call in emit.call_args_list]
        self.assertEqual(submit["op"], descriptors["op"])
        self.assertEqual(submit["op"], done["op"])
        self.assertEqual(descriptors["remote_descriptor_ids"], [500, 501])
        self.assertEqual(done["bytes"], 1024)
        self.assertEqual(done["basis"], "telemetry")
        self.assertIsNone(submit["span"])

    def test_nixl_descriptor_lengths_follow_the_sdk_dlist_order(self):
        worker = SimpleNamespace(tp_rank=0)
        records.nixl_register_dlist(worker, 3, [(894, 16, 0, 64, 2), (123, 32, 0, 80, 1)], "VRAM")
        records.nixl_register_dlist(worker, 4, [(583, 32, 0, 96, 3), (323, 16, 0, 24, 2)], "VRAM")
        with patch.object(records, "emit") as emit:
            records.nixl_submission(worker, 18, "d", "p", [[9]], [[41]], 0, [2, 0], [1, 4],
                                    local_dlist=3, remote_dlist=4, remote_registration_generation=7)
            records.nixl_done(worker, 18, "d", True, SimpleNamespace(totalBytes=48, descCount=2))
            records.nixl_forget_dlist(worker, 4)
            records.nixl_submission(worker, 18, "d", "p", [[9]], [[41]], 0, [2, 0], [1, 4],
                                    local_dlist=3, remote_dlist=4)
            records.nixl_done(worker, 18, "d", False)
        first_submit, first, done, _, without_remote, _ = [call.kwargs for call in emit.call_args_list]
        self.assertEqual(first_submit["remote_registration_generation"], 7)
        self.assertEqual(first["local_descriptor_bytes"], [32, 16])
        self.assertEqual(first["remote_descriptor_bytes"], [32, 16])
        self.assertEqual(first["basis"], "nixl_registered_strided_descriptors")
        self.assertEqual(first["payload_bytes"], done["bytes"])
        self.assertIsNone(without_remote["payload_bytes"])
        self.assertNotIn(894, first.values())

    def test_nixl_telemetry_failure_preserves_done_with_unknown_transfer_bytes(self):
        worker = SimpleNamespace(tp_rank=0)
        with patch.object(records, "emit") as emit:
            records.nixl_submission(worker, 19, "d", "p", [[9]], [[41]], 0, [2], [3])
            records.nixl_read_exception(worker, 19, "d", "telemetry")
        terminal = emit.call_args_list[-1]
        self.assertEqual(terminal.args, ("done",))
        self.assertTrue(terminal.kwargs["ok"])
        self.assertIsNone(terminal.kwargs["bytes"])

    def test_scheduler_ready_records_the_native_last_token_rollback(self):
        request = SimpleNamespace(request_id="d", num_computed_tokens=767, num_tokens=768,
                                  num_prompt_tokens=768)
        with patch.object(records, "emit") as emit:
            records.scheduler_ready(request, False, before=768, prefix_replay=0)
        self.assertEqual(emit.call_args.args, ("ready",))
        self.assertEqual(emit.call_args.kwargs["recompute_span"], [767, 768])
        self.assertEqual(emit.call_args.kwargs["recompute_reason"], "last_token_recompute")

    def test_native_object_key_preserves_identity_and_separates_scatter_completion(self):
        ObjectKey = type("ObjectKey", (), {})
        key = ObjectKey()
        key.identity = SimpleNamespace(chunk_hash=b"\x01\x02", model_name="test", kv_rank=0,
                                       object_group_id=3, cache_salt="private", tags={"window": "full"})
        with patch.object(records, "emit") as emit:
            records.native_event(SimpleNamespace(
                event_type=SimpleNamespace(value="cb.scatter.end"), session_id="private-session",
                timestamp=12.5, metadata={"success": 1, "keys": [key]},
            ))
        scatter, native = emit.call_args_list
        self.assertEqual(scatter.args, ("blend_scatter",))
        self.assertIs(scatter.kwargs["ok"], True)
        recovered = native.kwargs["payload"]["keys"][0]
        self.assertEqual(recovered["chunk_hash_hex"], "0102")
        self.assertEqual(recovered["object_group_id"], 3)
        self.assertEqual(recovered["tags"], {"window": "full"})
        self.assertNotEqual(recovered["cache_salt"], "private")

    def test_native_scatter_failure_and_unknown_stay_distinct(self):
        for metadata, expected in (({"success": 0}, False), ({}, None)):
            with self.subTest(metadata=metadata), patch.object(records, "emit") as emit:
                records.native_event(SimpleNamespace(
                    event_type=SimpleNamespace(value="cb.scatter.end"),
                    session_id="private-session", timestamp=12.5, metadata=metadata,
                ))
            self.assertIs(emit.call_args_list[0].kwargs["ok"], expected)


class AdapterInstallation(unittest.TestCase):
    def test_loader_declines_changed_source_without_breaking_original_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "service_fixture.py"
            path.write_text("started = True\n", encoding="utf-8")
            initial = hashlib.sha256(b"started = False\n").hexdigest()
            original = importlib.machinery.SourceFileLoader("service_fixture", str(path))
            loader = VerifiedLoader(original, {"method": "overlay", "sha256": initial})
            spec = importlib.util.spec_from_file_location("service_fixture", path, loader=loader)
            module = importlib.util.module_from_spec(spec)
            with patch("adapters.runtime.status") as status:
                loader.exec_module(module)
            self.assertTrue(module.started)
            self.assertEqual(status.call_args.kwargs["reason"], "runtime_source_mismatch")

    def test_stage_records_mismatched_sources_and_does_not_modify_checkout(self):
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            checkout = home / "checkout"
            pins = checkout / "third_party/upstream/sources.tsv"
            pins.parent.mkdir(parents=True)
            pins.write_text("".join(f"{name}\t{value['commit']}\t{value['tree']}\n"
                                    for name, value in UPSTREAM.items()), encoding="utf-8")
            source = checkout / CATALOG[0].path
            source.parent.mkdir(parents=True)
            source.write_text("value = 42\n", encoding="utf-8")
            raw = home / "raw"
            raw.mkdir()
            (raw / "manifest.json").write_text('{}\n', encoding="utf-8")
            overlay = home / "overlay"
            plan = stage(checkout, raw, overlay)

            self.assertEqual(plan["observed_pins"], UPSTREAM)
            self.assertEqual(plan["adapters"][0]["verdict"], "unsupported")
            self.assertIn("digest", plan["adapters"][0]["reason"])
            self.assertEqual(source.read_text(encoding="utf-8"), "value = 42\n")
            self.assertEqual(json.loads((raw / "install-plan.json").read_text())["raw"], str(raw.resolve()))
            self.assertTrue((overlay / "sitecustomize.py").is_file())
            with self.assertRaisesRegex(ValueError, "already has an install plan"):
                stage(checkout, raw, overlay)
