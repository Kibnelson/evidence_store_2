from time import perf_counter
from types import SimpleNamespace as Obj
import unittest
from unittest.mock import Mock, patch

from adapters import live_samples


class PackedCache:
    shape = (64, 8, 16, 256)
    is_cuda = True

    def __getitem__(self, key):
        block, heads, rows, values = key
        assert heads == values == slice(None)
        return PackedPage(block, list(range(16))[rows])


class PackedPage:
    def __init__(self, block, rows):
        self.block, self.rows = block, rows

    def transpose(self, left, right):
        assert (left, right) == (0, 1)
        self.transposed = True
        return self

    def split(self, length, *, dim):
        assert (length, dim, self.transposed) == (128, -1, True)
        return (self.block, self.rows, "K"), (self.block, self.rows, "V")


class LiveSampleTests(unittest.TestCase):
    def setUp(self):
        config = Obj(
            model_config=Obj(model="Qwen/Qwen3-4B-Instruct-2507"),
            scheduler_config=Obj(async_scheduling=False, max_num_seqs=1),
            parallel_config=Obj(distributed_executor_backend="uni", tensor_parallel_size=1,
                                pipeline_parallel_size=1, data_parallel_size=1,
                                prefill_context_parallel_size=1, decode_context_parallel_size=1),
        )
        blocks = [Obj(block_id=i, pool=None, ref_cnt=1, is_null=False) for i in range(64)]
        self.pool = Obj(blocks=blocks, cached_block_hash_to_block=Mock(),
                        _kvtrace_identity="pool1", _kvtrace_generations={i: 1 for i in range(1, 64)})
        self.pool.cached_block_hash_to_block.contain.side_effect = (
            lambda key, block_id: key == b"R1-index" and block_id == 63
        )
        manager = Obj(block_pool=self.pool, get_blocks=lambda req: Obj(blocks=[blocks[1:49]]))
        self.engine = Obj(vllm_config=config, scheduler=Obj(kv_cache_manager=manager))
        self.worker = Obj(
            vllm_config=config, backend_name="FLASH_ATTN", tp_rank=0, block_size=16,
            _physical_blocks_per_logical_kv_block=1, use_host_buffer=False,
            _mixed_mem_types=False, _has_mamba=False, use_mla=False, engine_id="engine",
            enable_permute_local_kv=False, enable_heterogeneous_attn_post_process=False,
            device_kv_caches={live_samples.LAYER_NAME: PackedCache()},
            kv_cache_config=Obj(transfer_groups=[object()]),
        )
        self.r1 = Obj(request_id="R1", prompt_token_ids=live_samples.R1)
        self.r2 = Obj(request_id="R2", prompt_token_ids=live_samples.R2)
        self.events = []

        def capture(**record):
            self.assertEqual(record.pop("verify_generation")(), record["slot"][2])
            self.events.append(record)

        patches = (
            patch.dict("os.environ", KVTRACE_TENSOR_SAMPLES="1", KVTRACE_ROLE="decode0"),
            patch.object(live_samples, "_live", None),
            patch.object(live_samples.tensor_samples, "capture_rows", side_effect=capture),
            patch.object(live_samples.tensor_samples, "record_unsampled",
                         side_effect=lambda **fields: self.events.append(fields)),
        )
        for patcher in patches:
            patcher.start()
            self.addCleanup(patcher.stop)
        live_samples.register_worker(self.worker)
        live_samples.engine_input(self.engine, self.r1)
        live_samples.engine_input(self.engine, self.r2)

    def index_r1(self):
        live_samples.indexed_span(self.pool, self.pool.blocks[63], self.r1, 0, 256, 272,
                                  b"R1-index", ["pool1", 63, 1])

    def read_r2(self):
        live_samples.before_read(self.worker, "R2", "P-R2", [list(range(17, 49))], [list(range(17, 49))],
                                 region_indexed=False, operation="nixl-op")

    def test_sample_stage_identity_and_shifted_offsets_are_bound_to_native_slots(self):
        self.index_r1()
        self.read_r2()
        live_samples.after_receive(self.worker, set(), set())
        self.assertEqual([event["phase"] for event in self.events], ["d_before"])
        live_samples.after_receive(self.worker, {"R2"}, set())
        self.assertEqual([event["phase"] for event in self.events], ["d_before", "d_after"])
        before, after = self.events
        self.assertEqual((before["req"], after["req"]), ("R1", "R2"))
        self.assertEqual((before["remote"], after["remote"]), ("P-R2", "P-R2"))
        self.assertEqual((before["operation"], after["operation"]), ("nixl-op", "nixl-op"))
        self.assertEqual(before["k_rows"], (63, list(range(8)), "K"))
        self.assertEqual(before["v_rows"], (63, list(range(8)), "V"))
        self.assertEqual(after["k_rows"], (17, list(range(8, 16)), "K"))
        self.assertEqual(after["v_rows"], (17, list(range(8, 16)), "V"))

    def test_live_producer_lease_uses_the_published_target_block(self):
        live_samples.prefill_target(Obj(engine_id="engine"), self.r2, {
            "do_remote_prefill": True, "remote_request_id": "R2", "remote_engine_id": "engine",
            "remote_num_tokens": 768, "remote_block_ids": [list(range(1, 49))],
        }, True)
        target, = self.events
        self.assertEqual(target["phase"], "p_target")
        self.assertEqual(target["span"], (264, 272))
        self.assertEqual(target["slot"], ["pool1", 17, 1])
        self.assertEqual(target["k_rows"], (17, list(range(8, 16)), "K"))

    def test_missing_index_or_reused_generation_stays_unknown(self):
        self.read_r2()
        self.assertEqual(self.events.pop()["reason"], "earlier_decoder_slot_unobserved")
        live_samples.after_receive(self.worker, {"R2"}, {"R2"})
        self.assertEqual(self.events.pop()["reason"], "decoder_receive_or_slot_generation_unverified")
        self.index_r1()
        self.pool._kvtrace_generations[63] += 1
        self.read_r2()
        self.assertEqual(self.events.pop()["reason"], "earlier_decoder_slot_generation_or_index_changed")

    def _payload_worker(self):
        state = patch.object(live_samples, "_live", None)
        state.start()
        self.addCleanup(state.stop)
        self.engine.vllm_config.scheduler_config.max_num_seqs = 8
        names = live_samples.nixl_payload.LAYER_NAMES
        self.worker.region_names = names
        self.worker.region_members = [(name,) for name in names]
        self.worker.device_kv_caches = dict.fromkeys(names, PackedCache())
        live_samples.register_worker(self.worker)

    def test_full_payload_tracks_suffix_and_padding_without_d_before(self):
        with (patch.dict("os.environ", KVTRACE_TENSOR_SAMPLES="0", KVTRACE_NIXL_PAYLOAD="1"),
              patch.object(live_samples.nixl_payload, "capture") as copy):
            self._payload_worker()
            request = Obj(request_id="d", num_prompt_tokens=33)
            live_samples.engine_input(self.engine, request)
            self.worker._recving_metadata = {"d": Obj(remote=Obj(
                request_id="p", num_tokens=33, block_ids=[[10, 14, 19]],
            ))}
            layers = list(range(36))
            pairs = Obj(local=layers, remote=layers, group=[0] * len(layers))
            info = Obj(remote_block_size=16, remote_physical_blocks_per_logical=1, remote_tp_size=1,
                       remote_dcp_size=1)
            live_samples.payload_receive_plan(
                self.worker, "d", "p", [[2, 3]], [[14, 19]], pairs, info,
                by_region=False, awaiting=True, operation="op", remote_rank=0,
            )
            copy.assert_not_called()
            live_samples.after_receive(self.worker, {"d"}, set())
            copy.assert_called_once()
            receipt, caches, verified = copy.call_args.args
            self.assertTrue(verified())
            self.assertEqual(len(caches), 36)
            self.assertEqual(receipt["req"], "d")
            self.assertEqual(receipt["operation"], "op")
            self.assertEqual(receipt["block_ids"], [2, 3])
            self.assertEqual(receipt["source_block_ordinals"], [1, 2])
            self.assertEqual(receipt["valid_rows_by_block"], [16, 1])
            self.assertEqual(receipt["padding_rows_by_block"], [0, 15])

    def test_full_payload_records_producer_publication_under_lease(self):
        with (patch.dict("os.environ", KVTRACE_TENSOR_SAMPLES="0", KVTRACE_NIXL_PAYLOAD="1"),
              patch.object(live_samples.nixl_payload, "capture") as copy):
            self._payload_worker()
            request = Obj(request_id="p", num_prompt_tokens=34)
            live_samples.engine_input(self.engine, request)
            expiry = perf_counter() + 30
            scheduler = Obj(engine_id="engine", _reqs_need_send={"p": expiry})
            live_samples.prefill_target(scheduler, request, {
                "do_remote_prefill": True, "remote_request_id": "p", "remote_engine_id": "engine",
                "remote_num_tokens": 33, "remote_block_ids": [[1, 2, 3]], "remote_blocks_expiry_time": expiry,
            }, True)
            receipt, caches, verified = copy.call_args.args
            self.assertTrue(verified())
            scheduler._reqs_need_send.clear()
            self.assertFalse(verified())
            self.assertEqual(len(caches), 36)
            self.assertEqual(receipt["capture_stage"], "prefill_native_publication")
            self.assertIsNone(receipt["operation"])
            self.assertEqual(receipt["valid_rows_by_block"], [16, 16, 1])
