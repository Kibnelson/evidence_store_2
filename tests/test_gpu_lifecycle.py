import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from adapters import gpu_lifecycle


class FakeSlots:
    device = "cuda:0"

    def __init__(self, values):
        self.values = values
        self.shape = (len(values),)

    def __getitem__(self, index):
        return FakeSlots(self.values[index])

    def detach(self):
        return self

    def cpu(self):
        return self

    def tolist(self):
        return self.values


class FakeCache:
    is_cuda = True
    dtype = "torch.bfloat16"
    shape = (8, 8, 16, 256)
    device = "cuda:0"

    def stride(self):
        return 32768, 4096, 256, 1

    def untyped_storage(self):
        return SimpleNamespace(nbytes=lambda: 524288, data_ptr=lambda: 123456)

    def storage_offset(self):
        return 0

    def element_size(self):
        return 2


class GpuLifecycleTests(unittest.TestCase):
    def setUp(self):
        config = SimpleNamespace(
            parallel_config=SimpleNamespace(
                distributed_executor_backend="uni", tensor_parallel_size=1,
                pipeline_parallel_size=1, data_parallel_size=1,
                prefill_context_parallel_size=1, decode_context_parallel_size=1,
            ),
            scheduler_config=SimpleNamespace(async_scheduling=False),
            model_config=SimpleNamespace(
                model="Qwen/Qwen3-4B-Instruct-2507", enforce_eager=True, dtype="torch.bfloat16",
            ),
            speculative_config=None,
        )
        self.pool = SimpleNamespace(_kvtrace_identity="pool-1", _kvtrace_generations={3: 7})
        block = SimpleNamespace(block_id=3, is_null=False, pool=lambda: self.pool, ref_cnt=1)
        self.pool.blocks = [None, None, None, block]
        manager = SimpleNamespace(
            block_pool=self.pool,
            get_blocks=lambda req: SimpleNamespace(blocks=([None, block],)),
        )
        self.engine = SimpleNamespace(vllm_config=config, scheduler=SimpleNamespace(kv_cache_manager=manager))
        self.runner = SimpleNamespace(
            vllm_config=config, extensible_kv_cache=None,
            kv_cache_config=SimpleNamespace(kv_cache_groups=[0], transfer_groups=[0]),
        )
        self.scheduler_output = SimpleNamespace(
            num_scheduled_tokens={"req-r2": 3}, total_num_scheduled_tokens=3,
            new_block_ids_to_zero=[], kv_cache_block_copies=[],
        )
        self.input = SimpleNamespace(
            num_tokens=3, req_ids=["req-r2"], query_start_loc_np=[0, 3], positions=FakeSlots([19, 20, 21]),
        )
        self.layer = SimpleNamespace(layer_name="model.layers.0.self_attn.attn", attn_type="decoder")
        self.log = []
        fake_event = SimpleNamespace(
            record=lambda stream: self.log.append(("record_event", stream)),
            synchronize=lambda: self.log.append(("sync_event",)),
        )
        cuda = SimpleNamespace(Event=lambda: fake_event, current_stream=lambda dev: f"stream:{dev}")
        self.enterContext(patch.dict(sys.modules, {"torch": SimpleNamespace(cuda=cuda)}))
        self.enterContext(patch.dict(os.environ, {"KVTRACE_GPU_WRITES": "1"}))
        self.enterContext(patch.object(gpu_lifecycle, "_engine", None))
        self.enterContext(patch.object(gpu_lifecycle, "_allocations", {}))
        self.enterContext(patch.object(gpu_lifecycle, "_buffers", {}))
        self.emit = self.enterContext(patch.object(
            gpu_lifecycle, "emit", side_effect=lambda event, **fields: self.log.append((event, fields)),
        ))
        gpu_lifecycle.bind_engine(self.engine)

    def _write(self):
        gpu_lifecycle.set_input_batch(self.input)
        ticket = gpu_lifecycle.before_model_write(self.layer, FakeCache(), FakeSlots([51, 52, 53, -1]))
        self.assertIsNotNone(ticket)
        self.log.append(("native_write",))
        gpu_lifecycle.model_write_enqueued(ticket)

    def test_native_model_write_pairs_enqueue_and_completion_for_exact_rows(self):
        with gpu_lifecycle.model_batch(self.runner, self.scheduler_output, False):
            self._write()
            self.assertNotIn(("sync_event",), self.log)
        self.assertEqual(
            [entry[0] for entry in self.log],
            ["device_kv_pool", "native_write", "record_event", "kv_write", "sync_event", "kv_write"],
        )
        enqueue, complete = self.log[3][1], self.log[5][1]
        self.assertEqual((enqueue["phase"], complete["phase"]), ("enqueued", "completed"))
        self.assertEqual(enqueue["op"], complete["op"])
        self.assertEqual(complete["placements"], [{"slot": ["pool-1", 3, 7], "row_ranges": [[3, 6]]}])
        self.assertEqual(complete["request_rows"], [
            {"req": "req-r2", "span": [19, 22], "slot": ["pool-1", 3, 7], "row_range": [3, 6]},
        ])
        self.assertEqual(complete["request_row_binding"], "native_batch_and_live_slot_mapping")

    def test_changed_slot_generation_does_not_establish_completed_model_write(self):
        with gpu_lifecycle.model_batch(self.runner, self.scheduler_output, False):
            self._write()
            self.pool._kvtrace_generations[3] = 8
        self.assertEqual(self.log[-1][0], "kv_write_unobserved")
        self.assertEqual(self.log[-1][1]["reason"], "model_write_slot_generation_changed")

    def test_sparse_write_keeps_actual_slots_and_marks_unbound_request_rows(self):
        self.input.positions = FakeSlots([16, 17, 18])
        with gpu_lifecycle.model_batch(self.runner, self.scheduler_output, False):
            self._write()
        complete = self.log[-1][1]
        self.assertEqual(complete["request_row_binding"], "unknown")
        self.assertNotIn("request_rows", complete)
        self.assertEqual(complete["placements"][0]["row_ranges"], [[3, 6]])

    def test_disabled_mode_makes_no_device_receipts(self):
        with patch.dict(os.environ, {"KVTRACE_GPU_WRITES": "0"}):
            with gpu_lifecycle.model_batch(self.runner, self.scheduler_output, False):
                self.assertIsNone(gpu_lifecycle.before_model_write(self.layer, FakeCache(), FakeSlots([51])))
        self.assertEqual(self.log, [])

    def test_block_zero_and_cow_are_labeled_invalidating_mutations(self):
        self.scheduler_output.new_block_ids_to_zero = [3]
        self.scheduler_output.kv_cache_block_copies = [SimpleNamespace(dst_block_id=3)]
        with gpu_lifecycle.model_batch(self.runner, self.scheduler_output, False):
            gpu_lifecycle.observe_block_mutations(self.scheduler_output)
        self.assertEqual([row[1]["kind"] for row in self.log], ["zero_on_allocate", "copy_on_write"])
        self.assertTrue(all(row[0] == "kv_mutation" and row[1]["byte_provenance"] == "unobserved"
                            and row[1]["slots"] == [["pool-1", 3, 7]] for row in self.log))


if __name__ == "__main__":
    unittest.main()
