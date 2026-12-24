import argparse
import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import upstream_pd_mp_l2_probe as probe


class SharedMPControlTests(unittest.TestCase):
    def test_completion_links_the_native_single_prompt_id(self):
        ids = [4, 5]
        reply = {
            "id": "cmpl-es2-mp-probe-stable",
            "choices": [{"prompt_token_ids": ids, "token_ids": [7] * probe.OUTPUT_TOKENS}],
            "usage": {"prompt_tokens": len(ids)},
            "kv_transfer_params": {"cached_token_stats": {}},
        }
        with patch.object(probe, "token_hex", return_value="stable"), patch.object(
            probe, "request_json", return_value=reply,
        ) as request:
            _, _, external = probe.complete(18782, Path("seed.json"), ids, "salt")
        self.assertEqual(external, "cmpl-es2-mp-probe-stable-0")
        self.assertEqual(request.call_args.kwargs["payload"]["request_id"], "es2-mp-probe-stable")

    def test_warm_touch_receipt_rejects_additional_filesystem_payload(self):
        salt = "seed-salt"
        stats = {"num_vllm_cached_tokens": 640, "num_lmcache_extra_cached_tokens": 0}

        def samples(file_chunks):
            return (
                f'{probe.L2_LOADED}{{cache_salt="{salt}"}} {file_chunks}\n'
                f'{probe.GPU_LOADED}{{cache_salt="{salt}"}} 2\n'
            )

        with TemporaryDirectory() as directory, patch.object(
            probe, "fetch_metrics", side_effect=[samples(2), samples(3)],
        ), patch.object(probe, "cache_drained", return_value=True), patch.object(
            probe, "complete", return_value=([1], stats, "cmpl-touch-0"),
        ):
            with self.assertRaisesRegex(ValueError, "did not stay local"):
                probe.metadata_touch(
                    argparse.Namespace(prefill_cache_port=1, prefill_port=2),
                    Path(directory), [0] * 702, salt, 2, [1],
                )

    def run_control(self, storage_mode):
        disk = storage_mode == "independent-l2"
        with TemporaryDirectory() as directory:
            results = Path(directory)
            adapter = {"base_path": "/fixture/cache"} if disk else None
            (results / "storage.json").write_text(json.dumps({
                "mode": storage_mode, "mp_layout": "shared",
                "adapters": {"prefill": adapter, "decode0": adapter},
            }))
            args = argparse.Namespace(
                results=results, manifest=results / "manifest.json", storage_mode=storage_mode,
                shared_mp=True, prefill_port=18782, decoder_port=18789,
                prefill_cache_port=18786, decoder_cache_port=18786,
            )
            seed = {"num_vllm_cached_tokens": 0, "num_lmcache_cached_tokens": 0}
            reuse = {"num_vllm_cached_tokens": 0, "num_lmcache_extra_cached_tokens": 512}
            actions = Mock()
            actions.complete.side_effect = [
                ([1], seed, "cmpl-seed-0"), ([1], reuse, "cmpl-reuse-0"),
            ]
            actions.clear_local_prefixes.return_value = {"l1_used_bytes": 0, "gpu_prefix_reset": True}
            actions.metadata_touch.return_value = {"external_req_id": "cmpl-touch-0",
                                                   "l2_chunks_loaded": 0, "gpu_chunks_restored": 0}
            actions.counters.side_effect = lambda _port, _path, names, _salt: dict.fromkeys(names, 0)
            actions.wait_for_chunks.side_effect = lambda _port, _path, before, _salt, chunks: dict.fromkeys(before, chunks)
            turn = {"token_ids": list(range(700)), "prompt_sha256": "fixture"}
            with (
                patch.object(probe, "load_turns", return_value=[turn]),
                patch.object(probe, "complete", actions.complete),
                patch.object(probe, "counters", actions.counters),
                patch.object(probe, "wait_for_chunks", actions.wait_for_chunks),
                patch.object(probe, "clear_local_prefixes", actions.clear_local_prefixes),
                patch.object(probe, "metadata_touch", actions.metadata_touch),
            ):
                probe.probe(args)
            receipt = json.loads((results / "shared-mp-probe/summary.json").read_text())
        return args, actions, receipt

    def test_memory_restore_uses_shared_l1_without_clearing_seed(self):
        args, actions, receipt = self.run_control("memory")
        self.assertEqual(receipt["l1_chunks_stored"], 2)
        self.assertIsNone(receipt["l2_chunks_loaded"])
        self.assertEqual(receipt["gpu_chunks_restored"], 2)
        self.assertEqual(receipt["reuse_external_req_id"], "cmpl-reuse-0")
        self.assertEqual(actions.complete.call_args.args[0], args.decoder_port)
        actions.clear_local_prefixes.assert_not_called()
        actions.metadata_touch.assert_not_called()

    def test_disk_restore_waits_for_l2_then_clears_decoder_and_shared_l1(self):
        args, actions, receipt = self.run_control("independent-l2")
        self.assertEqual(receipt["l2_chunks_stored"], 2)
        self.assertEqual(receipt["l2_chunks_loaded"], 2)
        self.assertEqual(receipt["gpu_chunks_restored"], 2)
        self.assertEqual(receipt["pre_restore_clear"], {"l1_used_bytes": 0, "gpu_prefix_reset": True})
        self.assertEqual(receipt["metadata_touch"]["external_req_id"], "cmpl-touch-0")
        self.assertEqual(actions.clear_local_prefixes.call_args.args[:2],
                         (args.decoder_port, args.decoder_cache_port))
        self.assertEqual([call[0] for call in actions.mock_calls], [
            "counters", "complete", "wait_for_chunks", "clear_local_prefixes",
            "counters", "complete", "wait_for_chunks", "metadata_touch",
        ])


if __name__ == "__main__":
    unittest.main()
