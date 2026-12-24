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
            actions.complete.side_effect = [([1], seed), ([1], reuse)]
            actions.counters.side_effect = lambda _port, _path, names, _salt: dict.fromkeys(names, 0)
            actions.wait_for_chunks.side_effect = lambda _port, _path, before, _salt, chunks: dict.fromkeys(before, chunks)
            turn = {"token_ids": list(range(700)), "prompt_sha256": "fixture"}
            with (
                patch.object(probe, "load_turns", return_value=[turn]),
                patch.object(probe, "complete", actions.complete),
                patch.object(probe, "counters", actions.counters),
                patch.object(probe, "wait_for_chunks", actions.wait_for_chunks),
                patch.object(probe, "clear_local_prefixes", actions.clear_local_prefixes),
            ):
                probe.probe(args)
            receipt = json.loads((results / "shared-mp-probe/summary.json").read_text())
        return args, actions, receipt

    def test_memory_restore_uses_shared_l1_without_clearing_seed(self):
        args, actions, receipt = self.run_control("memory")
        self.assertEqual(receipt["l1_chunks_stored"], 2)
        self.assertIsNone(receipt["l2_chunks_loaded"])
        self.assertEqual(receipt["gpu_chunks_restored"], 2)
        self.assertEqual(actions.complete.call_args.args[0], args.decoder_port)
        actions.clear_local_prefixes.assert_not_called()

    def test_disk_restore_waits_for_l2_then_clears_decoder_and_shared_l1(self):
        args, actions, receipt = self.run_control("independent-l2")
        self.assertEqual(receipt["l2_chunks_stored"], 2)
        self.assertEqual(receipt["l2_chunks_loaded"], 2)
        self.assertEqual(receipt["gpu_chunks_restored"], 2)
        self.assertEqual(actions.clear_local_prefixes.call_args.args[:2],
                         (args.decoder_port, args.decoder_cache_port))
        self.assertEqual([call[0] for call in actions.mock_calls], [
            "counters", "complete", "wait_for_chunks", "clear_local_prefixes",
            "counters", "complete", "wait_for_chunks",
        ])


if __name__ == "__main__":
    unittest.main()
