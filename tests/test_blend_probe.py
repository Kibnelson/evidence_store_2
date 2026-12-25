import argparse
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import upstream_pd_mp_blend_probe as probe
import upstream_pd_mp_l2_probe as complete_api


class BlendProbeCompatibilityTests(unittest.TestCase):
    def test_existing_seed_and_reference_use_the_completion_receipt(self):
        with TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / "blend.json").write_text('{"recompute_ratio": 0.15}\n')
            config = argparse.Namespace(
                results=root, manifest=root / "manifest", mode="blend", reset_gpu_prefix=False,
                prefill_port=1, router_port=2, prefill_cache_port=3, decoder_ports=[4, 5, 6],
            )
            requests = []

            def reply(_port, _endpoint, evidence, *, payload, **kwargs):
                requests.append(evidence.name)
                return {
                    "id": "cmpl-" + payload.get("request_id", "routed"),
                    "choices": [{"prompt_token_ids": payload["prompt"],
                                 "token_ids": [7] * probe.OUTPUT_TOKENS}],
                    "usage": {"prompt_tokens": len(payload["prompt"])},
                    "kv_transfer_params": {"cached_token_stats": {
                        "num_vllm_cached_tokens": 0, "num_lmcache_cached_tokens": 0,
                    }},
                }

            def scrape(_port, evidence):
                return evidence.name

            def counter(payload, name, *, salt=None):
                return {
                    ("seed-after.prom", probe.WRITTEN_CHUNKS): 2,
                    ("reuse-after.prom", probe.SHIFTED_CHUNKS): 1,
                }.get((payload, name), 0)

            event = {"prefix_tokens": 256, "matched_spans": [[336, 592]], "matched_tokens": 256,
                     "selected_matched_tokens": 38, "recomputed_tokens_after_check_layer": 228,
                     "layers": 36, "check_layer": 1}
            basic = {"transfers": 0, "bytes": 0, "failures": 0}
            native = {"ttft_samples": 1, "ttft_seconds_sum": 0.1,
                      "local_prefix_tokens": 256, "external_prefix_tokens": 0}
            with (
                patch.object(probe, "load_turns", return_value=[{"token_ids": list(range(702))}]),
                patch.object(complete_api, "request_json", side_effect=reply),
                patch.object(probe, "request_json", side_effect=reply),
                patch.object(probe, "scrape", side_effect=scrape),
                patch.object(probe, "counter", side_effect=counter),
                patch.object(probe, "counter_deltas", return_value=native),
                patch.object(probe, "events_since", side_effect=[[event], []]),
                patch.object(probe, "decoder_counters", side_effect=[
                    [basic, basic, basic], [{**basic, "transfers": 1, "bytes": 4096}, basic, basic],
                ]),
            ):
                probe.probe(config)
            receipt = json.loads((root / "blend-probe/summary.json").read_text())
        self.assertEqual(requests, ["seed.json", "reuse.json", "full-prefill-reference.json"])
        self.assertTrue(receipt["reference_output_token_ids_match"])
