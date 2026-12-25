import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analyzer.mp_phases import mp_memory_activity
from analyzer.mtrag_routing import check_mtrag_routing
from analyzer.reader import mtrag_input_bindings


class MtragObservabilityTest(unittest.TestCase):
    def routing_fixture(self, policy, decoders):
        rounds = list(range(510, 510 + len(decoders)))
        manifest = {
            "routing": policy, "case": "mtrag", "decoders": 3, "expected_request_count": len(rounds),
            "mtrag_workload": {"rounds": rounds, "fixture_sha256": "fixture",
                               "conversation_id": "thread",
                               "expected_request_count": len(rounds)},
        }
        inputs = {"fixture_sha256": "fixture", "conversation_id": "thread", "routing_policy": policy,
                  "bindings": []}
        timelines = []
        for seq, (number, decoder) in enumerate(zip(rounds, decoders), 1):
            followup = policy == "affinity" and seq > 1
            inputs["bindings"].append({
                "round": number, "decode_request": f"d{seq}", "status": "exact_response_id_and_prompt_tokens",
                "response_id": f"response-{seq}",
                "routing": {"policy": policy, "decoder": decoder, "response_id": f"response-{seq}",
                            "ingress": "single_decoder" if followup else "round_robin",
                            "router_port": 18810 if followup else 18780, "verified": True},
            })
            timelines.append({
                "decode_req": f"d{seq}", "decoder_actor": {"role": decoder, "worker": decoder},
                "input_arrays_match": True, "prefill_input": {"src": "p", "seq": 2 * seq},
            })
        return manifest, inputs, timelines

    def test_mtrag_affinity_follows_the_first_native_decoder(self):
        manifest, inputs, timelines = self.routing_fixture("affinity", ["decode2"] * 5)
        result = check_mtrag_routing(manifest, inputs, timelines)
        self.assertEqual(result["status"], "verified")
        self.assertEqual(result["first_decoder"], "decode2")
        timelines[-1]["decoder_actor"] = {"role": "decode0", "worker": "decode0"}
        inconsistent = check_mtrag_routing(manifest, inputs, timelines)
        self.assertIn("inconsistent router and native decoder evidence", inconsistent["errors"][0])
        inputs["bindings"][-1]["routing"]["decoder"] = "decode0"
        result = check_mtrag_routing(manifest, inputs, timelines)
        self.assertEqual(result["status"], "unverified")
        self.assertIn("Affinity changed the decoder after the first turn.", result["errors"])

    def test_mtrag_round_robin_requires_native_cycle_and_turn_order(self):
        order = ["decode1", "decode0", "decode2", "decode1", "decode0"]
        manifest, inputs, timelines = self.routing_fixture("round_robin", order)
        self.assertEqual(check_mtrag_routing(manifest, inputs, timelines)["status"], "verified")
        timelines[-1]["prefill_input"]["seq"] = 1
        result = check_mtrag_routing(manifest, inputs, timelines)
        self.assertIn("Native prefill input order differs from the frozen conversation.", result["errors"])
        timelines[-1]["prefill_input"]["seq"] = 10
        timelines[-1]["decoder_actor"] = {"role": "decode2", "worker": "decode2"}
        inputs["bindings"][-1]["routing"]["decoder"] = "decode2"
        result = check_mtrag_routing(manifest, inputs, timelines)
        self.assertIn("The observed round-robin decoder sequence did not cycle through the workers.", result["errors"])

    def test_mtrag_routing_requires_an_exact_workload_and_request_binding(self):
        manifest, inputs, timelines = self.routing_fixture("affinity", ["decode0"] * 5)
        inputs["fixture_sha256"] = "other"
        result = check_mtrag_routing(manifest, inputs, timelines)
        self.assertEqual(result["status"], "unverified")
        inputs["fixture_sha256"] = "fixture"
        inputs["bindings"][0]["status"] = "unresolved"
        result = check_mtrag_routing(manifest, inputs, timelines)
        self.assertEqual(result["status"], "unverified")
        del manifest["mtrag_workload"]
        self.assertIsNone(check_mtrag_routing(manifest, inputs, timelines))

    def test_text_uses_response_identity_and_exact_tokens(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            prompt = [42, 43]
            digest = hashlib.sha256(b"[42,43]").hexdigest()
            (root / "mtrag-inputs.json").write_text(json.dumps({"requests": [
                {"round": 238, "response_id": "chatcmpl-238", "prompt_sha256": digest,
                 "messages": [{"role": "user", "content": "frozen input"}]},
            ]}))
            writers = {"d": {"role": "decode1"}, "p": {"role": "prefill"}}
            rows = [
                {"event": "input", "src": "p", "external_req_id": "chatcmpl-238", "req": "p1", "tokens": prompt},
                {"event": "input", "src": "d", "external_req_id": "chatcmpl-238", "req": "d1", "tokens": prompt},
            ]
            matches = mtrag_input_bindings(root, rows, writers)["bindings"]
            self.assertEqual(matches[0]["decode_request"], "d1")
            rows[1]["tokens"] = [43, 42]
            self.assertEqual(mtrag_input_bindings(root, rows, writers)["bindings"][0]["status"], "unresolved")

    def test_native_phase_samples_link_by_transfer_even_across_batches(self):
        def native(sequence, event, payload):
            return {"src": "cache", "seq": sequence, "ns": sequence, "sid": "r1",
                    "native_type": event, "payload": payload}

        identity = {"transfer_key": "copy", "engine_id": 7, "device": "cuda:0", "model_name": "m"}
        rows = [
            native(1, "l1.write.reserved", {"keys": ["key"]}),
            native(2, "mp.store.start", identity),
            native(3, "mp.transfer.phase_samples", {
                "ended_transfer_key": "other", "samples": [[0, 1, 0, 0.5, 32, "copy", 10, 11]],
            }),
            native(4, "mp.store.end", {**identity, "stored_count": 1, "total_bytes": 32}),
            native(5, "mp.transfer.phase_samples", {
                "ended_transfer_key": "copy", "samples": [[1, 1, 0, 0.4, 32, "copy", 11, 12]],
            }),
        ]
        records = mp_memory_activity(rows)
        copy, orphan = records["mp_copy_phases"]
        self.assertTrue(copy["phase_batch_closed"])
        self.assertEqual([sample["phase"] for sample in copy["phase_samples"]], ["kernel", "staging"])
        self.assertFalse(copy["section_bytes_are_additive"])
        self.assertEqual(copy["native_end"]["total_bytes"], 32)
        self.assertFalse(orphan["phase_batch_closed"])
        self.assertEqual(records["storage_controller_events"][0]["type"], "l1.write.reserved")
