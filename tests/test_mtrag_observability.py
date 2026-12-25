import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analyzer.mp_phases import mp_memory_activity
from analyzer.reader import mtrag_input_bindings


class MtragObservabilityTest(unittest.TestCase):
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
