from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from analyzer.mp_evidence import QWEN_MODEL, QWEN_REVISION
from analyzer.transfer_payloads import (
    BLOCK_TOKENS, COMPONENTS, FILE_ORDER, LAYERS, PUBLISH, RECEIVE, ROW_BYTES,
    check_payload_capture,
)


class TransferPayloadTest(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.raw = Path(directory.name).resolve()
        (self.raw / "payloads").mkdir()
        self.manifest = {
            "case": "mtrag", "nixl_payload_capture": True, "nixl_payload_max_bytes": 16 * 1024**2,
            "model": QWEN_MODEL, "model_revision": QWEN_REVISION, "tensor_parallel_size": 1, "decoders": 3,
            "gpu_block_tokens": 16, "kv_format": "BF16",
        }
        self.coverage = {"writers": {"p": {"complete": True}, "d": {"complete": True}}}
        self.rows = []
        self.timelines = []
        self.transfers = []
        self.placements = []
        self.add_operation(1, 7, 8)

    def add_operation(self, turn, p_block, d_block):
        remote, op = f"remote{turn}", f"op{turn}"
        publish = {"src": "p", "seq": 4 * turn + 1}
        done = {"src": "d", "seq": 4 * turn + 1}
        ready = {"src": "d", "seq": 4 * turn + 3}
        publication_bytes, receive_bytes = bytearray(), bytearray()
        for layer in LAYERS:
            for component in COMPONENTS:
                first_block = bytes([layer]) * (16 * ROW_BYTES)
                second_block = bytes([layer + (1 if component == "V" else 2)]) * (2 * ROW_BYTES)
                publication_bytes.extend(first_block + second_block)
                receive_bytes.extend(second_block)
        self.sample(PUBLISH, "p", f"prefill{turn}", remote, None, publish["seq"] - 1,
                    [p_block - 1, p_block], [p_block - 1, p_block], [0, 1], [16, 2], publication_bytes)
        self.sample(RECEIVE, "d", f"decode{turn}", remote, op, done["seq"] + 1,
                    [d_block], [p_block], [1], [2], receive_bytes)
        self.transfers.append({
            "op": op, "remote": remote, "decoder_actor": {"role": "decode0", "worker": "decode0"},
            "delivery": "completed", "bytes": len(LAYERS) * len(COMPONENTS) * BLOCK_TOKENS * ROW_BYTES,
            "local_blocks": [[d_block]], "remote_blocks": [[p_block]],
            "published": publish, "completed": done, "submitted": {"src": "d", "seq": 4 * turn},
        })
        self.timelines.append({
            "operations": [op], "prefill_req": f"prefill{turn}", "decode_req": f"decode{turn}",
            "nixl_handoff": {
                "published_block_groups": [[p_block - 1, p_block]], "published_tokens": 18,
                "prompt_accounting": {"scheduler_ready": ready},
            },
        })

    def sample(self, stage, src, req, remote, op, seq, blocks, source, ordinals, counts, data):
        name = f"payloads/{req}.bf16"
        (self.raw / name).write_bytes(data)
        self.rows.append({
            "event": "tensor_payload", "capture_stage": stage, "state": "present", "src": src, "seq": seq,
            "ns": 1000 + seq, "req": req, "remote": remote, "operation": op, "publication_tokens": 18,
            "block_ids": blocks, "source_block_ids": source, "source_block_ordinals": ordinals,
            "valid_rows_by_block": counts, "padding_rows_by_block": [16 - count for count in counts],
            "slots": [[src, block, 1] for block in blocks], "layers": LAYERS, "format": "BF16",
            "row_bytes": ROW_BYTES, "file_order": FILE_ORDER, "payload_bytes": len(data), "sample_ref": name,
            "rank": 0, "heads": 8, "head_dim": 128, "byte_order": "little", "block_tokens": 16,
            "write_complete": True, "generation_verified": True,
        })

    def check(self):
        return check_payload_capture(
            self.raw, self.manifest, self.rows, self.coverage,
            {"nixl": {"transfers": self.transfers}, "placement_records": self.placements}, self.timelines,
        )

    def test_aligns_partial_transfer_and_tracks_earlier_matches_without_residency(self):
        self.add_operation(2, 9, 10)
        report, errors = self.check()
        self.assertEqual(errors, [])
        self.assertIsNone(report["measured_avoidable_bytes"])
        first, second = report["operations"]
        self.assertEqual(first["tested_rows_per_component_per_layer"], 2)
        self.assertEqual(first["equal_component_layer_rows"], 144)
        self.assertEqual(first["transport_bytes"], 16 * 36 * 2 * ROW_BYTES)
        self.assertEqual(first["valid_payload_bytes"], 2 * 36 * 2 * ROW_BYTES)
        self.assertEqual(second["received_rows"][0]["offset"], 16)
        self.assertEqual(second["received_rows"][0]["earlier_fingerprint_match"]["request"], "decode1")

    def test_reassignment_invalidates_an_earlier_identical_row(self):
        self.add_operation(2, 9, 10)
        self.placements.append({"event": "assign", "evidence": {"src": "d", "seq": 7}, "slot": ["d", 8, 2]})
        report, errors = self.check()
        self.assertEqual(errors, [])
        match = report["operations"][1]["received_rows"][0]["earlier_fingerprint_match"]
        self.assertEqual(match["residency"], "earlier_value_invalidated")

    def test_reports_modified_component_row(self):
        path = self.raw / self.rows[1]["sample_ref"]
        with path.open("r+b") as stream:
            stream.seek(2 * ROW_BYTES + ROW_BYTES)
            stream.write(b"\xff")
        report, errors = self.check()
        self.assertTrue(errors)
        self.assertEqual(report["operations"][0]["mismatches"], [
            {"layer": 0, "component": "V", "published_block_ordinal": 1, "rows": [17]},
        ])

    def test_refuses_stale_geometry_and_late_payload(self):
        d = self.rows[1]
        d["seq"] += 2
        report, errors = self.check()
        self.assertFalse(report["operations"])
        self.assertIn("do not bracket", errors[0])
        d["seq"] -= 2
        d["source_block_ordinals"] = [0]
        report, errors = self.check()
        self.assertFalse(report["operations"])
        self.assertIn("inconsistent payload", errors[0])
