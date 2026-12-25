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

    def add_operation(self, turn, p_block, d_block, *, publication_turn=None, decoder="d"):
        prefill_turn = turn if publication_turn is None else publication_turn
        remote, op = f"remote{prefill_turn}", f"op{turn}"
        publish = {"src": "p", "seq": 10 * prefill_turn + 4}
        submitted = {"src": decoder, "seq": 10 * turn + 2}
        done = {"src": decoder, "seq": 10 * turn + 4}
        ready = {"src": decoder, "seq": 10 * turn + 8}
        self.coverage["writers"].setdefault(decoder, {"complete": True})
        publication_bytes, receive_bytes = bytearray(), bytearray()
        for layer in LAYERS:
            for component in COMPONENTS:
                first_block = bytes([layer]) * (16 * ROW_BYTES)
                second_block = bytes([layer + (1 if component == "V" else 2)]) * (2 * ROW_BYTES)
                publication_bytes.extend(first_block + second_block)
                receive_bytes.extend(second_block)
        if publication_turn is None:
            self.assign("p", publish["seq"] - 3, p_block - 1)
            self.assign("p", publish["seq"] - 2, p_block)
            self.sample(PUBLISH, "p", f"prefill{prefill_turn}", remote, None, publish["seq"] - 1,
                        [p_block - 1, p_block], [p_block - 1, p_block], [0, 1], [16, 2], publication_bytes)
        self.assign(decoder, submitted["seq"] - 1, d_block)
        self.sample(RECEIVE, decoder, f"decode{turn}", remote, op, done["seq"] + 2,
                    [d_block], [p_block], [1], [2], receive_bytes)
        self.transfers.append({
            "op": op, "remote": remote, "decoder_actor": {"role": decoder, "worker": decoder},
            "delivery": "completed", "bytes": len(LAYERS) * len(COMPONENTS) * BLOCK_TOKENS * ROW_BYTES,
            "local_blocks": [[d_block]], "remote_blocks": [[p_block]],
            "published": publish, "completed": done, "submitted": submitted,
        })
        self.timelines.append({
            "operations": [op], "prefill_req": f"prefill{prefill_turn}", "decode_req": f"decode{turn}",
            "nixl_handoff": {
                "published_block_groups": [[p_block - 1, p_block]], "published_tokens": 18,
                "prompt_accounting": {"scheduler_ready": ready},
            },
        })

    def assign(self, src, seq, block, generation=1):
        self.placements.append({"event": "assign", "evidence": {"src": src, "seq": seq},
                                "slot": [src, block, generation]})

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
        self.assign("d", 17, 8, 2)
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

    def test_requires_sample_generation_to_match_a_native_assignment(self):
        self.rows[0]["slots"][0][2] = 99
        report, errors = self.check()
        self.assertEqual(report["operations"], [])
        self.assertIn("lacks a current native assignment", errors[0])
        self.rows[0]["slots"][0][2] = 1
        self.placements[-1]["evidence"]["src"] = "other"
        report, errors = self.check()
        self.assertEqual(report["operations"], [])
        self.assertIn("lacks a current native assignment", errors[0])

    def test_refuses_a_generation_reassigned_between_submit_and_capture(self):
        self.assign("d", 15, 8, 2)
        self.rows[1]["slots"][0][2] = 2
        report, errors = self.check()
        self.assertEqual(report["operations"], [])
        self.assertIn("lacks a current native assignment", errors[0])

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

    def test_rejects_a_cumulative_overflow_even_when_each_file_fits(self):
        budget = self.rows[0]["payload_bytes"]
        self.manifest["nixl_payload_max_bytes"] = budget
        report, errors = self.check()
        self.assertEqual(report["operations"], [])
        self.assertEqual(report["payload_inventory"], {
            "unique_files": 2, "observed_bytes": sum(row["payload_bytes"] for row in self.rows),
            "max_bytes": budget,
        })
        self.assertIn("exceeding", errors[0])

    def test_counts_a_shared_publication_once_across_two_decoders(self):
        self.add_operation(2, 7, 15, publication_turn=1, decoder="d1")
        budget = sum(row["payload_bytes"] for row in self.rows)
        self.manifest["nixl_payload_max_bytes"] = budget
        report, errors = self.check()
        self.assertEqual(errors, [])
        first, second = report["operations"]
        self.assertEqual(first["prefill_payload"], second["prefill_payload"])
        self.assertNotEqual(first["decoder_payload"], second["decoder_payload"])
        self.assertEqual(report["payload_inventory"], {
            "unique_files": 3, "observed_bytes": budget, "max_bytes": budget,
        })

    def test_rejects_duplicate_decoder_file_references_and_hardlinks(self):
        self.add_operation(2, 7, 15, publication_turn=1, decoder="d1")
        first_name = self.rows[1]["sample_ref"]
        second_name = self.rows[2]["sample_ref"]
        self.rows[2]["sample_ref"] = first_name
        report, errors = self.check()
        self.assertEqual(report["operations"], [])
        self.assertIn("Distinct tensor payload receipts reference the same file", errors[0])

        self.rows[2]["sample_ref"] = second_name
        alias = self.raw / second_name
        alias.unlink()
        alias.hardlink_to(self.raw / first_name)
        report, errors = self.check()
        self.assertEqual(report["operations"], [])
        self.assertIn("Distinct tensor payload receipts reference the same file", errors[0])
