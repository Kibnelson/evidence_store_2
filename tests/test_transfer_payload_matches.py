import unittest

from analyzer.transfer_payloads import _record_earlier_matches


def operation(request, submitted, received, *, writer="decoder-writer", count=1):
    return {
        "decoder_actor": {"role": "decode0", "worker": "decode0"},
        "decode_request": request,
        "decoder_submission": {"src": writer, "seq": submitted},
        "decoder_payload": {"src": writer, "seq": received, "ns": 1000 - received},
        "mismatches": [],
        "received_rows": [
            {"offset": offset, "row_sha256": "repeated", "slot": ["pool", received, 1]}
            for offset in range(count)
        ],
    }


class TransferPayloadMatchesTest(unittest.TestCase):
    def test_every_repeated_row_uses_the_same_earlier_operation(self):
        previous = operation("previous", 10, 12)
        current = operation("current", 14, 18, count=3)
        _record_earlier_matches({}, [current, previous])

        self.assertNotIn("earlier_fingerprint_match", previous["received_rows"][0])
        for row in current["received_rows"]:
            match = row["earlier_fingerprint_match"]
            self.assertEqual(match["request"], "previous")
            self.assertEqual(match["evidence"], previous["decoder_payload"])
            self.assertEqual(match["residency"], "unverified")

    def test_receive_after_submit_does_not_hide_a_previous_match(self):
        previous = operation("previous", 10, 12)
        overlapping = operation("overlapping", 13, 18)
        current = operation("current", 16, 20)
        _record_earlier_matches({}, [previous, overlapping, current])

        self.assertEqual(current["received_rows"][0]["earlier_fingerprint_match"]["request"], "previous")

    def test_no_match_from_another_writer_or_receipt_at_submit(self):
        other = operation("other", 2, 4, writer="restarted-decoder-writer")
        late = operation("late", 6, 12)
        current = operation("current", 12, 15)
        _record_earlier_matches({}, [other, late, current])

        self.assertNotIn("earlier_fingerprint_match", late["received_rows"][0])
        self.assertNotIn("earlier_fingerprint_match", current["received_rows"][0])
