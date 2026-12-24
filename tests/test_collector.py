import json
import multiprocessing
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import collector
from schema import validate_record


class WriterTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.raw = Path(temporary.name).resolve()
        (self.raw / "manifest.json").write_text('{"schema":"1.0","run":"test"}')
        (self.raw / "health").mkdir()

    def test_close_and_common_sequence_across_streams(self):
        writer = collector.Writer(self.raw, "prefill", "prefill", 8)
        try:
            self.assertTrue(writer.emit("input", "requests", {"req": "p1", "tokens": [2, 7]}))
            self.assertTrue(writer.emit("publish", "events", {"req": "p1", "remote": "u1"}))
        finally:
            writer.close()
        records = [
            json.loads((writer.directory / f"{stream}.jsonl").read_text())
            for stream in ("requests", "events")
        ]
        for record in records:
            validate_record(record)
        self.assertEqual([record["seq"] for record in records], [1, 2])
        self.assertLessEqual(records[0]["ns"], records[1]["ns"])
        health = json.loads(writer.health.read_text())
        self.assertTrue(health["closed"])
        self.assertEqual((health["seq"], health["written"], health["dropped"]), (2, 2, 0))

    def test_queue_loss_reserves_a_sequence(self):
        writer = collector.Writer(self.raw, "prefill", None, 1)
        entered, release = threading.Event(), threading.Event()
        dumps = json.dumps

        def blocking_encode(data, *args, **kwargs):
            if data.get("event") == "slow":
                entered.set()
                if not release.wait(5):
                    raise ValueError("Writer test timed out")
            return dumps(data, *args, **kwargs)

        with patch.object(collector.json, "dumps", blocking_encode):
            try:
                self.assertTrue(writer.emit("slow", "events", {}))
                self.assertTrue(entered.wait(5))
                self.assertTrue(writer.emit("pending", "events", {}))
                self.assertFalse(writer.emit("lost", "events", {}))
            finally:
                release.set()
                writer.close()
        health = json.loads(writer.health.read_text())
        self.assertEqual((health["seq"], health["written"], health["dropped"]), (3, 2, 1))

    def test_nonserializable_observation_marks_loss(self):
        writer = collector.Writer(self.raw, "prefill", None, 8)
        try:
            writer.emit("invalid", "events", {"value": object()})
            writer.emit("valid", "events", {})
        finally:
            writer.close()
        health = json.loads(writer.health.read_text())
        self.assertEqual((health["seq"], health["written"], health["write_errors"]), (2, 1, 1))

    @unittest.skipUnless("fork" in multiprocessing.get_all_start_methods(), "requires fork")
    def test_forked_multiprocessing_child_closes_its_writer(self):
        with patch.dict("os.environ", {"KVTRACE_DIR": str(self.raw), "KVTRACE_ROLE": "decode0"}):
            process = multiprocessing.get_context("fork").Process(
                target=collector.emit, args=("ready",), kwargs={"req": "d1"})
            process.start()
            process.join(10)
        if process.is_alive():
            process.terminate()
            process.join()
            self.fail("Trace subprocess did not exit")
        self.assertEqual(process.exitcode, 0)
        [receipt] = (self.raw / "health").glob("*.json")
        health = json.loads(receipt.read_text())
        self.assertTrue(health["closed"])
        self.assertEqual((health["seq"], health["written"]), (1, 1))


if __name__ == "__main__":
    unittest.main()
