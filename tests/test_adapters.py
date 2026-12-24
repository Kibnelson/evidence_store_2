import hashlib
import importlib.machinery
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from adapters import records
from adapters.catalog import CATALOG, UPSTREAM
from adapters.runtime import VerifiedLoader
from installer.__main__ import stage


class AdapterReceipts(unittest.TestCase):
    def test_nixl_completions_use_exact_operation_and_native_telemetry(self):
        worker = SimpleNamespace(tp_rank=0)
        with patch.object(records, "emit") as emit:
            records.nixl_submission(worker, 18, "decode", "remote", [[9]], [[41]], 0, [20, 21], [500, 501])
            records.nixl_done(worker, 18, "decode", True, SimpleNamespace(totalBytes=1024, descCount=2))
            records.nixl_done(worker, 18, "decode", True)

        submit, descriptors, done = [call.kwargs for call in emit.call_args_list]
        self.assertEqual(submit["op"], descriptors["op"])
        self.assertEqual(submit["op"], done["op"])
        self.assertEqual(descriptors["remote_descriptor_ids"], [500, 501])
        self.assertEqual(done["bytes"], 1024)
        self.assertEqual(done["basis"], "telemetry")
        self.assertIsNone(submit["span"])

    def test_native_object_key_preserves_identity_and_separates_scatter_completion(self):
        ObjectKey = type("ObjectKey", (), {})
        key = ObjectKey()
        key.identity = SimpleNamespace(chunk_hash=b"\x01\x02", model_name="test", kv_rank=0,
                                       object_group_id=3, cache_salt="private", tags={"window": "full"})
        with patch.object(records, "emit") as emit:
            records.native_event(SimpleNamespace(
                event_type=SimpleNamespace(value="cb.scatter.end"), session_id="private-session",
                timestamp=12.5, metadata={"success": 1, "keys": [key]},
            ))
        scatter, native = emit.call_args_list
        self.assertEqual(scatter.args, ("blend_scatter",))
        self.assertIs(scatter.kwargs["ok"], True)
        recovered = native.kwargs["payload"]["keys"][0]
        self.assertEqual(recovered["chunk_hash_hex"], "0102")
        self.assertEqual(recovered["object_group_id"], 3)
        self.assertEqual(recovered["tags"], {"window": "full"})
        self.assertNotEqual(recovered["cache_salt"], "private")

    def test_native_scatter_failure_and_unknown_stay_distinct(self):
        for metadata, expected in (({"success": 0}, False), ({}, None)):
            with self.subTest(metadata=metadata), patch.object(records, "emit") as emit:
                records.native_event(SimpleNamespace(
                    event_type=SimpleNamespace(value="cb.scatter.end"),
                    session_id="private-session", timestamp=12.5, metadata=metadata,
                ))
            self.assertIs(emit.call_args_list[0].kwargs["ok"], expected)


class AdapterInstallation(unittest.TestCase):
    def test_loader_declines_changed_source_without_breaking_original_import(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "service_fixture.py"
            path.write_text("started = True\n", encoding="utf-8")
            initial = hashlib.sha256(b"started = False\n").hexdigest()
            original = importlib.machinery.SourceFileLoader("service_fixture", str(path))
            loader = VerifiedLoader(original, {"method": "overlay", "sha256": initial})
            spec = importlib.util.spec_from_file_location("service_fixture", path, loader=loader)
            module = importlib.util.module_from_spec(spec)
            with patch("adapters.runtime.status") as status:
                loader.exec_module(module)
            self.assertTrue(module.started)
            self.assertEqual(status.call_args.kwargs["reason"], "runtime_source_mismatch")

    def test_stage_records_mismatched_sources_and_does_not_modify_checkout(self):
        with tempfile.TemporaryDirectory() as temporary:
            home = Path(temporary)
            checkout = home / "checkout"
            pins = checkout / "third_party/upstream/sources.tsv"
            pins.parent.mkdir(parents=True)
            pins.write_text("".join(f"{name}\t{value['commit']}\t{value['tree']}\n"
                                    for name, value in UPSTREAM.items()), encoding="utf-8")
            source = checkout / CATALOG[0].path
            source.parent.mkdir(parents=True)
            source.write_text("value = 42\n", encoding="utf-8")
            raw = home / "raw"
            raw.mkdir()
            (raw / "manifest.json").write_text('{}\n', encoding="utf-8")
            overlay = home / "overlay"
            plan = stage(checkout, raw, overlay)

            self.assertEqual(plan["observed_pins"], UPSTREAM)
            self.assertEqual(plan["adapters"][0]["verdict"], "unsupported")
            self.assertIn("digest", plan["adapters"][0]["reason"])
            self.assertEqual(source.read_text(encoding="utf-8"), "value = 42\n")
            self.assertEqual(json.loads((raw / "install-plan.json").read_text())["raw"], str(raw.resolve()))
            self.assertTrue((overlay / "sitecustomize.py").is_file())
            with self.assertRaisesRegex(ValueError, "already has an install plan"):
                stage(checkout, raw, overlay)
