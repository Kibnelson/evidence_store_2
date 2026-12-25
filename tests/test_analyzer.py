import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from analyzer.analysis import acceptance_errors, analyze, reconcile_operation_totals
from analyzer.reader import load_run


R1 = [*range(1000, 1256), *range(2000, 2256), *range(3000, 3256)]
R2 = [*range(1000, 1256), *range(4000, 4008), *range(2000, 2256), *range(5000, 5248)]
BLOCK_BYTES = 2_359_296


class Fixture:
    def __init__(self, raw):
        self.raw = raw
        self.files = {}
        self.roles = {"p": "prefill", "d": "decode0", "mp": "lmcache-prefill"}
        self.workers = {}
        self.expected_roles = []
        self.count = {}

    def emit(self, src, event, stream="events", **values):
        seq = self.count.get(src, 0) + 1
        self.count[src] = seq
        self.files.setdefault((src, stream), []).append({
            "src": src, "seq": seq, "ns": sum(self.count.values()), "event": event, **values,
        })

    def populate(self, prompts=(R1, R2), *, all_cold=False, prefill_recompute_tail=False, regions=2):
        for turn, tokens in enumerate(prompts, 1):
            prefill, decode, remote = f"p{turn}", f"d{turn}", f"remote{turn}"
            prompt_length = len(tokens)
            covered = prompt_length - int(prefill_recompute_tail)
            local = 0 if turn == 1 or all_cold else 256
            blocks = list(range((covered + 15) // 16))
            fetched = blocks[local // 16:]
            self.emit("p", "input", "requests", req=prefill, tokens=tokens)
            self.emit("p", "publish", req=prefill, remote=remote, physical_blocks=[blocks],
                      computed_tokens=covered, engine_id="prefill-engine", registration_generation=turn,
                      block_id_space="scheduler_logical")
            self.emit("d", "input", "requests", req=decode, tokens=tokens)
            self.emit("d", "local_prefix", req=decode, local_tokens=local, connector_local_tokens=local,
                      phase="before_connector_lookup", source="scheduler_native_prefix",
                      prompt_tokens=prompt_length, block_size=16, unit="tokens")
            self.emit("d", "nixl_receive_plan", req=decode, remote=remote,
                      kind="scheduled_receive", external_tokens=covered - local,
                      awaiting_kvs=True, local_computed_block_counts=[local // 16],
                      local_blocks=[[block + 64 for block in fetched]], remote_num_tokens=covered,
                      remote_tp_size=1, remote_pp_size=1, remote_dcp_size=1,
                      remote_registration_generation=turn, remote_engine_id="prefill-engine",
                      block_id_space="scheduler_logical")
            self.transfer(turn, f"copy{turn}", fetched, regions=regions)
            computed = min(covered, prompt_length - 1)
            self.emit("d", "ready", req=decode, kind="scheduler", computed_tokens_before_ready=covered,
                      computed_tokens=computed, recomputed_tail_tokens=covered - computed,
                      recompute_span=[computed, covered] if computed < covered else None,
                      recompute_reason="last_token_recompute" if computed < covered else None,
                      prompt_tokens=prompt_length, request_tokens=prompt_length)

    def transfer(self, turn, op, fetched, *, destination=None, decode=None, regions=2):
        decode = decode or f"d{turn}"
        destination = destination if destination is not None else [block + 64 for block in fetched]
        descriptor_count = regions * len(fetched)
        self.emit("d", "submit", req=decode, op=op, path="NIXL", remote=f"remote{turn}",
                  remote_blocks=[fetched], local_blocks=[destination], descriptor_count=descriptor_count,
                  remote_rank=0, local_rank=0, remote_registration_generation=turn,
                  remote_engine_id="prefill-engine", geometry_basis="nixl_native_read_plan",
                  local_kernel_block_tokens=16, remote_kernel_block_tokens=16,
                  local_physical_blocks_per_logical=1, remote_physical_blocks_per_logical=1,
                  block_ids_by_region=False, layout_has_mamba=False, block_size_ratio=1,
                  tp_ratio=1, local_dcp_size=1, remote_dcp_size=1, block_id_space="worker_kernel",
                  local_region_ids=list(range(regions)), remote_region_ids=list(range(regions)),
                  region_groups=[0] * regions,
                  local_region_num_blocks=[384] * regions, remote_region_num_blocks=[256] * regions)
        self.emit("d", "descriptor", "descriptors", op=op,
                  local_descriptor_ids=[384 * region + block for region in range(regions) for block in destination],
                  remote_descriptor_ids=[256 * region + block for region in range(regions) for block in fetched],
                  local_descriptor_bytes=[BLOCK_BYTES // regions] * descriptor_count,
                  remote_descriptor_bytes=[BLOCK_BYTES // regions] * descriptor_count,
                  payload_bytes=BLOCK_BYTES * len(fetched))
        self.emit("d", "done", req=decode, op=op, ok=True, descriptor_count=descriptor_count,
                  bytes=BLOCK_BYTES * len(fetched), basis="telemetry")

    def remove_transfer(self, operation):
        for key, rows in self.files.items():
            self.files[key] = [row for row in rows if row.get("op") != operation]
        self.renumber("d")

    def renumber(self, src):
        rows = sorted((row for (owner, _), rows in self.files.items() if owner == src for row in rows),
                      key=lambda row: row["seq"])
        for seq, row in enumerate(rows, 1):
            row["seq"] = seq
        self.count[src] = len(rows)

    def move_decoder_receipts(self, to_src, select, *, request=None):
        moving = []
        for (src, stream), rows in list(self.files.items()):
            if src != "d":
                continue
            moving.extend((row, stream) for row in rows if select(row))
            self.files[src, stream] = [row for row in rows if not select(row)]
        self.renumber("d")
        for row, stream in sorted(moving, key=lambda item: item[0]["seq"]):
            values = {key: value for key, value in row.items() if key not in {"src", "seq", "ns", "event"}}
            if request is not None and "req" in values:
                values["req"] = request
            self.emit(to_src, row["event"], stream, **values)

    def notify_only(self, turn, *, local=True):
        self.remove_transfer(f"copy{turn}")
        row = next(row for row in self.files["d", "events"]
                   if row["event"] == "local_prefix" and row["req"] == f"d{turn}")
        if local:
            row.update(local_tokens=768, connector_local_tokens=768)
        plan = next(row for row in self.files["d", "events"]
                    if row["event"] == "nixl_receive_plan" and row["req"] == f"d{turn}")
        plan.update(external_tokens=0, awaiting_kvs=False, local_blocks=[], local_computed_block_counts=[48])
        self.emit("d", "nixl_notification", req=f"d{turn}", remote=f"remote{turn}", remote_rank=0,
                  no_payload_posted_for_read=True, ok=True)

    def write(self, case="synthetic"):
        self.raw.mkdir()
        (self.raw / "health").mkdir()
        (self.raw / "manifest.json").write_text(json.dumps({
            "schema": "1.0", "run": "test", "case": case, "expected_roles": self.expected_roles,
            "model": "Qwen/Qwen3-4B-Instruct-2507", "kv_format": "BF16", "gpu_block_tokens": 16,
        }))
        for (src, stream), rows in self.files.items():
            parent = self.raw / "streams" / src
            parent.mkdir(parents=True, exist_ok=True)
            (parent / f"{stream}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
        for src, seq in self.count.items():
            (self.raw / "health" / f"{src}.json").write_text(json.dumps({
                "src": src, "role": self.roles[src], "worker": self.workers.get(src, src),
                "pid": 1, "seq": seq,
                "closed": True, "dropped": 0, "write_errors": 0,
            }))


class AnalyzerTests(unittest.TestCase):
    def setUp(self):
        run = TemporaryDirectory()
        self.addCleanup(run.cleanup)
        self.path = Path(run.name)
        self.fixture = Fixture(self.path / "raw")
        self.fixture.populate()

    def results(self, case="synthetic"):
        self.fixture.write(case)
        manifest, _, rows, coverage = load_run(self.fixture.raw)
        metrics, timelines = analyze(rows, coverage, 16, manifest=manifest)
        return manifest, coverage, metrics, timelines

    def test_complete_partial_handoff(self):
        manifest, coverage, metrics, timelines = self.results()
        match = metrics["content"]["recurrence"][1]
        self.assertEqual((match["longest_earlier_prefix"], match["shifted_suffix_tokens"]), (256, 256))
        self.assertEqual(match["spans"], [
            {"source_req": "p1", "source_span": [256, 512], "target_span": [264, 520], "shifted": True},
        ])
        self.assertEqual(metrics["paired_input_count"], 2)
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 80 * BLOCK_BYTES)
        self.assertFalse(metrics["nixl"]["requests"][0]["partial_native_blocks"])
        self.assertTrue(metrics["nixl"]["requests"][1]["partial_native_blocks"])
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]), [])

    def test_live_nixl_merged_descriptor_counts_reconcile_exact_bytes(self):
        self.fixture = Fixture(self.path / "raw")
        self.fixture.populate(regions=36)
        for row in self.fixture.files["d", "events"]:
            if row["event"] == "done":
                row["descriptor_count"] = 36
        manifest, coverage, metrics, timelines = self.results()
        transfers = metrics["nixl"]["transfers"]
        self.assertEqual([row["descriptors"]["pairs"] for row in transfers], [1728, 1152])
        self.assertEqual([row["descriptors"]["prepared_count_bounds"] for row in transfers],
                         [[36, 1728], [36, 1152]])
        self.assertEqual([row["nixl_handoff"]["payload_bytes"] for row in timelines],
                         [108 * 1024**2, 72 * 1024**2])
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 180 * 1024**2)
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]), [])

        writer_path = self.fixture.raw / "health" / "d.json"
        writer = json.loads(writer_path.read_text())
        writer.update(closed=False, seq=0)
        writer_path.write_text(json.dumps(writer))
        manifest, _, rows, coverage = load_run(self.fixture.raw)
        metrics, timelines = analyze(rows, coverage, 16, manifest=manifest)
        nixl = metrics["nixl"]
        self.assertEqual(nixl["operation_accounting"]["reconciled_request_payload_subtotal_bytes"], 180 * 1024**2)
        self.assertIsNone(nixl["exact_completed_payload_bytes"])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_cold_seed_cannot_pass_with_one_received_block(self):
        self.fixture.remove_transfer("copy1")
        self.fixture.transfer(1, "copy1", [0])
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["requests"][0]["source_block_state"], "partial_transfer")
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
        self.assertIn(
            "The synthetic R1 requires a cold decoder and all 48 ordered NIXL blocks totaling 108 MiB.",
            acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]),
        )

    def test_natural_prompt_lengths_reconcile_partial_pages_and_final_token(self):
        prompts = tuple(list(range(turn * 1000, turn * 1000 + length))
                        for turn, length in enumerate((520, 571, 734, 749, 829), 1))
        self.fixture = Fixture(self.path / "raw")
        self.fixture.populate(prompts, all_cold=True, prefill_recompute_tail=True)
        manifest, coverage, metrics, timelines = self.results("mtrag")
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]), [])
        for tokens, row in zip(prompts, timelines):
            accounting = row["nixl_handoff"]["prompt_accounting"]
            self.assertEqual(accounting["unaccounted_prompt_tokens"], 0)
            self.assertEqual(accounting["received_prompt_tokens"], len(tokens) - 1)
            self.assertEqual(accounting["final_prompt_positions_to_compute"], 1)
            self.assertEqual(accounting["transport_padding_tokens"], (1 - len(tokens)) % 16)

    def test_five_natural_requests_do_not_pass_on_one_block_each(self):
        prompts = tuple(list(range(turn * 1000, turn * 1000 + length))
                        for turn, length in enumerate((520, 571, 734, 749, 829), 1))
        self.fixture = Fixture(self.path / "raw")
        self.fixture.populate(prompts, all_cold=True)
        for turn in range(1, 6):
            self.fixture.remove_transfer(f"copy{turn}")
            self.fixture.transfer(turn, f"copy{turn}", [0])
        manifest, coverage, metrics, timelines = self.results("mtrag")
        self.assertEqual(metrics["nixl"]["unreconciled_requests"], 5)
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_source_order_and_destination_are_both_bound_to_schedule(self):
        for failure in ("wrong-destination", "reverse-source"):
            with self.subTest(failure=failure):
                self.fixture = Fixture(self.path / failure)
                self.fixture.populate()
                self.fixture.remove_transfer("copy2")
                ordered = list(range(16, 48))
                self.fixture.transfer(
                    2, "copy2", ordered if failure == "wrong-destination" else ordered[::-1],
                    destination=list(range(160, 192)) if failure == "wrong-destination" else None,
                )
                manifest, coverage, metrics, timelines = self.results()
                target = metrics["nixl"]["requests"][1]
                self.assertEqual(target["completed_remote_block_groups"], [ordered])
                self.assertEqual(target["accounting_reason"],
                                 "ordered_source_to_destination_blocks_disagree_with_receive_plan")
                self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
                self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_completion_bytes_and_descriptor_count_must_match_positive_geometry(self):
        for field, value, reason in (
            ("bytes", 0, "completed_telemetry_disagrees_with_descriptors"),
            ("descriptor_count", 1, "completed_telemetry_descriptor_count_outside_merge_bounds"),
            ("descriptor_count", 65, "completed_telemetry_descriptor_count_outside_merge_bounds"),
        ):
            with self.subTest(field=field, value=value):
                self.fixture = Fixture(self.path / f"{field}-{value}")
                self.fixture.populate()
                done = next(row for row in self.fixture.files["d", "events"]
                            if row.get("op") == "copy2" and row["event"] == "done")
                done[field] = value
                manifest, coverage, metrics, timelines = self.results()
                self.assertEqual(metrics["nixl"]["requests"][1]["accounting_reason"], reason)
                self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
                self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_ambiguous_decoder_attempts_are_not_resolved_by_operation_order(self):
        for operation in ("before-copy2", "z-after-copy2"):
            with self.subTest(operation=operation):
                self.fixture = Fixture(self.path / operation)
                self.fixture.populate()
                for stream in ("requests", "events"):
                    for row in list(self.fixture.files["d", stream]):
                        if row.get("req") == "d2" and row["event"] in {
                            "input", "local_prefix", "nixl_receive_plan", "ready",
                        }:
                            values = {key: value for key, value in row.items()
                                      if key not in {"src", "seq", "ns", "event", "req"}}
                            self.fixture.emit("d", row["event"], stream, req="d2-retry", **values)
                self.fixture.transfer(2, operation, list(range(16, 48)), decode="d2-retry")
                manifest, coverage, metrics, timelines = self.results()
                self.assertEqual(metrics["attempt_coverage"]["ambiguous_prefill_requests"], ["p2"])
                self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
                self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_total_bytes_unknown_when_a_request_lacks_all_worker_receipts(self):
        self.fixture.remove_transfer("copy2")
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["known_completed_payload_bytes"], 48 * BLOCK_BYTES)
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
        target = next(row for row in timelines if row["decode_req"] == "d2")
        self.assertEqual(target["request_link"], "nixl_receive_plan_publication")
        self.assertEqual(target["prefill_req"], "p2")
        self.assertEqual(target["nixl_handoff"]["state"], "unknown")
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_total_bytes_unknown_when_a_declared_request_is_missing_entirely(self):
        self.fixture = Fixture(self.path / "raw")
        self.fixture.populate((R1,))
        manifest, coverage, metrics, timelines = self.results()
        self.assertFalse(metrics["attempt_coverage"]["complete"])
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])

    def test_completed_transfer_without_decoder_id_cannot_inflate_exact_payload(self):
        self.fixture.transfer(2, "orphan-read", list(range(16, 48)))
        for row in self.fixture.files["d", "events"]:
            if row.get("op") == "orphan-read":
                row.pop("req")
        manifest, coverage, metrics, timelines = self.results()
        nixl = metrics["nixl"]
        self.assertEqual(nixl["known_completed_payload_bytes"], 112 * BLOCK_BYTES)
        self.assertEqual(nixl["operation_accounting"]["unbound_completed_operations"], ["orphan-read"])
        self.assertEqual(nixl["operation_accounting"]["reconciled_request_payload_subtotal_bytes"], 80 * BLOCK_BYTES)
        self.assertIsNone(nixl["exact_completed_payload_bytes"])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_scheduled_retry_without_input_or_worker_receipts_stays_unreconciled(self):
        plan = next(row for row in self.fixture.files["d", "events"]
                    if row["event"] == "nixl_receive_plan" and row["req"] == "d2")
        fields = {key: value for key, value in plan.items() if key not in {"src", "seq", "ns", "event", "req"}}
        self.fixture.emit("d", "nixl_receive_plan", req="d2-retry", **fields)
        manifest, coverage, metrics, timelines = self.results()
        retry = next(row for row in timelines if row["decode_req"] == "d2-retry")
        self.assertEqual(retry["prefill_req"], "p2")
        self.assertIsNone(retry["decode_input"])
        self.assertEqual(retry["nixl_handoff"]["state"], "unknown")
        self.assertEqual(metrics["attempt_coverage"]["decoder_receipts_without_input"], [
            {"request": "d2-retry", "actor": {"role": "decode0", "worker": "d"}},
        ])
        self.assertEqual(metrics["nixl"]["known_completed_payload_bytes"], 80 * BLOCK_BYTES)
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_transfer_cannot_cross_decoder_roles_or_workers(self):
        for different_role in (False, True):
            with self.subTest(different_role=different_role):
                self.fixture = Fixture(self.path / f"actors-{different_role}")
                self.fixture.populate()
                self.fixture.roles["d"] = "decode1"
                self.fixture.roles["worker"] = "decode2" if different_role else "decode1"
                self.fixture.move_decoder_receipts(
                    "worker", lambda row: row.get("op") == "copy2"
                    or (row["event"] == "ready" and row.get("req") == "d2"),
                )
                manifest, coverage, metrics, timelines = self.results()
                target = [row for row in timelines if row["decode_req"] == "d2"]
                self.assertCountEqual(
                    [row["decoder_actor"] for row in target],
                    [{"role": "decode1", "worker": "d"},
                     {"role": self.fixture.roles["worker"], "worker": "worker"}],
                )
                self.assertTrue(all(row["nixl_handoff"]["state"] == "unknown" for row in target))
                self.assertEqual(metrics["nixl"]["operation_accounting"]["unbound_completed_operations"], ["copy2"])
                self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
                self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_matching_worker_process_can_run_separately_from_its_scheduler(self):
        self.fixture.roles["worker"] = "decode0"
        self.fixture.workers["worker"] = "d"
        self.fixture.move_decoder_receipts("worker", lambda row: row.get("op") == "copy2")
        manifest, coverage, metrics, timelines = self.results()
        second = next(row for row in timelines if row["decode_req"] == "d2")
        self.assertEqual(second["decoder_actor"], {"role": "decode0", "worker": "d"})
        self.assertEqual(second["decode_input"]["src"], "d")
        self.assertEqual(metrics["nixl"]["transfers"][1]["submitted"]["src"], "worker")
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 80 * BLOCK_BYTES)
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]), [])

    def test_same_native_request_id_on_two_decoders_remains_scoped(self):
        self.fixture.roles["worker"] = "decode1"
        self.fixture.move_decoder_receipts(
            "worker", lambda row: row.get("req") == "d2" or row.get("op") == "copy2", request="d1",
        )
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual([row["decode_req"] for row in timelines], ["d1", "d1"])
        self.assertCountEqual(
            [row["decoder_actor"]["role"] for row in timelines], ["decode0", "decode1"],
        )
        self.assertTrue(metrics["attempt_coverage"]["complete"])
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 80 * BLOCK_BYTES)
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]), [])

    def test_native_operation_handle_is_not_shared_between_process_writers(self):
        self.fixture.roles["worker"] = "decode0"
        self.fixture.workers["worker"] = "d"
        self.fixture.move_decoder_receipts(
            "worker", lambda row: row.get("op") == "copy2" and row["event"] == "descriptor",
        )
        manifest, coverage, metrics, timelines = self.results()
        self.assertIn("invalid_nixl_descriptor_writer", {item["kind"] for item in coverage["link_issues"]})
        self.assertEqual(metrics["nixl"]["operation_accounting"]["unbound_completed_operations"], ["copy2"])
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_notification_must_match_the_decoder_that_planned_zero_payload(self):
        self.fixture.notify_only(2)
        self.fixture.roles["worker"] = "decode1"
        self.fixture.move_decoder_receipts("worker", lambda row: row["event"] == "nixl_notification")
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["verified_zero_payload_requests"], 0)
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_operation_bytes_must_sum_to_each_verified_request_payload(self):
        _, _, metrics, timelines = self.results()
        timelines[1]["nixl_handoff"]["payload_bytes"] += 1
        ledger = reconcile_operation_totals(metrics["nixl"]["transfers"], timelines, metrics["attempt_coverage"])
        self.assertFalse(ledger["complete"])
        self.assertEqual(ledger["reconciled_request_payload_subtotal_bytes"], 48 * BLOCK_BYTES)
        self.assertEqual(ledger["request_payload_mismatches"][0]["decode_req"], "d2")

    def test_two_read_operations_covering_one_request_are_a_full_transfer(self):
        self.fixture.transfer(2, "extra-prefix", list(range(16)))
        manifest, coverage, metrics, timelines = self.results()
        target = metrics["nixl"]["requests"][1]
        self.assertEqual(target["source_block_state"], "full_transfer")
        self.assertEqual(target["state"], "unknown")
        self.assertIsNone(target["partial_native_blocks"])
        self.assertEqual(target["completed_remote_block_groups"], [list(range(48))])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_two_disjoint_operations_covering_only_the_exact_suffix_pass(self):
        self.fixture.remove_transfer("copy2")
        self.fixture.transfer(2, "suffix-first", list(range(16, 32)))
        self.fixture.transfer(2, "suffix-last", list(range(32, 48)))
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["requests"][1]["completed_remote_block_groups"], [list(range(16, 48))])
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]), [])

    def test_unrelated_single_block_cannot_establish_the_suffix(self):
        self.fixture.remove_transfer("copy2")
        self.fixture.transfer(2, "one-block", [3])
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["requests"][1]["state"], "unknown")
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_duplicate_block_keeps_the_request_unreconciled(self):
        self.fixture.transfer(2, "duplicate-block", [16])
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["requests"][1]["state"], "unknown")
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_wrong_generation_cannot_select_a_publication(self):
        row = next(row for row in self.fixture.files["d", "events"] if row.get("op") == "copy2")
        row["remote_registration_generation"] = 9
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["nixl"]["requests"][1]["state"], "unknown")
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_exact_suffix_requires_native_local_prefix_evidence(self):
        row = next(row for row in self.fixture.files["d", "events"]
                   if row["event"] == "local_prefix" and row["req"] == "d2")
        row["source"] = "total_prefix_after_connectors"
        manifest, coverage, metrics, timelines = self.results()
        self.assertIsNone(timelines[1]["local_prefix"])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_full_local_notification_retains_the_request_and_zero_payload(self):
        self.fixture.notify_only(1)
        self.fixture.notify_only(2)
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["paired_input_count"], 2)
        self.assertEqual(metrics["nixl"]["observed_submissions"], 0)
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 0)
        self.assertEqual(timelines[1]["nixl_handoff"]["payload_bytes"], 0)
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]), [])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_notification_without_full_local_coverage_keeps_payload_unknown(self):
        self.fixture.notify_only(2, local=False)
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(timelines[1]["prefill_req"], "p2")
        self.assertEqual(timelines[1]["nixl_handoff"]["state"], "unknown")
        self.assertIsNone(timelines[1]["nixl_handoff"]["payload_bytes"])
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_last_token_cap_does_not_establish_a_full_local_notification(self):
        self.fixture.notify_only(2)
        prefix = next(row for row in self.fixture.files["d", "events"]
                      if row["event"] == "local_prefix" and row["req"] == "d2")
        prefix.update(local_tokens=767, connector_local_tokens=752)
        _, _, metrics, timelines = self.results()
        target = next(row for row in timelines if row["decode_req"] == "d2")
        self.assertEqual(target["nixl_handoff"]["state"], "unknown")
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])

    def test_missing_completion_does_not_remove_other_evidence(self):
        rows = self.fixture.files["d", "events"]
        rows.remove(next(row for row in rows if row.get("op") == "copy2" and row["event"] == "done"))
        manifest, coverage, metrics, timelines = self.results()
        self.assertFalse(coverage["complete"])
        self.assertEqual(coverage["writers"]["d"]["missing_sequences"], 1)
        self.assertEqual(metrics["nixl"]["observed_completions"], 1)
        self.assertEqual(metrics["nixl"]["unknown_completions"], 1)
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])
        self.assertTrue(metrics["nixl"]["transfers"][1]["descriptors"])
        self.assertEqual(metrics["paired_input_count"], 2)
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["partial-nixl"]))

    def test_conflicting_sequence_cannot_complete_transfer(self):
        rows = self.fixture.files["d", "events"]
        completed = next(row for row in rows if row.get("op") == "copy2" and row["event"] == "done")
        rows.append({**completed, "ok": False, "bytes": 0})
        _, coverage, metrics, _ = self.results()
        self.assertIn("conflicting_sequence", {row["kind"] for row in coverage["issues"]})
        self.assertEqual(metrics["nixl"]["transfers"][1]["delivery"], "unknown")

    def test_identical_duplicates_are_kept_once(self):
        rows = self.fixture.files["d", "events"]
        rows.append(rows[-1])
        _, coverage, metrics, _ = self.results()
        self.assertTrue(coverage["complete"])
        self.assertEqual(metrics["nixl"]["observed_completions"], 2)

    def test_cache_provider_drop_preserves_independent_nixl_report(self):
        self.fixture.emit("mp", "provider_drop", provider="lmcache_event_bus", dropped=1)
        manifest, coverage, metrics, timelines = self.results()
        self.assertFalse(coverage["complete"])
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 80 * BLOCK_BYTES)
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_lookup_is_not_a_transfer_and_input_text_is_not_a_link(self):
        rows = self.fixture.files["d", "events"]
        submit = next(row for row in rows if row.get("op") == "copy2")
        submit.update(remote="missing-publication")
        self.fixture.emit("d", "session", req="d2", sid="find-2")
        self.fixture.emit("mp", "lookup", sid="find-2", key="known-key", hit=True, span=[264, 520])
        _, _, metrics, timelines = self.results()
        row = next(row for row in timelines if row["decode_req"] == "d2" and row["operations"])
        self.assertIsNone(row["input_arrays_match"])
        self.assertIsNone(row["prefill_req"])
        self.assertTrue(row["lmcache_lookup"]["decode"][0]["hit"])
        self.assertEqual(metrics["paired_input_count"], 2)
        self.assertFalse(metrics["attempt_coverage"]["complete"])
        self.assertIsNone(metrics["nixl"]["exact_completed_payload_bytes"])

    def test_native_storage_and_lookup_have_original_evidence_and_explicit_session(self):
        self.fixture.expected_roles = ["lmcache-prefill"]
        self.fixture.emit("p", "session", req="p2", sid="known-lookup", path="mp")
        self.fixture.emit("mp", "native_event", sid="known-lookup", native_type="mp.lookup",
                          payload={"chunk_hashes": ["candidate"], "chunk_size": 256})
        self.fixture.emit("mp", "native_event", sid="known-lookup", native_type="mp.lookup_prefetch.end",
                          payload={"requested_tokens": 256, "hit_tokens": 256})
        self.fixture.emit("mp", "native_event", native_type="l1.write.finished",
                          payload={"keys": [{"chunk_hash_hex": "known-key"}], "meta": [{"size_bytes": 256}]})
        self.fixture.emit("mp", "native_event", native_type="l1.read.reserved",
                          payload={"keys": [{"chunk_hash_hex": "known-key"}]})
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(coverage["mp_providers"]["lmcache-prefill"]["status"], "observed")
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]), [])
        lookups = next(row["lmcache_lookup"]["prefill"] for row in timelines if row["prefill_req"] == "p2")
        self.assertEqual([row["phase"] for row in lookups], ["candidates", "result"])
        self.assertIsNone(lookups[0]["hit_tokens"])
        self.assertEqual(lookups[1]["hit_tokens"], 256)
        self.assertEqual(lookups[1]["lookup"]["src"], "mp")
        self.assertEqual(metrics["storage_records"][0]["object_bytes"], 256)
        self.assertIsNone(metrics["storage_records"][0]["bytes"])
        self.assertEqual(metrics["storage_access_records"][0]["event"], "read_reservation")

    def test_per_key_prefetch_joins_only_the_same_controller_and_writer(self):
        self.fixture.emit("p", "session", req="p2", sid="known-lookup", path="mp")
        self.fixture.emit("mp", "lookup", controller="cache-index", prefetch_id=13, sid=None,
                          phase="tier_result", key_outcomes=[{"key": "a", "hit": True}])
        self.fixture.emit("mp", "prefetch_submission", controller="cache-index", prefetch_id=13,
                          sid="known-lookup", requested_keys=1)
        self.fixture.emit("mp", "lookup", controller="other-cache-index", prefetch_id=13, sid=None,
                          phase="tier_result", key_outcomes=[{"key": "b", "hit": True}])
        _, _, metrics, timelines = self.results()
        lookups = next(row["lmcache_lookup"]["prefill"] for row in timelines if row["prefill_req"] == "p2")
        self.assertEqual(len(lookups), 1)
        self.assertEqual(lookups[0]["key_outcomes"], [{"key": "a", "hit": True}])
        self.assertIn("prefetch_submission", lookups[0])
        self.assertIsNone(metrics["cache_lookup_records"][1]["sid"])

    def test_incomplete_prefetch_outcomes_stay_unjoined(self):
        self.fixture.emit("mp", "prefetch_submission", controller="cache-index", prefetch_id=13,
                          sid="known-lookup", requested_keys=2)
        self.fixture.emit("mp", "lookup", controller="cache-index", prefetch_id=13, sid=None,
                          phase="tier_result", key_outcomes=[{"key": "a", "hit": True}])
        _, _, metrics, _ = self.results()
        self.assertIsNone(metrics["cache_lookup_records"][0]["sid"])

    def test_blend_gate_needs_same_request_and_completed_descriptor(self):
        spans = [[264, 520]]
        self.fixture.emit("p", "session", req="p2", sid="blend", path="blend")
        self.fixture.emit("mp", "blend_scatter", sid="blend", ok=True)
        self.fixture.emit("p", "blend_applied", req="p2", sid="blend", matched_spans=spans,
                          source_spans=[[256, 512]], shifted_chunks=1)
        self.fixture.emit("p", "blend_recompute", req="p2", matched_spans=spans, matched_tokens=256,
                          selected_matched_tokens=38, prefix_tokens=256, later_layer_rows=294,
                          ratio=0.15, check_layer=1, layers=36)
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(acceptance_errors(manifest, coverage, metrics, timelines, ["blend"]), [])
        self.assertEqual(metrics["blend"]["confirmed_shifted_handoffs"][0]["prefill_req"], "p2")
        _, _, rows, restored_coverage = load_run(self.fixture.raw)
        for row in rows:
            if row["event"] == "blend_recompute":
                row["req"] = "p1"
        altered, altered_timelines = analyze(rows, restored_coverage, 16, manifest=manifest)
        self.assertTrue(acceptance_errors(manifest, restored_coverage, altered, altered_timelines, ["blend"]))

    def test_recomputing_every_matched_row_does_not_pass_the_blend_gate(self):
        spans = [[264, 520]]
        self.fixture.emit("p", "session", req="p2", sid="blend", path="blend")
        self.fixture.emit("mp", "blend_scatter", sid="blend", ok=True)
        self.fixture.emit("p", "blend_applied", req="p2", sid="blend", matched_spans=spans,
                          source_spans=[[256, 512]], shifted_chunks=1)
        self.fixture.emit("p", "blend_recompute", req="p2", matched_spans=spans, matched_tokens=256,
                          selected_matched_tokens=256, prefix_tokens=256, later_layer_rows=512,
                          ratio=0.15, check_layer=1, layers=36)
        manifest, coverage, metrics, timelines = self.results()
        self.assertEqual(metrics["blend"]["confirmed_shifted_handoffs"], [])
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["blend"]))

    def test_expected_writer_role_cannot_be_missing(self):
        manifest, coverage, metrics, timelines = self.results()
        coverage["roles"]["lmcache-prefill"] = "unobserved"
        self.assertIn(
            "Missing expected trace roles: lmcache-prefill.",
            acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]),
        )

    def test_disabled_mp_writers_do_not_establish_provider_coverage(self):
        self.fixture.expected_roles = [
            "lmcache-prefill", "lmcache-decode0", "lmcache-decode1", "lmcache-decode2",
        ]
        for count, role in enumerate(self.fixture.expected_roles):
            source = f"cache{count}"
            self.fixture.roles[source] = role
            self.fixture.emit(source, "adapter_status", adapter="lmcache.v1.mp_observability.event_bus",
                              verdict="unsupported", reason="event_bus_disabled")
        manifest, coverage, metrics, timelines = self.results()
        self.assertTrue(coverage["complete"])
        self.assertEqual(metrics["nixl"]["exact_completed_payload_bytes"], 80 * BLOCK_BYTES)
        self.assertEqual({role: item["status"] for role, item in coverage["mp_providers"].items()},
                         {role: "unobserved" for role in self.fixture.expected_roles})
        self.assertIn(
            f"No LMCache event-provider activity for: {', '.join(sorted(self.fixture.expected_roles))}.",
            acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]),
        )

    def test_mp_subscriptions_without_native_deliveries_do_not_pass(self):
        self.fixture.expected_roles = [
            "lmcache-prefill", "lmcache-decode0", "lmcache-decode1", "lmcache-decode2",
        ]
        for count, role in enumerate(self.fixture.expected_roles):
            source = f"cache{count}"
            self.fixture.roles[source] = role
            self.fixture.emit(source, "adapter_status", adapter="lmcache.v1.mp_observability.event_bus",
                              verdict="subscribed")
        manifest, coverage, metrics, timelines = self.results()
        self.assertTrue(all(provider["subscriptions"] and not provider["evidence"]
                            for provider in coverage["mp_providers"].values()))
        self.assertTrue(acceptance_errors(manifest, coverage, metrics, timelines, ["trace"]))

    def test_cli_preserves_raw_and_repeats_derived_outputs(self):
        self.fixture.write()
        before = {path: hashlib.sha256(path.read_bytes()).hexdigest()
                  for path in self.fixture.raw.rglob("*") if path.is_file()}
        for name in ("first", "second"):
            subprocess.run(
                [sys.executable, "-m", "analyzer", str(self.fixture.raw), "--output",
                 str(self.path / name), "--require", "partial-nixl"],
                check=True, capture_output=True,
            )
        for name in ("metrics.json", "timelines.jsonl", "coverage.json"):
            self.assertEqual((self.path / "first" / name).read_bytes(), (self.path / "second" / name).read_bytes())
        self.assertEqual(before, {path: hashlib.sha256(path.read_bytes()).hexdigest()
                                  for path in self.fixture.raw.rglob("*") if path.is_file()})


if __name__ == "__main__":
    unittest.main()
