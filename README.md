# EvidenceStore KV tracing

This branch owns the installer, reviewed adapters, process-local collector, schema, and CPU-only analyzer. The separate Blend trace-test deployment supplies the runtime, Slurm launcher, and frozen inputs. It loads this branch at a recorded commit.

## Inspect and stage

Run the installer from this checkout. `plan` compares upstream pins and source digests and checks each reviewed overlay. `stage` writes the install plan and a run-local Python import overlay. At process startup the overlay verifies the source actually imported and records the hook status. A source mismatch preserves the original import and marks the adapter unsupported.

```bash
python3 -m installer plan --deployment "$deployment"
python3 -m collector init "$raw" --run "$run_id" --metadata "$metadata"
python3 -m installer stage --deployment "$deployment" --raw "$raw" --overlay "$overlay"
```

The deployment launcher assigns `KVTRACE_DIR` and `KVTRACE_ROLE` per child, then prepends the overlay and tracing checkout to the existing `PYTHONPATH`. A bounded queue hands observations to a background writer. Writer health records report gaps and closure. Restart the deployment with its ordinary import paths to remove tracing.

## Analyze a closed capture

Run this from the tracing checkout on a CPU-only machine with Python 3.12 or later.

```bash
python3 -m analyzer "$raw" --output "$analysis"
python3 -B -m unittest discover -s tests -v
```

Use `--require trace --require nixl-payload` for the full MT-RAG capture. The analyzer assigns each completed NIXL read to one attempt on its exact decoder and compares the saved P and D K/V bytes in native block order. A missing attempt or an unassigned read leaves the exact run total unknown. A notification qualifies as zero NIXL payload only with a compatible native receive plan, observed local coverage and complete evidence. A submitted handle with no verified completion has unknown delivery.

Use `--require mp-restore` for the direct shared-memory restore and `--require filesystem-restore --require metadata-touch` for the filesystem control. Pass the matching serving receipt with `--probe-receipt`. These checks join exact engine input tokens to the same native MP object hashes for the seed and decoder. A matched transfer start, copied-object geometry, and GPU completion establish the restore. For the pinned Qwen BF16 control, two 256-token objects total 72 MiB. The filesystem gate reconciles a full accepted read for each object and records short or failed reads separately. The metadata-only gate checks every warm request session for payload reads, GPU restores, and Blend scatter.

The MT-RAG capture writes the actual P/D payloads during serving. It verifies valid rows on all 36 layers and reports earlier matching decoder row fingerprints. The report flags observed slot reassignments or writes that invalidate a candidate. Earlier residency stays unverified where any write or invalidation path is missing. The raw input receipt contains the frozen messages and rendered text.

The analyzer writes coverage, metrics, timelines, a tensor validation report, and an analysis receipt outside the raw capture. NIXL 1.5.2 reports the prepared descriptor count after merging adjacent pairs. The analyzer retains that count alongside the original ordered pairs, checks the possible merge bounds, and reconciles completion bytes exactly. [NIXL 1.5.2 transfer preparation](https://github.com/ai-dynamo/nixl/blob/v1.5.2/src/core/nixl_agent.cpp#L739-L812)

Native LMCache records retain candidate hashes, completed lookup coverage, and evidenced storage events. Review `filesystem_operations` for per-key writes, skips, reads, and deletions, `mp_copy_phases` for the observed native transfer stages, and `device_kv_records` for observed model writes and invalidations. Userspace file bytes and native GPU copy stages have distinct accounting.

## Publish a verified MT-RAG capture

Run the publisher on a Slurm host that can read the completed capture and push to the EvidenceStore GitHub repository.

```bash
python3 -B scripts/publish_mtrag_trace.py "$capture"
```

Pass the `results.*` directory as `capture`. The publisher checks the analysis receipt and commits the reports, raw events, and replay receipts to `reports/upstream-pd/kv-tracing/<run>/` on this branch. The large BF16 payload files stay on Slurm. Each published report records their source directory and SHA-256 checksums for independent byte-level re-analysis.

### Package the BF16 payloads from job 33348

Run the packer from this checkout on a McGill host with access to the shared filesystem.

```bash
PATH="$PWD/scripts:$PATH" pack_33348 \
  --output-parent "/home/slurm/llminference/$(id -un)/es2-upstream-pd/kv-tracing/uploads"
```

The command checks all ten originals and writes five verified ZIPs to a new private directory. The ZIPs total about 953 MiB. Use `--payload-dir` if the originals are stored elsewhere. [Published checksums](reports/upstream-pd/kv-tracing/33348-results.X8qAA1/PAYLOAD_SHA256SUMS)

## First adapter coverage

The reviewed deployment pins vLLM `b24eda7127a9`, LMCache `bb3d7b6e935a`, and the EvidenceStore MP Blend connector and model. The adapters observe P and D engine inputs, native MP events, the private Blend session, scatter completion and model recomputation, NIXL publication and completed pull descriptors, and D scheduler readiness. The scheduler ledger tracks block allocation generations, sharing references, and hash-index changes. The install plan lists unsupported paths including outbound router legs, continuous device residency tracking, and physical filesystem traffic.

[Trace schema](schema/README.md)
