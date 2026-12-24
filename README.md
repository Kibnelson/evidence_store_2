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

Use `--require partial-nixl --require blend` for the A4-derived synthetic fixture. Use `--require trace` for the frozen MT-RAG case. The analyzer writes coverage, metrics, timelines and an analysis receipt outside the raw capture. A submitted handle with no verified completion has unknown delivery.

## First adapter coverage

The reviewed deployment pins vLLM `b24eda7127a9`, LMCache `bb3d7b6e935a`, and the EvidenceStore MP Blend connector and model. The adapters observe P and D engine inputs, native MP events, the private Blend session, scatter completion and model recomputation, NIXL publication and completed pull descriptors, and D scheduler readiness. The install plan lists unsupported paths including outbound router legs, GPU slot generations and device readiness, per-key file bytes, and tensor samples. These gaps constrain the conclusions of the first report.

[Trace schema](schema/README.md)
