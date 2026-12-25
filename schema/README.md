# KV trace schema 1.0

The run ID and schema version are in `raw/manifest.json`. JSONL records carry `src`, `seq`, `ns` and `event`. Each process start has its own writer ID. A writer sequences records across all stream files before enqueue. Timestamps use the host monotonic clock. Writer health files record identity, loss and closure.

Event names and identifiers follow Appendix A2. A dispatch has a call, attempt and leg ID. A binding maps a leg to an engine request. An input associates that request with exact token IDs. An MP session binds the request to the native session and its object keys. A NIXL submission binds source and destination descriptors to a transfer operation. Completion records use that operation ID. Source-native fields and full identifiers accompany any aliases. Consult the install plan for supported observations.

Token spans are half-open. A physical slot needs a pool ID, an index and a generation. Null with a reason indicates unavailable evidence. Zero indicates a measured zero. Descriptor estimates and measured completion bytes occupy separate fields.

Capture files contain exact tokens and can contain request content. Use a private run directory. The analyzer writes derived files outside the raw directory.

## Full NIXL payloads

A `tensor_payload` record links bytes to a native P publication or completed D operation using the remote request ID, the operation ID on D, and the ordered block IDs. It also records source block ordinals within the publication, exact slot generations, per-block valid and padding counts, and the private `sample_ref` under `raw/payloads/`. Files contain little-endian BF16 in layer, component, block, token row, head, and dimension order. Each layer contains K followed by V. The bytes exclude padding. The analyzer reconciles whole-block transport bytes independently.

Physical write events identify a device buffer and the affected in-block row ranges with a slot generation. A model write enqueue and its CUDA completion use one operation ID. A zero or copy-on-write invalidation takes away the corresponding earlier row evidence. Missing source coverage prevents inferring residency from silence.

## Tensor validation

The offline validator groups `sample` records by `comparison_id`, layer, rank and component (`K` or `V`). Each group has explicit `p_target`, `d_before` and `d_after` phase records. A present phase supplies its native `req`, actual half-open token `span`, slot identity with generation, `format`, bytes per row, and a `sample_ref` to raw contiguous rows under `raw/samples/`. The provider records `write_complete` and `generation_verified` when it verifies them in the sampled run. Set `absence_verified` only when a trusted inventory establishes absence.

The validator computes SHA-256 per row and checks exact aligned bytes. It also checks token IDs and preceding context when both source requests have intact input records. The opt-in synthetic capture records `capture_stage`, the native NIXL `remote` ID, and the decoder `operation` when applicable. The initial scope is eight rows in one block per phase, in layer 0 on rank 0. A failed generation or residency check produces an unsampled phase.
