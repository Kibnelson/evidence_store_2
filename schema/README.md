# KV trace schema 1.0

The run ID and schema version are in `raw/manifest.json`. JSONL records carry `src`, `seq`, `ns` and `event`. Each process start has its own writer ID. A writer sequences records across all stream files before enqueue. Timestamps use the host monotonic clock. Writer health files record identity, loss and closure.

Event names and identifiers follow Appendix A2. A dispatch has a call, attempt and leg ID. A binding maps a leg to an engine request. An input associates that request with exact token IDs. An MP session binds the request to the native session and its object keys. A NIXL submission binds source and destination descriptors to a transfer operation. Completion records use that operation ID. Source-native fields and full identifiers accompany any aliases. Consult the install plan for supported observations.

Token spans are half-open. A physical slot needs a pool ID, an index and a generation. Null with a reason indicates unavailable evidence. Zero indicates a measured zero. Descriptor estimates and measured completion bytes occupy separate fields.

Capture files contain exact tokens and can contain request content. Use a private run directory. The analyzer writes derived files outside the raw directory.
