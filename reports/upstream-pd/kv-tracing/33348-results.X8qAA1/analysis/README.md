# Offline KV trace

Run `33348-results.X8qAA1` used schema `1.0`.

| Evidence | Observed |
| --- | ---: |
| Writers with complete, closed streams | 24 / 24 |
| Matching P and D input arrays linked by NIXL publication | 5 |
| Completed NIXL operations | 5 |
| Failed NIXL operations | 0 |
| Submitted NIXL operations with unknown completion | 0 |
| Verified notification-only NIXL requests | 0 |
| NIXL requests with unknown coverage | 0 |
| Observed completion telemetry subtotal in bytes | 500170752 |
| Completed NIXL operations outside reconciled requests | 0 |
| Bytes reconciled to decoder requests | 500170752 |
| Exact completed NIXL bytes | 500170752 |
| Observed LMCache lookup records | 45 |
| Observed LMCache storage records | 20 |
| Per-key filesystem operation receipts | 21 |
| MP transfers with closed phase batches | 10 |
| Model KV write completion receipts | 20268 |
| Shifted Blend applications linked to completed handoffs | 0 |
| Captured K/V sample groups | 0 |

## Exact content recurrence

Matches compare earlier inputs from the same prefill writer. Matching token spans describe content recurrence. Storage hits, tensor equality, and completed movement require their own records.

| Prefill input | Prompt tokens | Longest earlier prefix | Repeated suffix tokens | Shifted suffix tokens |
| --- | ---: | ---: | ---: | ---: |
| chatcmpl-___prefill_addr_127.0.0.1:18782___decode_addr_127.0.0.1:18789_a87268231b5a463283880d48ed889009-8a8478e5 | 520 | 0 | 0 | 0 |
| chatcmpl-___prefill_addr_127.0.0.1:18782___decode_addr_127.0.0.1:18796_04813bd2f0714dce8c17029b82edf08d-b16f47ed | 571 | 22 | 497 | 428 |
| chatcmpl-___prefill_addr_127.0.0.1:18782___decode_addr_127.0.0.1:18803_6c5c3d04c02b45b4845b93e6c22d4f38-9cc9f23a | 734 | 22 | 402 | 402 |
| chatcmpl-___prefill_addr_127.0.0.1:18782___decode_addr_127.0.0.1:18789_d2c0e45d834547e98b5a9457d6cd56e1-87eb722e | 749 | 457 | 244 | 244 |
| chatcmpl-___prefill_addr_127.0.0.1:18782___decode_addr_127.0.0.1:18796_d4ad719ee56647a59cbffafcf521851f-bb502606 | 829 | 121 | 550 | 543 |

[Metrics and exact ranges](metrics.json) · [Request timelines](timelines.jsonl) · [Trace coverage](coverage.json) · [Tensor validation](tensor-validation.json)

## Full NIXL K/V capture

5 of 5 completed transfers have byte-equal P and D payloads.
The decoder payload files contain 497,074,176 valid K/V bytes.
Earlier row fingerprint matches describe reuse candidates. Their device residency remains unverified.

[Ordered payload comparisons](nixl-payloads.json)
