# Branch-native NIXL-only 1P+3D on Slurm job 32114

One prefill and three round-robin decoders ran on gpu-grad-01 with four NVIDIA RTX A5000 GPUs, driver `595.71.05`, and CUDA `13.2`. The runtime receipt lists only vLLM's native extension.

[Build and launcher commit](https://github.com/Kibnelson/evidence_store_2/commit/2b937a7bd277a937229238774df77899aff5099f) · [Build receipt](evidence/smoke-1p3d.cu3U5M/results.hh2EyZ/build-receipt.json) · [Source pins](evidence/smoke-1p3d.cu3U5M/results.hh2EyZ/upstream-pins.tsv) · [GPU inventory](evidence/smoke-1p3d.cu3U5M/results.hh2EyZ/gpus.csv)

Pinned vLLM commit `b24eda7127a9c5c317f699db3f580135eec7322b`. Model `Qwen/Qwen3-4B-Instruct-2507` at `cdbee75f17c01a7cc42f958dc650907174af0554`. Frozen cohort SHA-256 `1cbe81fecde17a2a9943f80915fa79ac367e946fb82c57c7bf2f0f8ed174513d`.

| Run | Context | Verified turns | D0 replies | D1 replies | D2 replies | NIXL transfers | NIXL bytes | Failures |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Smoke](evidence/smoke-1p3d.cu3U5M/results.hh2EyZ/pd/summary.json) | 2,048 | 5 | 2 | 2 | 1 | 5 | 566,231,040 | 0 |
| [5 conversations](evidence/concurrent-1p3d.7QXhe1/results.SDRclZ/pd/summary.json) | 4,096 | 34 | 12 | 11 | 11 | 34 | 5,964,300,288 | 0 |
| [10 conversations](evidence/concurrent-1p3d.7QXhe1/results.iQkdsi/pd/summary.json) | 4,096 | 69 | 23 | 23 | 23 | 69 | 12,513,705,984 | 0 |
| [20 conversations](evidence/concurrent-1p3d.7QXhe1/results.z4ppLx/pd/summary.json) | 4,096 | 147 | 49 | 49 | 49 | 147 | 26,480,738,304 | 0 |

The linked summaries include each decoder's NIXL counters and native scheduler metrics. The archive preserves the original attempt names, worker logs, raw responses, Prometheus captures, and frozen inputs. Each load level was measured once.

Build temporary directory `/home/slurm/llminference/nbore/es2-upstream-pd/nixl/build-tmp/32114`.

The archive also includes the build failure logs `build-failed.tRWDNz`.

## Verify and extract the raw archive

Run these commands from the package directory.

```bash
if command -v sha256sum >/dev/null; then
  sha256sum -c SHA256SUMS
else
  shasum -a 256 -c SHA256SUMS
fi

mkdir -p raw
cat nixl-1p3d-32114.tar.gz.part-* | tar -xzf - -C raw
```
