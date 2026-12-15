# Upstream source provenance

The full source snapshots below are tracked as ordinary Git files in EvidenceStore.
The upstream URLs record where those files came from.

| Component | Tracked source | Official commit | Git tree |
| --- | --- | --- | --- |
| vllm | [vllm](checkouts/vllm/) | [`b24eda7127a9c5c317f699db3f580135eec7322b`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) | `02eb2d498f23077281956678e4123b5283ac751a` |
| lmcache | [lmcache](checkouts/lmcache/) | [`042d47abdef0d460cf2cb0d5720e8a59280cda8a`](https://github.com/LMCache/LMCache/commit/042d47abdef0d460cf2cb0d5720e8a59280cda8a) | `a24b9ee5ff143fc3bf946407d0f2a4c4f96f36b3` |

The build uses the tracked source files directly in the disposable EvidenceStore checkout for the Slurm job. The original commit objects in `upstream/` support the optional source audit. The upstream license files remain in each snapshot.
