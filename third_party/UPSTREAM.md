# Upstream source provenance

The full source snapshots below are tracked as ordinary Git files in EvidenceStore.
The upstream URLs record where those files came from.

| Component | Tracked source | Official commit | Git tree |
| --- | --- | --- | --- |
| vllm | [vllm](checkouts/vllm/) | [`b24eda7127a9c5c317f699db3f580135eec7322b`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) | `02eb2d498f23077281956678e4123b5283ac751a` |
| lmcache | [lmcache](checkouts/lmcache/) | [`bb3d7b6e935ae95811e72adf7741a97e816784b3`](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3) | `9f21e82dd5254208b32c650a481c65be3b28ea07` |
| lmcache_inprocess | [lmcache_inprocess](checkouts/lmcache_inprocess/) | [`ad47085138cc38cdb67bffb88234ce8fdda9d8b3`](https://github.com/LMCache/LMCache_inprocess/commit/ad47085138cc38cdb67bffb88234ce8fdda9d8b3) | `92d05136fbf57e544a1263e78d99c1a697dd5346` |

The build uses the tracked source files directly in the disposable EvidenceStore checkout for the Slurm job. The original commit objects in `upstream/` support the optional source audit. The upstream license files remain in each snapshot.

The LMCache Core pin describes as `v0.5.9-74-gbb3d7b6` and builds with distribution version `0.5.10.dev74`. The InProcess pin is the upstream `v0.1.0rc4` release. Its vLLM adapter shim imports the in-process engine and uses Core's CUDA extensions. [InProcess compatibility contract](https://github.com/LMCache/LMCache_inprocess/blob/ad47085138cc38cdb67bffb88234ce8fdda9d8b3/README.md)
