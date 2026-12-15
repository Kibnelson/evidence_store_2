# Upstream source provenance

The full source snapshots below are tracked as ordinary Git files in EvidenceStore.
The upstream URLs record where those files came from.

| Component | Tracked source | Official commit | Git tree |
| --- | --- | --- | --- |
| vllm | [vllm](checkouts/vllm/) | [`b24eda7127a9c5c317f699db3f580135eec7322b`](https://github.com/vllm-project/vllm/commit/b24eda7127a9c5c317f699db3f580135eec7322b) | `02eb2d498f23077281956678e4123b5283ac751a` |
| lmcache | [lmcache](checkouts/lmcache/) | [`bb3d7b6e935ae95811e72adf7741a97e816784b3`](https://github.com/LMCache/LMCache/commit/bb3d7b6e935ae95811e72adf7741a97e816784b3) | `9f21e82dd5254208b32c650a481c65be3b28ea07` |

The build uses the tracked source files directly in the disposable EvidenceStore checkout for the Slurm job. The original commit objects in `upstream/` support the optional source audit. The upstream license files remain in each snapshot.
