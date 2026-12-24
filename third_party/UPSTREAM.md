# TokenDance source provenance

These are the exact tracked trees used by the published current CUDA TokenDance profile. The original licenses and notices are included in each tree.

| Component | Snapshot | Git tree |
| --- | --- | --- |
| knlp harness | [6b001d620ec26451dd15e6054c70d518c0d69604](https://github.com/mcgrof/knlp/tree/6b001d620ec26451dd15e6054c70d518c0d69604) | `a98dfb86ddd6f4a04f2ddc93c165c6372bb45eae` |
| vLLM fork | [21ad334d124ea9258e6fc37fa10a275f4e706930](https://github.com/mcgrof/vllm/tree/21ad334d124ea9258e6fc37fa10a275f4e706930) | `a193cbd8e3b460b233a210baaf81a2c6c12e0a34` |
| LMCache fork | [643f8ca3962e0d02687ed9d0194e0915679b3c0b](https://github.com/mcgrof/LMCache/tree/643f8ca3962e0d02687ed9d0194e0915679b3c0b) | `6712036a58a4597bd0c1ad0d16bf3291b429d702` |

The committed trees live under [checkouts](checkouts). The [pins and commit payloads](upstream) let the [source launcher](../scripts/tokendance_sources.sh) reconstruct each independent detached Git checkout using only objects in this repository. This keeps the reference harness's original commit and clean-tree checks active. Develop changes in a separate local checkout or branch so a clean checkout remains available for the pinned experiment.

[EvidenceStore's runtime wrapper](../scripts/tokendance_reference.sh) runs the upstream Make targets and prepares the pinned wheel, model, and LMCache build around the local checkouts. The H100 runtime downloads locked packages and the pinned model weights during preparation.

For the RTX A5000, EvidenceStore builds the pinned LMCache source for `sm_86` with a private CUDA 13.0 development toolkit. It prepares a separate copy of the harness with an A5000 runtime profile and the original workload and acceptance criteria. [Profile derivation](../scripts/tokendance_a5000.py) · [Harness patch](../scripts/tokendance_a5000.patch)
