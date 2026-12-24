"""Qualify an RTX A5000 and derive its TokenDance harness from verified inputs."""

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import subprocess


def a5000_device():
    import torch

    count = torch.cuda.device_count()
    if count != 1:
        raise SystemExit(f"Expected one visible RTX A5000, found {count} CUDA devices.")
    device = torch.cuda.get_device_properties(0)
    arch = f"sm_{device.major}{device.minor}"
    if (device.name, arch) != ("NVIDIA RTX A5000", "sm_86"):
        raise SystemExit(f"Expected an NVIDIA RTX A5000 (sm_86), found {device.name} ({arch}).")
    if not 23 * 1024**3 <= device.total_memory <= 24 * 1024**3:
        raise SystemExit(f"Expected a 24 GiB class RTX A5000, found {device.total_memory} bytes.")
    return {
        "accelerator_count": count,
        "device_name": device.name,
        "device_arch": arch,
        "device_total_memory": device.total_memory,
    }


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def derive_harness(upstream, patch, output, device, workload=None):
    assets = json.loads((upstream / "assets.json").read_text())
    for name, expected in assets.items():
        if digest(upstream / name) != expected:
            raise SystemExit(f"The upstream TokenDance asset has changed: {name}")
    shutil.copytree(upstream, output)
    git_env = {key: value for key, value in os.environ.items() if not key.startswith("GIT_")}
    git_env["GIT_CEILING_DIRECTORIES"] = str(output.resolve().parent)
    subprocess.run(
        ["git", "apply", "--whitespace=error", str(patch)],
        cwd=output,
        env=git_env,
        check=True,
    )

    profile_path = output / "profile.json"
    profile = json.loads(profile_path.read_text())
    profile["source_pairs"]["a5000"] = deepcopy(profile["source_pairs"]["current"])
    cuda = deepcopy(profile["current_cuda"])
    cuda.update(image=None, target_volume=None)
    cuda["runtime"].update(target_volume=None, **device)
    profile["a5000_cuda"] = cuda

    workload_assets = {}
    if workload is not None:
        frozen = output / "workload"
        frozen.mkdir()
        for name in ("trace.jsonl", "manifest.json", "provenance.json"):
            relative = f"workload/{name}"
            target = output / relative
            shutil.copyfile(workload / name, target)
            workload_assets[relative] = digest(target)
        trace_hash = workload_assets["workload/trace.jsonl"]
        manifest_hash = workload_assets["workload/manifest.json"]
        manifest = json.loads((frozen / "manifest.json").read_text())
        provenance = json.loads((frozen / "provenance.json").read_text())
        if manifest.get("trace_sha256") != trace_hash:
            raise SystemExit("The workload trace SHA-256 differs from its manifest.")
        if (provenance.get("trace_sha256"), provenance.get("manifest_sha256")) != (
            trace_hash, manifest_hash
        ):
            raise SystemExit("The workload trace or manifest differs from its provenance.")
        if (
            provenance.get("upstream_trace_sha256") != profile["trace_sha256"]
            or provenance.get("tokenizer_revision") != profile["model_revision"]
            or provenance.get("tokenizer_sha256") != profile["model_files"]["tokenizer.json"]
        ):
            raise SystemExit("The workload provenance differs from the pinned trace or tokenizer.")
        profile.update(trace_sha256=trace_hash, manifest_sha256=manifest_hash)

    profile_path.unlink()
    write_json(profile_path, profile)

    # The collective harness imports the serial gate after checking its digest.
    serial = "harness/run_online_serial_pic_gate.py"
    common = output / "harness/collective_gate_common.py"
    text = common.read_text()
    if text.count(assets[serial]) != 1:
        raise SystemExit("Cannot derive the serial gate digest in the collective harness.")
    common.write_text(text.replace(assets[serial], digest(output / serial)))

    derived = {name: digest(output / name) for name in assets}
    derived.update(workload_assets)
    (output / "assets.json").unlink()
    write_json(output / "assets.json", derived)
    receipt = {
        "device": device,
        "upstream_assets_sha256": digest(upstream / "assets.json"),
        "upstream_profile_sha256": assets["profile.json"],
        "derived_profile_sha256": derived["profile.json"],
        "patch_sha256": digest(patch),
    }
    if workload_assets:
        receipt["workload_assets_sha256"] = workload_assets
    write_json(output / "evidencestore-a5000.json", receipt)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("probe")
    derive = commands.add_parser("derive")
    derive.add_argument("upstream", type=Path)
    derive.add_argument("patch", type=Path)
    derive.add_argument("output", type=Path)
    derive.add_argument("device_receipt", type=Path)
    derive.add_argument("--workload", type=Path)
    args = parser.parse_args()

    device = a5000_device()
    if args.action == "probe":
        import torch

        matrix = torch.ones((32, 32), device="cuda", dtype=torch.bfloat16)
        if (matrix @ matrix).min().item() != 32:
            raise SystemExit("The RTX A5000 BF16 CUDA smoke check failed.")
        print(json.dumps(device, indent=2))
        return

    expected = json.loads(args.device_receipt.read_text())
    if expected != device:
        raise SystemExit(f"GPU differs from the prepared A5000 runtime: {device!r}")
    derive_harness(args.upstream, args.patch.resolve(), args.output, device, args.workload)


if __name__ == "__main__":
    main()
