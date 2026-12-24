"""Report and stage source-matched trace attachments."""

import argparse
import hashlib
import json
from pathlib import Path

from adapters.catalog import CATALOG, UNSUPPORTED, UPSTREAM
from adapters.patches import transform

BOOTSTRAP = """\
import json
import os
import sys
from pathlib import Path

if os.environ.get("KVTRACE_DIR") and os.environ.get("KVTRACE_ROLE"):
    try:
        from adapters.runtime import activate

        here = Path(__file__).resolve().parent
        plan = json.loads((here / "install-plan.json").read_text(encoding="utf-8"))
        if Path(os.environ["KVTRACE_DIR"]).resolve() != Path(plan["raw"]):
            raise ValueError("Trace adapter overlay belongs to a different run")
        activate(plan)
    except Exception as error:
        print(f"KV tracing adapter unavailable: {error}", file=sys.stderr)
"""


def declared_pins(deployment):
    location = deployment / "third_party/upstream/sources.tsv"
    pins = {}
    for line in location.read_text(encoding="utf-8").splitlines():
        name, commit, tree = line.split("\t")
        pins[name] = {"commit": commit, "tree": tree}
    return pins


def plan(deployment):
    deployment = deployment.resolve()
    if not deployment.is_dir():
        raise ValueError(f"Deployment checkout unavailable: {deployment}")
    try:
        observed_pins = declared_pins(deployment)
    except (OSError, ValueError) as error:
        observed_pins = {"error": str(error)}
    verified_pins = all(observed_pins.get(name) == pin for name, pin in UPSTREAM.items())
    entries = []
    for adapter in CATALOG:
        entry = adapter.receipt()
        entry.update(verdict="unsupported")
        try:
            path = deployment / adapter.path
            data = path.read_bytes()
            observed = hashlib.sha256(data).hexdigest()
            entry["observed_sha256"] = observed
            if not verified_pins:
                raise ValueError("Deployment upstream pins differ from the reviewed pair")
            if observed != adapter.sha256:
                raise ValueError("Deployment source digest does not match the reviewed module")
            if adapter.method == "overlay":
                compile(transform(adapter.module, data.decode("utf-8")), str(path), "exec")
            entry.update(verdict="staged")
        except (OSError, ValueError, SyntaxError) as error:
            entry["reason"] = str(error)
        entries.append(entry)
    return {"schema": "1.0", "deployment": str(deployment), "expected_pins": UPSTREAM,
            "observed_pins": observed_pins, "adapters": entries, "unsupported": UNSUPPORTED,
            "remove": "Restart without the run-local sitecustomize path and KVTRACE variables."}


def stage(deployment, raw, overlay):
    raw, overlay = raw.resolve(), overlay.resolve()
    if not (raw / "manifest.json").is_file():
        raise ValueError("Initialize raw/manifest.json before staging adapters")
    if (raw / "install-plan.json").exists():
        raise ValueError("This trace run already has an install plan")
    receipt = {**plan(deployment), "raw": str(raw), "overlay": str(overlay)}
    overlay.mkdir(mode=0o700, parents=True)
    body = json.dumps(receipt, indent=2) + "\n"
    (overlay / "install-plan.json").write_text(body, encoding="utf-8")
    (overlay / "sitecustomize.py").write_text(BOOTSTRAP, encoding="utf-8")
    (raw / "install-plan.json").write_text(body, encoding="utf-8")
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name in ("plan", "stage"):
        command = commands.add_parser(name)
        command.add_argument("--deployment", type=Path, required=True)
        if name == "stage":
            command.add_argument("--raw", type=Path, required=True)
            command.add_argument("--overlay", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.command == "plan":
            print(json.dumps(plan(args.deployment), indent=2))
        else:
            stage(args.deployment, args.raw, args.overlay)
    except (OSError, ValueError) as error:
        parser.exit(1, f"KV tracing installer: {error}\n")


if __name__ == "__main__":
    main()
