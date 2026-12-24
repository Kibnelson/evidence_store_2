"""Initialize a fresh raw run directory."""

import argparse
import json
import sys
from pathlib import Path

from schema import SCHEMA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["init"])
    parser.add_argument("raw", type=Path)
    parser.add_argument("--run", required=True)
    parser.add_argument("--metadata", type=Path)
    args = parser.parse_args()
    try:
        manifest = json.loads(args.metadata.read_text()) if args.metadata else {}
        if not isinstance(manifest, dict) or not args.run:
            raise ValueError("Provide a run ID and JSON object metadata")
        args.raw.mkdir(mode=0o700, parents=True)
        for directory in ("streams", "health"):
            (args.raw / directory).mkdir(mode=0o700)
        manifest.update({"schema": SCHEMA, "run": args.run})
        (args.raw / "manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True, allow_nan=False) + "\n")
    except (OSError, ValueError) as error:
        print(f"Could not initialize capture: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
