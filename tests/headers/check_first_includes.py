"""Preprocess first-include probes with the commands CMake generated for this configuration."""

import argparse
import concurrent.futures
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys


def preprocess(entry):
    command = entry.get("arguments") or shlex.split(entry["command"])
    command[command.index("-c")] = "-E"
    command[command.index("-o") + 1] = os.devnull
    run = subprocess.run(command, cwd=entry["directory"], capture_output=True, text=True)
    if run.returncode:
        return f"{entry['file']}:\n{run.stdout}{run.stderr}"
    return ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--probes", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    expected = set()
    skipped = []
    for line in args.manifest.read_text().splitlines():
        kind, header = line.split(" ", 1)
        if kind == "skip":
            skipped.append(header)
        else:
            expected.add(f"{header}.{kind}")
    entries = []
    actual = set()
    probe_dir = args.probes.resolve()
    for entry in json.loads((args.build / "compile_commands.json").read_text()):
        path = (Path(entry["directory"]) / entry["file"]).resolve()
        if path.is_relative_to(probe_dir):
            entries.append(entry)
            actual.add(path.relative_to(probe_dir).as_posix())
    if not expected or actual != expected or len(entries) != len(expected):
        sys.exit(f"First-include compile database mismatch: missing {sorted(expected - actual)}, "
                 f"unexpected {sorted(actual - expected)}, {len(entries)} commands for {len(expected)} probes")
    for header in skipped:
        print(f"Skipped {header}")
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        errors = [error for error in pool.map(preprocess, entries) if error]
    for error in errors:
        print(error, file=sys.stderr)
    print(f"First includes: {len(entries)} translation units, {len(skipped)} headers skipped, {len(errors)} failures")
    return bool(errors)


if __name__ == "__main__":
    sys.exit(main())
