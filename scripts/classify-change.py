#!/usr/bin/env python3
"""Print docs-only or full for a PR's merge-base diff in the current repository."""

import argparse
import os
from pathlib import Path, PurePosixPath
import runpy
import subprocess
import sys


def documentation_path(path):
    if path.parent == PurePosixPath("."):
        return path.suffix in {".md", ".tex"}
    return path.parts[0] == "docs" and path.suffix in {
        ".md", ".tex", ".bib", ".pdf", ".png", ".jpg", ".jpeg", ".svg",
    }


def readme_examples(revision):
    extractor = runpy.run_path(str(Path(__file__).with_name("extract-readme-snippets.py")))
    readme = subprocess.check_output(["git", "show", f"{revision}:README.md"]).decode()
    return [extractor["extract_cpp_block"](readme, name)[0] for name in extractor["SNIPPETS"]]


def docs_only(base, head):
    start = subprocess.check_output(["git", "merge-base", base, head], text=True).strip()
    changed = subprocess.check_output(["git", "diff", "--name-only", "--no-renames", "-z", start, head, "--"])
    paths = [PurePosixPath(os.fsdecode(name)) for name in changed.split(b"\0") if name]
    if not paths or not all(documentation_path(path) for path in paths):
        return False
    if PurePosixPath("README.md") in paths:
        # CTest compiles these examples. A missing or malformed block also needs CI.
        return readme_examples(start) == readme_examples(head)
    return True


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("base")
    parser.add_argument("head")
    args = parser.parse_args()
    try:
        skip = docs_only(args.base, args.head)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(f"Using full CI: {error}", file=sys.stderr)
        skip = False
    print("docs-only" if skip else "full")
