#!/usr/bin/env python3
"""Print docs-only or full for the Git diff from a supplied merge base to a PR head."""

import argparse
import os
from pathlib import PurePosixPath
import subprocess
import sys


def documentation_path(path):
    # Markdown is documentation wherever it lives. The root README's compiled
    # snippets are checked separately, and the Docs PR workflow validates the
    # links and Doxygen input of every page.
    if path.suffix == ".md":
        return True
    if path.parent == PurePosixPath("."):
        return path.suffix == ".tex"
    return path.parts[0] == "docs" and path.suffix in {
        ".md", ".tex", ".bib", ".pdf", ".png", ".jpg", ".jpeg", ".svg",
    }


def readme_examples(repo, revision):
    # The README's marked C++ blocks are compiled by CTest. Keep changes to a
    # marker, fence or block on the full CI path, including malformed examples.
    lines = iter(git(repo, "show", f"{revision}:README.md").decode().splitlines(keepends=True))
    blocks = []
    for line in lines:
        marker = line.strip()
        if not marker.startswith("<!-- tested-snippet:"):
            continue
        opening = next((line.strip() for line in lines if line.strip()), "")
        if opening != "```cpp":
            return None
        code = []
        for line in lines:
            if line.strip().startswith("```"):
                if line.strip() != "```" or not "".join(code).strip():
                    return None
                break
            code.append(line)
        else:
            return None
        blocks.append((marker, code))
    return blocks or None


def git(repo, *args):
    return subprocess.check_output(["git", "-C", repo, *args])


def full_ci_paths(repo, base, head):
    diff = ["diff", "--no-renames", "--ignore-submodules=none", "-z"]
    paths = git(repo, *diff, "--name-only", base, head, "--").split(b"\0")[:-1]
    if not paths:
        return ["empty diff"]

    full = {path for path in paths if not documentation_path(PurePosixPath(os.fsdecode(path)))}
    if len(full) != len(paths):
        # Even a documentation-shaped name can be a gitlink. Both old and new
        # modes matter for removals and type changes.
        raw = git(repo, *diff, "--raw", base, head, "--").split(b"\0")[:-1]
        for metadata, path in zip(raw[::2], raw[1::2], strict=True):
            old, new = metadata[1:].split()[:2]
            if b"160000" in (old, new):
                full.add(path)
            if path == b"README.md" and path not in full:
                if old != b"100644" or new != b"100644":
                    full.add(path)
                else:
                    before = readme_examples(repo, base)
                    if before is None or before != readme_examples(repo, head):
                        full.add(path)
    return [os.fsdecode(path) for path in sorted(full)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", required=True, help="Git directory or working tree")
    parser.add_argument("--explain", action="store_true", help="list the reasons for full CI on stderr")
    parser.add_argument("base", help="merge base")
    parser.add_argument("head", help="PR head")
    args = parser.parse_args()
    try:
        reasons = full_ci_paths(args.repo, args.base, args.head)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        print(error, file=sys.stderr)
        return 2
    if args.explain:
        for reason in reasons:
            print(reason, file=sys.stderr)
    print("full" if reasons else "docs-only")
    return 0


if __name__ == "__main__":
    sys.exit(main())
