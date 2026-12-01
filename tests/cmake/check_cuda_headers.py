"""Check compiler dependencies of test/example targets that do not link a CUDA backend."""

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from functools import lru_cache
from pathlib import Path


BACKENDS = {"uni20_backend_cuda", "uni20_backend_cublas", "uni20_backend_cusolver"}


def read_reply(path):
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as error:
        raise ValueError(f"invalid CMake File API reply in {path}: {error}") from error


def host_targets(build, config):
    reply = build / ".cmake/api/v1/reply"
    index_file = max(reply.glob("index-*.json"), default=None)
    if index_file is None:
        raise ValueError(f"no CMake File API index in {reply}")
    index = read_reply(index_file)
    model = next((obj for obj in index.get("objects", []) if obj["kind"] == "codemodel"
                  and obj["version"]["major"] == 2), None)
    if model is None:
        raise ValueError(f"no codemodel v2 in {index_file}")
    configurations = read_reply(reply / model["jsonFile"])["configurations"]
    targets = next((cfg["targets"] for cfg in configurations if cfg["name"] == config), None)
    if targets is None:
        available = [cfg["name"] for cfg in configurations]
        raise ValueError(f"configuration {config!r} missing from CMake codemodel; available: {available}")
    # Record reverse link edges. Starting from the backends also handles cycles
    # of static libraries without assuming that the link graph is a tree.
    consumers = {}
    by_name = {}
    for entry in targets:
        target = read_reply(reply / entry["jsonFile"])
        by_name[target["name"]] = target["id"]
        graph = target["backtraceGraph"]
        for dep in target.get("dependencies", []):
            trace = dep.get("backtrace")
            if trace is None:
                continue
            node = graph["nodes"][trace]
            command = graph["commands"][node["command"]] if "command" in node else ""
            if command in {"target_link_libraries", "link_libraries"}:
                consumers.setdefault(dep["id"], []).append(target["id"])
    pending = [by_name[name] for name in BACKENDS if name in by_name]
    linked = set()
    while pending:
        target = pending.pop()
        if target not in linked:
            linked.add(target)
            pending.extend(consumers.get(target, []))
    return {name: target not in linked for name, target in by_name.items()}


def ninja_deps(build, ninja, objects):
    result = subprocess.run([ninja, "-t", "deps", *objects], cwd=build, check=True,
                            stdout=subprocess.PIPE, text=True)
    obj = None
    seen = set()
    for line in result.stdout.splitlines():
        if line.startswith("    ") and obj is not None:
            yield obj, line[4:]
        elif line:
            match = re.fullmatch(r"(.+): #deps [1-9]\d*, .* \(VALID\)", line)
            if not match:
                raise ValueError(f"missing or stale compiler dependencies: {line}")
            obj = match.group(1)
            seen.add(obj)
    if seen != objects.keys():
        raise ValueError(f"incomplete Ninja dependency records: {sorted(objects.keys() - seen)}")


def make_deps(build, objects):
    for obj in objects:
        depfile = build / (obj + ".d")
        rule = depfile.read_text().replace("\\\n", " ").strip().partition("\n")[0]
        if not rule:
            raise ValueError(f"empty compiler dependency file: {depfile}")
        output, separator, deps = rule.partition(":")
        try:
            outputs = shlex.split(output)
            dependencies = shlex.split(deps)
        except ValueError as error:
            raise ValueError(f"invalid dependency rule in {depfile}: {error}") from error
        if not separator or not outputs or not dependencies:
            raise ValueError(f"incomplete dependency rule in {depfile}: {rule}")
        expected = build / obj
        if expected.resolve() not in {(build / path).resolve() for path in outputs}:
            raise ValueError(f"{depfile} names {outputs!r} as output; expected {obj!r}")
        if not expected.is_file():
            raise ValueError(f"missing compiled object: {expected}")
        for dep in dependencies:
            yield obj, dep


def check(args):
    for root in args.includes:
        if not root or not Path(root).is_dir():
            raise ValueError(f"invalid CUDA toolkit include directory: {root!r}")
    hosts = host_targets(args.build, args.config)
    targets = set()
    objects = {}
    for line in args.manifest.read_text().splitlines():
        if line.startswith("target "):
            target = line[len("target "):]
            if target not in hosts:
                raise ValueError(f"target {target!r} from {args.manifest} missing in configuration {args.config!r}")
            host = hosts[target]
        elif line and host:
            targets.add(target)
            objects[os.path.relpath(line, args.build)] = target
    if not objects:
        raise ValueError("no host-only test/example objects found")

    roots = tuple({path + os.sep for root in args.includes
                   for path in (os.path.abspath(root), os.path.realpath(root))})

    @lru_cache(maxsize=None)
    def in_toolkit(path):
        absolute = os.path.abspath(os.path.join(args.build, path))
        return absolute.startswith(roots) or os.path.realpath(absolute).startswith(roots)

    if args.generator.startswith("Ninja"):
        dependencies = ninja_deps(args.build, args.make_program, objects)
    else:
        dependencies = make_deps(args.build, objects)
    leaks = {}
    for obj, dep in dependencies:
        if in_toolkit(dep):
            leaks.setdefault(obj, dep)
    print(f"Checked {len(objects)} objects from {len(targets)} host-only test/example targets.")
    for obj, dep in sorted(leaks.items()):
        print(f"{objects[obj]}: {obj} includes {dep}", file=sys.stderr)
    return bool(leaks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build", type=Path, required=True)
    parser.add_argument("--config", required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--generator", required=True)
    parser.add_argument("--make-program", required=True)
    parser.add_argument("--includes", nargs="+", required=True)
    try:
        sys.exit(check(parser.parse_args()))
    except (OSError, ValueError) as error:
        sys.exit(f"CUDA header audit: {error}")
