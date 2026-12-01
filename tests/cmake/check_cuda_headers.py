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


# A marker identifies the package, so headers such as vector_types.h and
# extensionless CCCL headers are covered by their owner's complete file list.
CUDA_MARKERS = {
    "cuda.h", "cuda_runtime_api.h", "cuComplex.h", "cublas_v2.h", "cufft.h", "cufile.h",
    "cupti.h", "curand.h", "cusolverDn.h", "cusparse.h", "npp.h", "nvrtc.h", "nvjpeg.h",
    "nvJitLink.h", "nvFatbin.h", "nvPTXCompiler.h", "nvToolsExt.h", "nvml.h",
}
CUDA_SUBTREES = {"cccl", "cooperative_groups", "crt", "cub", "cuda", "nv", "nvtx3", "thrust"}


def shared_include_ownership(directory, sysroot):
    include = "/" + directory.relative_to(sysroot).as_posix() + "/"
    if (sysroot / "var/lib/dpkg/status").is_file():
        query = ["dpkg-query", f"--admindir={sysroot}/var/lib/dpkg", "-S", include + "*"]
    else:
        databases = (sysroot / "usr/lib/sysimage/rpm", sysroot / "var/lib/rpm")
        rpm_db = next((db for db in databases if db.is_dir()), None)
        if rpm_db is None:
            raise ValueError(f"no package ownership database for shared CUDA include directory {directory}")
        query = ["rpm", "--dbpath", str(rpm_db), "-qa", "--qf", "[%{=NAME}: %{FILENAMES}\\n]"]
    result = subprocess.run(query, capture_output=True, text=True)
    if result.returncode:
        raise ValueError(f"cannot read package ownership for {directory}: {result.stderr.strip()}")

    owners = {}
    cuda_packages = set()
    for line in result.stdout.splitlines():
        packages, separator, filename = line.partition(": ")
        if not separator or not filename.startswith(include):
            continue
        name = filename[len(include):]
        packages = tuple(packages.split(", "))
        owners.setdefault(name, set()).update(packages)
        subtree, slash, _ = name.partition("/")
        if name in CUDA_MARKERS or (slash and subtree in CUDA_SUBTREES):
            cuda_packages.update(packages)
    if "cuda_runtime_api.h" not in owners:
        raise ValueError(f"cannot establish ownership of cuda_runtime_api.h in {directory}")
    return {name: not cuda_packages.isdisjoint(packages) for name, packages in owners.items()}


def toolkit_header_predicate(build, includes):
    dedicated = set()
    shared = {}
    for root in includes:
        if not root or not Path(root).is_dir():
            raise ValueError(f"invalid CUDA toolkit include directory: {root!r}")
        directory = Path(root).resolve()
        prefixes = {os.path.abspath(root) + os.sep, str(directory) + os.sep}
        for suffix in (("usr", "include"), ("usr", "local", "include")):
            if directory.parts[-len(suffix):] == suffix:
                ownership = shared_include_ownership(directory, directory.parents[len(suffix) - 1])
                shared.update((prefix, ownership) for prefix in prefixes)
                break
        else:
            dedicated.update(prefixes)
    dedicated = tuple(dedicated)

    @lru_cache(maxsize=None)
    def in_toolkit(path):
        absolute = os.path.abspath(os.path.join(build, path))
        paths = (absolute, os.path.realpath(absolute))
        if any(candidate.startswith(dedicated) for candidate in paths):
            return True
        # Consult both spellings: distro alternatives and include-directory
        # symlinks can leave only one of them in the ownership database.
        matches = [owners.get(candidate[len(prefix):])
                   for prefix, owners in shared.items() for candidate in paths if candidate.startswith(prefix)]
        if matches and all(match is None for match in matches):
            raise ValueError(f"unknown package ownership for header {absolute}")
        return any(matches)

    return in_toolkit


def check(args):
    in_toolkit = toolkit_header_predicate(args.build, args.includes)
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
