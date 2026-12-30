#!/usr/bin/env python3
"""Join declared numerical coverage to complete Google Test XML results."""

import argparse
from collections import Counter
from pathlib import Path
import xml.etree.ElementTree as ET


def test_result(test):
    failure = test.find("failure")
    if failure is None:
        failure = test.find("error")
    if failure is not None:
        return "failed", failure.attrib.get("message", "")
    skipped = test.find("skipped")
    if skipped is not None:
        return "unexpected_skip", skipped.attrib.get("message", "")
    if test.attrib.get("status") != "run" or test.attrib.get("result") != "completed":
        return "not_run", "registered probe was not executed"
    return "passed", ""


def read_matrix(source):
    root = ET.parse(source)
    actual = {}
    registry = None
    for test in root.iter("testcase"):
        suite = test.attrib.get("classname", "")
        if (suite in ("NumericalCoverage", "KrylovCoverage", "DmrgCoverage")
                and test.attrib["name"] == "RegisteredProbesMatchDeclaredMatrix"):
            if registry is not None:
                raise ValueError(f"multiple coverage registries in {source}")
            registry = test
            continue
        # Ordinary tests and unrelated typed fixtures share the Krylov executables.
        properties = {p.attrib["name"]: p.attrib["value"] for p in test.findall("properties/property")}
        if not (suite.startswith(("NumericalScalar/", "NumericalLinalg/", "NumericalKrylov/"))
                or suite.partition("/")[2].startswith(("Real", "Complex")) or "scalar" in properties):
            continue
        key = (suite.split("/")[0] + "." + test.attrib["name"],
               properties.get("scalar", suite.split("/")[-1]))
        if key in actual:
            raise ValueError(f"duplicate numerical result: {key}")
        actual[key] = (properties.get("backend"), *test_result(test))

    if registry is None:
        raise ValueError("missing coverage registry result in XML; run the unfiltered executable")
    registry_status, registry_reason = test_result(registry)
    manifest = registry.find("properties/property[@name='precision_matrix_v1']")
    if manifest is None or not manifest.attrib.get("value"):
        raise ValueError("missing precision matrix; the coverage registry test must execute")

    cells = []
    seen = set()
    for row in manifest.attrib["value"].splitlines():
        operation, scalar, backend, state, reason = row.split("\t", 4)
        key = (operation, scalar)
        if key in seen:
            raise ValueError(f"duplicate declared probe: {key}")
        seen.add(key)
        result = actual.pop(key, None)
        if state == "ready":
            if result is None:
                status, reason = "not_run", "expected probe missing from XML"
            else:
                actual_backend, status, reason = result
                backend = actual_backend or backend
        elif state in ("unsupported", "unavailable", "not_applicable"):
            status = state
            if result is not None:
                status, reason = "unexpected_test", f"probe registered despite declared {state} coverage"
        else:
            raise ValueError(f"unknown coverage state: {state}")
        cells.append((operation, scalar, backend, status, reason))

    for (operation, scalar), (backend, status, reason) in actual.items():
        cells.append((operation, scalar, backend or "unknown", "unexpected_test", "probe absent from coverage declaration"))
    if registry_status != "passed":
        cells.append((registry.attrib["classname"] + "." + registry.attrib["name"], "all", "registry",
                      registry_status, registry_reason))

    return cells


def report(*sources):
    cells = []
    seen = set()
    domains = Counter()
    counts = Counter()
    for source in sources:
        for operation, scalar, backend, status, reason in read_matrix(source):
            key = (operation, scalar)
            if key in seen:
                raise ValueError(f"duplicate probe across XML files: {key}")
            seen.add(key)
            counts[status] += 1
            # Aggregate only after checking each expected result. Keep failures
            # individually identifiable even in a large regression suite.
            if backend.startswith("KrylovCases::") and status in (
                    "passed", "unsupported", "unavailable", "not_applicable"):
                domains[backend, scalar, status, reason] += 1
            else:
                cells.append((operation, scalar, backend, status, reason))
    for (domain, scalar, status, reason), n in domains.items():
        unit = "test" if n == 1 else "tests"
        cells.append((f"{domain} ({n} {unit})", scalar, "Krylov", status, reason))

    lines = ["# Numerical precision results", "",
             ", ".join(f"{n} {s}" for s, n in sorted(counts.items())) + ".", "",
             "Results join the complete declared coverage matrix to actual execution. "
             "Unsupported, unavailable and inapplicable combinations are not registered tests or passes. "
             "Missing expected results are errors.", "",
             "| Operation | Scalar / precision | Backend | Result | Reason |",
             "| --- | --- | --- | --- | --- |"]
    for cell in sorted(cells):
        lines.append("| " + " | ".join(str(value).replace("|", "\\|").replace("\n", " ") for value in cell) + " |")
    failed = any(counts[state] for state in ("failed", "unexpected_skip", "not_run", "unexpected_test"))
    return "\n".join(lines) + "\n", failed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("xml", type=Path, nargs="+")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    text, failed = report(*args.xml)
    if args.output:
        args.output.write_text(text)
    else:
        print(text, end="")
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
