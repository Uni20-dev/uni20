"""Compare charge-resolved XY flow records from CPU and CUDA in the same build."""
import json
import math
import subprocess
import sys


def run(execution, *args):
    cmd = [sys.argv[1], "--execution=" + execution, "--format=named-json", *args]
    process = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if execution == "cuda" and process.returncode == 77:
        sys.exit(77)
    assert process.returncode == 0, (cmd, process.stderr)
    record = json.loads(process.stdout)
    assert record["status"] == "complete" and record["summary"]["outcome"] == "success"
    tables = {table["name"]: table["data"] for table in record["tables"]}
    assert tables["flow"]["metadata"]["execution"] == execution
    if execution == "cuda":
        assert int(tables["flow"]["metadata"]["cuda_device"]) == 0
    return tables


def rows(table):
    columns = [column["id"] for column in table["columns"]]
    return [dict(zip(columns, row)) for row in table["rows"]]


def compare(host, device, name, measures):
    expected, actual = rows(host[name]), rows(device[name])
    assert len(expected) == len(actual) > 0, (name, len(expected), len(actual))
    for left, right in zip(expected, actual):
        assert left.keys() == right.keys()
        for key, value in left.items():
            if key == "seconds":
                continue
            if key == "max_residual":
                assert 0 <= float(right[key]) < 1e-9, right
            elif key in measures and value is not None:
                assert math.isclose(float(right[key]), float(value), rel_tol=1e-9, abs_tol=1e-10), (name, left, right)
            else:
                # Includes charge, level number, kept flag, cut counts and absent levels.
                assert value == right[key], (name, left, right)


def flow(*args):
    device, host = run("cuda", *args), run("cpu", *args)
    compare(host, device, "flow", {"lnz_per_site", "discard_y", "discard_x", "x_q0", "x_q1"})
    compare(host, device, "cuts", {"trace", "discarded"})
    compare(host, device, "gram_spectrum", {"weight"})
    compare(host, device, "ring_eigenvalues", {"eigenvalue", "dimension"})
    return host, device


host, device = flow("--window=1", "--bond=4", "--rounds=1", "--block-rings=2,3", "--profile")
compare(host, device, "block_rings", {"dimension"})
levels = rows(device["block_rings"])
assert len(levels) == 12
assert {(row["m"], row["twisted"]) for row in levels} == {(2, False), (2, True), (3, False), (3, True)}
profile = {row["phase"]: row for row in rows(device["profile"])}
for phase in ("gram", "cut_svd", "cut_materialization", "update", "ring_one", "arnoldi", "ring_matvec"):
    row = profile[phase]
    assert int(row["calls"]) > 0 and float(row["inclusive_seconds"]) > 0, row

# Non-unit block dimensions and a second round exercise the selected factors again.
_, device = flow("--window=2", "--bond=9", "--rounds=2")
assert "profile" not in device

for cut in ("eigh", "selected-eigh"):
    flow("--window=2", "--bond=9", "--rounds=3", "--gram-cut=" + cut)
