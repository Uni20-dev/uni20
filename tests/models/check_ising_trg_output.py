"""Read the scientific tables from the actual Ising TRG executable."""
import csv
import io
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve()

FLOW_COLUMNS = ["log2_sites", "bond", "discarded", "lnz_per_site", "onsager_relative_error",
                "x1", "exact_x1", "x2", "exact_x2", "imaginary"]


def run(*args, success=True, cwd=None):
    p = subprocess.run([binary, *args], cwd=cwd, capture_output=True, text=True, timeout=600)
    assert (p.returncode == 0) == success, (p.args, p.stdout, p.stderr)
    return p.stdout


def rows(table):
    ids = [col["id"] for col in table["columns"]]
    return [dict(zip(ids, row)) for row in table["rows"]]


def tables(document):
    assert document["status"] == "complete"
    assert document["summary"]["outcome"] == "success"
    return {table["name"]: table["data"] for table in document["tables"]}


# Exact ln Z per site of the critical Ising model on the tori one coarse tensor closes into:
# one site, the two sites of the turned torus after one step, and 2 x 2 sites after two steps.
K = math.log1p(math.sqrt(2)) / 2
one_site = 2 * K + math.log(2)
two_sites = math.log(2 * (math.exp(4 * K) + math.exp(-4 * K))) / 2
four_sites = math.log(2 * math.exp(8 * K) + 12 + 2 * math.exp(-8 * K)) / 4

with tempfile.TemporaryDirectory() as tmp:
    record = Path(tmp) / "flow.json"
    run("--help", "--output", str(record))
    assert not record.exists()

    # Options no scalar type or flow can take are refused before a result file exists.
    for refused in (("--bond=4", "--steps=1", "--precision=fp64", "--bits=128"), ("--bond=4", "--steps=-1"),
                    ("--bond=0", "--steps=1"), ("--bond=4", "--steps=1", "--svd=jacobi"),
                    ("--svd=rsvd", "--oversampling=-1"), ("--svd=rsvd", "--power-iterations=-1"),
                    ("--svd=rsvd", "--seed=-1"),
                    ("--bond=4", "--steps=1", "--onsager-points=0"),
                    ("--bond=4", "--steps=1", "--onsager-points=3000000000"), ("--check", "--precision=fp32")):
        run(*refused, "--output", str(record), success=False)
        assert not record.exists(), refused
    for temperature in ("0", "-1", "nan", "inf", "warm"):
        run("--bond=4", "--steps=1", "--temperature", temperature, "--output", str(record), success=False)
        assert not record.exists(), temperature

    # The CSV receives the flow alone, while the named-JSON export receives every table.
    args = ("--bond=4", "--steps=4", "--onsager-points=16")
    output = run(*args, "--format=csv", "--export", f"named-json:{record}")
    flow = list(csv.DictReader(io.StringIO(output)))
    assert list(flow[0]) == FLOW_COLUMNS
    assert [row["log2_sites"] for row in flow] == ["1", "2", "3", "4"]
    # A bond of 4 holds the whole network of four sites, so the first two steps are exact.
    assert abs(float(flow[0]["lnz_per_site"]) - two_sites) < 1e-13
    assert abs(float(flow[1]["lnz_per_site"]) - four_sites) < 1e-13
    # Only an upright block, at an even step, closes into a strip with an exact spectrum.
    assert [row["exact_x1"] == "" for row in flow] == [True, False, True, False]
    assert [row["exact_x2"] == "" for row in flow] == [True, False, True, False]
    # After one step the two-site transfer matrix has two positive levels: X_1 but no X_2.
    assert all(row["x1"] != "" for row in flow)
    assert [row["x2"] == "" for row in flow] == [True, False, False, False]
    assert abs(float(flow[1]["x1"]) - float(flow[1]["exact_x1"])) < 1e-12

    data = tables(json.loads(record.read_text()))
    assert data["flow"]["metadata"]["svd"] == "dc-svd"
    assert "seed" not in data["flow"]["metadata"]
    assert set(data) == {"flow", "cuts", "timing"}
    stored = rows(data["flow"])
    assert [col["id"] for col in data["flow"]["columns"]] == FLOW_COLUMNS
    assert [row["log2_sites"] for row in stored] == [1, 2, 3, 4]
    assert [row["exact_x1"] is None for row in stored] == [True, False, True, False]
    assert [row["x2"] is None for row in stored] == [True, False, False, False]
    assert [float(row["lnz_per_site"]) for row in stored] == [float(row["lnz_per_site"]) for row in flow]
    assert abs(float(data["flow"]["summary"]["unit_lnz"]) - one_site) < 1e-13
    cuts = rows(data["cuts"])
    assert [row["log2_sites"] for row in cuts] == [1, 2, 3, 4]
    # Wide integers are decimal strings in JSON, as the real values are.
    assert all(1 <= int(row["bond_y"]) <= 4 and 1 <= int(row["bond_x"]) <= 4 for row in cuts)
    assert all(0 <= float(row["discarded"]) < 1 and 0 <= float(row["gap"]) <= 1 for row in cuts)
    assert float(cuts[0]["discarded"]) < 1e-13 and float(cuts[1]["discarded"]) < 1e-13
    assert [row["phase"] for row in rows(data["timing"])] == [
        "total", "contractions", "axis regroupings", "svd of the cuts"]

    def randomized(seed):
        result = tables(json.loads(run(*args, "--format=named-json", "--svd=rsvd", f"--seed={seed}",
                                       "--oversampling=2", "--power-iterations=1")))
        metadata = result["flow"]["metadata"]
        assert metadata["svd"] == "rsvd" and int(metadata["seed"]) == seed
        assert int(metadata["oversampling"]) == 2 and int(metadata["power_iterations"]) == 1
        values = [float(row["lnz_per_site"]) for row in rows(result["flow"])]
        assert abs(values[0] - two_sites) < 1e-13 and abs(values[1] - four_sites) < 1e-13
        return values

    assert randomized(17) == randomized(17)

    # An existing result file is replaced only on request.
    run(*args, "--quiet", "--output", str(record), "--format=named-json", success=False)
    run(*args, "--quiet", "--output", str(record), "--format=named-json", "--overwrite")
    assert set(tables(json.loads(record.read_text()))) == {"flow", "cuts", "timing"}

    # A bond of one carries a single level, so no scaling dimension can be read.
    single = tables(json.loads(run("--bond=1", "--steps=2", "--onsager-points=16", "--format=named-json")))
    assert all(row["x1"] is None and row["x2"] is None for row in rows(single["flow"]))
    assert rows(single["flow"])[1]["exact_x1"] is not None

    # Away from the tabulated temperatures there is no exact strip at any step.
    off = tables(json.loads(run(*args, "--temperature=1.1", "--format=named-json")))
    assert all(row["exact_x1"] is None and row["x1"] is not None for row in rows(off["flow"]))

    checks = tables(json.loads(run("--check", "--format=named-json")))
    assert set(checks) == {"checks", "strip_readings", "dispatch"}
    results = rows(checks["checks"])
    # A build without dispatch diagnostics observes no backend: no dispatch rows and no check D.
    dispatch = rows(checks["dispatch"])
    assert len(results) == (31 if dispatch else 30) and all(row["passed"] is True for row in results), results
    assert checks["checks"]["summary"]["failed"] == "0"
    assert len({row["check"] for row in results}) == len(results)
    assert len(rows(checks["strip_readings"])) == 12
    assert not dispatch or any(row["operation"] == "contract" and "gemm" in row["backend"] for row in dispatch)
