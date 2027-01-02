"""Compare charge-resolved HOTRG records from CPU and CUDA in the same build.

Usage: check_hotrg_cuda.py BINARY xy|clock-potts
"""
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

binary, program = Path(sys.argv[1]).resolve(), sys.argv[2]


def command(execution, *args):
    return subprocess.run([binary, "--execution=" + execution, "--format=named-json", *args],
                          capture_output=True, text=True, timeout=600)


def run(execution, *args):
    process = command(execution, *args)
    if execution == "cuda" and process.returncode == 77:
        sys.exit(77)
    assert process.returncode == 0, (process.args, process.stderr)
    record = json.loads(process.stdout)
    assert record["status"] == "complete" and record["summary"]["outcome"] == "success"
    tables = {table["name"]: table["data"] for table in record["tables"]}
    assert tables["flow"]["metadata"]["execution"] == execution
    if execution == "cuda":
        metadata = tables["flow"]["metadata"]
        assert int(metadata["cuda_device"]) == 0
        for key in ("cudart", "cublas", "cusolver", "cutensor"):
            assert metadata[key + "_version"] and metadata[key + "_path"]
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
            if key in ("max_residual", "residual") and value is not None:
                assert 0 <= float(right[key]) < 1e-9, right
            elif key in measures and value is not None:
                assert math.isclose(float(right[key]), float(value), rel_tol=1e-9, abs_tol=1e-10), (name, left, right)
            else:
                # Includes charge, level number, kept flag, cut counts and absent levels.
                assert value == right[key], (name, left, right)


def cut_ratios(tables):
    """The smallest kept weight over the largest dropped weight at each cut: near 1, rounding chooses the states."""
    kept, dropped = {}, {}
    for row in rows(tables["gram_spectrum"]):
        cut, weight = (row["log2_width"], row["axis"]), float(row["weight"])
        if row["kept"]:
            kept[cut] = min(kept.get(cut, weight), weight)
        else:
            dropped[cut] = max(dropped.get(cut, weight), weight)
    return {cut: kept[cut] / dropped[cut] for cut in kept if dropped.get(cut, 0) > 0}


def flow(measures, *args):
    device, host = run("cuda", *args), run("cpu", *args)
    try:
        for name, columns in measures.items():
            compare(host, device, name, columns)
    except AssertionError:
        print("kept / dropped weight at each cut on the host:", cut_ratios(host), file=sys.stderr)
        raise
    return host, device


def refuse_an_invisible_device():
    process = command("cuda", "--cuda-device=4096", "--rounds=1")
    if process.returncode == 77:
        sys.exit(77)
    assert process.returncode == 2 and "--cuda-device is not visible" in process.stderr, process.stderr


def xy():
    measures = {"flow": {"lnz_per_site", "discard_y", "discard_x", "x_q0", "x_q1"},
                "cuts": {"trace", "discarded"},
                "gram_spectrum": {"weight"},
                "ring_eigenvalues": {"eigenvalue", "dimension"}}
    host, device = flow(measures, "--window=1", "--bond=4", "--rounds=1", "--block-rings=2,3", "--profile")
    compare(host, device, "block_rings", {"dimension"})
    levels = rows(device["block_rings"])
    assert len(levels) == 12
    assert {(row["m"], row["twisted"]) for row in levels} == {(2, False), (2, True), (3, False), (3, True)}
    profile = {row["phase"]: row for row in rows(device["profile"])}
    for phase in ("gram", "cut_svd", "cut_materialization", "update", "ring_one", "arnoldi", "ring_matvec"):
        row = profile[phase]
        assert int(row["calls"]) > 0 and float(row["inclusive_seconds"]) > 0, row

    # Non-unit block dimensions and a second round exercise the selected factors again.
    _, device = flow(measures, "--window=2", "--bond=9", "--rounds=2")
    assert "profile" not in device

    for cut in ("eigh", "selected-eigh"):
        flow(measures, "--window=2", "--bond=9", "--rounds=3", "--gram-cut=" + cut)


def clock_potts():
    measures = {"flow": {"discarded_y", "discarded_x", "lnz_per_site"},
                "cuts": set(),
                "gram_spectrum": {"weight"},
                "levels": {"eigenvalue", "X"}}
    # Near the critical points. At bond 12 every cut that drops states lies in a gap: the kept weight is at least
    # 1.8 times the dropped one, so the multiplets of the models stay whole and rounding chooses no state.
    models = (("--model=potts", "--q=3", "--temperature=0.994972861071817"),
              ("--model=clock", "--q=4", "--temperature=1.134592657106511"))
    without_levels = {name: columns for name, columns in measures.items() if name != "levels"}
    for model in models:
        for rule in ("pairs", "global"):
            host, _ = flow(without_levels, *model, "--rule=" + rule, "--bond=12", "--rounds=3", "--levels=0")
            assert min(cut_ratios(host).values()) > 1.8, cut_ratios(host)
        # The rings take most of the time on a device, so they are read after one round only.
        _, device = flow(measures, *model, "--bond=12", "--rounds=1", "--levels=2")
        levels = rows(device["levels"])
        assert {row["m"] for row in levels} == {1, 2, 3}
        assert all(row["converged"] for row in levels), levels

    # The default takes the leading eigenpairs only. The other factorizations list the whole spectrum.
    for cut in ("svd", "eigh"):
        flow(without_levels, *models[0], "--bond=12", "--rounds=3", "--levels=0", "--gram-cut=" + cut)

    # A counts file written on the CPU gives the same sectors on the device. With selected-eigh, the two runs would
    # compute different numbers of candidates, so their spectra could not be compared.
    with tempfile.TemporaryDirectory() as directory:
        counts = Path(directory) / "counts"
        args = (*models[0], "--rounds=3", "--rings=1", "--gram-cut=eigh")
        written = run("cpu", *args, "--bond=12", "--write-counts", str(counts))
        read = run("cuda", *args, "--bond=4", "--counts", str(counts))
        for name in ("flow", "cuts", "gram_spectrum", "levels"):
            compare(written, read, name, measures[name])

    # Single precision, against double precision.
    single = run("cuda", *models[0], "--precision=fp32", "--bond=12", "--rounds=3", "--levels=0")
    double = run("cpu", *models[0], "--bond=12", "--rounds=3", "--levels=0")
    assert [row["counts"] for row in rows(single["cuts"])] == [row["counts"] for row in rows(double["cuts"])]
    for left, right in zip(rows(double["flow"]), rows(single["flow"])):
        assert math.isclose(float(left["lnz_per_site"]), float(right["lnz_per_site"]), rel_tol=1e-5), (left, right)

    # No round, and no ring.
    assert rows(run("cuda", "--rounds=0")["flow"]) == []
    assert "levels" not in run("cuda", "--rounds=1", "--levels=0")


refuse_an_invisible_device()
{"xy": xy, "clock-potts": clock_potts}[program]()
