"""Read the scientific tables from the actual XY HOTRG executable."""
import csv
from decimal import Decimal
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve()


def run(*args, success=True, cwd=None):
    p = subprocess.run([binary, *args], cwd=cwd, capture_output=True, text=True, timeout=90)
    assert (p.returncode == 0) == success, (p.args, p.stdout, p.stderr)
    return p.stdout


def rows(table):
    ids = [col["id"] for col in table["columns"]]
    return [dict(zip(ids, row)) for row in table["rows"]]


def tables(document):
    assert document["status"] == "complete"
    assert document["summary"]["outcome"] == "success"
    return {table["name"]: table["data"] for table in document["tables"]}


with tempfile.TemporaryDirectory() as tmp:
    record = Path(tmp) / "flow.json"
    run("--help", "--record", str(record))
    assert not record.exists()

    for destinations in (
        ("--output", record, "--write-counts", record),
        ("--record", "flow.json", "--write-counts", record),
        ("--export", "csv:flow.json", "--write-counts", "./flow.json"),
        ("--output", "./flow.json", "--export", "csv:flow.json", "--overwrite"),
    ):
        run("--window=0", "--rounds=1", *destinations, cwd=tmp, success=False)
        assert not record.exists(), destinations

    args = ("--window=0", "--rounds=1")
    counts = Path(tmp) / "counts"
    counts.symlink_to(record)
    run(*args, "--record", record, "--write-counts", counts, success=False)
    assert counts.is_symlink() and not record.exists()
    counts.unlink()

    record.symlink_to(counts)
    run(*args, "--record", record, "--overwrite", "--write-counts", counts, success=False)
    assert record.is_symlink() and not counts.exists()
    record.unlink()

    with counts.open("w") as stdout:
        p = subprocess.run([binary, *args, "--format=named-json", "--write-counts", counts],
                           stdout=stdout, stderr=subprocess.PIPE, timeout=90)
    assert p.returncode == 2 and counts.read_bytes() == b"", p.stderr
    counts.unlink()

    run(*args, "--quiet", "--write-counts", counts)
    assert counts.read_text().splitlines() == ["0:1", "0:1"]
    run(*args, "--quiet", "--counts", counts)
    counts.write_text("existing counts\n")
    run(*args, "--record", record, "--write-counts", counts, "--overwrite", success=False)
    assert counts.read_text() == "existing counts\n" and not record.exists()

    # The CSV receives one table while the record receives all the spectra.
    output = run("--window", "0", "--bond", "1", "--temperature", "0.001",
                 "--rounds", "2", "--format", "csv", "--record", str(record))
    flow = list(csv.DictReader(io.StringIO(output)))
    # M = 0 gives exactly 2 log(I_0(1000)) per site at every volume.
    exact = Decimal("1991.25461777973892934293552896")
    assert [row["log2_width"] for row in flow] == ["1", "2"]
    assert all(abs(Decimal(row["lnz_per_site"]) - exact) < Decimal("1e-11") for row in flow)
    assert all(row["x_q1"] == "" for row in flow)
    data = tables(json.loads(record.read_text()))
    assert len(rows(data["cuts"])) == len(rows(data["gram_spectrum"])) == 4
    assert all(row["x_q1"] is None for row in rows(data["flow"]))
    assert abs(Decimal(data["flow"]["summary"]["unit_lnz"]) - exact) < Decimal("1e-11")

    # A nonpositive transfer eigenvalue has no dimension even when the sector exists.
    hot = tables(json.loads(run("--window=3", "--bond=12", "--temperature=1.5", "--rounds=3",
                                "--block-rings=2,3", "--format=named-json")))
    assert any(row["twisted"] and row["dimension"] is None for row in rows(hot["block_rings"]))

    grid_args = ["--locate", "--rings", "1", "--window=0", "--bond=1", "--rounds=1"]
    scan_counts = Path(tmp) / "frozen.counts"
    scan = tables(json.loads(run(*grid_args, "--t-min=0.890", "--t-max=0.898", "--t-step=0.004",
                                 "--format=named-json", "--write-counts", scan_counts)))
    assert scan_counts.read_text().splitlines() == ["0:1", "0:1"]
    assert len(rows(scan["readings"])) == len(rows(scan["scan_times"])) == 3
    crossing, = rows(scan["crossings"])
    assert crossing["crossings"] == 0 and crossing["T_linear"] is None
    run(*grid_args, "--t-step=1e-30", success=False)
    run(*grid_args, "--t-max=inf", success=False)

    if "--fp128" in sys.argv[2:]:
        scan = tables(json.loads(run(*grid_args, "--precision=fp128", "--format=named-json",
                                     "--t-min=1", "--t-max=1.00000000000000000002", "--t-step=1e-20")))
        temps = [Decimal(row["temperature"]) for row in rows(scan["readings"])]
        assert len(temps) == 3 and temps[0] < temps[1] < temps[2]
