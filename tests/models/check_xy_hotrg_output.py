"""Read the scientific tables from the actual XY HOTRG executable."""
import csv
from decimal import Decimal, localcontext
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve()


def run(*args, success=True, cwd=None, env=None):
    p = subprocess.run([binary, *args], cwd=cwd, env=env, capture_output=True, text=True, timeout=600)
    assert (p.returncode == 0) == success, (p.args, p.stdout, p.stderr)
    return p.stdout


def refused(*args):
    p = subprocess.run([binary, *args], capture_output=True, text=True, timeout=600)
    assert p.returncode == 2, (p.args, p.returncode, p.stdout, p.stderr)
    return p.stderr


def number(value):
    # named JSON writes an mpreal as its digits together with its precision.
    return value["value"] if isinstance(value, dict) else value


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
                           stdout=stdout, stderr=subprocess.PIPE, timeout=600)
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
    metadata = data["flow"]["metadata"]
    # Compare complete provider strings independently of the caller's terminal width.
    info = run("--build-info", env={**os.environ, "COLUMNS": "4096"})
    report = info.split("Loaded libraries", 1)[1]
    assert metadata["tbb_name"] == "oneTBB"
    expected = ("tbb", "blas") if "--blas" in sys.argv else ("tbb",)
    for key in expected:
        assert metadata[key + "_name"] in report
        assert metadata[key + "_path"] and metadata[key + "_path"] in report
        if metadata[key + "_path"] != "(static)" and metadata[key + "_name"] in ("oneTBB", "MKL", "OpenBLAS", "BLIS"):
            version = metadata[key + "_version"]
            assert version and version in report
    assert len(rows(data["cuts"])) == len(rows(data["gram_spectrum"])) == 4
    assert all(row["x_q1"] is None for row in rows(data["flow"]))
    assert abs(Decimal(data["flow"]["summary"]["unit_lnz"]) - exact) < Decimal("1e-11")

    # Truncated fp64 flow with nonzero U(1) charges. Counts are indexed by charge
    # so that a change in how the table spells or orders sectors is immaterial.
    finite = tables(json.loads(run("--window=2", "--bond=9", "--rounds=3", "--temperature=0.9",
                                   "--precision=fp64", "--format=named-json")))
    flow = rows(finite["flow"])
    assert [row["log2_width"] for row in flow] == [1, 2, 3]
    for row, expected in zip(flow, (1.0891950664558023, 0.8219028113982265, 0.7605487710910014)):
        assert math.isclose(float(row["lnz_per_site"]), expected, rel_tol=0, abs_tol=1e-10), row
    sectors = {-2: 1, -1: 2, 0: 3, 1: 2, 2: 1}
    cuts = rows(finite["cuts"])
    assert [(row["log2_width"], row["axis"]) for row in cuts] == [
        (1, "y"), (1, "x"), (2, "y"), (2, "x"), (3, "y"), (3, "x")]
    for row in cuts:
        counts_by_charge = dict(map(int, pair.split(":")) for pair in row["counts"].split())
        expected = {**sectors, 0: 2} if (row["log2_width"], row["axis"]) == (1, "x") else sectors
        assert counts_by_charge == expected, row

    pieces = tables(json.loads(run("--window=2", "--bond=9", "--rounds=3", "--temperature=0.9",
                                   "--update-piece-size=2", "--format=named-json")))
    assert "update_piece_size" not in finite["flow"]["metadata"]
    assert int(pieces["flow"]["metadata"]["update_piece_size"]) == 2
    assert [r["counts"] for r in rows(pieces["cuts"])] == [r["counts"] for r in cuts]
    for part, whole in zip(rows(pieces["flow"]), flow, strict=True):
        assert math.isclose(float(part["lnz_per_site"]), float(whole["lnz_per_site"]), rel_tol=0, abs_tol=1e-10), part
    for size in ("0", "-1"):
        run(f"--update-piece-size={size}", "--rounds=1", success=False)
    assert "--update-piece-size" in refused("--dense", "--update-piece-size=1")

    # The default takes the leading eigenpairs only. Each factorization gives the same cuts.
    for method in ("svd", "eigh", "selected-eigh"):
        trial = tables(json.loads(run("--window=2", "--bond=9", "--rounds=3", "--temperature=0.9",
                                      "--precision=fp64", f"--gram-cut={method}", "--profile", "--format=named-json")))
        assert [r["counts"] for r in rows(trial["cuts"])] == [r["counts"] for r in cuts]
        for actual, reference in zip(rows(trial["flow"]), flow, strict=True):
            assert math.isclose(float(actual["lnz_per_site"]), float(reference["lnz_per_site"]),
                                rel_tol=0, abs_tol=1e-10), actual
        phases = {r["phase"]: r for r in rows(trial["profile"])}
        assert int(phases["cut_" + method.replace("-", "_")]["calls"]) == len(cuts)
        assert trial["flow"]["metadata"]["gram_cut"] == method, trial["flow"]["metadata"]
    assert finite["flow"]["metadata"]["gram_cut"] == "selected-eigh", finite["flow"]["metadata"]
    # The dense engine has the SVD only.
    dense = tables(json.loads(run("--dense", "--bond=4", "--rounds=1", "--format=named-json")))
    assert dense["flow"]["metadata"]["gram_cut"] == "svd", dense["flow"]["metadata"]
    for method in ("eigh", "selected-eigh"):
        assert "--gram-cut=svd" in refused("--dense", f"--gram-cut={method}")

    # The first global y cut at T = 0.893 bisects opposite charges except at D = 8.
    args = ("--rule=global", "--window=4", "--rounds=1", "--temperature=0.893", "--format=named-json")
    for bond, charge in ((4, 2), (8, None), (16, 1), (32, 2), (48, 4)):
        trial = tables(json.loads(run(*args, f"--bond={bond}")))
        cuts = rows(trial["cuts"])
        for i, cut in enumerate(cuts):
            counts = dict(tuple(map(int, item.split(":"))) for item in cut["counts"].split())
            assert all(counts.get(-q) == n for q, n in counts.items()), cut
            if i == 0:
                assert sum(counts.values()) == bond + (charge is not None), cut
                if charge is not None:
                    assert counts[charge] > 0
    for mode, rank in (("keep", 5), ("drop", 3), ("split", 4)):
        for engine in ((), ("--dense",)):
            trial = tables(json.loads(run(*args, "--bond=4", f"--clusters={mode}", *engine)))
            assert int(rows(trial["flow"])[0]["bond_y"]) == rank
    # A gap window moves the cut of six states, with every solver.
    for options, rank in (((), 7), (("--gap-window=0.5",), 8), (("--gap-window=0.5", "--clusters=drop"), 5)):
        for engine in ((), ("--gram-cut=svd",), ("--dense",)):
            trial = tables(json.loads(run(*args, "--bond=6", *options, *engine)))
            assert int(rows(trial["flow"])[0]["bond_y"]) == rank, (options, engine)
    run("--gap-window=0.5", success=False)
    run("--rule=global", "--gap-window=0.5", "--clusters=split", success=False)

    # On the three-tensor ring W - V changes sign between 0.89 and 0.91.
    # Freeze the cut at 0.9, as in a spectroscopy scan.
    locate = tables(json.loads(run("--locate", "--window=2", "--bond=9", "--rounds=1", "--rings=3",
                                   "--precision=fp64", "--t-ref=0.9", "--t-min=0.87", "--t-max=0.91",
                                   "--t-step=0.02", "--format=named-json")))
    readings = rows(locate["readings"])
    assert len(readings) == 3
    for row, temperature in zip(readings, (0.87, 0.89, 0.91)):
        assert math.isclose(float(row["temperature"]), temperature, rel_tol=0, abs_tol=1e-14), row
    assert [float(row["W"]) < float(row["V"]) for row in readings] == [True, True, False]
    crossing, = rows(locate["crossings"])
    assert (crossing["m"], crossing["log2_width"], crossing["crossings"]) == (3, 1, 1)
    for column, expected in (("T_linear", 0.8903027104502456), ("T_quadratic", 0.8903020406390807)):
        assert math.isclose(float(crossing[column]), expected, rel_tol=0, abs_tol=1e-9), crossing

    # A nonpositive transfer eigenvalue has no dimension even when the sector exists.
    hot = tables(json.loads(run("--window=3", "--bond=12", "--temperature=1.5", "--rounds=3",
                                "--block-rings=2,3", "--format=named-json")))
    assert any(row["twisted"] and row["dimension"] is None for row in rows(hot["block_rings"]))
    assert "profile" not in hot

    # Only copies into owning results and scratch contribute to the engine's copy counters.
    profile_args = ("--window=2", "--bond=9", "--rounds=2", "--block-rings=2,3", "--profile")
    profiled = tables(json.loads(run(*profile_args, "--format=named-json")))
    phases = rows(profiled["profile"])
    assert [row["phase"] for row in phases] == [
        "gram", "cut_selected_eigh", "cut_selection", "cut_materialization", "update",
        "result_copy", "normalization", "ring_one", "ring_setup", "ring_matvec", "arnoldi"], phases
    summary = profiled["profile"]["summary"]
    by_phase = {row["phase"]: row for row in phases}
    for row in phases:
        assert 0 <= float(row["exclusive_seconds"]) <= float(row["inclusive_seconds"]) + 1e-9, row
    for name in ("gram", "cut_selected_eigh", "update", "result_copy", "normalization", "ring_setup",
                 "ring_matvec", "arnoldi"):
        assert int(by_phase[name]["calls"]) > 0, by_phase[name]
    assert "operands" not in summary, summary
    assert int(by_phase["result_copy"]["bytes"]) > 0, by_phase["result_copy"]
    assert all(int(row["bytes"]) == 0 for row in phases if row["phase"] != "result_copy"), phases
    assert float(summary["unattributed_seconds"]) > -1e-6, summary

    # The last digits of calls and bytes must line up even before the wider result_copy row.
    terminal = run(*profile_args, "--format=terminal", env={**os.environ, "COLUMNS": "160"})
    lines = terminal.split("Engine profile\n", 1)[1].splitlines()[2:2 + len(phases)]
    assert [line.split()[0] for line in lines] == [row["phase"] for row in phases], lines
    assert len({len(line.rsplit(None, 1)[0]) for line in lines}) == 1, lines
    assert len({len(line) for line in lines}) == 1, lines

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

    # Counts of an SVD flow are kept as written, although an eigensolver can give the zero weights of this complete
    # window a negative sign.
    complete = ("--precision=fp32", "--window=4", "--bond=81", "--rounds=1", "--format=named-json")
    svd_counts = Path(tmp) / "svd.counts"
    written = tables(json.loads(run(*complete, "--gram-cut=svd", "--write-counts", svd_counts)))
    for method in ("eigh", "selected-eigh"):
        replay = tables(json.loads(run(*complete, f"--gram-cut={method}", "--counts", svd_counts)))
        assert [r["counts"] for r in rows(replay["cuts"])] == [r["counts"] for r in rows(written["cuts"])], method

    if "--fp128" in sys.argv[2:]:
        scan = tables(json.loads(run(*grid_args, "--precision=fp128", "--format=named-json",
                                     "--t-min=1", "--t-max=1.00000000000000000002", "--t-step=1e-20")))
        temps = [Decimal(row["temperature"]) for row in rows(scan["readings"])]
        assert len(temps) == 3 and temps[0] < temps[1] < temps[2]

    wide_types = [name for name in ("fp80", "mpreal") if f"--{name}" in sys.argv[2:]]
    for precision in wide_types:
        # The temperature scan and the rings of two and three tensors are refused before anything is written.
        for option, args in (("--block-rings", ("--block-rings=2",)), ("--locate", ("--locate",))):
            none = Path(tmp) / "refused.json"
            message = refused(f"--precision={precision}", *args, "--window=0", "--rounds=1", "--record", str(none))
            assert f"{option} needs --precision=fp32, fp64 or fp128" in message, message
            assert not none.exists()

        # The window M = 0 has no charge-1 sector, so there is no x_q1.
        bare = tables(json.loads(run(f"--precision={precision}", "--window=0", "--bond=1", "--rounds=1",
                                     "--format=named-json")))["flow"]
        assert all(row["x_q1"] is None for row in rows(bare)), rows(bare)
        assert bare["metadata"]["precision"] == precision, bare["metadata"]
        assert ("bits" in bare["metadata"]) == (precision == "mpreal"), bare["metadata"]

    if "--mpreal" in sys.argv[2:]:
        # Nine states cut nothing in one round of the window M = 1: the two engines compute the same number.
        args = ("--rule=global", "--window=1", "--bond=9", "--rounds=1", "--format=named-json")

        def flow(*extra, temperature="0.1"):
            return tables(json.loads(run(*args, f"--temperature={temperature}", *extra)))["flow"]

        def lnz(table):
            row, = rows(table)
            return Decimal(number(row["lnz_per_site"]))

        fine = ("--precision=mpreal", "--bits=256")
        block, dense, native = flow(*fine), flow(*fine, "--dense"), flow("--precision=fp64")
        for table in (block, dense):
            assert int(table["metadata"]["bits"]) == 256, table["metadata"]
            assert rows(table)[0]["lnz_per_site"]["precision"] == 256, rows(table)
        assert abs(lnz(block) - lnz(dense)) < Decimal("1e-65"), (lnz(block), lnz(dense))
        assert abs(lnz(block) - lnz(native)) < Decimal("1e-12"), (lnz(block), lnz(native))
        assert rows(block)[0]["x_q1"] is not None, rows(block)

        # x_q1 is ln(lambda_0 / lambda) / (2 pi) of the one-tensor ring, to the working precision.
        full = Path(tmp) / "wide.json"
        run(*args, "--temperature=0.1", *fine, "--record", str(full))
        data = tables(json.loads(full.read_text()))
        ring = {(row["charge"], int(row["level"])): Decimal(number(row["eigenvalue"]))
                for row in rows(data["ring_eigenvalues"])}
        row, = rows(data["flow"])
        with localcontext() as context:
            context.prec = 90
            pi = Decimal("3.14159265358979323846264338327950288419716939937510582097494459230781640628620899")
            x = (ring[0, 0] / ring[1, 0]).ln() / (2 * pi)
            assert abs(Decimal(number(row["x_q1"])) - x) < Decimal("1e-65"), (row["x_q1"], x)

        if "--fp80" in sys.argv[2:]:
            # fp80 computes in fp80: the double nearest ln Z per site is 7e-16 away.
            extended = flow("--precision=fp80")
            assert abs(lnz(extended) - lnz(block)) < Decimal("1e-17"), (lnz(extended), lnz(block))

        # The temperature is read at the working precision, not through a double: the exact double
        # nearest 0.1, 5.55e-18 away, gives another number (ln Z per site is near 2 / T, so it moves
        # by about 2 / T^2 times that, 1.1e-15).
        rounded = "0.1000000000000000055511151231257827021181583404541015625"
        other = flow(*fine, temperature=rounded)
        assert abs(lnz(block) - lnz(other)) > Decimal("1e-40"), (lnz(block), lnz(other))

        # Parallel block storage and the profile reach the wide types too.
        parallel = tables(json.loads(run(*args, "--temperature=0.1", *fine, "--block-threads=2", "--profile")))
        assert abs(lnz(parallel["flow"]) - lnz(block)) < Decimal("1e-65"), lnz(parallel["flow"])
        assert any(row["phase"] == "gram" and int(row["calls"]) > 0 for row in rows(parallel["profile"]))
        assert int(flow("--precision=mpreal")["metadata"]["bits"]) == 128
