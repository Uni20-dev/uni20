"""Read the scientific tables from the actual clock and Potts HOTRG executable."""
from decimal import Decimal, localcontext
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile

binary = Path(sys.argv[1]).resolve()


def run(*args, success=True, cwd=None):
    p = subprocess.run([binary, *args], cwd=cwd, capture_output=True, text=True, timeout=600)
    assert (p.returncode == 0) == success, (p.args, p.stdout, p.stderr)
    return p


def rows(table):
    ids = [col["id"] for col in table["columns"]]
    return [dict(zip(ids, row)) for row in table["rows"]]


def tables(document):
    assert document["status"] == "complete"
    assert document["summary"]["outcome"] == "success"
    return {table["name"]: table["data"] for table in document["tables"]}


def named(*args):
    return tables(json.loads(run(*args, "--format=named-json").stdout))


def number(value):
    # named JSON writes an mpreal as its digits together with its precision.
    return value["value"] if isinstance(value, dict) else value


def labels(text):
    return dict(map(int, pair.split(":")) for pair in text.split())


def compare_replay(first, second, exact):
    for left, right in zip(rows(first["flow"]), rows(second["flow"]), strict=True):
        if exact:
            assert left["lnz_per_site"] == right["lnz_per_site"], (left, right)
        else:
            assert math.isclose(float(left["lnz_per_site"]), float(right["lnz_per_site"]), rel_tol=1e-13), (left, right)


with tempfile.TemporaryDirectory() as tmp:
    record = Path(tmp) / "flow.json"
    run("--help", "--record", str(record))
    assert not record.exists()

    # Three-state Potts at T_c: pairs keep D_1 = D_2, the levels cover rings 1, 2, 3 and charges 0, 1, 2.
    potts = named("--model=potts", "--q=3", "--temperature=0.994972861071817", "--bond=16", "--rounds=3")
    assert [row["log2_width"] for row in rows(potts["flow"])] == [1, 2, 3]
    assert all(row["exact"] is None for row in rows(potts["flow"]))
    assert all(float(row["seconds"]) >= 0 for row in rows(potts["flow"])), potts["flow"]
    assert potts["flow"]["metadata"]["execution"] == "cpu", potts["flow"]["metadata"]
    assert "cuda_device" not in potts["flow"]["metadata"], potts["flow"]["metadata"]
    cuts = rows(potts["cuts"])
    assert len(cuts) == 6
    for row in cuts:
        counts = labels(row["counts"])
        assert set(counts) <= {0, 1, 2}, row
        assert counts[1] == counts[2], row
    levels = rows(potts["levels"])
    assert {row["m"] for row in levels} == {1, 2, 3}
    assert {row["charge"] for row in levels} == {0, 1, 2}
    assert {row["log2_width"] for row in levels} == {1, 2, 3}
    assert {col["id"] for col in potts["levels"]["columns"]} >= {"X", "residual", "converged"}
    # The level is a uint64, which named JSON writes as a decimal string.
    for row in levels:
        # At the default --levels and --krylov-dimension every sector meets the solver's tolerance.
        # The one-tensor ring is diagonalized whole and has no residual.
        assert row["converged"] is True, row
        assert (row["residual"] is None) == (row["m"] == 1), row
        if row["charge"] == 0 and int(row["level"]) == 0:
            assert row["X"] is not None and abs(float(row["X"])) < 1e-12, row
    # A sanity range around x_sigma = 2/15 (0.1336 here): the charge-1 level of the ring of two
    # tensors at the last width.
    sigma = [row for row in levels
             if (row["log2_width"], row["m"], row["charge"], int(row["level"])) == (3, 2, 1, 0)]
    assert len(sigma) == 1 and 0.10 <= float(sigma[0]["X"]) <= 0.17, sigma

    # The two-tensor ring has a small spectrum. An absolute Arnoldi breakdown
    # used to lose the second level and report the first with zero residual.
    def charge_one(precision):
        flow = named("--model=potts", "--q=3", "--temperature=1.3", "--bond=10", "--rounds=4",
                     "--rings=1,2", "--levels=2", f"--precision={precision}")
        levels = [row for row in rows(flow["levels"])
                  if (row["log2_width"], row["m"], row["charge"]) == (4, 2, 1)]
        assert len(levels) == 2 and all(row["converged"] for row in levels), levels
        return float(levels[0]["eigenvalue"])

    # Some OpenBLAS kernels give a 0.203% difference. Premature breakdown
    # changed this eigenvalue by 93% and lost the second level.
    assert math.isclose(charge_one("fp32"), charge_one("fp64"), rel_tol=2e-2)

    # Small levels can fail the Ritz test after the leading level has converged.
    # The exact number resolved depends on the floating-point kernels.
    flow = named("--model=potts", "--q=3", "--temperature=0.8", "--precision=fp32", "--bond=10",
                 "--rounds=4", "--rings=2", "--levels=8")
    sectors = {}
    for row in rows(flow["levels"]):
        sectors.setdefault((row["log2_width"], row["charge"]), []).append(row)
    assert any(group[0]["converged"] and not row["converged"] and row["residual"] != group[0]["residual"]
               for group in sectors.values() for row in group[1:]), sectors

    # The two-state models have an exact value at every width; the torus is not the plane,
    # so the difference is not asserted.
    for model in ("clock", "potts"):
        ising = named(f"--model={model}", "--q=2", "--temperature=2.5", "--bond=8", "--rounds=2")
        assert all(row["exact"] is not None and math.isfinite(float(row["exact"]))
                   for row in rows(ising["flow"])), model
    assert all(row["exact"] is None for row in rows(named("--model=clock", "--q=3", "--bond=4", "--rounds=1")["flow"]))

    # Counts written by one run reproduce its flow. The replay can ask the default solver for fewer eigenvectors,
    # which may round differently, so only the complete factorizations give the same bits. The levels are not compared, so the runs from here on
    # that need only the flow and the cuts skip rings 2 and 3, which take most of the time.
    counts = Path(tmp) / "counts"
    for method in ("eigh", "selected-eigh"):
        args = ("--model=potts", "--q=3", "--bond=16", "--rounds=3", "--rings=1", f"--gram-cut={method}")
        first = named(*args, "--write-counts", str(counts))
        assert len(counts.read_text().splitlines()) == 6
        second = named(*args, "--counts", str(counts))
        compare_replay(first, second, exact=method == "eigh")
        counts.unlink()

    # Each factorization of the Gram keeps the same states. Only the default leaves out the discarded tail. At bond 12
    # every cut lies in a gap, so rounding chooses no state.
    for symmetry in ("zq", "none"):
        found = {}
        for method in ("svd", "eigh", "selected-eigh"):
            options = ("--rings=1",) if symmetry == "zq" else ()
            run(f"--symmetry={symmetry}", "--temperature=0.994972861071817", "--bond=12", "--rounds=3", *options,
                f"--gram-cut={method}", "--record", str(record))
            found[method] = tables(json.loads(record.read_text()))
            assert found[method]["flow"]["metadata"]["gram_cut"] == method, found[method]["flow"]["metadata"]
            record.unlink()
        reference = found["svd"]
        for data in found.values():
            for row, expected in zip(rows(data["flow"]), rows(reference["flow"]), strict=True):
                assert row["bond"] == expected["bond"], (row, expected)
                for field, tolerance in (("lnz_per_site", 1e-13), ("discarded_y", 1e-12), ("discarded_x", 1e-12)):
                    assert math.isclose(float(row[field]), float(expected[field]), rel_tol=0, abs_tol=tolerance), row
            if symmetry == "zq":
                assert rows(data["cuts"]) == rows(reference["cuts"])
        if symmetry == "zq":
            listed = {method: len(rows(data["gram_spectrum"])) for method, data in found.items()}
            assert listed["selected-eigh"] < listed["eigh"] == listed["svd"], listed
    assert named("--rounds=0")["flow"]["metadata"]["gram_cut"] == "selected-eigh"
    run("--gram-cut=qr", "--rounds=1", success=False)

    # Z(4) lists its sectors in residue order, whatever order the engine stores them in.
    z4 = named("--model=clock", "--q=4", "--bond=16", "--rounds=2")
    for row in rows(z4["cuts"]):
        keys = list(labels(row["counts"]))
        assert keys == sorted(keys), row
    assert {row["charge"] for row in rows(z4["levels"])} == {0, 1, 2, 3}

    # The replay keeps the same states at q = 4 and 5, where the engine's sector order is not the residue order.
    for q in (4, 5):
        args = ("--model=clock", f"--q={q}", "--bond=10", "--rounds=3", "--rings=1")
        written = Path(tmp) / f"counts{q}"
        first = named(*args, "--write-counts", str(written))
        lines = written.read_text().splitlines()
        assert len(lines) == 6, lines
        replay = named(*args, "--counts", str(written))
        compare_replay(first, replay, exact=False)
        assert [row["counts"] for row in rows(replay["cuts"])] == lines, q
        assert [row["counts"] for row in rows(first["cuts"])] == lines, q

    # Another clock model needs no critical temperature.
    five = named("--model=clock", "--q=5", "--temperature=1.0", "--bond=10", "--rounds=2", "--rings=1")
    assert len(rows(five["flow"])) == 2

    # The log prefactor keeps a very low temperature finite: ln Z per site is 2 K up to O(1).
    # At this temperature the three charges are degenerate, so the pair rule needs a bond of 3
    # to keep the leading cluster. The global rule with a bond of 1 keeps that cluster whole by
    # default, splits it to one state, or drops it, which leaves no state.
    def cold(*args):
        data = named("--temperature=0.0001", "--rounds=2", *args)
        for row in rows(data["flow"]):
            value = float(row["lnz_per_site"])
            assert math.isfinite(value) and abs(value - 2e4) < 2e4 * 1e-3, row
        return [labels(row["counts"]) for row in rows(data["cuts"])]

    assert cold("--rule=global", "--bond=1")[0] == {0: 1, 1: 1, 2: 1}
    split = cold("--rule=global", "--clusters=split", "--bond=1")
    assert len(split) == 4 and all(sum(counts.values()) == 1 for counts in split), split
    cold("--bond=3")
    for cold_args in (("--rule=global", "--clusters=drop"), ()):
        p = run("--temperature=0.0001", "--bond=1", "--rounds=2", *cold_args, success=False)
        assert "keeps no state" in p.stderr, p.stderr
    p = run("--clusters=split", "--rounds=1", success=False)
    assert "--clusters requires --rule=global" in p.stderr, p.stderr
    p = run("--gap-window=0.25", "--rounds=1", success=False)
    assert "--gap-window requires --rule=global" in p.stderr, p.stderr
    for selection in ("--rule=global", "--symmetry=none"):
        p = run(selection, "--gap-window=0.25", "--clusters=split", "--rounds=1", success=False)
        assert "--gap-window requires --clusters=keep or drop" in p.stderr, p.stderr

    for text in ("0", "-1", "abc"):
        p = run(f"--temperature={text}", "--rounds=1", success=False)
        assert text in p.stderr, (text, p.stderr)
    run("--model=ising", success=False)
    run("--q=1", success=False)

    # A counts file is read at the residues 0 .. q-1 only.
    for content, label in (("-1:2 0:1\n", "-1"), ("0:1\n3:1\n", "3")):
        bad = Path(tmp) / "bad"
        bad.write_text(content)
        p = run("--q=3", "--rounds=1", "--counts", str(bad), success=False)
        assert label in p.stderr, (content, p.stderr)
        assert "line" in p.stderr, p.stderr

    # Output files are never overwritten and never reached through a link.
    for destinations in (
        ("--output", record, "--write-counts", record),
        ("--record", "flow.json", "--write-counts", record),
        ("--export", "csv:flow.json", "--write-counts", "./flow.json"),
        ("--output", "./flow.json", "--export", "csv:flow.json", "--overwrite"),
    ):
        run("--rounds=1", *destinations, cwd=tmp, success=False)
        assert not record.exists(), destinations

    args = ("--rounds=1",)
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
    assert len(counts.read_text().splitlines()) == 2
    run(*args, "--quiet", "--counts", counts)
    counts.write_text("existing counts\n")
    run(*args, "--record", record, "--write-counts", counts, "--overwrite", success=False)
    assert counts.read_text() == "existing counts\n" and not record.exists()

    # The record carries the Gram spectra that the terminal does not.
    run("--bond=4", "--rounds=1", "--record", str(record))
    data = tables(json.loads(record.read_text()))
    assert len(rows(data["gram_spectrum"])) > 0
    assert set(data["flow"]["summary"]) >= {"unit_lnz", "K", "log_prefactor"}

    # Without symmetry the program takes an external field, and prints the magnetization and the energy per site.
    without = named("--symmetry=none", "--model=clock", "--q=3", "--temperature=1.25", "--field=0.2", "--bond=4",
                    "--rounds=3")
    assert set(without) == {"flow"}, without.keys()
    assert without["flow"]["title"] == "Clock and Potts HOTRG flow without symmetry", without["flow"]["title"]
    assert set(without["flow"]["summary"]) >= {"unit_lnz", "K", "h", "log_prefactor"}, without["flow"]["summary"]
    assert set(without["flow"]["metadata"]) >= {"symmetry", "model", "q", "temperature", "field", "bond", "clusters",
                                                "gap_window", "precision", "rounds"}, without["flow"]["metadata"]
    assert without["flow"]["metadata"]["symmetry"] == "none", without["flow"]["metadata"]
    assert without["flow"]["metadata"]["execution"] == "cpu", without["flow"]["metadata"]
    flow_rows = rows(without["flow"])
    assert len(flow_rows) == 3
    assert list(flow_rows[0]) == ["log2_width", "bond", "discarded_y", "discarded_x", "lnz_per_site", "exact",
                                  "magnetization", "energy"]
    for row in flow_rows:
        assert row["exact"] is None
        assert 0.0 < float(row["magnetization"]) < 1.0 and float(row["energy"]) < 0.0, row
    # The impurity updates use the same pieces as the pure tensor.
    pieces = named("--symmetry=none", "--model=clock", "--q=3", "--temperature=1.25", "--field=0.2", "--bond=4",
                   "--rounds=3", "--update-piece-size=3")["flow"]
    assert "update_piece_size" not in without["flow"]["metadata"]
    assert int(pieces["metadata"]["update_piece_size"]) == 3
    for part, whole in zip(rows(pieces), flow_rows, strict=True):
        for field in ("lnz_per_site", "magnetization", "energy"):
            assert math.isclose(float(part[field]), float(whole[field]), rel_tol=0, abs_tol=1e-10), part
    for size in ("0", "-1"):
        run(f"--update-piece-size={size}", "--rounds=1", success=False)
    # A negative field gives a negative order parameter.
    against = rows(named("--symmetry=none", "--model=clock", "--q=3", "--temperature=1.25", "--field=-0.2", "--bond=4",
                         "--rounds=3")["flow"])
    assert len(against) == 3 and all(float(row["magnetization"]) < 0.0 for row in against), against
    ising = rows(named("--symmetry=none", "--model=clock", "--q=2", "--bond=4", "--rounds=2")["flow"])
    assert all(row["exact"] is not None for row in ising)
    # The exact value is that of the model without a field.
    ising = rows(named("--symmetry=none", "--model=clock", "--q=2", "--field=0.1", "--bond=4", "--rounds=2")["flow"])
    assert all(row["exact"] is None for row in ising)

    # The leading pair of the first cut is tied: kept whole by default, cut to the bond with split.
    tied = rows(named("--symmetry=none", "--bond=2", "--rounds=1")["flow"])
    split = rows(named("--symmetry=none", "--bond=2", "--rounds=1", "--clusters=split")["flow"])
    assert int(tied[0]["bond"]) > 2 and int(split[0]["bond"]) == 2, (tied, split)
    # A bond of 4 cuts through a pair. A gap window moves the cut to the wider gap after 6 or after 3 states.
    for window, mode, kept in ((0, "keep", 5), (0.5, "keep", 6), (0.5, "drop", 3)):
        args = ("--bond=4", "--rounds=1", f"--clusters={mode}", f"--gap-window={window}")
        spin = named("--symmetry=none", *args)["flow"]
        assert int(rows(spin)[0]["bond"]) == kept, (window, mode, rows(spin))
        assert float(spin["metadata"]["gap_window"]) == window, spin["metadata"]
        cuts = named("--rule=global", *args)["cuts"]
        assert max(sum(labels(row["counts"]).values()) for row in rows(cuts)) == kept, (window, mode, rows(cuts))
    assert rows(named("--symmetry=none", "--rounds=0")["flow"]) == []

    # The two extremes of a run without symmetry: an ordered ground state, and a cut that keeps nothing.
    cold_field = rows(named("--symmetry=none", "--temperature=0.0001", "--field=0.1", "--bond=2", "--rounds=2")["flow"])
    assert len(cold_field) == 2, cold_field
    for row in cold_field:
        assert abs(float(row["lnz_per_site"]) - 21000) < 1e-6, row
        assert abs(float(row["magnetization"]) - 1) < 1e-12 and abs(float(row["energy"]) + 2.1) < 1e-12, row
    p = run("--symmetry=none", "--temperature=0.0001", "--bond=1", "--rounds=2", "--clusters=drop", success=False)
    assert p.returncode == 2 and "keeps no state" in p.stderr, p.stderr
    # The option of earlier versions is refused by name.
    p = run("--engine=dense", "--rounds=1", success=False)
    assert "--engine=dense" in p.stderr, p.stderr

    # A run with Z(q) symmetry and a zero field is the run without --field, and gains no metadata key.
    def reproducible(table):
        metadata = {key: value for key, value in table["metadata"].items() if key not in ("invocation", "started_utc")}
        values = [{key: value for key, value in row.items() if key != "seconds"} for row in rows(table)]
        return table["columns"], values, table["summary"], metadata

    zero_field, block = named("--field=0.0", "--rounds=1"), named("--rounds=1")
    assert list(zero_field) == list(block), (zero_field.keys(), block.keys())
    for name in block:
        assert reproducible(zero_field[name]) == reproducible(block[name]), name
        assert set(zero_field[name]["metadata"]) == set(block[name]["metadata"]), name
        assert not {"engine", "symmetry", "field"} & set(block[name]["metadata"]), (name, block[name]["metadata"])

    # The refusals come before the file of --write-counts is created.
    p = run("--field=0.1", "--rounds=1", "--write-counts=none.txt", success=False, cwd=tmp)
    assert p.returncode == 2 and "a nonzero --field breaks Z(q) and needs --symmetry=none" in p.stderr, p.stderr
    for option in ("--rule=global", "--max-distance=1", "--counts=none.txt", "--write-counts=none.txt",
                   "--levels=2", "--rings=1", "--krylov-dimension=20"):
        p = run("--symmetry=none", "--rounds=1", option, success=False, cwd=tmp)
        assert p.returncode == 2, (option, p.returncode)
        assert f"{option.split('=')[0]} applies with --symmetry=zq only" in p.stderr, (option, p.stderr)
    for symmetry in ("zq", "none"):
        for text in ("abc", "inf", "nan"):
            p = run(f"--symmetry={symmetry}", f"--field={text}", "--rounds=1", success=False, cwd=tmp)
            message = f'field must be a finite decimal number, got "{text}"'
            assert p.returncode == 2 and message in p.stderr, (symmetry, text, p.stderr)
    # A run on a device has Z(q) symmetry and is not a check. These refusals need no device.
    for args, message in (
        (("--cuda-device=0",), "--cuda-device requires --execution=cuda"),
        (("--symmetry=none", "--cuda-device=0"), "--cuda-device requires --execution=cuda"),
        (("--execution=cuda", "--symmetry=none"), "--execution=cuda applies with --symmetry=zq only"),
        (("--execution=cuda", "--check"), "--check runs the independent CPU reference checks"),
    ):
        p = run(*args, "--rounds=1", success=False, cwd=tmp)
        assert p.returncode == 2 and message in p.stderr, (args, p.returncode, p.stderr)
    run("--execution=gpu", "--rounds=1", success=False)
    if "--fp128" in sys.argv[2:]:
        p = run("--execution=cuda", "--precision=fp128", "--write-counts=none.txt", success=False, cwd=tmp)
        assert p.returncode == 2 and "CUDA execution supports fp32 and fp64" in p.stderr, p.stderr
    p = run("--cuda-device=0", "--rounds=1", "--write-counts=none.txt", success=False, cwd=tmp)
    assert p.returncode == 2, p.stderr
    # This build may lack CUDA (2), this machine may have no device (77), and no machine has this one (2).
    p = run("--execution=cuda", "--cuda-device=4096", "--write-counts=none.txt", success=False, cwd=tmp)
    assert (p.returncode == 2 and "CUDA execution requires CUDA" in p.stderr
            or p.returncode == 2 and "--cuda-device is not visible" in p.stderr
            or p.returncode == 77 and "No CUDA device available" in p.stderr), (p.returncode, p.stderr)
    assert not (Path(tmp) / "none.txt").exists()

    without_record = Path(tmp) / "without.json"
    run("--symmetry=none", "--rounds=1", "--record", str(without_record))
    assert set(tables(json.loads(without_record.read_text()))) == {"flow"}

    if "--fp128" in sys.argv[2:]:
        wide = named("--precision=fp128", "--bond=8", "--rounds=2")
        assert len(rows(wide["flow"])) == 2
        wide = named("--symmetry=none", "--precision=fp128", "--field=0.1", "--bond=4", "--rounds=2")
        assert len(rows(wide["flow"])) == 2

    # Without a charge-0 level there is no vacuum, so every X is empty. The record is still written.
    no_vacuum = Path(tmp) / "no_vacuum"
    no_vacuum.write_text("1:1 2:1\n1:1 2:1\n")
    wide_types = [name for name in ("fp80", "mpreal") if f"--{name}" in sys.argv[2:]]
    for precision in ["fp64", *wide_types]:
        levels = rows(named(f"--precision={precision}", f"--counts={no_vacuum}", "--rounds=1", "--rings=1")["levels"])
        assert levels and all(row["charge"] != 0 and row["X"] is None for row in levels), (precision, levels)

    # fp80 and mpreal read the ring of one tensor only: it is their default, and another size is refused.
    for precision in wide_types:
        default = named(f"--precision={precision}", "--bond=4", "--rounds=1")
        levels = rows(default["levels"])
        assert {row["m"] for row in levels} == {1}, (precision, levels)
        assert {row["charge"] for row in levels} == {0, 1, 2}, (precision, levels)
        assert any(row["X"] is not None and float(number(row["X"])) > 0 for row in levels), (precision, levels)
        assert default["flow"]["metadata"]["precision"] == precision, default["flow"]["metadata"]
        assert ("bits" in default["flow"]["metadata"]) == (precision == "mpreal"), default["flow"]["metadata"]
        refused = Path(tmp) / "refused.json"
        p = run(f"--precision={precision}", "--rings=1,2", "--rounds=1", "--record", str(refused), success=False)
        assert p.returncode == 2 and "--rings" in p.stderr, (precision, p.returncode, p.stderr)
        assert not refused.exists(), precision

    if "--fp80" in sys.argv[2:]:
        # fp80 computes in fp80: K = 1 / T in double is 1.5e-16 away.
        summary = named("--precision=fp80", "--temperature=0.3", "--bond=4", "--rounds=1")["flow"]["summary"]
        with localcontext() as context:
            context.prec = 40
            assert abs(Decimal(summary["K"]) - Decimal(1) / Decimal("0.3")) < Decimal("1e-18"), summary

    if "--mpreal" in sys.argv[2:]:
        # --bits reaches the temperature and the flow, with and without symmetry, and is recorded.
        for extra in ((), ("--symmetry=none", "--field=0.1")):
            fine = named(*extra, "--precision=mpreal", "--bits=256", "--temperature=0.1", "--bond=4",
                         "--rounds=1")["flow"]
            assert abs(Decimal(fine["summary"]["K"]) - 10) < Decimal("1e-70"), fine["summary"]
            assert int(fine["metadata"]["bits"]) == 256, fine["metadata"]
            assert rows(fine)[0]["lnz_per_site"]["precision"] == 256, rows(fine)
            if extra:
                # The field, too: the double nearest 0.1 is 5.55e-18 away.
                assert abs(Decimal(fine["summary"]["h"]) - Decimal("0.1")) < Decimal("1e-70"), fine["summary"]
        coarse = named("--symmetry=none", "--precision=mpreal", "--bond=4", "--rounds=1")["flow"]
        assert int(coarse["metadata"]["bits"]) == 128, coarse["metadata"]
        p = run("--execution=cuda", "--precision=mpreal", "--write-counts=none.txt", success=False, cwd=tmp)
        assert p.returncode == 2 and "CUDA execution supports fp32 and fp64" in p.stderr, p.stderr
        assert not (Path(tmp) / "none.txt").exists()
