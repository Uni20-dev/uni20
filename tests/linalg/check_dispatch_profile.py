"""Exercise dispatch profiling through the environment of a fresh consumer process."""
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

probe = Path(sys.argv[1]).resolve()
diagnostics, stacktrace = (arg == "1" for arg in sys.argv[2:])


def run(mode=None, output=None, *args, stdout=subprocess.PIPE, expected=b"2\n"):
    env = os.environ.copy()
    env.pop("UNI20_DISPATCH_PROFILE", None)
    env.pop("UNI20_DISPATCH_PROFILE_OUTPUT", None)
    if mode is not None:
        env["UNI20_DISPATCH_PROFILE"] = mode
    if output is not None:
        env["UNI20_DISPATCH_PROFILE_OUTPUT"] = output
    result = subprocess.run([probe, *args], env=env, stdout=stdout, stderr=subprocess.PIPE, timeout=30)
    assert result.returncode == 0, result.stderr
    if stdout == subprocess.PIPE:
        assert result.stdout == expected, result.stdout
    return result.stderr.decode()


def report_tables(path):
    document = json.loads(path.read_text())
    assert document["status"] == "complete", document
    tables = {}
    for table in document["tables"]:
        data = table["data"]
        columns = [column["id"] for column in data["columns"]]
        tables[table["name"]] = [dict(zip(columns, row)) for row in data["rows"]]
    return tables


with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / "profile.json"
    dest = f"named-json:{path}"
    for mode in (None, "off"):
        assert not run(mode, dest)
        assert not path.exists()

    if not diagnostics:
        message = run("counts", dest)
        assert "UNI20_DISPATCH_PROFILE" in message, message
        assert not path.exists()
        sys.exit(0)

    assert "UNI20_DISPATCH_PROFILE" in run("invalid", dest)
    assert not path.exists()
    with path.open("wb") as scientific:
        assert "UNI20_DISPATCH_PROFILE" in run("counts", dest, stdout=scientific)
    assert path.read_bytes() == b"2\n"
    path.unlink()

    # The application creates this file after process startup.
    assert "UNI20_DISPATCH_PROFILE" in run("counts", dest, path)
    assert path.read_bytes() == b"2\n"
    path.unlink()

    # The first observer releases its capture on replacement, the second during exit.
    assert not run("counts", dest, "--observer-teardown")
    teardown = report_tables(path)["dispatches"]
    assert sum(int(row["calls"]) for row in teardown if row["path"] == "leaf" and row["backend"] == "probe") == 2
    path.unlink()

    assert "outer" in run("counts")
    for mode in ("counts", "caller", "stack"):
        message = run(mode, dest)
        if mode != "counts" and not stacktrace:
            assert "stacktrace" in message.lower(), message
            assert not path.exists()
            continue
        assert not message, message
        tables = report_tables(path)
        path.unlink()
        dispatches = tables["dispatches"]
        counts = Counter()
        for row in dispatches:
            counts[row["path"], row["operation"], row["backend"]] += int(row["calls"])
            if mode != "counts":
                assert row["caller"], row
        assert counts == {
            ("outer", "outer", "probe"): 2,
            ("outer -> leaf", "leaf", "probe"): 2,
            ("leaf", "leaf", "<none>"): 1,
        }, counts
        if mode == "stack":
            frames = tables["stacks"]
            referenced = {row["stack_id"] for row in dispatches if row["stack_id"] is not None}
            assert referenced == {frame["stack_id"] for frame in frames}
            for stack_id in referenced:
                indices = sorted(int(frame["frame"]) for frame in frames if frame["stack_id"] == stack_id)
                assert indices == list(range(len(indices))), (stack_id, indices)
        else:
            assert "stacks" not in tables, tables.keys()

    if stacktrace:
        assert not run("stack", dest, "--public-contraction", expected=b"")
        tables = report_tables(path)
        path.unlink()
        row, = tables["dispatches"]
        assert (row["operation"], row["backend"], int(row["calls"])) == ("contract", "cpu_reference", 1), row
        # Exercise the attribution on platforms where the native unwinder resolves this
        # application frame. A stripped binary can legitimately provide no symbol for it.
        site = "evaluate_profile_contraction"
        frames = tables["stacks"]
        if any(frame["function"].removeprefix("(anonymous namespace)::") in (site, site + "()")
               for frame in frames):
            assert site in row["caller"], row
        elif any(frame["function"] == "main" for frame in frames):
            # In optimized builds the unwinder may only retain main's call to the fixture.
            assert row["caller"] == "main" or "dispatch_profile_probe.cpp:" in row["caller"], row
        assert not run("caller", dest, "--public-contraction", expected=b"")
        caller_row, = report_tables(path)["dispatches"]
        assert row["caller"] == caller_row["caller"], (row, caller_row)
