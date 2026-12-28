"""Exercise dispatch profiling through the environment of a fresh consumer process."""
from collections import Counter
import json
import os
import re
from pathlib import Path
import selectors
import signal
import subprocess
import sys
import tempfile

probe = Path(sys.argv[1]).resolve()
diagnostics, stacktrace = (arg == "1" for arg in sys.argv[2:])


def run(mode=None, output=None, *args, stdout=subprocess.PIPE, expected=b"2\n", columns=None, charset=None):
    env = os.environ.copy()
    env.pop("COLUMNS", None)  # Inspect complete signatures in redirected terminal reports.
    # The checks parse rendered reports, so they need the default charset, glyphs and colours.
    for name in ("UNI20_CHARSET", "UNI20_GLYPHS", "UNI20_COLOR"):
        env.pop(name, None)
    if columns is not None:
        env["COLUMNS"] = str(columns)
    if charset is not None:
        env["UNI20_CHARSET"] = charset
    env.pop("UNI20_DISPATCH_PROFILE", None)
    env.pop("UNI20_DISPATCH_PROFILE_OUTPUT", None)
    if mode is not None:
        env["UNI20_DISPATCH_PROFILE"] = mode
    if output is not None:
        env["UNI20_DISPATCH_PROFILE_OUTPUT"] = output
    result = subprocess.run([probe, *args], env=env, stdout=stdout, stderr=subprocess.PIPE, timeout=120)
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


def check_aligned(text):
    """Check that no cell of a terminal report runs into the next column."""
    lines = text.splitlines()
    rules = [i for i, line in enumerate(lines) if line.strip() and set(line) <= {"-", " "}]
    assert rules, text
    for n, rule in enumerate(rules):
        spans = [(m.start(), m.end()) for m in re.finditer(r"-+", lines[rule])]
        end = rules[n + 1] - 2 if n + 1 < len(rules) else len(lines)
        for row in lines[rule + 1:end]:
            for (_, stop), (start, _) in zip(spans, spans[1:]):
                assert not row[stop:start].strip(), (row, lines[rule])


def check_stack_definitions(events):
    seen = set()
    for event in events:
        assert event["caller"]
        stack_id = event["stack_id"]
        if stack_id is None or stack_id in seen:
            assert "stack" not in event
        else:
            assert type(stack_id) is int and stack_id > 0
            frames = event["stack"]
            assert frames and all(f.keys() == {"function", "file", "line"} for f in frames)
            seen.add(stack_id)


def check_wrapping_columns(text, floor=10):
    """Check that a column which wraps a value on a terminal keeps a usable width."""
    lines = text.splitlines()
    rules = [i for i, line in enumerate(lines) if line.strip() and set(line) <= {"-", " "}]
    for n, rule in enumerate(rules):
        spans = [(m.start(), m.end()) for m in re.finditer(r"-+", lines[rule])]
        end = rules[n + 1] - 2 if n + 1 < len(rules) else len(lines)
        for row in lines[rule + 1:end]:
            # Only the leftmost continuation is located exactly; earlier cells hold no wide marker.
            marker = row.find("\u27a1")
            if marker < 0:
                continue
            start, stop = next(span for span in spans if span[0] <= marker < span[1])
            assert stop - start >= floor, (row, lines[rule])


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
        assert "UNI20_DISPATCH_PROFILE" in run("counts", f"jsonl:{path}")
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
    # The parent can read every completed walk while the child is still running.
    log = Path(directory) / "events.jsonl"
    live = f"jsonl:{log}"
    for mode in (("counts", "stack") if stacktrace else ("counts",)):
        log.unlink(missing_ok=True)
        env = dict(os.environ, UNI20_DISPATCH_PROFILE=mode, UNI20_DISPATCH_PROFILE_OUTPUT=live)
        with subprocess.Popen([probe, "--wait-after-dispatch"], env=env, stdin=subprocess.PIPE,
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE) as child:
            try:
                with selectors.DefaultSelector() as ready:
                    ready.register(child.stdout, selectors.EVENT_READ)
                    assert ready.select(120), "timed out waiting for dispatch"
                assert child.stdout.readline() == b"ready\n"
                before_kill = log.read_bytes()
                assert before_kill.endswith(b"\n")
                events = [json.loads(line) for line in before_kill.splitlines()]
                assert [e["path"] for e in events] == ["outer -> leaf", "outer"] * 2 + ["leaf"] * 33
                assert [e["backend"] for e in events] == ["probe"] * 4 + ["<none>"] + ["probe"] * 32
                if mode == "stack":
                    check_stack_definitions(events)
                    repeated = [e["stack_id"] for e in events[-32:] if e["stack_id"] is not None]
                    if repeated:
                        assert len(set(repeated)) < len(repeated), repeated
                else:
                    assert all(not {"caller", "stack_id", "stack"}.intersection(e) for e in events), events
            finally:
                child.kill()
                child.wait(timeout=60)
            assert child.returncode == -signal.SIGKILL, child.returncode
        assert log.read_bytes() == before_kill
        assert "UNI20_DISPATCH_PROFILE" in run("counts", live)
        assert log.read_bytes() == before_kill

    # A write failure must not replay the partial record at the next event or at close.
    limited = Path(directory) / "limited.jsonl"
    for mode in (("counts", "caller", "stack") if stacktrace else ("counts",)):
        message = run(mode, f"jsonl:{limited}", "--short-write", limited, expected=b"")
        assert message.count("could not record dispatch") == 1, message
        first, tail = limited.read_bytes().split(b"\n", 1)
        assert json.loads(first)["operation"] == "leaf"
        assert tail == b"{", tail
        limited.unlink()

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
                stack = [frame for frame in frames if frame["stack_id"] == stack_id]
                indices = [int(frame["frame"]) for frame in stack]
                assert indices == list(range(len(indices))), (stack_id, indices)
                assert "dispatch_diagnostics::detail::record_profile(" not in stack[0]["function"], stack[0]
                assert "dispatch_diagnostics::detail::emit(" not in stack[0]["function"], stack[0]
        else:
            assert "stacks" not in tables, tables.keys()

    # A streaming terminal report cannot widen rows it has written, so each text column starts as
    # wide as its longest value. "outer -> leaf" is longer than the default column width.
    for mode in (("counts", "caller", "stack") if stacktrace else ("counts",)):
        terminal = Path(directory) / f"aligned-{mode}.txt"
        assert not run(mode, f"terminal:{terminal}")
        check_aligned(terminal.read_text())
    # Within a terminal's width the columns that fit start at their longest value, and a column
    # that does not, such as a long frame signature, wraps within its cells. The table must stay
    # aligned and must not become vertical records.
    for mode in (("counts", "caller", "stack") if stacktrace else ("counts",)):
        report = run(mode, columns=120)
        assert not any(line.startswith(("path:", "function:", "caller:")) for line in report.splitlines()), report
        check_aligned(report)
        check_wrapping_columns(report)
        if mode == "stack":
            assert "Kernel dispatch stacks" in report, report
    # Text columns are measured as the destination renders them. Under UNI20_CHARSET=escape the
    # label "é" prints as a six-cell escape, so its column must be at least that wide.
    for columns in (None, 120):
        report = run("counts", None, "--stack-labels", "a", "\u00e9", expected=b"", columns=columns,
                     charset="escape")
        assert "\\u00E9" in report, report
        check_aligned(report)

    if stacktrace:
        # An invalid first event must leave the stack definition available to the next valid one.
        log.unlink()
        message = run("stack", live, "--stack-labels", b"\xff", "first", "second", expected=b"")
        assert "invalid UTF-8" in message, message
        surviving = [json.loads(line) for line in log.read_bytes().splitlines()]
        assert [event["path"] for event in surviving] == ["first", "second"]
        check_stack_definitions(surviving)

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

        for mode in ("caller", "stack"):
            log.unlink()
            assert not run(mode, live, "--public-contraction", expected=b"")
            event, = [json.loads(line) for line in log.read_text().splitlines()]
            assert event["caller"] == row["caller"], event
            assert event["operation"] == "contract" and event["backend"] == "cpu_reference", event
            if mode == "stack":
                live_frames = event["stack"] if event["stack_id"] is not None else []
                assert all(frame.keys() == {"function", "file", "line"} for frame in live_frames)
                for marker in (site, "main"):
                    if any(marker in frame["function"] for frame in frames):
                        assert any(marker in frame["function"] for frame in live_frames), live_frames
                if live_frames:
                    assert "dispatch_diagnostics::detail::record_profile(" not in live_frames[0]["function"]
            else:
                assert not {"stack_id", "stack"}.intersection(event), event

        # Unwinder support and optimization determine which signatures survive in this fixture.
        # Compare the actual outputs when a dynamic matrix specialization was resolved.
        sentinel = 2 * sys.maxsize + 1
        matrix_shape = re.compile(rf"::extents<long, {sentinel}[uUlL]*, {sentinel}[uUlL]*>")
        if any("linalg::contract<" in f["function"] and "extents<long" in f["function"] for f in frames):
            assert any(matrix_shape.search(f["function"]) for f in frames), frames
            assert any(matrix_shape.search(f["function"]) for f in live_frames), live_frames
            terminal = Path(directory) / "stack.txt"
            assert not run("stack", f"terminal:{terminal}", "--public-contraction", expected=b"")
            displayed = terminal.read_text()
            assert "dextents<long, 2>" in displayed
            assert not matrix_shape.search(displayed)
