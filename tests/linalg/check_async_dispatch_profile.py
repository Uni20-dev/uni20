"""Check the report after the suspended operation, provider and both producer tasks have all been destroyed."""
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

dag = sys.argv[2] == "1"
with tempfile.TemporaryDirectory() as directory:
    report = Path(directory) / "profile.json"
    subprocess.run([sys.argv[1], "--observer-only"], check=True, timeout=120,
                   env=dict(os.environ, UNI20_DISPATCH_PROFILE="off"))
    env = dict(os.environ, UNI20_DISPATCH_PROFILE="counts", UNI20_DISPATCH_PROFILE_OUTPUT=f"named-json:{report}")
    run = subprocess.run([sys.argv[1]], env=env, capture_output=True, text=True, timeout=120)
    assert run.returncode == 0, (run.returncode, run.stderr)
    document = json.loads(report.read_text())
    assert document["status"] == "complete"
    tables = {}
    for table in document["tables"]:
        data = table["data"]
        names = [column["id"] for column in data["columns"]]
        tables[table["name"]] = [dict(zip(names, row)) for row in data["rows"]]
    waiting = "outer -> waiting"
    paths = {row["path"]: int(row["calls"]) for row in tables["dispatches"]}
    assert paths == {
        "outer": 1, "outer -> queued": 1, waiting: 1, f"{waiting} -> direct": 1,
        "outer -> batch": 1, "outer -> batch -> direct": 1, "producer": 2, "pump": 1, "detached": 1,
    }, paths
    log = Path(directory) / "events.jsonl"
    live = subprocess.run([sys.argv[1]], env=dict(env, UNI20_DISPATCH_PROFILE_OUTPUT=f"jsonl:{log}"),
                          capture_output=True, text=True, check=True, timeout=120)
    events = [json.loads(line) for line in log.read_text().splitlines()]
    assert sorted(event["path"] for event in events) == sorted(path for path, count in paths.items()
                                                                for _ in range(count)), events
    if dag:
        detached, pump = events[:2]
        assert detached["path"] == "detached" and "task_id" in detached, detached
        assert pump["path"] == "pump" and "task_id" not in pump, pump
        owner, input_node, output_node = map(int, run.stdout.split())
        tasks = tables["tasks"]
        dispatch_ids = {int(row["dispatch_id"]) for row in tables["dispatches"]
                        if row["operation"] in {"outer", "queued", "waiting", "direct", "batch"}}
        observed = [(int(row["dispatch_id"]), int(row["calls"])) for row in tasks if int(row["task_id"]) == owner]
        assert sorted(observed) == sorted((row_id, 1) for row_id in dispatch_ids), observed
        values = {(row["role"], int(row["node_id"])) for row in tables["task_values"] if int(row["task_id"]) == owner}
        assert values == {("read", input_node), ("write", output_node)}, values
        live_owner, live_input, live_output = map(int, live.stdout.split())
        owned = [event for event in events if event.get("task_id") == str(live_owner)]
        assert sorted(event["path"] for event in owned) == sorted(row["path"] for row in tables["dispatches"]
                                                                 if int(row["dispatch_id"]) in dispatch_ids), owned
        assert {node for event in owned for node in event["read_node_ids"]} == {str(live_input)}, owned
        assert {node for event in owned for node in event["write_node_ids"]} == {str(live_output)}, owned
    else:
        assert all("task_id" not in event for event in events), events
