# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Compare solve-plan against real prefill and run the exported walk on the tiny byte tokenizer."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

exe, model = (Path(arg).resolve() for arg in sys.argv[1:])
env = {k: v for k, v in os.environ.items() if not k.upper().startswith("FLYX_")}
env["FLYX_BACKEND_DIR"] = str(exe.parent)


def run(cmd, *args, ok=True):
    p = subprocess.run([exe, cmd, model, "--backend", "cpu_ref", "--ctx", "1024", *args],
                       env=env, capture_output=True, timeout=60, stdin=subprocess.DEVNULL)
    assert (p.returncode == 0 if ok else p.returncode == 1), (args, p.returncode, p.stderr[-1000:])
    return p.stdout, p.stderr.decode("utf-8", "replace")


with tempfile.TemporaryDirectory() as directory:
    plan = Path(directory) / "preview.json"
    for rows in (64, 512):
        args = ("-p", "a" * rows, "-n", "4", "--ignore-eos", "-v")
        expected, log = run("run", *args)
        actual = re.search(r"unified plan \(rows=(\d+), pos=0\): pass_rows=(\d+) order=(\w+) sub_rows=(\d+)", log)
        assert actual and int(actual[1]) == rows, log[-1000:]
        out, log = run("solve-plan", "--rows", str(rows), "--plan-name", "preview", "--out", plan)
        assert not out and "solved plan:" in log, log
        exported = json.loads(plan.read_text(encoding="utf-8"))
        shape = exported["shape"]
        assert exported["name"] == "preview" and shape["rows"] == rows
        assert shape.get("pass_rows", rows) == int(actual[2]) and shape.get("sub_rows", 0) == int(actual[4])
        assert shape["order"] == {"pbp": "pass_by_pass", "lbl": "layer_by_layer"}[actual[3]]
        replay, log = run("run", *args, "--resource-plan-file", plan)
        assert replay == expected, log[-1000:]

    out, _ = run("solve-plan", "--rows", "512", "--solve-order", "pbp", "--solve-pass-rows", "128")
    assert json.loads(out)["shape"]["pass_rows"] == 128
    out, _ = run("solve-plan", "--rows", "512", "--max-sub-rows", "128")
    assert json.loads(out)["shape"].get("pass_rows", 512) <= 128
    # The threads a quote computes its passes on never change the plan.
    for threads in ("1", "3"):
        assert run("solve-plan", "--rows", "512", "--max-sub-rows", "128", "--quote-threads", threads)[0] == out
    # An order alone searches that order's widths, not one pass of every row (refused past the widest pass).
    out, _ = run("solve-plan", "--rows", "512", "--solve-order", "pbp", "--max-sub-rows", "128")
    shape = json.loads(out)["shape"]
    assert shape["order"] == "pass_by_pass" and shape.get("pass_rows", 512) <= 128, shape
    original = plan.read_bytes()
    for opts in [("--rows", "1025"), ("--rows", "512", "--solve-order", "lbl", "--solve-sub-rows", "64"),
                 ("--rows", "512", "--resource-plan-file", plan)]:
        out, err = run("solve-plan", *opts, "--out", plan, ok=False)
        assert not out and "error:" in err and plan.read_bytes() == original, (opts, err)
