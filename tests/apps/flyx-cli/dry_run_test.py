# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Tests for `flyx dry-run` metadata-only ModelTree + UnifiedPlanner export and `tools/plan_viz.py`."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

exe = Path(sys.argv[1]).resolve()
model = Path(sys.argv[2]).resolve()
plan_viz = Path(sys.argv[3]).resolve()
extra_model = Path(sys.argv[4]).resolve() if len(sys.argv) > 4 else None

# Strip any host FLYX_* variables; dry-run must work with no backend library loaded.
env = {k: v for k, v in os.environ.items() if not k.upper().startswith("FLYX_")}


def run_cli(*args):
    p = subprocess.run(
        [str(exe), *args],
        env=env,
        capture_output=True,
        timeout=60,
        stdin=subprocess.DEVNULL,
    )
    return p.returncode, p.stdout.decode("utf-8", "replace"), p.stderr.decode("utf-8", "replace")


# 1. Help & usage error paths (status 0 on --help, status 2 on bad flags/args).
rc, out, err = run_cli("dry-run", "--help")
assert rc == 0 and out.startswith("usage: flyx dry-run") and not err, (rc, out[:120], err[:200])

for bad_args, needle in (
    (("dry-run",), "dry-run needs a model"),
    (("dry-run", str(model), "--frobnicate"), "unknown option --frobnicate"),
    (("dry-run", str(model), "--kv", "4"), "from 8 to 16"),
    (("dry-run", str(model), "--kv", "12"), "--kv must be 8 or 16"),
    (("dry-run", str(model), "--pinned", "20", "--ram", "10"), "--ram must be >= --pinned"),
):
    rc, out, err = run_cli(*bad_args)
    assert rc == 2 and not out and needle in err, (bad_args, rc, out[:100], err[:200])

with tempfile.TemporaryDirectory(prefix="flyx-dry-run-") as tmp_str:
    tmp = Path(tmp_str)

    # 2. Refuse overwriting an input model file.
    copy = tmp / model.name
    shutil.copyfile(model, copy)
    orig_bytes = copy.read_bytes()
    rc, out, err = run_cli("dry-run", str(copy), "--out", str(copy))
    assert rc == 1 and not out and "reads" in err and copy.read_bytes() == orig_bytes, (rc, err)

    # 3. Full prefill + decode dry-run to stdout on the tiny model (zero GPU, no backend needed).
    rc, out, err = run_cli(
        "dry-run", str(model),
        "--kv-pos", "256", "--prefill", "512", "--decode", "32", "--ctx", "1024",
        "--vram", "4", "--pinned", "4", "--ram", "8", "--ddr-bw", "64",
    )
    assert rc == 0 and not err, (rc, err[:400])
    trace = json.loads(out)
    assert trace["schema_version"] == 1
    assert trace["model"]["name"] == model.name
    assert trace["workload"]["kv_pos"] == 256
    assert trace["workload"]["prefill_rows"] == 512
    assert trace["workload"]["decode_tokens"] == 32
    assert trace["workload"]["max_ctx"] == 1024
    assert trace["hardware"]["ddr_cap_gbps"] == 64.0
    assert trace["decode"]["ok"] is True, trace["decode"]
    assert trace["decode"]["plain_round"]["ok"] is True
    assert trace["decode"]["plain_round"]["ms"] > 0.0
    assert trace["prefill"]["ok"] is True, trace["prefill"]
    assert len(trace["prefill"]["steps"]) > 0
    assert trace["prefill"]["timing"]["compute_total_ms"] > 0.0
    assert trace["prefill"]["timing"]["ttft_ms"] > 0.0
    assert len(trace["candidates"]) >= 1
    assert "vram_layout" in trace["prefill"]
    assert "host_ram" in trace["prefill"]
    assert "bandwidth_timeline" in trace["prefill"]

    # 4. Decode-only mode (--prefill 0).
    dec_json = tmp / "decode_only.json"
    rc, out, err = run_cli(
        "dry-run", str(model),
        "--kv-pos", "256", "--prefill", "0", "--decode", "64",
        "--out", str(dec_json),
    )
    assert rc == 0 and not out and not err, (rc, out[:100], err[:300])
    dec_trace = json.loads(dec_json.read_text(encoding="utf-8"))
    assert dec_trace["workload"]["prefill_rows"] == 0
    assert dec_trace["decode"]["ok"] is True
    assert dec_trace["prefill"] == {}

    # 5. End-to-end tools/plan_viz.py invocation directly on the model -> HTML + saved JSON.
    html_out = tmp / "report.html"
    saved_json = tmp / "saved.json"
    p = subprocess.run(
        [
            sys.executable, str(plan_viz), str(model),
            "--flyx", str(exe),
            "--kv-pos", "256", "--prefill", "512", "--decode", "32",
            "--tab", "profile",
            "--save-json", str(saved_json),
            "-o", str(html_out),
        ],
        env=env,
        capture_output=True,
        text=True,
        encoding="utf-8",
        timeout=60,
        stdin=subprocess.DEVNULL,
    )
    assert p.returncode == 0, (p.returncode, p.stdout, p.stderr)
    assert saved_json.is_file() and html_out.is_file()
    html_text = html_out.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert model.name in html_text
    assert '"schema_version":1' in html_text
    assert '__TRACE_JSON__' not in html_text

    # 6. Optional ModelTree-bearing fixture (e.g. tiny qwen4exp GGUF) verifies full tree + SessionKvGeometry.
    if extra_model is not None:
        rc, out, err = run_cli(
            "dry-run", str(extra_model),
            "--kv-pos", "128", "--prefill", "256", "--decode", "16", "--ctx", "512",
            "--vram", "4", "--pinned", "4", "--ram", "8",
        )
        assert rc == 0 and not err, (extra_model, rc, err[:400])
        qt = json.loads(out)
        assert qt["model"]["has_model_tree"] is True
        assert qt["decode"]["ok"] is True, qt["decode"]
        assert qt["prefill"]["ok"] is True, qt["prefill"]
        mt = qt["model_tree"]
        assert mt.get("children"), mt
        # Every layer node must have non-empty synthesized/declared inputs & outputs.
        layers = []

        def collect_layers(node):
            if node.get("kind") == "layer":
                layers.append(node)
            for ch in node.get("children", []):
                collect_layers(ch)

        collect_layers(mt)
        assert len(layers) > 0, mt
        for lyr in layers:
            assert lyr.get("inputs"), lyr["name"]
            assert lyr.get("outputs"), lyr["name"]
