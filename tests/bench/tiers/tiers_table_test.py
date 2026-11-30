# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/tiers/tiers_table.py on an output directory made up here: the table's medians and geometric mean, a drafter
whose text differed from plain decoding excluded from the best, a workload that timed no decode (0.0 tok/s) failed
and not a crash, and --recommended's JSON for a measured drafter (refused for a mismatched or unmeasured one).

    python tests/bench/tiers/tiers_table_test.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "bench", "tiers"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))

import tiers_table  # noqa: E402
from check import check, finish  # noqa: E402

WORKLOADS = ("code", "cache", "list", "reason")


def report(tok_s, per_round=1.0):
    return (f"\n[prompt 40 (reused 0) | prefill 12.0 ms | 512 tokens in 1000.0 ms = {tok_s:.1f} tok/s | 100 rounds, "
            f"{per_round:.2f} tokens/round, 4.0 drafts/round | finish 1]\n")


def write(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(text)


def made_up(out):
    """Tier T: plain 100 tok/s; fast 400 (its text differed from plain on one workload); slow 300; zero timed
    nothing on one workload."""
    speeds = {"plain": 100.0, "fast": 400.0, "slow": 300.0, "zero": 200.0}
    for d, v in speeds.items():
        for w in WORKLOADS:
            for rep, factor in ((1, 0.9), (2, 1.1), (3, 1.0)):  # median: the speed itself
                write(os.path.join(out, "speed", "T", f"{d}.{w}.{rep}.err"),
                      report(0.0 if d == "zero" and w == "list" else v * factor, 3.0 if d != "plain" else 1.0))
    write(os.path.join(out, "speed", "T", "slow.vram"), "1024\n3072\n2048\n")
    write(os.path.join(out, "sizes.tsv"), "T\t14350000000\n")
    write(os.path.join(out, "mismatches.txt"), "T fast reason: DIFFERENT from plain\n")
    write(os.path.join(out, "speed-header.txt"),
          "# 2026-11-29T10:00Z, flyx abc1234, config m.sh\nNVIDIA GeForce RTX 5090, 610.57.04, 2900 MHz\n")
    write(os.path.join(out, "kl", "T.txt"), "all  3072 positions  KL mean 0.0133  p90 0.0400  p99 0.1050  same top-1"
          "  95.35%  ppl 4.127 (ref 4.100)\n")
    write(os.path.join(out, "kl", "header.txt"), "# 2026-11-29T11:00Z\nNVIDIA RTX PRO 6000, 615.71.09, 2000 MHz\n")


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            tiers_table.main(list(argv))
        except SystemExit as e:  # sys.exit(message): the refusal, printed to stderr
            code = e.code if isinstance(e.code, int) else 1
            err.write(e.code if isinstance(e.code, str) else "")
        except Exception as e:  # noqa: BLE001  a crash is what a check reports
            code = f"{type(e).__name__}: {e}"
    return code, out.getvalue(), err.getvalue()


with tempfile.TemporaryDirectory() as out:
    made_up(out)
    drafters = ["plain", "fast", "slow", "zero"]
    code, table, _ = run(out, "T", "--", *drafters)
    check(code == 0, "table: runs", code)
    row = next((line for line in table.splitlines() if line.startswith("| T | 14.35 |")), "")
    check("| slow | 300.0 |" in row, "table: the best is the fastest drafter that matched plain, not fast", row)
    check("400.0 (3.00/r) MISMATCH" in row, "table: the mismatched drafter shown, marked", row)
    check("| fail |" in row, "table: a workload at 0.0 tok/s fails its configuration", row)
    check("| 0.0133 | 0.105 | 95.35 | 4.127 (4.100) |" in row, "table: KL, p99, top-1, ppl", row)
    check(row.endswith("| 3.0 |"), "table: the best's peak VRAM in GB", row)

    code, text, _ = run("--recommended", out, "T", "slow", "--", *drafters)
    rec = json.loads(text) if code == 0 else {}
    check(rec.get("drafter") == "slow", "--recommended: the drafter", text)
    m = rec.get("measured", {})
    check(m.get("flyx") == "abc1234" and m.get("date") == "2026-11-29", "--recommended: commit and date", m)
    check(m.get("gpu") == "NVIDIA GeForce RTX 5090, driver 610.57.04", "--recommended: the timing GPU", m)
    check(m.get("decode_tok_s") == {"plain": 100.0, "fast": 400.0, "slow": 300.0},
          "--recommended: every measured configuration's headline, none for the failed one", m)
    check(m.get("kl_vs_reference") == 0.0133 and m.get("top1_vs_reference_pct") == 95.35 and
          m.get("kl_positions") == 3072, "--recommended: KL, top-1, positions", m)
    check(m.get("kl_gpu") == "NVIDIA RTX PRO 6000, driver 615.71.09", "--recommended: the KL GPU", m)

    code, _, err = run("--recommended", out, "T", "fast", "--", *drafters)
    check(code != 0 and "differs from plain" in err, "--recommended: refuses a mismatched drafter", (code, err))
    code, _, err = run("--recommended", out, "T", "zero", "--", *drafters)
    check(code != 0 and "no measurement" in err, "--recommended: refuses a configuration that failed", (code, err))

sys.exit(finish("tiers_table_test"))
