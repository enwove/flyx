# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/tiers/tiers_table.py on an output directory made up here: the table's medians and geometric mean, a drafter
whose text differed from plain decoding excluded from the best, a workload that timed no decode (0.0 tok/s) failed
and not a crash, and --recommended's JSON for a measured drafter (refused for a mismatched or unmeasured one); --fit's
two tiers per card: the lowest KL above --min-ctx and the lowest KL that gets the model's own context (one row when
they are one tier), a tier's drafter the longest context then the fastest, a drafter flyx kept in 4 bits a candidate
and one it dropped, plain decoding, a chooser or a tier above --max-kl none, a card larger than the GPU not
measured.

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



def fit_load(out, card, ram, tier, drafter, ctx, gpu=None, nvfp4=False, dropped=False):
    d = os.path.join(out, "fit", f"{card}G.{ram}G")
    log = (f"flyx: --ctx max: context {ctx} tokens, the model's own\n" if ctx == 262144 else
           f"flyx: --ctx max: context {ctx} tokens, the longest the GPU and host memory hold "
           "(the model's own: 262144)\n")
    if gpu is not None:
        log = (f"flyx: context {ctx} tokens: K/V of the first {gpu} on the GPU, the rest in host memory, read over the "
               "bus once a conversation passes it\n") + log
    if nvfp4 or dropped:
        log += "flyx: adjusted load for available VRAM:\n"
        log += ("flyx:   - Speculative drafter (df) skipped due to tight VRAM; running plain decoding\n" if dropped
                else "flyx:   - DFlash2 drafter weights quantized to NVFP4 (4-bit) to save VRAM\n")
    write(os.path.join(d, f"{tier}.{drafter}.err"), log + report(1.0))
    write(os.path.join(d, f"{tier}.{drafter}.ok"), "")


with tempfile.TemporaryDirectory() as out:
    # A: the better tier (KL 0.01), B the smaller one (KL 0.05); auto is a chooser
    speeds = {("A", "plain"): 100, ("A", "df"): 340, ("A", "mtp"): 300, ("A", "auto"): 400,
              ("B", "plain"): 110, ("B", "df"): 345, ("B", "mtp"): 310, ("B", "auto"): 400}
    for (t, d), v in speeds.items():
        for w in WORKLOADS:
            write(os.path.join(out, "speed", t, f"{d}.{w}.1.err"), report(float(v)))
    for t, kl in (("A", "0.0100"), ("B", "0.0500")):
        write(os.path.join(out, "kl", f"{t}.txt"), f"all  3072 positions  KL mean {kl}  p90 0.1  p99 0.2  same top-1"
              "  95.00%  ppl 4.1 (ref 4.1)\n")
    own = 262144
    for t in "AB":  # 24 GB: everything gets the model's own context
        for d in ("plain", "df", "mtp", "auto"):
            fit_load(out, 24, 32, t, d, own)
    # 16 GB: A's longest is plain (130K, the reference: no candidate), then MTP (120K; DFlash2 in 4 bits 91K); B gets
    # all of it
    fit_load(out, 16, 32, "A", "plain", 131072, 2048)
    fit_load(out, 16, 32, "A", "df", 91136, 2048, nvfp4=True)
    fit_load(out, 16, 32, "A", "mtp", 122880, 2048)
    for d in ("plain", "df", "mtp"):
        fit_load(out, 16, 32, "B", d, own, 2048, nvfp4=d == "df")
        fit_load(out, 16, 16, "B", d, 204800, 2048, nvfp4=d == "df")
    # 12 GB: A's DFlash2 dropped and its MTP below --min-ctx; B's MTP 100K
    fit_load(out, 12, 32, "A", "df", own, dropped=True)
    fit_load(out, 12, 32, "A", "mtp", 20480)
    fit_load(out, 12, 32, "B", "mtp", 102400)
    os.makedirs(os.path.join(out, "fit", "8G.32G"))  # measured: nothing loaded

    def picks(*extra):
        code, text, _ = run("--fit", out, "--cards", "8 12 16 24 32", "--ram", "16 32", "--rank-ram", "32", *extra,
                            "--choosers", "auto", "A", "B", "--", "plain", "df", "mtp", "auto")
        rows = {}
        for line in text.splitlines():
            f = [x.strip() for x in line.strip("|").split("|")]
            if len(f) == 8 and f[0].isdigit():
                rows.setdefault(int(f[0]), []).append(f)
        return code, rows, text

    code, rows, text = picks()
    check(code == 0, "fit: runs", (code, text))
    check([r[1:4] for r in rows.get(24, [])] == [["both", "A", "df"]],
          "fit: one row when the quality tier gets the model's own context; of equal contexts the fastest drafter",
          rows.get(24))
    check([r[1:4] for r in rows.get(16, [])] == [["quality", "A", "mtp"], ["long context", "B", "df"]],
          "fit: quality the lowest KL, long context the lowest KL that gets 256K; a tier's longest-context drafter "
          "(not plain decoding), a 4-bit drafter a candidate", rows.get(16))
    check(rows.get(16, [[]] * 2)[1][4:6] == ["200K", "256K (2K on the GPU) nvfp4"],
          "fit: the context at every RAM size, the ranked one's GPU part", rows.get(16))
    check([r[1:4] for r in rows.get(12, [])] == [["quality", "B", "mtp"], ["long context", "-", "-"]],
          "fit: a dropped drafter and a tier below --min-ctx no candidates; no tier gets 256K", rows.get(12))
    check("nothing gets 32K" in rows.get(8, [[""] * 8])[0][7], "fit: a card where nothing loads", rows.get(8))
    check("not measured" in rows.get(32, [[""] * 8])[0][7], "fit: a card larger than the GPU is not measured",
          rows.get(32))
    check("| 16 | A | df | no | 89K (2K) nvfp4 |" in text and "| 12 | A | df | no | 256K (256K) dropped |" in text
          and "| 16 | A | auto (chooser) |" in text and "| 16 | A | plain (plain decoding) |" in text,
          "fit: every load, 4-bit and dropped drafters, plain decoding and choosers marked",
          text)
    code, rows, _ = picks("--max-kl", "0.02")
    check([r[1:4] for r in rows.get(16, [])] == [["quality", "A", "mtp"], ["long context", "-", "-"]],
          "fit: --max-kl leaves out the tier above it", rows.get(16))
    code, rows, _ = picks("--min-ctx", "200000")
    check([r[1:4] for r in rows.get(16, [])] == [["both", "B", "df"]], "fit: --min-ctx raises the floor",
          rows.get(16))

sys.exit(finish("tiers_table_test"))
