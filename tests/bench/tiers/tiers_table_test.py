# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/tiers/tiers_table.py on an output directory made up here: the table's medians and geometric mean, a drafter
whose text differed from plain decoding excluded from the best, a workload that timed no decode (0.0 tok/s) failed
and not a crash, --recommended's JSON for a list of measured drafters (refused for a mismatched or unmeasured one),
--order's drafters (the fastest, then a slower one only on less VRAM; of --files the one cards.json names),
--cards' table of several models, --verify's
comparison of packed files loaded on a real card with fit's loads; --fit's
two tiers per card: the lowest KL above --min-ctx and the lowest KL that gets the model's own context (one row when
they are one tier), a tier's drafter the longest context then the fastest, a drafter flyx kept in 4 bits a candidate
and one it dropped, plain decoding, a chooser, a tier above --max-kl or one slower than --min-tok-s on the card (its
own speed, a headless card's speed.<V>hG; the no-drafter row not held to it) none, a configuration not compared on a
real card left out there alone, a card timed without its headless twin warned of, the layers flyx kept on the GPU
where it streamed the rest, a card of --cards fit has no record of incomplete; timings of speed runs that finished
alone (their header closed), of reps that exited 0 (.ok), a report its line whole; --manifest refusing a speed header
not closed; --verify's and --drafted's --rounds file the report's run, its drafts the drafter's alone.

    python tests/bench/tiers/tiers_table_test.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import re
import shutil
import struct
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


def timed(path, text):
    """A speed rep's log (PATH, its .err) and the .ok run_tiers.sh speed's run writes beside it where flyx exited 0,
    without which the rep times nothing. The made-up failures keep it: what they check is the log."""
    write(path, text)
    write(path[:-len(".err")] + ".ok", "")


CLOSE = "# 2026-11-29T12:00Z, flyx abc1234, config m.sh\n"  # speed's closing header: written once it ran to its end


def ended(*dirs):
    """Each dir's speed-header.txt as run_tiers.sh speed leaves a run it finished: its header (a date line, where it has
    none), then the closing one."""
    for d in dirs:
        path = os.path.join(d, "speed-header.txt")
        write(path, (open(path).read() if os.path.exists(path) else "# 2026-11-29T10:00Z, flyx abc1234, config m.sh\n")
              + CLOSE)


def rounds(log, *rows):
    """LOG.rounds beside LOG.err: flyx run --rounds' file (main.cpp's JSON line a round, nlohmann's keys sorted), the
    prefill's line, then rows of (round, drafts), Engine::round_name's round ("mtp 3", "0": no drafter, "lookup")."""
    lines = [{"accepted": 0, "drafts": 0, "position": 40, "round": "prefill", "tokens": 1}]
    lines += [{"accepted": 0, "drafts": n, "position": 41 + i, "round": r, "tokens": 1}
              for i, (r, n) in enumerate(rows)]
    write(os.path.splitext(log)[0] + ".rounds", "".join(json.dumps(x, separators=(",", ":")) + "\n" for x in lines))


# a run's rounds after the prefill, as many as its report gives (DRAFTED's 6, PLAIN's 15)
DF = (("dflash2 7", 7), ("dflash2 3", 3)) + (("0", 0),) * 4  # rounds the first drafter proposed drafts in
MTP = (("mtp 3", 3),) + (("0", 0),) * 5
NONE = (("0", 0),) * 15  # plain decoding's: no drafts


def packed(out, name, words=None, confs=None, header=None, magic=b"FLYX\0\0\0\0", cut=0, version=2,
           requires=("gguf",)):
    """OUT/pack/<name>: a .flyx file's magic and header alone (flyx pack's "recommended" where words is given; format
    2's "requires", as flyx pack writes it, unless None), the header's length given as cut bytes more than it has."""
    if header is None:
        header = {} if words is None else {"recommended": {"drafter": words, "measured": {"configurations": confs}}}
    if requires is not None and isinstance(header, dict):
        header = {"requires": list(requires), **header}
    text = json.dumps(header).encode()
    os.makedirs(os.path.join(out, "pack"), exist_ok=True)
    with open(os.path.join(out, "pack", name), "wb") as f:
        f.write(magic + struct.pack("<IIQ", version, 0, len(text) + cut) + text)


def made_up(out):
    """Tier T: plain 100 tok/s; fast 400 (its text differed from plain on one workload); slow 300; zero timed
    nothing on one workload."""
    speeds = {"plain": 100.0, "fast": 400.0, "slow": 300.0, "zero": 200.0}
    for d, v in speeds.items():
        for w in WORKLOADS:
            for rep, factor in ((1, 0.9), (2, 1.1), (3, 1.0)):  # median: the speed itself
                timed(os.path.join(out, "speed", "T", f"{d}.{w}.{rep}.err"),
                      report(0.0 if d == "zero" and w == "list" else v * factor, 3.0 if d != "plain" else 1.0))
    write(os.path.join(out, "speed", "T", "slow.vram"), "1024\n3072\n2048\n")
    write(os.path.join(out, "sizes.tsv"), "T\t14350000000\n")
    write(os.path.join(out, "mismatches.txt"), "T fast reason: DIFFERENT from plain\n")
    write(os.path.join(out, "speed-header.txt"),
          "# 2026-11-29T10:00Z, flyx abc1234, config m.sh\nNVIDIA GeForce RTX 5090, 610.57.04, 2900 MHz\n" + CLOSE)
    write(os.path.join(out, "kl", "T.txt"), "all  3072 positions  KL mean 0.0133  p90 0.0400  p99 0.1050  same top-1"
          "  95.35%  ppl 4.127 (ref 4.100)\n")
    write(os.path.join(out, "kl", "header.txt"), "# 2026-11-29T11:00Z\nNVIDIA RTX PRO 6000, 615.71.09, 2000 MHz\n")


def run(*argv):
    out, err = io.StringIO(), io.StringIO()
    code = 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = tiers_table.main(list(argv)) or 0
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
    write(os.path.join(out, "speed.16G", "mismatches.txt"), "\nT slow list: DIFFERENT from plain\n")
    code, table, _ = run(out, "T", "--", *drafters)
    row = next((line for line in table.splitlines() if line.startswith("| T | 14.35 |")), "")
    check(code == 0 and "300.0 (3.00/r) MISMATCH" in row and "| - | nan |" in row,
          "table: a real card's mismatch too (a blank line skipped)", row)
    os.remove(os.path.join(out, "speed.16G", "mismatches.txt"))
    # a report cut short after its tokens a round (its line not ended with "| finish N]") is no timing
    whole = {}
    for rep in (1, 2, 3):
        path = os.path.join(out, "speed", "T", f"slow.list.{rep}.err")
        whole[path] = open(path).read()
        write(path, whole[path][:whole[path].index(" tokens/round") + len(" tokens/round")])
    code, table, _ = run(out, "T", "--", *drafters)
    row = next((line for line in table.splitlines() if line.startswith("| T | 14.35 |")), "")
    check(code == 0 and "| - | nan | 400.0 (3.00/r) MISMATCH | fail |" in row,
          "table: a decode report cut short after its tokens a round no timing", row)
    for path, text in whole.items():
        write(path, text)
    # a speed run that did not finish (no closing header): none of its timings counts, said
    write(os.path.join(out, "speed-header.txt"), "# 2026-11-29T10:00Z, flyx abc1234, config m.sh\nNVIDIA X\n")
    code, table, err = run(out, "T", "--", *drafters)
    row = next((line for line in table.splitlines() if line.startswith("| T | 14.35 |")), "")
    check(code == 0 and "| fail | - | nan | fail | fail | fail |" in row and "speed did not finish" in err,
          "table: a speed run not finished times nothing, and says so", (row, err))
    made_up(out)

    code, text, _ = run("--recommended", out, "T", "slow=sl", "zero=ze", "--", *drafters)
    check(code != 0, "--recommended: a configuration with a failed workload refused", code)
    code, text, _ = run("--recommended", out, "T", "slow=sl", "plain=pl", "--", *drafters)
    rec = json.loads(text) if code == 0 else {}
    check(rec.get("drafter") == ["sl", "pl"], "--recommended: the drafters' words, in order", text)
    check(rec.get("measured", {}).get("configurations") == ["slow", "plain"]
          and rec.get("measured", {}).get("peak_vram_gib") == {"slow": 3.0},
          "--recommended: the configurations and their peak VRAM", text)
    for named, why in ((("slow=sl", "plain=none"), "names no drafter"), (("slow=sl", "plain=auto"), "names no drafter"),
                       (("slow=sl", "plain=sl"), "named twice")):
        code, _, err = run("--recommended", out, "T", *named, "--", *drafters)
        check(code != 0 and why in err, f"--recommended: {' '.join(named)} refused (engine.cpp refuses it)", err)
    m = rec.get("measured", {})
    check(m.get("flyx") == "abc1234" and m.get("date") == "2026-11-29", "--recommended: commit and date", m)
    check(m.get("gpu") == "NVIDIA GeForce RTX 5090, driver 610.57.04", "--recommended: the timing GPU", m)
    check(m.get("decode_tok_s") == {"plain": 100.0, "fast": 400.0, "slow": 300.0},
          "--recommended: every measured configuration's headline, none for the failed one", m)
    check(m.get("kl_vs_reference") == 0.0133 and m.get("top1_vs_reference_pct") == 95.35 and
          m.get("kl_positions") == 3072, "--recommended: KL, top-1, positions", m)
    check(m.get("kl_gpu") == "NVIDIA RTX PRO 6000, driver 615.71.09", "--recommended: the KL GPU", m)

    code, _, err = run("--recommended", out, "T", "slow=slow", "fast=fast", "--", *drafters)
    check(code != 0 and "differs from plain" in err, "--recommended: refuses a mismatched drafter", (code, err))
    code, _, err = run("--recommended", out, "T", "zero=zero", "--", *drafters)
    check(code != 0 and "no measurement" in err, "--recommended: refuses a configuration that failed", (code, err))

with tempfile.TemporaryDirectory() as out:
    # D's rep 2 printed a whole report and exited non-zero (no .ok, a line in failures.txt): rep 1's 500 tok/s alone
    for d, v in (("plain", 100.0), ("D", 500.0)):
        for w in WORKLOADS:
            timed(os.path.join(out, "speed", "T", f"{d}.{w}.1.err"), report(v))
            write(os.path.join(out, "speed", "T", f"{d}.{w}.2.err"), report(100.0 if d == "D" else v))
    ended(out)
    code, table, _ = run(out, "T", "--", "plain", "D")
    row = next((line for line in table.splitlines() if line.startswith("| T |")), "")
    check(code == 0 and "| D | 500.0 | 500.0 (1.00/r) |" in row,
          "table: a rep that exited non-zero (no .ok) times nothing, whatever its report", row)



def fit_failed(out, cards, rams, tiers, drafters):
    """Every load of these that fit ran and the made-up ones do not name: it did not load (an .err and a .fail)."""
    for card in cards:
        for ram in rams:
            for t in tiers:
                for d in drafters:
                    base = os.path.join(out, "fit", f"{card}G.{ram}G", f"{t}.{d}")
                    if not any(os.path.exists(base + x) for x in (".err", ".ok", ".skipped")):
                        write(base + ".err", "error: the context does not fit\n")
                        write(base + ".fail", "")


def fit_load(out, card, ram, tier, drafter, ctx, gpu=None, nvfp4=False, dropped=False, layers=None):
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
    if layers is not None:
        log += f"flyx:   - {layers} target layers resident on GPU, remaining linear weights streamed from RAM\n"
    write(os.path.join(d, f"{tier}.{drafter}.err"), log + report(1.0))
    write(os.path.join(d, f"{tier}.{drafter}.ok"), "")


with tempfile.TemporaryDirectory() as out:
    # A: the better tier (KL 0.01), B the smaller one (KL 0.05); auto is a chooser
    speeds = {("A", "plain"): 100, ("A", "df"): 340, ("A", "mtp"): 300, ("A", "auto"): 400,
              ("B", "plain"): 110, ("B", "df"): 345, ("B", "mtp"): 310, ("B", "auto"): 400}
    for (t, d), v in speeds.items():
        for w in WORKLOADS:
            timed(os.path.join(out, "speed", t, f"{d}.{w}.1.err"), report(float(v)))
    ended(out)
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
    fit_load(out, 12, 32, "A", "plain", 65536)
    os.makedirs(os.path.join(out, "fit", "8G.32G"))  # measured: nothing loaded
    # 20 GB: A gets 256K only decoding plainly (MTP 100K), B (higher KL) with MTP: a no-drafter row for A
    fit_load(out, 20, 32, "A", "plain", own, 2048)
    fit_load(out, 20, 32, "A", "mtp", 102400, 2048)
    fit_load(out, 20, 32, "B", "mtp", own, 2048, layers=40)
    # 12 GB headless: B's MTP gets all of it
    fit_load(out, "12h", 32, "B", "mtp", own, 2048)
    # the 12 GB card's own speeds (run_tiers.sh speed on it): B's MTP 150 tok/s there
    for w in WORKLOADS:
        timed(os.path.join(out, "speed.12G", "B", f"mtp.{w}.1.err"), report(150.0))
    write(os.path.join(out, "speed.12G", "speed-header.txt"),
          "# 2026-11-30T12:00Z, flyx abc, config c.sh\nNVIDIA GeForce RTX 5070, 600.1, 2 MiB, 12227 MiB\n" + CLOSE)
    fit_failed(out, (8, 12, "12h", 16, 20, 24), (16, 32), "AB", ("plain", "df", "mtp", "auto"))  # 32 GB: not fit

    def picks(*extra, cards="8 12 12h 16 20 24"):
        code, text, _ = run("--fit", out, "--cards", cards, "--ram", "16 32", "--rank-ram", "32",
                            "--model", "M", "--json", os.path.join(out, "cards.json"), *extra,
                            "--choosers", "auto", "A", "B", "--", "plain", "df", "mtp", "auto")
        rows = {}
        for line in text.splitlines():
            f = [x.strip() for x in line.strip("|").split("|")]
            if len(f) == 9 and f[0].split()[0].isdigit():
                rows.setdefault(int(f[0]) if f[0].isdigit() else f[0], []).append(f)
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
    cards = json.load(open(os.path.join(out, "cards.json")))
    offered = [p for p in cards["cards"]["16"] if p["pick"] != "candidate"]
    check(cards["model"] == "M" and [p["tier"] for p in offered] == ["A", "B"] and offered[1]["ppl"] == 4.1
          and offered[1]["ctx"] == {"16": 204800, "32": 262144}
          and cards["measured"] == ["8", "12", "12h", "16", "20", "24"],
          "fit: --json, every candidate per card, the ones offered marked, and the cards measured", cards)
    check([r[1:4] for r in rows.get(20, [])] == [["quality", "A", "mtp"], ["long context", "B", "mtp"],
                                                  ["no drafter", "A", "plain"]],
          "fit: a tier of lower KL that gets the model's own context only decoding plainly: a no-drafter row",
          rows.get(20))
    check([r[1:4] for r in rows.get("12 headless", [])] == [["both", "B", "mtp"]]
          and rows.get(12, [[""] * 9])[0][6] == "150.0" and rows.get(24, [[""] * 9])[0][6] == "340.0*",
          "fit: a headless card's own rows; a real card's own tok/s, else the timing GPU's marked *", text)
    check("| 12 | B | plain (failed on the card) |" in text,
          "fit: plain decoding the card timed its tier without is no reference there, not the timing GPU's speed",
          text)
    check("Timed on: 12 GB: RTX 5070; * the timing GPU." in text and cards["gpus"] == {"12": "RTX 5070"},
          "fit: the GPU each card size was timed on, from its speed-header.txt", text)
    _, _, err = run("--fit", out, "--cards", "12 12h", "--ram", "16 32", "--rank-ram", "32", "B", "--", "plain", "mtp")
    check("speed.12G but no speed.12hG" in err, "fit: a card timed without its headless twin warned of", err)
    check([r[1:4] for r in rows.get(12, [])] == [["quality", "B", "mtp"], ["long context", "-", "-"]],
          "fit: a dropped drafter and a tier below --min-ctx no candidates; no tier gets 256K", rows.get(12))
    check("nothing gets 32K" in rows.get(8, [[""] * 9])[0][7], "fit: a card where nothing loads", rows.get(8))
    code, rows32, _ = picks(cards="8 12 12h 16 20 24 32")
    check(code == 0 and rows32.get(32, [[""] * 9])[0][7] == "not measured: fit has no record of the card"
          and json.load(open(os.path.join(out, "cards.json")))["incomplete"] == ["32"],
          "fit: a card fit has no record of (no directory of it at any RAM size) is incomplete, not one offering "
          "nothing", rows32.get(32))
    check("| 16 | A | df | no | 89K (2K) nvfp4 |" in text and "| 12 | A | df | no | 256K (256K) dropped |" in text
          and "| 16 | A | auto (chooser) |" in text and "| 16 | A | plain (plain decoding) |" in text,
          "fit: every load, 4-bit and dropped drafters, plain decoding and choosers marked",
          text)
    code, rows, _ = picks("--max-kl", "0.02")
    check([r[1:4] for r in rows.get(16, [])] == [["quality", "A", "mtp"], ["long context", "-", "-"]],
          "fit: --max-kl leaves out the tier above it", rows.get(16))
    code, text, _ = run("--fit", out, "--cards", "12", "--ram", "16 32", "--rank-ram", "32", "--choosers", "auto",
                        "A", "--", "plain", "auto")
    check(code == 0 and "| 12 | quality | A | plain |" in text,
          "fit: plain decoding the pick for a tier no drafter runs on", text)
    code, rows, _ = picks("--min-ctx", "200000")
    check([r[1:4] for r in rows.get(16, [])] == [["both", "B", "df"]], "fit: --min-ctx raises the floor",
          rows.get(16))
    code, rows, text = picks()
    check(rows.get(20, [[""] * 9] * 2)[1][5] == "256K (2K on the GPU, 40 layers)"
          and "| 20 | B | mtp | no | 256K (2K, 40 layers) |" in text,
          "fit: the layers flyx kept on the GPU where it streamed the rest from RAM", (rows.get(20), text))
    # --min-tok-s: the 12 GB card's own 150 tok/s is under 200, its headless twin its own 90 (speed.12hG, not the
    # desktop card's speed.12G)
    for w in WORKLOADS:
        timed(os.path.join(out, "speed.12hG", "B", f"mtp.{w}.1.err"), report(90.0))
    write(os.path.join(out, "speed.12hG", "speed-header.txt"),
          "# 2026-11-30T13:00Z, flyx abc, config c.sh\nNVIDIA GeForce RTX 5070, 600.1, 2 MiB, 12227 MiB\n" + CLOSE)
    code, rows, text = picks()
    check(rows.get("12 headless", [[""] * 9])[0][6] == "90.0", "fit: a headless card's own speeds (speed.<V>hG)",
          rows.get("12 headless"))
    write(os.path.join(out, "speed.12hG", "speed-header.txt"),
          "# 2026-11-30T13:00Z, flyx abc, config c.sh\nNVIDIA GeForce RTX 5070 Ti, 600.1, 2 MiB, 12227 MiB\n" + CLOSE)
    code, rows, text = picks()
    check("Timed on: 12 GB: RTX 5070; 12 GB headless: RTX 5070 Ti; * the timing GPU." in text
          and json.load(open(os.path.join(out, "cards.json")))["gpus"] == {"12": "RTX 5070", "12h": "RTX 5070 Ti"},
          "fit: a desktop card and its headless twin timed on two GPUs, both named", text)
    code, rows, text = picks("--min-tok-s", "200")
    check(code == 0 and "nothing gets 32K at 200 tok/s" in rows.get(12, [[""] * 9])[0][7]
          and "nothing gets 32K at 200 tok/s" in rows.get("12 headless", [[""] * 9])[0][7]
          and [r[1:4] for r in rows.get(24, [])] == [["both", "A", "df"]] and "| 12 | B | mtp (slow) |" in text,
          "fit: --min-tok-s leaves out what decodes slower on the card (its own speed), marked slow",
          (rows.get(12), rows.get("12 headless"), text))
    code, rows, _ = picks("--min-tok-s", "342")
    check([r[1:4] for r in rows.get(24, [])] == [["both", "B", "df"]],
          "fit: --min-tok-s on the timing GPU's speeds where the card has none (A's 340 under 342); no no-drafter row "
          "for A, whose drafters get the model's own context (too slowly: drafting did not cost it)", rows.get(24))
    # a fit record missing for a drafted configuration slower than --min-tok-s (A's DFlash2, 340 under 342): no pick
    # whatever it loads, so the card is complete; with no floor it could be one (faster than A's MTP), and the card
    # is not
    aside = os.path.join(out, "aside")
    os.makedirs(aside)
    for name in [n for n in os.listdir(os.path.join(out, "fit", "24G.32G")) if n.startswith("A.df.")]:
        os.rename(os.path.join(out, "fit", "24G.32G", name), os.path.join(aside, name))
    code, rows, _ = picks("--min-tok-s", "342")
    slow_ok = json.load(open(os.path.join(out, "cards.json")))["incomplete"]
    ranked = json.load(open(os.path.join(out, "cards.json")))
    check((ranked["min_tok_s"], ranked["max_kl"], ranked["rank_ram"], ranked["min_ctx"]) == (342.0, None, "32", 32768),
          "fit: cards.json records the policy it ranked under (verify holds the config to it)", ranked)
    code, _, _ = picks()
    no_floor = json.load(open(os.path.join(out, "cards.json")))["incomplete"]
    check([r[1:4] for r in rows.get(24, [])] == [["both", "B", "df"]] and slow_ok == [] and no_floor == ["24"],
          "fit: a missing load slower than --min-tok-s cannot change a pick (complete); without the floor it can",
          (rows.get(24), slow_ok, no_floor))
    for name in os.listdir(aside):
        os.rename(os.path.join(aside, name), os.path.join(out, "fit", "24G.32G", name))
    os.rmdir(aside)
    # the floor met to a rounding: the 12 GB card's own 150 tok/s (a geometric mean of 149.99999999999997) at 150
    code, rows, _ = picks("--min-tok-s", "150")
    check([r[1:4] for r in rows.get(12, [])][:1] == [["quality", "B", "mtp"]],
          "fit: a speed at --min-tok-s to a rounding is not slower than it", rows.get(12))
    code, rows, _ = picks("--min-tok-s", "400")
    check([r[1:4] for r in rows.get(20, [])] == [["-", "-", "-"], ["no drafter", "A", "plain"]],
          "fit: a no-drafter row where no drafted tier passes --min-tok-s and A's drafters cost context", rows.get(20))
    # A's MTP on the 20 GB card not measured: slower than the floor, no pick, but measured it might get the model's
    # own context, and then plain decoding would not alone: no no-drafter row, the card complete
    aside = os.path.join(out, "aside")
    os.makedirs(aside)
    for name in [n for n in os.listdir(os.path.join(out, "fit", "20G.32G")) if n.startswith("A.mtp.")]:
        os.rename(os.path.join(out, "fit", "20G.32G", name), os.path.join(aside, name))
    code, rows, _ = picks("--min-tok-s", "400")
    unsure = json.load(open(os.path.join(out, "cards.json")))["incomplete"]
    check(code == 0 and [r[1:4] for r in rows.get(20, [])] == [["-", "-", "-"]] and unsure == [],
          "fit: no no-drafter row where a drafter of the tier (slow or not) was not measured", (rows.get(20), unsure))
    for name in os.listdir(aside):
        os.rename(os.path.join(aside, name), os.path.join(out, "fit", "20G.32G", name))
    os.rmdir(aside)
    # a load that failed on the 12 GB card (not compared there) leaves B's MTP out on that card alone; a text that
    # differed on it, on every card
    write(os.path.join(out, "speed.12G", "mismatches.txt"), "B mtp code: not compared, no rep of it ran\n")
    code, rows, text = picks()
    check(code == 0 and "nothing gets 32K" in rows.get(12, [[""] * 9])[0][7]
          and [r[1:4] for r in rows.get("12 headless", [])] == [["both", "B", "mtp"]]
          and "| 12 | B | mtp (mismatch) |" in text and "| 12 headless | B | mtp | " in text
          and "| 12 | B | plain (failed on the card) |" in text,
          "fit: a real card's not-compared configuration left out on that card only; plain decoding, which the card "
          "timed the tier without, too (not the timing GPU's speed in its place)", (rows.get(12), text))
    write(os.path.join(out, "speed.12G", "mismatches.txt"), "B mtp code: DIFFERENT from plain\n")
    code, rows, _ = picks()
    check(rows.get("12 headless", [[""] * 9])[0][1] == "-",
          "fit: a real card's differing text leaves the configuration out on every card", rows.get("12 headless"))
    os.remove(os.path.join(out, "speed.12G", "mismatches.txt"))

    # --manifest: flyx-tiers.json from cards.json, the timing GPU's and each real card's commit; every drafted pick's
    # configuration in its tier's packed file (its own header's)
    picks()
    for t in "AB":
        packed(out, f"M-{t}.flyx", ["dflash2", "mtp"], ["df", "mtp"])
    write(os.path.join(out, "speed-header.txt"), "# 2026-11-29T10:00Z, flyx abc1234, config m.sh\nNVIDIA X\n" + CLOSE)
    code, text, err = run("--manifest", out, "--mib", "8=8151 12=12227 16=16303 20=20475 24=24564", "--others",
                          "2.5", "--smaller", "S/small", "--words", "df=dflash2 mtp=mtp plain=none auto=auto", "--",
                          "A=M-A.flyx", "B=M-B.flyx")
    doc = json.loads(text) if code == 0 else {}
    by = {(c["vram_gb"], c["headless"]): c for c in doc.get("cards", [])}
    manifest_args = ("--manifest", out, "--mib", "8=8151 12=12227 16=16303 20=20475 24=24564", "--words",
                     "df=dflash2 mtp=mtp plain=none auto=auto", "--", "A=M-A.flyx", "B=M-B.flyx")
    packed(out, "M-B.flyx", ["dflash2"], ["df"])
    code_held, _, err_held = run(*manifest_args)
    packed(out, "M-B.flyx", ["dflash2", "mtp"], ["df"])
    code_uneven, _, err_uneven = run(*manifest_args)
    packed(out, "M-B.flyx", ["dflash2", "mtp"], ["df", "mtp"], magic=b"GGUF\0\0\0\0")
    code_magic, _, err_magic = run(*manifest_args)
    os.remove(os.path.join(out, "pack", "M-B.flyx"))
    code_unpacked, _, err_unpacked = run(*manifest_args)
    # a header recording a configuration under another --drafter word than the config's (manifest would publish
    # df's dflash2 for a file drafting with MTP), one naming a configuration the config does not, configurations
    # that are no list (a bare string), and one cut short (its length past the file's end)
    for header, cut, why in (({"drafter": ["mtp", "dflash2"], "measured": {"configurations": ["df", "mtp"]}}, 0,
                              "records df as --drafter mtp, the config gives --drafter dflash2"),
                             ({"drafter": ["dflash2", "mtp"], "measured": {"configurations": ["df", "m2"]}}, 0,
                              "records m2 as --drafter mtp, the config gives no such configuration"),
                             ({"drafter": "mtp", "measured": {"configurations": "m"}}, 0, "are no lists of names"),
                             ({"drafter": ["dflash2", "mtp"], "measured": {"configurations": ["df", "mtp"]}}, 9,
                              "cut short")):
        packed(out, "M-B.flyx", header={"recommended": header}, cut=cut)
        code_bad, _, err_bad = run(*manifest_args)
        check(code_bad != 0 and why in err_bad, f"--manifest: a packed file's header refused: {why}", err_bad)
    packed(out, "M-B.flyx", ["dflash2", "mtp"], ["df", "mtp"])
    check(code_held != 0 and "B: drafted with mtp, which its packed file does not hold (df)" in err_held
          and code_uneven != 0 and "2 drafters recommended (dflash2 mtp) and 1 configurations (df)" in err_uneven
          and code_magic != 0 and "M-B.flyx: no .flyx file" in err_magic
          and code_unpacked != 0 and "B: not packed (no pack/M-B.flyx" in err_unpacked,
          "--manifest: a pick drafted with what its tier's packed file does not hold (its header's), a header whose "
          "lists differ, a file that is no .flyx, or no packed file, refused",
          (err_held, err_uneven, err_magic, err_unpacked))
    check(code == 0 and doc["format"] == 1 and doc["smaller"] == "S/small" and doc["rams"] == [16, 32]
          and doc["measured"]["flyx"] == "abc1234, abc" and doc["measured"]["date"] == "2026-11-30"
          and by[(16, False)]["card_mib"] == 16303
          and by[(16, False)]["quality"]["file"] == "M-A.flyx" and by[(16, False)]["quality"]["drafter"] == "mtp"
          and by[(16, False)]["long_context"]["ctx"] == {"16": 204800, "32": 262144}
          and by[(16, False)]["long_context"]["drafter"] == "dflash2"
          and by[(24, False)]["quality"]["tok_s_card"] is False and by[(12, False)]["quality"]["tok_s_card"] is True
          and by[(24, False)]["quality"] == by[(24, False)]["long_context"]
          and "plain" not in [p["drafter"] for c in doc["cards"] for p in (c.get("quality"), c.get("long_context"))
                              if p]
          and (12, True) in by and (8, False) not in by and "M-A.flyx M-B.flyx" in err,
          "--manifest: per card its two picks' files, drafters and context by RAM; no no-drafter row; a card with "
          "none left out; every commit measured with", (text, err))
    # a speed run begun since the table, on the timing GPU or a real card, and stopped (or running): its header not
    # closed, the picks not of its commit
    for sub in (".", "speed.12G"):
        header = os.path.join(out, sub, "speed-header.txt")
        closed = open(header).read()
        write(header, "# 2026-12-01T10:00Z, flyx def5678, config m.sh\nNVIDIA X\n")
        code_open, _, err_open = run(*manifest_args)
        write(header, closed)
        check(code_open != 0 and f"{os.path.normpath(os.path.join(out, sub))}/speed-header.txt: no closing header"
              in err_open, f"--manifest: {sub}'s speed-header.txt not closed refused", err_open)
    mib = "8=8151 12=12227 16=16303 20=20475 24=24564"
    words = "df=dflash2 mtp=mtp plain=none auto=auto"
    code, _, err = run("--manifest", out, "--mib", mib, "--words", words, "--", "A=M-A.flyx")
    check(code != 0 and "B: no .flyx file named" in err, "--manifest: a pick with no file named refused", err)
    code, _, err = run("--manifest", out, "--mib", mib, "--words", "df=dflash2", "--", "A=M-A.flyx", "B=M-B.flyx")
    check(code != 0 and "mtp: no --drafter word" in err, "--manifest: a pick's configuration with no word refused", err)
    code, _, err = run("--manifest", out, "--mib", "8=8151 12=12227 16=16303", "--words", words, "--", "A=M-A.flyx",
                       "B=M-B.flyx")
    check(code != 0 and "no card_mib for 20 GB, 24 GB" in err, "--manifest: a card with no card_mib refused", err)
    # fit skipped A's MTP on the 16 GB card at 16 GB of RAM (this machine had less than 8 GiB available)
    for x in (".err", ".fail"):
        os.remove(os.path.join(out, "fit", "16G.16G", "A.mtp" + x))
    write(os.path.join(out, "fit", "16G.16G", "A.mtp.skipped"), "")
    code, rows, text = picks()
    cards = json.load(open(os.path.join(out, "cards.json")))
    check(rows.get(16, [[""] * 9])[0][4] == "not measured" and "| 16 | A | mtp | not measured |" in text
          and next(p for p in cards["cards"]["16"] if p["tier"] == "A")["ctx"] == {"16": None, "32": 122880},
          "fit: a load fit skipped is not measured, not one that does not load (cards.json: null)",
          (rows.get(16), text))
    code, _, err = run("--manifest", out, "--mib", mib, "--words", words, "--", "A=M-A.flyx", "B=M-B.flyx")
    check(code != 0 and "16 GB, A: not measured at RAM 16 GB" in err,
          "--manifest: a pick not measured at a RAM size refused (0 would say it does not load)", err)
    write(os.path.join(out, "fit", "16G.16G", "A.mtp.err"), "error\n")
    write(os.path.join(out, "fit", "16G.16G", "A.mtp.fail"), "")
    code, _, err = run("--fit", out, "--cards", "16", "--ram", "16 32", "--rank-ram", "32", "A", "--", "plain", "mtp")
    check(code != 0 and ".fail and .skipped both" in err, "fit: a load both skipped and run refused", err)
    os.remove(os.path.join(out, "fit", "16G.16G", "A.mtp.skipped"))
    write(os.path.join(out, "fit", "16G.16G", "A.mtp.ok"), "")
    code, _, err = run("--fit", out, "--cards", "16", "--ram", "16 32", "--rank-ram", "32", "A", "--", "plain", "mtp")
    check(code != 0 and ".ok and .fail both" in err, "fit: a load both loaded and failed refused", err)
    os.remove(os.path.join(out, "fit", "16G.16G", "A.mtp.ok"))
    # fit stopped while flyx ran A's MTP: its .err and no marker is no load that failed, but one not measured
    os.remove(os.path.join(out, "fit", "16G.16G", "A.mtp.fail"))
    code, rows, text = picks()
    check(code == 0 and "| 16 | A | mtp | not measured |" in text,
          "fit: a bare .err (fit stopped while flyx ran) not measured, not a load that failed", text)
    write(os.path.join(out, "fit", "16G.16G", "A.mtp.fail"), "")
    # a load at the ranking RAM size with no record (fit stopped, or skipped it): the card offers nothing, and
    # --manifest refuses rather than publish what is left
    os.rename(os.path.join(out, "fit", "16G.32G", "B.df.err"), os.path.join(out, "B.df.err"))
    os.rename(os.path.join(out, "fit", "16G.32G", "B.df.ok"), os.path.join(out, "B.df.ok"))
    code, rows, text = picks()
    cards = json.load(open(os.path.join(out, "cards.json")))
    check(code == 0 and [r[1] for r in rows.get(16, [])] == ["-"] and "not measured at RAM 32 GB: B df" in text
          and cards["incomplete"] == ["16"] and "16" not in cards["cards"],
          "fit: a card missing a load at the ranking RAM size offers nothing (cards.json: incomplete)",
          (rows.get(16), cards["incomplete"]))
    code, _, err = run("--manifest", out, "--mib", mib, "--words", words, "--", "A=M-A.flyx", "B=M-B.flyx")
    check(code != 0 and "ranking RAM size of card 16" in err, "--manifest: a card not measured at RAM 32 refused", err)
    code, _, err = run("--cards", os.path.join(out, "cards.json"))
    check(code != 0 and "ranking RAM size of M 16" in err, "--cards: a model's card not measured refused", err)
    os.rename(os.path.join(out, "B.df.err"), os.path.join(out, "fit", "16G.32G", "B.df.err"))
    os.rename(os.path.join(out, "B.df.ok"), os.path.join(out, "fit", "16G.32G", "B.df.ok"))
    # 24 GB with no record of B (a run that left the smaller tier out): B's KL is above the long-context pick's (A),
    # so it could change no pick: the card is complete; with no record of A's DFlash2 too (the pick's tier, faster
    # than its MTP there), it is not
    held = os.path.join(out, "held")
    os.makedirs(held)
    for name in os.listdir(os.path.join(out, "fit", "24G.32G")):
        if name.startswith("B."):
            os.rename(os.path.join(out, "fit", "24G.32G", name), os.path.join(held, name))
    code, rows, text = picks()
    cards = json.load(open(os.path.join(out, "cards.json")))
    check(code == 0 and [r[1:4] for r in rows.get(24, [])] == [["both", "A", "df"]] and cards["incomplete"] == [],
          "fit: a card missing loads of a tier of higher KL than its long-context pick is complete",
          (rows.get(24), cards["incomplete"]))
    for name in [n for n in os.listdir(os.path.join(out, "fit", "24G.32G")) if n.startswith("A.df.")]:
        os.rename(os.path.join(out, "fit", "24G.32G", name), os.path.join(held, name))
    code, rows, text = picks()
    cards = json.load(open(os.path.join(out, "cards.json")))
    check(code == 0 and cards["incomplete"] == ["24"] and "not measured at RAM 32 GB: A df (" in text,
          "fit: a card missing a load of the long-context pick's tier is incomplete", (cards["incomplete"], text))
    for name in os.listdir(held):
        os.rename(os.path.join(held, name), os.path.join(out, "fit", "24G.32G", name))
    os.rmdir(held)
    # a load that loaded (.ok) with its log cut short, no context in it: not measured, not "does not load" (0)
    cut = os.path.join(out, "fit", "16G.16G", "B.df.err")
    whole = open(cut).read()
    write(cut, "flyx: loading\n")
    picks()
    cards = json.load(open(os.path.join(out, "cards.json")))
    long16 = next(p for p in cards["cards"]["16"] if p["pick"] == "long context")
    code, _, err = run("--manifest", out, "--mib", mib, "--words", words, "--", "A=M-A.flyx", "B=M-B.flyx")
    check(long16["ctx"]["16"] is None and code != 0 and "16 GB, B: not measured at RAM 16" in err,
          "fit: a load whose log was cut short (no context) not measured, --manifest refusing it", (long16, err))
    write(cut, whole)
    # a pick with no context at a RAM size (a cards.json made otherwise): not measured, not 0 ("does not load")
    picks()
    cards = json.load(open(os.path.join(out, "cards.json")))
    del next(p for p in cards["cards"]["16"] if p["pick"] == "quality")["ctx"]["16"]
    write(os.path.join(out, "cards.json"), json.dumps(cards))
    code, _, err = run("--manifest", out, "--mib", mib, "--words", words, "--", "A=M-A.flyx", "B=M-B.flyx")
    check(code != 0 and "16 GB, A: not measured at RAM 16 GB" in err,
          "--manifest: a pick missing a RAM size's context refused, not published as 0", err)
    # a tier no drafter runs on: plain decoding its pick, flyx-tiers.json's drafter none (flyx run's --drafter word)
    code, text, _ = run("--fit", out, "--cards", "12", "--ram", "16 32", "--rank-ram", "32", "--json",
                        os.path.join(out, "cards.json"), "--choosers", "auto", "A", "--", "plain", "auto")
    code, text, err = run("--manifest", out, "--mib", mib, "--words", words, "--", "A=M-A.flyx")
    doc = json.loads(text) if code == 0 else {}
    check(code == 0 and doc["cards"][0]["quality"]["drafter"] == "none",
          "--manifest: plain decoding's pick gives drafter none, not the configuration's name", (text, err))
    # a header flyx does not read (flyx_format.cpp): refused for plain decoding's pick too, which reads no drafter in it
    for kw, why in (({"header": []}, "a header that is no JSON object"), ({"version": 3}, "file format 3, which"),
                    ({"requires": None}, 'file format 2 without "requires"'),
                    ({"version": 1}, 'file format 1 with "requires" ["gguf"]'),
                    ({"requires": ()}, 'file format 2 with "requires" []')):
        packed(out, "M-A.flyx", **kw)
        code, _, err = run("--manifest", out, "--mib", mib, "--words", words, "--", "A=M-A.flyx")
        check(code != 0 and why in err, f"--manifest: a packed file flyx does not read refused: {why}", err)
    packed(out, "M-A.flyx", version=1, requires=None)
    code, _, err = run("--manifest", out, "--mib", mib, "--words", words, "--", "A=M-A.flyx")
    check(code == 0, "--manifest: a file of format 1 (no \"requires\") read", err)
    # a headless card whose speed run timed nothing (it stopped before a load): its twin still warned of
    write(os.path.join(out, "speed.24G", "speed-header.txt"),
          "# 2026-11-30T12:00Z, flyx abc, config c.sh\nNVIDIA X\n" + CLOSE)
    for w in WORKLOADS:
        timed(os.path.join(out, "speed.24G", "A", f"df.{w}.1.err"), report(300.0))
    write(os.path.join(out, "speed.24hG", "speed-header.txt"), "# 2026-11-30T12:00Z, flyx abc, config c.sh\n")
    fit_load(out, "24h", 32, "A", "df", own)
    _, text, err = run("--fit", out, "--cards", "24 24h", "--ram", "16 32", "--rank-ram", "32", "A", "--", "plain",
                       "df")
    check("speed.24G but no speed.24hG" in err and "Timed on: 24 GB: X; *" in text,
          "fit: a twin whose speed directory timed nothing warned of, and not named as timed", (err, text))
    for d in ("speed.24G", "speed.24hG", os.path.join("fit", "24hG.32G")):
        shutil.rmtree(os.path.join(out, d))
    # a mismatches.txt that cannot be read is an error, not a clean run
    os.makedirs(os.path.join(out, "speed.32G", "mismatches.txt"))
    code, _, _ = run("--fit", out, "--cards", "12", "--ram", "16 32", "--rank-ram", "32", "A", "--", "plain", "df")
    check(code != 0, "fit: an unreadable mismatches.txt fails", code)
    shutil.rmtree(os.path.join(out, "speed.32G"))
    code, _, err = run("--fit", out, "--cards", "16", "--ram", "16 32", "--rank-ram", "48", "A", "--", "plain", "df")
    check(code != 0 and "--rank-ram 48 is none of --ram 16 32" in err, "fit: --rank-ram not a RAM size refused", err)
    os.makedirs(os.path.join(out, "speed.12G", "speed"))
    code, _, err = run("--fit", out, "--cards", "12", "--ram", "16 32", "--rank-ram", "32", "A", "--", "plain", "df")
    check(code != 0 and "speed.12G/speed: copy" in err, "fit: a real card's speed/ copied as a directory refused", err)
    os.rmdir(os.path.join(out, "speed.12G", "speed"))

with tempfile.TemporaryDirectory() as out:
    # --files: a packed file holds one of the drafters with a file of their own (df, ds).  T's is the one of the
    # fastest card's pick (the 32 GB card's ds), and the 24 GB card, df's own fastest, picks among T's file: ds.  U,
    # which no card picks, takes the fastest on the timing GPU (df).
    timing = {("T", "plain"): 100, ("T", "mtp"): 300, ("T", "df"): 400, ("T", "ds"): 420,
              ("U", "plain"): 110, ("U", "mtp"): 290, ("U", "df"): 320, ("U", "ds"): 310}
    on_card = {24: {"plain": 90, "mtp": 200, "df": 240, "ds": 230}, 16: {"plain": 80, "mtp": 160, "df": 150, "ds": 120}}
    for (t, d), v in timing.items():
        for w in WORKLOADS:
            timed(os.path.join(out, "speed", t, f"{d}.{w}.1.err"), report(float(v)))
            for c, own_speeds in on_card.items():
                timed(os.path.join(out, f"speed.{c}G", t, f"{d}.{w}.1.err"), report(float(own_speeds[d])))
        for c in (16, 24, 32):
            fit_load(out, c, 32, t, d, 262144)
    ended(out, os.path.join(out, "speed.16G"), os.path.join(out, "speed.24G"))
    for t, kl in (("T", "0.0100"), ("U", "0.0500")):
        write(os.path.join(out, "kl", f"{t}.txt"), f"all  3072 positions  KL mean {kl}  p90 0.1  p99 0.2  same top-1"
              "  95.00%  ppl 4.1 (ref 4.1)\n")

    def file_picks(*extra):
        code, text, _ = run("--fit", out, "--cards", "16 24 32", "--ram", "32", "--json",
                            os.path.join(out, "cards.json"), *extra, "T", "U", "--", "plain", "mtp", "df", "ds")
        return code, {f[0]: f[3] for line in text.splitlines()
                      if len(f := [x.strip() for x in line.strip("|").split("|")]) == 8 and f[0].isdigit()}, text
    code, drafted, _ = file_picks()
    check(code == 0 and drafted == {"16": "mtp", "24": "df", "32": "ds"}, "fit: without --files, each card's fastest",
          drafted)
    code, drafted, text = file_picks("--files", "df ds")
    files = json.load(open(os.path.join(out, "cards.json"))).get("files")
    check(code == 0 and drafted == {"16": "mtp", "24": "ds", "32": "ds"} and files == {"T": "ds", "U": "df"}
          and "a tier's file holds one drafter of df, ds (T ds, U df)" in text,
          "fit --files: a tier's file holds the fastest card's; every card picks among what it holds; a tier no card "
          "picks the timing GPU's fastest", (drafted, files))
    for x in (".err", ".ok"):  # T df on the 24 GB card not measured: a drafter T's file does not hold
        os.remove(os.path.join(out, "fit", "24G.32G", "T.df" + x))
    code, drafted, text = file_picks("--files", "df ds")
    incomplete = json.load(open(os.path.join(out, "cards.json")))["incomplete"]
    check(code == 0 and drafted.get("24") == "ds" and incomplete == [],
          "fit --files: a load of a drafter the tier's file does not hold, not measured, leaves the card complete",
          (drafted, incomplete))
    # ... unless the card, measured, could have voted for it: df on the 24 GB card at 500 tok/s, past the 32 GB
    # card's ds (420), would make df T's file for every card
    for w in WORKLOADS:
        timed(os.path.join(out, "speed.24G", "T", f"df.{w}.1.err"), report(500.0))
    code, drafted, text = file_picks("--files", "df ds")
    incomplete = json.load(open(os.path.join(out, "cards.json")))["incomplete"]
    check(code == 0 and incomplete == ["24"] and "T df" in text,
          "fit --files: a load not measured that could change a tier's file leaves the card incomplete",
          (incomplete, text))
    for w in WORKLOADS:
        timed(os.path.join(out, "speed.24G", "T", f"df.{w}.1.err"), report(240.0))
    fit_load(out, 24, 32, "T", "df", 262144)
    # plain decoding is the 16 GB card's pick of T where the drafters T's file holds do not run there (ds and MTP
    # not compared on it), whatever df, which the file does not hold, would do
    write(os.path.join(out, "speed.16G", "mismatches.txt"), "T ds code: not compared, no rep of it ran\n"
          "T mtp code: not compared, no rep of it ran\n")
    code, _, text = file_picks("--files", "df ds")
    check(code == 0 and re.search(r"^\| 16 \| \w+ \| T \| plain \|", text, re.M) is not None,
          "fit --files: plain decoding a card's pick where only a drafter the tier's file does not hold runs",
          [x for x in text.splitlines() if x.startswith("| 16 |")])
    os.remove(os.path.join(out, "speed.16G", "mismatches.txt"))

with tempfile.TemporaryDirectory() as out:
    # --files on a tie: of two cards' votes as fast, the one voted first (the 16 GB card's) makes the file.  E on the
    # 16 GB card and D on the 24 GB one decode 400 tok/s, the other 350; E's 16 GB load not measured, the 16 GB card
    # voting before the 24 GB card's D could make E T's file: incomplete
    for d, v in (("plain", 100), ("D", 380), ("E", 380)):
        for w in WORKLOADS:
            timed(os.path.join(out, "speed", "T", f"{d}.{w}.1.err"), report(float(v)))
    for c, own_speeds in ((16, {"plain": 90, "D": 350, "E": 400}), (24, {"plain": 90, "D": 400, "E": 350})):
        for d, v in own_speeds.items():
            for w in WORKLOADS:
                timed(os.path.join(out, f"speed.{c}G", "T", f"{d}.{w}.1.err"), report(float(v)))
            if (c, d) != (16, "E"):
                fit_load(out, c, 32, "T", d, 262144)
    ended(out, os.path.join(out, "speed.16G"), os.path.join(out, "speed.24G"))
    write(os.path.join(out, "kl", "T.txt"), "all  3072 positions  KL mean 0.0100  p90 0.1  p99 0.2  same top-1  95.00%"
          "  ppl 4.1 (ref 4.1)\n")

    def tie():
        code, _, _ = run("--fit", out, "--cards", "16 24", "--ram", "32", "--json", os.path.join(out, "cards.json"),
                         "--files", "D E", "T", "--", "plain", "D", "E")
        doc = json.load(open(os.path.join(out, "cards.json")))
        return code, doc["incomplete"], doc["files"]
    code, incomplete, files = tie()
    check(code == 0 and incomplete == ["16"] and files == {"T": "D"},
          "fit --files: a card not measured that would win a tie by voting first is incomplete", (incomplete, files))
    fit_load(out, 16, 32, "T", "E", 262144)
    code, incomplete, files = tie()
    check(code == 0 and incomplete == [] and files == {"T": "E"},
          "fit --files: measured, its vote wins the tie (the first card's of two as fast)", (incomplete, files))

with tempfile.TemporaryDirectory() as out:
    # --files: a card's vote for the drafter already winning the tier's file changes nothing.  D and plain load on
    # both cards, E on the 24 GB card alone measured; D 400 tok/s, E 350 on both: whatever E does on the 16 GB card,
    # both cards pick D, which T's file holds
    for d, v in (("plain", 150), ("D", 400), ("E", 350)):
        for w in WORKLOADS:
            for sub in ("speed", "speed.16G", "speed.24G"):
                timed(os.path.join(out, sub, "T", f"{d}.{w}.1.err"), report(float(v)))
        for c in (16, 24):
            if (c, d) != (16, "E"):
                fit_load(out, c, 32, "T", d, 262144)
    write(os.path.join(out, "fit", "16G.32G", "T.E.skipped"), "this GPU had less free memory than the card\n")
    ended(out, os.path.join(out, "speed.16G"), os.path.join(out, "speed.24G"))
    write(os.path.join(out, "kl", "T.txt"), "all  3072 positions  KL mean 0.0100  p90 0.1  p99 0.2  same top-1  95.00%"
          "  ppl 4.1 (ref 4.1)\n")

    def same_vote():
        code, _, _ = run("--fit", out, "--cards", "16 24", "--ram", "32", "--rank-ram", "32", "--min-ctx", "128",
                         "--min-tok-s", "100", "--json", os.path.join(out, "cards.json"), "--files", "D E", "T", "--",
                         "plain", "D", "E")
        doc = json.load(open(os.path.join(out, "cards.json")))
        return code, doc["incomplete"], doc["files"], [p["drafter"] for p in doc["cards"].get("16", [])]
    code, incomplete, files, drafted = same_vote()
    check(code == 0 and incomplete == [] and files == {"T": "D"} and drafted == ["D"],
          "fit --files: a card not measured whose vote as fast as the winner's is for the same drafter is complete",
          (incomplete, files, drafted))
    for w in WORKLOADS:  # ... or faster: D 450 tok/s on the 16 GB card
        timed(os.path.join(out, "speed.16G", "T", f"D.{w}.1.err"), report(450.0))
    code, incomplete, files, drafted = same_vote()
    check(code == 0 and incomplete == [] and files == {"T": "D"} and drafted == ["D"],
          "fit --files: a card not measured whose vote faster than the winner's is for the same drafter is complete",
          (incomplete, files, drafted))

KL_LINE = "all  3072 positions  KL mean 0.0100  p90 0.1  p99 0.2  same top-1  95.00%  ppl 4.1 (ref 4.1)\n"


def dominance(out, on_card, skipped, ctx=None, files=("--files", "D E"), mismatched=""):
    """T's plain decoding, D and E timed on each card (on_card: {card: {drafter: tok/s}}), every load at the model's
    own context (ctx: {(card, drafter): context} otherwise) but the skipped (card, drafter) ones, mismatched the timing
    GPU's mismatches.txt: --fit's incomplete cards and T's file drafter."""
    shutil.rmtree(out)
    if mismatched:
        write(os.path.join(out, "mismatches.txt"), mismatched)
    for c, speeds in on_card.items():
        for d, v in speeds.items():
            for w in WORKLOADS:
                timed(os.path.join(out, "speed", "T", f"{d}.{w}.1.err"), report(float(v)))
                timed(os.path.join(out, f"speed.{c}G", "T", f"{d}.{w}.1.err"), report(float(v)))
            if (c, d) in skipped:
                write(os.path.join(out, "fit", f"{c}G.32G", f"T.{d}.skipped"), "less free memory than the card\n")
            else:
                fit_load(out, c, 32, "T", d, (ctx or {}).get((c, d), 262144))
    ended(out, *(os.path.join(out, f"speed.{c}G") for c in on_card))
    write(os.path.join(out, "kl", "T.txt"), KL_LINE)
    cards = " ".join(map(str, on_card))
    code, text, _ = run("--fit", out, "--cards", cards, "--ram", "32", "--json", os.path.join(out, "cards.json"),
                        *files, "T", "--", "plain", "D", "E")
    doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
    return code, doc.get("incomplete"), doc.get("files"), text


with tempfile.TemporaryDirectory() as out:
    # E not measured on a card where D, measured, gets the model's own context (no load gets more) and is faster:
    # E is never T's drafter there (the longest context, then the fastest), its card's picks and vote D's whatever
    # E loads
    a = {16: {"plain": 150, "D": 400, "E": 350}, 24: {"plain": 150, "D": 400, "E": 350}}
    code, incomplete, files, text = dominance(out, a, {(16, "E"), (24, "E")})
    check(code == 0 and incomplete == [] and files == {"T": "D"},
          "fit --files: a rival not measured slower than a measured drafter of its tier at the model's own context "
          "changes no card (every card's)", (incomplete, files, text))
    code, incomplete, files, text = dominance(out, a, {(16, "E"), (24, "E")}, files=())
    check(code == 0 and incomplete == [], "fit: a load not measured slower than a measured drafter of its tier at "
          "the model's own context changes no pick", (incomplete, text))
    b = {16: {"plain": 150, "D": 500, "E": 450}, 24: {"plain": 150, "D": 400, "E": 350},
         32: {"plain": 150, "D": 390, "E": 340}}
    code, incomplete, files, text = dominance(out, b, {(16, "E")})
    check(code == 0 and incomplete == [] and files == {"T": "D"},
          "fit --files: the fastest card's rival not measured, slower there than D at the model's own context, "
          "changes no vote", (incomplete, files, text))
    # ... but where E is faster on the card, or D gets less than the model's own context there (E might get more),
    # the card is incomplete, with --files or without
    for faster, ctx, why in ((550, None, "faster than D"), (450, {(16, "D"): 131072}, "where D gets less context")):
        for extra in (("--files", "D E"), ()):
            code, incomplete, _, text = dominance(out, {**b, 16: dict(b[16], E=faster)}, {(16, "E")}, ctx, extra)
            check(code == 0 and incomplete == ["16"] and "not measured at RAM 32 GB: T E" in text,
                  f"fit{' --files' if extra else ''}: a rival not measured {why} leaves the card incomplete",
                  (incomplete, text))
    # as fast: choose keeps the first of DRAFTERS (plain D E) of a context and speed, so E not measured after D,
    # measured at the model's own context, is never the card's; D not measured before E could be
    tie = {16: {"plain": 150, "D": 400, "E": 400}, 24: {"plain": 150, "D": 300, "E": 300}}
    for skipped, want, why in (("E", [], "after a measured drafter as fast changes no pick"),
                               ("D", ["16", "24"], "before a measured drafter as fast leaves the card incomplete")):
        for extra in (("--files", "D E"), ()):
            code, incomplete, files, text = dominance(out, tie, {(16, skipped), (24, skipped)}, None, extra)
            check(code == 0 and incomplete == want and (not extra or want or files == {"T": "D"}),
                  f"fit{' --files' if extra else ''}: a rival not measured {why}", (incomplete, files, text))
    # plain decoding not measured, faster than D and E: no candidate where a drafter of T is one (slower than
    # --min-tok-s too), and no no-drafter row where one gets the model's own context: whatever it loads, it changes
    # nothing.  Where none gets that context it could be the no-drafter row; where none is a candidate, the pick.
    fast_plain = {16: {"plain": 500, "D": 400, "E": 350}}
    for ctx, extra, mismatched, want, why in (
            (None, (), "", [], "D at the model's own context"),
            (None, ("--min-tok-s", "1000"), "", [], "D at the model's own context, slower than --min-tok-s"),
            ({(16, "D"): 131072, (16, "E"): 131072}, (), "", ["16"], "no drafter at the model's own context"),
            (None, (), "T D code: DIFFERENT from plain\nT E code: DIFFERENT from plain\n", ["16"],
             "no drafter a candidate")):
        code, incomplete, _, text = dominance(out, fast_plain, {(16, "plain")}, ctx, extra, mismatched)
        check(code == 0 and incomplete == want and ("not measured at RAM 32 GB: T plain" in text) == bool(want),
              f"fit: plain decoding not measured, faster than the drafters, {why}: "
              + ("incomplete" if want else "complete"), (incomplete, text))

with tempfile.TemporaryDirectory() as out:
    # --files D E G, T and U of one KL; the 24 GB card votes U's G (T gets 128K there), no card T's.  On the 32 GB
    # card U's D is not measured (no vote of it: 300 tok/s, under G's 380), so the card votes for no tier, and T's E
    # neither, which MTP (no file drafter), measured at the model's own context and faster there, outruns: whatever
    # E loads, no vote of it, and the card is complete (T's file the timing GPU's fastest, E)
    speeds = {24: {"T": {"plain": 100, "D": 400, "E": 350, "M": 300}, "U": {"plain": 100, "D": 350, "E": 340,
                                                                         "G": 380, "M": 200}},
              32: {"T": {"plain": 100, "D": 300, "E": 450, "M": 500}, "U": {"plain": 100, "D": 300, "E": 250,
                                                                         "G": 250, "M": 100}}}
    for c, tiers in speeds.items():
        for t, by in tiers.items():
            for d, v in by.items():
                for w in WORKLOADS:
                    timed(os.path.join(out, "speed", t, f"{d}.{w}.1.err"), report(float(v)))
                    timed(os.path.join(out, f"speed.{c}G", t, f"{d}.{w}.1.err"), report(float(v)))
                if (c, t, d) in ((32, "T", "E"), (32, "U", "D")):
                    write(os.path.join(out, "fit", f"{c}G.32G", f"{t}.{d}.skipped"), "less free memory\n")
                elif t in "TU":
                    fit_load(out, c, 32, t, d, 131072 if (c, t) == (24, "T") else 262144)
    ended(out, os.path.join(out, "speed.24G"), os.path.join(out, "speed.32G"))
    for t in "TU":
        write(os.path.join(out, "kl", f"{t}.txt"), KL_LINE)
    fit_failed(out, (24, 32), (32,), "TU", ("plain", "D", "E", "G", "M"))
    code, text, _ = run("--fit", out, "--cards", "24 32", "--ram", "32", "--json", os.path.join(out, "cards.json"),
                        "--files", "D E G", "T", "U", "--", "plain", "D", "E", "G", "M")
    doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
    check(code == 0 and doc["incomplete"] == [] and doc["files"] == {"T": "E", "U": "G"},
          "fit --files: a card not voting whose rival not measured a measured drafter of its tier outruns at the "
          "model's own context could change no vote", (doc.get("incomplete"), doc.get("files"), text))

with tempfile.TemporaryDirectory() as out:
    # --files and no speed run: D's load measured and not timed, plain decoding's failed; D could be the card's pick
    # and vote, so the card is incomplete, not one offering nothing (manifest would publish no card)
    fit_load(out, 16, 32, "T", "D", 4096)
    write(os.path.join(out, "fit", "16G.32G", "T.plain.err"), "error: the context does not fit\n")
    write(os.path.join(out, "fit", "16G.32G", "T.plain.fail"), "")
    write(os.path.join(out, "kl", "T.txt"), KL_LINE)

    def untimed(*extra):
        code, text, _ = run("--fit", out, "--cards", "16", "--ram", "32", "--min-ctx", "4096", "--json",
                            os.path.join(out, "cards.json"), *extra, "T", "--", "plain", "D")
        doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
        return code, doc.get("incomplete"), doc.get("files"), text
    for extra in (("--files", "D"), ()):
        code, incomplete, files, text = untimed(*extra)
        check(code == 0 and incomplete == ["16"] and "T D (not timed)" in text,
              f"fit{' --files' if extra else ''}: a drafter not timed (no speed run) leaves the card incomplete",
              (incomplete, files, text))
    # speed stopped (its header not closed) before its first report, in it, or after it: nothing of the tier timed
    for log, when in (("", "before its first report"), ("[prompt 40 (reused 0) | prefill 12.0 ms", "in it"),
                      (report(100.0), "after it")):
        timed(os.path.join(out, "speed", "T", "plain.code.1.err"), log)
        code, incomplete, files, text = untimed("--files", "D")
        check(code == 0 and incomplete == ["16"] and "T D (not timed)" in text,
              f"fit: a speed run stopped {when} times nothing", (incomplete, text))
    code, _, err = run("--manifest", out, "--mib", "16=16303", "--words", "plain=none D=dflash2", "--", "T=T.flyx")
    check(code != 0 and "ranking RAM size of card 16" in err, "--manifest: a card a stopped speed run left refused",
          err)
    # the timing GPU's speed whole, the 16 GB card's stopped before its first report: not timed on that card (not
    # failed there, nor the timing GPU's speeds in its place)
    for d, v in (("plain", 100), ("D", 300)):
        for w in WORKLOADS:
            timed(os.path.join(out, "speed", "T", f"{d}.{w}.1.err"), report(float(v)))
    ended(out)
    timed(os.path.join(out, "speed.16G", "T", "plain.code.1.err"), "")
    code, incomplete, files, text = untimed("--files", "D")
    check(code == 0 and incomplete == ["16"] and "T D (not timed)" in text,
          "fit: a card's speed run stopped before its first report leaves the card incomplete", (incomplete, text))
    # ... or after the first workload, in the next (cache): not every configuration failed on the card
    timed(os.path.join(out, "speed.16G", "T", "plain.code.1.err"), report(90.0))
    timed(os.path.join(out, "speed.16G", "T", "plain.cache.1.err"), "")
    code, incomplete, files, text = untimed("--files", "D")
    check(code == 0 and incomplete == ["16"] and "T D (not timed)" in text,
          "fit: a card's speed run stopped in a tier, a workload of it timed, leaves the card incomplete",
          (incomplete, text))
    code, _, err = run("--manifest", out, "--mib", "16=16303", "--words", "plain=none D=dflash2", "--", "T=T.flyx")
    check(code != 0 and "ranking RAM size of card 16" in err,
          "--manifest: a card whose speed run stopped in a tier refused, not published with no tier", err)
    shutil.rmtree(os.path.join(out, "speed.16G", "T"))
    os.makedirs(os.path.join(out, "speed.16G", "T"))
    ended(os.path.join(out, "speed.16G"))
    code, incomplete, files, text = untimed("--files", "D")
    check(code == 0 and incomplete == [] and files == {"T": "D"} and "| 16 | quality | T | D |" in text,
          "fit: with both speed runs whole (the card's ran nothing of T), the card complete", (incomplete, text))
    # the timing GPU's speed stopped in D's second rep (REPS=2), before D was compared with plain decoding (no
    # mismatches.txt yet): its first rep's timings are no candidate's, and --order lists nothing
    write(os.path.join(out, "speed-header.txt"), "# 2026-11-29T10:00Z, flyx abc1234, config m.sh\n")
    for d in ("plain", "D"):
        for w in WORKLOADS:
            timed(os.path.join(out, "speed", "T", f"{d}.{w}.2.err"), report(100.0 if d == "plain" else 300.0))
    os.remove(os.path.join(out, "speed", "T", "D.reason.2.err"))
    code, incomplete, files, text = untimed("--files", "D")
    code_order, order_out, err = run("--order", out, "T", "--files", "D", "--", "plain", "D")
    check(code == 0 and incomplete == ["16"] and "T D (not timed)" in text and code_order != 0
          and order_out == "" and "speed did not finish" in err,
          "fit, --order: a speed run stopped between reps, its drafter not compared yet, times nothing",
          (incomplete, text, code_order, order_out, err))

with tempfile.TemporaryDirectory() as out:
    # The 16 GB card's speed ran to its end: every run of T (KL 0.01) failed there (out of memory after fit's short
    # load), U's (KL 0.05) all decoded.  T failed on the card, which is no stopped run: the card offers U.
    for t, kl in (("T", "0.0100"), ("U", "0.0500")):
        write(os.path.join(out, "kl", f"{t}.txt"), KL_LINE.replace("0.0100", kl))
        for d, v in (("plain", 100), ("D", 300)):
            fit_load(out, 16, 32, t, d, 262144)
            for w in WORKLOADS:
                timed(os.path.join(out, "speed", t, f"{d}.{w}.1.err"), report(float(v)))
                timed(os.path.join(out, "speed.16G", t, f"{d}.{w}.1.err"),
                      "error: out of memory\n" if t == "T" else report(float(v) - 10))
    ended(out, os.path.join(out, "speed.16G"))
    packed(out, "U.flyx", ["dflash2"], ["D"])
    code, text, _ = run("--fit", out, "--cards", "16", "--ram", "32", "--json", os.path.join(out, "cards.json"),
                        "T", "U", "--", "plain", "D")
    doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
    code_m, manifest_out, err = run("--manifest", out, "--mib", "16=16303", "--words", "plain=none D=dflash2", "--",
                                    "T=T.flyx", "U=U.flyx")
    check(code == 0 and doc["incomplete"] == [] and "| 16 | both | U | D |" in text
          and "| 16 | T | D (failed on the card) |" in text and code_m == 0
          and [c["quality"]["file"] for c in json.loads(manifest_out)["cards"]] == ["U.flyx"],
          "fit, --manifest: a tier every run of which failed in a card's finished speed run fails there, a tier that "
          "ran there published", (doc.get("incomplete"), text, err))
    # ... and on the timing GPU alike: T failed there (its finished run timed none of it), not a tier speed did not run
    for d in ("plain", "D"):
        for w in WORKLOADS:
            timed(os.path.join(out, "speed", "T", f"{d}.{w}.1.err"), "error: out of memory\n")
    shutil.rmtree(os.path.join(out, "speed.16G"))
    code, text, _ = run("--fit", out, "--cards", "16", "--ram", "32", "--json", os.path.join(out, "cards.json"),
                        "T", "U", "--", "plain", "D")
    doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
    check(code == 0 and doc["incomplete"] == [] and "| 16 | both | U | D |" in text,
          "fit: a tier every run of which failed in the timing GPU's finished speed run is no tier not timed",
          (doc.get("incomplete"), text))

with tempfile.TemporaryDirectory() as out:
    # fit stopped (or failed) after its header, before the first card's directory: every card of --cards unranked,
    # none offering nothing (manifest would publish no card)
    for d, v in (("plain", 100), ("D", 300)):
        for w in WORKLOADS:
            timed(os.path.join(out, "speed", "T", f"{d}.{w}.1.err"), report(float(v)))
    ended(out)
    write(os.path.join(out, "kl", "T.txt"), KL_LINE)
    write(os.path.join(out, "fit", "header.txt"), "# 2026-11-29T10:00Z, flyx abc1234, config m.sh\n")
    code, text, _ = run("--fit", out, "--cards", "16 32", "--ram", "16 32", "--rank-ram", "32", "--json",
                        os.path.join(out, "cards.json"), "T", "--", "plain", "D")
    doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
    code_m, _, err = run("--manifest", out, "--mib", "16=16303 32=32607", "--words", "plain=none D=dflash2", "--",
                         "T=T.flyx")
    check(code == 0 and doc["incomplete"] == ["16", "32"] and doc["measured"] == []
          and "| 16 | - | - | - | - | - | - | not measured: fit has no record of the card | - |" in text
          and code_m != 0 and "ranking RAM size of card 16, 32" in err,
          "fit, --manifest: a card fit made no directory of (stopped before it) incomplete, refused",
          (doc.get("incomplete"), text, err))
    # the cards are --cards' alone (run_tiers.sh's, <V>h with HEADLESS=1): a headless card fit stopped before is
    # incomplete as a desktop one is; one fit loaded and --cards does not name is no card of the table
    for d in ("plain", "D"):
        fit_load(out, 16, 32, "T", d, 262144)
        fit_load(out, "32h", 32, "T", d, 262144)
    for cards, want in (("16 16h 32 32h", (["16h", "32"], ["16", "32h"])), ("16", ([], ["16"]))):
        code, text, _ = run("--fit", out, "--cards", cards, "--ram", "32", "--json", os.path.join(out, "cards.json"),
                            "T", "--", "plain", "D")
        doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
        check(code == 0 and (doc["incomplete"], doc["measured"]) == want and list(doc["cards"]) == want[1],
              f"fit: --cards {cards}: its cards alone, each once, a headless one fit has no record of incomplete",
              (doc.get("incomplete"), doc.get("measured"), text))

with tempfile.TemporaryDirectory() as out:
    # a tier whose file was missing: speed ran none of it (its directory empty), fit skipped every load: the card is
    # incomplete, not one where nothing loads (manifest would publish no card)
    os.makedirs(os.path.join(out, "speed", "M"))
    ended(out)
    for d in ("plain", "mtp"):
        write(os.path.join(out, "fit", "16G.32G", f"M.{d}.skipped"), "the tier's file missing\n")
    code, text, _ = run("--fit", out, "--cards", "16", "--ram", "32", "--json", os.path.join(out, "cards.json"),
                        "M", "--", "plain", "mtp")
    doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
    check(code == 0 and doc["incomplete"] == ["16"] and "not measured at RAM 32 GB: M plain, M mtp" in text,
          "fit: a tier speed ran nothing of and fit did not measure leaves the card incomplete", (doc, text))
    code, _, err = run("--manifest", out, "--mib", "16=16303", "--words", "plain=none mtp=mtp", "--", "M=M.flyx")
    check(code != 0 and "ranking RAM size of card 16" in err, "--manifest: such a card refused, not published empty",
          err)
    # ... with the 16 GB card's speed run of it as empty (its file missing there too): no timing either
    os.makedirs(os.path.join(out, "speed.16G", "M"))
    ended(os.path.join(out, "speed.16G"))
    code, text, _ = run("--fit", out, "--cards", "16", "--ram", "32", "--json", os.path.join(out, "cards.json"),
                        "M", "--", "plain", "mtp")
    doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
    check(code == 0 and doc["incomplete"] == ["16"] and "not measured at RAM 32 GB: M plain, M mtp" in text,
          "fit: a tier a card's speed directory holds nothing of, nor the timing GPU's, leaves the card incomplete",
          (doc, text))
    # fit measured every load, but no speed run timed the tier: incomplete, not a card where nothing is offered
    shutil.rmtree(os.path.join(out, "speed"))
    shutil.rmtree(os.path.join(out, "speed.16G"))
    for d in ("plain", "mtp"):
        os.remove(os.path.join(out, "fit", "16G.32G", f"M.{d}.skipped"))
        fit_load(out, 16, 32, "M", d, 262144)
    code, text, _ = run("--fit", out, "--cards", "16", "--ram", "32", "--json", os.path.join(out, "cards.json"),
                        "M", "--", "plain", "mtp")
    doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
    check(code == 0 and doc["incomplete"] == ["16"] and "M plain (not timed), M mtp (not timed) (not timed: no speed "
          "run finished the tier)" in text,
          "fit: a tier fit measured and no speed run timed leaves the card incomplete", (doc, text))
    code, _, err = run("--manifest", out, "--mib", "16=16303", "--words", "plain=none mtp=mtp", "--", "M=M.flyx")
    check(code != 0 and "ranking RAM size of card 16" in err, "--manifest: such a card refused too", err)
    # a card's speed directory of a tier holding nothing (speed ran none of it there) is no failure there: the timing
    # GPU's speeds (*) stand in, as for a tier the card did not time
    for d, v in (("plain", 100), ("mtp", 300)):
        for w in WORKLOADS:
            timed(os.path.join(out, "speed", "M", f"{d}.{w}.1.err"), report(float(v)))
    os.makedirs(os.path.join(out, "speed.16G", "M"))
    timed(os.path.join(out, "speed.16G", "N", "plain.code.1.err"), report(90.0))  # the card timed another tier
    ended(os.path.join(out, "speed.16G"))
    code, text, _ = run("--fit", out, "--cards", "16", "--ram", "32", "--json", os.path.join(out, "cards.json"),
                        "M", "--", "plain", "mtp")
    doc = json.load(open(os.path.join(out, "cards.json"))) if code == 0 else {}
    check(code == 0 and doc["incomplete"] == [] and [(p["drafter"], p["tok_s"], p["tok_s_card"])
                                                     for p in doc["cards"].get("16", [])] == [("mtp", 300.0, False)],
          "fit: a card's empty speed directory of a tier no failure there, the timing GPU's speed standing in",
          (doc, text))

with tempfile.TemporaryDirectory() as out:
    # --order: of the named, matched, timed drafters, the fastest, then each slower one only on less VRAM
    for d, v, vram in (("plain", 100, 900), ("df", 400, 4000), ("dspine", 390, 4100), ("mtp", 300, 3000),
                       ("eagle", 350, 3500), ("bad", 500, 100), ("auto", 450, 1000), ("lean", 200, 2000)):
        for w in WORKLOADS:
            timed(os.path.join(out, "speed", "T", f"{d}.{w}.1.err"), report(float(v)))
        write(os.path.join(out, "speed", "T", f"{d}.vram"), f"{vram}\n")
    write(os.path.join(out, "mismatches.txt"), "T bad code: DIFFERENT from plain\n")
    ended(out)
    write(os.path.join(out, "speed.log"), "a file named like a card's directory\n")
    code, text, _ = run("--order", out, "T", "--choosers", "auto", "--", "plain", "df", "dspine", "mtp", "eagle",
                        "bad", "auto", "lean")
    check(text.split() == ["df", "eagle", "mtp", "lean"], "--order: fastest first, a slower one only on less VRAM; "
          "not plain decoding, a mismatched drafter or a chooser", text)
    # every drafter a card's pick of the tier drafts with (cards.json), kept though slower and larger
    def pick_of(d, pick="quality", tier="T"):
        return {"pick": pick, "tier": tier, "drafter": d, "ctx": {}}
    write(os.path.join(out, "cards.json"), json.dumps({"cards": {"16": [pick_of("dspine"), pick_of("plain", "both"),
                                                                     pick_of("bad", "candidate"),
                                                                     pick_of("df", "quality", "U")]},
                                                       "files": {}}))
    code, text, _ = run("--order", out, "T", "--choosers", "auto", "--", "plain", "df", "dspine", "mtp", "eagle",
                        "bad", "auto", "lean")
    check(text.split() == ["df", "dspine", "eagle", "mtp", "lean"],
          "--order: a card's pick kept though slower and larger than one before it (not a candidate, plain decoding "
          "or another tier's)", text)
    write(os.path.join(out, "cards.json"), json.dumps({"cards": {"16": [pick_of("bad")]}, "files": {}}))
    code, _, err = run("--order", out, "T", "--", "plain", "df", "bad")
    check(code != 0 and "a card's pick drafts with bad" in err, "--order: a card's pick not timed here refused", err)
    write(os.path.join(out, "cards.json"), json.dumps({"cards": {"16": [pick_of("df")]}, "files": {"T": "dspine"}}))
    code, _, err = run("--order", out, "T", "--files", "df dspine", "--", "plain", "df", "dspine")
    check(code != 0 and "drafts with df, not the tier's file drafter dspine" in err,
          "--order --files: a card's pick of another block drafter than the file's refused", err)
    os.remove(os.path.join(out, "cards.json"))
    # --files: a packed file holds one of them, the tier's in cards.json (--fit's choice), else the fastest
    order_args = ("--order", out, "T", "--choosers", "auto", "--files", "df dspine eagle", "--", "plain", "df",
                  "dspine", "mtp", "eagle", "bad", "auto", "lean")
    code, text, _ = run(*order_args)
    check(text.split() == ["df", "mtp", "lean"], "--order --files: the fastest of them alone, no cards.json", text)
    write(os.path.join(out, "cards.json"), json.dumps({"cards": {}, "files": {"T": "dspine"}}))
    code, text, _ = run(*order_args)
    check(text.split() == ["dspine", "mtp", "lean"], "--order --files: the one cards.json names for the tier", text)
    pruned_args = ("--order", out, "T", "--choosers", "auto", "--files", "dspine lean", "--", "plain", "df", "dspine",
                   "mtp", "eagle", "bad", "auto", "lean")
    code, text, _ = run(*pruned_args)
    check(text.split() == ["df", "dspine", "eagle", "mtp"],
          "--order --files: the cards' choice kept though slower and larger than one before it", text)
    write(os.path.join(out, "cards.json"), json.dumps({"cards": {}, "files": {"T": "bad"}}))
    code, _, err = run(*order_args[:6], "df dspine bad", *order_args[7:])
    check(code != 0 and "cards.json gives the file bad" in err,
          "--order --files: a choice not timed here (its text differed) refused, not another packed", err)
    for files, why in (({}, "no \"files\" entry for T"), ({"T": "mtp"}, "mtp is no block drafter")):
        write(os.path.join(out, "cards.json"), json.dumps({"cards": {}, "files": files}))
        code, _, err = run(*order_args)
        check(code != 0 and why in err, f"--order --files: cards.json's files {files} refused, not taken as null", err)
    write(os.path.join(out, "cards.json"), json.dumps({"cards": {}, "files": {"T": None}}))
    code, text, _ = run(*order_args)
    check(code == 0 and text.split() == ["mtp", "lean"], "--order --files: null in cards.json packs no block drafter",
          text)
    os.remove(os.path.join(out, "cards.json"))
    os.makedirs(os.path.join(out, "cards.json"))
    code, _, err = run(*order_args)
    check(code != 0 and "cards.json" in err, "--order --files: a cards.json there and unread refused", err)
    os.rmdir(os.path.join(out, "cards.json"))

    # --verify: the card table's pick on the card (cards.json) against the packed file loaded on the real card
    head = {"incomplete": [], "measured": ["16"], "rank_ram": "32", "min_ctx": 32768, "min_tok_s": 100.0,
            "max_kl": None}
    policy = "min_ctx=32768 min_tok_s=100 max_kl="
    write(os.path.join(out, "cards.json"), json.dumps(dict(head, cards={"16": [
        {"pick": "quality", "tier": "T", "drafter": "mtp", "ctx": {"32": 262144}},
        {"pick": "long context", "tier": "U", "drafter": "df", "ctx": {"32": 262144}},
        {"pick": "candidate", "tier": "V", "drafter": "df", "ctx": {"32": 262144}},
        {"pick": "both", "tier": "P", "drafter": "plain", "ctx": {"32": 131072}},
        {"pick": "no drafter", "tier": "Q", "drafter": "plain", "ctx": {"32": 262144}},
        {"pick": "both", "tier": "X", "drafter": "df", "ctx": {"32": 262144}}]})))
    words = "df=dflash2 mtp=mtp plain=none"
    for t in "TU":
        packed(out, f"{t}.flyx", ["dflash2", "mtp"], ["df", "mtp"])
    # a file recording no drafter (other settings alone): plain decoding's pick, packed all the same
    packed(out, "P.flyx", header={"recommended": {"temperature": 0.6}})
    vdir = os.path.join(out, "verify")
    took = "flyx: the model file's recommended settings: drafter dflash2 (then mtp for a longer context)\n"
    drafted = "[prompt 4 (reused 0) | prefill 9.0 ms | 16 tokens in 80.0 ms = 200.0 tok/s | 6 rounds, 2.67 tokens/" \
              "round, 1.67 drafts/round | finish 1]\n"
    plain_run = drafted.replace("6 rounds, 2.67 tokens/round, 1.67", "15 rounds, 1.00 tokens/round, 0.0")  # 1 a round
    # 22 drafts over 511 rounds, none accepted: 0.0 drafts/round, as flyx run prints it (%.1f)
    sparse = "[prompt 40 (reused 0) | prefill 9.0 ms | 512 tokens in 3000.0 ms = 170.7 tok/s | 511 rounds, 1.00 " \
             "tokens/round, 0.0 drafts/round | finish 1]\n"
    switched = "flyx:   - Drafter mtp for the longest context (262144 tokens; dflash2 91136)\n"
    own_ctx = "flyx: --ctx max: context 262144 tokens, the model's own\n"
    start = "run_tiers.sh: flyx run, verify T\n"  # the line run_tiers.sh writes a flyx run's log with

    def loaded(t, text, rows):  # its log as run_tiers.sh verify writes it: its line, then flyx run's; its --rounds
        write(os.path.join(vdir, f"{t}.err"), start + text)
        write(os.path.join(vdir, f"{t}.ok"), "")
        rounds(os.path.join(vdir, f"{t}.err"), *rows)
    loaded("T", took + own_ctx + switched + drafted, MTP)
    loaded("U", took + "flyx: --ctx max: context 196608 tokens, the longest the GPU and host memory hold (the model's "
           "own: 262144)\n" + drafted, DF)
    loaded("P", "flyx: --ctx max: context 131072 tokens, the longest the GPU and host memory hold (the model's own: "
           "262144)\n" + plain_run, NONE)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy,
                        "T=T.flyx", "U=U.flyx", "V=V.flyx", "P=P.flyx", "Q=Q.flyx", "X=X.flyx")
    check(code != 0 and "| T | df mtp | mtp | 256K | mtp | 256K | yes |" in text
          and "| U | df mtp | df | 256K | df | 192K | **no** |" in text
          and "| V | - | - | - | - | - | not offered on this card |" in text
          and "| Q | - | - | - | - | - | not offered on this card |" in text
          and "| P | none | none | 128K | none | 128K | yes |" in text
          and "| X | - | df | - | - | - | **not packed** (pack/X.flyx) |" in text,
          "--verify: the table's drafter and context, the same or not; plain decoding's pick (none) loading without "
          "drafting; tiers not offered (a candidate, a no-drafter row) not checked; a pick not packed", text)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy,
                        "T=T.flyx", "P=P.flyx", "V=V.flyx")
    check(code == 0, "--verify: exits 0 when every pick loads as the table says", text)
    os.remove(os.path.join(vdir, "T.rounds"))
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "T=T.flyx")
    check(code != 0 and "| T | df mtp | mtp | 256K | no rounds file | 256K | **no** |" in text,
          "--verify: a load without its --rounds file refused", text)
    loaded("T", took + own_ctx + drafted, DF)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "T=T.flyx")
    check(code != 0 and "| T | df mtp | mtp | 256K | df | 256K | **no** |" in text,
          "--verify: the file kept a drafter other than the table's pick (its own order, not the card's speeds)", text)
    loaded("T", own_ctx + drafted, DF)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "T=T.flyx")
    check(code != 0 and "| not the file's drafters | 256K | **no** |" in text,
          "--verify: a load that did not take the file's drafters", text)
    loaded("T", took + own_ctx + switched + plain_run, NONE)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "T=T.flyx")
    check(code != 0 and "| did not draft | 256K | **no** |" in text, "--verify: a load that did not draft", text)
    loaded("P", "flyx: --ctx max: context 131072 tokens, the longest the GPU and host memory hold (the model's own: "
           "262144)\n" + drafted, MTP)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "P=P.flyx")
    check(code != 0 and "| P | none | none | 128K | drafted | 128K | **no** |" in text,
          "--verify: plain decoding's pick that drafted", text)
    # two configurations of one --drafter word (another DFlash2 file): the file's, not the table's
    packed(out, "T.flyx", ["dflash2", "mtp"], ["df", "mtp"])
    write(os.path.join(out, "cards.json"), json.dumps(dict(head, cards={"16": [
        {"pick": "both", "tier": "T", "drafter": "df2", "ctx": {"32": 262144}}]})))
    loaded("T", took + own_ctx + drafted, DF)
    code, text, _ = run("--verify", out, "16", "32", "--words", words + " df2=dflash2", "--policy", policy, "T=T.flyx")
    check(code != 0 and "| T | df mtp | df2 | 256K | df | 256K | **no** |" in text,
          "--verify: the configuration compared, not its --drafter word", text)
    packed(out, "W.flyx", [], [])
    write(os.path.join(out, "cards.json"), json.dumps(dict(head, cards={"16": [
        {"pick": "both", "tier": "W", "drafter": "df", "ctx": {"32": 131072}}]})))
    loaded("W", "flyx: --ctx max: context 131072 tokens, the longest the GPU and host memory hold (the model's own: "
           "262144)\n" + plain_run, NONE)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "W=W.flyx")
    check(code != 0 and "| W | none | df | 128K | none | 128K | **no** |" in text,
          "--verify: a file recording no drafter where the table offers one", text)
    # the decode report: none (a run cut short) is no evidence; drafts that were prompt lookup's are not the drafter's
    loaded("W", "flyx: --ctx max: context 131072 tokens, the longest the GPU and host memory hold (the model's own: "
           "262144)\n", NONE)
    write(os.path.join(out, "cards.json"), json.dumps(dict(head, cards={"16": [
        {"pick": "both", "tier": "W", "drafter": "plain", "ctx": {"32": 131072}},
        {"pick": "both", "tier": "T", "drafter": "mtp", "ctx": {"32": 262144}}]})))
    loaded("T", took + own_ctx + switched + drafted.replace("drafts/round", "drafts/round | lookup 5"),
           MTP[:1] + (("lookup", 1),) * 5)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "W=W.flyx", "T=T.flyx")
    check(code != 0 and "| W | none | none | 128K | no decode report | 128K | **no** |" in text
          and "| prompt lookup drafted | 256K | **no** |" in text,
          "--verify: a load with no decode report, and one whose drafts were prompt lookup's, refused", text)
    # plain decoding's pick: no drafter taken (as --no-spec loads), prompt lookup's rounds none; the report the log's
    # last decode's, not one a later load followed
    w_ctx = ("flyx: --ctx max: context 131072 tokens, the longest the GPU and host memory hold (the model's own: "
             "262144)\n")
    for log, rows, got, why in ((took + w_ctx + plain_run, NONE, "took dflash2", "taking a drafter (no --no-spec)"),
                                (w_ctx + plain_run.replace("drafts/round", "drafts/round | lookup 1"),
                                 NONE[1:] + (("lookup", 2),), "drafted", "with prompt lookup rounds"),
                                # sparse drafting, its drafts/round printed 0.0: its --rounds file shows it
                                (w_ctx + sparse, (("0", 0),) * 510 + (("mtp 1", 1),), "drafted", "proposing a draft"),
                                (w_ctx + plain_run + w_ctx, NONE, "no decode report",
                                 "whose report a later load followed"),
                                (w_ctx + plain_run + "\n[prompt 4 (reused 0) | prefill 9.0 ms", NONE,
                                 "no decode report", "whose report a later run's cut short followed")):
        loaded("W", log, rows)
        code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "W=W.flyx")
        check(code != 0 and f"| W | none | none | 128K | {got} | 128K | **no** |" in text,
              f"--verify: plain decoding's pick {why} refused", text)
    loaded("T", took + own_ctx + switched + drafted.replace("drafts/round", "drafts/round | dflash2 6, mtp 0"), DF)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "T=T.flyx")
    check(code != 0 and "| T | df mtp | mtp | 256K | did not draft | 256K | **no** |" in text,
          "--verify: the --rounds file gives no drafts of the drafter kept", text)
    # drafting sparse enough that drafts/round prints 0.0 (one drafter: no rounds by drafter), none accepted: its
    # --rounds file gives the drafter kept 21 drafts
    loaded("T", took + own_ctx + switched + sparse, (("0", 0),) * 490 + (("mtp 1", 1),) * 21)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "T=T.flyx")
    check(code == 0 and "| T | df mtp | mtp | 256K | mtp | 256K | yes |" in text,
          "--verify: sparse drafting (0.0 drafts/round, none accepted) of the drafter kept, by its --rounds file",
          text)
    # the --rounds file as the report's run gives it: as many rounds after the prefill (a file cut short, or empty, is
    # none), drafts of the drafter kept alone (no other drafter's, none in a round of no drafter, no round of prompt
    # lookup's: loaded with --no-lookup); plain decoding's report giving no drafts and no drafter's rounds
    w_drafted = plain_run.replace("0.0 drafts/round", "0.2 drafts/round | mtp 6, dflash2 2")
    for t, log, rows, got, why in (
            ("W", w_ctx + w_drafted, None, "no rounds file", "plain decoding's pick with an empty --rounds file"),
            ("W", w_ctx + w_drafted, NONE, "drafted", "plain decoding's pick whose report gives drafts"),
            ("W", w_ctx + plain_run.replace("0.0 drafts/round", "0.0 drafts/round | mtp 1"), NONE, "drafted",
             "plain decoding's pick whose report gives a drafter's rounds"),
            ("T", took + own_ctx + switched + drafted, MTP[:2], "rounds not the run's",
             "a --rounds file cut short (2 of the report's 6 rounds)"),
            ("T", took + own_ctx + switched + drafted, MTP[:1] + (("dflash2 7", 7),) + MTP[2:],
             "another drafter drafted", "another drafter's drafts beside the drafter kept"),
            ("T", took + own_ctx + switched + drafted, MTP[:1] + (("0", 2),) + MTP[2:], "another drafter drafted",
             "drafts in a round of no drafter"),
            ("T", took + own_ctx + switched + drafted, MTP[:1] + (("lookup", 0),) + MTP[2:],
             "prompt lookup drafted", "a round of prompt lookup's (loaded with --no-lookup)")):
        loaded(t, log, rows or ())
        if rows is None:
            write(os.path.join(vdir, f"{t}.rounds"), "")
        code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, f"{t}={t}.flyx")
        check(code != 0 and f" | {got} | " in text and "**no**" in text, f"--verify: {why} refused", text)
    # a run's log from run_tiers.sh's line on: a later run's recommendation stopped there, or an earlier run's
    # recommendation before the last run's line, is not the last run's
    for log, got, why in ((took + own_ctx + switched + drafted + start + took, "no decode report",
                           "a later run stopped after taking the file's drafter"),
                          (took + start + own_ctx + switched + drafted, "not the file's drafters",
                           "an earlier run's recommendation, the last run taking none")):
        loaded("T", log, MTP)
        code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "T=T.flyx")
        check(code != 0 and f"| T | df mtp | mtp | 256K | {got} | 256K | **no** |" in text, f"--verify: {why} refused",
              text)
    write(os.path.join(vdir, "T.err"), took + own_ctx + switched + drafted)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "T=T.flyx")
    check(code != 0 and "| T | df mtp | mtp | 256K | no decode report | 256K | **no** |" in text,
          "--verify: a log without run_tiers.sh's line (no run's start known) refused", text)
    # --drafted (run_tiers.sh pack): the packed file's load took its first drafter and drafted with it (its --rounds
    # file beside its log)
    log = os.path.join(out, "packed.err")
    sparse_df = (("0", 0),) * 490 + (("dflash2 1", 1),) * 21
    for text, rows, want, why in (
            (took + own_ctx + drafted, DF, 0, "a complete report of drafted rounds"),
            # sparse drafting, none accepted: drafts/round printed 0.0, the one drafter's rounds not given, as many
            # tokens as rounds; its --rounds file gives the drafter's 21 drafts
            (took + own_ctx + sparse, sparse_df, 0, "sparse drafting (0.0 drafts/round, none accepted), by --rounds,"),
            (took + own_ctx + sparse, (("0", 0),) * 511, 1, "no drafts in its --rounds file"),
            (took + own_ctx + sparse, (("0", 0),) * 490 + (("mtp 1", 1),) * 21, 1, "the drafts another drafter's"),
            (took + own_ctx + drafted, None, 1, "no --rounds file"),
            # its --rounds file the report's run (as many rounds), drafts of the drafter's alone
            (took + own_ctx + drafted, DF[:2], 1, "a --rounds file cut short"),
            (took + own_ctx + drafted, DF[:2] + (("mtp 3", 3),) + DF[3:], 1, "another drafter's drafts beside its"),
            (took + own_ctx + drafted, DF[:2] + (("lookup", 0),) + DF[3:], 1, "a lookup round in its --rounds file"),
            (took + own_ctx + drafted, (("dflash2 7", "7"),), 1, "a --rounds line that is no round's"),
            (took + own_ctx + drafted.replace("drafts/round", "drafts/round | lookup 6"), DF, 1,
             "every round prompt lookup's"),
            (took + own_ctx + drafted.replace(" | finish 1]", ""), DF, 1, "a report not complete"),
            (took + own_ctx + switched + drafted, DF, 1, "another drafter for the longest context"),
            (own_ctx + drafted, DF, 1, "no drafter taken from the file"),
            # a round of prompt lookup's (pack loads with --no-lookup), or the drafter dropped
            (took + own_ctx + drafted.replace("drafts/round", "drafts/round | lookup 5"), DF, 1,
             "a round of prompt lookup's"),
            (took + own_ctx + "flyx:   - Speculative drafter (dflash2) skipped due to tight VRAM; running with prompt "
             "lookup\n" + drafted, DF, 1, "the drafter dropped"),
            # the last run's log alone: its report, the drafter it took and the one it kept
            (took + own_ctx + drafted + "\n[prompt 4 (reused 0) | prefill 9.0 ms", DF, 1,
             "a later run's report cut short"),
            (took + own_ctx + drafted + own_ctx + drafted, DF, 1, "a later run that took no drafter"),
            (took + own_ctx + switched + drafted + took + own_ctx + drafted, DF, 0,
             "the last run's drafter, not an earlier run's switch,"),
            # a run's log from run_tiers.sh's line on (flyx prints no line every run starts with): a later run stopped
            # once it took the file's drafter, or after a recommendation line (a later load's) though no run_tiers.sh
            # line came first; an earlier run's recommendation, the last run taking none (a --drafter named)
            (took + own_ctx + drafted + start + took, DF, 1, "a later run stopped after its recommendation"),
            (took + own_ctx + drafted + took, DF, 1, "a recommendation line after the report"),
            (took + start + own_ctx + drafted, DF, 1, "an earlier run's recommendation")):
        write(log, start + text)
        with contextlib.suppress(FileNotFoundError):
            os.remove(os.path.join(out, "packed.rounds"))
        if rows is not None:
            rounds(log, *rows)
        code = run("--drafted", log, "dflash2")[0]
        check(code == want, f"--drafted: {why} {'taken' if want == 0 else 'refused'}", text)
    write(log, took + own_ctx + drafted)
    rounds(log, *DF)
    check(run("--drafted", log, "dflash2")[0] == 1, "--drafted: a log without run_tiers.sh's line refused", log)
    # --verify on the last run's log alone: an earlier run's took and switch lines are not its
    loaded("T", took + own_ctx + switched + drafted + own_ctx + drafted, MTP)
    code, text, _ = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "T=T.flyx")
    check(code != 0 and "| T | df mtp | mtp | 256K | not the file's drafters | 256K | **no** |" in text,
          "--verify: a later run that took no drafter, an earlier run's switch to the pick's aside", text)
    # a header recording MTP as df's configuration: the load drafting with MTP is no df (dflash2) pick's
    packed(out, "T.flyx", ["mtp", "dflash2"], ["df", "mtp"])
    write(os.path.join(out, "cards.json"), json.dumps(dict(head, cards={"16": [
        {"pick": "both", "tier": "T", "drafter": "df", "ctx": {"32": 262144}}]})))
    loaded("T", took.replace("dflash2 (then mtp", "mtp (then dflash2") + own_ctx + drafted, MTP)
    code, text, err = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "T=T.flyx")
    check(code != 0 and "records df as --drafter mtp, the config gives --drafter dflash2" in err,
          "--verify: a packed file's header recording a configuration under another --drafter word refused",
          (text, err))
    packed(out, "T.flyx", ["dflash2", "mtp"], ["df", "mtp"])
    write(os.path.join(out, "cards.json"), json.dumps(dict(head, cards={"16": [
        {"pick": "both", "tier": "W", "drafter": "plain", "ctx": {"32": 131072}},
        {"pick": "both", "tier": "T", "drafter": "mtp", "ctx": {"32": 262144}}]})))
    flags = {t: run("--pick-flags", out, "16", "32", "--words", words, "--policy", policy, t)[1].strip()
             for t in ("W", "T", "V")}
    check(flags == {"W": "--no-spec", "T": "--no-lookup", "V": ""},
          "--pick-flags: plain decoding's pick loaded with --no-spec (as flyx loads none), a drafted one with "
          "--no-lookup, a tier not offered with nothing", flags)
    code, _, err = run("--verify", out, "16", "32", "--words", words, "--policy", "min_ctx=32768 min_tok_s=120 max_kl=",
                       "T=T.flyx")
    check(code != 0 and "ranked with min_tok_s 100.0, the config gives 120" in err,
          "--verify: a card table ranked under another policy refused (run table again)", err)
    code, _, err = run("--verify", out, "24", "32", "--words", words, "--policy", policy, "T=T.flyx")
    check(code != 0 and "card 24: fit measured no load of it" in err, "--verify: a card fit did not measure refused",
          err)
    write(os.path.join(out, "cards.json"), json.dumps(dict(head, incomplete=["16"], cards={})))
    code, _, err = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "W=W.flyx")
    check(code != 0 and "offers nothing there" in err, "--verify: a card the table could not rank refused", err)
    code, _, err = run("--verify", out, "16", "32", "W=W.flyx")
    check(code != 0 and "usage" in err, "--verify: --words required", err)
    os.remove(os.path.join(out, "cards.json"))
    code, _, err = run("--verify", out, "16", "32", "--words", words, "--policy", policy, "W=W.flyx")
    check(code != 0 and "cards.json: none" in err, "--verify: no card table refused", err)

    # --cards: several models' picks in one table, the first model's where it offers one
    big = {"model": "Big", "rams": ["16", "32"], "own": 262144, "min_ctx": 32768, "measured": [8, 12, 16],
           "gpus": {"12": "RTX 5070"}, "timing_gpu": "RTX 5090", "incomplete": [],
           "cards": {"12": [{"pick": "quality", "tier": "IQ2", "drafter": "df", "tok_s": 99.0, "tok_s_card": False,
                             "kl": 0.1, "ctx": {"16": 40000, "32": 65536}}],
                     "16": [{"pick": "both", "tier": "IQ3", "drafter": "mtp", "tok_s": 180.0, "tok_s_card": True,
                             "kl": 0.06, "ctx": {"16": 200000, "32": 262144}},
                            {"pick": "no drafter", "tier": "IQ4", "drafter": "plain", "tok_s": 60.0,
                             "tok_s_card": True, "kl": 0.01, "ctx": {"16": 200000, "32": 262144}}]}}
    small = {"model": "Small", "rams": ["16", "32"], "own": 262144, "min_ctx": 32768, "measured": [8, 12, 16],
             "gpus": {"8": "RTX 5060 Ti"}, "timing_gpu": None, "incomplete": [],
             "cards": {"8": [{"pick": "both", "tier": "Q4", "drafter": "df", "tok_s": 150.0, "tok_s_card": True,
                              "kl": 0.02, "ctx": {"16": 262144, "32": 262144}}],
                       "12": [{"pick": "both", "tier": "Q8", "drafter": "df", "tok_s": 140.0, "tok_s_card": True,
                               "kl": 0.001, "ctx": {"16": 262144, "32": 262144}}]}}
    for name, m in (("big.json", big), ("small.json", small)):
        write(os.path.join(out, name), json.dumps(m))
    code, text, _ = run("--cards", os.path.join(out, "big.json"), os.path.join(out, "small.json"))
    check(code == 0 and "| 8 | both | Small | Q4 | df | 256K | 256K | 150.0 | 0.02 | - |" in text
          and "| 12 | quality | Big | IQ2 | df | 39K | 64K | 99.0* | 0.1 | - |" in text
          and "| 12 | long context | Small | Q8 | df |" in text and "| 16 | both | Big | IQ3 | mtp |" in text
          and "Timed on: 8 GB: RTX 5060 Ti; 12 GB: RTX 5070; * RTX 5090." in text,
          "--cards: the first model's tier, the next model's where the first offers none", text)
    check(code == 0 and [line for line in text.splitlines() if "no drafter" in line]
          == ["| 16 | no drafter | Big | IQ4 | plain | 195K | 256K | 60.0 | 0.01 | - |"],
          "--cards: a no-drafter row a model's own only, never a tier both picks (a drafted one)", text)
    # one ppl basis: ranked across models by ppl (Small's Q8 beats Big's IQ2 on 12 GB)
    # Big's 16 GB candidate IQ3b: of lower ppl than its pick IQ3 (by noise), of higher KL: not the pick
    big["cards"]["16"].append({"pick": "candidate", "tier": "IQ3b", "drafter": "mtp", "tok_s": 190.0,
                               "tok_s_card": True, "kl": 0.08, "ctx": {"16": 262144, "32": 262144}})
    for m, ppl in ((big, {"IQ2": 4.4, "IQ3": 4.2, "IQ3b": 4.19, "IQ4": 4.15}), (small, {"Q4": 4.6, "Q8": 4.3})):
        m["ppl_basis"], m["rank_ram"] = "qwen:abc", "32"
        for ps in m["cards"].values():
            for p in ps:
                p["ppl"] = ppl[p["tier"]]
    for name, m in (("big.json", big), ("small.json", small)):
        write(os.path.join(out, name), json.dumps(m))
    code, text, _ = run("--cards", os.path.join(out, "big.json"), os.path.join(out, "small.json"))
    check(code == 0 and "| 12 | both | Small | Q8 | df |" in text and "| 16 | both | Big | IQ3 | mtp |" in text
          and "Ranked across models by ppl" in text,
          "--cards: one ppl basis ranks the models' picks by ppl, a model's own by KL", text)
    small["cards"]["8"][0]["ppl"] = None
    write(os.path.join(out, "small.json"), json.dumps(small))
    code, _, err = run("--cards", os.path.join(out, "big.json"), os.path.join(out, "small.json"))
    check(code != 0 and "no ppl for Small Q4" in err, "--cards: a pick without ppl refused when ranking by it", err)
    small["cards"]["8"][0]["ppl"], small["rams"] = 4.6, ["16", "32", "64"]
    write(os.path.join(out, "small.json"), json.dumps(small))
    code, _, err = run("--cards", os.path.join(out, "big.json"), os.path.join(out, "small.json"))
    check(code != 0 and "different RAM sizes" in err, "--cards: models fit at different RAM sizes refused", err)

sys.exit(finish("tiers_table_test"))
