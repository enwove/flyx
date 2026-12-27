# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""bench/tiers/tiers_table.py on an output directory made up here (no model): the speed table, each card's picks, the
drafters a packed file records, the check of packed files on a real card, and the manifest.

    python tests/bench/tiers/tiers_table_test.py
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import struct
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "..", "bench", "tiers"))
sys.path.insert(0, os.path.join(HERE, "..", "..", "common"))

import tiers_table  # noqa: E402
from check import check, finish  # noqa: E402

DRAFTERS = ["plain", "mtp", "df", "ds", "auto"]
WORDS = "plain=none mtp=mtp df=dflash2 ds=dspine auto=auto"
PACKABLE = ("--choosers", "auto", "--block-drafters", "df ds")
OWN = 262144  # the model's own context


def write(path, text=""):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write(text)


def run(*argv):
    """tiers_table.py's exit status, stdout and stderr."""
    out, err, code = io.StringIO(), io.StringIO(), 0
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = tiers_table.main(list(argv)) or 0
        except SystemExit as e:
            code = e.code if isinstance(e.code, int) else 1
            err.write(e.code if isinstance(e.code, str) else "")
    return code, out.getvalue(), err.getvalue()


def rows(text, *start):
    """The cells of the tables' rows that begin with the cells given."""
    cells = [[c.strip() for c in line.strip("| ").split("|")] for line in text.splitlines() if line.startswith("|")]
    return [c for c in cells if c[:len(start)] == list(start)]


def report(tok_s, per_round=3.0):
    return (f"\n[prompt 40 (reused 0) | prefill 12.0 ms | 512 tokens in 1000.0 ms = {tok_s:.1f} tok/s | 100 rounds, "
            f"{per_round:.2f} tokens/round, 4.0 drafts/round | finish 1]\n")


def speed(folder, speeds, gpu="NVIDIA GeForce RTX 5090", finished=True, mismatches=""):
    """A run of run_tiers.sh speed: speeds {(tier, drafter): tok/s}, None a configuration whose runs failed."""
    header = f"# 2026-12-01T10:00Z, flyx abc1234, config m.sh\n{gpu}, 610.57, 2900, 1750\n"
    write(os.path.join(folder, "header.txt"), header * (2 if finished else 1))
    write(os.path.join(folder, "mismatches.txt"), mismatches)
    write(os.path.join(folder, "sizes.tsv"), "".join(f"{t}\t14350000000\n" for t in sorted({t for t, _ in speeds})))
    for (t, d), v in speeds.items():
        for w in tiers_table.WORKLOADS:
            for rep, factor in enumerate((0.9, 1.1, 1.0), 1):  # the median: the speed itself
                base = os.path.join(folder, t, f"{d}.{w}.{rep}")
                write(base + ".err", report((v or 999) * factor))
                if v:
                    write(base + ".ok")
        write(os.path.join(folder, t, f"{d}.vram"), "1024\n3072\n2048\n")


def kl(out, **tiers):
    write(os.path.join(out, "kl", "header.txt"), "# 2026-12-01T11:00Z, flyx abc1234\nNVIDIA RTX PRO 6000, 615.71, 2000\n")
    for t, v in tiers.items():
        write(os.path.join(out, "kl", f"{t}.txt"),
              f"all  3072 positions  KL mean {v:.4f}  p90 0.0400  p99 0.1050  same top-1  95.35%  "
              f"ppl {4 + v:.3f} (ref 4.100)\n")


def loaded(path, ctx, drafts=()):
    """flyx bench's record of a load: its context, and rounds of the drafts given, (round, drafts); ctx 0: no load."""
    if not ctx:
        return write(path[:-len(".json")] + ".fail")
    names = sorted({r for r, _ in drafts} - {"lookup"})
    trace = [[1, 0, False, -1 if r == "lookup" else names.index(r), n] for r, n in drafts]
    write(path, json.dumps({"ctx": ctx, "ctx_wanted": OWN, "rounds": names, "prompts": [{"trace": trace}]}))


def fit(out, card, contexts, rams=(16, 32)):
    """run_tiers.sh fit's loads on a card: contexts {(tier, drafter): tokens}, the same at every RAM size."""
    for (t, d), ctx in contexts.items():
        for r in rams:
            loaded(os.path.join(out, "fit", f"{card}G.{r}G", f"{t}.{d}.json"), ctx)


def every(tiers, **drafters):
    return {(t, d): v for t in tiers for d, v in {**dict.fromkeys(DRAFTERS, OWN), **drafters}.items()}


def cards(out, sizes, *more, tiers="A B"):
    """run_tiers.sh table's card table: its status, text and cards.json."""
    code, text, err = run("fit", out, "--tiers", tiers, "--drafters", " ".join(DRAFTERS), *PACKABLE, "--cards", sizes,
                          "--ram", "16 32", "--rank-ram", "32", "--model", "M", *more)
    path = os.path.join(out, "cards.json")
    return code, text + err, json.load(open(path, encoding="utf-8")) if code == 0 else None


def picks(doc, card):
    return [(p["pick"], p["tier"], p["drafter"]) for p in doc["cards"][card]]


def packed(out, name, *configurations):
    header = json.dumps({"requires": ["gguf"], "recommended": {"measured": {"configurations": configurations}}}).encode()
    path = os.path.join(out, "pack", name)
    write(path)
    with open(path, "wb") as f:
        f.write(b"FLYX\0\0\0\0" + struct.pack("<IIQ", 2, 0, len(header)) + header)


SPEEDS = {"plain": 100, "mtp": 200, "df": 300, "ds": 280, "auto": 400}

with tempfile.TemporaryDirectory() as out:  # the speed table, and what a pack records
    speed(os.path.join(out, "speed"), {("T", d): v for d, v in {**SPEEDS, "ds": None, "df": 350}.items()},
          mismatches="T df reason: DIFFERENT from plain\nT ds code: not compared, a run failed\n")
    kl(out, T=0.0133)
    names = ("--drafters", " ".join(DRAFTERS))
    code, text, err = run("table", out, "--tiers", "T U", *names)
    row = rows(text, "T")[0]
    check(code == 0 and row[1:3] == ["14.35", "0.0133"], "table: a tier's size and KL", (row, err))
    check(row[6:9] == ["100.0 (3.00/r)", "auto", "400.0"], "table: the best drafter and its speed", row)
    check(row[9:13] == ["200.0 (3.00/r)", "350.0 (3.00/r) MISMATCH", "fail", "400.0 (3.00/r)"],
          "table: a drafter whose text differed marked, one whose runs failed", row)
    check(rows(text, "T", "mtp") == [["T", "mtp"] + ["200.0 (3.00)"] * 4 + ["3.0"]],
          "table: a configuration's workloads and peak VRAM", rows(text, "T", "mtp"))
    check(rows(text, "U")[0][6] == "fail", "table: a tier with no runs", rows(text, "U"))
    code, text, _ = run("order", out, "T", *names, *PACKABLE)
    check((code, text) == (0, "mtp\n"), "order: neither a chooser nor a drafter whose text differed", text)
    code, text, err = run("recommended", out, "T", *names, "--named", "mtp=mtp")
    doc = json.loads(text)
    check(doc["drafter"] == ["mtp"] and doc["measured"]["configurations"] == ["mtp"]
          and doc["measured"]["decode_tok_s"]["mtp"] == 200.0 and doc["measured"]["peak_vram_gib"]["mtp"] == 3.0
          and doc["measured"]["kl_vs_reference"] == 0.0133 and doc["measured"]["flyx"] == "abc1234"
          and doc["measured"]["kl_gpu"] == "NVIDIA RTX PRO 6000, driver 615.71", "recommended: the measurements", doc)
    for d in ("df=dflash2", "ds=dspine"):
        code, text, err = run("recommended", out, "T", *names, "--named", d)
        check(code == 1 and "not timed, or" in err, f"recommended: {d} refused", (code, err))
    write(os.path.join(out, "rounds"), "".join(json.dumps({"round": r, "drafts": n}) + "\n" for r, n in (
        ("prefill", 0), ("0", 0), ("dflash2 tree 11", 11), ("dflash2 3", 3), ("mtp 3", 0))))
    check([run("drafted", os.path.join(out, "rounds"), w)[0] for w in ("dflash2", "mtp", "none")] == [0, 1, 1],
          "drafted: the drafter whose drafts a run's rounds are")
    speed(os.path.join(out, "speed"), {}, finished=False)
    code, _, err = run("table", out, "--tiers", "T", *names)
    check(code == 1 and "no finished run" in err, "table: a run that did not finish refused", err)

with tempfile.TemporaryDirectory() as out:  # the card table
    speed(os.path.join(out, "speed"), {(t, d): v for t in "AB" for d, v in SPEEDS.items()})
    speed(os.path.join(out, "speed.16G"), {(t, d): v / 2 for t in "AB" for d, v in SPEEDS.items()}, gpu="RTX 5080")
    kl(out, A=0.02, B=0.01)  # B the better, larger tier
    fit(out, "24", every("AB"))
    fit(out, "16", every("A") | every("B", mtp=40000, df=33000, ds=33000))
    fit(out, "12", every("A", mtp=40000, df=0, ds=0) | every("B", plain=OWN, mtp=8192, df=0, ds=0))
    fit(out, "8", every("AB", plain=0, mtp=0, df=0, ds=0))
    code, text, doc = cards(out, "8 12 16 24")
    check(picks(doc, "24") == [("both", "B", "df")], "fit: one tier for both picks, its fastest drafter", doc)
    check(rows(text, "24", "both") == [["24", "both", "B", "df", "256K", "256K", "300.0*", "0.01", "4.01"]],
          "fit: a pick's row, the timing GPU's speed marked", rows(text, "24"))
    check(picks(doc, "16")[:2] == [("quality", "B", "mtp"), ("long context", "A", "df")],
          "fit: a tier's drafter the one of the longest context, then the fastest", picks(doc, "16"))
    check([p["tok_s"] for p in doc["cards"]["16"][:2]] == [100.0, 150.0] and doc["gpus"] == {"16": "RTX 5080"}
          and "16 GB: RTX 5080" in text, "fit: the card's own speeds where it was timed", doc["cards"]["16"])
    check(picks(doc, "16")[2:] == [("no drafter", "B", "plain")],
          "fit: the better tier's full context without a drafter", picks(doc, "16"))
    check(picks(doc, "12") == [("quality", "A", "mtp"), ("no drafter", "B", "plain")],
          "fit: a card where no drafted tier gets the model's own context", picks(doc, "12"))
    check(doc["cards"]["8"] == [] and "nothing gets 32K" in text, "fit: a card nothing loads on", doc["cards"]["8"])
    check(doc["block_drafters"] == {"A": "df", "B": "df"}, "fit: the block drafter a tier's file holds", doc)
    check(rows(text, "12", "B", "mtp")[0][3:] == ["8K", "8K"] and rows(text, "8", "A", "mtp")[0][3:]
          == ["does not load"] * 2 and rows(text, "8", "A", "auto (chooser)"), "fit: every load's context", text)

    _, text, doc = cards(out, "16 24", "--min-tok-s", "120")
    check(picks(doc, "16")[0] == ("quality", "B", "df") and rows(text, "16", "B", "mtp (slow)"),
          "fit: a drafter slower than --min-tok-s on the card passed over", picks(doc, "16"))
    _, _, doc = cards(out, "16 24", "--min-tok-s", "160")
    check(picks(doc, "16") == [("no drafter", "B", "plain")] and picks(doc, "24") == [("both", "B", "df")],
          "fit: no drafted tier fast enough on the card, the row without a drafter not held to it", picks(doc, "16"))
    _, text, doc = cards(out, "24", "--max-kl", "0.015")
    check(picks(doc, "24") == [("both", "B", "df")] and rows(text, "24", "A", "df (KL)"), "fit: --max-kl", text)
    _, text, doc = cards(out, "24", "--max-kl", "0.001")
    check(doc["cards"]["24"] == [] and doc["incomplete"] == [], "fit: no tier within --max-kl", doc)

    # B's file holds DSpine where a faster card drafts with it, and the 24 GB card then takes it too
    speed(os.path.join(out, "speed.32G"), {("B", d): v for d, v in {**SPEEDS, "ds": 500}.items()}, gpu="RTX 5090 D")
    fit(out, "32", every("AB"))
    _, _, doc = cards(out, "24 32")
    check(doc["block_drafters"]["B"] == "ds" and picks(doc, "24") == picks(doc, "32") == [("both", "B", "ds")],
          "fit: one block drafter a tier, the fastest card's", doc)
    names = ("--drafters", " ".join(DRAFTERS), *PACKABLE)
    check(run("order", out, "B", *names)[1] == "ds\n", "order: the block drafter the card table gives the tier")

    # a text that differed on one real card excludes the configuration everywhere, one not compared there only there
    write(os.path.join(out, "speed.16G", "mismatches.txt"),
          "A df code: DIFFERENT from plain\nB mtp code: not compared, a run failed\n")
    _, text, doc = cards(out, "16 24")
    check(rows(text, "24", "A", "df (mismatch)") and rows(text, "24", "B", "mtp") and rows(text, "16", "B", "mtp (mismatch)"),
          "fit: a differing text out on every card, one not compared on its own", text)

    os.remove(os.path.join(out, "fit", "24G.32G", "A.mtp.json"))
    code, text, doc = cards(out, "20 24")
    check(code == 0 and doc["incomplete"] == ["20", "24"] and doc["cards"] == {} and "not measured: A mtp" in text,
          "fit: a card with a load not measured offers nothing", text)
    for command in (["order", out, "B", *names], ["cards", os.path.join(out, "cards.json")]):
        code, _, err = run(*command)
        check(code == 1 and "not measured on the cards 20, 24 GB" in err, f"{command[0]}: incomplete cards refused", err)

with tempfile.TemporaryDirectory() as out:  # a packed file's drafters, verify and the manifest
    speed(os.path.join(out, "speed"), {(t, d): v for t in "AB" for d, v in SPEEDS.items()})
    kl(out, A=0.02, B=0.01)
    fit(out, "24", every("AB"))
    fit(out, "16h", every("A", plain=OWN, df=50000, ds=50000) | every("B", plain=40000, mtp=0, df=0, ds=0))
    _, _, doc = cards(out, "16h 24")
    check(picks(doc, "16h") == [("both", "A", "mtp")], "fit: a headless card", picks(doc, "16h"))
    names = ("--drafters", " ".join(DRAFTERS), *PACKABLE)
    check([run("order", out, t, *names)[1] for t in "AB"] == ["df mtp\n", "df\n"],
          "order: the fastest drafter, then the ones the cards' picks draft with")

    flags = lambda card, tier: run("pick-flags", out, card, tier, "--words", WORDS)[:2]  # noqa: E731
    check(flags("24", "B") == (0, "--drafter dflash2 --no-lookup\n") and flags("24", "A") == (3, ""),
          "pick-flags: a pick's flags, exit 3 for a tier not offered on the card", (flags("24", "B"), flags("24", "A")))
    verify = ("verify", out, "24", "32", "--words", WORDS, "--tiers", "A B")
    drafts = [("0", 0), ("dflash2 7", 7), ("dflash2 3", 3)]
    for what, ctx, trace, same in (
            ("the pick's drafter and context", OWN, drafts, "yes"), ("a shorter context", 40960, drafts, "**no**"),
            ("another drafter", OWN, [("mtp 3", 3)], "**no**"), ("prompt lookup", OWN, drafts + [("lookup", 5)], "**no**"),
            ("no drafts", OWN, [("0", 0)], "**no**")):
        loaded(os.path.join(out, "verify", "B.json"), ctx, trace)
        code, text, _ = run(*verify)
        check((code, rows(text, "B")[0][5]) == (int(same != "yes"), same), f"verify: {what}", text)
    os.remove(os.path.join(out, "verify", "B.json"))
    code, text, _ = run(*verify)
    check(code == 1 and rows(text, "B")[0][4:] == ["did not run", "**no**"] and "not offered" in rows(text, "A")[0][5],
          "verify: a file that did not load, a tier not offered on the card", text)

    manifest = ("manifest", out, "--words", WORDS, "--files", "A=a.flyx B=b.flyx", "--mib", "16=16303 24=24564",
                "--others", "2.5", "--smaller", "org/small")
    code, _, err = run(*manifest)
    check(code == 1 and "no pack/a.flyx" in err, "manifest: a pick not packed refused", err)
    packed(out, "a.flyx", "df")
    packed(out, "b.flyx", "df")
    code, _, err = run(*manifest)
    check(code == 1 and "pack/a.flyx records df" in err, "manifest: a pick's drafter the file does not hold refused", err)
    packed(out, "a.flyx", "df", "mtp")
    code, text, err = run(*manifest)
    doc = json.loads(text)
    pick = {"file": "a.flyx", "drafter": "mtp", "tok_s": 200.0, "tok_s_card": False, "ctx": {"16": OWN, "32": OWN}}
    check(code == 0 and doc["format"] == 1 and doc["model"] == "M" and doc["rams"] == [16, 32]
          and doc["smaller"] == "org/small" and "a.flyx b.flyx" in err, "manifest: the repository's", doc)
    check(doc["cards"][0] == {"vram_gb": 16, "card_mib": 16303, "headless": True, "quality": pick, "long_context": pick}
          and [c["vram_gb"] for c in doc["cards"]] == [16, 24], "manifest: a card's picks", doc["cards"])
    os.remove(os.path.join(out, "fit", "16hG.16G", "A.mtp.json"))
    cards(out, "16h 24")
    code, _, err = run(*manifest)
    check(code == 1 and "not measured at every RAM size" in err, "manifest: a RAM size not measured refused", err)

with tempfile.TemporaryDirectory() as out:  # several models as one card table
    def model(name, basis, **offers):
        pick = {"drafter": "mtp", "tok_s": 150.0, "tok_s_card": True, "kl": 0.01, "ctx": {"32": OWN}}
        doc = {"model": name, "rams": ["32"], "ppl_basis": basis, "incomplete": [], "gpus": {}, "timing_gpu": "RTX 5090",
               "cards": {c[1:]: [{**pick, "pick": p, "tier": t, "ppl": ppl} for p, t, ppl in ps]
                         for c, ps in offers.items()}}
        write(os.path.join(out, name + ".json"), json.dumps(doc))
        return os.path.join(out, name + ".json")

    large = model("L", "v", _12=[("quality", "L2", 4.5)], _24=[("both", "L4", 4.1)], _8=[])
    small = model("S", "v", _12=[("both", "S8", 4.4)], _24=[("both", "S8", 4.4)], _8=[("quality", "S4", 4.6)])
    other = model("O", "w", _12=[("both", "O8", 4.0)])
    _, text, _ = run("cards", large, small)
    check([r[:4] for r in rows(text)[2:]] == [["8", "quality", "S", "S4"], ["12", "both", "S", "S8"],
                                              ["24", "both", "L", "L4"]], "cards: the lowest ppl of one tokenizer's", text)
    _, text, _ = run("cards", large, other)
    check([r[:4] for r in rows(text)[2:]] == [["8", "-", "no model offers a tier"], ["12", "quality", "L", "L2"],
                                              ["12", "long context", "O", "O8"], ["24", "both", "L", "L4"]],
          "cards: else the order of the models", text)
    unmeasured = model("N", "v", _12=[("both", "N8", None)])
    code, _, err = run("cards", large, unmeasured)
    check(code == 1 and "no ppl for N N8" in err, "cards: a pick without ppl refused where ppl ranks the models", err)
    wider = model("W", "v", _12=[("both", "W8", 4.2)])
    with open(wider, encoding="utf-8") as f:
        doc = json.load(f)
    write(wider, json.dumps({**doc, "rams": ["16", "32"]}))
    code, _, err = run("cards", large, wider)
    check(code == 1 and "fit at different RAM sizes" in err, "cards: models fit at different RAM sizes refused", err)

sys.exit(finish("tiers_table_test"))
