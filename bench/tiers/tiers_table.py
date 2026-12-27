# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""What run_tiers.sh's output directory (OUT) says: its tables, a packed file's drafters, the Hub manifest.

    table OUT        every tier against every drafter: speed, size, peak VRAM, KL
    fit OUT          the card table: two tiers for every graphics card; also written to OUT/cards.json
    cards FILE...    several models' cards.json as one card table, the model to prefer first
    order, recommended, drafted    run_tiers.sh pack: the drafters a file records, and whether it drafted
    pick-flags, verify             run_tiers.sh verify: a packed file on a real card against the card table
    manifest OUT                   run_tiers.sh manifest: flyx-tiers.json

A configuration is a tier with a drafter (DRAFTERS of the model's config; the first, plain decoding, is the reference).
Its speed is the geometric mean over the four workloads of the median tok/s of the reps that exited 0.

The card table offers for a card, at the RAM size --rank-ram:

    quality        the lowest KL of the tiers that get --min-ctx tokens of context
    long context   the lowest KL of the tiers that get the model's own context
    both           where that is one tier
    no drafter     a tier of lower KL than the long-context one that gets the model's own context only without a drafter

A tier's drafter is the one with the longest context there, then the fastest.  Configurations left out: a drafted text
that differs from plain decoding's, a chooser (it names no drafter a file could record), a run that failed, a tier
above --max-kl, one slower than --min-tok-s on the card (the no-drafter row aside, which trades speed for quality), and
plain decoding wherever a drafter runs.  A packed file holds one block drafter (DFlash2, DSpine, ...) beside MTP: the
one the fastest card picking the tier drafts with, else the timing GPU's fastest.  A card with a configuration not
measured is incomplete and offers nothing.
"""
import argparse
import json
import math
import os
import re
import statistics
import sys

WORKLOADS = ("code", "cache", "list", "reason")
# flyx run's report (main.cpp, report()): the decode's tok/s and tokens a round
DECODED = re.compile(r"^\[prompt .* = ([\d.]+) tok/s \| \d+ rounds, ([\d.]+) tokens/round, .*\| finish -?\d+\]$", re.M)
KL = re.compile(r"^all\s+(?P<n>\d+) positions\s+KL mean (?P<kl>[\d.]+)\s+p90 [\d.]+\s+p99 (?P<p99>[\d.]+)\s+"
                r"same top-1\s+(?P<top1>[\d.]+)%\s+ppl (?P<ppl>[\d.]+) \(ref (?P<ref>[\d.]+)\)", re.M)
OFFERED = ("quality", "long context", "both")  # the picks flyx makes for a user; "no drafter" is the user's to make


def read(*path):
    """A file's text, or "" where there is none."""
    try:
        with open(os.path.join(*path), encoding="utf-8", errors="replace") as f:
            return f.read()
    except FileNotFoundError:
        return ""


def tokens(n):
    return f"{n / 1024:.0f}K" if n >= 1024 else str(n)


def row(*cells):
    print("| " + " | ".join("-" if c is None else str(c) for c in cells) + " |")


def head(*names):
    row(*names)
    print("|" + "---|" * len(names))


def card_size(card):
    return int(card.rstrip("h"))


def card_label(card):
    """A card as sold ("16": 16 GB with a desktop on it), or without a display ("16h")."""
    return f"{card_size(card)} headless" if card.endswith("h") else card


class Speed:
    """A finished run of run_tiers.sh speed: OUT/speed (the timing GPU's) or OUT/speed.<card>G (a real card's)."""

    def __init__(self, *path):
        self.path = os.path.join(*path)
        self.header = read(self.path, "header.txt").splitlines()
        if sum(line.startswith("# ") for line in self.header) < 2:  # the closing one: every run done and compared
            sys.exit(f"{self.path}: no finished run of run_tiers.sh speed")
        self.gpu, self.driver = self.header[1].split(", ")[:2]
        self.date, self.commit = re.match(r"# (\S+?)T\S*, flyx ([^\s,]+)", self.header[0]).groups()
        self.tiers = {t for t in os.listdir(self.path) if os.path.isdir(os.path.join(self.path, t))}
        self.sizes = dict(line.split("\t") for line in read(self.path, "sizes.tsv").splitlines())
        lines = read(self.path, "mismatches.txt").splitlines()
        self.unmatched = {tuple(line.split()[:2]) for line in lines}  # not plain decoding's text, or not compared
        self.different = {tuple(line.split()[:2]) for line in lines if "DIFFERENT" in line}

    def config(self, tier, drafter):
        """A configuration's {"tok_s", "per_round", "per": by workload}, or None where a workload has no finished rep."""
        folder = os.path.join(self.path, tier)
        names = os.listdir(folder) if tier in self.tiers else []
        per = {}
        for w in WORKLOADS:
            logs = [n for n in names if n.startswith(f"{drafter}.{w}.") and n.endswith(".err") and n[:-4] + ".ok" in names]
            reps = [tuple(map(float, m.groups())) for n in logs if (m := DECODED.search(read(folder, n)))]
            reps = [r for r in reps if r[0] > 0]  # 0 tok/s: a reply of one token, nothing timed
            if not reps:
                return None
            per[w] = tuple(statistics.median(x) for x in zip(*reps))
        return {"per": per, "tok_s": statistics.geometric_mean(v[0] for v in per.values()),
                "per_round": statistics.mean(v[1] for v in per.values())}

    def peak_vram(self, tier, drafter):
        """The most memory.used of its runs, GiB."""
        used = [int(x) for x in read(self.path, tier, f"{drafter}.vram").split() if x.isdigit()]
        return max(used) / 1024 if used else None


def card_speeds(out):
    """The real cards' runs: card -> Speed."""
    found = (re.fullmatch(r"speed\.(\d+h?)G", d) for d in sorted(os.listdir(out)))
    return {m[1]: Speed(out, m[0]) for m in found if m}


def unmatched(timing, cards, card=None):
    """The configurations not to offer: a text that differed on any GPU, or one not compared on the timing GPU or on
    `card` (a load that failed on a small card says nothing of a larger one)."""
    bad = timing.unmatched.union(*(s.different for s in cards.values()))
    return bad | cards[card].unmatched if card in cards else bad


def quality(out, tier):
    """kld's comparison of a tier with the unquantized weights, or None."""
    m = KL.search(read(out, "kl", f"{tier}.txt"))
    return m and {k: float(v) for k, v in m.groupdict().items()}


def table(a):
    timing = Speed(a.out, "speed")
    bad = unmatched(timing, card_speeds(a.out))
    plain, *drafted = a.drafters
    gib = lambda v: "-" if v is None else f"{v:.1f}"  # noqa: E731
    head("tier", "size GB", "KL mean", "KL p99", "top-1 %", "ppl (BF16)", "plain tok/s", "best drafter", "best tok/s",
         *drafted, "peak VRAM GB (best)")
    detail = []
    for t in a.tiers:
        q = quality(a.out, t)
        res = {d: timing.config(t, d) for d in a.drafters}
        ok = [d for d in drafted if res[d] and (t, d) not in bad]
        best = max(ok, key=lambda d: res[d]["tok_s"], default=None)
        cells = {d: ("fail" if not r else f"{r['tok_s']:.1f} ({r['per_round']:.2f}/r)")
                 + (" MISMATCH" if r and (t, d) in bad else "") for d, r in res.items()}
        row(t, f"{int(timing.sizes[t]) / 1e9:.2f}" if t in timing.sizes else None,
            *([f"{q['kl']:.4f}", f"{q['p99']:.3f}", f"{q['top1']:.2f}", f"{q['ppl']:.3f} ({q['ref']:.3f})"] if q
              else [None] * 4),
            cells[plain], best, f"{res[best]['tok_s']:.1f}" if best else None, *(cells[d] for d in drafted),
            gib(best and timing.peak_vram(t, best)))
        detail += [(t, d, *(f"{r['per'][w][0]:.1f} ({r['per'][w][1]:.2f})" if r else "fail" for w in WORKLOADS),
                    gib(timing.peak_vram(t, d))) for d, r in res.items()]
    print("\nPer workload: median tok/s (tokens/round) over repetitions; peak VRAM (GB, nvidia-smi memory.used)\n")
    head("tier", "drafter", *WORKLOADS, "peak VRAM GB")
    for cells in detail:
        row(*cells)


def load(out, card, ram, tier, drafter):
    """What a load of run_tiers.sh fit got: {"ctx", "own"} in tokens (ctx 0: it does not load), or None: not measured."""
    path = os.path.join(out, "fit", f"{card}G.{ram}G", f"{tier}.{drafter}")
    if os.path.exists(path + ".fail"):
        return {"ctx": 0, "own": 0}
    record = read(path + ".json")
    if not record:
        return None
    record = json.loads(record)
    return {"ctx": record["ctx"], "own": record["ctx_wanted"]}


def fit(a):
    timing, cards = Speed(a.out, "speed"), card_speeds(a.out)
    plain = a.drafters[0]
    configs = [(t, d) for t in a.tiers for d in a.drafters]
    q = {t: quality(a.out, t) for t in a.tiers}
    kl = {t: q[t]["kl"] if q[t] else math.inf for t in a.tiers}
    loads = {(c, r, t, d): load(a.out, c, r, t, d) for c in a.cards for r in a.ram for t, d in configs}
    own = max((x["own"] for x in loads.values() if x), default=0)  # the model's own context
    speeds = {name: {x: s.config(*x) for x in configs} for name, s in [("", timing), *cards.items()]}
    bad = {c: unmatched(timing, cards, c) for c in a.cards}

    def tok_s(c, t, d):
        """A configuration's speed on card c, its own where the card timed the tier, and "*" where it is the timing
        GPU's; None where it failed."""
        timed = c in cards and t in cards[c].tiers
        res = speeds[c if timed else ""][(t, d)]
        return res and speeds[""][(t, d)] and (res["tok_s"], "" if timed else "*")

    def ctx(c, t, d):
        return loads[(c, a.rank_ram, t, d)]["ctx"]

    def runs(c, t, d):
        """Why a configuration is out on card c whatever its context and speed, or None."""
        return ("chooser" if d in a.choosers else "failed" if not tok_s(c, t, d) else
                "mismatch" if (t, d) in bad[c] else "KL" if a.max_kl is not None and kl[t] > a.max_kl else None)

    def slow(c, t, d):
        return a.min_tok_s is not None and tok_s(c, t, d)[0] < a.min_tok_s

    def drafting(c, t, held):
        return [d for d in a.drafters[1:] if held(t, d) and not runs(c, t, d)]

    def choose(c, held):
        """Card c's picks, (pick, tier, drafter), of the drafters held(tier, drafter) lets a tier's file hold."""
        best = {}  # tier -> its drafter
        for t in a.tiers:
            ds = drafting(c, t, held) or ([] if runs(c, t, plain) else [plain])
            ds = [d for d in ds if ctx(c, t, d) >= a.min_ctx and not slow(c, t, d)]
            if ds:
                best[t] = max(ds, key=lambda d: (ctx(c, t, d), tok_s(c, t, d)[0]))
        rank = lambda t: (kl[t], -ctx(c, t, best[t]), -tok_s(c, t, best[t])[0])  # noqa: E731
        first = min(best, key=rank, default=None)
        long_ = min((t for t in best if ctx(c, t, best[t]) >= own), key=rank, default=None)
        picks = [("both", first, best[first])] if first and first == long_ else [
            (pick, t, best[t]) for pick, t in (("quality", first), ("long context", long_)) if t]
        bare = [t for t in a.tiers if not runs(c, t, plain) and best.get(t) != plain and ctx(c, t, plain) >= own
                and kl[t] < kl.get(long_, math.inf) and all(ctx(c, t, d) < own for d in drafting(c, t, held))]
        return picks + [("no drafter", t, plain) for t in sorted(bare, key=kl.get)[:1]]

    def missing(c):
        return [f"{t} {d}" for t, d in configs if d not in a.choosers and (a.max_kl is None or kl[t] <= a.max_kl)
                and (t not in timing.tiers or loads[(c, a.rank_ram, t, d)] is None)]

    incomplete = {c: m for c in a.cards if (m := missing(c))}
    complete = [c for c in a.cards if c not in incomplete]
    wanted = {c: choose(c, lambda t, d: True) for c in complete}
    block = {}  # tier -> the block drafter its file holds
    for t in a.tiers:
        votes = [(tok_s(c, t, d)[0], d) for c in complete for _, x, d in wanted[c] if x == t and d in a.block_drafters]
        votes = votes or [(speeds[""][(t, d)]["tok_s"], d) for d in a.block_drafters
                          if d not in a.choosers and speeds[""][(t, d)] and (t, d) not in unmatched(timing, cards)]
        block[t] = max(votes, key=lambda v: v[0])[1] if votes else None

    offers = {}  # card -> its picks as cards.json has them
    head("card GB", "pick", "tier", "drafter", *(f"RAM {r} GB" for r in a.ram), "tok/s", "KL", "ppl")
    for c in a.cards:
        blank = [None] * len(a.ram)
        if c in incomplete:
            row(card_label(c), None, None, None, *blank, None, "not measured: " + ", ".join(incomplete[c]), None)
            continue
        offers[c] = []
        for pick, t, d in choose(c, lambda t, d: d not in a.block_drafters or block[t] == d):
            v, mark = tok_s(c, t, d)
            got = {r: x and x["ctx"] for r in a.ram for x in [loads[(c, r, t, d)]]}
            offers[c].append({"pick": pick, "tier": t, "drafter": d, "tok_s": round(v, 1), "tok_s_card": not mark,
                              "kl": q[t] and q[t]["kl"], "ppl": q[t] and q[t]["ppl"], "ctx": got})
        for p in offers[c]:
            offer_row(card_label(c), p)
        if not {p["pick"] for p in offers[c]} & {"quality", "both"}:
            row(card_label(c), "quality", None, None, *blank, None, f"nothing gets {tokens(a.min_ctx)}", None)
    timed_on = {c: s.gpu for c, s in cards.items() if c in a.cards}
    with open(os.path.join(a.out, "cards.json"), "w", encoding="utf-8") as f:
        json.dump({"model": a.model, "rams": a.ram, "rank_ram": a.rank_ram, "min_ctx": a.min_ctx,
                   "ppl_basis": a.ppl_basis, "cards": offers, "incomplete": list(incomplete),
                   "gpus": timed_on, "timing_gpu": timing.gpu, "block_drafters": block}, f, indent=1)
    print(f"\nRanked at RAM {a.rank_ram} GB; the model's own context is {tokens(own)}. {speeds_from(timed_on, timing.gpu)}")
    print("\nEvery load's context, and why a configuration is no candidate on the card\n")
    head("card GB", "tier", "drafter", *(f"RAM {r} GB" for r in a.ram))
    for c in a.cards:
        for t, d in configs:
            why = runs(c, t, d) or (d == plain and drafting(c, t, lambda t, d: True) and "reference") or (
                slow(c, t, d) and "slow")
            got = [loads[(c, r, t, d)] for r in a.ram]
            row(card_label(c), t, f"{d} ({why})" if why else d,
                *("not measured" if not x else tokens(x["ctx"]) if x["ctx"] else "does not load" for x in got))


def offer_row(*cells):
    """A card table's row: the cells before the pick (the card), then the pick as cards.json has it."""
    *before, p = cells
    model = [p["model"]] if "model" in p else []
    row(*before, p["pick"], *model, p["tier"], p["drafter"],
        *("not measured" if n is None else tokens(n) if n else "does not load" for n in p["ctx"].values()),
        f"{p['tok_s']}{'' if p['tok_s_card'] else '*'}", p["kl"], p["ppl"])


def speeds_from(gpus, timing):
    named = "; ".join(f"{card_label(c)} GB: {gpus[c]}" for c in sorted(gpus, key=lambda c: (card_size(c), c)))
    return f"tok/s: the card's own ({named}), or * the timing GPU's ({timing})." if named else f"tok/s: * {timing}'s."


def card_table(path):
    """A cards.json whose every card is measured."""
    if not os.path.exists(path):
        sys.exit(f"{path}: none (run_tiers.sh table writes it)")
    doc = json.loads(read(path))
    if doc["incomplete"]:
        sys.exit(f"{path}: not measured on the cards {', '.join(map(card_label, doc['incomplete']))} GB")
    return doc


def merge_cards(a):
    """Every model picks its own tiers by KL, which ranks one model's tiers alone.  Between models, perplexity over the
    same texts ranks them where they share a tokenizer (one ppl_basis), else the order of the files."""
    models = [card_table(p) for p in a.files]
    if any(m["rams"] != models[0]["rams"] for m in models):
        sys.exit("cards: the models were fit at different RAM sizes ("
                 + "; ".join(f"{m['model']}: {' '.join(m['rams'])}" for m in models) + ")")
    by_ppl = models[0]["ppl_basis"] and len({m["ppl_basis"] for m in models}) == 1
    unranked = sorted({f"{m['model']} {p['tier']}" for m in models for ps in m["cards"].values() for p in ps
                       if p.get("ppl") is None}) if by_ppl else []
    if unranked:  # kl not run, or failed: perplexity cannot rank such a pick
        sys.exit("cards: no ppl for " + ", ".join(unranked) + " (run_tiers.sh kl), which ranking by it needs")
    head("card GB", "pick", "model", "tier", "drafter", *(f"RAM {r} GB" for r in models[0]["rams"]), "tok/s", "KL",
         "ppl")
    for c in sorted({c for m in models for c in m["cards"]}, key=lambda c: (card_size(c), c)):
        picks = [{**p, "model": m["model"], "rank": p["ppl"] if by_ppl else i} for i, m in enumerate(models)
                 for p in m["cards"].get(c, [])]
        best = lambda *names: min((p for p in picks if p["pick"] in names), key=lambda p: p["rank"],  # noqa: E731
                                  default=None)
        first, long_, bare = best("quality", "both"), best("long context", "both"), best("no drafter")
        rows = [("both", first)] if first and first is long_ else [("quality", first), ("long context", long_)]
        if bare and (not long_ or (bare["rank"] < long_["rank"] if by_ppl else bare["rank"] <= long_["rank"])):
            rows.append(("no drafter", bare))
        for pick, p in rows:
            if p:
                offer_row(card_label(c), {**p, "pick": pick})
        if not any(p for _, p in rows):
            row(card_label(c), None, "no model offers a tier")
    print("\n" + speeds_from({c: g for m in reversed(models) for c, g in m["gpus"].items()},
                             ", ".join(dict.fromkeys(m["timing_gpu"] for m in models))))


def order(a):
    """The drafters a tier's packed file records: the fastest first (flyx drafts with it where none is named), then the
    others the card table's picks draft with."""
    timing = Speed(a.out, "speed")
    bad = unmatched(timing, card_speeds(a.out))
    speeds = {d: res["tok_s"] for d in a.drafters[1:]
              if d not in a.choosers and (a.tier, d) not in bad and (res := timing.config(a.tier, d))}
    ranked, picked = sorted(speeds, key=speeds.get, reverse=True), set()
    held = next((d for d in ranked if d in a.block_drafters), None)
    if os.path.exists(os.path.join(a.out, "cards.json")):
        doc = card_table(os.path.join(a.out, "cards.json"))
        held = doc["block_drafters"][a.tier]
        picked = {p["drafter"] for ps in doc["cards"].values() for p in ps if p["tier"] == a.tier and p["pick"] in OFFERED}
    ranked = [d for d in ranked if d not in a.block_drafters or d == held]
    print(" ".join(ranked[:1] + [d for d in ranked[1:] if d in picked]))


def recommended(a):
    """The JSON `flyx pack --recommended` puts in a tier's file: its drafters' --drafter words, and what was measured."""
    timing = Speed(a.out, "speed")
    bad = unmatched(timing, card_speeds(a.out))
    for d in a.named:
        if (a.tier, d) in bad or not timing.config(a.tier, d):
            sys.exit(f"{a.tier} with {d}: not timed, or its text was not plain decoding's")
    measured = {
        "flyx": timing.commit, "date": timing.date, "gpu": f"{timing.gpu}, driver {timing.driver}",
        "workloads": "bench/tiers/run_tiers.sh: code, cache, list, reason; decode tok/s, geometric mean",
        "decode_tok_s": {d: round(r["tok_s"], 1) for d in a.drafters if (r := timing.config(a.tier, d))},
        "peak_vram_gib": {d: round(v, 2) for d in a.drafters if (v := timing.peak_vram(a.tier, d))},
        "configurations": list(a.named)}
    if q := quality(a.out, a.tier):
        measured |= {"kl_vs_reference": q["kl"], "top1_vs_reference_pct": q["top1"], "kl_positions": int(q["n"]),
                     "kl_gpu": ", driver ".join(read(a.out, "kl", "header.txt").splitlines()[1].split(", ")[:2])}
    print(json.dumps({"drafter": list(a.named.values()), "measured": measured}, indent=1))


def drafted_by(rounds):
    """Whose drafts (name, drafts) rounds verified, by --drafter word ("mtp 3", "dflash2 tree 11"; "lookup")."""
    return {name.split()[0] for name, drafts in rounds if drafts > 0}


def drafted(a):
    """Exit 0 where a `flyx run --rounds` file's drafts are all the drafter's (none: it has none): equal greedy texts do
    not show it."""
    rows = [json.loads(line) for line in read(a.rounds).splitlines()]
    return 0 if drafted_by((r["round"], r["drafts"]) for r in rows) == {a.word} - {"none"} else 1


def pick_on(out, card, tier):
    return next((p for p in card_table(os.path.join(out, "cards.json"))["cards"].get(card, [])
                 if p["tier"] == tier and p["pick"] in OFFERED), None)


def pick_flags(a):
    """The flags flyx runs a card's pick with, as a flyx-tiers.json names it; no lookup, whose drafts are not the
    drafter's.  Exit 3 where the card table does not offer the tier on the card."""
    pick = pick_on(a.out, a.card, a.tier)
    if not pick:
        return 3
    word = a.words[pick["drafter"]]
    print("--no-spec" if word == "none" else f"--drafter {word} --no-lookup")


def verify(a):
    """The packed files as flyx loaded them on a real card (OUT/verify/<tier>.json) against the card table's picks."""
    head("tier", "table: drafter", "table: context", "here: drafter", "here: context", "same")
    differ = 0
    for t in a.tiers:
        pick, text = pick_on(a.out, a.card, t), read(a.out, "verify", f"{t}.json")
        if not pick:
            row(t, None, None, None, None, "not offered on this card")
            continue
        want = {a.words[pick["drafter"]]} - {"none"}, pick["ctx"][a.ram]
        got = None
        if text:
            record = json.loads(text)
            got = drafted_by((record["rounds"][r[3]] if r[3] >= 0 else "lookup", r[4])
                             for p in record["prompts"] for r in p["trace"]), record["ctx"]
        show = lambda x: ("+".join(sorted(x[0])) or "none", tokens(x[1])) if x else (None, "did not run")  # noqa: E731
        differ += got != want
        row(t, *show(want), *show(got), "yes" if got == want else "**no**")
    return 1 if differ else 0


def recorded(path):
    """The configurations a packed file's header records (recommended()'s), or None where there is no file."""
    if not os.path.exists(path):
        return None
    with open(path, "rb") as f:
        size = int.from_bytes(f.read(24)[16:], "little")  # magic, version, flags, the JSON header's length
        header = json.loads(f.read(size))
    return header.get("recommended", {}).get("measured", {}).get("configurations", [])


def manifest(a):
    """The repository's flyx-tiers.json (docs/models.md): per card its quality and long-context tiers."""
    doc = card_table(os.path.join(a.out, "cards.json"))
    runs = [Speed(a.out, "speed"), *card_speeds(a.out).values()]
    entries, named = [], set()
    for c, picks in doc["cards"].items():
        entry = {"vram_gb": card_size(c), "card_mib": int(a.mib[str(card_size(c))]), "headless": c.endswith("h")}
        for key, names in (("quality", ("quality", "both")), ("long_context", ("long context", "both"))):
            for p in (p for p in picks if p["pick"] in names):
                file, word = a.files[p["tier"]], a.words[p["drafter"]]
                held = recorded(os.path.join(a.out, "pack", file))
                if held is None or word != "none" and p["drafter"] not in held:
                    sys.exit(f"{card_label(c)} GB picks {p['tier']} with {p['drafter']}: "
                             + (f"pack/{file} records {', '.join(held) or 'no drafter'}" if held is not None
                                else f"no pack/{file}") + ": run run_tiers.sh pack")
                if None in p["ctx"].values():
                    sys.exit(f"{card_label(c)} GB, {p['tier']}: not measured at every RAM size")
                named.add(file)
                entry[key] = {"file": file, "drafter": word, **{k: p[k] for k in ("tok_s", "tok_s_card", "ctx")}}
        if "quality" in entry or "long_context" in entry:
            entries.append(entry)
    print(json.dumps({
        "format": 1, "model": doc["model"],
        "measured": {"flyx": ", ".join(dict.fromkeys(r.commit for r in runs)), "date": max(r.date for r in runs),
                     "min_ctx": doc["min_ctx"], "vram_others_gib": a.others, "gpus": doc["gpus"],
                     "timing_gpu": doc["timing_gpu"]},
        "rams": [int(r) for r in doc["rams"]], **({"smaller": a.smaller} if a.smaller else {}),
        "cards": sorted(entries, key=lambda e: (e["vram_gb"], e["headless"]))}, indent=1))
    print("publish these files with it: " + " ".join(sorted(named)), file=sys.stderr)


def main(argv):
    pairs = lambda s: dict(x.split("=", 1) for x in s.split())  # noqa: E731
    lists = {"default": [], "type": str.split}
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = p.add_subparsers(required=True, metavar="COMMAND")

    def command(name, run, *positional, **options):
        c = commands.add_parser(name)
        c.set_defaults(run=run)
        for x in positional:
            c.add_argument(x)
        for k, v in options.items():
            c.add_argument("--" + k.replace("_", "-"), **v)
        return c

    names = {"drafters": {"required": True, "type": str.split}}
    tiers = {"tiers": {"required": True, "type": str.split}, **names}
    packable = {"choosers": lists, "block_drafters": lists}
    words = {"words": {"required": True, "type": pairs}}
    command("table", table, "out", **tiers)
    command("fit", fit, "out", **tiers, **packable, cards={"required": True, "type": str.split},
            ram={"required": True, "type": str.split}, rank_ram={"required": True}, min_ctx={"type": int, "default": 32768},
            max_kl={"type": float}, min_tok_s={"type": float}, model={"default": ""}, ppl_basis={"default": ""})
    command("cards", merge_cards).add_argument("files", nargs="+")
    command("order", order, "out", "tier", **names, **packable)
    command("recommended", recommended, "out", "tier", **names, named={"required": True, "type": pairs})
    command("drafted", drafted, "rounds", "word")
    command("pick-flags", pick_flags, "out", "card", "tier", **words)
    command("verify", verify, "out", "card", "ram", **words, tiers=tiers["tiers"])
    command("manifest", manifest, "out", **words, files={"required": True, "type": pairs},
            mib={"required": True, "type": pairs}, others={"type": float, "default": 0.0}, smaller={})
    a = p.parse_args(argv)
    return a.run(a)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
