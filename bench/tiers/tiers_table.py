# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Markdown tables for run_tiers.sh's output directory (run_tiers.sh table CONFIG runs it).

    python3 bench/tiers/tiers_table.py OUT TIER... -- DRAFTER...
    python3 bench/tiers/tiers_table.py --order OUT TIER [--choosers "auto ..."] -- DRAFTER...  (run_tiers.sh pack)
    python3 bench/tiers/tiers_table.py --recommended OUT TIER NAME=WORD... -- DRAFTER...      (run_tiers.sh pack)
    python3 bench/tiers/tiers_table.py --fit OUT --cards "8 16 ..." --ram "16 32 ..." [--rank-ram R] [--min-ctx N] \
        [--max-kl X] [--choosers "auto ..."] [--model NAME --json OUT/cards.json] TIER... -- DRAFTER...  (table)
    python3 bench/tiers/tiers_table.py --cards OUT/cards.json...                     (several models' card table)
    python3 bench/tiers/tiers_table.py --verify OUT CARD RAM TIER...                  (run_tiers.sh verify runs it)

OUT/speed/<tier>/<drafter>.<workload>.<rep>.err hold `flyx run`'s reports, <drafter>.vram the sampled memory.used
(MiB); OUT/sizes.tsv the tier files' sizes; OUT/kl/<tier>.txt kld's comparison with the reference; OUT/mismatches.txt
the drafted outputs that are not plain decoding's. Per workload the median over repetitions; a config's headline
tok/s is the geometric mean of its four workloads' medians (tokens/round: the arithmetic mean).

--fit prints, for every card (GiB of VRAM) of run_tiers.sh fit, two tiers to offer, ranked at one RAM size
(--rank-ram, default the first) with their context at every RAM size: quality, the lowest KL of the tiers that get
--min-ctx tokens or more (default 32768); long context, the lowest KL of the tiers that get the model's own context
(one row when it is the same tier). A tier's drafter is, of its drafters, the one with the longest context, then the
fastest (headline tok/s). A drafter counts when its drafted texts matched plain decoding (the first DRAFTER, itself a
candidate only for a tier no drafter runs on, its file then recording none), it was timed, and flyx did not drop it
to fit (keeping it with 4-bit layers is fine); --max-kl leaves out tiers above that KL (and tiers without one);
--choosers names the configurations that choose a drafter as they run (auto), which a packed file cannot record and
so are no candidates. Then every load: its context at each RAM size, or why it is not a candidate.

--order prints the drafters a tier's packed file recommends, in order: the fastest named drafter that matched plain
decoding, then each slower one only where it held less peak VRAM than every one before it. --recommended prints the
JSON `flyx pack --recommended` puts in a tier's file: the drafters' --drafter words in that order (flyx drafts with
the first, and tries the next where one costs context), and the measurements behind them (every drafter's headline
tok/s and peak VRAM, KL and top-1 when measured, the commit and GPU).

--cards merges several models' --fit tiers (each OUT/cards.json, the model to prefer first) into one card table: a
card's quality tier is the first model's that offers one, its long-context tier the first model's that gets that
model's own context. --verify compares the packed files loaded on a real card (run_tiers.sh verify) with fit's loads
on the card of that size: the drafter the file's list keeps there, and its context; it exits 1 when one differs.
"""
import json
import math
import os
import re
import statistics
import sys

REPORT = re.compile(r"\[prompt (\d+) \(reused \d+\) \| prefill ([\d.]+) ms \| (\d+) tokens in ([\d.]+) ms = ([\d.]+) "
                    r"tok/s \| (\d+) rounds, ([\d.]+) tokens/round")
WORKLOADS = ("code", "cache", "list", "reason")
KL = re.compile(r"^all\s+(\d+) positions\s+KL mean ([\d.]+)\s+p90 ([\d.]+)\s+p99 ([\d.]+)\s+same top-1\s+([\d.]+)%"
                r"\s+ppl ([\d.]+) \(ref ([\d.]+)\)", re.M)


def report(path):
    try:
        m = REPORT.findall(open(path, errors="replace").read())
    except OSError:
        return None
    if not m:
        return None
    _, _, new, _, tok_s, _, per_round = m[-1]
    if float(tok_s) <= 0:  # no decode timed (a run of one token): a failed workload, not a speed
        return None
    return {"new": int(new), "tok_s": float(tok_s), "per_round": float(per_round)}


def config(out, tier, drafter):
    """Per workload medians and the headline, or None when a workload has no report."""
    d = os.path.join(out, "speed", tier)
    per = {}
    for w in WORKLOADS:
        rs = [r for r in (report(os.path.join(d, f)) for f in sorted(os.listdir(d)) if f.startswith(f"{drafter}.{w}.")
                          and f.endswith(".err")) if r] if os.path.isdir(d) else []
        if not rs:
            return None
        per[w] = (statistics.median(r["tok_s"] for r in rs), statistics.median(r["per_round"] for r in rs))
    head = math.exp(sum(math.log(v[0]) for v in per.values()) / len(per))
    tpr = sum(v[1] for v in per.values()) / len(per)
    return {"per": per, "tok_s": head, "per_round": tpr}


def peak_vram(out, tier, drafter):
    try:
        xs = [int(x) for x in open(os.path.join(out, "speed", tier, f"{drafter}.vram")).read().split() if x.isdigit()]
    except OSError:
        return None
    return max(xs) / 1024 if xs else None


def mismatches(out):
    if not os.path.exists(os.path.join(out, "mismatches.txt")):
        return set()
    return {tuple(line.split()[:2]) for line in open(os.path.join(out, "mismatches.txt"))}


def order(out, tier, drafters, choosers=()):
    """The drafters a tier's packed file recommends, in order: of the named drafters (not DRAFTERS' first, plain
    decoding, nor a chooser) whose text matched plain decoding and that were timed, the fastest first, then each slower
    one only where it held less VRAM than every one before it: flyx tries the next where the one before cost context
    (#114), and a slower drafter holding as much would not give it more."""
    bad = mismatches(out)
    timed = {d: config(out, tier, d) for d in drafters[1:] if d not in choosers and (tier, d) not in bad}
    kept, least = [], math.inf
    for d in sorted((d for d in timed if timed[d]), key=lambda d: -timed[d]["tok_s"]):
        vram = peak_vram(out, tier, d)
        if not kept or (vram is not None and vram < least):
            kept.append(d)
            least = min(least, vram if vram is not None else math.inf)
    return kept


CTX = re.compile(r"--ctx max: context (\d+) tokens")
OWN = re.compile(r"--ctx max: context (\d+) tokens, the model's own|\(the model's own: (\d+)\)")
GPU_PART = re.compile(r"K/V of the first (\d+) on the GPU")
DROPPED = "skipped due to tight VRAM"  # flyx dropped the drafter named (engine.cpp's "drafter" adjustment)
NVFP4 = "quantized to NVFP4"           # flyx kept it with 4-bit layers (the "draft_weights" adjustment)
SWITCHED = re.compile(r"Drafter (\S+) for the longest context")  # a packed file's later drafter (#114)


def load(path):
    """A fit load's context, its positions on the GPU, the model's own context, and what flyx changed to fit the
    drafter; None when it did not load."""
    if not os.path.exists(path[:-len(".err")] + ".ok"):
        return None
    try:
        text = open(path, errors="replace").read()
    except OSError:
        return None
    ctx = CTX.findall(text)
    if not ctx:
        return None
    ctx = int(ctx[-1])
    own = [int(a or b) for a, b in OWN.findall(text)]
    part = GPU_PART.findall(text)
    gpu = 0 if "K/V in host memory, read over" in text else int(part[-1]) if part else ctx
    return {"ctx": ctx, "gpu": gpu, "own": own[-1] if own else ctx, "dropped": DROPPED in text,
            "nvfp4": NVFP4 in text}


def fit(out, tiers, drafters, cards, rams, rank_ram, min_ctx, max_kl, choosers, model="", json_path=None):
    mismatched = mismatches(out)
    speed = {(t, d): config(out, t, d) for t in tiers for d in drafters}
    kl = {}
    for t in tiers:
        try:
            m = KL.search(open(os.path.join(out, "kl", f"{t}.txt")).read())
        except OSError:
            m = None
        kl[t] = float(m[2]) if m else None
    loads = {(c, r, t, d): load(os.path.join(out, "fit", f"{c}G.{r}G", f"{t}.{d}.err"))
             for c in cards for r in rams for t in tiers for d in drafters}
    own = max((ld["own"] for ld in loads.values() if ld), default=None)

    def why_not(t, d):  # why a configuration that loads is no candidate, or None
        if d == drafters[0] and any(why_not(t, x) is None for x in drafters[1:]):
            return "plain decoding"  # the reference (DRAFTERS' first): the pick only for a tier no drafter runs
        if d in choosers:
            return "chooser"
        if (t, d) in mismatched:
            return "mismatch"
        if not speed[(t, d)]:
            return "not timed"
        if max_kl is not None and (kl[t] is None or kl[t] > max_kl):
            return "KL above --max-kl" if kl[t] is not None else "no KL"
        return None

    def ctx_of(c, r, t, d):
        ld = loads[(c, r, t, d)]
        return ld["ctx"] if ld and not ld["dropped"] else 0

    k = lambda n: f"{n / 1024:.0f}K" if n >= 1024 else str(n)  # noqa: E731
    kl_key = lambda t: kl[t] if kl[t] is not None else math.inf  # noqa: E731
    print(f"Per card, two tiers (RAM {rank_ram} GB ranks them; the context at every RAM size follows): quality, the "
          f"lowest KL of the tiers that get {k(min_ctx)} or more; long context, the lowest KL of those that get the "
          f"model's own ({k(own) if own else '-'}). A tier's drafter: of its drafters, the longest context, then the "
          "fastest.\n")
    print("| card GB | pick | tier | drafter | " + " | ".join(f"RAM {r} GB" for r in rams)
          + " | tok/s | KL |")
    print("|" + "---|" * (6 + len(rams)))
    picked = {}  # card -> the tiers offered, for --cards
    for c in cards:
        measured = any(os.path.isdir(os.path.join(out, "fit", f"{c}G.{r}G")) for r in rams)
        best = {}  # tier -> (drafter, context at rank_ram): its longest context, then its fastest drafter
        for t in tiers:
            ds = [d for d in drafters if why_not(t, d) is None and ctx_of(c, rank_ram, t, d) >= min_ctx]
            if ds:
                d = max(ds, key=lambda d: (ctx_of(c, rank_ram, t, d), speed[(t, d)]["tok_s"]))
                best[t] = (d, ctx_of(c, rank_ram, t, d))
        if not best:
            note = (f"nothing gets {k(min_ctx)}" if measured else "not measured (larger than the GPU)")
            print(f"| {c} | - | - | - | " + " | ".join("-" for _ in rams) + f" | - | {note} |")
            continue
        quality = min(best, key=lambda t: (kl_key(t), -best[t][1], -speed[(t, best[t][0])]["tok_s"]))
        full = [t for t in best if own and best[t][1] >= own]
        long_ = min(full, key=lambda t: (kl_key(t), -speed[(t, best[t][0])]["tok_s"])) if full else None
        picks = [("both", quality)] if long_ == quality else [("quality", quality)] + (
            [("long context", long_)] if long_ else [])
        for pick, t in picks:
            d = best[t][0]
            picked.setdefault(c, []).append({"pick": pick, "tier": t, "drafter": d, "tok_s": round(
                speed[(t, d)]["tok_s"], 1), "kl": kl[t], "ctx": {r: ctx_of(c, r, t, d) for r in rams}})
            cells = [k(ctx_of(c, r, t, d)) if ctx_of(c, r, t, d) else "no" for r in rams]
            ld = loads[(c, rank_ram, t, d)]
            cells[rams.index(rank_ram)] += f" ({k(ld['gpu'])} on the GPU)" + (" nvfp4" if ld["nvfp4"] else "")
            print(f"| {c} | {pick} | {t} | {d} | " + " | ".join(cells) + f" | {speed[(t, d)]['tok_s']:.1f} | "
                  f"{kl[t] if kl[t] is not None else '-'} |")
        if not long_:
            print(f"| {c} | long context | - | - | " + " | ".join("-" for _ in rams)
                  + f" | - | none gets {k(own)} |")
    if json_path:
        with open(json_path, "w") as f:
            json.dump({"model": model, "rams": rams, "own": own, "min_ctx": min_ctx, "cards": picked,
                       "measured": [int(c) for c in cards if any(os.path.isdir(os.path.join(out, "fit", f"{c}G.{r}G"))
                                                            for r in rams)]}, f, indent=1)
    print("\nEvery load: context (on the GPU) at each RAM size; nvfp4: flyx kept the drafter with 4-bit layers; "
          "dropped: flyx ran without it (no candidate)\n")
    print("| card GB | tier | drafter | " + " | ".join(f"RAM {r} GB" for r in rams) + " |")
    print("|" + "---|" * (3 + len(rams)))
    for c in cards:
        for t in tiers:
            for d in drafters:
                cells = []
                for r in rams:
                    ld = loads[(c, r, t, d)]
                    cells.append("no" if not ld else f"{k(ld['ctx'])} ({k(ld['gpu'])})"
                                 + (" dropped" if ld["dropped"] else " nvfp4" if ld["nvfp4"] else ""))
                if all(x == "no" for x in cells):
                    measured = any(os.path.isdir(os.path.join(out, "fit", f"{c}G.{r}G")) for r in rams)
                    cells = ["does not load" if measured else "not measured"] + [""] * (len(rams) - 1)
                note = why_not(t, d)
                print(f"| {c} | {t} | {d}{' (' + note + ')' if note else ''} | " + " | ".join(cells) + " |")


def recommended(out, tier, named, drafters):
    """named: (configuration, --drafter word) pairs, in the order the file tries them."""
    bad = mismatches(out)
    res = {d: config(out, tier, d) for d in drafters}
    for drafter, _ in named:
        if (tier, drafter) in bad:
            sys.exit(f"{tier} with {drafter}: in mismatches.txt (a drafted text differs from plain decoding's, or was "
                     "not compared)")
        if not res.get(drafter):
            sys.exit(f"{tier} with {drafter}: no measurement in {out}/speed")
    head = open(os.path.join(out, "speed-header.txt")).read().splitlines()
    commit = re.search(r"flyx (\S+),", head[0]) if head else None
    gpu = head[1].split(", ")[:2] if len(head) > 1 else []
    measured = {
        "flyx": commit[1] if commit else "unknown",
        "date": head[0][2:12] if head else "unknown",
        "gpu": ", driver ".join(gpu) if gpu else "unknown",
        "workloads": "bench/drafters_27b_common.sh: code, cache, list, reason; decode tok/s, geometric mean",
        "decode_tok_s": {d: round(r["tok_s"], 1) for d, r in res.items() if r},
        "peak_vram_gib": {d: round(peak_vram(out, tier, d), 2) for d in res if peak_vram(out, tier, d)},
        "configurations": [d for d, _ in named],
    }
    try:
        kl = KL.search(open(os.path.join(out, "kl", f"{tier}.txt")).read())
    except OSError:
        kl = None
    if kl:
        measured.update({"kl_vs_reference": float(kl[2]), "top1_vs_reference_pct": float(kl[5]),
                         "kl_positions": int(kl[1])})
        try:  # run_tiers.sh kl's header: the GPU it ran on, often another than the timing one
            kl_head = open(os.path.join(out, "kl", "header.txt")).read().splitlines()
            measured["kl_gpu"] = ", driver ".join(kl_head[1].split(", ")[:2])
        except (OSError, IndexError):
            pass
    print(json.dumps({"drafter": [w for _, w in named], "measured": measured}, indent=1))


def cards_table(paths):
    """One card table of several models' --fit picks (run_tiers.sh table's OUT/cards.json), the models in the order
    given (the one to prefer first): a card's quality tier is the first model's that offers one, its long-context tier
    the first model's that gets that model's own context."""
    models = [json.load(open(p)) for p in paths]
    rams = models[0]["rams"]
    cards = sorted({int(c) for m in models for c in list(m["cards"]) + m["measured"]})
    k = lambda n: f"{n / 1024:.0f}K" if n >= 1024 else str(n)  # noqa: E731
    print("| card GB | pick | model | tier | drafter | " + " | ".join(f"RAM {r} GB" for r in rams) + " | tok/s | KL |")
    print("|" + "---|" * (7 + len(rams)))
    for c in cards:
        rows = []
        for want in ("quality", "long context"):
            for m in models:
                p = next((p for p in m["cards"].get(str(c), []) if p["pick"] in (want, "both")), None)
                if p:
                    rows.append((want, m, p))
                    break
        if len(rows) == 2 and rows[0][1] is rows[1][1] and rows[0][2] is rows[1][2]:
            rows = [("both", rows[0][1], rows[0][2])]
        if not rows:
            print(f"| {c} | - | - | - | - | " + " | ".join("-" for _ in rams) + " | - | no model offers a tier |")
        for want, m, p in rows:
            cells = [k(p["ctx"].get(str(r), 0)) if p["ctx"].get(str(r)) else "no" for r in rams]
            print(f"| {c} | {want} | {m['model']} | {p['tier']} | {p['drafter']} | " + " | ".join(cells)
                  + f" | {p['tok_s']} | {p['kl'] if p['kl'] is not None else '-'} |")
    print("\nKL is against each model's own unquantized weights: it ranks one model's tiers, not one model against "
          "another.")


def verify(out, card, ram, tiers):
    """The packed files loaded on a real card (run_tiers.sh verify: OUT/verify/<tier>.err) against what fit gave on
    the card of that size: the drafter the file's list would keep (the longest context, the earlier of equal ones) and
    its context."""
    k = lambda n: f"{n / 1024:.0f}K" if n >= 1024 else str(n)  # noqa: E731
    print(f"Card {card} GB, RAM {ram} GB: fit on the timing GPU against the packed file on this one\n")
    print("| tier | drafters | fit: drafter | fit: context | here: drafter | here: context | same |")
    print("|---|---|---|---|---|---|---|")
    differ = 0
    for t in tiers:
        try:
            rec = json.load(open(os.path.join(out, "pack", f"{t}.json")))
        except OSError:
            print(f"| {t} | - | - | - | - | - | not packed |")
            continue
        names = rec["measured"].get("configurations", [])
        words = rec["drafter"] if isinstance(rec["drafter"], list) else [rec["drafter"]]
        expect, best = "-", 0
        for name, word in zip(names, words):
            ld = load(os.path.join(out, "fit", f"{card}G.{ram}G", f"{t}.{name}.err"))
            if ld and not ld["dropped"] and ld["ctx"] > best:
                expect, best = word, ld["ctx"]
        here = load(os.path.join(out, "verify", f"{t}.err"))
        if here:
            text = open(os.path.join(out, "verify", f"{t}.err"), errors="replace").read()
            switched = SWITCHED.findall(text)
            drafter = "dropped" if here["dropped"] else switched[-1] if switched else words[0]
        same = bool(here) and drafter == expect and here["ctx"] == best
        differ += not same
        print(f"| {t} | {' '.join(words)} | {expect} | {k(best) if best else 'no'} | "
              f"{drafter if here else '-'} | {k(here['ctx']) if here else 'does not load'} | "
              f"{'yes' if same else '**no**'} |")
    return 1 if differ else 0


def main(argv):
    if argv[0] == "--fit":
        out, rest, opts = argv[1], argv[2:], {}
        while rest and rest[0] in ("--cards", "--ram", "--rank-ram", "--min-ctx", "--max-kl", "--choosers", "--model",
                                   "--json"):
            opts[rest[0]], rest = rest[1], rest[2:]
        sep = rest.index("--")
        rams = opts["--ram"].split()
        return fit(out, rest[:sep], rest[sep + 1:], opts["--cards"].split(), rams, opts.get("--rank-ram", rams[0]),
                   int(opts.get("--min-ctx", 32768)), float(opts["--max-kl"]) if "--max-kl" in opts else None,
                   opts.get("--choosers", "").split(), opts.get("--model", ""), opts.get("--json"))
    if argv[0] == "--recommended":
        sep = argv.index("--")
        return recommended(argv[1], argv[2], [tuple(x.split("=", 1)) for x in argv[3:sep]], argv[sep + 1:])
    if argv[0] == "--order":
        out, tier, rest = argv[1], argv[2], argv[3:]
        choosers = rest[1].split() if rest[0] == "--choosers" else []
        print(" ".join(order(out, tier, rest[rest.index("--") + 1:], choosers)))
        return 0
    if argv[0] == "--cards":
        return cards_table(argv[1:])
    if argv[0] == "--verify":
        return verify(argv[1], argv[2], argv[3], argv[4:])
    out = argv[0]
    sep = argv.index("--")
    tiers, drafters = argv[1:sep], argv[sep + 1:]
    sizes = {}
    if os.path.exists(os.path.join(out, "sizes.tsv")):
        for line in open(os.path.join(out, "sizes.tsv")):
            t, s = line.split()
            sizes[t] = int(s) / 1e9
    mismatched = set()
    if os.path.exists(os.path.join(out, "mismatches.txt")):
        for line in open(os.path.join(out, "mismatches.txt")):
            f = line.split()
            mismatched.add((f[0], f[1]))
    drafted = [d for d in drafters if d != "plain"]

    print("| tier | size GB | KL mean | KL p99 | top-1 % | ppl (BF16) | plain tok/s | best drafter | best tok/s | "
          + " | ".join(drafted) + " | peak VRAM GB (best) |")
    print("|" + "---|" * (10 + len(drafted)))
    detail = []
    for t in tiers:
        kl = None
        try:
            kl = KL.search(open(os.path.join(out, "kl", f"{t}.txt")).read())
        except OSError:
            pass
        res = {d: config(out, t, d) for d in drafters}
        ok = {d: r for d, r in res.items() if r and d != "plain" and (t, d) not in mismatched}
        best = max(ok, key=lambda d: ok[d]["tok_s"]) if ok else None
        cell = lambda d: ("fail" if not res[d] else f"{res[d]['tok_s']:.1f} ({res[d]['per_round']:.2f}/r)"  # noqa: E731
                          + (" MISMATCH" if (t, d) in mismatched else ""))
        vram = peak_vram(out, t, best) if best else None
        print(f"| {t} | {sizes.get(t, float('nan')):.2f} | "
              + (f"{float(kl[2]):.4f} | {float(kl[4]):.3f} | {float(kl[5]):.2f} | "
                 f"{float(kl[6]):.3f} ({float(kl[7]):.3f})" if kl else "- | - | - | -")
              + f" | {cell('plain')} | {best or '-'} | {ok[best]['tok_s'] if best else float('nan'):.1f} | "
              + " | ".join(cell(d) for d in drafted) + f" | {vram if vram else float('nan'):.1f} |")
        for d in drafters:
            r = res[d]
            v = peak_vram(out, t, d)
            per = (" | ".join(f"{r['per'][w][0]:.1f} ({r['per'][w][1]:.2f})" for w in WORKLOADS) if r
                   else " | ".join("fail" for _ in WORKLOADS))
            detail.append(f"| {t} | {d} | " + per
                          + f" | {v if v else float('nan'):.1f} |")
    print("\nPer workload: median tok/s (tokens/round) over repetitions; peak VRAM (GB, nvidia-smi memory.used)\n")
    print("| tier | drafter | " + " | ".join(WORKLOADS) + " | peak VRAM GB |")
    print("|" + "---|" * (3 + len(WORKLOADS)))
    print("\n".join(detail))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
