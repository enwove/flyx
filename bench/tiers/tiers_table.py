# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
"""Markdown tables for run_tiers.sh's output directory (run_tiers.sh table CONFIG runs it).

    python3 bench/tiers/tiers_table.py OUT TIER... -- DRAFTER...
    python3 bench/tiers/tiers_table.py --order OUT TIER [--choosers "auto ..."] [--files "df ..."] -- DRAFTER...
                                                                                              (run_tiers.sh pack)
    python3 bench/tiers/tiers_table.py --recommended OUT TIER NAME=WORD... -- DRAFTER...      (run_tiers.sh pack)
    python3 bench/tiers/tiers_table.py --fit OUT --cards "8 8h 16 ..." --ram "16 32 ..." [--rank-ram R] [--min-ctx N] \
        [--max-kl X] [--min-tok-s S] [--choosers "auto ..."] [--files "df ..."] \
        [--model NAME --json OUT/cards.json [--ppl-basis B]] \
        TIER... -- DRAFTER...                                                                 (table)
    python3 bench/tiers/tiers_table.py --cards OUT/cards.json...                     (several models' card table)
    python3 bench/tiers/tiers_table.py --verify OUT CARD RAM --words "NAME=WORD ..." \
        --policy "min_ctx=N min_tok_s=X max_kl=Y" TIER=FILE...                              (run_tiers.sh verify)
    python3 bench/tiers/tiers_table.py --manifest OUT --mib "16=16303 ..." [--others G] [--smaller REPO] \
        --words "NAME=WORD ..." -- TIER=FILE...                                (run_tiers.sh manifest runs it)

OUT/speed/<tier>/<drafter>.<workload>.<rep>.err hold `flyx run`'s reports (a rep counts only with its .ok beside it:
flyx exited 0), <drafter>.vram the sampled memory.used (MiB); OUT/sizes.tsv the tier files' sizes; OUT/kl/<tier>.txt
kld's comparison with the reference; OUT/mismatches.txt the drafted outputs that are not plain decoding's. Per workload
the median over repetitions; a config's headline tok/s is the geometric mean of its four workloads' medians
(tokens/round: the arithmetic mean). A report is its line whole (to its "| finish N]"), and a speed run's timings count
only once it finished: its speed-header.txt closed with a second header, written after every run and comparison (a run
stopped part way times nothing).

--fit prints, for every card of --cards (GB of VRAM; <V>h headless: run_tiers.sh fit's with HEADLESS=1), two tiers to
offer, ranked at one RAM size (--rank-ram, default the first) with their context at every RAM size: quality, the lowest
KL of the tiers that get --min-ctx tokens or more (default 32768); long context, the lowest KL of the tiers that get the
model's own context (one row when it is the same tier). A tier's drafter is, of its drafters, the one with the longest
context, then the fastest (headline tok/s). A drafter counts when its drafted texts matched plain decoding wherever they
ran and were compared on the timing GPU and on that card (the first DRAFTER, itself a candidate only for a tier no
drafter runs on, its file then recording none), it was timed, and flyx did not drop it to fit (keeping it with 4-bit
layers is fine); --max-kl leaves out tiers above that KL (and tiers without one); --min-tok-s leaves out configurations
slower than that on the card (where flyx streams some of a tier's layers from RAM to hold the context, decoding slows: a
card's own speeds, OUT/speed.<V>G or speed.<V>hG, are timed as fit loads), but not the no-drafter row, which offers
plain decoding's speed for its quality by design;
--choosers names the configurations that choose a drafter as they run (auto), which a packed file cannot record and so
are no candidates; --files names those drafting with a block drafter (run_tiers.sh file_drafters), of which a packed
file holds one beside MTP (flyx takes one block drafter a model): a tier's is the one the fastest card that picks the
tier drafts with (where no card's pick has one, the timing GPU's fastest; cards.json's "files"), and every card picks
its drafter among what the tier's file holds. A load fit did not measure (it skipped it, or left no record) is "not
measured", not one that does not load; a card where one that could change its picks is not measured at --rank-ram (a
candidate whose tier's KL is no higher than the long-context pick's, or any where there is none, unless a candidate of
its tier gets the model's own context there and is faster on the card, or as fast and before it in DRAFTERS (plain
decoding: a drafter of its tier gets it, one slower than --min-tok-s too, however fast plain decoding is); of a tier no
finished speed run on the timing GPU ran, any within --max-kl, and one fit measured too where it gets --min-ctx: "not
timed", as of a tier a card's speed began and did not finish) offers nothing (cards.json's incomplete), as does a card
fit made no directory of, which --cards and --manifest refuse. A finished run's tier whose every run failed failed (no
candidate), not one not timed; a finished card's run that ran none of a tier (no log of it), the timing GPU's speeds
stand in. Then every load: its context at each RAM size, or why it is not a candidate.

--order prints the drafters a tier's packed file recommends, in order: the fastest named drafter that matched plain
decoding, then each slower one only where it held less peak VRAM than every one before it; of --files, only the one
cards.json gives the tier (kept whatever its speed and VRAM; with no cards.json, the fastest). --recommended prints the
JSON `flyx pack --recommended` puts in a tier's file: the drafters' --drafter words in that order (flyx drafts with
the first, and tries the next where one costs context), and the measurements behind them (every drafter's headline
tok/s and peak VRAM, KL and top-1 when measured, the commit and GPU). Both refuse where the timing GPU's speed did
not finish.

--cards merges several models' --fit tiers (each OUT/cards.json, the model to prefer first) into one card table:
with one ppl basis, each model's own picks ranked against the other models' by ppl; else a card's quality tier is
the first model's that offers one, its long-context tier the first model's that gets that model's own context.
--verify compares the packed files loaded on a real card (run_tiers.sh verify) with the card table's pick of each on
the card of that size: the drafter it offers there, and its context; it exits 1 when one differs. --manifest writes
the repository's flyx-tiers.json (README step 7) from OUT/cards.json; --words gives each configuration's --drafter
word (plain decoding's none), which both need for every pick.
"""
import json
import math
import os
import re
import statistics
import sys

# flyx run's report of a decode that ran to its end (main.cpp's report(), its line whole: one cut short is none): its
# tokens, tok/s, rounds, tokens a round, drafts a round, and the rounds by drafter and lookup's
DECODED = re.compile(r"^\[prompt \d+ \(reused \d+\) \| prefill [\d.]+ ms \| (\d+) tokens in [\d.]+ ms = ([\d.]+) "
                     r"tok/s \| (\d+) rounds, ([\d.]+) tokens/round, ([\d.]+) drafts/round(?: \| ([^|\]]*))? "
                     r"\| finish -?\d+\]$", re.M)
WORKLOADS = ("code", "cache", "list", "reason")
KL = re.compile(r"^all\s+(\d+) positions\s+KL mean ([\d.]+)\s+p90 ([\d.]+)\s+p99 ([\d.]+)\s+same top-1\s+([\d.]+)%"
                r"\s+ppl ([\d.]+) \(ref ([\d.]+)\)", re.M)


def report(path):
    try:
        m = DECODED.findall(open(path, errors="replace").read())
    except OSError:
        return None
    if not m:
        return None
    new, tok_s, _, per_round, _, _ = m[-1]
    if float(tok_s) <= 0:  # no decode timed (a run of one token): a failed workload, not a speed
        return None
    return {"new": int(new), "tok_s": float(tok_s), "per_round": float(per_round)}


def finished(out, speed="speed"):
    """Whether run_tiers.sh speed ran to its end in OUT/<speed> (speed.<V>G: a real card's): its speed-header.txt
    (OUT's for speed/, speed.<V>G's own) closes with a second header, which speed writes once every tier's runs and
    their comparison with plain decoding are done. A run stopped or failed part way has the first alone: its timings
    may be of reps not compared yet (mismatches.txt written after a drafter's last rep), a tier of it part run."""
    meta = out if speed == "speed" else os.path.join(out, speed)  # where speed wrote its header
    try:
        lines = open(os.path.join(meta, "speed-header.txt")).readlines()
    except OSError:
        return False
    return sum(x.startswith("# ") for x in lines) >= 2


def timed_whole(out):
    """Exits where the timing GPU's speed (OUT/speed) did not finish: what a packed file records needs it."""
    if not finished(out):
        sys.exit(f"{out}/speed-header.txt: no closing header, run_tiers.sh speed did not finish (or did not run) "
                 "there: no drafter's timing and comparison with plain decoding is known")


def config(out, tier, drafter, speed="speed"):
    """Per workload medians and the headline, or None when a workload has no report of a rep that exited 0 (its .ok)
    or the run did not finish (speed: the directory under OUT, speed.<V>G for a real card's)."""
    if not finished(out, speed):
        return None
    d = os.path.join(out, speed, tier)
    per = {}
    names = sorted(os.listdir(d)) if os.path.isdir(d) else []
    for w in WORKLOADS:
        # a rep that exited non-zero (no .ok: run_tiers.sh's run) times nothing, whatever its report
        rs = [r for r in (report(os.path.join(d, f)) for f in names if f.startswith(f"{drafter}.{w}.")
                          and f.endswith(".err") and f[:-len(".err")] + ".ok" in names) if r]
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


CARD_DIR = re.compile(r"speed\.\d+h?G")  # a real card's run_tiers.sh speed (CARD=<V> or <V>h)
UNTIMED = " (not timed)"  # --fit: a load fit measured of a tier speed timed no run of


def card_dirs(out):
    """OUT's real cards' speed directories (speed.<V>G, speed.<V>hG), by name; other files named speed.* are not."""
    return sorted(d for d in os.listdir(out) if CARD_DIR.fullmatch(d) and os.path.isdir(os.path.join(out, d))) \
        if os.path.isdir(out) else []


def mismatches(out, card=None):
    """The (tier, drafter) pairs not to offer: those whose drafted text was not plain decoding's on the timing GPU or
    any real card (speed.<V>G/mismatches.txt), wherever they ran, and those not compared (a rep that did not run) on
    the timing GPU or, with card, on that card (a load that failed on a small card says nothing of a larger one)."""
    def lines(d):
        try:
            return [x.split() for x in open(os.path.join(d, "mismatches.txt")) if len(x.split()) >= 2]
        except FileNotFoundError:  # none written; one that cannot be read is an error, not a clean run
            return []
    bad = {tuple(f[:2]) for f in lines(out)}
    bad |= {tuple(f[:2]) for d in card_dirs(out) for f in lines(os.path.join(out, d)) if "DIFFERENT" in f}
    if card is not None:
        bad |= {tuple(f[:2]) for f in lines(os.path.join(out, f"speed.{card}G"))}
    return bad


def order(out, tier, drafters, choosers=(), files=()):
    """The drafters a tier's packed file recommends, in order: of the named drafters (not DRAFTERS' first, plain
    decoding, nor a chooser) whose text matched plain decoding and that were timed, the fastest first, then each slower
    one only where it held less VRAM than every one before it: flyx tries the next where the one before cost context
    (#114), and a slower drafter holding as much would not give it more.  Every drafter a card's pick of the tier
    drafts with in OUT/cards.json (--fit's) is kept whatever its speed and VRAM here: flyx-tiers.json names it, and the
    file must hold it.  Of --files (block drafters, one of which a file holds), only the tier's in cards.json (--fit's
    choice: the cards' picks are among what the file holds), else, with no cards.json, the fastest."""
    timed_whole(out)
    bad = mismatches(out)
    timed = {d: config(out, tier, d) for d in drafters[1:] if d not in choosers and (tier, d) not in bad}
    path = os.path.join(out, "cards.json")
    try:
        doc = json.load(open(path))
    except FileNotFoundError:
        doc = None
    except (OSError, ValueError) as e:  # a cards.json there and unread would pack other drafters
        sys.exit(f"{path}: {e}: run run_tiers.sh table again")
    picked = set()  # the drafters the cards' picks of the tier draft with
    if doc is not None:
        try:
            picked = {p["drafter"] for ps in doc["cards"].values() for p in ps
                      if p["tier"] == tier and p["pick"] in ("quality", "long context", "both")
                      and p["drafter"] != drafters[0]}
        except (KeyError, TypeError, AttributeError) as e:
            sys.exit(f"{path}: no card picks to read ({type(e).__name__}: {e}): run run_tiers.sh table again")
    chosen = None
    if files:
        try:
            if doc is None:
                fast = [d for d in files if timed.get(d)]
                chosen = max(fast, key=lambda d: timed[d]["tok_s"]) if fast else None
            else:
                chosen = doc["files"][tier]  # null: no card picks a block drafter of the tier, and none is packed
        except (KeyError, TypeError) as e:
            sys.exit(f"{path}: no \"files\" entry for {tier} ({type(e).__name__}: {e}): run run_tiers.sh table again")
        if chosen is not None and chosen not in files:
            sys.exit(f"{path}: {tier}'s file drafter {chosen} is no block drafter (--files: {' '.join(files)})")
        if chosen is not None and not timed.get(chosen):
            sys.exit(f"{tier}: cards.json gives the file {chosen}, which matched plain decoding and was timed on the "
                     "timing GPU nowhere here (--order lists those alone)")
        stray = sorted(d for d in picked if d in files and d != chosen)
        if stray:
            sys.exit(f"{path}: a card's pick of {tier} drafts with {' '.join(stray)}, not the tier's file drafter "
                     f"{chosen}: run run_tiers.sh table again")
        timed = {d: v for d, v in timed.items() if d not in files or d == chosen}
    unpackable = sorted(d for d in picked if not timed.get(d))
    if unpackable:
        sys.exit(f"{tier}: a card's pick drafts with {' '.join(unpackable)}, which matched plain decoding and was "
                 "timed on the timing GPU nowhere here (--order lists those alone)")
    kept, least = [], math.inf
    for d in sorted((d for d in timed if timed[d]), key=lambda d: -timed[d]["tok_s"]):
        vram = peak_vram(out, tier, d)
        if not kept or d == chosen or d in picked or (vram is not None and vram < least):
            kept.append(d)
            least = min(least, vram if vram is not None else math.inf)
    return kept


CTX = re.compile(r"--ctx max: context (\d+) tokens")
OWN = re.compile(r"--ctx max: context (\d+) tokens, the model's own|\(the model's own: (\d+)\)")
GPU_PART = re.compile(r"K/V of the first (\d+) on the GPU")
# flyx streamed the rest of the layers from RAM to fit (the retired layer cap's adjustment, in older logs)
LAYERS = re.compile(r"(\d+) target layers resident on GPU")
DROPPED = "skipped due to tight VRAM"  # flyx dropped the drafter named (engine.cpp's "drafter" adjustment)
NVFP4 = "weights quantized to NVFP4 (4-bit) to save VRAM"  # flyx kept the drafter with 4-bit layers
SWITCHED = re.compile(r"Drafter (\S+) for the longest context")  # a packed file's later drafter (#114)
PROMPT = re.compile(r"^\[prompt\b.*$", re.M)  # a report's line, ended or cut short: one flyx run's last line
RECOMMENDED = re.compile(r"^flyx: the model file's recommended settings:", re.M)  # a load's, as it opens the file
# The line run_tiers.sh writes a flyx run's log with before flyx's own (flyx prints no line every run starts with)
RUN_START = re.compile(r"^run_tiers\.sh: flyx run\b.*$", re.M)


def took_drafter(text, word):
    """Whether the log says flyx took the model file's recommended drafter word first."""
    return re.search(rf"^flyx: the model file's recommended settings: drafter {re.escape(word)}( |$)", text, re.M)


def final_report(text):
    """flyx run's report of the log's last run (DECODED, on its last report line): its rounds, drafts a round, the
    rounds by drafter ("by") and prompt lookup's, and that run's log ("log": from its RUN_START line, or the report line
    after it, to the report); the last run: from the log's last RUN_START line on. None where the log has no RUN_START
    line or that run no report, where its last report line is cut short (stopped), or where a load's line follows it
    (its file opened, its context: a later load's, its decode not reported)."""
    starts = list(RUN_START.finditer(text))
    run = text[starts[-1].end():] if starts else ""
    lines = list(PROMPT.finditer(run))
    m = DECODED.match(run, lines[-1].start()) if lines else None
    if not m or any(x.start() > m.end() for x in (*CTX.finditer(run), *RECOMMENDED.finditer(run))):
        return None
    by = {}
    for part in (m[6] or "").split(","):
        name, _, n = part.strip().rpartition(" ")
        if name and n.isdigit():
            by[name] = int(n)
    return {"rounds": int(m[3]), "drafts": float(m[5]), "lookup": by.pop("lookup", 0), "by": by,
            "log": run[lines[-2].end() if len(lines) > 1 else 0:m.end()]}


def proposed(log):
    """A log's --rounds file (LOG.rounds beside LOG.err: flyx run's JSON line a round, main.cpp's, the prefill's first,
    its "drafts" and its "round", Engine::round_name's: "mtp 3", "dflash2 tree 11", "mtp warm-up"; "0" a round of no
    drafter, "lookup", "prefill"): "by", the drafts proposed summed by the round's first word (a drafter's --drafter
    word; a key for every word of a round, none proposed or not), and "rounds", its rounds after the prefill (each a
    round flyx run's report counts, lookup's too); None where there is none, it is empty, or a line is no such round.
    Exact counts: flyx run's report gives drafts a round to one place (0.0 below 0.05) and each drafter's rounds only
    where the model has several."""
    try:
        lines = open(os.path.splitext(log)[0] + ".rounds").read().splitlines()
    except OSError:
        return None
    by, rounds = {}, 0
    for line in lines:
        try:
            row = json.loads(line)
            n, name = row["drafts"], row["round"].split()[0]
        except (ValueError, KeyError, TypeError, AttributeError, IndexError):
            return None
        if type(n) is not int or n < 0 or name == "?":  # "?": a round main.cpp did not know
            return None
        by[name] = by.get(name, 0) + n
        rounds += name != "prefill"
    return {"by": by, "rounds": rounds} if lines else None


def rounds_whole(rep, drafts):
    """Why a load's --rounds file (drafts: proposed's) is not its last run's (rep: final_report's), or None: there is
    none, or it holds other than the report's rounds (cut short, or another run's)."""
    if drafts is None:
        return "no rounds file"
    return "rounds not the run's" if drafts["rounds"] != rep["rounds"] else None


def drafts_differ(rep, drafts, word):
    """How a load's last run (rep and its --rounds file, drafts: rounds_whole's) drafted other than with the drafter
    word alone (None: plain decoding, --no-spec), loaded with prompt lookup off, or None: plain decoding's "drafted" (a
    draft in any round, prompt lookup's rounds, or the report's drafts a round or a drafter's rounds); a drafter's
    "prompt lookup drafted" (a round of its), "did not draft" (no draft of word's), or "another drafter drafted" (a
    draft in a round of another drafter's, or of no drafter's)."""
    lookup = rep["lookup"] > 0 or "lookup" in drafts["by"]
    if word is None:
        return "drafted" if lookup or any(drafts["by"].values()) or rep["drafts"] > 0 or any(rep["by"].values()) \
            else None
    if lookup:
        return "prompt lookup drafted"
    if drafts["by"].get(word, 0) == 0:
        return "did not draft"
    if any(n > 0 for name, n in drafts["by"].items() if name not in (word, "prefill")):
        return "another drafter drafted"
    return None


def drafted_with(text, word, drafts):
    """Whether a log of a packed file's load (run_tiers.sh pack, with --no-lookup: its drafts the drafter's) took its
    first recommended drafter word and drafted with it: its last run's report complete, the drafter neither dropped nor
    another of the file's taken (#114), and its --rounds file (drafts: proposed's) that run's, with drafts of the
    drafter's and of no other drafter's or prompt lookup's (drafts_differ)."""
    rep = final_report(text)
    if rep is None or not took_drafter(rep["log"], word) or SWITCHED.search(rep["log"]) or DROPPED in rep["log"]:
        return False
    return rounds_whole(rep, drafts) is None and drafts_differ(rep, drafts, word) is None


# --drafter words that choose (auto, all) or name none: no drafter a packed file can record (engine.cpp
# recommended_drafters refuses them)
NOT_PACKABLE = ("auto", "all", "none")
FLYX_MAGIC = (b"FLYX\0\0\0\0", b"FASTEST\0")  # a .flyx file's first 8 bytes (fileformat.py's MAGIC, OLD_MAGIC)
FLYX_FORMATS = (1, 2)  # the format versions flyx reads (flyx_format.cpp: kPlainFormat, kRequiresFormat)


def packed_drafters(out, file, names):
    """A packed file's drafters, from its own header (flyx pack's "recommended": the --drafter words in the order flyx
    tries them, and measured.configurations, each one's configuration): (words, configurations), ([], []) where
    it records no drafter, None where OUT/pack/<file> is not there. A header that is not one flyx reads (cut short, a
    format version other than 1 and 2, no JSON object, "requires" not format 2's list of names), whose lists are not of
    strings or differ in length, or a configuration whose --drafter word is not names' (--words: NAME=WORD, a file
    packed under another config), exits."""
    path = os.path.join(out, "pack", file)
    try:
        with open(path, "rb") as f:
            head = f.read(24)
            if len(head) < 24 or head[:8] not in FLYX_MAGIC:
                sys.exit(f"{path}: no .flyx file")
            version = int.from_bytes(head[8:12], "little")
            if version not in FLYX_FORMATS:
                sys.exit(f"{path}: file format {version}, which flyx does not read (1 and 2)")
            size = int.from_bytes(head[16:24], "little")
            if size > 64 << 20:
                sys.exit(f"{path}: a header of {size} bytes, past 64 MiB")
            text = f.read(size)
            if len(text) < size:
                sys.exit(f"{path}: a header of {size} bytes cut short at {len(text)}")
            header = json.loads(text)
    except FileNotFoundError:
        return None
    except (OSError, ValueError) as e:
        sys.exit(f"{path}: {e}")
    if not isinstance(header, dict):
        sys.exit(f"{path}: a header that is no JSON object")
    requires = header.get("requires")  # flyx_format.cpp: format 2's, and only its, a list of names
    if ("requires" in header) != (version == 2) or "requires" in header and not (
            isinstance(requires, list) and requires and all(isinstance(x, str) and x for x in requires)):
        sys.exit(f"{path}: file format {version} with \"requires\" {json.dumps(requires)}" if "requires" in header
                 else f"{path}: file format {version} without \"requires\"")
    rec = header.get("recommended")
    if not isinstance(rec, dict) or "drafter" not in rec:  # other settings alone, or none: no drafter recorded
        return [], []
    try:
        words = rec["drafter"] if isinstance(rec["drafter"], list) else [rec["drafter"]]
        confs = rec["measured"]["configurations"]
    except (KeyError, TypeError) as e:
        sys.exit(f"{path}: its recommended settings name no drafters and configurations ({e})")
    if not all(isinstance(x, list) and all(isinstance(s, str) for s in x) for x in (words, confs)):
        sys.exit(f"{path}: its recommended drafters ({json.dumps(rec['drafter'])}) and configurations "
                 f"({json.dumps(confs)}) are no lists of names")
    if len(words) != len(confs):
        sys.exit(f"{path}: {len(words)} drafters recommended ({' '.join(words)}) and {len(confs)} "
                 f"configurations ({' '.join(confs)})")
    for word, conf in zip(words, confs):
        if names.get(conf) != word:
            sys.exit(f"{path}: it records {conf} as --drafter {word}, the config gives "
                     + (f"--drafter {names[conf]}" if conf in names else "no such configuration")
                     + " (--words): pack it again")
    return words, confs


def load(path):
    """A fit load's context, its positions on the GPU, the model's own context, the layers it kept on the GPU (None:
    all), and what flyx changed to fit the drafter; None when it did not load."""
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
    layers = LAYERS.findall(text)
    return {"ctx": ctx, "gpu": gpu, "own": own[-1] if own else ctx, "dropped": DROPPED in text,
            "nvfp4": NVFP4 in text, "layers": int(layers[-1]) if layers else None}


def measured(path):
    """Whether fit measured a load (path its .err): flyx ran it to its exit, loaded (.ok) or not (.fail). Not where fit
    skipped it (.skipped: this machine had less than half the RAM size, the GPU less free memory than the card, or the
    tier's file was missing) or left no marker (a bare .err: fit stopped while flyx ran), nor where it loaded and its
    log gives no context (cut short: what it got is not known); two markers of one load are refused (fit directories
    of two runs laid over one another)."""
    base = path[:-len(".err")]
    marks = [m for m in (".ok", ".fail", ".skipped") if os.path.exists(base + m)]
    if len(marks) > 1:
        sys.exit(f"{base}: {' and '.join(marks)} both (fit directories of two runs in one: copy one run's)")
    return marks in ([".ok"], [".fail"]) and not (marks == [".ok"] and load(path) is None)


def card_size(c):
    """A card's GB as sold: "16" a card with a desktop (VRAM_OTHERS held), "16h" one without (headless)."""
    return int(str(c).rstrip("h"))


def card_label(c):
    return f"{card_size(c)} headless" if str(c).endswith("h") else str(c)


def gpu_name(d):
    """The GPU run_tiers.sh speed timed on (d's speed-header.txt: the nvidia-smi line after the commit's), or None."""
    try:
        lines = [x for x in open(os.path.join(d, "speed-header.txt")).read().splitlines() if not x.startswith("#")]
    except OSError:
        return None
    return lines[0].split(", ")[0].removeprefix("NVIDIA ").removeprefix("GeForce ") if lines else None


def timed_on(gpus, timing):
    """The tables' line naming the GPU each card size was timed on (a size no consumer card has was a workstation
    card's: its speeds are that card's, not a consumer card's)."""
    named = "; ".join(f"{card_size(v)} GB{' headless' if v.endswith('h') else ''}: {gpus[v]}"
                      for v in sorted(gpus, key=lambda v: (card_size(v), v)))
    return f"Timed on: {named + '; ' if named else ''}* {timing or 'the timing GPU'}."


def fit(out, tiers, drafters, cards, rams, rank_ram, min_ctx, max_kl, choosers, model="", json_path=None,
        ppl_basis="", min_tok_s=None, files=()):
    if rank_ram not in rams:
        sys.exit(f"--rank-ram {rank_ram} is none of --ram {' '.join(rams)}")
    mismatched = {c: mismatches(out, c) for c in cards}
    speed = {(t, d): config(out, t, d) for t in tiers for d in drafters}
    # A real card's own speeds where run_tiers.sh speed ran on it as fit loads the card (OUT/speed.<V>G, a headless
    # card's speed.<V>hG); else the timing GPU's (marked *).
    card_speed = {}
    for c in cards:
        sub = f"speed.{c}G"
        if os.path.isdir(os.path.join(out, sub, "speed")):
            sys.exit(f"{out}/{sub}/speed: copy the real card's speed/ as {sub} (its tier directories directly in it)")
        if os.path.isdir(os.path.join(out, sub)):
            card_speed[c] = {(t, d): config(out, t, d, sub) for t in tiers for d in drafters}
    timed = {c for c in card_speed if any(card_speed[c].values())}  # a card with a speed of its own
    gpus = {str(c): g for c in cards if c in timed and (g := gpu_name(os.path.join(out, f"speed.{c}G")))}
    timing = gpu_name(out)
    for c in cards:  # a card timed without its twin: the twin's speeds would be the timing GPU's, its picks too
        twin = str(c)[:-1] if str(c).endswith("h") else f"{c}h"
        if c in timed and twin in map(str, cards) and twin not in timed:
            print(f"warning: speed.{c}G but no speed.{twin}G: card {twin} is ranked by the timing GPU's speeds (*), "
                  f"card {c} by its own (time it: run_tiers.sh speed with CARD={twin})", file=sys.stderr)

    def tok_s(c, t, d):
        own = card_speed.get(c, {}).get((t, d))
        return (own["tok_s"], "") if own else (speed[(t, d)]["tok_s"], "*")

    kl, ppl = {}, {}
    for t in tiers:
        try:
            m = KL.search(open(os.path.join(out, "kl", f"{t}.txt")).read())
        except OSError:
            m = None
        kl[t] = float(m[2]) if m else None
        ppl[t] = float(m[6]) if m else None
    loads = {(c, r, t, d): load(os.path.join(out, "fit", f"{c}G.{r}G", f"{t}.{d}.err"))
             for c in cards for r in rams for t in tiers for d in drafters}
    own = max((ld["own"] for ld in loads.values() if ld), default=None)
    # Loads fit did not measure (it skipped them, or left no record): not "does not load". The tables say so,
    # cards.json gives null, a card whose ranking RAM size lacks one offers nothing, and --manifest refuses either.
    unmeasured = {key for key in loads if not measured(
        os.path.join(out, "fit", f"{key[0]}G.{key[1]}G", f"{key[2]}.{key[3]}.err"))}

    def ran(sub, t):
        """What speed in OUT/<sub> did of tier t: "done" (it finished, and ran the tier: each configuration timed or
        failed, and compared), "stopped" (it did not finish and began the tier: no timing of it known), or None (it
        ran none of it: no directory of it, or an empty one in a run that finished)."""
        d = os.path.join(out, sub, t)
        if not os.path.isdir(d):
            return None
        if not finished(out, sub):
            return "stopped"
        return "done" if any(f.endswith(".err") for f in os.listdir(d)) else None
    for sub in ["speed"] + [f"speed.{c}G" for c in card_speed]:
        if os.path.isdir(os.path.join(out, sub)) and not finished(out, sub):
            print(f"warning: {out}/{sub}: speed did not finish (no closing header in its speed-header.txt): no tier "
                  "it began counts as timed", file=sys.stderr)
    # Tiers the timing GPU's speed did not run to the end (their file missing there, no speed run, or one stopped):
    # every candidate needs its timing there (why_not), so not timed is then not measured, not a configuration that
    # failed.  A card's speed that began a tier and did not finish leaves it not timed on that card alike; one that
    # ran nothing of it, the timing GPU's speeds stand in; one that finished it, every configuration of it that did
    # not run there failed there.
    unrun = {t for t in tiers if ran("speed", t) != "done"}
    card_unrun = {c: {t for t in tiers if ran(f"speed.{c}G", t) == "stopped"} for c in card_speed}

    def unrun_on(c, t):
        return t in unrun or t in card_unrun.get(c, ())

    def why_not(c, t, d, allow=lambda t, d: True):
        """Why a configuration that loads on card c is no candidate, or None; plain decoding is none where a drafter
        allow(tier, drafter) lets in runs the tier (one a tier's file does not hold does not run it)."""
        if d in choosers:
            return "chooser"
        if t in card_unrun.get(c, ()):
            return "not timed"
        if c in card_speed and ran(f"speed.{c}G", t) == "done" and not card_speed[c][(t, d)]:
            return "failed on the card"  # the card ran the tier and this did not run: no timing GPU's speed for it
        if d == drafters[0] and any(allow(t, x) and why_not(c, t, x, allow) is None for x in drafters[1:]):
            return "plain decoding"  # the reference (DRAFTERS' first): the pick only for a tier no drafter runs
        if (t, d) in mismatched[c]:
            return "mismatch"
        if not speed[(t, d)]:
            return "not timed"
        if max_kl is not None and (kl[t] is None or kl[t] > max_kl):
            return "KL above --max-kl" if kl[t] is not None else "no KL"
        return None

    def slow(c, t, d):  # slower on card c than --min-tok-s (a configuration why_not passes: it was timed)
        # within a rounding of it is not slower: a geometric mean exactly at the floor computes a hair under it
        return min_tok_s is not None and tok_s(c, t, d)[0] < min_tok_s * (1 - 1e-9)

    def ctx_of(c, r, t, d):
        ld = loads[(c, r, t, d)]
        return ld["ctx"] if ld and not ld["dropped"] else 0

    k = lambda n: f"{n / 1024:.0f}K" if n >= 1024 else str(n)  # noqa: E731
    layers = lambda ld: f", {ld['layers']} layers" if ld["layers"] is not None else ""  # noqa: E731
    kl_key = lambda t: kl[t] if kl[t] is not None else math.inf  # noqa: E731
    plain = drafters[0]

    def unsure(c, t, d, allow):
        """Whether configuration d of tier t could be a candidate on card c if it loaded: one (plain decoding, the
        reference, too), or one of a tier speed timed nothing of (unrun_on; its KL within --max-kl). A drafted one
        slower than --min-tok-s on the card is none whatever it would load: no pick of its context."""
        why = why_not(c, t, d, allow)
        if why == "not timed" and unrun_on(c, t):
            return max_kl is None or (kl[t] is not None and kl[t] <= max_kl)
        return why in (None, "plain decoding") and not (d != plain and slow(c, t, d))

    def dominated(c, t, d, allow):
        """Whether configuration d of tier t is never the tier's on card c whatever it loads: a candidate of the tier
        that allow lets in gets the model's own context there at rank_ram (no load gets more) and is faster on the
        card than d, timed, or as fast and before d in DRAFTERS (choose: the longest context, then the fastest, the
        first of DRAFTERS of those as long and fast). Plain decoding (DRAFTERS' first) whatever its speed: a drafter
        of the tier why_not passes, slow or not, makes it no candidate, and one getting the model's own context leaves
        the tier no no-drafter row (choose's bare)."""
        if not own or unrun_on(c, t):
            return False
        if d == plain:
            return any(allow(t, x) and why_not(c, t, x, allow) is None and ctx_of(c, rank_ram, t, x) >= own
                       for x in drafters[1:])
        if not (card_speed.get(c, {}).get((t, d)) or speed[(t, d)]):
            return False
        v = tok_s(c, t, d)[0]
        return any(x != d and allow(t, x) and why_not(c, t, x, allow) is None and not slow(c, t, x)
                   and ctx_of(c, rank_ram, t, x) >= own
                   and (tok_s(c, t, x)[0] > v or tok_s(c, t, x)[0] == v and drafters.index(x) < drafters.index(d))
                   for x in drafters)

    def missing_of(c, long_, allow):
        """The loads at rank_ram not measured that could change card c's picks among the configurations
        allow(tier, drafter) lets in (unsure, not dominated): fit's not measured, or, of a tier speed timed nothing
        of, any getting min_ctx (marked not timed); a candidate's tier whose KL is no higher than long_'s (the
        long-context pick ranked without them; every pick's KL is at most its), or any candidate's where there is
        none."""
        return [f"{t} {d}" + ("" if (c, rank_ram, t, d) in unmeasured else UNTIMED) for t in tiers for d in drafters
                if allow(t, d) and ((c, rank_ram, t, d) in unmeasured or unrun_on(c, t)
                                    and ctx_of(c, rank_ram, t, d) >= min_ctx)
                and unsure(c, t, d, allow) and (long_ is None or kl_key(t) <= kl_key(long_))
                and not dominated(c, t, d, allow)]

    def fitted_on(c):
        return any(os.path.isdir(os.path.join(out, "fit", f"{c}G.{r}G")) for r in rams)

    def choose(c, allow):
        """Card c's picks of the configurations allow(tier, drafter) lets in: best (tier -> (drafter, context at
        rank_ram): its longest context, then its fastest drafter), the quality and long-context tiers, the
        no-drafter tier, and the picks offered."""
        best = {}
        for t in tiers:
            ds = [d for d in drafters if allow(t, d)
                  and why_not(c, t, d, allow) is None and ctx_of(c, rank_ram, t, d) >= min_ctx and not slow(c, t, d)]
            if ds:
                d = max(ds, key=lambda d: (ctx_of(c, rank_ram, t, d), tok_s(c, t, d)[0]))
                best[t] = (d, ctx_of(c, rank_ram, t, d))
        quality = min(best, key=lambda t: (kl_key(t), -best[t][1], -tok_s(c, t, best[t][0])[0])) if best else None
        full = [t for t in best if own and best[t][1] >= own]
        long_ = min(full, key=lambda t: (kl_key(t), -tok_s(c, t, best[t][0])[0])) if full else None
        # Plain decoding where it alone gets the model's own context, at a lower KL than the long-context tier: every
        # drafter of the tier that could run gets less (its speed aside: slow or not, a drafter that gets the model's
        # own context did not cost it, and none fit did not measure: one might get it), and the tier's pick, if any,
        # is not already plain decoding at full context.
        def drafting(t):
            return [d for d in drafters[1:] if allow(t, d) and why_not(c, t, d, allow) is None]
        bare = [t for t in tiers if own and ctx_of(c, rank_ram, t, plain) >= own and speed[(t, plain)]
                and kl[t] is not None and (max_kl is None or kl[t] <= max_kl)
                and why_not(c, t, plain, allow) in (None, "plain decoding")
                and (long_ is None or kl[t] < kl_key(long_)) and best.get(t, (None, 0))[1] < own
                and max((ctx_of(c, rank_ram, t, d) for d in drafting(t)), default=0) < own
                and not any((c, rank_ram, t, d) in unmeasured for d in drafting(t))]
        no_drafter = min(bare, key=kl_key) if bare else None
        picks = [] if not best else [("both", quality, best[quality][0])] if long_ == quality else [
            ("quality", quality, best[quality][0])] + ([("long context", long_, best[long_][0])] if long_ else [])
        if no_drafter:
            picks.append(("no drafter", no_drafter, plain))
        return best, quality, long_, no_drafter, picks

    # A packed file holds one drafter of --files (block drafters: DFlash2's, DSpine's, ...; flyx takes one a
    # model).  A tier's is the one the fastest card picking it with one drafts with, of every card's picks among all
    # the drafters; where no card's pick has one, the fastest on the timing GPU.  Every card then picks again among
    # what the tier's file holds.
    files = [d for d in files if d in drafters and d not in choosers]  # a chooser is no drafter a file records
    block, unvoted = {}, {}
    if files:
        fastest = {}  # tier -> (tok/s on the card, drafter, its card's index) of the fastest pick of one of --files
        for i, c in enumerate(cards):
            chosen = choose(c, lambda t, d: True)
            # A card with a load unmeasured that could change its picks of all drafters has no vote.
            unvoted[c] = (chosen[2], missing_of(c, chosen[2], lambda t, d: True)) if fitted_on(c) else (None, [])
            if fitted_on(c) and not unvoted[c][1]:
                for _, t, d in chosen[4]:
                    if d in files and (t not in fastest or tok_s(c, t, d)[0] > fastest[t][0]):
                        fastest[t] = (tok_s(c, t, d)[0], d, i)
        # It is incomplete below, whatever its picks of what the files hold, where its vote could change a tier's
        # file: a drafter of --files it could pick (unsure and not dominated: not measured, or loading min_ctx or
        # more, at a tier no higher in KL than its long-context pick's) that would win the tier's vote as above, other
        # than the drafter winning it (a vote for that one leaves the file as it is): faster on it than the tier's
        # fastest vote, or as fast on a card voting before that one's, or not timed there (its speed not known).
        def could_vote(c, t, d, long_):
            every = lambda t, d: True  # noqa: E731
            if not (unsure(c, t, d, every) and not dominated(c, t, d, every)
                    and (long_ is None or kl_key(t) <= kl_key(long_))
                    and ((c, rank_ram, t, d) in unmeasured or ctx_of(c, rank_ram, t, d) >= min_ctx)):
                return False
            if t in fastest and d == fastest[t][1]:
                return False
            if t not in fastest or unrun_on(c, t):
                return True
            v = tok_s(c, t, d)[0]
            return v > fastest[t][0] or v == fastest[t][0] and cards.index(c) < fastest[t][2]
        for c, (long_, missing) in unvoted.items():
            if missing and not any(could_vote(c, t, d, long_) for t in tiers for d in files):
                unvoted[c] = (long_, [])
        bad = mismatches(out)
        for t in tiers:
            timed_files = [d for d in files if speed[(t, d)] and (t, d) not in bad]
            block[t] = fastest[t][1] if t in fastest else (
                max(timed_files, key=lambda d: speed[(t, d)]["tok_s"]) if timed_files else None)

    def packable(t, d):
        return d not in files or block.get(t) == d

    print(f"Per card, two tiers (RAM {rank_ram} GB ranks them; the context at every RAM size follows): quality, the "
          f"lowest KL of the tiers that get {k(min_ctx)} or more; long context, the lowest KL of those that get the "
          f"model's own ({k(own) if own else '-'}). A tier's drafter: of its drafters, the longest context, then the "
          "fastest. No drafter: a tier of lower KL than the long-context one that gets the model's own context only "
          "decoding plainly (--no-spec: no drafter, no prompt lookup; slower). Headless: a card no desktop holds "
          "memory of. tok/s: the card's own, or * the timing GPU's"
          + (f"; a drafted configuration slower than {min_tok_s:g} tok/s on the card is not offered (no drafter is "
             "the user's trade of speed for quality: not held to it)" if min_tok_s is not None else "")
          + ". Layers: the tier's layers flyx kept on the GPU where it streamed the rest from RAM"
          + ("; a tier's file holds one drafter of " + ", ".join(files) + " (" + ", ".join(
              f"{t} {block[t] or 'none'}" for t in tiers) + "): the fastest card's pick, the cards' picks among what "
             "the file holds" if files else "") + ".\n")
    print("| card GB | pick | tier | drafter | " + " | ".join(f"RAM {r} GB" for r in rams)
          + " | tok/s | KL | ppl |")
    print("|" + "---|" * (7 + len(rams)))
    picked = {}  # card -> every candidate tier, the ones offered marked, for --cards
    incomplete = []  # unfitted cards, or ones lacking a load or timing at the ranking RAM size that may change picks
    fmt = lambda x: "-" if x is None else x  # noqa: E731
    for c in cards:
        if not fitted_on(c):  # fit made no directory of it (stopped or failed before it, or not run for it): unranked
            incomplete.append(str(c))
            print(f"| {card_label(c)} | - | - | - | " + " | ".join("-" for _ in rams)
                  + " | - | not measured: fit has no record of the card | - |")
            continue
        best, quality, long_, no_drafter, picks = choose(c, packable)
        # a drafter the tier's file does not hold changes nothing here, but may change which drafter the file holds
        missing = list(dict.fromkeys(missing_of(c, long_, packable) + unvoted.get(c, (None, []))[1]))
        if missing:  # a pick ranked without them could be the wrong one
            incomplete.append(str(c))
            untimed = [m for m in missing if m.endswith(UNTIMED)]
            why = (["fit skipped them or has no record"] if len(untimed) < len(missing) else []) + (
                ["not timed: no speed run finished the tier"] if untimed else [])
            print(f"| {card_label(c)} | - | - | - | " + " | ".join("-" for _ in rams) + " | - | "
                  f"not measured at RAM {rank_ram} GB: {', '.join(missing)} ({'; '.join(why)}) | - |")
            continue
        if not best:
            floor = f" at {min_tok_s:g} tok/s" if min_tok_s is not None else ""
            print(f"| {card_label(c)} | - | - | - | " + " | ".join("-" for _ in rams)
                  + f" | - | nothing gets {k(min_ctx)}{floor} | - |")
        offered = {(t, d): pick for pick, t, d in picks}
        for t in sorted(set(best) | {no_drafter} - {None}, key=tiers.index):
            for d in dict.fromkeys(x for x in (best[t][0] if t in best else None,
                                                plain if t == no_drafter else None) if x):
                v, mark = tok_s(c, t, d)
                picked.setdefault(c, []).append({"pick": offered.get((t, d), "candidate"), "tier": t, "drafter": d,
                                                 "tok_s": round(v, 1), "tok_s_card": not mark, "kl": kl[t],
                                                 "ppl": ppl[t],
                                                 "ctx": {r: None if (c, r, t, d) in unmeasured
                                                         else ctx_of(c, r, t, d) for r in rams}})
        for pick, t, d in picks:
            cells = ["not measured" if (c, r, t, d) in unmeasured else k(ctx_of(c, r, t, d)) if ctx_of(c, r, t, d)
                     else "no" for r in rams]
            ld = loads[(c, rank_ram, t, d)]
            cells[rams.index(rank_ram)] += (f" ({k(ld['gpu'])} on the GPU{layers(ld)})"
                                            + (" nvfp4" if ld["nvfp4"] else ""))
            v, mark = tok_s(c, t, d)
            print(f"| {card_label(c)} | {pick} | {t} | {d} | " + " | ".join(cells) + f" | {v:.1f}{mark} | "
                  f"{fmt(kl[t])} | {fmt(ppl[t])} |")
        if best and not long_:
            print(f"| {card_label(c)} | long context | - | - | " + " | ".join("-" for _ in rams)
                  + f" | - | none gets {k(own)} | - |")
    if json_path:  # written whole, then put in place: a table stopped part way leaves no cards.json to trust
        with open(json_path + ".tmp", "w") as f:
            json.dump({"model": model, "rams": rams, "rank_ram": rank_ram, "own": own, "min_ctx": min_ctx,
                       "min_tok_s": min_tok_s, "max_kl": max_kl,
                       "ppl_basis": ppl_basis, "cards": picked, "incomplete": incomplete, "gpus": gpus,
                       "timing_gpu": timing, "files": block,
                       "measured": [str(c) for c in cards if any(os.path.isdir(os.path.join(out, "fit", f"{c}G.{r}G"))
                                                            for r in rams)]}, f, indent=1)
        os.replace(json_path + ".tmp", json_path)
    print("\n" + timed_on(gpus, timing))
    print("\nEvery load: context (on the GPU, and the layers kept there where flyx streamed the rest) at each RAM "
          "size; nvfp4: flyx kept the drafter with 4-bit layers; dropped: flyx ran without it (no candidate); slow: "
          "under --min-tok-s on the card; not measured: fit skipped it (this machine had less than half the RAM "
          "size, or the GPU less free memory than the card), has no record of it, or its log was cut short\n")
    print("| card GB | tier | drafter | " + " | ".join(f"RAM {r} GB" for r in rams) + " |")
    print("|" + "---|" * (3 + len(rams)))
    for c in cards:
        for t in tiers:
            for d in drafters:
                cells = []
                for r in rams:
                    ld = loads[(c, r, t, d)]
                    cells.append("not measured" if (c, r, t, d) in unmeasured else "no" if not ld
                                 else f"{k(ld['ctx'])} ({k(ld['gpu'])}{layers(ld)})"
                                 + (" dropped" if ld["dropped"] else " nvfp4" if ld["nvfp4"] else ""))
                for word, whole in (("no", "does not load"), ("not measured", "not measured")):
                    if all(x == word for x in cells):
                        cells = [whole] + [""] * (len(rams) - 1)
                note = why_not(c, t, d) or ("slow" if slow(c, t, d) else None)
                print(f"| {card_label(c)} | {t} | {d}{' (' + note + ')' if note else ''} | " + " | ".join(cells)
                      + " |")


def recommended(out, tier, named, drafters):
    """named: (configuration, --drafter word) pairs, in the order the file tries them."""
    timed_whole(out)
    bad = mismatches(out)
    res = {d: config(out, tier, d) for d in drafters}
    words = [w for _, w in named]
    for w in words:
        if w in NOT_PACKABLE:
            sys.exit(f"{tier}: --drafter {w} names no drafter a packed file can record")
    if len(set(words)) != len(words):
        sys.exit(f"{tier}: a drafter named twice ({' '.join(words)})")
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


def timing_gpus(models):
    """The timing GPU of the models' * speeds: one, or each model's where they differ."""
    named = {m["model"]: m["timing_gpu"] for m in models if m["timing_gpu"]}
    if len(set(named.values())) <= 1:
        return next(iter(named.values()), None)
    return ", ".join(f"{g} ({m})" for m, g in named.items())


def cards_table(paths):
    """One card table of several models' --fit candidates (run_tiers.sh table's OUT/cards.json), the models in the
    order given (the one to prefer first). Where every model's ppl_basis is the same (one tokenizer, the same KL
    texts: the ppl of one is the ppl of another), a card's picks are each model's own (KL ranks a model's tiers: a
    tier's ppl differs from the next one's by less than the texts' noise, Qwen3.8-27B's Q4_K_M 0.0085 KL and ppl
    4.144 beside IQ4_XS's 0.0133 and 4.127), ranked against the other models' by ppl: quality, the lowest ppl of the
    models' quality tiers; long context, of their long-context tiers; no drafter, of their no-drafter tiers one of
    lower ppl than the long-context tier. Otherwise
    a card's quality tier is the first model's that offers one, its long-context tier the first model's that gets that
    model's own context (KL ranks one model's tiers only)."""
    models = [json.load(open(p)) for p in paths]
    incomplete = [f"{m['model']} {card_label(c)}" for m in models for c in m["incomplete"]]
    if incomplete:
        sys.exit("--cards: a load that could change the picks not measured (fit) or not timed (speed) at the ranking "
                 "RAM size of " + ", ".join(incomplete))
    rams = models[0]["rams"]
    if any(m["rams"] != rams for m in models):
        sys.exit("--cards: the models were fit at different RAM sizes (" + "; ".join(
            f"{m['model']}: {' '.join(m['rams'])}" for m in models) + ")")
    by_ppl = len({m.get("ppl_basis") or None for m in models}) == 1 and models[0].get("ppl_basis")
    if by_ppl:  # a pick without ppl (kl not run, or failed) cannot be ranked: say so rather than leave it out
        unranked = sorted({f"{m['model']} {p['tier']}" for m in models for ps in m["cards"].values() for p in ps
                           if p["pick"] != "candidate" and p.get("ppl") is None})
        if unranked:
            sys.exit("--cards: no ppl for " + ", ".join(unranked) + " (run_tiers.sh kl), which ranking by it needs")
    order_key = lambda c: (card_size(c), str(c).endswith("h"))  # noqa: E731
    cards = sorted({str(c) for m in models for c in list(m["cards"]) + m["measured"]}, key=order_key)
    k = lambda n: f"{n / 1024:.0f}K" if n >= 1024 else str(n)  # noqa: E731
    fmt = lambda x: "-" if x is None else x  # noqa: E731
    print("| card GB | pick | model | tier | drafter | " + " | ".join(f"RAM {r} GB" for r in rams)
          + " | tok/s | KL | ppl |")
    print("|" + "---|" * (8 + len(rams)))
    for c in cards:
        rows = []
        if by_ppl:
            def best(picks, below=math.inf):  # the models' picks of these kinds: the lowest ppl
                return min(((m, p) for m in models for p in m["cards"].get(c, [])
                            if p["pick"] in picks and p.get("ppl") is not None and p["ppl"] < below),
                           key=lambda x: x[1]["ppl"], default=None)
            q = best(("quality", "both"))
            lg = best(("long context", "both"))
            nd = best(("no drafter",), lg[1]["ppl"] if lg else math.inf)
            rows = ([("both",) + q] if q and lg and q[1] is lg[1] else
                    ([("quality",) + q] if q else []) + ([("long context",) + lg] if lg else []))
            rows += [("no drafter",) + nd] if nd else []
        else:
            last = len(models) - 1  # the no-drafter tier: of the models up to the long-context one's
            for want in ("quality", "long context"):
                for i, m in enumerate(models):
                    p = next((p for p in m["cards"].get(c, []) if p["pick"] in (want, "both")), None)
                    if p:
                        rows.append((want, m, p))
                        last = i if want == "long context" else last
                        break
            if len(rows) >= 2 and rows[0][2] is rows[1][2]:
                rows = [("both", rows[0][1], rows[0][2])] + rows[2:]
            for m in models[:last + 1]:
                p = next((p for p in m["cards"].get(c, []) if p["pick"] == "no drafter"), None)
                if p:
                    rows.append(("no drafter", m, p))
                    break
        if not rows:
            print(f"| {card_label(c)} | - | - | - | - | " + " | ".join("-" for _ in rams)
                  + " | - | no model offers a tier | - |")
        for want, m, p in rows:
            cells = ["not measured" if p["ctx"].get(str(r)) is None else k(p["ctx"][str(r)])
                     if p["ctx"][str(r)] else "no" for r in rams]
            speed = f"{p['tok_s']}{'' if p['tok_s_card'] else '*'}"  # *: the timing GPU's, not the card's own
            print(f"| {card_label(c)} | {want} | {m['model']} | {p['tier']} | {p['drafter']} | " + " | ".join(cells)
                  + f" | {speed} | {fmt(p['kl'])} | {fmt(p.get('ppl'))} |")
    print("\ntok/s: the card's own, or * the timing GPU's (the card did not time that tier and drafter). "
          + timed_on({v: g for m in reversed(models) for v, g in m["gpus"].items()}, timing_gpus(models)))
    print("\n" + ("Ranked across models by ppl over the same texts with one tokenizer (" + by_ppl + "); KL is "
                  "against each model's own unquantized weights." if by_ppl else
                  "KL is against each model's own unquantized weights: it ranks one model's tiers, not one model "
                  "against another."))


def verify_cards(out, card, ram, policy):
    """cards.json for --verify and --pick-flags: refused where there is none, where it was ranked under another policy
    than the config's (policy: rank_ram, min_ctx, min_tok_s, max_kl; "" none), and for a card fit did not measure
    or could not rank."""
    try:
        cards = json.load(open(os.path.join(out, "cards.json")))
    except FileNotFoundError:
        sys.exit(f"{out}/cards.json: none (run_tiers.sh table writes it)")
    num = lambda v: None if v in (None, "") else float(v)  # noqa: E731
    for key, want in dict(policy, rank_ram=ram).items():
        if num(cards[key]) != num(want):
            sys.exit(f"{out}/cards.json was ranked with {key} {cards[key]}, the config gives {want or 'none'}: run "
                     "run_tiers.sh table again")
    if str(card) not in cards["measured"]:
        sys.exit(f"card {card}: fit measured no load of it (cards.json's measured): nothing to check it against")
    if str(card) in cards["incomplete"]:
        sys.exit(f"card {card}: the card table offers nothing there, a load that could change its picks not measured "
                 "(fit) or not timed (speed) at its RAM size")
    return cards


def offered_on(cards, card):
    """The card's offered picks by tier: its quality and long-context tiers (the no-drafter row is the user's)."""
    return {p["tier"]: p for p in cards["cards"].get(str(card), []) if p["pick"] in ("quality", "long context", "both")}


def pick_flags(out, card, ram, policy, tier, words):
    """The flags run_tiers.sh verify loads tier's packed file with on this card: --no-spec where the card's pick
    decodes plainly (as flyx loads a flyx-tiers.json pick of none, and fit measured it: no prompt lookup either),
    --no-lookup where it drafts (its drafts then the drafter's alone), nothing where the card does not offer it."""
    pick = offered_on(verify_cards(out, card, ram, policy), card).get(tier)
    if pick is None:
        return ""
    if pick["drafter"] not in words:
        sys.exit(f"{pick['drafter']}: no --drafter word for it (--words NAME=WORD; plain decoding's is none)")
    return "--no-spec" if words[pick["drafter"]] == "none" else "--no-lookup"


def verify(out, card, ram, policy, files, words):
    """The packed files loaded on a real card (run_tiers.sh verify: OUT/verify/<tier>.err, with --pick-flags' flags;
    files: TIER -> its packed file in OUT/pack) against the card table's pick of each on the card of that size
    (OUT/cards.json, refused as verify_cards says): the configuration it offers the tier with (the drafter the load
    kept, as the file's own header records its configuration: two configurations may share a --drafter word; words:
    each one's word, none for plain decoding; a header not as they give it exits, packed_drafters) and its context at
    RAM ram. The load's last run (final_report's) must end with flyx run's decode report, and that run's log alone says
    the rest with its --rounds file (OUT/verify/<tier>.rounds, proposed's: that run's, rounds_whole): a drafted pick's
    that it took the file's drafters and that the one kept proposed drafts, and nothing else did (drafts_differ; with
    prompt lookup off), a pick of plain decoding's (none, loaded with --no-spec) that no round proposed any nor its
    report gives any. A tier the table does not offer on this card has nothing to check. Exits 1 when a load differs."""
    cards = verify_cards(out, card, ram, policy)
    offered = offered_on(cards, card)
    k = lambda n: f"{n / 1024:.0f}K" if n >= 1024 else str(n)  # noqa: E731
    print(f"Card {card} GB, RAM {ram} GB: the card table's pick against the packed file on this card\n")
    print("| tier | file's drafters | table: drafter | table: context | here: drafter | here: context | same |")
    print("|---|---|---|---|---|---|---|")
    differ = 0
    for t, file in files.items():
        pick = offered.get(t)
        if pick is None:
            print(f"| {t} | - | - | - | - | - | not offered on this card |")
            continue
        if pick["drafter"] not in words:
            sys.exit(f"{pick['drafter']}: no --drafter word for it (--words NAME=WORD; plain decoding's is none)")
        expect, ctx = words[pick["drafter"]], pick["ctx"].get(str(ram))
        expect_conf = "none" if expect == "none" else pick["drafter"]
        packed = packed_drafters(out, file, words)
        if packed is None:
            print(f"| {t} | - | {expect_conf} | - | - | - | **not packed** (pack/{file}) |")
            differ += 1
            continue
        listed, confs = packed  # in the order flyx tries them
        err = os.path.join(out, "verify", f"{t}.err")
        here = load(err)
        drafter, got = "-", here["ctx"] if here else None
        if here:
            report = final_report(open(err, errors="replace").read())
            log = report["log"] if report else ""  # the last run's alone, its context too
            if report:
                got = int(CTX.findall(log)[-1]) if CTX.search(log) else None
            took = re.search(r"^flyx: the model file's recommended settings: drafter (\S+)", log, re.M)
            drafts = proposed(err)
            plain = expect == "none" or not listed  # --no-spec: no drafter taken, no round drafted, lookup's neither
            switched = SWITCHED.findall(log)
            word = None if plain else switched[-1] if switched else listed[0]
            if not report:
                drafter = "no decode report"
            elif rounds_whole(report, drafts):
                drafter = rounds_whole(report, drafts)
            elif plain:
                drafter = drafts_differ(report, drafts, None) or (f"took {took[1]}" if took else "none")
            elif DROPPED in log:
                drafter = "dropped"
            elif not took_drafter(log, listed[0]):
                drafter = "not the file's drafters"
            elif drafts_differ(report, drafts, word):  # loaded with --no-lookup: its drafts the drafter's alone
                drafter = drafts_differ(report, drafts, word)
            else:
                drafter = confs[listed.index(word)] if word in listed else word
        same = got is not None and drafter == expect_conf and ctx is not None and got == ctx
        differ += not same
        print(f"| {t} | {' '.join(confs or listed) or 'none'} | {expect_conf} | "
              f"{'not measured' if ctx is None else k(ctx) if ctx else 'no'} | {drafter} | "
              f"{k(got) if got is not None else 'does not load' if not here else 'no context'} | "
              f"{'yes' if same else '**no**'} |")
    return 1 if differ else 0


def manifest(out, mib, others, smaller, files, words):
    """The repository's flyx-tiers.json (README step 7: what flyx run org/name picks for a card) from --fit's
    OUT/cards.json: per card its quality and long-context tiers, as the .flyx files flyx pack makes of them, their
    drafter as its --drafter word (words: every configuration's, none for plain decoding). The no-drafter row is the
    user's choice to make (--no-spec), not flyx's: it is left out. A card cards.json could not rank (incomplete),
    a pick not measured at a RAM size, one whose configuration has no word, one whose tier's packed file is not in
    OUT/pack (run_tiers.sh pack moves it there once it matched), or one drafted with a configuration the file does not
    hold (its header's), is refused, as is a header packed_drafters refuses (one not as words gives it). So is a
    speed-header.txt there (OUT's, or a real card's speed.<V>G's) that speed did not close: a run begun since the
    table (stopped, or running), its commit and date not the picks'."""
    try:
        cards = json.load(open(os.path.join(out, "cards.json")))
    except FileNotFoundError:
        sys.exit(f"{out}/cards.json: none (run_tiers.sh table writes it; speed and fit remove it)")
    for sub in ["speed"] + card_dirs(out):
        meta = out if sub == "speed" else os.path.join(out, sub)  # where speed wrote its header
        if os.path.exists(os.path.join(meta, "speed-header.txt")) and not finished(out, sub):
            sys.exit(f"{meta}/speed-header.txt: no closing header, a speed run there did not finish (or is running): "
                     "cards.json's picks are not of its commit (run speed to its end, then table)")
    if cards["incomplete"]:
        sys.exit("--manifest: a load that could change the picks not measured (fit) or not timed (speed) at the "
                 "ranking RAM size of card "
                 + ", ".join(map(card_label, cards["incomplete"])) + " (see the card table)")
    # the timing GPU's header, then each real card's that timed something (cards.json's gpus): every flyx commit and
    # date measured with
    stamps = []
    for d in [out] + [os.path.join(out, f"speed.{c}G") for c in sorted(cards["gpus"])]:
        try:
            head = open(os.path.join(d, "speed-header.txt")).readline()
        except OSError:
            continue
        stamp = re.match(r"# (\d{4}-\d\d-\d\d)T\S*, flyx (\S+),", head)
        if stamp:
            stamps.append(stamp.groups())
    commits = list(dict.fromkeys(c for _, c in stamps))
    rams = [int(r) for r in cards["rams"]]
    entries = []
    missing = sorted({card_size(c) for c in cards["cards"]} - set(mib))
    if missing:
        sys.exit("--mib names no card_mib for " + ", ".join(f"{v} GB" for v in missing))
    for c, picks in cards["cards"].items():
        entry = {"vram_gb": card_size(c), "card_mib": mib[card_size(c)], "headless": c.endswith("h")}
        for key, names in (("quality", ("quality", "both")), ("long_context", ("long context", "both"))):
            p = next((p for p in picks if p["pick"] in names), None)
            if p is None:
                continue
            if p["tier"] not in files:
                sys.exit(f"{p['tier']}: no .flyx file named for it")
            if p["drafter"] not in words:
                sys.exit(f"{p['drafter']}: no --drafter word for it (--words NAME=WORD; plain decoding's is none)")
            packed = packed_drafters(out, files[p["tier"]], words)
            if packed is None:
                sys.exit(f"{p['tier']}: not packed (no pack/{files[p['tier']]}: run_tiers.sh pack puts it there once "
                         f"it matched), and {card_label(c)} GB picks it")
            if words[p["drafter"]] != "none" and p["drafter"] not in packed[1]:
                sys.exit(f"{card_label(c)} GB, {p['tier']}: drafted with {p['drafter']}, which its packed file "
                         f"does not hold ({', '.join(packed[1]) or 'none'})")
            unmeasured = [r for r in rams if p["ctx"].get(str(r)) is None]  # skipped, or no record of it
            if unmeasured:  # 0 would say it does not load there
                sys.exit(f"{card_label(c)} GB, {p['tier']}: not measured at RAM " + ", ".join(map(str, unmeasured))
                         + " GB (fit skipped it, or has no record of it)")
            entry[key] = {"file": files[p["tier"]], "drafter": words[p["drafter"]],
                          "tok_s": p["tok_s"], "tok_s_card": p["tok_s_card"],
                          "ctx": {str(r): p["ctx"][str(r)] for r in rams}}
        if "quality" in entry or "long_context" in entry:
            entries.append(entry)
    entries.sort(key=lambda e: (e["vram_gb"], e["headless"]))
    doc = {"format": 1, "model": cards["model"],
           "measured": {"flyx": ", ".join(commits) or "unknown", "date": max((d for d, _ in stamps), default="unknown"),
                        "min_ctx": cards["min_ctx"], "vram_others_gib": others, "gpus": cards["gpus"],
                        "timing_gpu": cards["timing_gpu"]},
           "rams": rams}
    if smaller:
        doc["smaller"] = smaller
    doc["cards"] = entries
    print(json.dumps(doc, indent=1))
    named = sorted({p["file"] for e in entries for p in (e.get("quality"), e.get("long_context")) if p})
    print("the files it names (publish them beside it): " + " ".join(named), file=sys.stderr)
    return 0


def main(argv):
    if argv[0] == "--fit":
        out, rest, opts = argv[1], argv[2:], {}
        while rest and rest[0] in ("--cards", "--ram", "--rank-ram", "--min-ctx", "--max-kl", "--min-tok-s",
                                   "--choosers", "--files", "--model", "--json", "--ppl-basis"):
            opts[rest[0]], rest = rest[1], rest[2:]
        sep = rest.index("--")
        rams = opts["--ram"].split()
        return fit(out, rest[:sep], rest[sep + 1:], opts["--cards"].split(), rams, opts.get("--rank-ram", rams[0]),
                   int(opts.get("--min-ctx", 32768)), float(opts["--max-kl"]) if "--max-kl" in opts else None,
                   opts.get("--choosers", "").split(), opts.get("--model", ""), opts.get("--json"),
                   opts.get("--ppl-basis", ""), float(opts["--min-tok-s"]) if "--min-tok-s" in opts else None,
                   opts.get("--files", "").split())
    if argv[0] == "--recommended":
        sep = argv.index("--")
        return recommended(argv[1], argv[2], [tuple(x.split("=", 1)) for x in argv[3:sep]], argv[sep + 1:])
    if argv[0] == "--order":
        out, tier, rest, opts = argv[1], argv[2], argv[3:], {}
        while rest and rest[0] in ("--choosers", "--files"):
            opts[rest[0]], rest = rest[1], rest[2:]
        print(" ".join(order(out, tier, rest[rest.index("--") + 1:], opts.get("--choosers", "").split(),
                             opts.get("--files", "").split())))
        return 0
    if argv[0] == "--cards":
        return cards_table(argv[1:])
    if argv[0] == "--manifest":
        out, rest, opts = argv[1], argv[2:], {}
        while rest and rest[0] in ("--mib", "--others", "--smaller", "--words"):
            opts[rest[0]], rest = rest[1], rest[2:]
        mib = {int(v): int(m) for v, m in (x.split("=") for x in opts["--mib"].split())}
        files = dict(x.split("=", 1) for x in rest[rest.index("--") + 1:])
        words = dict(x.split("=", 1) for x in opts.get("--words", "").split())
        return manifest(out, mib, float(opts.get("--others", 0)), opts.get("--smaller"), files, words)
    if argv[0] == "--drafted":  # run_tiers.sh pack: exit 0 where LOG.err (and LOG.rounds) drafted with the word
        return 0 if drafted_with(open(argv[1], errors="replace").read(), argv[2], proposed(argv[1])) else 1
    if argv[0] in ("--verify", "--pick-flags"):
        if argv[4:5] != ["--words"] or argv[6:7] != ["--policy"]:
            sys.exit(f"usage: tiers_table.py {argv[0]} OUT CARD RAM --words \"NAME=WORD ...\" --policy "
                     "\"min_ctx=N min_tok_s=X max_kl=Y\" " + ("TIER" if argv[0] == "--pick-flags" else "TIER=FILE..."))
        words = dict(x.split("=", 1) for x in argv[5].split())
        policy = dict(x.split("=", 1) for x in argv[7].split())
        if argv[0] == "--pick-flags":
            print(pick_flags(argv[1], argv[2], argv[3], policy, argv[8], words))
            return 0
        if not all("=" in x for x in argv[8:]):
            sys.exit("--verify: TIER=FILE, each tier with its packed file's name in OUT/pack")
        return verify(argv[1], argv[2], argv[3], policy, dict(x.split("=", 1) for x in argv[8:]), words)
    out = argv[0]
    sep = argv.index("--")
    tiers, drafters = argv[1:sep], argv[sep + 1:]
    sizes = {}
    if os.path.exists(os.path.join(out, "sizes.tsv")):
        for line in open(os.path.join(out, "sizes.tsv")):
            t, s = line.split()
            sizes[t] = int(s) / 1e9
    mismatched = mismatches(out)  # the timing GPU's and every real card's, as --fit excludes them
    drafted = [d for d in drafters if d != "plain"]
    if not finished(out):
        print(f"warning: {out}/speed-header.txt has no closing header: speed did not finish (or did not run) there, "
              "and none of its timings counts", file=sys.stderr)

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
