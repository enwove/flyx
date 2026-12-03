# Choosing a model's tiers and drafters

How to measure one model's quantization tiers (GGUF files from the Hub) against its speculative drafters, recommend
which tiers flyx ships and the drafters of each, choose for every graphics card size the tiers to offer, their drafters
and context, pack the tiers into `.flyx` files, and check them on a real card. The output is a results report (one table
of every tier against every drafter, one of every card size, and the recommendation) and one packed file per tier
offered, with the manifest flyx picks among them by. People decide what ships and what is uploaded; this procedure
measures, recommends and packs.

The tools are in this directory: `run_tiers.sh` (phases `fetch`, `speed`, `oneoff`, `kl`, `fit`, `table`, `pack`,
`manifest`, `verify`), `tiers_table.py`, `setup_box.sh`, and one configuration file per model in `models/`
(`qwen38-27b.sh` is the worked example). Read `run_tiers.sh`'s header before the first run.

## 1. Choose the candidates

- **Tiers.** List the model's GGUF quantizations on the Hub: every publisher, not only the usual one. Rank them by
  downloads (the Hub API gives downloads per repository, not per file, so a repository that holds every tier
  cannot be split) and keep the popular ones, at least one per VRAM class the model targets. Different publishers'
  files of the same nominal size differ in quality and in how flyx loads them, so measure the popular ones.
- **Reference.** The unquantized weights (BF16) for KL, as one GGUF (all its split parts).
- **Drafters.** The model's MTP layer (inside the GGUF, or a separate MTP file) and every drafter published for it
  that flyx runs (`docs/models.md`, and `Enwove/flyx-drafters`'s `drafters.json`). Always include `plain` first, and
  flyx's default (`auto`: bare `flyx run`), because that is what a user gets without a flag.
- Files flyx may not run correctly (an unusual quantization, a rotated basis) go in `ONEOFF`: one short prompt, the
  text kept for reading.

Write `bench/tiers/models/<model>.sh` by copying `qwen38-27b.sh`. Show the list to the person before renting
machines when the choice is not obvious.

## 2. Machines

Two GPUs, usually two rented machines, Linux with the CUDA 13 toolkit:

- **Timing**: the GPU the tiers are for (a consumer card such as an RTX 5090 for a 27B). Every tier, drafter and
  workload runs here; speed is only comparable within one GPU and driver.
- **KL**: one that holds the reference (an unquantized 27B is 55 GB, which needs a 96 GB card). Same GPU architecture
  as the timing GPU when possible.

On each, build flyx at the commit being measured (`setup_box.sh`, its header has the commands) and record the commit
in `FLYX_COMMIT`. On a machine of several GPUs, name the one measured in `CUDA_VISIBLE_DEVICES` (with
`CUDA_DEVICE_ORDER=PCI_BUS_ID`, or its `GPU-<UUID>`, so that it is the one `nvidia-smi` reads); the phases that run
flyx refuse to guess. Rented machines bill until they are destroyed: **destroy every machine as soon as its phase is
done, and when the work stops for any reason**, then check that none is left running. Keep a log of what was
created and destroyed.

## 3. Run

```
# timing machine
bash bench/tiers/run_tiers.sh fetch  bench/tiers/models/<model>.sh tiers drafters oneoff
bash bench/tiers/run_tiers.sh oneoff bench/tiers/models/<model>.sh
bash bench/tiers/run_tiers.sh speed  bench/tiers/models/<model>.sh
bash bench/tiers/run_tiers.sh fit    bench/tiers/models/<model>.sh
# KL machine
bash bench/tiers/run_tiers.sh fetch  bench/tiers/models/<model>.sh ref tiers
bash bench/tiers/run_tiers.sh kl     bench/tiers/models/<model>.sh
# locally, both machines' OUT merged into one directory
OUT=<merged> bash bench/tiers/run_tiers.sh table bench/tiers/models/<model>.sh > table.md
```

`speed` is tiers x drafters x 4 workloads x `REPS` runs of `flyx run` (Qwen3.8-27B on an RTX 5090: 38 minutes
for six tiers and seven configurations). Start it in the background (`nohup`) and check on it rather than holding a
terminal. Copy each machine's `$OUT` home before destroying it; keep the timing machine until the tiers to ship
are chosen and packed (step 7), or build flyx again on a new one for that.

## 4. Check before concluding

- **`mismatches.txt` must be empty.** A drafted run whose text differs from plain decoding is a flyx bug: stop,
  report it with the tier, drafter and workload, and do not recommend that configuration. A workload where no rep of
  plain decoding ran, or none of the drafter, is listed there too (`not compared`): its configuration is unverified.
  The table leaves a differing configuration out on every card; one not compared on a real card (step 6), only there,
  where a load that did not fit says nothing of a larger card.
- **`failures.txt`, and every tier that did not load**: read the error. A tier that fails to load, or loads but
  runs much slower than another publisher's file of the same size, is usually a flyx gap, not the file's fault.
  Compare `flyx run -v`'s `weights ... GB on the GPU` with the file size: a tier held much larger than its file
  is being expanded on the device.
- **`ONEOFF` outputs**: read the text. Fluent nonsense with exit status 0 is a file flyx reads wrongly.
- Rep-to-rep spread: a median gap below about 2% between two drafters is a tie; say so instead of ranking them.

Report flyx bugs found this way as issues or fixes of their own; then measure again with the fix, since the numbers
before it are not the tier's. `speed` starts over: it removes the earlier run's `speed/`, `failures.txt` and
`mismatches.txt` from `$OUT` (`kl/` stays; with `CARD`, step 6, its own `speed.<CARD>G/` alone), and `cards.json`, the
card table made of it (step 6; `fit` removes it too), so measure every tier to report in that run, or give it a fresh
`OUT` and keep the earlier one. It closes `speed-header.txt` with a second header once every run and its comparison
with plain decoding is done: a run stopped or failed part way has the first alone, and none of its timings counts (a
drafter's reps are compared after its last, so a stopped run's may not be), in the tables, `pack` and `manifest`
(which refuses while a `speed-header.txt` in `$OUT`, a card's too, is not closed); run it again. A rep that exited
non-zero (no `.ok` beside its log, a line in `failures.txt`) times nothing, whatever report it printed. Copy
`speed-header.txt` with `speed/` when merging machines.

## 5. Recommend

Write `results.md` with: the flyx commit, both GPUs and drivers, the commands above; the table from `table.md`;
what every column means; and the recommendation:

- per tier, the fastest drafter whose runs all matched plain decoding, the runner-up with its gap, and the drafters
  its file records (`tiers_table.py --order`, step 7);
- which tiers to ship: typically a default (best speed for a small KL cost), a quality tier, and a small-VRAM tier,
  each with the reason in numbers (size, KL, top-1, tok/s) against the others;
- tiers not to ship and why (worse on both quality and speed than another, or not loading correctly);
- the caveats: texts and positions behind KL, repetitions, one GPU;
- the card table (step 6).

Ship drafters by name (`--drafter NAME`): a packed file records those and not a chooser (`--drafter auto`, `all`, or
a per-round chooser such as `auto-df2`, which on Qwen3.8-27B was 2-6% slower than forcing DFlash2), nor `none`. Where
a chooser measured fastest, recommend the fastest named drafter and give its gap to the chooser.

Speed claims follow `AGENTS.md`: model, quantization, GPU, driver, workloads and exact command, every time.

## 6. Fit the tiers to graphics cards

People choose a model by their card, not by a quantization's name. `fit` loads every tier with every drafter as it
would load on each card of `VRAM_SIZES` (GB as sold; default 8, 12, 16, 20, 24, 32) in a machine of each of
`RAM_SIZES` (GiB; default 16, 32, 48, 64):

- the card: the GPU with `--vram-reserve` holding back all but the memory of the smallest card of that size
  (`card_mib`: an RTX 5070 Ti's 16,303 MiB for 16 GB), less `VRAM_OTHERS` (2.5 GiB, what Windows' desktop and other
  programs hold of a card). It also holds back what flyx keeps free of that card by default (`--vram-reserve auto`,
  the larger of 384 MiB and a 40th of the card, [`docs/server.md`](../../docs/server.md)), since an explicit
  `--vram-reserve` replaces that default and a load would otherwise get more of the card than `flyx run` gives a user.
  On a real card of that size it holds back `VRAM_OTHERS` and that default alone. With `HEADLESS=1` (the
  default) each card is loaded a second time holding back nothing (a Linux machine or a card no display uses: the
  `<V>hG` directories, "headless" rows; `table` then ranks each card's headless twin too, whether `fit` reached it or
  not);
- the machine: half its RAM for flyx, the other half for other programs. flyx's half holds the layers it streams
  from RAM and its K/V together: `--ram-reserve` keeps the rest of this machine's available memory free
  (`host_ram.py` reads it as flyx does, a container's cgroup limits included), and `--kv-ram` is left `auto`, so that
  the K/V takes what the streamed layers leave of it. An explicit `--kv-ram` would be granted beside the layers, and
  without `--ram-reserve` a 16 GiB row on a large machine would stream gigabytes of layers a 16 GiB machine has no room
  for. A RAM size of which this machine has not half available is skipped (an error reading its memory stops the
  phase instead), as is a card larger than the GPU's free memory, and every load of a tier whose file is missing: the
  tables say "not measured", not "does not load", as of a load with no record at all, one fit was stopped during (its
  log and no `.ok` or `.fail`, which fit writes once flyx has exited), one whose flyx was killed by a signal or failed
  after it had loaded (its log, no marker), or one that loaded with its log cut short (no context in it). A card
  missing one at `RANK_RAM` that could change its picks (a candidate of a tier whose KL is no higher than the
  long-context pick's, or any where it has none, unless a candidate of its tier measured there gets the model's own
  context and is faster on the card, or as fast and before it in `DRAFTERS`: it never outruns that one; of plain
  decoding, a drafter of its tier that passes there (slower than `MIN_TOK_S` too) getting that context: plain decoding
  is then no candidate and no "no drafter" row, however fast; of a tier no finished `speed` on the timing GPU ran, any
  within `MAX_KL`, measured too where it gets `MIN_CTX`: "not timed", as of a tier a card's `speed` began and did not
  finish) offers nothing, as does a card `fit` made no directory of (stopped or failed before it), and `manifest`
  refuses it, as it refuses a pick not measured at every RAM size.
  `speed` makes no directory of a tier whose file is missing, and a finished run's empty one (a card's included) is a
  tier it ran nothing of there, not one that failed; a finished run's tier none of whose runs decoded (out of memory)
  failed there, and is no tier not timed;
- the load: `flyx run --ctx max` with a short prompt. Its log says the context flyx gave the model, how much of it
  is on the GPU, whether flyx streamed some of the tier's layers from RAM to hold it (the layers kept on the GPU, in
  the tables), and whether flyx kept the drafter with 4-bit layers or dropped it to fit. Since flyx streams layers
  where the card cannot hold the context (`--gpu-layers`, #70), most tiers that load get the model's own context
  where there is RAM for it: what a larger tier costs on a small card is then speed more than context.

**Run it on a real card of each size**: a copy of the configuration with `VRAM_SIZES` that one size and its tiers
those near the card's memory, on a machine whose free RAM is at least half the largest RAM size, then the `fit/`
directories of every card copied into the timing machine's `$OUT`. A larger GPU holding back memory models a card's
memory but not what flyx's own runtime takes there, which grows with the GPU: on an RTX 5090 it held 1.31 GB where an
RTX 5070 Ti's held 0.45, and the 5090 modelling a 16 GB card gave Qwen3.8-27B UD-IQ3_XXS 20,480 tokens with MTP where
the 5070 Ti gave 262,144 (2026-11-30). Run on the timing GPU alone, `fit` is a first pass that says which tiers to
load on each real card. `table` then offers two tiers per card, ranked at `RANK_RAM` (32 GiB), because what a larger
tier costs is context, and which matters is the user's to choose:

- **quality:** the lowest KL of the tiers that get `MIN_CTX` tokens (32,768, below which flyx itself warns);
- **long context:** the lowest KL of the tiers that get the model's own context (one row when it is the same tier);
- both at `MIN_TOK_S` (100 tok/s) or faster on that card: a tier that streams so many layers that it decodes slower
  is not offered. It is a floor, not a share of the fastest tier's speed, which would leave out a larger tier for
  being larger (Qwen3.8-27B on a headless 16 GB card, 2026-11-30: UD-IQ4_XS 169 tok/s, UD-IQ3_S 227).
- **no drafter:** a tier of lower KL than the long-context one that gets the model's own context only decoding plainly
  (`--no-spec`: no drafter, no prompt lookup), where its drafters cost context: the user trades speed (about a third of
  the drafters' on Qwen3.8-27B) for quality at full context. That trade is the row's point, so `MIN_TOK_S` does not
  hold it back (its tok/s say what it costs), and it is given where no drafted tier passes `MIN_TOK_S` too; but not for
  a tier whose drafters get the model's own context, however slowly: drafting did not cost it.

A tier's drafter is the one with the longest context on that card, then the fastest: the drafters differ by a few
percent in speed, while one that does not fit costs context. Plain decoding, a chooser (`auto`: a packed file records
no chooser), a drafter whose text differed from plain decoding and one flyx dropped are no candidates; one flyx kept
with 4-bit layers is. `MAX_KL` in the configuration leaves out tiers above it. A second table gives every load's
context at each RAM size, and `$OUT/cards.json` the tiers offered.

A card where no tier gets `MIN_CTX` needs a smaller model: give it a configuration of its own (`MODEL` names it;
`models/qwen35-9b.sh` and `models/qwen35-4b.sh` serve the cards too small for Qwen3.8-27B), run the same phases for it,
and merge the models' tiers into one card table, the model to prefer first:

```
python3 bench/tiers/tiers_table.py --cards out-27b/cards.json out-9b/cards.json out-4b/cards.json
```

KL is against each model's own unquantized weights: it ranks one model's tiers, not one model against another. Where the
models share a tokenizer, `PPL_BASIS` (the same word in each configuration; run_tiers.sh adds the KL texts' hash and
`KL_TOKENS`) ranks them against each other by perplexity over the KL texts, which `kl` measures for every tier: each
model picks its own tiers by KL as above, and a card's quality tier is the lowest ppl of the models' quality picks
there, its long-context tier the lowest of their long-context picks (a pick without ppl, its `kl` not run, is refused).
Within a model ppl does not rank: neighbouring tiers differ by less than its noise (Qwen3.8-27B UD-Q4_K_M KL 0.0085, ppl
4.1435; UD-IQ4_XS KL 0.0133, ppl 4.1265). Qwen3.8-27B, Qwen3.5-9B and Qwen3.5-4B share one vocabulary and its merges
(the 27B's tokenizer adds audio tokens no text uses). Without one basis, a card's quality tier is the first model's that
offers one, and its long-context tier the first model's that gets that model's own context: which model a card gets past
the first is the order given and `MAX_KL` (set it in the larger model's configuration where its smallest tiers are too
far from it).

The speeds are the timing GPU's unless the card's own were measured. Measure them: a tier flyx streams layers of decodes
slower on that card whatever the prompt, and `MIN_TOK_S` reads the card's speed. Run `speed` on the real card with
`CARD=<V>` (and again with `CARD=<V>h` for its headless rows; `REPS=1` is enough; a `<V>` not in `VRAM_SIZES`, or a GPU
whose memory is not that card's within 1 GiB, is refused), which loads every configuration as `fit` loads that card
(`--ctx max`, the card's memory less flyx's default reserve and `VRAM_OTHERS` or nothing, half of `RANK_RAM` for flyx)
and writes all of it, its `mismatches.txt` and `speed-header.txt` too, to `$OUT/speed.<V>G/` or `$OUT/speed.<V>hG/` (a
timing run's `speed/` in the same `$OUT` stays). Copy those directories into the timing machine's `$OUT`, an earlier
copy removed first (`[ -d card-out/speed.16G ] && rm -rf OUT/speed.16G && cp -r card-out/speed.16G OUT/`: `cp` over one
would keep its stale reps); a configuration that did not run on a card that timed its tier gets no timing GPU's speed
there and is no candidate; the table gives that card's tok/s, marks the timing GPU's with `*`, and names the GPU each
card was timed on, its headless twin's apart (a size no consumer card has, such as 20 GB, is a workstation card's: say
so). Time both twins: where one has its own speeds and the other only the timing GPU's, the table warns, since the two
are then ranked on different speeds. A smaller card has less memory bandwidth: the order of the drafters mostly holds,
the tok/s do not. What a desktop holds is a fixed number, `VRAM_OTHERS`; the headless rows are the other end. A card's
two tiers are often a tier apart, and the long-context tier of one card the quality tier of the next smaller: the files
to publish are the distinct tiers of the table. One file serves every card it is offered on, its drafter too: it records
its drafters in order and flyx keeps the one with the longest context (step 7). In `results.md`, give the card table:
each card's tiers, their drafters and their context at each RAM size, and the cards that need a smaller model.

## 7. Pack the recommended tiers

On the timing machine, with the KL machine's `kl/` copied into its `$OUT` (the packed file records the KL beside the
speeds), pack each tier of the card table:

```
bash bench/tiers/run_tiers.sh pack bench/tiers/models/<model>.sh <tier> [<drafter>...]
```

A packed file records its drafters in order (the header's `"recommended"`: `"drafter": ["dflash2", "mtp"]`): flyx drafts
with the first while it gets the context asked, else loads the next and keeps the one with the longest context, of equal
ones the one with the most target layers on the GPU, then the earlier
([models](../../docs/models.md#packing-a-gguf-with-its-drafters)). With no drafter named, `pack` takes the measured
order (`tiers_table.py --order`): the fastest drafter that matched plain decoding, then each slower one only where it
held less peak VRAM than every one before it, since only that can give a card more context. So one file drafts with
DFlash2 on a 24 GB card and with MTP on a 16 GB one, and `fit`'s choice of a tier's drafter (the longest context, then
the fastest on the card) is mostly the one the file makes: of equal contexts, the drafter with more of the target's
layers on the GPU decodes faster on a card that streams the rest (Qwen3.8-27B UD-IQ4_XS on a headless 16 GB card at
256K: DSpine with 57 of its 64 layers there 115 tok/s, MTP with all of them 164), and of equal layers the earlier is the
faster on the timing GPU. Where a card's speeds are the timing GPU's (`*`, which streams nothing) or rank them
otherwise, the two can differ, and `verify` (step 8) says so. A file holds one block drafter (DFlash2, DSpine, ...:
`run_tiers.sh file_drafters`, by the `--drafter` word, an MTP GGUF of its own not one, nor llama.cpp's DSpark GGUF,
which a file holds beside one; flyx takes one a model) beside MTP: `fit` gives each tier the one the fastest card that
picks it drafts with (of cards as fast, the first in the table; where no card picks one, the timing GPU's fastest),
records it in `cards.json` (`"files"`), and picks every card's drafter among what the tier's file holds (a card with a
load not measured that could change that choice is incomplete); `--order` keeps that one, and every drafter a card's
pick of the tier drafts with (MTP too), whatever its speed and VRAM on the timing GPU, and refuses where it cannot (a
`cards.json` it cannot read, a drafter not timed there, a card's pick of another block drafter); `--manifest` refuses a
pick whose tier has no packed file in `$OUT/pack/`, or one drafted with a configuration the file does not hold (its own
header's), and a file whose header records a configuration under another `--drafter` word than the configuration's, or
is cut short. Qwen3.8-27B UD-IQ4_XS: DSpine, the 32 GB card's, and MTP; the 24 GB card then takes DSpine, 230 tok/s, not
DFlash2's 235.

It packs `$OUT/pack/unverified/<tier>/<file>.flyx` (beside its own logs, moved to `$OUT/pack/` once the pack has
decided; `flyx pack`: the GGUF's blocks byte for byte, its MTP layer, every drafter of the list, and in its header the
drafters with the measurements behind them, from `tiers_table.py --recommended`, each drafter's configuration among
them). Then it runs the four workloads three ways: the packed file naming no drafter, the GGUF with the first drafter
named (both with `--no-lookup`, so that the packed file's drafts are its drafter's and the two speeds compare), and the
packed file with `--no-spec`. **All three texts must be equal** (the packed file decodes what the GGUF does), and the
packed file's drafted run must log `the model file's recommended settings: drafter <first word>`, keep it (the timing
GPU gives every drafter the context asked: not dropped, no other of the file's taken), and draft (its rounds, `flyx run
--rounds`' file beside its log, as many as its report gives, giving that drafter's drafts: exact counts, where the
report's drafts/round reads 0.0 below 0.05; no other drafter's, none in a round of no drafter's, no round of prompt
lookup's), its last run's report and log alone counting (from the line `run_tiers.sh:
flyx run` that `pack` writes its log with: flyx prints no line every run starts with): equal greedy texts alone do not
show that it drafted. `FLYX_DRAFTER` is unset for every phase, since it would choose the drafter instead. A failure goes
to `$OUT/pack/mismatches.txt`, the phase exits non-zero, and the file stays in `unverified/<tier>/` until the tier's
next pack; once all match it moves to `$OUT/pack/` (a move that fails fails the phase, the file staying there), where
`manifest` and `verify` read it (a file packed with no drafter moves there at once), and a pack of the tier starts by
removing the one there. A pack or `verify` of a tier holds `$OUT/pack/.lock.<tier>` (`flock`, util-linux: the phase
refuses without it) until it exits, and refuses while another holds it: they would replace or read one another's files.
Its speeds are a check that the packed file drafts about as fast as the GGUF with the drafter named, not a measurement:
the table's numbers are.

A drafter must be one the configuration names with `--drafter WORD` (`dflash2`, `dspine`, `mtp`, ...); a chooser such as
`auto` has nothing to record. `pack` refuses where the timing GPU's `speed` did not finish (step 4). A tier's file is
named by its GGUF's (`.flyx` for `.gguf`): a configuration two of whose tiers would share one, letter case aside, is
refused by every phase. Copy `$OUT/pack/` home before destroying the machine (not `unverified/`: files whose texts
did not match). Uploading the files to the Hub is the people's decision: say where they are and their sizes in
`results.md`.

Then write the repository's manifest, `flyx-tiers.json`, for `flyx run <org>/<name>` to pick the tier for the user's
card (flyx reads it from a follow-up pull request on; until then a tier is named, `<org>/<name>:UD-IQ3_S`):

```
bash bench/tiers/run_tiers.sh manifest bench/tiers/models/<model>.sh
```

It writes `$OUT/pack/flyx-tiers.json` from `$OUT/cards.json`, and names on stderr the `.flyx` files it refers to:
publish them first, then it beside them at the repository's top (a manifest naming a file the repository does not hold
is refused whole). It refuses while a `speed-header.txt` in `$OUT` (the timing GPU's, a card's `speed.<V>G/`) is not
closed: a `speed` run begun since `table`, its commit not the picks'. Format 1:

| Field | Meaning |
|---|---|
| `format` | 1. |
| `model`, `measured` | What was measured: the flyx commits (the timing GPU's and every real card's), the date, `min_ctx`, `vram_others_gib`, the GPU each card was timed on (`16h`: a headless one) and the timing GPU. For the reader. |
| `rams` | The RAM sizes (GiB) fit loaded each card in, ascending. |
| `smaller` | Optional (`SMALLER` in the configuration): a smaller model's repository, for a card no entry suits. |
| `cards[]` | One entry a card of the table: `vram_gb` (its size as sold), `card_mib` (the smallest card of that size, `nvidia-smi`'s `memory.total`), `headless`, and its picks `quality` and `long_context` (both the same where the table has one row). |
| pick | `file` (the `.flyx` tier), `drafter` (its `--drafter` word; `none` where the pick is plain decoding, a tier no drafter runs on: measured with `--no-spec`, and flyx loads it so, no drafter and no prompt lookup), `tok_s` with `tok_s_card` (false: the timing GPU's, the card did not time it), and `ctx`: the context it gets at each of `rams` (a string key; `0`: it does not load). |

The "no drafter" rows are the table's alone: decoding plainly is the user's choice (`--no-spec`), not flyx's.

## 8. Check on a real card

`fit` loads the GGUFs with one drafter named; a packed file chooses its drafter as it loads (step 7). Before publishing,
load the packed files on a real card of a size the table covers, as small as it offers the larger model on (a 16 GB RTX
5070 Ti or 5080 for Qwen3.8-27B), with RAM of at least `RANK_RAM`: the card `fit` ran on, or one of its size. Copy
`$OUT` without its models to it (`cards.json` with it: run `table` first), fetch the tiers and drafters, pack the tiers
offered on that card there (or copy their `.flyx`), then:

```
bash bench/tiers/run_tiers.sh verify bench/tiers/models/<model>.sh [<tier>...]
```

It loads each packed file as `fit` loaded the tiers (`--ctx max`, `VRAM_OTHERS` held as `fit` held it, half of
`RANK_RAM` for flyx, no drafter named; a pick of plain decoding with `--no-spec`, as flyx loads a manifest's `none`, a
drafted one with `--no-lookup`, so that its drafts are the drafter's), on the card of `VRAM_SIZES` within 1 GiB of this
GPU's memory (none: it stops), and prints `$OUT/verify/verify.md`: per tier the card table offers on that card, the
drafter and context it offers it with (`cards.json`: its configuration, as the file's header records its own), and the
ones the file got here, where the load's last run (from `verify`'s line `run_tiers.sh: flyx run` on) must end with its
decode report (a report cut short after it is none, as is one a later load's lines follow) and its log, that run's
alone, and its rounds (`$OUT/verify/<tier>.rounds`, as many as its report gives) also say that it took the file's
drafters and drafted (as `pack` checks), or, for a pick of plain decoding, that it drafted nothing, its report giving
no drafts either. A `cards.json` ranked under another `RANK_RAM`,
`MIN_CTX`, `MIN_TOK_S` or `MAX_KL` than the config's, or one in which `fit` measured nothing of this card, is refused:
run `table` again. The file keeps its drafters by the context they get, then the target layers on the GPU, then its own
order; the table by the context, then the card's speeds (and `MIN_TOK_S`), so they can differ. A tier the table does
not offer there has nothing to check. A difference, a tier offered and not packed, or one the configuration does not
name exits non-zero: report it with both logs (`$OUT/fit/<card>G.<RAM>G/` and `$OUT/verify/`), since the card table
then promises what a user's card will not give. Give the table in `results.md` with the card, its driver and
memory.total.
