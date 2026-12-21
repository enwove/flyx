# Choosing a model's tiers and drafters

How to measure one model's quantization tiers (GGUF files from the Hub) against its speculative drafters, choose the
tiers to offer for every graphics card, pack them into `.flyx` files and check those on a real card. The output is a
results report and one packed file per tier offered, with the manifest `flyx run` picks among them by. People decide
what ships and what is uploaded; this procedure measures, recommends and packs.

`run_tiers.sh` runs each phase (its header lists them), `tiers_table.py` makes the tables and the picks,
`setup_box.sh` prepares a rented machine, and `models/` holds one configuration per model.

## 1. Choose the candidates

Copy `models/qwen38-27b.sh` to `models/<model>.sh` and name in it:

- **`TIERS`**: the popular GGUF quantizations of every publisher (the Hub API gives downloads per repository), at least
  one per card size the model targets. Files of one nominal size differ between publishers in quality and speed.
- **`REF_REPO`, `REF_FILES`**: the unquantized weights, the reference for KL.
- **`DRAFTERS`**: `plain` first, then the model's MTP layer and every drafter published for it that flyx runs
  ([models](../../docs/models.md), and `drafters.json` in `Enwove/flyx-drafters`). A packed file records drafters by
  name, so a chooser (`auto`, `all`) is only there to compare with.
- **`ONEOFF`**: files flyx may not read correctly (an unusual quantization, a rotated basis): one prompt each, the text
  kept for reading.

Show the list to the person before renting machines when the choice is not obvious.

## 2. Machines

Linux with the CUDA 13 toolkit; `setup_box.sh` builds flyx at the commit to measure (record it in `FLYX_COMMIT`).

- **Timing**: the GPU the tiers are for. Speeds compare only within one GPU and driver.
- **KL**: a GPU that holds the reference (an unquantized 27B is 55 GB).
- **A real card of each size** the tiers are offered for (step 5).

Rented machines bill until they are destroyed: destroy each one as soon as its phase is done and its `$OUT` is copied
home, and when the work stops for any reason, then check that none is left running. Keep a log of both.

## 3. Measure

```
# timing machine
bash bench/tiers/run_tiers.sh fetch  bench/tiers/models/<model>.sh tiers drafters oneoff
bash bench/tiers/run_tiers.sh oneoff bench/tiers/models/<model>.sh
bash bench/tiers/run_tiers.sh speed  bench/tiers/models/<model>.sh
bash bench/tiers/run_tiers.sh fit    bench/tiers/models/<model>.sh
# KL machine
bash bench/tiers/run_tiers.sh fetch  bench/tiers/models/<model>.sh ref tiers
bash bench/tiers/run_tiers.sh kl     bench/tiers/models/<model>.sh
# anywhere, the machines' OUT directories copied into one
OUT=<merged> bash bench/tiers/run_tiers.sh table bench/tiers/models/<model>.sh > table.md
```

`speed` is tiers x drafters x 4 workloads x `REPS` runs: start it with `nohup` and check on it. A phase starts over, so
measure every tier to report in one run of it, or give it another `OUT`.

## 4. Check before concluding

- **`speed/mismatches.txt` must be empty.** A drafted text that differs from plain decoding's is a flyx bug: report it
  with the tier, drafter and workload. That configuration is offered on no card.
- **`speed/failures.txt`, and every tier that does not load**: read the log. A tier that fails, or runs much slower than
  another publisher's file of the same size, is usually a flyx gap: compare `flyx run -v`'s `weights ... GB on the GPU`
  with the file's size.
- **`oneoff/`**: read the texts. Fluent nonsense with exit status 0 is a file flyx reads wrongly.
- A median gap below about 2% between two drafters is a tie: say so instead of ranking them.

Report flyx bugs as issues or fixes of their own, and measure again with the fix.

## 5. Fit the tiers to graphics cards

`fit` loads every tier with every drafter (`--ctx max`) as on each card of `VRAM_SIZES` in a machine of each of
`RAM_SIZES`, and records the context it gets:

- **the card**: `--vram-reserve` holds back this GPU's memory beyond the card's, less `VRAM_OTHERS`, what a desktop and
  other programs hold. The headless rows (`<V>h`, "headless") hold back none of it: a card with no display;
- **the machine**: flyx gets half its RAM, for the layers it streams from there and the K/V (`host_ram.py`).

`table` then offers each card two tiers, ranked at `RANK_RAM`: the user chooses between quality and context.

| Pick | Tier |
|---|---|
| quality | the lowest KL that gets `MIN_CTX` tokens |
| long context | the lowest KL that gets the model's own context (`both` where it is the same tier) |
| no drafter | a tier of lower KL still that gets the model's own context only without a drafter: speed traded for quality, the user's choice to make |

A tier's drafter is the one with the longest context on the card, then the fastest; `MIN_TOK_S` and `MAX_KL` leave out
what is too slow or too far from the reference. `cards.json` holds the picks, and the table after them says why every
other configuration is none. A card with a load at `RANK_RAM` or a tier not measured offers nothing.

**Run `fit` and `speed` on a real card of each size too.** A larger GPU holding back memory is a first pass: flyx's own
runtime takes more memory there, and a card that streams layers from RAM decodes at its own speed. On the card, with a
copy of the configuration naming that `VRAM_SIZES` and the tiers near its memory:

```
bash bench/tiers/run_tiers.sh fit <config>
CARD=16  REPS=1 bash bench/tiers/run_tiers.sh speed <config>
CARD=16h REPS=1 bash bench/tiers/run_tiers.sh speed <config>
```

Copy `fit/<V>G.*`, `fit/<V>hG.*` and `speed.<V>G`, `speed.<V>hG` over the timing machine's. A speed marked `*` in the
table is the timing GPU's, for a card that was not timed. Time a card both ways: ranked on two GPUs' speeds, its two
rows do not compare.

Where a card is too small for the model, run the same for a smaller one (`models/qwen35-9b.sh`) and merge the tables,
the model to prefer first:

```
python3 bench/tiers/tiers_table.py cards out-27b/cards.json out-9b/cards.json out-4b/cards.json
```

KL ranks one model's tiers only. Models of one tokenizer name the same `PPL_BASIS` and are ranked against each other by
perplexity over the KL texts; without it the order given decides.

## 6. Pack the tiers offered

On the timing machine, with the KL machine's `kl/` and `cards.json` in its `$OUT`, for each tier of the card table:

```
bash bench/tiers/run_tiers.sh pack bench/tiers/models/<model>.sh <tier> [<drafter>...]
bash bench/tiers/run_tiers.sh manifest bench/tiers/models/<model>.sh
```

The file holds the GGUF's blocks byte for byte, its MTP layer, its drafters, and in its header the drafters' order with
the measurements behind it ([models](../../docs/models.md#packing-a-gguf-with-its-drafters)). The order, where none is
named, is the fastest drafter first, then the ones the cards' picks draft with. A file holds one block drafter (DFlash2,
DSpine, ...) beside MTP, the one the fastest card picking the tier drafts with.

`pack` runs the four workloads with the packed file, with its GGUF and without a drafter. The file moves to
`$OUT/pack/` once all three texts are equal and its drafts were its first drafter's; otherwise it stays with its logs in
`$OUT/pack/<tier>/` and the phase fails.

`manifest` writes `$OUT/pack/flyx-tiers.json`, which `flyx run <org>/<name>` picks the tier and drafter for the user's
card by ([models](../../docs/models.md#choosing-a-tier-by-the-card-flyx-tiersjson)); `SMALLER` names the repository for
a card too small. Publish the files it names on stderr first, then it beside them. Uploading is the people's decision:
give the files and their sizes in the report.

## 7. Check on a real card

On a real card of a size the table covers, as small as it offers the model on, with `cards.json` in `$OUT` and the
packed files in `$OUT/pack/`:

```
bash bench/tiers/run_tiers.sh verify bench/tiers/models/<model>.sh [<tier>...]
```

It loads each file as the manifest has flyx load it on that card, and compares its context, and the drafter its drafts
came from, with the card table's (`$OUT/verify/verify.md`). It fails on a difference: the card table then promises what
a user's card will not give. Report it with both logs (`fit/` and `verify/`).

## 8. Report

`results.md`: the flyx commit, the GPUs and drivers, the commands; `table.md` and what its columns mean; and

- which tiers to ship, each with its reason in numbers (size, KL, top-1, tok/s) against the others, and which not;
- per tier the drafters its file records, and the runner-up's gap;
- the card table, with the GPU each card was timed on, `verify.md`, and the cards that need a smaller model;
- the caveats: the texts and positions behind KL, the repetitions, the GPUs not measured.

Speed claims follow `AGENTS.md`: model, quantization, GPU, driver, workloads and exact command, every time.
