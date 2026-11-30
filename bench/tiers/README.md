# Choosing a model's tiers and drafters

How to measure one model's quantization tiers (GGUF files from the Hub) against its speculative drafters, recommend
which tiers flyx ships and the drafter for each, and pack them into `.flyx` files. The output is a results report (one
table of every tier against every drafter, and the recommendation) and one packed file per recommended tier. People
decide what ships and what is uploaded; this procedure measures, recommends and packs.

The tools are in this directory: `run_tiers.sh` (phases `fetch`, `speed`, `oneoff`, `kl`, `table`, `pack`),
`tiers_table.py`, `setup_box.sh`, and one configuration file per model in `models/` (`qwen38-27b.sh` is the worked
example). Read `run_tiers.sh`'s header before the first run.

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
in `FLYX_COMMIT`. Rented machines bill until they are destroyed: **destroy every machine as soon as its phase is
done, and when the work stops for any reason**, then check that none is left running. Keep a log of what was
created and destroyed.

## 3. Run

```
# timing machine
bash bench/tiers/run_tiers.sh fetch  bench/tiers/models/<model>.sh tiers drafters oneoff
bash bench/tiers/run_tiers.sh oneoff bench/tiers/models/<model>.sh
bash bench/tiers/run_tiers.sh speed  bench/tiers/models/<model>.sh
# KL machine
bash bench/tiers/run_tiers.sh fetch  bench/tiers/models/<model>.sh ref tiers
bash bench/tiers/run_tiers.sh kl     bench/tiers/models/<model>.sh
# locally, both machines' OUT merged into one directory
OUT=<merged> bash bench/tiers/run_tiers.sh table bench/tiers/models/<model>.sh > table.md
```

`speed` is tiers x drafters x 4 workloads x `REPS` runs of `flyx run` (Qwen3.8-27B on an RTX 5090: 38 minutes
for six tiers and seven configurations). Start it in the background (`nohup`) and check on it rather than holding a
terminal. Copy each machine's `$OUT` home before destroying it; keep the timing machine until the tiers to ship
are chosen and packed (step 6), or build flyx again on a new one for that.

## 4. Check before concluding

- **`mismatches.txt` must be empty.** A drafted run whose text differs from plain decoding is a flyx bug: stop,
  report it with the tier, drafter and workload, and do not recommend that configuration. A workload where no rep of
  plain decoding ran, or none of the drafter, is listed there too (`not compared`): its configuration is unverified.
- **`failures.txt`, and every tier that did not load**: read the error. A tier that fails to load, or loads but
  runs much slower than another publisher's file of the same size, is usually a flyx gap, not the file's fault.
  Compare `flyx run -v`'s `weights ... GB on the GPU` with the file size: a tier held much larger than its file
  is being expanded on the device.
- **`ONEOFF` outputs**: read the text. Fluent nonsense with exit status 0 is a file flyx reads wrongly.
- Rep-to-rep spread: a median gap below about 2% between two drafters is a tie; say so instead of ranking them.

Report flyx bugs found this way as issues or fixes of their own; then measure again with the fix, since the numbers
before it are not the tier's. `speed` starts over: it removes the earlier run's `speed/`, `failures.txt` and
`mismatches.txt` from `$OUT` (`kl/` stays), so measure every tier to report in that run, or give it a fresh `OUT` and
keep the earlier one.

## 5. Recommend

Write `results.md` with: the flyx commit, both GPUs and drivers, the commands above; the table from `table.md`;
what every column means; and the recommendation:

- per tier, the fastest drafter whose runs all matched plain decoding, and the runner-up with its gap;
- which tiers to ship: typically a default (best speed for a small KL cost), a quality tier, and a small-VRAM tier,
  each with the reason in numbers (size, KL, top-1, tok/s) against the others;
- tiers not to ship and why (worse on both quality and speed than another, or not loading correctly);
- the caveats: texts and positions behind KL, repetitions, one GPU.

Ship a drafter by name (`--drafter NAME`): a packed file records that and not a per-round chooser (`auto-df2` in
the example configuration), which on Qwen3.8-27B was 2-6% slower than forcing DFlash2. Where a chooser measured
fastest, recommend the fastest named drafter and give its gap to the chooser.

Speed claims follow `AGENTS.md`: model, quantization, GPU, driver, workloads and exact command, every time.

## 6. Pack the recommended tiers

On the timing machine, with the KL machine's `kl/` copied into its `$OUT` (the packed file records the KL beside the
speeds), pack each recommended tier with its drafter:

```
bash bench/tiers/run_tiers.sh pack bench/tiers/models/<model>.sh <tier> <drafter>
```

It writes `$OUT/pack/<tier>.json` (the drafter and the measurements behind it, from `tiers_table.py --recommended`)
and `$OUT/pack/<file>.flyx` (`flyx pack`: the GGUF's blocks byte for byte, its MTP layer, the drafter and that JSON as
the header's `"recommended"`; [models](../../docs/models.md#packing-a-gguf-with-its-drafters)). Then it runs the four
workloads three ways: the packed file with no flag, the GGUF with the drafter named, and the packed file with
`--no-spec`. **All three texts must be equal** (the packed file decodes what the GGUF does), and the packed file's
run with no flag must log `the model file's recommended settings: drafter <word>` and draft (drafts/round above 0):
equal greedy texts alone do not show that it drafted. `FLYX_DRAFTER` is unset for every phase, since it would choose
the drafter instead. A failure goes to `$OUT/pack/mismatches.txt` and the phase exits non-zero. Its speeds are a check
that the packed file drafts about as fast as the GGUF with the drafter named, not a measurement: the table's numbers
are.

The drafter must be one the configuration names with `--drafter WORD` (`dflash2`, `dspine`, `mtp`, ...); a chooser
such as `auto` has nothing to record. Copy `$OUT/pack/` home before destroying the machine. Uploading the files to the
Hub is the people's decision: say where they are and their sizes in `results.md`.
