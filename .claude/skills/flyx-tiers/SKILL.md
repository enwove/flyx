---
name: flyx-tiers
description: Measure one model's quantization tiers (GGUF files from the Hub) against its speculative drafters in flyx (decode speed, size, VRAM, KL against the unquantized model, drafted text equal to plain decoding) and recommend which tiers to ship and which drafter each one drafts with. Use when asked to pick, compare, benchmark or re-measure a model's quantization tiers or drafters, or to choose what flyx should ship for a model.
---

# Choosing a model's tiers and drafters

The output is a results report: one table of every tier against every drafter, and a recommendation (which tiers
to ship, the drafter for each). People decide what ships from it; this skill measures and recommends.

The tools are in `bench/tiers/`: `run_tiers.sh` (phases `fetch`, `speed`, `oneoff`, `kl`, `table`), `tiers_table.py`,
`setup_box.sh`, and one configuration file per model in `bench/tiers/models/` (`qwen38-27b.sh` is the worked example).
Read `run_tiers.sh`'s header before the first run.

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
terminal. Copy each machine's `$OUT` home before destroying it.

## 4. Check before concluding

- **`mismatches.txt` must be empty.** A drafted run whose text differs from plain decoding is a flyx bug: stop,
  report it with the tier, drafter and workload, and do not recommend that configuration.
- **`failures.txt`, and every tier that did not load**: read the error. A tier that fails to load, or loads but
  runs much slower than another publisher's file of the same size, is usually a flyx gap, not the file's fault.
  Compare `flyx run -v`'s `weights ... GB on the GPU` with the file size: a tier held much larger than its file
  is being expanded on the device.
- **`ONEOFF` outputs**: read the text. Fluent nonsense with exit status 0 is a file flyx reads wrongly.
- Rep-to-rep spread: a median gap below about 2% between two drafters is a tie; say so instead of ranking them.

Report flyx bugs found this way as issues or fixes of their own; then measure the affected tiers again
with the fix, since their numbers before it are not the tier's.

## 5. Recommend

Write `results.md` with: the flyx commit, both GPUs and drivers, the commands above; the table from `table.md`;
what every column means; and the recommendation:

- per tier, the fastest drafter whose runs all matched plain decoding, and the runner-up with its gap;
- which tiers to ship: typically a default (best speed for a small KL cost), a quality tier, and a small-VRAM tier,
  each with the reason in numbers (size, KL, top-1, tok/s) against the others;
- tiers not to ship and why (worse on both quality and speed than another, or not loading correctly);
- the caveats: texts and positions behind KL, repetitions, one GPU.

Ship a drafter by name (`--drafter NAME`) rather than relying on the per-round chooser (`auto-df2` in the example
configuration) unless the chooser measured fastest: on Qwen3.8-27B it was 2-6% slower than forcing DFlash2.

Speed claims follow `AGENTS.md`: model, quantization, GPU, driver, workloads and exact command, every time.
