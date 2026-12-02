---
name: flyx-tiers
description: Measure one model's quantization tiers (GGUF files from the Hub) against its speculative drafters in flyx (decode speed, size, VRAM, KL against the unquantized model, drafted text equal to plain decoding) recommend which tiers to ship and which drafter each one drafts with, choose for every graphics card size, measured on a real card of it (with a desktop and headless), two tiers to offer (best quality with 32K of context, best quality with the full context, each at 100 tok/s or faster on that card; plain decoding where only it gets the full context at better quality), their drafters, speed and context at each RAM size, merging a smaller model's tiers by perplexity where the larger one does not fit, then pack those tiers into .flyx files (each with its drafters in order), write the flyx-tiers.json manifest flyx run picks a card's tier by, and check them on a real card. Use when asked to pick, compare, benchmark or re-measure a model's quantization tiers or drafters, to say what runs best on a given card, or to choose what flyx should ship for a model.
---

Follow `bench/tiers/README.md`: the procedure, step by step (candidates, machines, the commands, the checks before
concluding, the recommendation, fitting the tiers to cards, packing and the manifest, checking on a real card). Read it,
and `bench/tiers/run_tiers.sh`'s header, before the first run.
