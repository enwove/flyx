---
name: flyx-tiers
description: Measure one model's quantization tiers (GGUF files from the Hub) against its speculative drafters in flyx (decode speed, size, VRAM, KL against the unquantized model, drafted text equal to plain decoding) recommend which tiers to ship and which drafter each one drafts with, then pack those tiers into .flyx files. Use when asked to pick, compare, benchmark or re-measure a model's quantization tiers or drafters, or to choose what flyx should ship for a model.
---

Follow `bench/tiers/README.md`: the procedure, step by step (candidates, machines, the commands, the checks before
concluding, the recommendation, packing). Read it, and `bench/tiers/run_tiers.sh`'s header, before the first run.
