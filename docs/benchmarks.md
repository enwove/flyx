# Benchmarks

Each section is one model, each table one workload: a row for every GPU, a column for every engine. A cell is that
engine at its best on that GPU: llama.cpp and SGLang with the fastest settings found for them, flyx with `--auto` alone.

## 1. Qwen3.8-27B

### Coding with a 256K prompt

A prompt of 260,000 tokens of C++ source, then 512 new tokens of Python, greedy. Each cell is the time to the first
token, then the decode speed in tokens a second.

| GPU | flyx `--auto` | llama.cpp | SGLang |
|---|---:|---:|---:|
| RTX 5090 (32 GB) | TBD | TBD | TBD |
| RTX 4090 (24 GB) | TBD | TBD | TBD |
| RTX 3090 (24 GB) | TBD | TBD | TBD |
| RTX 5080 (16 GB) | TBD | TBD | TBD |
| RTX 4080 (16 GB) | TBD | TBD | TBD |
