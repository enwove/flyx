# Benchmarks

Each section is one model, each table one workload: a row for every GPU, a column for every engine. A cell is that
engine at its best on that GPU. For llama.cpp and SGLang that is the fastest of the settings tried by hand
([below](#settings-of-each-cell)); flyx picks its own with `--auto`, which is on by default.

"Fastest" means the whole request done soonest: the wait for the first token, plus 512 new tokens at the decode speed.
The fastest engine of a row is in bold. A dash means the engine cannot hold the model and the prompt on that GPU.

## 1. Qwen3.8-27B

### Coding with a 256K prompt

A prompt of 260,000 tokens of C++ source, then 512 new tokens of Python, greedy. Each cell is the time to the first
token, then the decode speed in tokens a second.

| GPU | flyx `--auto` | llama.cpp | SGLang |
|---|---:|---:|---:|
| RTX 5090 (32 GB) | **72 s, 146 tok/s** | 134 s, 37 tok/s | 114 s, 63 tok/s |
| RTX 4090 (24 GB) | **158 s, 105 tok/s** | 181 s, 62 tok/s | - |
| RTX 3090 (24 GB) | **391 s, 55 tok/s** | 390 s, 15 tok/s | - |
| RTX 5080 (16 GB) | **197 s, 32 tok/s** | 334 s, 18 tok/s | - |

## 2. Inkling-2-Mini

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens.

| GPU | flyx `--auto` | llama.cpp | SGLang |
|---|---:|---:|---:|
| RTX 5090 (32 GB) | **32 s, 242 tok/s** | 243 s, 99 tok/s | 41 s, 96 tok/s |
| RTX 4090 (24 GB) | **58 s, 126 tok/s** | 231 s, 63 tok/s | - |
| RTX 3090 (24 GB) | **123 s, 65 tok/s** | 387 s, 41 tok/s | - |
| RTX 5080 (16 GB) | **72 s, 69 tok/s** | 339 s, 49 tok/s | - |

## 3. Gemma 4 26B-A4B

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens.

| GPU | flyx `--auto` | llama.cpp | SGLang |
|---|---:|---:|---:|
| RTX 5090 (32 GB) | **44 s, 224 tok/s** | 64 s, 68 tok/s | 63 s, 107 tok/s |
| RTX 4090 (24 GB) | **61 s, 164 tok/s** | 66 s, 61 tok/s | 86 s, 106 tok/s |
| RTX 3090 (24 GB) | 152 s, 92 tok/s | **146 s, 51 tok/s** | 405 s, 34 tok/s |
| RTX 5080 (16 GB) | **85 s, 145 tok/s** | 131 s, 50 tok/s | - |

## 4. Muse Glimmer 1.5 30B

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens.

| GPU | flyx `--auto` | llama.cpp | SGLang |
|---|---:|---:|---:|
| RTX 5090 (32 GB) | **50 s, 190 tok/s** | 67 s, 47 tok/s | 102 s, 202 tok/s |
| RTX 4090 (24 GB) | 129 s, 149 tok/s | **114 s, 110 tok/s** | 134 s, 39 tok/s |
| RTX 3090 (24 GB) | 304 s, 78 tok/s | **255 s, 38 tok/s** | 326 s, 38 tok/s |
| RTX 5080 (16 GB) | 180 s, 72 tok/s | **170 s, 95 tok/s** | - |

## How these were measured

Rented Linux machines with one GPU each, one request at a time, December 2026. flyx and llama.cpp ran back to back on
one machine for each GPU; SGLang, in its own image, on another with the same GPU. Every answer was checked for the code
hidden in the middle of the prompt.

| GPU | Driver | Power limit | CPU (the cores the container's quota gives it) |
|---|---|---:|---|
| RTX 5090 | 595.112.13 | 575 W | AMD EPYC 7V13 (28) |
| RTX 4090 | 595.112.13 | 450 W | AMD EPYC 7542 (11) |
| RTX 3090 | 595.112.13 | 350 W | AMD EPYC 7763 (32) |
| RTX 5080 | 580.65.06 | 325 W | AMD EPYC 7663 (24) |

- **flyx**: built as its release package is, with CUDA 13.5.79 on Ubuntu 24.04. A model named by its Hugging Face
  repository brings its drafter along; the runs named both files.
- **llama.cpp**: commit `ca717f3`, built with CUDA 13.0.88 for each GPU, with `-t` and `-tb` set to those cores.
- **SGLang**: v1.0.1, its Docker image; for Muse Glimmer, the image `lmsysorg/sglang:dev-muse-glimmer-15`.

The request, for each model:

```sh
python bench/prompts/make_coding_prompt.py --flyx bin/flyx --model MODEL.gguf --tokens 260000 -o prompt.txt
python -c 'import json; print(json.dumps({"messages": [{"role": "user", "content": open("prompt.txt").read()}]}))' > prompt.jsonl
flyx bench MODEL.gguf --prompts prompt.jsonl -n 512 --ignore-eos --no-think --ctx 262144 --no-vision --json flyx.json
python bench/ab/server_bench.py flyx.json --api llamacpp --url http://127.0.0.1:8080 --json llamacpp.json
```

The last line sends the same tokens to a running llama.cpp server, or to SGLang's with `--api sglang`. The prompt is cut
from this repository's own source as of commit `0bed322f7`.

### Model files

| Model | GPU | flyx and llama.cpp | SGLang |
|---|---|---|---|
| Qwen3.8-27B | RTX 5090 | flyx: `akopytko/Qwen3.8-27B-NVFP4-GGUF` NVFP4-MTP-N4_0; llama.cpp: `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | `RadixArk/Qwen3.8-27B-NVFP4` |
| | RTX 4090, RTX 3090 | `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | |
| | RTX 5080 | `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | |
| Inkling-2-Mini | RTX 5090 | `unsloth/Inkling-2-Mini-GGUF` UD-Q4_K_XL | `thinkingmachines/Inkling-2-Mini` |
| | RTX 4090, RTX 3090 | `unsloth/Inkling-2-Mini-GGUF` UD-Q4_K_XL | |
| | RTX 5080 | `unsloth/Inkling-2-Mini-GGUF` UD-IQ3_XXS | |
| Gemma 4 26B-A4B | RTX 5090 | `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | `nvidia/Gemma-4-26B-A4B-NVFP4` |
| | RTX 4090, RTX 3090 | `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | `dhruvil237/gemma-4-26B-A4B-it-W4A16` |
| | RTX 5080 | `unsloth/gemma-4-26B-A4B-it-GGUF` UD-IQ3_XXS | |
| Muse Glimmer 1.5 30B | RTX 5090 | `unsloth/Muse-Glimmer-1.5-30B-GGUF` NVFP4, drafter `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, drafter `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` |
| | RTX 4090, RTX 3090 | `meta-models/Muse-Glimmer-1.5-30B-GGUF` INT4-Q4_K, drafter `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` |
| | RTX 5080 | `unsloth/Muse-Glimmer-1.5-30B-GGUF` UD-IQ3_XXS, drafter `dflash-Muse-Glimmer-1.5-30B-Q4_K_M` | |

llama.cpp drafts Qwen3.8-27B with the MTP layers in its model file, or with `z-lab/Qwen3.8-27B-DFlash2-GGUF` (Q8_0 on
the RTX 5090, Q4_K_M on the others); Inkling-2-Mini with `dspark-Inkling-2-Mini-Q8_0` and Gemma 4 with
`MTP/mtp-gemma-4-26B-A4B-it-Q8_0`, each from its model's repository.

### Settings of each cell

What flyx's `--auto` took:

| Model | GPU | K/V | Drafter |
|---|---|---|---|
| Qwen3.8-27B | RTX 5090 | FP8 | MTP |
| | RTX 4090, RTX 3090, RTX 5080 | NVFP4 | MTP |
| Inkling-2-Mini | RTX 5090, RTX 4090, RTX 3090 | FP8 | DSpark |
| | RTX 5080 | FP8 | none: with DSpark, 700 MiB more crosses the link each round at the end of the context, and no measured rounds show that it pays |
| Gemma 4 26B-A4B | all | binary16 | MTP |
| Muse Glimmer 1.5 30B | all | NVFP4 | DFlash2, with draft trees |

The fastest settings found for the others, and the next one behind them:

| Engine | Model | GPU | Fastest | Next |
|---|---|---|---|---|
| llama.cpp | Qwen3.8-27B | RTX 5090 | no drafter, `-ctk q8_0 -ctv q8_0 -ub 2048` | DFlash2, 7 tokens: 149 s, 95 tok/s |
| | | RTX 4090 | DFlash2, 7 tokens, `-ctk q4_0 -ctv q4_0`, all layers on the GPU | no drafter, `-ub 2048`: 171 s, 26 tok/s |
| | | RTX 3090 | no drafter, `-ctk q4_0 -ctv q4_0 -ub 2048`, all layers on the GPU | `-ub 1024`: 408 s, 15 tok/s |
| | | RTX 5080 | MTP, 4 tokens, `-ctk q4_0 -ctv q4_0 -fitt 256` | the same with `-fitt 1024`: 361 s, 16 tok/s |
| | Inkling-2-Mini | RTX 5090 | DSpark, 3 tokens, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | no drafter, all layers on the GPU: 251 s, 86 tok/s |
| | | RTX 4090 | no drafter, `-ctk q8_0 -ctv q8_0`, all layers on the GPU | DSpark, 3 tokens, placed by its own fitting: 243 s, 78 tok/s |
| | | RTX 3090 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | all layers on the GPU: 389 s, 41 tok/s |
| | | RTX 5080 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | DSpark, 3 tokens, `-ub 2048 -fitt 2600`: 449 s, 22 tok/s |
| | Gemma 4 26B-A4B | RTX 5090 | no drafter, `-ctk q8_0 -ctv q8_0 -ub 4096`, all layers on the GPU | MTP, 4 tokens: 64 s, 66 tok/s |
| | | RTX 4090 | MTP, 4 tokens, `-ctk q8_0 -ctv q8_0 -ub 2048`, all layers on the GPU | no drafter: 66 s, 45 tok/s |
| | | RTX 3090 | MTP, 4 tokens, `-ctk q8_0 -ctv q8_0 -ub 4096`, all layers on the GPU | `-ub 2048`: 157 s, 50 tok/s |
| | | RTX 5080 | MTP, 4 tokens, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | no drafter: 141 s, 42 tok/s |
| | Muse Glimmer 1.5 30B | RTX 5090 | no drafter, `-ctk q8_0 -ctv q8_0 -ub 2048`, all layers on the GPU | binary16 K/V: 70 s, 66 tok/s |
| | | RTX 4090 | DFlash2, 7 tokens, binary16 K/V, all layers on the GPU | no drafter, `-ub 2048`: 110 s, 43 tok/s |
| | | RTX 3090 | no drafter, binary16 K/V, `-ub 2048`, all layers on the GPU | `-ctk q8_0 -ctv q8_0`, placed by its own fitting: 256 s, 21 tok/s |
| | | RTX 5080 | DFlash2, 7 tokens, `-ctk q4_0 -ctv q4_0` | no drafter, `-ub 2048`: 163 s, 30 tok/s |
| SGLang | Qwen3.8-27B | RTX 5090 | no drafter, `--kv-cache-dtype nvfp4`, `--chunked-prefill-size 4096` | `--chunked-prefill-size 2048`: 116 s, 63 tok/s |
| | Inkling-2-Mini | RTX 5090 | no drafter, `--chunked-prefill-size 1024` | none: DSpark and larger chunks run out of memory |
| | Gemma 4 26B-A4B | RTX 5090 | MTP, 4 steps, `--chunked-prefill-size 8192` | MTP, 3 steps: 64 s, 123 tok/s |
| | | RTX 4090 | MTP, 3 steps, `--kv-cache-dtype fp8_e4m3`, `--chunked-prefill-size 4096` | no drafter, `--chunked-prefill-size 8192`: 83 s, 46 tok/s |
| | | RTX 3090 | no drafter, binary16 K/V, `--chunked-prefill-size 2048` | none: with Gemma 4, its attention takes no `--kv-cache-dtype fp8_e4m3` on this GPU |
| | Muse Glimmer 1.5 30B | RTX 5090 | DFlash, 16 tokens, `--kv-cache-dtype fp8_e4m3`, `--mem-fraction-static 0.88`, `--chunked-prefill-size 6144` | no drafter, binary16 K/V, `--chunked-prefill-size 8192`: 100 s, 68 tok/s |
| | | RTX 4090 | no drafter, binary16 K/V, `--mem-fraction-static 0.93`, `--chunked-prefill-size 2048` | `--kv-cache-dtype fp8_e4m3`, `--mem-fraction-static 0.87`: 136 s, 42 tok/s |
| | | RTX 3090 | no drafter, `--kv-cache-dtype fp8_e4m3`, `--mem-fraction-static 0.85`, `--chunked-prefill-size 8192` | binary16 K/V, `--mem-fraction-static 0.93`, `--chunked-prefill-size 2048`: 328 s, 36 tok/s |

"All layers on the GPU" is `--fit off -ngl 999 -ngld 999`; elsewhere llama.cpp's own fitting places them. With
`--moe-cache-fit` it keeps the experts that do not fit in host memory, behind a cache of them on the GPU.

llama.cpp does part of Inkling's work on the CPU, so its times there move with the machine's CPU (in the table of
machines above).

On the RTX 5090, SGLang's MTP and DFlash do not fit beside Qwen3.8-27B and this prompt. On the RTX 4090, the K/V it has
room for beside a 4-bit Qwen3.8-27B ends at 153,000 tokens.

SGLang runs Muse Glimmer from its NVFP4 checkpoint (16.2 GiB); RTX 30 and 40 cards multiply its 4-bit weights in 16
bits. On 24 GB its DFlash drafter leaves room for 13,000 tokens of K/V, and on the RTX 5080 the weights alone do not fit.
