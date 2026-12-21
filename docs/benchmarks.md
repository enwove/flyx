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
| RTX 5090 (32 GB) | **104 s, 139 tok/s** | 137 s, 38 tok/s | 114 s, 63 tok/s |
| RTX 4090 (24 GB) | 214 s, 102 tok/s | **182 s, 62 tok/s** | - |
| RTX 3090 (24 GB) | 529 s, 57 tok/s | **387 s, 15 tok/s** | - |
| RTX 5080 (16 GB) | **272 s, 121 tok/s** | 596 s, 3.4 tok/s | - |

## 2. Inkling-2-Mini

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens.

| GPU | flyx `--auto` | llama.cpp | SGLang |
|---|---:|---:|---:|
| RTX 5090 (32 GB) | **30 s, 237 tok/s** | 112 s, 122 tok/s | 41 s, 96 tok/s |
| RTX 4090 (24 GB) | **58 s, 140 tok/s** | 232 s, 62 tok/s | - |
| RTX 3090 (24 GB) | **123 s, 66 tok/s** | 362 s, 40 tok/s | - |
| RTX 5080 (16 GB) | **87 s, 73 tok/s** | 495 s, 27 tok/s | - |

## 3. Gemma 4 26B-A4B

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens.

| GPU | flyx `--auto` | llama.cpp | SGLang |
|---|---:|---:|---:|
| RTX 5090 (32 GB) | **45 s, 254 tok/s** | 63 s, 70 tok/s | 63 s, 107 tok/s |
| RTX 4090 (24 GB) | **61 s, 170 tok/s** | 66 s, 60 tok/s | 86 s, 106 tok/s |
| RTX 3090 (24 GB) | **149 s, 98 tok/s** | 146 s, 49 tok/s | 405 s, 34 tok/s |
| RTX 5080 (16 GB) | **89 s, 139 tok/s** | 162 s, 26 tok/s | - |

## How these were measured

Rented Linux machines with one GPU each, one request at a time, December 2026. Every answer was checked for the code
hidden in the middle of the prompt.

| GPU | Driver | Power limit |
|---|---|---:|
| RTX 5090 | 595.112.13 | 575 W |
| RTX 4090 | 595.112.13 | 450 W |
| RTX 3090 | 595.112.13 | 350 W |
| RTX 5080 | 580.65.06 | 325 W |

- **flyx**: built as its release package is, with CUDA 13.0.88 on Ubuntu 24.04. A model named by its Hugging Face
  repository brings its drafter along; the runs named both files.
- **llama.cpp**: commit `ca717f3`, built with CUDA 13.0.88 for each GPU; Inkling on the RTX 4090 ran the
  RTX 3090's build.
- **SGLang**: v1.0.1, its Docker image.

The request, for each model:

```sh
python bench/prompts/make_coding_prompt.py --flyx bin/flyx --model MODEL.gguf --tokens 260000 -o prompt.txt
python -c 'import json; print(json.dumps({"messages": [{"role": "user", "content": open("prompt.txt").read()}]}))' > prompt.jsonl
flyx bench MODEL.gguf --prompts prompt.jsonl -n 512 --ignore-eos --no-think --ctx 262144 --no-vision --json flyx.json
python bench/ab/server_bench.py flyx.json --api llamacpp --url http://127.0.0.1:8080 --json llamacpp.json
```

The last line sends the same tokens to a running llama.cpp server, or to SGLang's with `--api sglang`. The prompt is cut
from this repository's own source: for Qwen and Gemma as of commit `0bed322f7`, for Inkling of the same day.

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

### Settings of each cell

What flyx's `--auto` took:

| Model | GPU | K/V | Drafter |
|---|---|---|---|
| Qwen3.8-27B | RTX 5090 | FP8 | MTP |
| | RTX 4090, RTX 3090 | NVFP4 | MTP |
| | RTX 5080 | FP8 in host memory, read through a 2-bit copy on the GPU | MTP |
| Inkling-2-Mini | all | FP8 | DSpark |
| Gemma 4 26B-A4B | all | binary16 | MTP |

The fastest settings found for the others, and the next one behind them:

| Engine | Model | GPU | Fastest | Next |
|---|---|---|---|---|
| llama.cpp | Qwen3.8-27B | RTX 5090 | no drafter, `-ctk q8_0 -ctv q8_0 -ub 2048` | DFlash2, 7 tokens: 149 s, 97 tok/s |
| | | RTX 4090 | DFlash2, 7 tokens, `-ctk q4_0 -ctv q4_0`, all layers on the GPU | no drafter, `-ub 2048`: 173 s, 27 tok/s |
| | | RTX 3090 | no drafter, `-ctk q4_0 -ctv q4_0 -ub 2048`, all layers on the GPU | no drafter, `-ub 1024`: 427 s, 15 tok/s |
| | | RTX 5080 | MTP, 4 tokens, `-ctk q4_0 -ctv q4_0 -fitt 256` | the same with `-ub 2048`: 472 s, 1.6 tok/s |
| | Inkling-2-Mini | RTX 5090 | DSpark, 3 tokens, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | `-ub 2048`, all layers on the GPU: 112 s, 115 tok/s |
| | | RTX 4090 | no drafter, `-ctk q8_0 -ctv q8_0`, all layers on the GPU | `-ub 1024`, placed by its own fitting: 258 s, 55 tok/s |
| | | RTX 3090 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | `-ub 2048` without it: over 404 s |
| | | RTX 5080 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | DSpark, 3 tokens, `-ub 2048 -fitt 2600`: 1,052 s, 1.6 tok/s |
| | Gemma 4 26B-A4B | RTX 5090 | MTP, 4 tokens, `-ctk q8_0 -ctv q8_0 -ub 4096`, all layers on the GPU | no drafter: 64 s, 67 tok/s |
| | | RTX 4090 | as on the RTX 5090, `-ub 2048` | no drafter: 66 s, 45 tok/s |
| | | RTX 3090 | as on the RTX 5090 | `-ub 2048`: 157 s, 50 tok/s |
| | | RTX 5080 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | MTP, 4 tokens: 164 s, 13 tok/s |
| SGLang | Qwen3.8-27B | RTX 5090 | no drafter, `--kv-cache-dtype nvfp4`, `--chunked-prefill-size 4096` | `--chunked-prefill-size 2048`: 116 s, 63 tok/s |
| | Inkling-2-Mini | RTX 5090 | no drafter, `--chunked-prefill-size 1024` | none: DSpark and larger chunks run out of memory |
| | Gemma 4 26B-A4B | RTX 5090 | MTP, 4 steps, `--chunked-prefill-size 8192` | MTP, 3 steps: 64 s, 123 tok/s |
| | | RTX 4090 | MTP, 3 steps, `--kv-cache-dtype fp8_e4m3`, `--chunked-prefill-size 4096` | no drafter, `--chunked-prefill-size 8192`: 83 s, 46 tok/s |
| | | RTX 3090 | no drafter, binary16 K/V, `--chunked-prefill-size 2048` | none: this GPU has no FP8 for `--kv-cache-dtype fp8_e4m3` |

"All layers on the GPU" is `--fit off -ngl 999 -ngld 999`; elsewhere llama.cpp's own fitting places them. With
`--moe-cache-fit` it keeps the experts that do not fit in host memory, behind a cache of them on the GPU.

llama.cpp does part of Inkling's work on the CPU, so its speed there moves with the machine: with DSpark and `-ub 2048`,
one RTX 5090 took 112 s to the first token, beside a Ryzen 9 9950X, and another 221 s. The table has the faster one.

On the RTX 5090, SGLang's MTP and DFlash do not fit beside Qwen3.8-27B and this prompt. On the RTX 4090, the K/V it has
room for beside a 4-bit Qwen3.8-27B ends at 153,000 tokens.
