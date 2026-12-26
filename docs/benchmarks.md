# Benchmarks

Each section is one model, each table one workload: a row for every GPU, a column for every engine. A cell is that
engine at its best on that GPU. For llama.cpp, SGLang and Basalt that is the fastest of the settings tried by hand
([below](#settings-of-each-cell)); flyx picks its own with `--auto`, which is on by default, at either of its levels
([models.md](models.md#automatic-settings---auto)): `default` loses precision only where it was measured to cost
nothing noticeable on that model at that length, `aggressive` also where it costs a little (a KL of at most 0.03).
Where both levels take the same setup, the two flyx cells are one measurement.

"Fastest" means the whole request done soonest: the wait for the first token, plus 512 new tokens at the decode speed.
The fastest engine of a row is in bold. A dash means the engine cannot hold the model and the prompt on that GPU.
Basalt runs only on Blackwell GPUs (sm_120), so it has a dash on the RTX 4090 and RTX 3090.

## 1. Qwen3.8-27B

### Coding with a 256K prompt

A prompt of 260,000 tokens of C++ source, then 512 new tokens of Python, greedy. Each cell is the time to the first
token, then the decode speed in tokens a second.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **45 s, 245 tok/s** | **45 s, 245 tok/s** | 132 s, 38 tok/s | 114 s, 63 tok/s | 49 s, 180 tok/s |
| RTX 4090 (24 GB) | **165 s, 104 tok/s** | **165 s, 104 tok/s** | 181 s, 62 tok/s | - | - |
| RTX 3090 (24 GB) | **384 s, 55 tok/s** | **384 s, 55 tok/s** | 386 s, 15 tok/s | - | - |
| RTX 5080 (16 GB) | 187 s, 44 tok/s | **186 s, 129 tok/s** | 334 s, 18 tok/s | - | - |

<details>
<summary>The llama.cpp, SGLang and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 13 -tb 13 -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 11 -tb 11 -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ctk q4_0 -ctv q4_0 --fit off -ngl 999 -ngld 999 \
  -md Qwen3.8-27B-DFlash2-Q4_K_M.gguf -ctkd q4_0 -ctvd q4_0 --spec-type draft-dflash2 --spec-draft-n-max 7

# llama.cpp, RTX 3090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 32 -tb 32 -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ctk q4_0 -ctv q4_0 -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 5080
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 24 -tb 24 -m Qwen3.8-27B-UD-IQ3_XXS.gguf \
  -ctk q4_0 -ctv q4_0 -fitt 256 -ctkd q4_0 -ctvd q4_0 --spec-type draft-mtp --spec-draft-n-max 4

# SGLang, RTX 5090
python3 -m sglang.launch_server --model-path RadixArk/Qwen3.8-27B-NVFP4 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 --disable-radix-cache \
  --mamba-ssm-dtype bfloat16 --max-total-tokens 261200 \
  --kv-cache-dtype nvfp4 --attention-backend trtllm_mha --prefill-kv-cache-dequant-dtype fp8_e4m3 \
  --mem-fraction-static 0.93 --chunked-prefill-size 4096

# Basalt, RTX 5090
basalt --serve --model Qwen3.8-27B-QUASAR-NVFP4.basalt --max-context 262144 --kv int8
```

</details>

## 2. Qwen4-35B-A3B

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **7 s, 829 tok/s** | **7 s, 829 tok/s** | 44 s, 146 tok/s | 13 s, 431 tok/s | 8 s, 857 tok/s |
| RTX 4090 (24 GB) | **21 s, 384 tok/s** | **21 s, 384 tok/s** | 58 s, 104 tok/s | - | - |
| RTX 3090 (24 GB) | **41 s, 272 tok/s** | **41 s, 272 tok/s** | 91 s, 75 tok/s | - | - |
| RTX 5080 (16 GB) | **21 s, 314 tok/s** | **21 s, 314 tok/s** | 66 s, 92 tok/s | - | 23 s, 170 tok/s |

<details>
<summary>The llama.cpp, SGLang and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 13 -tb 13 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 6 -tb 6 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 3090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 32 -tb 32 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 5080
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 24 -tb 24 -m Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# SGLang, RTX 5090
python3 -m sglang.launch_server --model-path RadixArk/Qwen4-35B-A3B-NVFP4 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 --disable-radix-cache \
  --max-total-tokens 261200 \
  --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --ple-offload-embedding --cuda-graph-backend-prefill disabled \
  --speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification \
  --mem-fraction-static 0.95 --chunked-prefill-size 2048

# Basalt, RTX 5090
basalt --serve --model Qwen4-35B-A3B-NVFP4.basalt --max-context 262144 --kv int8 --ple-io ram --drafter dflash2

# Basalt, RTX 5080
basalt --serve --model Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt --max-context 262144 --kv int8 --ple-io ram --drafter mtp
```

</details>

## 3. Inkling-2-Mini

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 29 s, 254 tok/s | **21 s, 257 tok/s** | 203 s, 101 tok/s | 41 s, 96 tok/s | 32 s, 259 tok/s |
| RTX 4090 (24 GB) | 60 s, 127 tok/s | **46 s, 135 tok/s** | 188 s, 67 tok/s | - | - |
| RTX 3090 (24 GB) | **124 s, 66 tok/s** | **124 s, 66 tok/s** | 358 s, 41 tok/s | - | - |
| RTX 5080 (16 GB) | 62 s, 69 tok/s | **43 s, 68 tok/s** | 339 s, 49 tok/s | - | 61 s, 51 tok/s |

<details>
<summary>The llama.cpp, SGLang and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 13 -tb 13 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit \
  -md dspark-Inkling-2-Mini-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-dspark --spec-draft-n-max 3

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 6 -tb 6 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 3090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 32 -tb 32 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 5080
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 24 -tb 24 -m Inkling-2-Mini-UD-IQ3_XXS.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# SGLang, RTX 5090
SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 \
SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 \
python3 -m sglang.launch_server --model-path thinkingmachines/Inkling-2-Mini \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 --disable-radix-cache \
  --dtype bfloat16 --attention-backend fa4 --page-size 128 \
  --swa-full-tokens-ratio 0.02 --max-total-tokens 261200 --mem-fraction-static 0.95 --chunked-prefill-size 1024

# Basalt, RTX 5090
basalt --serve --model Inkling-2-Mini-NVFP4-MX8.basalt --max-context 262144 --kv fp8

# Basalt, RTX 5080
basalt --serve --model Inkling-2-Mini-NVFP4-MX8.basalt --max-context 262144 --kv fp8 --spec 1
```

</details>

## 4. Gemma 4 26B-A4B

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **44 s, 283 tok/s** | **44 s, 283 tok/s** | 62 s, 74 tok/s | 63 s, 107 tok/s | 66 s, 100 tok/s |
| RTX 4090 (24 GB) | **62 s, 188 tok/s** | **62 s, 188 tok/s** | 68 s, 75 tok/s | 86 s, 106 tok/s | - |
| RTX 3090 (24 GB) | **148 s, 137 tok/s** | **148 s, 137 tok/s** | 152 s, 51 tok/s | 405 s, 34 tok/s | - |
| RTX 5080 (16 GB) | **85 s, 145 tok/s** | **85 s, 145 tok/s** | 131 s, 50 tok/s | - | 122 s, 56 tok/s |

<details>
<summary>The llama.cpp, SGLang and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 13 -tb 13 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 --fit off -ngl 999 -ngld 999 \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 6 -tb 6 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999 \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 3090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 28 -tb 28 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 --fit off -ngl 999 -ngld 999 \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 5080
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 24 -tb 24 -m gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# SGLang, RTX 5090
python3 -m sglang.launch_server --model-path nvidia/Gemma-4-26B-A4B-NVFP4 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 --disable-radix-cache \
  --max-total-tokens 261200 \
  --moe-runner-backend flashinfer_cutlass --speculative-moe-runner-backend flashinfer_cutlass \
  --speculative-algorithm NEXTN --speculative-draft-model-path google/gemma-4-26B-A4B-it-assistant \
  --speculative-num-steps 4 --speculative-num-draft-tokens 5 --speculative-eagle-topk 1 \
  --mem-fraction-static 0.9 --chunked-prefill-size 8192

# SGLang, RTX 4090
python3 -m sglang.launch_server --model-path dhruvil237/gemma-4-26B-A4B-it-W4A16 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 --disable-radix-cache \
  --max-total-tokens 261200 \
  --kv-cache-dtype fp8_e4m3 --disable-prefill-cuda-graph --swa-full-tokens-ratio 0.02 \
  --speculative-algorithm NEXTN --speculative-draft-model-path google/gemma-4-26B-A4B-it-assistant \
  --speculative-num-steps 3 --speculative-num-draft-tokens 4 --speculative-eagle-topk 1 \
  --mem-fraction-static 0.95 --chunked-prefill-size 4096

# SGLang, RTX 3090
python3 -m sglang.launch_server --model-path dhruvil237/gemma-4-26B-A4B-it-W4A16 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 --disable-radix-cache \
  --max-total-tokens 261200 \
  --disable-prefill-cuda-graph --swa-full-tokens-ratio 0.02 \
  --mem-fraction-static 0.98 --chunked-prefill-size 2048

# Basalt, RTX 5090
basalt --serve --model Gemma-4-26B-A4B-it-NVFP4-F8.basalt --max-context 262144 --kv fp8 --suffix-draft 0

# Basalt, RTX 5080
basalt --serve --model Gemma-4-26B-A4B-it-NVFP4-F8.basalt --max-context 262144 --kv fp8
```

</details>

## 5. Muse Glimmer 1.5 30B

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **49 s, 200 tok/s** | **49 s, 200 tok/s** | 65 s, 69 tok/s | 102 s, 202 tok/s | 57 s, 156 tok/s |
| RTX 4090 (24 GB) | **113 s, 121 tok/s** | **113 s, 121 tok/s** | 115 s, 114 tok/s | 134 s, 39 tok/s | - |
| RTX 3090 (24 GB) | **253 s, 69 tok/s** | **253 s, 69 tok/s** | 252 s, 37 tok/s | 326 s, 38 tok/s | - |
| RTX 5080 (16 GB) | **138 s, 48 tok/s** | **138 s, 48 tok/s** | 170 s, 95 tok/s | - | - |

<details>
<summary>The llama.cpp, SGLang and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 13 -tb 13 -m Muse-Glimmer-1.5-30B-NVFP4.gguf \
  -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 6 -tb 6 -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --fit off -ngl 999 -ngld 999 \
  -md dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -ctkd f16 -ctvd f16 --spec-type draft-dflash2 --spec-draft-n-max 7

# llama.cpp, RTX 3090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 32 -tb 32 -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 5080
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 24 -tb 24 -m Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
  -ctk q4_0 -ctv q4_0 \
  -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf -ctkd q4_0 -ctvd q4_0 --spec-type draft-dflash2 --spec-draft-n-max 7

# SGLang, RTX 5090
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
python3 -m sglang.launch_server --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 --disable-radix-cache \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm DFLASH --speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --speculative-draft-model-quantization modelopt_fp4 --speculative-draft-kv-cache-dtype bf16 \
  --speculative-num-draft-tokens 16 --mem-fraction-static 0.88 --chunked-prefill-size 6144

# SGLang, RTX 4090
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
python3 -m sglang.launch_server --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 --disable-radix-cache \
  --kv-cache-dtype bf16 \
  --mem-fraction-static 0.93 --chunked-prefill-size 2048

# SGLang, RTX 3090
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
python3 -m sglang.launch_server --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 --disable-radix-cache \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.85 --chunked-prefill-size 8192

# Basalt, RTX 5090
basalt --serve --model Muse-Glimmer-1.5-30B-NVFP4.basalt --max-context 262144 --kv int8
```

</details>

## 6. Mistral 5 Nano

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens. NemoChonk-Nano-95B-A7B's experts take 52 GB,
so on each of these GPUs most of them stay in host memory and cross the PCIe link as the rounds need them: copies from
host memory ran at 28.8 GB/s on the RTX 5090's machine, 18.5 GB/s on the RTX 4090's and 13.9 GB/s on the RTX 5080's.
It was not measured on an RTX 3090.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 28 s, 176 tok/s | 28 s, 176 tok/s | 135 s, 95 tok/s | - | **15 s, 294 tok/s** |
| RTX 4090 (24 GB) | **61 s, 75 tok/s** | **61 s, 75 tok/s** | 205 s, 48 tok/s | - | - |
| RTX 5080 (16 GB) | 64 s, 37 tok/s | 64 s, 37 tok/s | 452 s, 29 tok/s | - | **29 s, 97 tok/s** |

<details>
<summary>The llama.cpp and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --jinja -t 14 -tb 14 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --moe-cache-fit

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --jinja -t 55 -tb 55 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 5080
llama-server -c 262144 -np 1 -fa on --jinja -t 13 -tb 13 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# Basalt, RTX 5090 and RTX 5080
basalt --serve --model Mistral-5-Nano-Preview-MXFP4.basalt --max-context 262144
```

</details>

## How these were measured

Rented Linux machines with one GPU each, one request at a time, December 2026. For each GPU, flyx, llama.cpp and,
where it has a number, Basalt ran back to back on one machine, but for the cells the table below puts on another
machine of that GPU; SGLang, in its own image, on yet another. Every answer was checked for the code hidden in the
middle of the prompt.

| GPU | Driver | Power limit | CPU (its container's CPU quota, rounded up) | Cells |
|---|---|---:|---|---|
| RTX 5090 | 595.112.13 | 575 W | AMD EPYC 7543 (13) | the others |
| RTX 5090 | 595.112.13 | 575 W | AMD Ryzen 9 9950X (14) | Qwen4-35B-A3B and Inkling-2-Mini: flyx, Basalt; Mistral 5 Nano |
| RTX 4090 | 595.112.13 | 450 W | AMD Ryzen 9 7950X (6) | the others |
| RTX 4090 | 595.112.13 | 450 W | AMD EPYC 7542 (11) | Qwen3.8-27B: llama.cpp |
| RTX 4090 | 595.112.13 | 450 W | Intel Xeon Gold 6133 (14) | Inkling-2-Mini: flyx |
| RTX 4090 | 595.112.13 | 450 W | AMD EPYC 75F3 (14) | Qwen4-35B-A3B: flyx |
| RTX 4090 | 595.112.13 | 450 W | AMD EPYC 7702 (55) | Mistral 5 Nano |
| RTX 3090 | 595.112.13 | 350 W | AMD EPYC 7H12 (32) | the others |
| RTX 3090 | 580.65.06 | 310 W | AMD EPYC 7C13 (28) | Gemma 4 26B-A4B: flyx, llama.cpp |
| RTX 3090 | 595.112.13 | 350 W | AMD EPYC 7H12 (32) | Qwen4-35B-A3B: flyx |
| RTX 5080 | 580.65.06 | 325 W | AMD EPYC 7663 (24) | the others |
| RTX 5080 | 580.65.06 | 325 W | AMD EPYC 7663 (24) | Qwen4-35B-A3B: llama.cpp; Gemma 4 26B-A4B: Basalt |
| RTX 5080 | 580.65.06 | 325 W | AMD EPYC 7663 (24) | Inkling-2-Mini: flyx, Basalt; Muse Glimmer 1.5 30B: flyx |
| RTX 5080 | 580.178.04 | 350 W | AMD EPYC 7663 (24) | Qwen3.8-27B: flyx; Qwen4-35B-A3B: flyx, Basalt |
| RTX 5080 | 620.70.06 | 360 W | AMD EPYC 7532 (13) | Mistral 5 Nano |

- **flyx**: built as its release package is, with CUDA 13.5.79 on Ubuntu 24.04, from this page's change as it stood on
  the day each cell ran (2026-12-21 to 2026-12-25; no single commit holds every cell). A model named by its Hugging Face
  repository brings its drafter along; the runs named both files, except Qwen3.8-27B on the RTX 4090, RTX 3090 and RTX
  5080 and Qwen4-35B-A3B on the RTX 5080, which ran from their model files alone (the files hold their MTP layers).
- **llama.cpp**: commit `ca717f3`, built with CUDA 13.0.88 for each GPU, with `-t` and `-tb` set to its machine's CPUs
  above.
- **SGLang**: v1.0.1, its Docker image; for Muse Glimmer, the image `lmsysorg/sglang:dev-muse-glimmer-15`.
- **Basalt**: v0.10.0, its release archive `basalt-v0.10.0-linux-x64.tar.gz`, run from the unpacked folder; for Mistral
  5 Nano, and for Qwen3.8-27B and Qwen4-35B-A3B on the RTX 5090, v0.11.0 (`basalt-v0.11.0-linux-x64.tar.gz`). Its server
  engine (`basalt --serve`, which reads requests on its standard input) got one short request first, then `GEN 512` with
  the token ids flyx sends for the same prompt (`flyx template MODEL.gguf prompt.jsonl --no-think` prints them); the
  times are those of its replies' arrival. None of its answers ended before 512 tokens.

The request, for each model:

```sh
python bench/prompts/make_coding_prompt.py --flyx bin/flyx --model MODEL.gguf --tokens 260000 -o prompt.txt
python -c 'import json; print(json.dumps({"messages": [{"role": "user", "content": open("prompt.txt").read()}]}))' > prompt.jsonl
flyx bench MODEL.gguf --shard PLE.gguf --drafter-file DRAFTER.gguf --prompts prompt.jsonl -n 512 --ignore-eos \
  --no-think --ctx 262144 --no-vision --json flyx.json
flyx bench MODEL.gguf --shard PLE.gguf --drafter-file DRAFTER.gguf --prompts prompt.jsonl -n 512 --ignore-eos \
  --no-think --ctx 262144 --no-vision --auto aggressive --json flyx-aggressive.json
python bench/ab/server_bench.py flyx.json --api llamacpp --url http://127.0.0.1:8080 --json llamacpp.json
```

`DRAFTER.gguf` is the drafter the [model files](#model-files) below name (for Inkling-2-Mini and Gemma 4, the one
llama.cpp drafts with), left out where a cell ran from its model file alone, and `PLE.gguf` the `ple-` file that table
names, left out where it names none. The last line sends the same tokens to a running llama.cpp server, or to SGLang's
with `--api sglang`. The prompt is cut from this repository's own source as of commit `0bed322f7`.

### Model files

| Model | GPU | flyx and llama.cpp | SGLang | Basalt |
|---|---|---|---|---|
| Qwen3.8-27B | RTX 5090 | flyx: `akopytko/Qwen3.8-27B-NVFP4-GGUF` NVFP4-MTP-N4_0, drafter `Qwen3.8-27B-DFlash2-Q8_0` from `z-lab/Qwen3.8-27B-DFlash2-GGUF`; llama.cpp: `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | `RadixArk/Qwen3.8-27B-NVFP4` | `jesdga/Qwen3.8-27B-Basalt` QUASAR-NVFP4 |
| | RTX 4090, RTX 3090 | `unsloth/Qwen3.8-27B-GGUF` UD-Q4_K_XL | | |
| | RTX 5080 | `unsloth/Qwen3.8-27B-GGUF` UD-IQ3_XXS | | |
| Qwen4-35B-A3B | RTX 5090 | flyx: `noctem-alveare/Qwen4-35B-A3B-NVFP4-GGUF` NVFP4 with its `ple-` file, drafter `MTP/dflash-Qwen4-35B-A3B-Q8_0` from `unsloth/Qwen4-35B-A3B-GGUF`; llama.cpp: `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_XL | `RadixArk/Qwen4-35B-A3B-NVFP4`, drafter `RadixArk/Qwen4-35B-A3B-Dflash2` | `jesdga/Qwen4-35B-A3B-Basalt` NVFP4 |
| | RTX 4090, RTX 3090 | `unsloth/Qwen4-35B-A3B-GGUF` UD-Q4_K_XL, flyx's drafter `MTP/dflash-Qwen4-35B-A3B-Q4_K_M` | | |
| | RTX 5080 | `unsloth/Qwen4-35B-A3B-GGUF` UD-IQ3_XXS | | `florian862-art/Qwen4-35B-A3B-STQ-Basalt` STQ-3.000bpw-16GB |
| Inkling-2-Mini | RTX 5090 | `unsloth/Inkling-2-Mini-GGUF` UD-Q4_K_XL | `thinkingmachines/Inkling-2-Mini` | `jesdga/Inkling-2-Mini-Basalt` NVFP4-MX8 |
| | RTX 4090, RTX 3090 | `unsloth/Inkling-2-Mini-GGUF` UD-Q4_K_XL | | |
| | RTX 5080 | `unsloth/Inkling-2-Mini-GGUF` UD-IQ3_XXS | | `jesdga/Inkling-2-Mini-Basalt` NVFP4-MX8 |
| Gemma 4 26B-A4B | RTX 5090 | `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | `nvidia/Gemma-4-26B-A4B-NVFP4` | `jesdga/Gemma-4-Basalt` 26B-A4B-it-NVFP4-F8 |
| | RTX 4090, RTX 3090 | `unsloth/gemma-4-26B-A4B-it-GGUF` UD-Q4_K_XL | `dhruvil237/gemma-4-26B-A4B-it-W4A16` | |
| | RTX 5080 | `unsloth/gemma-4-26B-A4B-it-GGUF` UD-IQ3_XXS | | `jesdga/Gemma-4-Basalt` 26B-A4B-it-NVFP4-F8 |
| Muse Glimmer 1.5 30B | RTX 5090 | `unsloth/Muse-Glimmer-1.5-30B-GGUF` NVFP4, drafter `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4`, drafter `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` | `jesdga/Muse-Glimmer-1.5-Basalt` NVFP4 |
| | RTX 4090, RTX 3090 | `meta-models/Muse-Glimmer-1.5-30B-GGUF` INT4-Q4_K, drafter `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K` | `meta-models/Muse-Glimmer-1.5-30B-NVFP4` | |
| | RTX 5080 | `unsloth/Muse-Glimmer-1.5-30B-GGUF` UD-IQ3_XXS, drafter `dflash-Muse-Glimmer-1.5-30B-Q4_K_M` | | |
| Mistral 5 Nano | all | `ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` MXFP4, drafter `mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4` | | `jesdga/Mistral-5-Nano-Basalt` Preview-MXFP4 |

llama.cpp drafts Qwen3.8-27B with the MTP layers in its model file, or with `z-lab/Qwen3.8-27B-DFlash2-GGUF` (Q8_0 on
the RTX 5090, Q4_K_M on the others); Qwen4-35B-A3B with the MTP layer in its model file (`--spec-type draft-mtp`
without `-md`) or `MTP/dflash-Qwen4-35B-A3B` (Q8_0 on the RTX 5090, Q4_K_M on the others); Inkling-2-Mini with
`dspark-Inkling-2-Mini-Q8_0` and Gemma 4 with `MTP/mtp-gemma-4-26B-A4B-it-Q8_0`, each from its model's repository.
Each Qwen4-35B-A3B GGUF is two files, the second holding its per-layer embedding table. Every Basalt pack carries its
drafters: DFlash2 and MTP for Qwen3.8-27B and Qwen4-35B-A3B, DFlash2 for Muse Glimmer, DSpark for Inkling-2-Mini and
Google's assistant for Gemma 4.

### Settings of each cell

What flyx's `--auto` took (`--auto aggressive` the same, but where a row names it):

| Model | GPU | K/V | Drafter |
|---|---|---|---|
| Qwen3.8-27B | RTX 5090 | FP8, prompt attention in e4m3 | DFlash2, without the MTP layer |
| | RTX 4090, RTX 3090, RTX 5080 | NVFP4 | MTP |
| | RTX 5080, `--auto aggressive` | FP8, the positions past the GPU's first 38,368 read through the 2-bit copy | MTP |
| Qwen4-35B-A3B | RTX 5090, RTX 4090, RTX 3090 | FP8 | DFlash2, without the MTP layer |
| | RTX 5080 | FP8 | MTP |
| Inkling-2-Mini | RTX 5090, RTX 4090, RTX 3090 | FP8 | DSpark |
| | RTX 5090, RTX 4090, `--auto aggressive` | FP8, prompt attention in e4m3 | DSpark |
| | RTX 5080 | FP8 | none: with DSpark, 700 MiB more crosses the link each round at the end of the context, and no measured rounds show that it pays |
| | RTX 5080, `--auto aggressive` | FP8, prompt attention in e4m3 | none |
| Gemma 4 26B-A4B | all | binary16 | MTP |
| Muse Glimmer 1.5 30B | all | NVFP4 | DFlash2, with draft trees |
| Mistral 5 Nano | all | binary16 | MTP |

The fastest settings found for the others, and the next one behind them:

| Engine | Model | GPU | Fastest | Next |
|---|---|---|---|---|
| llama.cpp | Qwen3.8-27B | RTX 5090 | no drafter, `-ctk q8_0 -ctv q8_0 -ub 2048` | DFlash2, 7 tokens: 142 s, 99 tok/s |
| | | RTX 4090 | DFlash2, 7 tokens, `-ctk q4_0 -ctv q4_0`, all layers on the GPU | no drafter, `-ub 2048`: 171 s, 26 tok/s |
| | | RTX 3090 | no drafter, `-ctk q4_0 -ctv q4_0 -ub 2048`, all layers on the GPU | `-ub 1024`: 408 s, 15 tok/s |
| | | RTX 5080 | MTP, 4 tokens, `-ctk q4_0 -ctv q4_0 -fitt 256` | the same with `-fitt 1024`: 361 s, 16 tok/s |
| | Qwen4-35B-A3B | RTX 5090 | no drafter, `-ctk q8_0 -ctv q8_0 -ub 2048`, all layers on the GPU | DFlash2, 7 tokens: 47 s, 212 tok/s |
| | | RTX 4090 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | MTP, 4 tokens: 78 s, 116 tok/s |
| | | RTX 3090 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | MTP, 4 tokens: 107 s, 77 tok/s |
| | | RTX 5080 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | MTP, 4 tokens: 85 s, 119 tok/s |
| | Inkling-2-Mini | RTX 5090 | DSpark, 3 tokens, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | no drafter, all layers on the GPU: 207 s, 90 tok/s |
| | | RTX 4090 | no drafter, `-ctk q8_0 -ctv q8_0`, all layers on the GPU | DSpark, 3 tokens, placed by its own fitting: 243 s, 78 tok/s |
| | | RTX 3090 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | all layers on the GPU: 389 s, 41 tok/s |
| | | RTX 5080 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | DSpark, 3 tokens, `-ub 2048 -fitt 2600`: 449 s, 22 tok/s |
| | Gemma 4 26B-A4B | RTX 5090 | MTP, 4 tokens, `-ctk q8_0 -ctv q8_0 -ub 4096`, all layers on the GPU | no drafter: 62 s, 70 tok/s |
| | | RTX 4090 | MTP, 4 tokens, `-ctk q8_0 -ctv q8_0 -ub 2048`, all layers on the GPU | no drafter: 66 s, 45 tok/s |
| | | RTX 3090 | MTP, 4 tokens, `-ctk q8_0 -ctv q8_0 -ub 4096`, all layers on the GPU | `-ub 2048`: 157 s, 50 tok/s |
| | | RTX 5080 | MTP, 4 tokens, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | no drafter: 141 s, 42 tok/s |
| | Muse Glimmer 1.5 30B | RTX 5090 | no drafter, binary16 K/V, `-ub 2048`, all layers on the GPU | `-ctk q8_0 -ctv q8_0`: 65 s, 49 tok/s |
| | | RTX 4090 | DFlash2, 7 tokens, binary16 K/V, all layers on the GPU | no drafter, `-ub 2048`: 110 s, 43 tok/s |
| | | RTX 3090 | no drafter, binary16 K/V, `-ub 2048`, all layers on the GPU | `-ctk q8_0 -ctv q8_0`, placed by its own fitting: 256 s, 21 tok/s |
| | | RTX 5080 | DFlash2, 7 tokens, `-ctk q4_0 -ctv q4_0` | no drafter, `-ub 2048`: 163 s, 30 tok/s |
| | Mistral 5 Nano | RTX 5090 | no drafter, binary16 K/V, `--moe-cache-fit` | `-ctk q8_0 -ctv q8_0`: 134 s, 75 tok/s |
| | | RTX 4090 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | binary16 K/V: 222 s, 54 tok/s |
| | | RTX 5080 | no drafter, `-ctk q8_0 -ctv q8_0 --moe-cache-fit` | binary16 K/V: 467 s, 32 tok/s |
| SGLang | Qwen3.8-27B | RTX 5090 | no drafter, `--kv-cache-dtype nvfp4`, `--chunked-prefill-size 4096` | `--chunked-prefill-size 2048`: 116 s, 63 tok/s |
| | Qwen4-35B-A3B | RTX 5090 | DFlash, blocks of 8, `--mem-fraction-static 0.95`, `--chunked-prefill-size 2048` | `--mem-fraction-static 0.93`: 13.4 s, 431 tok/s, against 13.2 s with 0.95 |
| | Inkling-2-Mini | RTX 5090 | no drafter, `--chunked-prefill-size 1024` | none: DSpark and larger chunks run out of memory |
| | Gemma 4 26B-A4B | RTX 5090 | MTP, 4 steps, `--chunked-prefill-size 8192` | MTP, 3 steps: 64 s, 123 tok/s |
| | | RTX 4090 | MTP, 3 steps, `--kv-cache-dtype fp8_e4m3`, `--chunked-prefill-size 4096` | no drafter, `--chunked-prefill-size 8192`: 83 s, 46 tok/s |
| | | RTX 3090 | no drafter, bf16 K/V, `--chunked-prefill-size 2048` | none: with Gemma 4, its attention takes no `--kv-cache-dtype fp8_e4m3` on this GPU |
| | Muse Glimmer 1.5 30B | RTX 5090 | DFlash, 16 tokens, `--kv-cache-dtype fp8_e4m3`, `--mem-fraction-static 0.88`, `--chunked-prefill-size 6144` | no drafter, bf16 K/V, `--chunked-prefill-size 8192`: 100 s, 68 tok/s |
| | | RTX 4090 | no drafter, bf16 K/V, `--mem-fraction-static 0.93`, `--chunked-prefill-size 2048` | `--kv-cache-dtype fp8_e4m3`, `--mem-fraction-static 0.87`: 136 s, 42 tok/s |
| | | RTX 3090 | no drafter, `--kv-cache-dtype fp8_e4m3`, `--mem-fraction-static 0.85`, `--chunked-prefill-size 8192` | bf16 K/V, `--mem-fraction-static 0.93`, `--chunked-prefill-size 2048`: 328 s, 36 tok/s |
| Basalt | Qwen3.8-27B | RTX 5090 | DFlash2, `--kv int8` | `--suffix-draft 0`: 49 s, 177 tok/s |
| | Qwen4-35B-A3B | RTX 5090 | DFlash2 (`--drafter dflash2`), `--kv int8 --ple-io ram` | MTP: 8 s, 711 tok/s |
| | | RTX 5080 | MTP (`--drafter mtp`), `--kv int8 --ple-io ram` | DFlash2: 29 s, 110 tok/s |
| | Inkling-2-Mini | RTX 5090 | DSpark, `--kv fp8` | no drafter (`--spec 1`): 32 s, 142 tok/s |
| | | RTX 5080 | no drafter (`--spec 1`), `--kv fp8` | DSpark: 65 s, 58 tok/s |
| | Gemma 4 26B-A4B | RTX 5090 | the assistant drafter, `--suffix-draft 0`, `--kv fp8` | with suffix drafts: 66 s, 99 tok/s |
| | | RTX 5080 | the assistant drafter, `--kv fp8` | `--suffix-draft 0`: 122 s, 49 tok/s |
| | Muse Glimmer 1.5 30B | RTX 5090 | DFlash2, `--kv int8` | no drafter (`--spec 0`): 56 s, 57 tok/s |
| | Mistral 5 Nano | RTX 5090 | MTP, FP8 K/V (its defaults; `--kv int8` gave the same cell) | no drafter (`--spec 0`): 15 s, 220 tok/s |
| | | RTX 5080 | MTP, FP8 K/V (its defaults) | `--kv int8`: 30 s, 98 tok/s |

"All layers on the GPU" is `--fit off -ngl 999 -ngld 999`; elsewhere llama.cpp's own fitting places them. With
`--moe-cache-fit` it keeps the experts that do not fit in host memory, behind a cache of them on the GPU.

llama.cpp does part of Inkling's work on the CPU, so its times there move with the machine's CPU (in the table of
machines above).

On the RTX 5090, SGLang's MTP and DFlash do not fit beside Qwen3.8-27B and this prompt. On the RTX 4090, the K/V it has
room for beside a 4-bit Qwen3.8-27B ends at 153,000 tokens.

SGLang's smallest Qwen4-35B-A3B checkpoint, NVFP4, holds about 22 GB of weights besides its per-layer embedding table,
which leaves no room for this prompt's K/V on 24 GB or 16 GB. On the RTX 5090 its MTP (3 steps) reached 14 s,
354 tok/s.

Basalt's settings were compared with its command line (`basalt --model PACK --tokens-file ids.txt --max-new 512
--max-context 262144`), and its "Next" times above are from it, but for Qwen3.8-27B and Qwen4-35B-A3B on the RTX 5090
and for Mistral 5 Nano, which are its server's. With the command line the wait for the first token also counts
building the decode graphs after the prompt, which a running server has done before: up to 14 s on the RTX 5090.
Inkling-2-Mini and Muse Glimmer take no `--suffix-draft`, and the Qwen4-35B-A3B packs no `--spec 0`. On the RTX 5080,
Basalt's Qwen3.8-27B pack leaves 1.2 GiB free beside its weights, and even with most of the K/V in host memory
(`--kv-resident`) this context needs 1.9 GiB more. Its Muse Glimmer NVFP4 pack needs 3.7 GiB more than the RTX 5080
has at this context, and v0.10.0 does not load the 3-bit STQ pack.

SGLang runs Muse Glimmer from its NVFP4 checkpoint (16.2 GiB); RTX 30 and 40 cards multiply its 4-bit weights in 16
bits. On 24 GB its DFlash drafter leaves room for 13,000 tokens of K/V, and on the RTX 5080 the weights alone do not fit.

SGLang runs Mistral 5 from its own image (`lmsysorg/sglang:mistral5`), with recipes for four data-center GPUs; on RTX 50
cards its MXFP4 experts are not served yet, and Nano's 55 GB of weights exceed every one of these GPUs.
