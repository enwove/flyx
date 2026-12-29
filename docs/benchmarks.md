# Benchmarks

Each section is one model, each table one workload: a row for every GPU, a column for every engine. A cell is that
engine at its best on that GPU. For llama.cpp, SGLang and Basalt that is the fastest of the settings tried by hand
([below](#settings-of-each-cell)); flyx picks its own with `--auto`, which is on by default, at either of its levels
([models.md](models.md#automatic-settings---auto)): `default` loses precision only where it was measured to cost
nothing noticeable on that model at that length, `aggressive` also where it costs a little (a KL of at most 0.03).
Where both levels take the same setup, the two flyx cells are one measurement.

"Fastest" means the whole request done soonest: the wait for the first token, plus 512 new tokens at the decode speed.
The fastest engine of a row is in bold, two where their times are within the runs' noise. A dash means the engine cannot
hold the model and the prompt on that GPU. Basalt runs only on Blackwell GPUs (sm_120), so it has a dash on the RTX 4090
and RTX 3090.

## 1. Qwen3.8-27B

### Coding with a 256K prompt

A prompt of 260,000 tokens of C++ source, then 512 new tokens of Python, greedy. Each cell is the time to the first
token, then the decode speed in tokens a second.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **44 s, 248 tok/s** | **44 s, 248 tok/s** | 134 s, 38 tok/s | 114 s, 63 tok/s | 50 s, 185 tok/s |
| RTX 4090 (24 GB) | **125 s, 102 tok/s** | **125 s, 102 tok/s** | 182 s, 60 tok/s | - | - |
| RTX 3090 (24 GB) | **381 s, 58 tok/s** | **381 s, 58 tok/s** | 380 s, 16 tok/s | - | - |
| RTX 5080 (16 GB) | 145 s, 37 tok/s | **140 s, 115 tok/s** | 316 s, 22 tok/s | - | - |

<details>
<summary>The llama.cpp, SGLang and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 15 -tb 15 -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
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
| RTX 5090 (32 GB) | **8 s, 731 tok/s** | **8 s, 731 tok/s** | 38 s, 153 tok/s | 13 s, 431 tok/s | 8 s, 860 tok/s |
| RTX 4090 (24 GB) | **21 s, 402 tok/s** | **21 s, 402 tok/s** | 65 s, 99 tok/s | - | - |
| RTX 3090 (24 GB) | **44 s, 260 tok/s** | **44 s, 260 tok/s** | 90 s, 82 tok/s | - | - |
| RTX 5080 (16 GB) | **23 s, 320 tok/s** | **23 s, 320 tok/s** | 63 s, 92 tok/s | - | **22 s, 204 tok/s** |

The RTX 5080's flyx and Basalt cells come from two machines: the whole request took flyx 24.6 s on one with 14 CPUs,
and Basalt 24.8 s on one with 24. Basalt computes some of the experts on the CPU, so its decode speed depends on the
CPU: on the machine with 14 it took 27.4 s (23 s, 110 tok/s).

<details>
<summary>The llama.cpp, SGLang and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 15 -tb 15 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 11 -tb 11 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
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
| RTX 5090 (32 GB) | 32 s, 256 tok/s | **23 s, 256 tok/s** | 208 s, 102 tok/s | 41 s, 96 tok/s | 32 s, 256 tok/s |
| RTX 4090 (24 GB) | 59 s, 131 tok/s | **46 s, 139 tok/s** | 229 s, 64 tok/s | - | - |
| RTX 3090 (24 GB) | **130 s, 69 tok/s** | **130 s, 69 tok/s** | 394 s, 42 tok/s | - | - |
| RTX 5080 (16 GB) | 64 s, 85 tok/s | **44 s, 81 tok/s** | 293 s, 51 tok/s | - | 61 s, 68 tok/s |

<details>
<summary>The llama.cpp, SGLang and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 15 -tb 15 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit \
  -md dspark-Inkling-2-Mini-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-dspark --spec-draft-n-max 3

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 11 -tb 11 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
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
| RTX 5090 (32 GB) | **43 s, 292 tok/s** | **43 s, 292 tok/s** | 63 s, 68 tok/s | 63 s, 107 tok/s | 59 s, 230 tok/s |
| RTX 4090 (24 GB) | **58 s, 185 tok/s** | **58 s, 185 tok/s** | 68 s, 61 tok/s | 90 s, 105 tok/s | - |
| RTX 3090 (24 GB) | **142 s, 138 tok/s** | **142 s, 138 tok/s** | 145 s, 50 tok/s | 366 s, 34 tok/s | - |
| RTX 5080 (16 GB) | **83 s, 173 tok/s** | **83 s, 173 tok/s** | 142 s, 56 tok/s | - | 109 s, 137 tok/s |

<details>
<summary>The llama.cpp, SGLang and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 15 -tb 15 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 --fit off -ngl 999 -ngld 999 \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 11 -tb 11 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999 \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 3090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 32 -tb 32 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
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
| RTX 5090 (32 GB) | 47 s, 201 tok/s | **38 s, 213 tok/s** | 66 s, 68 tok/s | 102 s, 202 tok/s | 47 s, 220 tok/s |
| RTX 4090 (24 GB) | 110 s, 136 tok/s | **95 s, 121 tok/s** | 115 s, 116 tok/s | 134 s, 39 tok/s | - |
| RTX 3090 (24 GB) | 270 s, 76 tok/s | 270 s, 76 tok/s | **249 s, 39 tok/s** | 326 s, 38 tok/s | - |
| RTX 5080 (16 GB) | 137 s, 83 tok/s | 120 s, 87 tok/s | 192 s, 35 tok/s | - | **115 s, 133 tok/s** |

<details>
<summary>The llama.cpp, SGLang and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 15 -tb 15 -m Muse-Glimmer-1.5-30B-NVFP4.gguf \
  -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --no-mmproj -t 11 -tb 11 -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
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

# Basalt, RTX 5080
basalt --serve --model Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --max-context 262144 --kv nvfp4 --spec 16 \
  --vram-reserve-mib 300
```

</details>

## 6. Mistral 5 Nano

### Coding with a 256K prompt

The same request, its source text cut to 260,000 of this model's tokens. NemoChonk-Nano-95B-A7B's experts take 52 GB,
so on each of these GPUs most of them stay in host memory and cross the PCIe link as the rounds need them.
It was not measured on an RTX 3090.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 23 s, 163 tok/s | 13 s, 171 tok/s | 158 s, 86 tok/s | - | **13 s, 249 tok/s** |
| RTX 4090 (24 GB) | 34 s, 93 tok/s | **24 s, 101 tok/s** | 206 s, 51 tok/s | - | - |
| RTX 5080 (16 GB) | 42 s, 61 tok/s | 24 s, 64 tok/s | 338 s, 36 tok/s | - | **25 s, 98 tok/s** |

The RTX 5080's cells are from a machine with 14 CPUs, where the whole request took Basalt 29.8 s. Basalt computes some of
the experts on the CPU: on the RTX 5080 machine with 24 CPUs it took 26.5 s (24 s, 194 tok/s; two runs).

<details open>
<summary>Automatic CPU work on cache misses, 29 December — RTX 5090 and RTX 5080</summary>

The table above predates automatic splitting. In `630f7dd4e`, leave the expert options unset to let
flyx choose on each layer visit. The [decode cache](design/weight-offload.md#decode-expert-cache) gives
the CPU the experts with the fewest routed rows when the remaining GPU copies can cover their predicted
cost. Use `--backend-opt expert_hybrid=0` to keep misses on the GPU.

The same build stages the squared ReLU and Q8 inputs in parallel, skips integer dots on pairs of zero
input groups and omits unused query preparation in small fused MTP context updates. The old build
(`b51e0c9b1`) already supported a fixed CPU share. Comparing the two builds measures all three changes.

**RTX 5090.** With adaptive drafting, automatic splitting raised median decode speed by 15.6% at
default and 10.9% at aggressive. The whole request improved by 0.30 s and 0.20 s. At aggressive,
a fixed quarter had a similar decode rate and finished 0.13 s sooner in the median.

| Level | Build and CPU policy | First token | Decode | Whole request | Misses handed to CPU |
|---|---|---:|---:|---:|---:|
| default | previous, GPU | 23.59 s | 157.37 tok/s | 26.81 s | 0% |
| default | current, automatic | 23.73 s | 181.85 tok/s | 26.51 s | 25.3% |
| default | current, fixed 25% | 23.72 s | 168.64 tok/s | 26.79 s | 25.8% |
| aggressive | previous, GPU | 13.58 s | 173.05 tok/s | 16.54 s | 0% |
| aggressive | current, automatic | 13.54 s | 191.95 tok/s | 16.34 s | 25.3% |
| aggressive | current, fixed 25% | 13.54 s | 190.62 tok/s | 16.21 s | 26.4% |
| | Basalt `d9dec2364` | 12.54 s | 268.95 tok/s | 14.45 s | — |

**RTX 5080, with a test-only host memory adjustment.** Both flyx builds used the same measured
host pool allowance described under **Reproduction** below. On this machine automatic splitting
raised median decode speed by 62.7% at default and 59.1% at aggressive. The whole request took
6.20 s and 5.17 s less respectively. The previous default runs ranged from 29.50 to 36.66 tok/s,
the automatic ones from 50.72 to 55.76 tok/s.

| Level | Build and CPU policy | First token | Decode | Whole request | Misses handed to CPU |
|---|---|---:|---:|---:|---:|
| default | previous, GPU | 44.04 s | 33.96 tok/s | 59.12 s | 0% |
| default | current, automatic | 43.74 s | 55.27 tok/s | 52.92 s | 54.1% |
| default | current, fixed 25% | 43.75 s | 43.61 tok/s | 55.45 s | 27.1% |
| aggressive | previous, GPU | 26.10 s | 39.61 tok/s | 39.02 s | 0% |
| aggressive | current, automatic | 25.66 s | 63.04 tok/s | 33.85 s | 56.6% |
| aggressive | current, fixed 25% | 32.55 s | 44.53 tok/s | 44.09 s | 27.8% |
| | Basalt `d9dec2364` | 50.62 s | 35.91 tok/s | 63.86 s | — |

Two effects complicate this comparison. In aggressive mode the fixed-share loads kept 325–326
weights in a single copy, while the automatic loads kept both copies of every weight. That difference
in placement also affected the first token. Basalt reported 4.2–4.7% of its lookups served from
file and 6,551–7,057 experts read into RAM per process. Its speed here includes that file traffic.
The earlier Threadripper measurements below came from a different host and Basalt revision.

**Same draft decisions.** With `--auto aggressive --width 1 --no-lookup --no-draft-trees`, all six
RTX 5090 runs took 287 rounds after the first token and accepted the same drafts in each round. On
the current build, enabling automatic splitting raised decode from 170.32 to 180.98 tok/s (+6.3%).
Copies per layer per round fell from 1.30 to 1.04. The CPU took 21.3% of the misses. The first run
of each pair used the GPU alone except in the second pair, which ran automatic first.

With the same fixed-width comparison on the adjusted RTX 5080 builds, all six runs took 285
rounds with identical draft decisions. Automatic splitting raised decode from 39.73 to 65.15 tok/s
(+64.0%) and reduced copies per layer per round from 4.90 to 2.37. The CPU took 24,015 experts
in each run (56.9% of the split layers' misses), with none late or refused. The whole request fell
from 38.52 s to 33.52 s. Both halves kept both copies of the weights.

**What still takes longer.** At aggressive on the RTX 5090, flyx and Basalt produced 2.63 and 2.62
tokens per round respectively. A round took 13.58 ms in flyx and 9.05 ms in Basalt. Of the 1.89 s
whole-request gap, 1.00 s came before the first token. Basalt's [expert tier](https://github.com/jesdga95/basalt/blob/d9dec2364/src/models/mistral5/experts.cpp)
reported 4,737–4,885 promotions per process. It can compute a host expert while scheduling a separate
copy for later use. flyx still copied 1.58 experts per layer per round on the current request. This
comparison does not isolate the cost of waiting for those copies.

**Output checks.** Each machine ran flyx nine times at default and fifteen at aggressive including
the fixed-width pairs. All used the same 259,948 prompt IDs. Within each machine and level all
512 generated IDs matched. All 48 flyx and six Basalt runs retrieved the hidden passphrase
but hit the length limit inside `[THINK]`. These numbers measure the speed of generating reasoning
tokens. None reached the requested module.

For two short code prompts on the RTX 5090 we also compared plain decoding, GPU-only MTP, MTP with
a fixed quarter and MTP with automatic splitting. All four produced identical token IDs within each
of greedy decoding and sampling with seed 7. Each generated 128 tokens per prompt with binary16 K/V,
the same sampling options and exact K/V settings as the earlier short-prompt check below.

**Reproduction.** Both machines were on Runpod. The RTX 5090 had a 575 W limit, driver 595.112.13,
an EPYC 7543 with a 12.75-core quota and PCIe 4.0 ×16. The RTX 5080 had a 360 W limit, driver
620.70.06, an EPYC 7532 with a 13.6-core quota and PCIe 4.0 ×8. The measured mapped reads were
25.6 and 12.6 GB/s respectively.

The RTX 5080 required a **test-only change to both flyx builds**. After the first load the Linux
cgroup v1 controller still charged the container for about 34 GB of kernel memory. The unmodified
budget check refused the next 256K load. A separate probe allocated 24 one-GiB blocks with
`cuMemCreate` (`CU_MEM_LOCATION_TYPE_HOST`) and held them together with under 1 MiB of additional
kernel charge. We released them and counted 23 GiB of that reusable pool in the weight budget.
Immediately after reading `in.ram_available_bytes` in `core/exec/engine.cpp`, the test builds added
at most 23 GiB to that value, capped by the smaller of the machine's available RAM and the cgroup
limit, only when `memory.kmem.usage_in_bytes` covered the credit. No inference or cache code changed
for this measurement. This allowance is specific to the measured pool. The RTX 5090 ran both commits
as published. The two hosts' results are separate comparisons.

The Linux release builds targeted SM 120 with CUDA 13.5.79. Both levels used
NemoChonk-Nano-95B-A7B-Preview MXFP4 and its MXFP4 MTP GGUF at `f3fb9c7ea`. Basalt used the
Mistral-5-Nano-Preview-MXFP4 pack at `3a5683425`, the server command below and the exact 259,948
input IDs from flyx after a short warm-up per process.

Each column gives the median of three runs. Whole request uses the first-token time plus 512
divided by decode speed for each run. The share counts CPU handoffs divided by handoffs plus
copies in the split layers, including late or refused handoffs. The fixed share rounds per visit.
Restore the same expert profile from one default warm-up and cache the machine probes before
timing. Start each process with a fresh copy of this cache. Rotate previous, automatic and fixed
through the three positions at each level.

```sh
# LEVEL is default or aggressive. Use the previous binary with no extra options.
# Current automatic takes no extra options either. For the fixed share append
# --backend-opt expert_hybrid=1 --backend-opt expert_cache_cpu_share=250
XDG_CACHE_HOME="$CACHE" flyx bench NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --drafter-file mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --prompts nano.jsonl \
  -n 512 --ignore-eos --no-think --ctx 262144 --no-vision --auto "$LEVEL" --json "$OUT" -v
# Fixed-width pairs use the current binary and append --width 1 --no-lookup --no-draft-trees
# at aggressive. Append --backend-opt expert_hybrid=0 for the GPU-only half.
```

</details>

<details>
<summary>RTX 5080 experiment, 29 December — computing missing experts on the CPU</summary>

Of the four shares tried here, 25% gave the fastest decode at both levels. With `--auto aggressive`, it cut
the whole request by 0.78 s. At the full share, the GPU waited an average of 915 µs per handoff and the
request took 2.24 s longer than with GPU computation alone. This earlier build kept those experts on the
GPU unless a CPU share was requested.

On this same machine Basalt took **29.73 s** (24.52 s to the first token, 98.1 tok/s), 2.47 s faster
than flyx with aggressive settings, adaptive drafting and a 25% CPU share. Basalt (`9ff41db0d`) ran
three times with the command below, one short warm-up per process and the exact input token IDs from flyx.

All 33 generations (30 flyx, three Basalt) contained the hidden passphrase. Each reached the 512-token
limit inside `[THINK]`. With [Mistral's template](models.md), `--no-think` requests the lowest reasoning effort.
The timing includes reasoning tokens. None of these runs reached the requested Python module.

| Setting | CPU share of misses | First token | Decode | Whole request | Mean wait per CPU visit |
|---|---:|---:|---:|---:|---:|
| default | 0% | 42.99 s | 61.0 tok/s | 51.38 s | — |
| default | 25% | 42.02 s | 66.9 tok/s | 49.67 s | 49 µs |
| default | 50% | 42.06 s | 59.5 tok/s | 50.67 s | 440 µs |
| default | 100% | 42.04 s | 46.5 tok/s | 53.10 s | 974 µs |
| aggressive | 0% | 25.10 s | 65.0 tok/s | 32.98 s | — |
| aggressive | 25% | 25.12 s | 72.1 tok/s | 32.20 s | 61 µs |
| aggressive | 50% | 25.13 s | 63.8 tok/s | 33.14 s | 442 µs |
| aggressive | 100% | 25.10 s | 50.6 tok/s | 35.22 s | 915 µs |

Each column gives the median of three runs. The 0% runs use the same experimental build as the other
rows. Each share is a request, capped at eight experts per layer visit. A busy CPU can take fewer. Within each
setting, all twelve runs returned the same 512 token IDs for the 259,948-token coding prompt. At the default
setting, 50% finished sooner than 0% because its first token arrived earlier. Decode itself slowed down.

**Holding drafting fixed.** With adaptive drafting, the aggressive runs went from 1.84 tokens per round at
0% to 2.30 at 25%. To isolate the effect of moving experts to the CPU, we repeated those two settings with
`--width 1 --no-lookup --no-draft-trees` added to the command below. All six runs took 285 rounds, accepted
the same drafts round by round and returned the same 512 tokens as the adaptive aggressive runs.

| CPU share | Experts copied per layer per round | Time per round | Decode | Whole request |
|---|---:|---:|---:|---:|
| 0% | 4.93 | 26.83 ms | 66.8 tok/s | 32.60 s |
| 25% | 3.75 | 24.94 ms | 71.9 tok/s | 32.02 s |

These are medians of three pairs, with the 25% run first in the second pair. The CPU handled 11,069 experts
in each 25% run. No visit was late or refused. Decode improved by 7.6% at the same width, leaving a 2.29 s
gap to Basalt on the whole request.

**Where Basalt still saves time.** Back on adaptive drafting, about 0.60 s of the gap came before the
first token and 1.88 s while generating the next 511. Basalt got about 7% more tokens per round and
spent about 23% less time per round.

| RTX 5080, same prompt | First token | Next 511 tokens | Rounds after first token | Tokens per round | Time per round |
|---|---:|---:|---:|---:|---:|
| flyx aggressive, 25% CPU share | 25.12 s | 7.08 s | 222 | 2.30 | 31.84 ms |
| Basalt | 24.52 s | 5.21 s | 208 | 2.46 | 24.57 ms |

Each column is a median of three runs. For flyx use `decode_ms` and `rounds` in the prompt record.
For Basalt use the time from the first token to `DONE` and subtract the first window from the window
count in `DONE`. The whole-request column above uses the page's 512-token convention. The engines
generated different continuations, so this breakdown cannot isolate the cost of one kernel.

Both engines used 12 CPU workers. Basalt reported 60.5% cache hits and flyx 66.5%. Their draft windows
and lookup counts differ. On this host, [Basalt's decode path](https://github.com/jesdga95/basalt/blob/9ff41db0dd90b0ada2606fb22e496ef0754c4b16/src/models/mistral5/experts.cpp)
computed nonresident experts in RAM and promoted selected experts to the GPU separately. Even at 25%,
flyx still copied 4.91 experts per layer per round. Simply increasing the CPU share to 50% raised the mean
wait from 61 to 442 µs and slowed decode. This motivated measuring both the copies and CPU work for the
automatic choice above.

**Accuracy.** The shared squared ReLU changed some predictions from `3a8114f52`. On code and prose,
the [eight comparisons](design/numerics.md#mistral-5-nano-with-the-shared-squared-relu)
against that build's binary16 K/V gave mean KL of 0.00171–0.00590 with binary16 and 0.00206–0.00783 with
the three aggressive precision options. Top-1 agreement ranged from 96.58% to 98.88%. The longest comparison
ended at position 244,192, short of the full timing prompt.

On the first two prompts of `bench/prompts/code_short.jsonl`, plain decoding, GPU MTP and MTP with a 25%
CPU share gave the same 128 tokens per prompt, both greedy and with `--temperature 0.7 --top-p 0.95 --seed 7`.
All three used `--ctx 8192 --kv 16 --kv-method exact --no-vision --no-think --backend-opt expert_profile=0`.
The MTP runs used `--drafter mtp --no-draft-trees` and the plain run used `--no-spec`.

The generic HTTP checks on Nano passed 222 cases and failed the same 12 on both `3a8114f52` and the
new build with a 25% CPU share. They include checks for a reply without reasoning and for visible text
within short token limits. In the 48-token sampling check, two seeds produced different reasoning but
neither produced visible text. At 512 tokens both produced an answer.

Runpod RTX 5080, 325 W, driver 580.65.06, Threadripper PRO 5955WX with a CPU quota of 13.6 cores.
The code in `b865c1576` used CUDA 13.5.79, the Linux release preset for SM 120 and the MXFP4 model and
MTP file below (GGUF revision `f3fb9c7ea`). One untimed default run seeded the cache.
Each measured run started with its own copy of that directory. The 0%, 50% and 100% runs
rotated through the three positions in each group. The 25% runs followed those groups.

```sh
# LEVEL is default or aggressive. SHARE is 0, 250, 500 or 1000.
# Copy the warm run's XDG_CACHE_HOME to a fresh CACHE directory before each run.
XDG_CACHE_HOME="$CACHE" flyx bench NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --drafter-file mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --prompts nano.jsonl \
  -n 512 --ignore-eos --no-think --ctx 262144 --no-vision --auto "$LEVEL" \
  --backend-opt expert_hybrid="$((SHARE > 0))" --backend-opt expert_cache_cpu_share="$SHARE" --json "$OUT" -v
```

</details>

<details>
<summary>How much expert traffic did flyx see on the RTX 5080?</summary>

On the same 14-CPU machine, a separate run of each setting with `09f806b28` measured the cache during decode.
Both runs used the GPU for all expert computation and started with the same saved expert profile. The table above
keeps the three-run medians. The times below are for the two individual runs.

| Setting | First token | Decode | Whole request | Tokens per round | Experts found on GPU | Experts copied per layer per round |
|---|---:|---:|---:|---:|---:|---:|
| `--auto default` | 41.62 s | 61.3 tok/s | 49.98 s | 2.04 | 65.04% | 6.17 |
| `--auto aggressive` | 24.59 s | 66.0 tok/s | 32.35 s | 2.02 | 67.70% | 5.68 |

Of the 17.63 s saved on the whole request, 17.03 s came before the first token. Even with the larger cache
in aggressive mode (7,823 MiB against 6,750 MiB), nearly a third of the routed experts were missing from the GPU.

The [coding prompt](#how-these-were-measured) gave 259,948 input tokens. Restore the same expert profile before
each run. The verbose log reports the cache counts.

```sh
flyx bench NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --drafter-file mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --prompts nano.jsonl -n 512 --ignore-eos --no-think --ctx 262144 --no-vision --auto aggressive --json fnaa1.json -v
flyx bench NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --drafter-file mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --prompts nano.jsonl -n 512 --ignore-eos --no-think --ctx 262144 --no-vision --auto default --json fnad1.json -v
```

</details>

<details>
<summary>The llama.cpp and Basalt commands</summary>

```sh
# llama.cpp, RTX 5090
llama-server -c 262144 -np 1 -fa on --jinja -t 13 -tb 13 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --moe-cache-fit

# llama.cpp, RTX 4090
llama-server -c 262144 -np 1 -fa on --jinja -t 14 -tb 14 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 5080
llama-server -c 262144 -np 1 -fa on --jinja -t 14 -tb 14 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# Basalt, RTX 5090 and RTX 5080
basalt --serve --model Mistral-5-Nano-Preview-MXFP4.basalt --max-context 262144
```

</details>

## How these were measured

Rented Linux machines with one GPU each, one request at a time, 27 December 2026. For each GPU, flyx, llama.cpp, Basalt
and SGLang's Gemma 4 on the RTX 4090 and RTX 3090 ran on the one machine below; SGLang's other cells ran on other
machines of the same GPU, from 21 to 25 December. Mistral 5 Nano's cells, all three engines', are from 28 December, on
machines of their own, and so is flyx's Qwen4-35B-A3B cell on the RTX 5080, on the RTX 5080 machine of Mistral 5 Nano.
Every answer was checked for the code hidden in the middle of the prompt.

| GPU | Driver | Power limit | CPU (its container's CPU quota, rounded up) |
|---|---|---:|---|
| RTX 5090 | 595.112.13 | 575 W | AMD EPYC 7543 (15) |
| RTX 4090 | 595.112.13 | 450 W | AMD EPYC 7542 (11) |
| RTX 3090 | 595.112.13 | 350 W | AMD EPYC 7763 (32) |
| RTX 5080 | 580.65.06 | 325 W | AMD EPYC 7663 (24) |
| RTX 5090, Mistral 5 Nano | 595.112.13 | 575 W | AMD EPYC 7543 (13) |
| RTX 4090, Mistral 5 Nano | 595.112.13 | 450 W | AMD EPYC 75F3 (14) |
| RTX 5080, Mistral 5 Nano | 580.65.06 | 325 W | AMD Ryzen Threadripper PRO 5955WX (14) |

- **flyx**: built as its release package is, with CUDA 13.5.79, from the branch that main took as `0b1d1c253`, before
  its last rebase; Qwen4-35B-A3B on the RTX 5080 from `09f806b28`, the median of six runs, three at each level;
  Mistral 5 Nano's cells from `a272afc09`, each the median of three runs, as Basalt's there are (llama.cpp's: the mean
  of two). The runs named the model's file and its drafter's, except Qwen3.8-27B on the RTX 4090, RTX 3090 and RTX 5080
  and Qwen4-35B-A3B on the RTX 5080, which ran from their model files alone (the files hold their MTP layers).
- **llama.cpp**: commit `a7309679f`, built with CUDA 13.0.88 for each GPU, with `-t` and `-tb` set to its machine's CPUs
  above.
- **SGLang**: Gemma 4 on the RTX 4090 and RTX 3090 with main at `ee997eeec2`; the other cells with v1.0.1, its Docker
  image, and Muse Glimmer with the image `lmsysorg/sglang:dev-muse-glimmer-15` (main at `ee997eeec2` did not load its
  checkpoint).
- **Basalt**: main at `9ff41db0d`. Its server engine (`basalt --serve`, which reads requests on its standard input) got
  one short request first, then `GEN 512` with the token ids flyx sends for the same prompt
  (`flyx template MODEL.gguf prompt.jsonl --no-think` prints them); the times are those of its replies' arrival. None of
  its answers ended before 512 tokens.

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
| | RTX 5080 | `unsloth/Muse-Glimmer-1.5-30B-GGUF` UD-IQ3_XXS, drafter `dflash-Muse-Glimmer-1.5-30B-Q4_K_M` | | `florian862-art/Muse-Glimmer-1.5-30B-STQ-Basalt` STQ-3.00bpw-Attn3.50 |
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
| | RTX 4090, RTX 5080 | NVFP4, prompt attention in e4m3 | MTP |
| | RTX 3090 | NVFP4 | MTP |
| | RTX 5080, `--auto aggressive` | FP8, the positions past the GPU's first 38,368 read through the 2-bit copy, prompt attention in e4m3 | MTP |
| Qwen4-35B-A3B | RTX 5090, RTX 4090, RTX 3090 | FP8 | DFlash2, without the MTP layer |
| | RTX 5080 | FP8 | MTP |
| Inkling-2-Mini | RTX 5090, RTX 4090, RTX 3090 | FP8 | DSpark |
| | RTX 5090, RTX 4090, `--auto aggressive` | FP8, prompt attention in e4m3 | DSpark |
| | RTX 5080 | FP8 | none: with DSpark, 700 MiB more crosses the link each round at the end of the context, and no measured rounds show that it pays |
| | RTX 5080, `--auto aggressive` | FP8, prompt attention in e4m3 | none |
| Gemma 4 26B-A4B | all | binary16 | MTP |
| Muse Glimmer 1.5 30B | all | NVFP4 | DFlash2, with draft trees |
| | RTX 5090, RTX 4090, RTX 5080, `--auto aggressive` | NVFP4, prompt attention in e4m3 | DFlash2, with draft trees |
| Mistral 5 Nano | all | binary16 | MTP |
| | all, `--auto aggressive` | FP8, the prompt's index scores in e4m3; on the RTX 5090 and RTX 5080 also the prompt's expert inputs in MXFP8 | MTP |

The fastest settings found for the others, and the next one behind them. The settings were compared, and the "Next"
times measured, from 21 to 25 December on other machines of the same GPUs, with llama.cpp `ca717f3`, SGLang v1.0.1 and
Basalt v0.10.0 and v0.11.0; Muse Glimmer's on the RTX 5080 with Basalt, on the machine and the build above:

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
| | | RTX 5080 | DFlash2 (`--spec 16`), the 3.00-bit pack, `--kv nvfp4 --vram-reserve-mib 300` | the 2.50-bit pack, `--kv int8`: 115 s, 139 tok/s |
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
has at this context; the 3-bit STQ pack fits.

SGLang runs Muse Glimmer from its NVFP4 checkpoint (16.2 GiB); RTX 30 and 40 cards multiply its 4-bit weights in 16
bits. On 24 GB its DFlash drafter leaves room for 13,000 tokens of K/V, and on the RTX 5080 the weights alone do not fit.

SGLang runs Mistral 5 from its own image (`lmsysorg/sglang:mistral5`), with recipes for four data-center GPUs; on RTX 50
cards its MXFP4 experts are not served yet, and Nano's 55 GB of weights exceed every one of these GPUs.
