# Benchmarks

Each cell shows **time to first token (TTFT)** and **output speed** for a 256K coding prompt.
Bold marks the shortest median end-to-end time (E2E), including ties within 1% when run ranges overlap.
A dash means the engine was unsupported or the workload did not fit.

<details>
<summary>Shared client commands</summary>

[Prepare `ids.jsonl`](../bench/prompts/256k.md#shared-input) once per model. On the same host, start one server
from the model's section and run its client in a second shell. Use a separate results directory per GPU and model.
For flyx, repeat with `aggressive` in place of `default` in both commands.

```sh
flyx bench --url http://127.0.0.1:8080 --api flyx --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json flyx-default.json
flyx bench --url http://127.0.0.1:8082 --api llamacpp --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json llamacpp.json
flyx bench --url http://127.0.0.1:30000 --api sglang --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json sglang.json
flyx bench --url http://127.0.0.1:8081 --api basalt --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json basalt.json
```

</details>

## 1. Qwen3.8-27B

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **43.66 s, 234.49 tok/s** | **43.75 s, 232.15 tok/s** | 131.65 s, 38.56 tok/s | 112.54 s, 62.99 tok/s | 49.40 s, 225.87 tok/s |
| RTX 4090 (24 GB) | **123.57 s, 101.30 tok/s** | **123.95 s, 101.49 tok/s** | 181.31 s, 61.33 tok/s | - | - |
| RTX 3090 (24 GB) | **356.15 s, 62.13 tok/s** | **356.33 s, 62.01 tok/s** | 376.63 s, 15.81 tok/s | - | - |
| RTX 5080 (16 GB) | 143.29 s, 31.23 tok/s | **151.17 s, 127.86 tok/s** | 354.80 s, 10.12 tok/s | - | - |

<details>
<summary>flyx, llama.cpp, SGLang and Basalt server commands</summary>

```sh
# flyx, RTX 5090
flyx serve Qwen3.8-27B-NVFP4-MTP-N4_0.gguf \
  --drafter-file Qwen3.8-27B-DFlash2-Q8_0.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# flyx, RTX 4090, RTX 3090
flyx serve Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# flyx, RTX 5080
flyx serve Qwen3.8-27B-UD-IQ3_XXS.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 28 -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -ub 2048

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 11 -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ctk q4_0 -ctv q4_0 --fit off \
  -md Qwen3.8-27B-DFlash2-Q4_K_M.gguf -ctkd q4_0 -ctvd q4_0 --spec-type draft-dflash2 --spec-draft-n-max 7

# llama.cpp, RTX 3090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 6 -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ctk q4_0 -ctv q4_0 -ub 2048 --fit off

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on -t 14 -m Qwen3.8-27B-UD-IQ3_XXS.gguf \
  -ctk q4_0 -ctv q4_0 -fitt 256 -ctkd q4_0 -ctvd q4_0 --spec-type draft-mtp --spec-draft-n-max 4

# SGLang, RTX 5090
python3 -m sglang.launch_server --model-path RadixArk/Qwen3.8-27B-NVFP4 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --disable-radix-cache --incremental-streaming-output \
  --mamba-ssm-dtype bfloat16 --max-total-tokens 261200 \
  --kv-cache-dtype nvfp4 --attention-backend trtllm_mha --prefill-kv-cache-dequant-dtype fp8_e4m3 \
  --mem-fraction-static 0.93 --chunked-prefill-size 4096

# Basalt, RTX 5090
python3 bench/ab/basalt_server.py -- basalt --model Qwen3.8-27B-QUASAR-NVFP4.basalt \
  --max-context 262144 --kv int8
```

</details>

## 2. Qwen4-35B-A3B

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **7.50 s, 685.17 tok/s** | **7.48 s, 683.96 tok/s** | 25.15 s, 160.82 tok/s | 13.63 s, 412.68 tok/s | 7.96 s, 870.27 tok/s |
| RTX 4090 (24 GB) | **22.33 s, 212.66 tok/s** | 23.65 s, 227.82 tok/s | 62.79 s, 101.53 tok/s | - | - |
| RTX 3090 (24 GB) | 40.01 s, 182.66 tok/s | **39.74 s, 244.97 tok/s** | 79.36 s, 85.39 tok/s | - | - |
| RTX 5080 (16 GB) | 25.94 s, 158.07 tok/s | **23.52 s, 163.66 tok/s** | 71.68 s, 88.78 tok/s | - | **22.62 s, 121.62 tok/s** |

<details>
<summary>flyx, llama.cpp, SGLang and Basalt server commands</summary>

```sh
# flyx, RTX 5090
flyx serve Qwen4-35B-A3B-NVFP4.gguf \
  --shard ple-Qwen4-35B-A3B-NVFP4.gguf \
  --drafter-file dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# flyx, RTX 4090, RTX 3090
flyx serve Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --shard Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --drafter-file dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# flyx, RTX 5080
flyx serve Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  --shard Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 28 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 -ub 2048 --fit off

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 11 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 3090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 6 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on -t 14 -m Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# SGLang, RTX 5090
python3 -m sglang.launch_server --model-path RadixArk/Qwen4-35B-A3B-NVFP4 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --disable-radix-cache --incremental-streaming-output \
  --max-total-tokens 261200 \
  --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --ple-offload-embedding --cuda-graph-backend-prefill disabled \
  --speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification \
  --mem-fraction-static 0.95 --chunked-prefill-size 2048

# Basalt, RTX 5090
python3 bench/ab/basalt_server.py -- basalt --model Qwen4-35B-A3B-NVFP4.basalt \
  --max-context 262144 --kv int8 --ple-io ram --drafter dflash2

# Basalt, RTX 5080
python3 bench/ab/basalt_server.py -- basalt --model Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt \
  --max-context 262144 --kv int8 --ple-io ram --drafter mtp
```

</details>

## 3. Inkling-2-Mini

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 30.29 s, 193.92 tok/s | **20.99 s, 214.88 tok/s** | 161.58 s, 112.15 tok/s | 41.17 s, 95.61 tok/s | 32.35 s, 268.12 tok/s |
| RTX 4090 (24 GB) | 57.10 s, 118.86 tok/s | **44.18 s, 111.23 tok/s** | 232.40 s, 65.40 tok/s | - | - |
| RTX 3090 (24 GB) | **117.60 s, 62.51 tok/s** | **117.59 s, 62.90 tok/s** | 310.02 s, 43.86 tok/s | - | - |
| RTX 5080 (16 GB) | 63.37 s, 77.91 tok/s | **44.35 s, 79.07 tok/s** | 357.54 s, 46.42 tok/s | - | 69.24 s, 63.87 tok/s |

<details>
<summary>flyx, llama.cpp, SGLang and Basalt server commands</summary>

```sh
# flyx, RTX 5090, RTX 4090, RTX 3090
flyx serve Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --drafter-file dspark-Inkling-2-Mini-Q8_0.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# flyx, RTX 5080
flyx serve Inkling-2-Mini-UD-IQ3_XXS.gguf \
  --drafter-file dspark-Inkling-2-Mini-Q8_0.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 28 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit \
  -md dspark-Inkling-2-Mini-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-dspark --spec-draft-n-max 3

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 11 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 --fit off

# llama.cpp, RTX 3090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 6 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on -t 14 -m Inkling-2-Mini-UD-IQ3_XXS.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# SGLang, RTX 5090
SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 \
SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 \
python3 -m sglang.launch_server --model-path thinkingmachines/Inkling-2-Mini \
  --context-length 262144 --max-running-requests 1 --disable-radix-cache --incremental-streaming-output \
  --dtype bfloat16 --attention-backend fa4 --page-size 128 \
  --swa-full-tokens-ratio 0.02 --max-total-tokens 261200 --mem-fraction-static 0.95 --chunked-prefill-size 1024

# Basalt, RTX 5090
python3 bench/ab/basalt_server.py -- basalt --model Inkling-2-Mini-NVFP4-MX8.basalt \
  --max-context 262144 --kv fp8

# Basalt, RTX 5080
python3 bench/ab/basalt_server.py -- basalt --model Inkling-2-Mini-NVFP4-MX8.basalt \
  --max-context 262144 --kv fp8 --spec 1
```

</details>

## 4. Gemma 4 26B-A4B

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **41.56 s, 256.31 tok/s** | **41.62 s, 254.20 tok/s** | 60.67 s, 78.37 tok/s | 62.43 s, 115.56 tok/s | 59.17 s, 257.66 tok/s |
| RTX 4090 (24 GB) | **57.41 s, 179.30 tok/s** | **57.46 s, 180.32 tok/s** | 67.40 s, 57.94 tok/s | 88.45 s, 104.50 tok/s | - |
| RTX 3090 (24 GB) | **133.25 s, 140.30 tok/s** | **133.16 s, 140.69 tok/s** | 142.87 s, 53.41 tok/s | 365.80 s, 33.80 tok/s | - |
| RTX 5080 (16 GB) | **82.00 s, 162.11 tok/s** | 82.00 s, 155.85 tok/s | 153.42 s, 52.24 tok/s | - | 121.34 s, 138.06 tok/s |

<details>
<summary>flyx, llama.cpp, SGLang and Basalt server commands</summary>

```sh
# flyx, RTX 5090, RTX 4090, RTX 3090
flyx serve gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  --drafter-file mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# flyx, RTX 5080
flyx serve gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf \
  --drafter-file mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 28 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 --fit off \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 11 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -ub 2048 --fit off \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 3090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 6 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 --fit off \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on -t 14 -m gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# SGLang, RTX 5090
python3 -m sglang.launch_server --model-path nvidia/Gemma-4-26B-A4B-NVFP4 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --disable-radix-cache --incremental-streaming-output \
  --max-total-tokens 261200 \
  --moe-runner-backend flashinfer_cutlass --speculative-moe-runner-backend flashinfer_cutlass \
  --speculative-algorithm NEXTN --speculative-draft-model-path google/gemma-4-26B-A4B-it-assistant \
  --speculative-num-steps 4 --speculative-num-draft-tokens 5 --speculative-eagle-topk 1 \
  --mem-fraction-static 0.9 --chunked-prefill-size 8192

# SGLang, RTX 4090
python3 -m sglang.launch_server --model-path dhruvil237/gemma-4-26B-A4B-it-W4A16 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --disable-radix-cache --incremental-streaming-output \
  --max-total-tokens 261200 \
  --kv-cache-dtype fp8_e4m3 --disable-prefill-cuda-graph --swa-full-tokens-ratio 0.02 \
  --speculative-algorithm NEXTN --speculative-draft-model-path google/gemma-4-26B-A4B-it-assistant \
  --speculative-num-steps 3 --speculative-num-draft-tokens 4 --speculative-eagle-topk 1 \
  --mem-fraction-static 0.95 --chunked-prefill-size 4096

# SGLang, RTX 3090
python3 -m sglang.launch_server --model-path dhruvil237/gemma-4-26B-A4B-it-W4A16 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --disable-radix-cache --incremental-streaming-output \
  --max-total-tokens 261200 \
  --disable-prefill-cuda-graph --swa-full-tokens-ratio 0.02 \
  --mem-fraction-static 0.98 --chunked-prefill-size 2048

# Basalt, RTX 5090
python3 bench/ab/basalt_server.py -- basalt --model Gemma-4-26B-A4B-it-NVFP4-F8.basalt \
  --max-context 262144 --kv fp8 --suffix-draft 0

# Basalt, RTX 5080
python3 bench/ab/basalt_server.py -- basalt --model Gemma-4-26B-A4B-it-NVFP4-F8.basalt \
  --max-context 262144 --kv fp8
```

</details>

## 5. Muse Glimmer 1.5 30B

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 46.37 s, 193.88 tok/s | **36.17 s, 179.62 tok/s** | 63.72 s, 70.88 tok/s | 101.46 s, 209.98 tok/s | 46.69 s, 206.57 tok/s |
| RTX 4090 (24 GB) | 111.46 s, 126.65 tok/s | **94.63 s, 114.45 tok/s** | 114.87 s, 106.30 tok/s | 133.03 s, 39.00 tok/s | - |
| RTX 3090 (24 GB) | **242.71 s, 73.35 tok/s** | **242.72 s, 73.71 tok/s** | 246.17 s, 39.11 tok/s | 307.72 s, 39.20 tok/s | - |
| RTX 5080 (16 GB) | 135.13 s, 57.85 tok/s | 117.86 s, 65.09 tok/s | 206.21 s, 17.43 tok/s | - | **116.46 s, 122.54 tok/s** |

<details>
<summary>flyx, llama.cpp, SGLang and Basalt server commands</summary>

```sh
# flyx, RTX 5090
flyx serve Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --drafter-file dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# flyx, RTX 4090, RTX 3090
flyx serve Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --drafter-file dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# flyx, RTX 5080
flyx serve Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
  --drafter-file dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 28 -m Muse-Glimmer-1.5-30B-NVFP4.gguf \
  -ub 2048 --fit off

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 11 -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --fit off \
  -md dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf --spec-type draft-dflash2 --spec-draft-n-max 7

# llama.cpp, RTX 3090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 6 -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -ub 2048 --fit off

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on -t 14 -m Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
  -ctk q4_0 -ctv q4_0 \
  -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf -ctkd q4_0 -ctvd q4_0 --spec-type draft-dflash2 --spec-draft-n-max 7

# SGLang, RTX 5090
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
python3 -m sglang.launch_server --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --context-length 262144 --max-running-requests 1 --disable-radix-cache --incremental-streaming-output \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm DFLASH --speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --speculative-draft-model-quantization modelopt_fp4 --speculative-draft-kv-cache-dtype bf16 \
  --speculative-num-draft-tokens 16 --mem-fraction-static 0.88 --chunked-prefill-size 6144

# SGLang, RTX 4090
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
python3 -m sglang.launch_server --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --context-length 262144 --max-running-requests 1 --disable-radix-cache --incremental-streaming-output \
  --kv-cache-dtype bf16 \
  --mem-fraction-static 0.93 --chunked-prefill-size 2048

# SGLang, RTX 3090
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
python3 -m sglang.launch_server --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --context-length 262144 --max-running-requests 1 --disable-radix-cache --incremental-streaming-output \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.85 --chunked-prefill-size 8192

# Basalt, RTX 5090
python3 bench/ab/basalt_server.py -- basalt --model Muse-Glimmer-1.5-30B-NVFP4.basalt \
  --max-context 262144 --kv int8

# Basalt, RTX 5080
python3 bench/ab/basalt_server.py -- basalt --model Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt \
  --max-context 262144 --kv nvfp4 --spec 16 \
  --vram-reserve-mib 300
```

</details>

## 6. Mistral 5 Nano

Nano needs CPU offload on all three GPUs. [SGLang's Nano layers](https://github.com/sgl-project/sglang/blob/5dce72faae8ccc236e8cbea3a1d1f7075f953e1b/python/sglang/srt/models/nemotron_shortcut.py#L1072-L1088)
bypass its [CPU offloader](https://github.com/sgl-project/sglang/blob/5dce72faae8ccc236e8cbea3a1d1f7075f953e1b/python/sglang/srt/layers/utils/layer_list.py#L110),
and the [MXFP4 checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18)
needs 44.6 GiB for the routed experts alone.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 24.81 s, 170.90 tok/s | **13.09 s, 186.67 tok/s** | 111.71 s, 104.43 tok/s | - | 12.57 s, 77.36 tok/s |
| RTX 4090 (24 GB) | 40.44 s, 115.98 tok/s | **23.83 s, 138.08 tok/s** | 189.77 s, 52.93 tok/s | - | - |
| RTX 5080 (16 GB) | 47.93 s, 68.34 tok/s | 23.68 s, 72.62 tok/s | 289.77 s, 40.46 tok/s | - | **23.03 s, 154.27 tok/s** |

CPU offload makes Nano sensitive to the [host](../bench/prompts/256k.md#hardware-and-builds-behind-the-tables).
For each GPU we measured both flyx modes and, where supported, Basalt on one host.
The RTX 5090 and RTX 4090 llama.cpp results come from earlier hosts.
[Basalt requires a Blackwell primary GPU](https://github.com/jesdga95/basalt/blob/aa496863656d0ba74ea728e7512b834c9cc822a8/docs/platforms.md#L7-L9).

<details>
<summary>flyx, llama.cpp and Basalt server commands</summary>

```sh
# flyx, RTX 5090, RTX 4090, RTX 5080
flyx serve NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --drafter-file mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --ctx 262144 --auto default --sessions 1 --no-vision --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on -t 28 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --moe-cache-fit

# llama.cpp, RTX 4090, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on -t 14 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# Basalt, RTX 5090, RTX 5080
python3 bench/ab/basalt_server.py -- basalt --model Mistral-5-Nano-Preview-MXFP4.basalt \
  --max-context 262144
```

</details>

## How these were measured

Each server ran on the same host as `flyx bench --url`, one at a time. After one warm-up, we took the median of
three requests with identical prompt IDs, zero prefix reuse and 512 output tokens. Output speed is
`511 / (E2E − TTFT)` with times in seconds. It includes layout switches and stream completion.
[Hardware, builds and model files](../bench/prompts/256k.md) differ across setups.
