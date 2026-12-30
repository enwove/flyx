# Benchmarks

Each cell shows **time to first token (TTFT)** and **decode speed** for a 256K coding prompt.
Bold marks the shortest estimated request time, including ties within measurement noise.
A dash means the engine was unsupported or the workload did not fit.

**These results use different engine timers.** The commands below are for rerunning with one HTTP client.
[Prepare `ids.jsonl`](../bench/prompts/256k.md#shared-input) once per model. On the same host, start one server
at a time and run its matching client in a second shell. For flyx, set `level` in both shells and restart the
server between `default` and `aggressive`.

## 1. Qwen3.8-27B

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **44 s, 248 tok/s** | **44 s, 248 tok/s** | 134 s, 38 tok/s | 114 s, 63 tok/s | 50 s, 185 tok/s |
| RTX 4090 (24 GB) | **125 s, 102 tok/s** | **125 s, 102 tok/s** | 182 s, 60 tok/s | - | - |
| RTX 3090 (24 GB) | **381 s, 58 tok/s** | **381 s, 58 tok/s** | 380 s, 16 tok/s | - | - |
| RTX 5080 (16 GB) | 145 s, 37 tok/s | **140 s, 115 tok/s** | 316 s, 22 tok/s | - | - |

<details>
<summary>flyx, llama.cpp, SGLang and Basalt commands</summary>

```sh
level=default  # repeat with aggressive

# flyx, RTX 5090
flyx serve Qwen3.8-27B-NVFP4-MTP-N4_0.gguf \
  --drafter-file Qwen3.8-27B-DFlash2-Q8_0.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# flyx, RTX 4090, RTX 3090
flyx serve Qwen3.8-27B-UD-Q4_K_XL.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# flyx, RTX 5080
flyx serve Qwen3.8-27B-UD-IQ3_XXS.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 15 -tb 15 -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 11 -tb 11 -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ctk q4_0 -ctv q4_0 --fit off -ngl 999 -ngld 999 \
  -md Qwen3.8-27B-DFlash2-Q4_K_M.gguf -ctkd q4_0 -ctvd q4_0 --spec-type draft-dflash2 --spec-draft-n-max 7

# llama.cpp, RTX 3090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 32 -tb 32 -m Qwen3.8-27B-UD-Q4_K_XL.gguf \
  -ctk q4_0 -ctv q4_0 -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 24 -tb 24 -m Qwen3.8-27B-UD-IQ3_XXS.gguf \
  -ctk q4_0 -ctv q4_0 -fitt 256 -ctkd q4_0 -ctvd q4_0 --spec-type draft-mtp --spec-draft-n-max 4

# SGLang, RTX 5090
python3 -m sglang.launch_server --port 30000 --model-path RadixArk/Qwen3.8-27B-NVFP4 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --disable-radix-cache --incremental-streaming-output \
  --mamba-ssm-dtype bfloat16 --max-total-tokens 261200 \
  --kv-cache-dtype nvfp4 --attention-backend trtllm_mha --prefill-kv-cache-dequant-dtype fp8_e4m3 \
  --mem-fraction-static 0.93 --chunked-prefill-size 4096

# Basalt, RTX 5090
python3 bench/ab/basalt_server.py --port 8081 -- \
  basalt --model Qwen3.8-27B-QUASAR-NVFP4.basalt --max-context 262144 --kv int8

# Second shell. Run only the client for the active server.
level=default  # match the flyx server
flyx bench --url http://127.0.0.1:8080 --api flyx --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json "flyx-$level.json"
flyx bench --url http://127.0.0.1:8082 --api llamacpp --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json llamacpp.json
flyx bench --url http://127.0.0.1:30000 --api sglang --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json sglang.json
flyx bench --url http://127.0.0.1:8081 --api basalt --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json basalt.json
```

</details>

## 2. Qwen4-35B-A3B

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **8 s, 731 tok/s** | **8 s, 731 tok/s** | 38 s, 153 tok/s | 13 s, 431 tok/s | 8 s, 860 tok/s |
| RTX 4090 (24 GB) | **21 s, 402 tok/s** | **21 s, 402 tok/s** | 65 s, 99 tok/s | - | - |
| RTX 3090 (24 GB) | **44 s, 260 tok/s** | **44 s, 260 tok/s** | 90 s, 82 tok/s | - | - |
| RTX 5080 (16 GB) | **23 s, 320 tok/s** | **23 s, 320 tok/s** | 63 s, 92 tok/s | - | **22 s, 204 tok/s** |

On the RTX 5080, flyx ran with 14 CPUs and Basalt with 24.

<details>
<summary>flyx, llama.cpp, SGLang and Basalt commands</summary>

```sh
level=default  # repeat with aggressive

# flyx, RTX 5090
flyx serve Qwen4-35B-A3B-NVFP4.gguf \
  --shard ple-Qwen4-35B-A3B-NVFP4.gguf \
  --drafter-file dflash-Qwen4-35B-A3B-Q8_0.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# flyx, RTX 4090, RTX 3090
flyx serve Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --shard Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf \
  --drafter-file dflash-Qwen4-35B-A3B-Q4_K_M.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# flyx, RTX 5080
flyx serve Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  --shard Qwen4-35B-A3B-UD-IQ3_XXS-00002-of-00002.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 15 -tb 15 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 11 -tb 11 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 3090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 32 -tb 32 -m Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 24 -tb 24 -m Qwen4-35B-A3B-UD-IQ3_XXS-00001-of-00002.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# SGLang, RTX 5090
python3 -m sglang.launch_server --port 30000 --model-path RadixArk/Qwen4-35B-A3B-NVFP4 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --disable-radix-cache --incremental-streaming-output \
  --max-total-tokens 261200 \
  --qsa-indexer-dtype fp8_e4m3 --linear-attn-prefill-backend flashinfer --linear-attn-decode-backend flashinfer \
  --mamba-ssm-dtype bfloat16 --ple-offload-embedding --cuda-graph-backend-prefill disabled \
  --speculative-algorithm DFLASH --speculative-draft-model-path RadixArk/Qwen4-35B-A3B-Dflash2 \
  --speculative-dflash-block-size 8 --speculative-draft-kv-cache-dtype bf16 --speculative-use-block-verification \
  --mem-fraction-static 0.95 --chunked-prefill-size 2048

# Basalt, RTX 5090
python3 bench/ab/basalt_server.py --port 8081 -- \
  basalt --model Qwen4-35B-A3B-NVFP4.basalt --max-context 262144 --kv int8 --ple-io ram --drafter dflash2

# Basalt, RTX 5080
python3 bench/ab/basalt_server.py --port 8081 -- \
  basalt --model Qwen4-35B-A3B-STQ-3.000bpw-16GB.basalt --max-context 262144 --kv int8 --ple-io ram --drafter mtp

# Second shell. Run only the client for the active server.
level=default  # match the flyx server
flyx bench --url http://127.0.0.1:8080 --api flyx --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json "flyx-$level.json"
flyx bench --url http://127.0.0.1:8082 --api llamacpp --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json llamacpp.json
flyx bench --url http://127.0.0.1:30000 --api sglang --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json sglang.json
flyx bench --url http://127.0.0.1:8081 --api basalt --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json basalt.json
```

</details>

## 3. Inkling-2-Mini

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 32 s, 256 tok/s | **23 s, 256 tok/s** | 208 s, 102 tok/s | 41 s, 96 tok/s | 32 s, 256 tok/s |
| RTX 4090 (24 GB) | 59 s, 131 tok/s | **46 s, 139 tok/s** | 229 s, 64 tok/s | - | - |
| RTX 3090 (24 GB) | **130 s, 69 tok/s** | **130 s, 69 tok/s** | 394 s, 42 tok/s | - | - |
| RTX 5080 (16 GB) | 64 s, 85 tok/s | **44 s, 81 tok/s** | 293 s, 51 tok/s | - | 61 s, 68 tok/s |

<details>
<summary>flyx, llama.cpp, SGLang and Basalt commands</summary>

```sh
level=default  # repeat with aggressive

# flyx, RTX 5090, RTX 4090, RTX 3090
flyx serve Inkling-2-Mini-UD-Q4_K_XL.gguf \
  --drafter-file dspark-Inkling-2-Mini-Q8_0.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# flyx, RTX 5080
flyx serve Inkling-2-Mini-UD-IQ3_XXS.gguf \
  --drafter-file dspark-Inkling-2-Mini-Q8_0.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 15 -tb 15 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit \
  -md dspark-Inkling-2-Mini-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-dspark --spec-draft-n-max 3

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 11 -tb 11 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 3090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 32 -tb 32 -m Inkling-2-Mini-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 24 -tb 24 -m Inkling-2-Mini-UD-IQ3_XXS.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# SGLang, RTX 5090
SGLANG_OPT_INKLING2_VERIFY_REL_BIAS_KERNEL=1 SGLANG_OPT_DSV41_DSPARK_MID_FOLD=1 \
SGLANG_OPT_DSV41_DSPARK_PREPARE_INPUTS_ONCE=1 SGLANG_OPT_DSV41_DSPARK_SKIP_PREFILLED_INPUTS=1 \
python3 -m sglang.launch_server --port 30000 --model-path thinkingmachines/Inkling-2-Mini \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --disable-radix-cache --incremental-streaming-output \
  --dtype bfloat16 --attention-backend fa4 --page-size 128 \
  --swa-full-tokens-ratio 0.02 --max-total-tokens 261200 --mem-fraction-static 0.95 --chunked-prefill-size 1024

# Basalt, RTX 5090
python3 bench/ab/basalt_server.py --port 8081 -- \
  basalt --model Inkling-2-Mini-NVFP4-MX8.basalt --max-context 262144 --kv fp8

# Basalt, RTX 5080
python3 bench/ab/basalt_server.py --port 8081 -- \
  basalt --model Inkling-2-Mini-NVFP4-MX8.basalt --max-context 262144 --kv fp8 --spec 1

# Second shell. Run only the client for the active server.
level=default  # match the flyx server
flyx bench --url http://127.0.0.1:8080 --api flyx --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json "flyx-$level.json"
flyx bench --url http://127.0.0.1:8082 --api llamacpp --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json llamacpp.json
flyx bench --url http://127.0.0.1:30000 --api sglang --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json sglang.json
flyx bench --url http://127.0.0.1:8081 --api basalt --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json basalt.json
```

</details>

## 4. Gemma 4 26B-A4B

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **43 s, 292 tok/s** | **43 s, 292 tok/s** | 63 s, 68 tok/s | 63 s, 107 tok/s | 59 s, 230 tok/s |
| RTX 4090 (24 GB) | **58 s, 185 tok/s** | **58 s, 185 tok/s** | 68 s, 61 tok/s | 90 s, 105 tok/s | - |
| RTX 3090 (24 GB) | **142 s, 138 tok/s** | **142 s, 138 tok/s** | 145 s, 50 tok/s | 366 s, 34 tok/s | - |
| RTX 5080 (16 GB) | **83 s, 173 tok/s** | **83 s, 173 tok/s** | 142 s, 56 tok/s | - | 109 s, 137 tok/s |

<details>
<summary>flyx, llama.cpp, SGLang and Basalt commands</summary>

```sh
level=default  # repeat with aggressive

# flyx, RTX 5090, RTX 4090, RTX 3090
flyx serve gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  --drafter-file mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# flyx, RTX 5080
flyx serve gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf \
  --drafter-file mtp-gemma-4-26B-A4B-it-Q8_0.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 15 -tb 15 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 --fit off -ngl 999 -ngld 999 \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 11 -tb 11 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999 \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 3090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 32 -tb 32 -m gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf \
  -ctk q8_0 -ctv q8_0 -b 4096 -ub 4096 --fit off -ngl 999 -ngld 999 \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 24 -tb 24 -m gemma-4-26B-A4B-it-UD-IQ3_XXS.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit \
  -md mtp-gemma-4-26B-A4B-it-Q8_0.gguf -ctkd q8_0 -ctvd q8_0 --spec-type draft-mtp --spec-draft-n-max 4

# SGLang, RTX 5090
python3 -m sglang.launch_server --port 30000 --model-path nvidia/Gemma-4-26B-A4B-NVFP4 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --disable-radix-cache --incremental-streaming-output \
  --max-total-tokens 261200 \
  --moe-runner-backend flashinfer_cutlass --speculative-moe-runner-backend flashinfer_cutlass \
  --speculative-algorithm NEXTN --speculative-draft-model-path google/gemma-4-26B-A4B-it-assistant \
  --speculative-num-steps 4 --speculative-num-draft-tokens 5 --speculative-eagle-topk 1 \
  --mem-fraction-static 0.9 --chunked-prefill-size 8192

# SGLang, RTX 4090
python3 -m sglang.launch_server --port 30000 --model-path dhruvil237/gemma-4-26B-A4B-it-W4A16 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --disable-radix-cache --incremental-streaming-output \
  --max-total-tokens 261200 \
  --kv-cache-dtype fp8_e4m3 --disable-prefill-cuda-graph --swa-full-tokens-ratio 0.02 \
  --speculative-algorithm NEXTN --speculative-draft-model-path google/gemma-4-26B-A4B-it-assistant \
  --speculative-num-steps 3 --speculative-num-draft-tokens 4 --speculative-eagle-topk 1 \
  --mem-fraction-static 0.95 --chunked-prefill-size 4096

# SGLang, RTX 3090
python3 -m sglang.launch_server --port 30000 --model-path dhruvil237/gemma-4-26B-A4B-it-W4A16 --trust-remote-code \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --disable-radix-cache --incremental-streaming-output \
  --max-total-tokens 261200 \
  --disable-prefill-cuda-graph --swa-full-tokens-ratio 0.02 \
  --mem-fraction-static 0.98 --chunked-prefill-size 2048

# Basalt, RTX 5090
python3 bench/ab/basalt_server.py --port 8081 -- \
  basalt --model Gemma-4-26B-A4B-it-NVFP4-F8.basalt --max-context 262144 --kv fp8 --suffix-draft 0

# Basalt, RTX 5080
python3 bench/ab/basalt_server.py --port 8081 -- \
  basalt --model Gemma-4-26B-A4B-it-NVFP4-F8.basalt --max-context 262144 --kv fp8

# Second shell. Run only the client for the active server.
level=default  # match the flyx server
flyx bench --url http://127.0.0.1:8080 --api flyx --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json "flyx-$level.json"
flyx bench --url http://127.0.0.1:8082 --api llamacpp --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json llamacpp.json
flyx bench --url http://127.0.0.1:30000 --api sglang --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json sglang.json
flyx bench --url http://127.0.0.1:8081 --api basalt --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json basalt.json
```

</details>

## 5. Muse Glimmer 1.5 30B

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 47 s, 201 tok/s | **38 s, 213 tok/s** | 66 s, 68 tok/s | 102 s, 202 tok/s | 47 s, 220 tok/s |
| RTX 4090 (24 GB) | 110 s, 136 tok/s | **95 s, 121 tok/s** | 115 s, 116 tok/s | 134 s, 39 tok/s | - |
| RTX 3090 (24 GB) | 270 s, 76 tok/s | 270 s, 76 tok/s | **249 s, 39 tok/s** | 326 s, 38 tok/s | - |
| RTX 5080 (16 GB) | 137 s, 83 tok/s | 120 s, 87 tok/s | 192 s, 35 tok/s | - | **115 s, 133 tok/s** |

<details>
<summary>flyx, llama.cpp, SGLang and Basalt commands</summary>

```sh
level=default  # repeat with aggressive

# flyx, RTX 5090
flyx serve Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --drafter-file dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# flyx, RTX 4090, RTX 3090
flyx serve Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --drafter-file dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# flyx, RTX 5080
flyx serve Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
  --drafter-file dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf \
  --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
  --port 8080 --ui none --no-monitor

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 15 -tb 15 -m Muse-Glimmer-1.5-30B-NVFP4.gguf \
  -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 11 -tb 11 -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  --fit off -ngl 999 -ngld 999 \
  -md dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf -ctkd f16 -ctvd f16 --spec-type draft-dflash2 --spec-draft-n-max 7

# llama.cpp, RTX 3090
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 32 -tb 32 -m Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf \
  -b 2048 -ub 2048 --fit off -ngl 999 -ngld 999

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on --no-mmproj -t 24 -tb 24 -m Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf \
  -ctk q4_0 -ctv q4_0 \
  -md dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf -ctkd q4_0 -ctvd q4_0 --spec-type draft-dflash2 --spec-draft-n-max 7

# SGLang, RTX 5090
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
python3 -m sglang.launch_server --port 30000 --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --disable-radix-cache --incremental-streaming-output \
  --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm DFLASH --speculative-draft-model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant \
  --speculative-draft-model-quantization modelopt_fp4 --speculative-draft-kv-cache-dtype bf16 \
  --speculative-num-draft-tokens 16 --mem-fraction-static 0.88 --chunked-prefill-size 6144

# SGLang, RTX 4090
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
python3 -m sglang.launch_server --port 30000 --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --disable-radix-cache --incremental-streaming-output \
  --kv-cache-dtype bf16 \
  --mem-fraction-static 0.93 --chunked-prefill-size 2048

# SGLang, RTX 3090
SGLANG_ALLOW_OVERWRITE_LONGER_CONTEXT_LEN=1 \
python3 -m sglang.launch_server --port 30000 --model-path meta-models/Muse-Glimmer-1.5-30B-NVFP4 \
  --context-length 262144 --max-running-requests 1 --cuda-graph-max-bs-decode 1 \
  --disable-radix-cache --incremental-streaming-output \
  --kv-cache-dtype fp8_e4m3 \
  --mem-fraction-static 0.85 --chunked-prefill-size 8192

# Basalt, RTX 5090
python3 bench/ab/basalt_server.py --port 8081 -- \
  basalt --model Muse-Glimmer-1.5-30B-NVFP4.basalt --max-context 262144 --kv int8

# Basalt, RTX 5080
python3 bench/ab/basalt_server.py --port 8081 -- \
  basalt --model Muse-Glimmer-1.5-30B-STQ-3.00bpw-Attn3.50.basalt --max-context 262144 --kv nvfp4 --spec 16 \
  --vram-reserve-mib 300

# Second shell. Run only the client for the active server.
level=default  # match the flyx server
flyx bench --url http://127.0.0.1:8080 --api flyx --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json "flyx-$level.json"
flyx bench --url http://127.0.0.1:8082 --api llamacpp --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json llamacpp.json
flyx bench --url http://127.0.0.1:30000 --api sglang --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json sglang.json
flyx bench --url http://127.0.0.1:8081 --api basalt --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json basalt.json
```

</details>

## 6. Mistral 5 Nano

Nano needs CPU offload on all three GPUs. [SGLang's Nano layers](https://github.com/sgl-project/sglang/blob/5dce72faae8ccc236e8cbea3a1d1f7075f953e1b/python/sglang/srt/models/nemotron_shortcut.py#L1072-L1088)
bypass its [CPU offloader](https://github.com/sgl-project/sglang/blob/5dce72faae8ccc236e8cbea3a1d1f7075f953e1b/python/sglang/srt/layers/utils/layer_list.py#L110),
and the [MXFP4 checkpoint](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/001e8a39c5a0559a4da5683056bcc5547f0a2a18)
needs 44.6 GiB for the routed experts alone.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 23.56 s, 198.97 tok/s | 13.55 s, 217.42 tok/s | 158 s, 86 tok/s | - | **12.54 s, 268.95 tok/s** |
| RTX 4090 (24 GB) | 34 s, 93 tok/s | **24 s, 101 tok/s** | 206 s, 51 tok/s | - | - |
| RTX 5080 (16 GB)¹ | 43.74 s, 55.27 tok/s | **25.66 s, 63.04 tok/s** | 338 s, 36 tok/s | - | 50.62 s, 35.91 tok/s |

¹ On the RTX 5080, flyx needed a [test build with a RAM allowance](../bench/prompts/256k.md) and Basalt read experts from disk.
llama.cpp ran on a different host.

<details>
<summary>flyx, llama.cpp and Basalt commands</summary>

```sh
level=default  # repeat with aggressive

# flyx, RTX 5090, RTX 4090, RTX 5080
# Set WARM_CACHE to the saved cache directory on the RTX 5090 and RTX 5080. Leave it unset on the RTX 4090.
(
  if [ -n "${WARM_CACHE:-}" ]; then
    cache=$(mktemp -d) || exit 1
    trap 'rm -rf -- "$cache"' EXIT
    cp -a "$WARM_CACHE/." "$cache/" || exit 1
    export XDG_CACHE_HOME="$cache"
  fi
  flyx serve NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
    --drafter-file mtp-NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
    --ctx 262144 --no-vision --auto "$level" --sessions 1 --no-batch \
    --port 8080 --ui none --no-monitor -v
)

# llama.cpp, RTX 5090
llama-server --port 8082 -c 262144 -np 1 -fa on --jinja -t 13 -tb 13 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  --moe-cache-fit

# llama.cpp, RTX 4090
llama-server --port 8082 -c 262144 -np 1 -fa on --jinja -t 14 -tb 14 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# llama.cpp, RTX 5080
llama-server --port 8082 -c 262144 -np 1 -fa on --jinja -t 14 -tb 14 -m NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf \
  -ctk q8_0 -ctv q8_0 --moe-cache-fit

# Basalt, RTX 5090 and RTX 5080
python3 bench/ab/basalt_server.py --port 8081 -- \
  basalt --model Mistral-5-Nano-Preview-MXFP4.basalt --max-context 262144

# Second shell. Run only the client for the active server.
level=default  # match the flyx server
flyx bench --url http://127.0.0.1:8080 --api flyx --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json "flyx-$level.json"
flyx bench --url http://127.0.0.1:8082 --api llamacpp --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json llamacpp.json
flyx bench --url http://127.0.0.1:8081 --api basalt --prompts ids.jsonl -n 512 --warmup 1 --repeat 3 --json basalt.json
```

</details>

## How these were measured

The [recorded runs](https://github.com/enwove/flyx/blob/d11b2959b786746937c0f16e7af496ad08dcb2e8/docs/benchmarks.md)
ranked estimated time as `TTFT + 512 / (tok/s)`. flyx excluded the layout switch after the first token from decode.
For reruns, report median client TTFT and output rate (`511 / (E2E - TTFT)` with times in seconds).
Rank by median end-to-end time (E2E), including stream completion.
