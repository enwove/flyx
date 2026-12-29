# Benchmarks

Each cell shows **time to first token** and **decode speed**. Bold marks the fastest whole request,
including ties within measurement noise. A dash means the engine is unsupported or the workload did not fit.

## 1. Qwen3.8-27B

### Coding with a 256K prompt

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **44 s, 248 tok/s** | **44 s, 248 tok/s** | 134 s, 38 tok/s | 114 s, 63 tok/s | 50 s, 185 tok/s |
| RTX 4090 (24 GB) | **125 s, 102 tok/s** | **125 s, 102 tok/s** | 182 s, 60 tok/s | - | - |
| RTX 3090 (24 GB) | **381 s, 58 tok/s** | **381 s, 58 tok/s** | 380 s, 16 tok/s | - | - |
| RTX 5080 (16 GB) | 145 s, 37 tok/s | **140 s, 115 tok/s** | 316 s, 22 tok/s | - | - |

## 2. Qwen4-35B-A3B

### Coding with a 256K prompt

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **8 s, 731 tok/s** | **8 s, 731 tok/s** | 38 s, 153 tok/s | 13 s, 431 tok/s | 8 s, 860 tok/s |
| RTX 4090 (24 GB) | **21 s, 402 tok/s** | **21 s, 402 tok/s** | 65 s, 99 tok/s | - | - |
| RTX 3090 (24 GB) | **44 s, 260 tok/s** | **44 s, 260 tok/s** | 90 s, 82 tok/s | - | - |
| RTX 5080 (16 GB) | **23 s, 320 tok/s** | **23 s, 320 tok/s** | 63 s, 92 tok/s | - | **22 s, 204 tok/s** |

On the RTX 5080, flyx ran with 14 CPUs and Basalt with 24.

## 3. Inkling-2-Mini

### Coding with a 256K prompt

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 32 s, 256 tok/s | **23 s, 256 tok/s** | 208 s, 102 tok/s | 41 s, 96 tok/s | 32 s, 256 tok/s |
| RTX 4090 (24 GB) | 59 s, 131 tok/s | **46 s, 139 tok/s** | 229 s, 64 tok/s | - | - |
| RTX 3090 (24 GB) | **130 s, 69 tok/s** | **130 s, 69 tok/s** | 394 s, 42 tok/s | - | - |
| RTX 5080 (16 GB) | 64 s, 85 tok/s | **44 s, 81 tok/s** | 293 s, 51 tok/s | - | 61 s, 68 tok/s |

## 4. Gemma 4 26B-A4B

### Coding with a 256K prompt

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | **43 s, 292 tok/s** | **43 s, 292 tok/s** | 63 s, 68 tok/s | 63 s, 107 tok/s | 59 s, 230 tok/s |
| RTX 4090 (24 GB) | **58 s, 185 tok/s** | **58 s, 185 tok/s** | 68 s, 61 tok/s | 90 s, 105 tok/s | - |
| RTX 3090 (24 GB) | **142 s, 138 tok/s** | **142 s, 138 tok/s** | 145 s, 50 tok/s | 366 s, 34 tok/s | - |
| RTX 5080 (16 GB) | **83 s, 173 tok/s** | **83 s, 173 tok/s** | 142 s, 56 tok/s | - | 109 s, 137 tok/s |

## 5. Muse Glimmer 1.5 30B

### Coding with a 256K prompt

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 47 s, 201 tok/s | **38 s, 213 tok/s** | 66 s, 68 tok/s | 102 s, 202 tok/s | 47 s, 220 tok/s |
| RTX 4090 (24 GB) | 110 s, 136 tok/s | **95 s, 121 tok/s** | 115 s, 116 tok/s | 134 s, 39 tok/s | - |
| RTX 3090 (24 GB) | 270 s, 76 tok/s | 270 s, 76 tok/s | **249 s, 39 tok/s** | 326 s, 38 tok/s | - |
| RTX 5080 (16 GB) | 137 s, 83 tok/s | 120 s, 87 tok/s | 192 s, 35 tok/s | - | **115 s, 133 tok/s** |

## 6. Mistral 5 Nano

### Coding with a 256K prompt

NemoChonk-Nano-95B-A7B's experts take 52 GB,
so on each of these GPUs most of them stay in host memory and cross the PCIe link as the rounds need them.
It was not measured on an RTX 3090.

| GPU | flyx `--auto` | flyx `--auto aggressive` | llama.cpp | SGLang | Basalt |
|---|---:|---:|---:|---:|---:|
| RTX 5090 (32 GB) | 23.73 s, 181.85 tok/s | 13.54 s, 191.95 tok/s | 158 s, 86 tok/s | - | **12.54 s, 268.95 tok/s** |
| RTX 4090 (24 GB) | 34 s, 93 tok/s | **24 s, 101 tok/s** | 206 s, 51 tok/s | - | - |
| RTX 5080 (16 GB)¹ | 43.74 s, 55.27 tok/s | **25.66 s, 63.04 tok/s** | 338 s, 36 tok/s | - | 50.62 s, 35.91 tok/s |

¹ On the RTX 5080, flyx used a test-only RAM allowance and Basalt read experts from disk.
llama.cpp ran on a different host.

## How these were measured

One request per GPU, about 260,000 tokens of C++ source and 512 tokens of greedy generation.
Whole request time is the first-token delay plus 512 divided by decode speed.
flyx uses [automatic settings](models.md#automatic-settings---auto). Other engines use the fastest configuration tested.
[Hardware, model files and commands](../bench/prompts/256k.md).
