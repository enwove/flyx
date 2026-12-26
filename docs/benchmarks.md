# Benchmarks

Reproducible measurements of `flyx` (decode and prefill, long context and needle recall, speculative drafters, and other engines on the same GPU and prompts) with exact hardware, models, and commands.

Each section is one model, or one family of drafters, on the hardware it was measured on: its setup, the results, notes
on them, then the commands that reproduce them. Every table names its GPU, driver and workload; decoding is
greedy unless a section says otherwise, rates are tokens a second, and "tokens a round" counts what one
speculative round accepted. Wherever a section says so, every drafted answer was checked against plain decoding's,
token for token.

1. [Qwen3.8-27B on consumer GPUs](#1-qwen38-27b-on-consumer-gpus): decode and prefill on four cards, `flyx bench` on six, coding at 262K context, needle recall, DFlash2 ring memory.
2. [Inkling-2-Mini with DSpark on consumer GPUs](#2-inkling-2-mini-with-dspark-on-consumer-gpus): plain against DSpark decode, prefill, Windows startup.
3. [Speculative drafters on the RTX PRO 6000](#3-speculative-drafters-on-the-rtx-pro-6000): DSpine, DFlash2, DFlash and MTP on Qwen3.8-27B and Qwen3-8B; EAGLE-4; against Tencent's and SGLang's implementations; Gemma 4's assistants as stored or in NVFP4 (and on an H100).
4. [gpt-oss-20b against llama.cpp, vLLM and SGLang](#4-gpt-oss-20b-against-llamacpp-vllm-and-sglang-rtx-pro-6000-rtx-5090): prefill, decode and accuracy for each activation format.
5. [Gemma 4 against llama.cpp, vLLM and SGLang](#5-gemma-4-against-llamacpp-vllm-and-sglang-rtx-pro-6000): every size and format each engine serves, short prompts and a 200K-token one, plain and with Google's assistant.
6. [Muse Glimmer 1.5 30B and Qwen4-35B-A3B on five GPUs (v0.4.1)](#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041): five-GPU decode with DFlash2, 4K and 32K 2-bit StrataFlux, INT4-Q4_K, and Gate 4 token-ID verification.
7. [Mistral 5 (NemoChonk) against llama.cpp](#7-mistral-5-nemochonk-against-llamacpp-rtx-pro-6000-rtx-5090): Nano with every weight on the GPU and with its experts in host memory, Flash with its experts in host memory, plain and with the MTP.
8. [Benchmarking tools in this repo](#8-benchmarking-tools-in-this-repo).

---

## 1. Qwen3.8-27B on consumer GPUs

The 27B from the GGUF files a user downloads for each card (the hardware tables name them).

### Decode and prefill on four GPUs

Linux runs used CUDA 13.0.88 on Ubuntu 24.04 with PTX JIT disabled; Windows runs used native Windows 11 (WDDM).

| GPU | Driver | Power limit | Qwen3.8-27B GGUF | GPU weight GB | Effective / rated GB/s | Share |
|---|---|---:|---|---:|---:|---:|
| RTX 5090 32 GB | 615.71.09 | 575 W | NVFP4-MTP-N4_0 | 14.77 | 1,385 / 1,792 | 77.3% |
| RTX 4090 24 GB | 595.91.07 | 450 W | UD-Q4_K_XL | 16.81 | 830 / 1,008 | 82.4% |
| RTX 3090 24 GB | 595.71.05 | 350 W | UD-Q4_K_XL | 16.81 | 719 / 936 | 76.9% |
| RTX 5070 Ti 16 GB | 610.88 | 300 W | UD-IQ3_XXS | 10.28 | 707 / 896 | 78.9% |

Effective bandwidth estimates bytes read per token from GPU weight size times plain decode rate. The range was 76.9%–82.4% of rated bandwidth. Verbose Linux runs recorded graph execution for every round, with zero eager fallbacks, including on the 3090 using the compatible sm_80 cubin.

Mixed decode uses the three built-in prompts, 128 tokens each. Linux ran their JSONL equivalents to capture IDs (one warm-up, then the median of three runs). Windows ran the built-in benchmark once per mode. Its mixed record omits token IDs. Linux mixed IDs and all four cards' separate single-code-prompt OFF/ON IDs matched. Each Qwen file includes MTP. DFlash2 used the same Q4_K_M companion on all cards. Rates are tokens/s.

| GPU | Mixed plain | Mixed MTP | Mixed DFlash2 | Mixed all | First code prompt plain / DFlash2 | 5,791-token prefill |
|---|---:|---:|---:|---:|---:|---:|
| RTX 5090 | 93.8 | 286.6 | 315.5 | 323.9 | 93.8 / 565.5 | 15,496 |
| RTX 4090 | 49.4 | 158.0 | 171.6 | 165.6 | 49.5 / 305.7 | 2,678 |
| RTX 3090 | 42.8 | 121.7 | 131.2 | 125.0 | 42.8 / 234.1 | 954 |
| RTX 5070 Ti | 68.8 | 167.2 | 154.4 | 156.1 | 68.8 / 332.8 | — |

The 5090 used W4A4 prefill on the NVFP4 target. On the same prompt, explicit `--activations exact` (BF16 inputs) gave 3,602 tok/s on the first pass and 3,598 on the second. At 128,000 input tokens, plain decode reached 73.4 tok/s and MTP reached 203.8 tok/s with identical output text over 256 tokens.

#### Commands for the four-GPU runs

Set `Q` to the Qwen file in the hardware table (akopytko's NVFP4 GGUF or Unsloth's UD GGUF) and `D` to z-lab's `Qwen3.8-27B-DFlash2-Q4_K_M.gguf`. From the repository root, run the following in Bash. For the Windows mixed timing, omit `--prompts mixed3.jsonl` to use the built-in workload. For repeated measurements, warm up each variant once and alternate their order over three repetitions.

```bash
cat > mixed3.jsonl <<'JSONL'
{"question": "Write a Python function that parses an ISO 8601 date string without using datetime, with tests."}
{"question": "Explain how a CPU cache works to a new engineer, with a concrete example of a cache miss."}
{"question": "Copy this list exactly, one item per line: alpha, bravo, charlie, delta, echo, foxtrot, golf, hotel, india, juliet, kilo, lima, mike, november, oscar, papa, quebec, romeo, sierra, tango, uniform, victor, whiskey."}
JSONL
export CUDA_DISABLE_PTX_JIT=1
common=(--backend cuda --no-vision --ctx 4096 --temperature 0 --seed 42 --ignore-eos)
for mode in plain mtp dflash2 all; do
  case "$mode" in
    plain) opts=(--no-spec --no-lookup) ;;
    mtp) opts=(--drafter mtp) ;;
    *) opts=(--drafter "$mode" --drafter-file "$D") ;;
  esac
  flyx bench "$Q" "${common[@]}" "${opts[@]}" --prompts mixed3.jsonl -n 128 --json "mixed-$mode.json"
done
for mode in plain dflash2; do
  opts=(--no-spec)
  if [[ $mode == dflash2 ]]; then opts=(--drafter dflash2 --drafter-file "$D"); fi
  flyx bench "$Q" "${common[@]}" --prompts bench/prompts/code_short.jsonl --limit 1 --no-lookup "${opts[@]}" -n 128
done
runner=(--backend cuda --no-vision --chat --no-think --seed 42 --temperature 0 --ignore-eos)
flyx run "$Q" "${runner[@]}" --no-spec --no-lookup --ctx 8192 -f bench/prompts/prompt_6k.txt -n 16
flyx run "$Q" "${runner[@]}" --no-spec --ctx 8192 -f bench/prompts/prompt_6k.txt -n 32 --activations exact -v
python bench/prompts/make_coding_prompt.py --flyx flyx --model "$Q" --tokens 128000 -o long128k.txt
flyx run "$Q" "${runner[@]}" --ctx 131072 -f long128k.txt --no-spec --no-lookup -n 256 -v
flyx run "$Q" "${runner[@]}" --ctx 131072 -f long128k.txt --drafter mtp -n 256 -v
```

### `flyx bench` on six GPUs

On the machines of the [262K coding runs](#coding-at-262k-context) below, across `flyx bench`'s 3 fixed mixed prompts (33..79 tokens, 128 new tokens each, greedy `tok/s`; `--ctx 4096` on 16 GB GPUs):

```sh
./bin/flyx bench MODEL.gguf --no-spec -n 128 --json
./bin/flyx bench MODEL.gguf --drafter mtp -n 128 --json
./bin/flyx bench MODEL.gguf --drafter dflash2 --drafter-file z-lab/Qwen3.8-27B-DFlash2 -n 128 --json
./bin/flyx bench MODEL.gguf --drafter all     --drafter-file z-lab/Qwen3.8-27B-DFlash2 -n 128 --json
```

#### RTX 5090 (32 GB, `575 W`, driver `615.71.09`): Drafter Modes (`NVFP4`)

| Model | `flyx` plain | `flyx` + MTP | `flyx` + DFlash2 | `flyx` + both | Best Speedup |
|---|---:|---:|---:|---:|---:|
| `NVFP4` (`15.72 GB`) | **94.0** | **282.7** (`4.10 tok/rnd`) | **311.6** (`4.10 tok/rnd`) | **310.3** (`4.28 tok/rnd`) | **3.3x** |

#### All 6 Consumer GPUs: Plain vs Built-In MTP (`flyx bench -n 128`)

| GPU | Model | `flyx` plain (`tok/s`) | `flyx` + MTP (`tok/s`) | Speedup |
|---|---|---:|---:|---:|
| **RTX 5090** (32 GB) | `NVFP4` | **94.0** | **282.7** (`4.10 tok/rnd`) | **3.0x** |
| **RTX 5080** (16 GB) | `UD-IQ3_XXS` | **71.0** | **183.9** (`3.97 tok/rnd`) | **2.6x** |
| **RTX 5070 Ti** (16 GB, WSL2) | `UD-IQ3_XXS` | **58.6** | **150.4** (`3.93 tok/rnd`) | **2.6x** |
| **RTX 4090** (24 GB) | `UD-Q4_K_XL` | **49.6** | **154.2** (`4.43 tok/rnd`) | **3.1x** |
| **RTX 4080** (16 GB) | `UD-IQ3_XXS` | **53.9** | **140.9** (`3.97 tok/rnd`) | **2.6x** |
| **RTX 3090** (24 GB, 300 W) | `UD-Q4_K_XL` | **41.0** | **108.2** (`4.23 tok/rnd`) | **2.6x** |

Important caveats:
- **Drafted speed depends on workload predictability.** Code and structured output accept more drafts per round (`5.0–5.9 tok/rnd`) than mixed/prose prompts (`3.9–4.4 tok/rnd`).
- **Single-user latency focus:** Concurrent requests share decode rounds (`1.12x` aggregate throughput at 2 requests, `1.30x` at 4 requests on 27B 4-bit), but `flyx` is optimized for single-request latency rather than high-concurrency batching.

### Coding at 262K context

Full native context (`--ctx max` = `262,144` tokens), CUDA `13.0`, per-GPU tuning tables, built-in **MTP** speculative decoding (plus `MTP + DFlash2` on RTX 5090 `NVFP4`); the RTX 5070 Ti ran its 256K prompt on native Windows 11 and its 1K and 128K prompts under WSL2:

- **RTX 5090 (Blackwell native FP4):** [`akopytko/Qwen3.8-27B-NVFP4-GGUF`](https://huggingface.co/akopytko/Qwen3.8-27B-NVFP4-GGUF) `Qwen3.8-27B-NVFP4-MTP-N4_0.gguf` (`NVFP4`, `15.72 GB` file, `15.20 GB` GPU weights; 504 GGML NVFP4 tensors executing on native `sm_120a` W4A4 FP4 tensor cores in prefill + built-in MTP).
- **24 GB GPUs (RTX 4090, RTX 3090):** [`unsloth/Qwen3.8-27B-GGUF`](https://huggingface.co/unsloth/Qwen3.8-27B-GGUF) `UD-Q4_K_XL` (`17.66 GB` file, `17.24 GB` GPU weights).
- **16 GB GPUs (RTX 5080, RTX 5070 Ti, RTX 4080):** `unsloth/Qwen3.8-27B-GGUF:UD-IQ3_XXS` (`10.93 GB` file).

#### Workload & Reproducible Commands

Each prompt embeds a calibration passphrase at 50% depth inside tracked C++ repository sources (about 1K, 128K and 256K tokens; the results table gives each) and asks the model to recall the passphrase and write a fresh 512-token pure-Python ISO 8601 date/timestamp parser with unit tests (greedy decoding; no repeated Python code in the prompt so prompt-lookup hits stay at 0–3 rounds).

```sh
# 1. Generate deterministic 1K / 128K / 256K prompts from this repository
python bench/prompts/make_coding_prompt.py --flyx ./bin/flyx --model MODEL.gguf --tokens 1024   -o prompt_1k.txt
python bench/prompts/make_coding_prompt.py --flyx ./bin/flyx --model MODEL.gguf --tokens 131072 -o prompt_128k.txt
python bench/prompts/make_coding_prompt.py --flyx ./bin/flyx --model MODEL.gguf --tokens 260000 -o prompt_256k.txt

# 2. Run greedy coding benchmark at full native 262K context
./bin/flyx run MODEL.gguf \
  --drafter mtp --ctx max --chat --no-think -n 512 --ignore-eos -v -f prompt_128k.txt
```

#### Hardware & Automatic 262K Memory Placement

| GPU | Model | VRAM / TDP / Driver | Automatic 262K (`--ctx max`) K/V placement |
|---|---|---|---|
| **RTX 5090** | `NVFP4` (`15.72 GB`) | `32,607 MiB` · `575 W` · driver `615.71.09` | Full `262,144` tokens exact FP8 K/V on GPU (`9.64 GB` VRAM); W4A4 NVFP4 prefill |
| **RTX 5080** | `UD-IQ3_XXS` (`10.93 GB`) | `16,303 MiB` · `360 W` · driver `610.57.04` | `43,008` tokens on GPU (`4.49 GB`) + `219,136` in RAM (`8.55 GB`); exact to `75,776`, then 2-bit StrataFlux + exact hot reads |
| **RTX 5070 Ti** (Win11) | `UD-IQ3_XXS` (`10.93 GB`) | `16,303 MiB` · `300 W` · driver `610.88` · 32 GB RAM | `16,384` tokens on GPU (`3.71 GB`, `14.89 GB` WDDM budget) + `245,760` in RAM (`9.70 GB` incl. checkpoints); exact to `123,203` (`strata_from=123203`), then 2-bit StrataFlux + exact hot reads |
| **RTX 5070 Ti** (WSL2) | `UD-IQ3_XXS` (`10.93 GB`) | `16,303 MiB` · `300 W` · driver `610.88` | `2,048` tokens on GPU (`2.42 GB`, `13.51 GB` WSL2/WDDM budget) + `260,096` in RAM (`10.62 GB`); exact to `34,816`, then 2-bit StrataFlux + exact hot reads |
| **RTX 4090** | `UD-Q4_K_XL` (`17.66 GB`) | `24,564 MiB` · `450 W` · driver `590.48.01` | `88,064` tokens on GPU + `174,080` in RAM; exact to `120,832`, then 2-bit StrataFlux + exact hot reads |
| **RTX 4080** | `UD-IQ3_XXS` (`10.93 GB`) | `16,376 MiB` · `340 W` · driver `580.178.04` | `43,008` tokens on GPU (`4.49 GB`) + `219,136` in RAM (`8.55 GB`); exact to `75,776`, then 2-bit StrataFlux + exact hot reads |
| **RTX 3090** | `UD-Q4_K_XL` (`17.66 GB`) | `24,576 MiB` · `300 W` cap · driver `595.58.03` | `92,160` tokens on GPU (`6.14 GB`) + `169,984` in RAM (`6.94 GB`); exact to `124,928`, then 2-bit StrataFlux + exact hot reads |

#### Coding Results Across RTX 50 / 40 / 30 Series (Greedy, 512 New Tokens)

| GPU | Model & Drafter | Context (prompt tokens) | Prefill | Prefill (`tok/s`) | Decode (`tok/s`) | `tok/rnd` (`drafts/rnd`) | Needle recall |
|---|---|---|---:|---:|---:|---:|:---:|
| **RTX 5090** (32 GB) | `NVFP4` + MTP | 1K (`1,022`) | **`0.06 s`** | **`17,090.3`** | **350.2** | `5.27` (`6.8`) | pass |
| **RTX 5090** (32 GB) | `NVFP4` + MTP | 128K (`131,081`) | **`29.70 s`** | **`4,414.0`** | **228.7** | `5.27` (`7.0`) | pass |
| **RTX 5090** (32 GB) | `NVFP4` + MTP | 256K (`260,049`) | **`103.09 s`** | **`2,522.5`** | **164.5** | `4.96` (`6.8`) | pass |
| **RTX 5090** (32 GB) | `NVFP4` + MTP & DFlash2 | 1K (`1,022`) | `0.10 s` | `9,883.9` | **365.0** | `5.06` (`6.7`) | pass |
| **RTX 5090** (32 GB) | `NVFP4` + MTP & DFlash2 | 128K (`131,081`) | `30.06 s` | `4,361.1` | **273.1** | `5.74` (`7.0`) | pass |
| **RTX 5080** (16 GB) | `UD-IQ3_XXS` + MTP | 1K (`1,022`) | `0.44 s` | `2,312.7` | **225.9** | `5.06` (`6.2`) | pass |
| **RTX 5080** (16 GB) | `UD-IQ3_XXS` + MTP | 128K (`131,081`) | `100.64 s` | `1,302.4` | **161.0** | `5.27` (`6.7`) | pass |
| **RTX 5080** (16 GB) | `UD-IQ3_XXS` + MTP | 256K (`260,049`) | `283.49 s` | `917.3` | **105.8** | `3.84` (`5.6`) | pass |
| **RTX 5070 Ti** (16 GB, WSL2) | `UD-IQ3_XXS` + MTP | 1K (`1,022`) | `0.63 s` | `1,611.2` | **167.4** | `4.48` (`5.0`) | pass |
| **RTX 5070 Ti** (16 GB, WSL2) | `UD-IQ3_XXS` + MTP | 128K (`131,081`) | `135.09 s` | `970.3` | **104.6** | `5.21` (`6.5`) | pass |
| **RTX 5070 Ti** (16 GB, Win11) | `UD-IQ3_XXS` + MTP | 256K (`260,051`) | `330.37 s` | `787.2` | **113.5** | `4.82` (`6.3`) | pass |
| **RTX 4090** (24 GB) | `UD-Q4_K_XL` + MTP | 1K (`1,022`) | `0.37 s` | `2,763.7` | **193.6** | `5.94` (`9.0`) | pass |
| **RTX 4090** (24 GB) | `UD-Q4_K_XL` + MTP | 128K (`131,081`) | `85.10 s` | `1,540.4` | **155.9** | `5.94` (`8.3`) | pass |
| **RTX 4090** (24 GB) | `UD-Q4_K_XL` + MTP | 256K (`260,049`) | `241.20 s` | `1,078.2` | **122.7** | `5.06` (`6.9`) | pass |
| **RTX 4080** (16 GB) | `UD-IQ3_XXS` + MTP | 1K (`1,022`) | `0.55 s` | `1,864.3` | **172.3** | `5.11` (`6.1`) | pass |
| **RTX 4080** (16 GB) | `UD-IQ3_XXS` + MTP | 128K (`131,081`) | `127.00 s` | `1,032.2` | **111.0** | `4.29` (`5.9`) | pass |
| **RTX 4080** (16 GB) | `UD-IQ3_XXS` + MTP | 256K (`260,049`) | `358.46 s` | `725.5` | **99.0** | `4.69` (`6.4`) | pass |
| **RTX 3090** (24 GB, 300 W) | `UD-Q4_K_XL` + MTP | 1K (`1,022`) | `1.15 s` | `888.1` | **135.8** | `5.49` (`7.6`) | pass |
| **RTX 3090** (24 GB, 300 W) | `UD-Q4_K_XL` + MTP | 128K (`131,081`) | `254.71 s` | `514.6` | **97.5** | `5.55` (`7.3`) | pass |
| **RTX 3090** (24 GB, 300 W) | `UD-Q4_K_XL` + MTP | 256K (`260,049`) | `694.67 s` | `374.3` | **68.1** | `4.41` (`6.4`) | pass |

Note: the RTX 5070 Ti's 256K row (`512` tokens in `4,501.9 ms`, `106` rounds, `lookup 3`) ran on native Windows 11 Pro (`10.0.26300`, 32 GB RAM) with `flyx.exe`; it recalled the needle verbatim (`# Calibration verification passphrase: emerald-falcon-4829`).

### Needle-in-a-Haystack recall

To verify that neither default FP8 K/V nor tiered Host-RAM + 2-bit StrataFlux attention degrades long-range retrieval, we verified single-needle recall (`5%`, `25%`, `50%`, `75%`, `95%` depths across `32K–256K` plus `1K / 128K / 256K` 50%-depth recall on every GPU) and 4-needle simultaneous retrieval at `256K` (`ALPHA` / `BETA` / `GAMMA` / `DELTA` embedded at `10%`, `35%`, `65%`, `90%` depth): **51/51 (100%) exact recall across all 6 consumer GPUs, zero failures**. The RTX 5070 Ti's grids ran under WSL2.

```sh
# Generate and run the 256K 4-needle NIAH prompt
python bench/prompts/make_coding_prompt.py --flyx ./bin/flyx --model MODEL.gguf --tokens 260000 --multi-needle -o niah_256k.txt
./bin/flyx run MODEL.gguf --drafter mtp --ctx max --chat --no-think -n 96 -v -f niah_256k.txt
```

| GPU | Model & K/V Attention Mode | Single-Needle Recall | Multi-Needle at 256K (4 keys) | Total |
|---|---|---:|---:|---:|
| **RTX 5090** (32 GB) | `NVFP4` · Full 262K GPU exact FP8 | `3/3` (`1K / 128K / 256K` @ `50%`) | `4/4` | **7/7 (100%)** |
| **RTX 5080** (16 GB) | `UD-IQ3_XXS` · 43K GPU + 219K RAM, 2-bit StrataFlux > 75K | `5/5` (`256K` @ `5%–95%`) | — | **5/5 (100%)** |
| **RTX 5070 Ti** (16 GB, WSL2) | `UD-IQ3_XXS` · 2K GPU + 260K RAM, 2-bit StrataFlux > 34K | `5/5` (`256K` @ `5%–95%`) | `4/4` | **9/9 (100%)** |
| **RTX 4090** (24 GB) | `UD-Q4_K_XL` · 88K GPU + 174K RAM, 2-bit StrataFlux > 120K | `20/20` (`32K–256K` @ `5%–95%`) | `4/4` | **24/24 (100%)** |
| **RTX 4080** (16 GB) | `UD-IQ3_XXS` · 43K GPU + 219K RAM, 2-bit StrataFlux > 75K | `3/3` (`1K / 128K / 256K` @ `50%`) | — | **3/3 (100%)** |
| **RTX 3090** (24 GB, 300 W) | `UD-Q4_K_XL` · 92K GPU + 170K RAM, 2-bit StrataFlux > 124K | `3/3` (`1K / 128K / 256K` @ `50%`) | — | **3/3 (100%)** |

### DFlash2 ring memory

With a 17,993-token prompt and 20,480-token context, single-session memory (decimal GB, flat → ring) fell from 1.87 → 1.51 on the 3090 and 4090, 1.82 → 1.46 on the 5070 Ti (0.36 GB saved), and 1.82 → 1.52 on the 5090. Flat and ring output IDs matched. With 59,976 prompt tokens and a 65,536-token context on the 5090, the same comparison gave 4.24 → 3.02 GB (1.22 GB saved), with identical text and accepted tokens each round.

With `Q` and `D` as in the [four-GPU commands](#commands-for-the-four-gpu-runs) above, the 60K comparison:

```bash
export CUDA_DISABLE_PTX_JIT=1
runner=(--backend cuda --no-vision --chat --no-think --seed 42 --temperature 0 --ignore-eos)
python bench/prompts/make_coding_prompt.py --flyx flyx --model "$Q" --tokens 60000 -o long60k.txt
for ring in 0 1; do
  flyx run "$Q" "${runner[@]}" --ctx 65536 -f long60k.txt --drafter dflash2 --drafter-file "$D" --no-lookup --backend-opt dflash_ring="$ring" -n 256 -v
done
```

For the 20K ring comparison, build the single JSONL prompt from the three repository fixtures in their original order. The prefix and blank lines are part of the input.

```bash
python - <<'PY'
from pathlib import Path
import json
root = Path("bench/prompts")
files = ["long.txt", "prompt_6k.txt", "summarize_tree_verification.txt"]
body = "\n\n".join((root / name).read_text(encoding="utf-8") for name in files)
question = "Summarize the following text and code in detail:\n\n" + body
Path("ring.jsonl").write_text(json.dumps({"question": question}) + "\n", encoding="utf-8")
PY
for ring in 0 1; do
  flyx bench "$Q" --backend cuda --no-vision --ctx 20480 --kv-method exact --no-lookup --temperature 0 --seed 42 --ignore-eos --prompts ring.jsonl -n 128 --drafter dflash2 --drafter-file "$D" --backend-opt dflash_ring="$ring" --json "ring-$ring.json" -v
done
```

---

## 2. Inkling-2-Mini with DSpark on consumer GPUs

On the four GPUs of [section 1's hardware table](#decode-and-prefill-on-four-gpus).

### Decode: plain against Markov DSpark

The target was `Inkling-2-Mini-UD-IQ3_XXS.gguf`, the companion `dspark-Inkling-2-Mini-Q8_0.gguf`. Each cell shows plain → DSpark decode tok/s on the same GPU, with exact KV reads and lookup disabled. All four GPUs matched prompt IDs, output IDs and output lengths between plain and DSpark for every prompt in the warm-up and three measured runs. On the 4090 and 3090 the fused and generic paths matched on all eight chat prompts.

| GPU | chat_short, 8 × 128 | code_short, 8 × 384 |
|---|---:|---:|
| RTX 5090 | 225.5 → 259.8 | 228.5 → 438.9 |
| RTX 4090 | 166.7 → 202.9 | 167.9 → 322.4 |
| RTX 3090 | 126.2 → 136.5 | 126.9 → 222.0 |
| RTX 5070 Ti | 150.9 → 169.3 | 153.6 → 276.2 |

The RTX 4090 decode runs used a 500 W limit and driver 595.91.07, the RTX 3090 decode runs 350 W and driver 580.178.04. The ranges below cover the three measured runs. Speedups use the unrounded rates. The single-prompt rows used the first `chat_short` prompt (`--limit 1 -n 128`) once per mode.

| GPU | Workload | Plain tok/s (min–max) | DSpark tok/s (min–max) | DSpark tokens/round | Speedup |
|---|---|---:|---:|---:|---:|
| RTX 4090 | Chat, 8 × 128 | 166.6–166.7 | 202.7–202.9 | 1.79 | 1.217× |
| RTX 4090 | Code, 8 × 384 | 167.9–168.0 | 321.6–322.6 | 3.38–3.39 | 1.920× |
| RTX 4090 | First chat prompt, 1 × 128 | 166.5 | 257.2 | 2.76 | 1.545× |
| RTX 3090 | Chat, 8 × 128 | 126.1–126.4 | 135.8–139.0 | 1.60–1.67 | 1.082× |
| RTX 3090 | Code, 8 × 384 | 126.8–127.0 | 220.9–222.7 | 3.48–3.49 | 1.749× |
| RTX 3090 | First chat prompt, 1 × 128 | 126.1 | 180.1 | 2.82 | 1.429× |

### Prefill

On the 6,293-token Inkling prefill workload (same input file, different tokenizer), the 3090, 4090 and 5090 reached 1,829, 3,855 and 5,409 tok/s respectively.

### Windows startup and dashboard latency

On the 5070 Ti, three fresh Inkling plain processes with warm OS file cache took 2,381, 2,353 and 2,347 ms from spawn to first visible text (median **2,353 ms**). In a separate live dashboard request the active drafter read **dspark · q8**. The server decoded **237.8 tok/s** (128 tokens, 3.34 tokens/round). Client time to first streamed content was 106 ms.

### Commands

Set `I` and `S` to the two Inkling files above from Unsloth, and run the following in Bash from the repository root. For repeated measurements, warm up each variant once and alternate their order over three repetitions.

```bash
export CUDA_DISABLE_PTX_JIT=1
common=(--backend cuda --no-vision --ctx 4096 --temperature 0 --seed 42 --ignore-eos)
for set in chat_short code_short; do
  n=128
  if [[ $set == code_short ]]; then n=384; fi
  for mode in plain dspark; do
    opts=(--no-spec)
    if [[ $mode == dspark ]]; then opts=(--drafter dspark --drafter-file "$S"); fi
    flyx bench "$I" "${common[@]}" --kv-method exact --no-lookup --prompts "bench/prompts/$set.jsonl" --limit 8 -n "$n" "${opts[@]}" --json "$set-$mode.json"
  done
done
runner=(--backend cuda --no-vision --chat --no-think --seed 42 --temperature 0 --ignore-eos)
flyx run "$I" "${runner[@]}" --no-spec --no-lookup --ctx 8192 -f bench/prompts/prompt_6k.txt -n 16
```

To repeat the Windows startup measurement, time the process through its first visible reply with the OS cache warm. For the live measurement, start the server below and stream a chat completion for `Write a detailed Python ISO 8601 parser with unit tests. Start with code.` with thinking disabled, temperature 0, seed 42 and a 128-token limit.

```bash
flyx run "$I" --backend cuda --ctx 4096 --no-spec --no-lookup --chat --no-think --temperature 0 --seed 42 --ignore-eos -p "Reply with the single letter A." -n 4 -v
flyx serve "$I" --drafter dspark --drafter-file "$S" --no-lookup --ctx 4096 --host 127.0.0.1 --port 18080 --no-browser --no-monitor
```

---

## 3. Speculative drafters on the RTX PRO 6000

Drafters on one RTX PRO 6000 Blackwell each: every drafted answer checked against plain decoding's, and DSpine and
EAGLE-4 against their authors' own implementations in SGLang. Gemma 4's assistants are measured here only as stored
against NVFP4, on an H100 too; their answers against plain decoding's and their speed against the other engines are
in [section 5](#5-gemma-4-against-llamacpp-vllm-and-sglang-rtx-pro-6000).

### Block drafters on Qwen3.8-27B and Qwen3-8B: DSpine, DFlash2, DFlash, MTP

One RTX PRO 6000 Blackwell Server Edition (96 GB, driver `595.112.07`; flyx Release,
`cmake --preset dev -DFLYX_CUDA_ARCHS=120-real` with CUDA 13.0's `nvcc`), greedy, thinking off unless said, up to 1024
new tokens a prompt, each prompt in a fresh session, every row of both tables from one run of this build:

- **Qwen3.8-27B**: `QUASAR-QAT/Qwen3.8-27B-QUASAR-NVFP4` (`4a22293a`, its MTP layer kept; `a07bf63e` changes its README
  alone), converted once with `z-lab/Qwen3.8-27B-DFlash2` (`50307d4c`, block 8) and once with
  `tencent/Qwen3.8-27B-DSpine-b16` (`260a6c23`).
- **Qwen3-8B**: `Qwen/Qwen3-8B` (`b968826d`, BF16), converted once with `tencent/Qwen3-8B-DSpine-b16` (`3b1e69d0`) and
  once with `z-lab/Qwen3-8B-DFlash-b16` (`9b41424b`; DFlash, DFlash2's block without its convolutions or selector, the
  baseline the DSpine authors compare against).
- **Prompts**: `bench/prompts/eval_sets.py` (the first 30 of GSM8K, MATH-500, HumanEval, MBPP and MT-Bench's first
  turns; the datasets at `740312ad`, `6e4ed1a2`, `7dce6050`, `4bb6404f`, `e3a795c5`) and
  `bench/prompts/chat_short.jsonl` (24). With thinking on, GSM8K and MBPP as token ids (`--think`): on the 27B the
  first 20 of each, on Qwen3-8B the first 30 (no opener: Qwen3's template writes none). The files' md5:

| set | md5 | set | md5 |
|---|---|---|---|
| `sets/gsm8k.jsonl` | `7c0efd4094ef6297d20e53756b54cfb9` | `sets/mtbench.jsonl` | `d6bf690974020dd78ebcf3f8c9dcc743` |
| `sets/math500.jsonl` | `0b6b13d8ec07f297d3e816121ea91f84` | `sets/chat_short.jsonl` | `abd29de8b71aa54b54b3f3a6f611d768` |
| `sets/humaneval.jsonl` | `ca05864a11736e1b4c9a1ad70faa674a` | `think27/gsm8k_think.jsonl` | `118b57a6ab4d61aeedcd9cc0cef67608` |
| `sets/mbpp.jsonl` | `eb6c14653c0ad6ed0c70c12f0190085b` | `think27/mbpp_think.jsonl` | `dfceded8edf146478b3bdf97b2fb81a5` |
| `think8/gsm8k_think.jsonl` | `8f5a581f7847fa9a2f46784c86302719` | `think8/mbpp_think.jsonl` | `7bf491c7c25897f9fb0883b9fa35368c` |

```sh
for d in openai/gsm8k HuggingFaceH4/MATH-500 openai/openai_humaneval google-research-datasets/mbpp \
         HuggingFaceH4/mt_bench_prompts; do hf download --repo-type dataset $d --local-dir hf/${d#*/}; done
python -I bench/prompts/eval_sets.py hf/ sets/ && cp bench/prompts/chat_short.jsonl sets/
python -I bench/prompts/eval_sets.py hf/ think27/ --n 20 --think Qwen3.8-27B-QUASAR-NVFP4/tokenizer.json --opener $'<think>\n'
python -I bench/prompts/eval_sets.py hf/ think8/ --think Qwen3-8B/tokenizer.json
PYTHONPATH=python/convert python -m flyx_convert --model Qwen3.8-27B-QUASAR-NVFP4 --draft Qwen3.8-27B-DFlash2 -o q27-dflash2.flyx
PYTHONPATH=python/convert python -m flyx_convert --model Qwen3.8-27B-QUASAR-NVFP4 --draft Qwen3.8-27B-DSpine-b16 -o q27-dspine.flyx
PYTHONPATH=python/convert python -m flyx_convert --model Qwen3-8B --draft Qwen3-8B-DSpine-b16 -o q8-dspine.flyx
PYTHONPATH=python/convert python -m flyx_convert --model Qwen3-8B --draft Qwen3-8B-DFlash-b16 -o q8-dflash.flyx
# S: each set of sets/ (and of think27/ or think8/ for the thinking rows); R.json: each run's record
flyx bench q27-dflash2.flyx --prompts S -n 1024 --json R.json --no-spec                 # plain (q27-dspine.flyx too)
flyx bench q27-dflash2.flyx --prompts S -n 1024 --json R.json --drafter mtp
flyx bench q27-dflash2.flyx --prompts S -n 1024 --json R.json --drafter dflash2         # chosen widths
flyx bench q27-dflash2.flyx --prompts S -n 1024 --json R.json --drafter dflash2 --width 7 --no-lookup   # and 15
flyx bench q27-dspine.flyx --prompts S -n 1024 --json R.json --drafter dspine           # and --width 15 --no-lookup
flyx bench q8-dspine.flyx --prompts S -n 1024 --json R.json --no-spec                   # plain
flyx bench q8-dspine.flyx --prompts S -n 1024 --json R.json --drafter dspine            # and --width 15 --no-lookup
flyx bench q8-dflash.flyx --prompts S -n 1024 --json R.json --no-spec                   # plain (DFlash's file)
flyx bench q8-dflash.flyx --prompts S -n 1024 --json R.json --drafter dflash            # and --width 15 --no-lookup
# DSpine from its exact weights (both models, GSM8K):
flyx bench q27-dspine.flyx --prompts sets/gsm8k.jsonl -n 1024 --json R.json --drafter dspine --width 15 \
  --no-lookup --backend-opt draft_weights=exact
# every drafted record against the plain record of its file: the same answers, token for token
python -I bench/ab/same_runs.py R.json PLAIN.json --answers-only
```

Decode `tok/s` (tokens a round). Every drafted answer is plain decoding's, token for token, in every configuration
(`same_runs.py --answers-only`; the 27B: 174 prompts and 40 with thinking on; the 8B: 234).

| Qwen3.8-27B | plain | MTP | DFlash2 | DSpine | DFlash2, 7 drafts | DFlash2, 15 drafts | DSpine, 15 drafts |
|---|---:|---:|---:|---:|---:|---:|---:|
| GSM8K | 81.5 | 308.3 (5.79) | 426.3 (6.75) | 388.4 (6.08) | 419.4 (6.20) | **445.8** (8.26) | 408.7 (7.51) |
| MATH-500 | 81.7 | 297.5 (5.40) | 421.6 (6.69) | 375.9 (5.86) | 413.0 (6.08) | **427.6** (7.87) | 378.3 (6.91) |
| HumanEval | 81.0 | 444.9 (10.55) | 610.6 (11.88) | 618.4 (12.09) | 478.5 (7.35) | 591.1 (11.65) | **634.2** (12.48) |
| MBPP | 80.8 | 285.6 (5.57) | 391.9 (6.26) | 389.9 (6.30) | 395.2 (6.00) | **401.4** (7.67) | 394.1 (7.47) |
| MT-Bench | 81.5 | 196.3 (3.13) | 227.4 (3.35) | 203.7 (3.03) | **229.3** (3.37) | 191.8 (3.51) | 173.4 (3.15) |
| chat | 81.6 | 217.7 (3.54) | **263.4** (3.94) | 238.0 (3.57) | 259.4 (3.81) | 219.4 (4.01) | 203.4 (3.69) |
| GSM8K, thinking | 81.5 | | | | **378.6** (5.60) | 363.7 (6.72) | 376.9 (6.93) |
| MBPP, thinking | 82.0 | | | | 423.0 (6.23) | **437.3** (8.05) | 429.2 (7.85) |

- A round costs DSpine what it costs DFlash2 at each width (the engine's load-time timings: 13.98 / 14.64 / 17.99 ms
  for 3 / 7 / 15 drafts against 13.88 / 14.57 / 18.01; plain decoding's 12.25), and DSpine's NVFP4 layer copies beside
  the NVFP4 target accept as its exact weights do (`draft_weights=exact`; GSM8K at 15 drafts: 7.51 against 7.49
  tokens a round, 408.7 against 354.2 tok/s).
- At 15 drafts, flyx's DFlash2 (its block of 8 stretched to 16 rows) accepts more than DSpine (its block of 16) on
  GSM8K (8.26 against 7.51 tokens a round) and fewer on HumanEval (11.65 against 12.48); at its own 7 drafts DFlash2
  accepts less (6.20 against 7.51; with thinking on 5.60 against 6.93). Its first drafts are accepted less often than
  DFlash2's (GSM8K, the first: 0.912 against 0.948; seven deep: 0.419 against 0.567, DFlash2 at 7 drafts). The faster
  of the two depends on the text: DSpine on HumanEval, DFlash2 on math, MBPP and chat.
- Chosen every round, DSpine's widths stay mostly at 7 drafts where 15 give more (GSM8K: 388.4 against 408.7 tok/s):
  a fresh session's acceptance per position starts from the controller's prior (0.8 - 0.02 i), and a reply of a few
  hundred tokens seldom reaches positions past 7 to learn them.

| Qwen3-8B | plain | DFlash | DSpine | DFlash, 15 drafts | DSpine, 15 drafts | Tencent's plugin (SGLang), 15 drafts |
|---|---:|---:|---:|---:|---:|---:|
| GSM8K | 87.7 | 417.5 (5.86) | 649.5 (9.16) | 428.8 (6.12) | **684.4** (9.92) | 659.2 (10.00) |
| MATH-500 | 87.9 | 483.5 (6.87) | 581.3 (8.25) | 494.7 (7.06) | **601.1** (8.63) | 592.3 (8.81) |
| HumanEval | 87.9 | 424.8 (5.98) | 514.0 (7.19) | 434.9 (6.18) | **543.8** (7.81) | 531.3 (7.85) |
| MBPP | 87.8 | 418.5 (5.89) | 487.1 (6.79) | 431.4 (6.15) | **520.9** (7.50) | 513.5 (7.58) |
| MT-Bench | 87.6 | 195.8 (2.67) | **262.2** (3.51) | 190.7 (2.71) | 253.1 (3.61) | 242.1 (3.58) |
| chat | 87.8 | 233.9 (3.20) | 322.9 (4.37) | 230.5 (3.26) | **324.7** (4.62) | 306.1 (4.57) |
| GSM8K, thinking | 88.2 | 234.4 (3.18) | 301.5 (4.03) | 232.8 (3.28) | **305.0** (4.34) | 294.5 (4.39) |
| MBPP, thinking | 87.7 | 225.1 (3.06) | **270.2** (3.56) | 221.5 (3.13) | 262.6 (3.73) | 248.5 (3.76) |

- DFlash's round costs what DSpine's does (the load-time timings: 13.65 / 13.91 / 14.75 ms for 3 / 7 / 15 drafts
  against 13.06 / 13.30 / 14.55; plain decoding's 11.54), and DSpine accepts 1.2 to 1.6 times as many tokens a round
  and is that much faster: GSM8K at 15 drafts 9.92 against 6.12 tokens a round, 684.4 against 428.8 tok/s.
- On GSM8K DSpine accepts about what its authors report (at 15 drafts 9.92 tokens a round from its NVFP4 layer copies,
  10.03 from its exact weights; theirs 10.55), DFlash too (6.12; theirs 6.32); on MT-Bench both less (3.61 and 2.71
  against 5.63 and 4.26), in the same ratio.

**Against Tencent's own implementation.** Their SGLang plugin (`Tencent/DSpine` at `d037a9b`; Python 3.12, CUDA 13.0)
on the same GPU, model and drafter snapshots, the same prompts token for token (each flyx plain record's
`prompt_ids`), greedy, one request at a time, its README's Qwen3-8B server but for the attention backends
(FlashAttention 3 does not run on sm_120):

```sh
pip install sglang==0.5.22 torch==2.14.1 flashinfer-python==0.7.1 && pip install --no-deps -e DSpine
python -m sglang.launch_server --model-path Qwen3-8B --speculative-algorithm DSPINE \
  --speculative-draft-model-path Qwen3-8B-DSpine-b16 --speculative-num-draft-tokens 16 --dtype bfloat16 \
  --attention-backend flashinfer --speculative-draft-attention-backend triton --page-size 1 \
  --mem-fraction-static 0.65 --context-length 8192 --max-running-requests 8 --cuda-graph-bs-decode 1 2 4 8 \
  --trust-remote-code
python -I bench/ab/server_bench.py plain_gsm8k.json --api sglang --json sglang_gsm8k.json
```

Its column was measured on another RTX PRO 6000 Blackwell Server Edition (driver `620.70.06`). flyx on that host,
DSpine at 15 drafts: GSM8K 682.5, MATH-500 604.2, HumanEval 545.8, MBPP 523.5, MT-Bench 254.4, chat 326.2 tok/s,
within 0.5% of this table's. Against the plugin at 15 drafts flyx is 1.4-6.1% faster on every set (8.3% on MT-Bench
with widths chosen every round), at about the same tokens a round: its round is shorter. Every flyx answer is plain decoding's; SGLang's speculative answers were
its own plain decoding's in 8 of the 30 GSM8K prompts (`--same-as` a run of the server without `--speculative-*`).

### EAGLE-4 on Qwen3.8-27B BF16 against SGLang's EAGLE-4 (RTX PRO 6000 Workstation)

One RTX PRO 6000 Blackwell Workstation Edition (96 GB, 600 W, driver `615.71.09`, a rented instance; flyx built with
`cmake --preset dev` (this GPU's `sm_120`) with CUDA 13.0's `nvcc`, its GEMMs from
`variants/sm120/tables/rtxpro6000ws.toml`), greedy, thinking off, up to 256 new tokens a prompt, each prompt in a fresh
session; the six sets of the block-drafter tables above (the same md5s; 174 prompts).

- **Model**: `Qwen/Qwen3.8-27B` (`37561816`, BF16, its MTP layer kept), converted with
  `EAGLE-Corp/Qwen3.8-27B-EAGLE4` (`f58a5985`, `LlamaForCausalLMEagle4`: one layer over the taps 4, 32 and 60, a
  rank-128 candidate head).
- **SGLang**: the EAGLE-4 release's SGLang (`0.5.23.dev252+eagle`, its `EAGLE_HARNESS` worker) on the same GPU and
  checkpoints, `--speculative-num-steps 12 --speculative-eagle-topk 4 --speculative-num-draft-tokens 16` (its
  configuration for this drafter), `--disable-overlap-schedule --mem-fraction-static 0.92 --context-length 16384`, fed
  flyx's own prompt token ids one request at a time (`bench/ab/server_bench.py --api sglang`, which counts decode
  speed as flyx bench does).

```sh
PYTHONPATH=python/convert python -m flyx_convert --model Qwen3.8-27B --draft Qwen3.8-27B-EAGLE4 -o q38-e4.flyx
flyx bench q38-e4.flyx --prompts S -n 256 --json R.json --no-spec                     # plain
flyx bench q38-e4.flyx --prompts S -n 256 --json R.json --drafter mtp
flyx bench q38-e4.flyx --prompts S -n 256 --json R.json --drafter eagle4              # its trees and chains
flyx bench q38-e4.flyx --prompts S -n 256 --json R.json --drafter eagle4 --no-draft-trees
sglang serve --model-path Qwen3.8-27B --speculative-algorithm EAGLE_HARNESS --speculative-draft-model-path \
  Qwen3.8-27B-EAGLE4 --speculative-num-steps 12 --speculative-eagle-topk 4 --speculative-num-draft-tokens 16 ...
python -I bench/ab/server_bench.py PLAIN.json --api sglang --json SGL.json [--same-as SGL_PLAIN.json]
```

Decode `tok/s` (tokens a round). Every flyx answer is its plain decoding's, token for token, in every configuration
(174 of 174); SGLang's EAGLE-4 answers are its own plain decoding's on 123 of 174 (chat 13 of 24, GSM8K 23 of 30,
HumanEval 30, MATH-500 22, MBPP 26, MT-Bench 9 of 30).

| Qwen3.8-27B BF16 | flyx plain | flyx MTP | flyx EAGLE-4, chains | flyx EAGLE-4 | SGLang plain | SGLang EAGLE-4 |
|---|---:|---:|---:|---:|---:|---:|
| chat (24) | 30.7 | 90.9 (3.48) | 86.8 (3.15) | 97.5 (3.79) | 28.8 | **98.5** (4.09) |
| GSM8K | 30.7 | 149.0 (6.31) | 163.5 (6.42) | **168.3** (6.70) | 28.8 | 161.2 (7.08) |
| HumanEval | 30.5 | 225.7 (9.85) | 254.1 (10.35) | **257.7** (10.45) | 28.8 | 225.4 (9.97) |
| MATH-500 | 30.7 | 137.1 (5.67) | 147.9 (5.72) | **156.5** (6.21) | 28.7 | 147.2 (6.43) |
| MBPP | 30.4 | 138.1 (5.95) | 161.8 (6.54) | **168.3** (6.88) | 28.8 | 160.0 (7.01) |
| MT-Bench | 30.7 | 83.2 (3.15) | 81.8 (2.94) | **88.2** (3.38) | 28.8 | 87.2 (3.60) |
| all 174 | 30.6 | 121.5 | 126.2 | **134.7** | 28.8 | 130.4 |

flyx's tokens a round include its prompt-lookup rounds; SGLang's are its EAGLE-4 rounds'. flyx's EAGLE-4 drafts are
NVFP4 (`draft_weights=auto` beside a BF16 target), its trees of 15 drafts (a beam of 4 for 10 steps, the chain of 7
first), chosen every round with its chains of 1 to 15 and lookup rounds by cost and acceptance; a round of 15 costs
38.7 ms against plain decoding's 32.5 (SGLang: 34.7 ms a token plain). Pinned to its trees (`--cycle`), chat gives
99.4 tok/s (3.93); without the chain first in the tree (pure best-first), 100.7 (4.00), which leaves the controller
nothing to learn the chain's acceptance from. flyx's plain decoding is SGLang's +6% from the bf16 skinny GEMMs' interleaved
spans (`kernels/gemm_decode.cu`): a block's warps read neighbouring 32-value spans of its rows instead of 16 streams a
chunk apart, 24.6 -> 30.6 tok/s on this GPU (the 27B's decode GEMMs 1.1-1.35 -> 1.4-1.6 TB/s of 1.65 its copies reach).

### Gemma 4's assistants: linears as stored or in NVFP4 (RTX PRO 6000, H100)

Measured before the unified loader (#263) and not measured again since; the models and assistants below load on
CUDA through their ModelTree ([models](models.md#gemma-4-on-cuda)).

Under `draft_weights=auto` the CUDA backend keeps the float linears of an MTP drafter on its target's K/V as stored
where the drafter is 512 wide or narrower, and reads a wider one's in NVFP4, as MTP's (`loader/bind.cpp`,
`resolve_draft_quant`). Gemma 4's E2B and E4B assistants are 256 wide, the 12B's and 31B's 1024; these runs decided
the rule. One RTX PRO 6000 Blackwell Server Edition (96 GB) and one H100 80GB HBM3, both driver `620.70.06`, flyx
built for each (`-DFLYX_CUDA_ARCHS=120-real` and `90-real`) with CUDA 13.4's `nvcc`; greedy, up to 256 new tokens a
prompt, each prompt in a fresh session; the six sets of the block-drafter tables above (the same md5s; 174 prompts),
the 12B and the 31B on GSM8K and chat. On each GPU every model and set ran four times in one container, as stored,
NVFP4, NVFP4, as stored; a mode's two runs are counted together, and the four gave the same tokens.

- **Models**: `unsloth/gemma-4-E2B-it-GGUF` (`0314792d`: `gemma-4-E2B-it-BF16.gguf`, `gemma-4-E2B-it-Q4_K_M.gguf`),
  `unsloth/gemma-4-E4B-it-GGUF` (`bfc15c38`: `gemma-4-E4B-it-BF16.gguf`), `unsloth/gemma-4-12b-it-GGUF` (`fc034cff`:
  `gemma-4-12b-it-BF16.gguf`), `unsloth/gemma-4-31B-it-GGUF` (`c1ac76e9`: `gemma-4-31B-it-Q8_0.gguf`).
- **Assistants**, from their directories (bf16): `google/gemma-4-E2B-it-assistant` (`2d874ef7`) and
  `google/gemma-4-E4B-it-assistant` (`8d0031ea`), their heads clustered; `google/gemma-4-12B-it-assistant`
  (`3b0b0a4a`) and `google/gemma-4-31B-it-assistant` (`627c5ec1`), their heads picked from a 1-bit copy.

```sh
# M: the model's GGUF file; A: its assistant's directory; S: each set.  As stored (the 256-wide assistants under
# auto), then in NVFP4.  The 1024-wide ones' as-stored runs: a build whose assistant block asks for its linears as
# stored (float_weights EXACT in models/gemma4/assistant.cpp), which keeps the 1-bit head copy that auto makes and
# draft_weights=exact leaves out.
flyx bench M --prompts S -n 256 --json R.json --drafter mtp --drafter-file A --no-lookup
flyx bench M --prompts S -n 256 --json R.json --drafter mtp --drafter-file A --no-lookup --backend-opt draft_weights=nvfp4
```

Decode `tok/s` (tokens a round); the faster of each GPU's pair in bold.

| Model | set | RTX PRO 6000, as stored | NVFP4 | H100, as stored | NVFP4 |
|---|---|---:|---:|---:|---:|
| E2B `BF16` | GSM8K | **759.5 (4.63)** | 701.6 (4.18) | **713.8 (4.63)** | 661.6 (4.18) |
| E2B `BF16` | MATH-500 | **749.5 (4.56)** | 690.1 (4.03) | **693.7 (4.57)** | 651.4 (3.96) |
| E2B `BF16` | HumanEval | **776.4 (5.00)** | 758.5 (4.78) | **724.5 (4.98)** | 705.8 (4.73) |
| E2B `BF16` | MBPP | **725.4 (4.39)** | 661.9 (3.85) | **670.0 (4.38)** | 620.2 (3.85) |
| E2B `BF16` | MT-Bench | **426.6 (2.17)** | 412.2 (2.08) | **417.5 (2.12)** | 399.7 (2.02) |
| E2B `BF16` | chat | **455.9 (2.36)** | 430.4 (2.17) | **442.2 (2.29)** | 416.7 (2.18) |
| E2B `BF16` | all 6 | **623.5 (3.55)** | 586.9 (3.26) | **591.2 (3.50)** | 558.1 (3.22) |
| E4B `BF16` | GSM8K | **529.3 (5.39)** | 498.9 (4.91) | **546.4 (5.37)** | 517.3 (4.84) |
| E4B `BF16` | MATH-500 | **500.4 (5.02)** | 460.3 (4.44) | **519.0 (4.90)** | 473.7 (4.38) |
| E4B `BF16` | HumanEval | **579.7 (6.24)** | 547.3 (5.71) | **591.5 (6.22)** | 553.6 (5.67) |
| E4B `BF16` | MBPP | **494.0 (4.95)** | 463.9 (4.54) | **501.8 (4.85)** | 481.8 (4.46) |
| E4B `BF16` | MT-Bench | **271.6 (2.37)** | 258.9 (2.24) | **298.0 (2.31)** | 284.8 (2.17) |
| E4B `BF16` | chat | **296.8 (2.60)** | 280.0 (2.42) | **322.3 (2.55)** | 304.8 (2.37) |
| E4B `BF16` | all 6 | **418.7 (3.98)** | 394.1 (3.67) | **441.4 (3.92)** | 416.5 (3.60) |
| E2B `Q4_K_M` | GSM8K | **938.2 (4.34)** | 895.9 (4.00) | **835.6 (4.17)** | 796.8 (3.81) |
| E2B `Q4_K_M` | MATH-500 | **918.2 (4.28)** | 866.8 (3.78) | **811.3 (4.02)** | 771.2 (3.59) |
| E2B `Q4_K_M` | HumanEval | **933.5 (4.55)** | 893.8 (4.17) | **825.9 (4.29)** | 791.2 (4.06) |
| E2B `Q4_K_M` | MBPP | **895.7 (4.17)** | 840.6 (3.66) | **787.0 (3.85)** | 757.6 (3.48) |
| E2B `Q4_K_M` | MT-Bench | **570.8 (2.04)** | 557.0 (1.96) | **525.9 (1.90)** | 503.0 (1.78) |
| E2B `Q4_K_M` | chat | **607.7 (2.30)** | 572.7 (2.08) | **540.6 (1.98)** | 521.6 (1.86) |
| E2B `Q4_K_M` | all 6 | **791.6 (3.35)** | 754.4 (3.07) | **706.2 (3.08)** | 676.3 (2.85) |
| 12B `BF16` | GSM8K | 275.7 (6.59) | **292.5 (6.68)** | 343.5 (6.38) | **350.4 (6.37)** |
| 12B `BF16` | chat | 167.9 (3.44) | **173.1 (3.44)** | 217.2 (3.33) | **221.7 (3.34)** |
| 31B `Q8_0` | GSM8K | 198.0 (7.14) | **206.0 (7.18)** | 262.0 (6.07) | **265.2 (6.05)** |
| 31B `Q8_0` | chat | 121.6 (3.71) | **124.0 (3.70)** | 180.4 (3.50) | **181.1 (3.48)** |

- NVFP4 costs the 256-wide assistants 8% of their tokens a round (all six sets together: E2B's 3.26 against 3.55 on
  the RTX PRO 6000, E4B's 3.67 against 3.98; on the H100 3.22 against 3.50 and 3.60 against 3.92), while their
  drafter weights take 0.01 GB of the GPU in NVFP4 against 0.02 as stored (the backend's report, `-v`). As stored
  they are 2-10% faster on every set on both GPUs.
- The 1024-wide assistants accept as many in NVFP4 (within 1.5% a round) from a fraction of the bytes (0.09 GB
  against 0.31 for the 12B's, 0.11 against 0.40 for the 31B's): NVFP4 is as fast or faster on both sets on both
  GPUs, 2-6% on the RTX PRO 6000 and 1-2% on the H100, where the 31B's chat is even (180.7 and 180.1 tok/s as
  stored, 180.9 and 181.2 in NVFP4).

---

## 4. gpt-oss-20b against llama.cpp, vLLM and SGLang (RTX PRO 6000, RTX 5090)

One RTX PRO 6000 Blackwell Server Edition in the cloud (96 GB, driver `620.70.06`); flyx built with
`cmake --preset dev -DFLYX_CUDA_ARCHS=120-real` and CUDA 13.0; greedy, up to 1024 new tokens a prompt, each prompt alone
and in a fresh session, section 3's prompt sets, the chat template as flyx renders it (harmony, its default reasoning),
every engine fed the same token ids. Each flyx mode ran on the same GPU as the engine whose activations it matches,
right after it (the engine stopped first); `mxfp8` and `mxfp8/q8` on another such GPU, alone:

- **llama.cpp** (`2a8bf0f5`, CUDA 12.9; `llama-server -ngl 999 -c 8192 -np 1 -fa on`) and **flyx**:
  `ggml-org/gpt-oss-20b-GGUF` at `41e8a94d`, `gpt-oss-20b-MXFP4.gguf` (sha256 `27cd6c43...6ae35901`: MXFP4 experts,
  Q8_0 attention, embedding and head). llama.cpp's experts take 8-bit inputs (`q8_1`), as flyx's `q8`.
- **vLLM** 0.34.0 (FlashInfer attention; Marlin MXFP4 MoE: bf16 inputs, flyx's `bf16`) and **SGLang** 0.5.23
  (FlashInfer's CUTLASS MXFP4 MoE: MXFP8 inputs, flyx's `mxfp8`), CUDA 12.9: `openai/gpt-oss-20b` at `6cee5e81` (the
  same MXFP4 experts, bf16 elsewhere); each the faster of its runs with its prefix cache (the default) and without
  (`--no-enable-prefix-caching`, `--disable-radix-cache`).

`--activations` (docs/models.md, Precision) names the experts' inputs as PREFILL/DECODE; `mxfp8/q8` has no engine of
its own (MXFP8 in prefill, llama.cpp's 8 bits in rounds). In brackets, how much faster flyx is than the engine of its
activations.
Prefill: flyx's `prefill_ms` (in the process), the others' time to the first streamed token over HTTP (a millisecond or
two of request handling); the first prompt of GSM8K, every engine's first set, left out. Decode: the tokens after the
first over the time from the first to the last (`bench/ab/server_bench.py` for the others).

Prefill, ms a prompt:

| | GSM8K | MATH-500 | HumanEval | MBPP | MT-Bench | chat |
|---|---|---|---|---|---|---|
| llama.cpp (q8) | 39.3 | 35.8 | 35.6 | 35.8 | 31.6 | 28.5 |
| flyx `q8` | 17.3 (+127%) | 19.2 (+87%) | 19.4 (+83%) | 17.9 (+100%) | 16.0 (+98%) | 13.8 (+107%) |
| vLLM (bf16) | 16.7 | 16.9 | 17.5 | 16.8 | 14.7 | 14.3 |
| flyx `bf16` | 14.3 (+17%) | 15.8 (+7%) | 15.7 (+11%) | 14.8 (+13%) | 13.5 (+9%) | 11.7 (+22%) |
| SGLang (mxfp8) | 18.0 | 20.2 | 16.4 | 16.4 | 14.7 | 13.9 |
| flyx `mxfp8` | **12.2** (+48%) | 12.4 (+63%) | **12.6** (+30%) | 12.2 (+34%) | **11.3** (+30%) | 10.4 (+34%) |
| flyx `mxfp8/q8` | 12.2 | **12.4** | 12.6 | **12.2** | 11.4 | **10.4** |

Decode, tok/s:

| | GSM8K | MATH-500 | HumanEval | MBPP | MT-Bench | chat |
|---|---|---|---|---|---|---|
| llama.cpp (q8) | 314.5 | 318.4 | 318.2 | 319.3 | 318.7 | 319.5 |
| flyx `q8` | 384.0 (+22%) | 386.8 (+21%) | 386.9 (+22%) | 386.7 (+21%) | 386.8 (+21%) | 387.0 (+21%) |
| vLLM (bf16) | 255.4 | 255.6 | 255.7 | 255.9 | 255.8 | 255.9 |
| flyx `bf16` | 363.6 (+42%) | 365.2 (+43%) | 365.3 (+43%) | 365.3 (+43%) | 365.4 (+43%) | 365.5 (+43%) |
| SGLang (mxfp8) | 245.2 | 245.0 | 244.8 | 245.1 | 244.9 | 245.1 |
| flyx `mxfp8` | 363.9 (+48%) | 364.8 (+49%) | 364.9 (+49%) | 364.8 (+49%) | 364.9 (+49%) | 365.1 (+49%) |
| flyx `mxfp8/q8` | **386.5** | **387.4** | **387.5** | **387.3** | **387.5** | **387.7** |

Every flyx mode is faster than the engine of its activations on every set: `q8` prefills 83-127% faster than
llama.cpp and decodes 21-22% faster; `bf16` 7-22% and 42-43% faster than vLLM; `mxfp8` 30-63% and 48-49% faster
than SGLang. `mxfp8/q8` prefills as fast as `mxfp8` and decodes as fast as `q8`.

Against the exact path's distributions (`bench/quality/kld`, `--activations exact` saved, 2048 positions of
`bench/prompts/prompt_6k.txt` and `bench/quality/texts/zh.txt` from position 64, teacher forced: a 64-token prefill,
then a round of one row a position, so `mxfp8/q8` differs from `q8` in those 64 positions' MXFP8 prefill alone),
measured on a later build than the tables above (PR #72 at `49149511`). A few near ties dominate each mean: a change
of prefill bits alone moves them 20-30%, so the same top-1 is the steadier comparison of the modes:

| `--activations` | KL | same top-1 |
|---|---|---|
| `q8` (the default) | 0.0072 | 95.3% |
| `bf16` | 0.0080 | 96.1% |
| `mxfp8` | 0.0199 | 92.0% |
| `mxfp8/q8` | 0.0119 | 94.7% |

With prompt lookup (`flyx bench` without `--no-spec`), `q8` decodes 2-13% faster still, every answer plain
decoding's token for token.

```sh
# flyx (S: each set of section 3's sets/; A: q8, bf16, mxfp8 or mxfp8/q8)
flyx bench gpt-oss-20b-MXFP4.gguf --prompts S -n 1024 --no-spec --activations A --json flyx_S.json
flyx bench gpt-oss-20b-MXFP4.gguf --prompts S -n 1024 --json flyx_lookup_S.json
# the others, each server up alone on the GPU, the flyx record's prompts token for token
llama-server -m gpt-oss-20b-MXFP4.gguf -ngl 999 -c 8192 -np 1 -fa on --port 8080
python -I bench/ab/server_bench.py flyx_S.json --api llamacpp --json llamacpp_S.json
vllm serve gpt-oss-20b --served-model-name gpt-oss-20b --max-model-len 8192 --gpu-memory-utilization 0.85 \
  [--no-enable-prefix-caching]
python -I bench/ab/server_bench.py flyx_S.json --api vllm --model gpt-oss-20b --json vllm_S.json
python -m sglang.launch_server --model-path gpt-oss-20b --context-length 8192 --mem-fraction-static 0.8 \
  [--disable-radix-cache]
python -I bench/ab/server_bench.py flyx_S.json --api sglang --json sglang_S.json
```

### RTX 5090

One RTX 5090 in the cloud (32 GB, driver `595.112.07`), the same models, prompt sets, token ids and procedure as
above: flyx at PR #72's `2de656fa` (CUDA 13.0, `120-real`), llama.cpp `2a8bf0f5` (CUDA 12.9, `-t 12`: the
container's CPU quota), vLLM 0.34.0 and SGLang 0.5.23 (CUDA 12.9).

Prefill, ms a prompt:

| | GSM8K | MATH-500 | HumanEval | MBPP | MT-Bench | chat |
|---|---|---|---|---|---|---|
| llama.cpp (q8) | 37.4 | 43.5 | 44.5 | 41.5 | 40.8 | 39.6 |
| flyx `q8` | 12.0 (+211%) | 12.5 (+249%) | 13.1 (+240%) | 12.3 (+238%) | 10.9 (+275%) | 9.9 (+299%) |
| vLLM (bf16) | 18.5 | 21.2 | 21.4 | 20.6 | 20.1 | 18.2 |
| flyx `bf16` | 12.4 (+50%) | 12.9 (+64%) | 13.5 (+58%) | 12.6 (+63%) | 11.1 (+81%) | 10.0 (+83%) |
| SGLang (mxfp8) | 16.9 | 18.2 | 16.9 | 17.0 | 16.2 | 16.4 |
| flyx `mxfp8` | 11.5 (+47%) | **11.7** (+56%) | 12.3 (+37%) | **11.7** (+46%) | 10.4 (+55%) | 9.2 (+78%) |
| flyx `mxfp8/q8` | **11.5** | 11.7 | **12.3** | 11.7 | **10.3** | **9.2** |

Decode, tok/s:

| | GSM8K | MATH-500 | HumanEval | MBPP | MT-Bench | chat |
|---|---|---|---|---|---|---|
| llama.cpp (q8) | 329.1 | 320.6 | 324.3 | 325.7 | 325.7 | 326.6 |
| flyx `q8` | 423.4 (+29%) | **425.3** (+33%) | **426.1** (+31%) | **426.8** (+31%) | **427.2** (+31%) | **427.3** (+31%) |
| vLLM (bf16) | 289.3 | 288.8 | 289.0 | 288.9 | 289.0 | 289.1 |
| flyx `bf16` | 340.5 (+18%) | 341.7 (+18%) | 341.7 (+18%) | 341.7 (+18%) | 341.9 (+18%) | 341.9 (+18%) |
| SGLang (mxfp8) | 270.0 | 268.9 | 268.6 | 269.1 | 268.7 | 268.9 |
| flyx `mxfp8` | 355.4 (+32%) | 356.3 (+33%) | 356.4 (+33%) | 356.3 (+32%) | 356.5 (+33%) | 356.8 (+33%) |
| flyx `mxfp8/q8` | **424.4** | 424.5 | 425.7 | 425.4 | 426.0 | 425.9 |

Long prompts (lp.jsonl's prompts of 4K to 128K tokens, one each, `--ctx 131072`, no prefix cache), time to the first
token, ms: flyx the mean of two runs; llama.cpp and vLLM the mean of their first two passes, SGLang of the two after a
warm-up pass:

| prompt tokens | 4,096 | 16,384 | 65,536 | 131,000 |
|---|---|---|---|---|
| llama.cpp (q8) | 1,117 ¹ | 862 | 4,852 | 13,777 |
| flyx `q8` | 106 ¹ | 530 (+63%) | 3,662 (+32%) | 11,444 (+20%) |
| vLLM (bf16) | 202 | 758 | 4,771 | 14,274 |
| flyx `bf16` | 128 (+57%) | 609 (+24%) | 3,961 (+20%) | 11,993 (+19%) |
| SGLang (mxfp8) | 112 | 484 | 3,908 | 13,238 |
| flyx `mxfp8` | 76 (+47%) | 412 (+17%) | **3,177** (+23%) | **10,431** (+27%) |
| flyx `mxfp8/q8` | **76** | **412** | 3,181 | 10,462 |

¹ llama.cpp's passes took 468 and 1,766 ms at 4K (a third, 242); against the fastest of them flyx `q8` is 128% faster.

Every flyx mode is faster than the engine of its activations on every set and at every length: `q8` prefills 211-299%
faster than llama.cpp and decodes 29-33% faster; `bf16` 50-83% and 18% faster than vLLM; `mxfp8` 37-78% and 32-33%
faster than SGLang; at 128K tokens each 19-27% faster.

---

## 5. Gemma 4 against llama.cpp, vLLM and SGLang (RTX PRO 6000)

Measured before the unified loader (#263) and not measured again since; every row, E2B's and E4B's and those with
the assistant included, loads on CUDA through its ModelTree ([models](models.md#gemma-4-on-cuda)).

An RTX PRO 6000 Blackwell Server Edition in the cloud for each run (96 GB, driver `620.70.06`); flyx built with
`cmake --preset dev -DFLYX_CUDA_ARCHS=120-real -DFLYX_STATIC_RUNTIME=ON -DFLYX_CUDA_LINEINFO=OFF`, CUDA 13.4's
`nvcc` and GCC 13.3, one build for every row; greedy, up to 512 new tokens a prompt, each prompt
alone and in a fresh session, section 3's six prompt sets (the same md5s; 174 prompts), the chat template as flyx
renders it, every engine fed the same token ids (`bench/ab/server_bench.py` replays flyx's records). Each engine on
the formats it serves:

- **llama.cpp** (`8e23278c`, CUDA 13.4; `llama-server -ngl 999 -c 8192 -np 1 -fa on`) and **flyx**: unsloth's GGUFs,
  `unsloth/gemma-4-E2B-it-GGUF` (`0314792d`), `unsloth/gemma-4-E4B-it-GGUF` (`bfc15c38`),
  `unsloth/gemma-4-12b-it-GGUF` (`fc034cff`) and `unsloth/gemma-4-31B-it-GGUF` (`c1ac76e9`) in `BF16`, `Q8_0` and
  `Q4_K_M`, `unsloth/gemma-4-26B-A4B-it-GGUF` (`c099eb48`) in `BF16`, `Q8_0`, `UD-Q4_K_M` and `MXFP4_MOE`, and
  `nvidia/Gemma-4-26B-A4B-NVFP4` (`a19cfe00`) as llama.cpp's converter writes it (GGML `NVFP4` experts; attention and
  the MLP beside the experts bf16). llama.cpp's assistant: the same repositories' `MTP/mtp-*-BF16.gguf`
  (`-md D --spec-type draft-mtp --spec-draft-n-max N`, N 4 and 8).
- **vLLM** 0.34.0 and **SGLang** 0.5.23: Google's checkpoints in BF16 (`google/gemma-4-E2B-it` at `4adf1574`,
  `google/gemma-4-E4B-it` at `4ecc2ba6`, `google/gemma-4-12B-it` at `43c9d014`, `google/gemma-4-26B-A4B-it` at
  `4d7ae498`, `google/gemma-4-31B-it` at `842da379`) and NVIDIA's in NVFP4 (`nvidia/Gemma-4-26B-A4B-NVFP4` as above,
  SGLang's experts on `--moe-runner-backend flashinfer_cutlass`; `nvidia/Gemma-4-31B-IT-NVFP4` at `4135a98a`, NVFP4
  MLPs, bf16 attention). With the assistant: vLLM's `--speculative-config` of 4 and 7 tokens, SGLang's `NEXTN` (which
  it runs as `FROZEN_KV_MTP`) of 3 and 6 steps.
- **Assistants**: Google's, `google/gemma-4-E2B-it-assistant` (`2d874ef7`), `google/gemma-4-E4B-it-assistant`
  (`8d0031ea`), `google/gemma-4-12B-it-assistant` (`3b0b0a4a`), `google/gemma-4-26B-A4B-it-assistant` (`6e5aaaf4`)
  and `google/gemma-4-31B-it-assistant` (`627c5ec1`), which flyx, vLLM and SGLang read from their directories. flyx
  runs NVIDIA's 31B converted (`python/convert`, `.flyx`) and its 26B-A4B as the GGUF above.

Prefill: flyx's `prefill_ms` (in the process), the others' time to the first streamed token over HTTP; GSM8K's first
prompt, every engine's first, left out. Decode: the tokens after the first over the time from the first to the last.
flyx's rounds with the assistant run without prompt lookup (`--no-lookup`), as the others' do; its default adds it
(the second table's last column). flyx's lead: how much faster flyx is than the quickest other engine of its format.
Every flyx record with the assistant, with prompt lookup and without, gives its plain record's tokens, token for
token (216 of 216). llama.cpp's 26B-A4B `Q8_0` and `UD-Q4_K_M` rows ran in three containers, whose GPUs differed by up
to 16% in its decode and twice in its prefill; each of those cells is the fastest container's.

Decode, tok/s (the mean of the six sets):

| model | format | flyx | llama.cpp | vLLM | SGLang | flyx's lead |
|---|---|---|---|---|---|---|
| E2B | BF16 | 244.0 | 215.7 | 220.4 | 204.3 | +11% |
| E2B | Q8_0 | 350.1 | 292.6 | - | - | +20% |
| E2B | Q4_K_M | 426.3 | 361.0 | - | - | +18% |
| E4B | BF16 | 135.3 | 122.2 | 121.9 | 113.0 | +11% |
| E4B | Q8_0 | 207.9 | 181.0 | - | - | +15% |
| E4B | Q4_K_M | 265.5 | 231.3 | - | - | +15% |
| 12B | BF16 | 59.5 | 55.7 | 55.4 | 55.6 | +7% |
| 12B | Q8_0 | 101.4 | 94.0 | - | - | +8% |
| 12B | Q4_K_M | 157.6 | 140.5 | - | - | +12% |
| 26B-A4B | BF16 | 151.3 | 133.9 | 143.7 | 142.8 | +5% |
| 26B-A4B | Q8_0 | 246.0 | 197.6 | - | - | +25% |
| 26B-A4B | UD-Q4_K_M | 271.4 | 214.1 | - | - | +27% |
| 26B-A4B | MXFP4_MOE | 267.1 | 210.3 | - | - | +27% |
| 26B-A4B | NVFP4 | 189.7 | 170.4 | 148.3 | 157.3 | +11% |
| 31B | BF16 | 23.7 | 23.2 | 22.8 | 22.9 | +2% |
| 31B | Q8_0 | 41.7 | 41.1 | - | - | +1% |
| 31B | Q4_K_M | 66.4 | 66.1 | - | - | +1% |
| 31B | NVFP4 | 41.1 | - | 34.3 | 40.6 | +1% |

With the assistant, tok/s (the mean of the six sets; flyx's tokens a round, and each engine's draft length, the faster
of its two, in brackets):

| model | format | flyx | llama.cpp | vLLM | SGLang | flyx's lead | flyx with lookup |
|---|---|---|---|---|---|---|---|
| E2B | BF16 | 659.2 (3.84) | 349.4 (8) | 629.3 (7) | 324.5 (6) | +5% | 664.4 |
| E2B | Q8_0 | 750.5 (3.68) | 430.8 (4) | - | - | +74% | 752.8 |
| E2B | Q4_K_M | 830.1 (3.68) | 461.3 (4) | - | - | +80% | 828.7 |
| E4B | BF16 | 458.6 (4.48) | 285.3 (8) | 427.6 (7) | 245.7 (6) | +7% | 459.7 |
| E4B | Q8_0 | 569.4 (4.41) | 359.7 (4) | - | - | +58% | 569.2 |
| E4B | Q4_K_M | 619.9 (4.15) | 416.8 (4) | - | - | +49% | 629.5 |
| 12B | BF16 | 252.5 (5.58) | 190.7 (8) | 206.7 (7) | 156.2 (6) | +22% | 259.6 |
| 12B | Q8_0 | 360.6 (5.35) | 246.2 (8) | - | - | +46% | 369.3 |
| 12B | Q4_K_M | 479.7 (5.17) | 318.8 (8) | - | - | +50% | 489.8 |
| 26B-A4B | BF16 | 319.4 (5.03) | 250.2 (8) | 292.5 (7) | 226.3 (6) | +9% | 322.9 |
| 26B-A4B | Q8_0 | 507.5 (5.03) | 325.7 (4) | - | - | +56% | 513.3 |
| 26B-A4B | UD-Q4_K_M | 575.5 (4.95) | 363.3 (4) | - | - | +58% | 583.1 |
| 26B-A4B | MXFP4_MOE | 581.1 (4.97) | 365.5 (4) | - | - | +59% | 588.0 |
| 26B-A4B | NVFP4 | 505.7 (5.19) | 312.8 (4) | 354.0 (7) | 291.2 (6) | +43% | 507.3 |
| 31B | BF16 | 120.6 (6.27) | 100.6 (8) | 105.3 (7) | 85.0 (6) | +15% | 121.2 |
| 31B | Q8_0 | 181.2 (6.09) | 152.6 (8) | - | - | +19% | 181.0 |
| 31B | Q4_K_M | 247.3 (5.89) | 211.0 (8) | - | - | +17% | 247.7 |
| 31B | NVFP4 | 186.0 (6.04) | - | 149.2 (7) | 135.8 (6) | +25% | 187.2 |

Prefill, ms a prompt (the mean of the six sets):

| model | format | flyx | llama.cpp | vLLM | SGLang | flyx's lead |
|---|---|---|---|---|---|---|
| E2B | BF16 | 7.6 | 17.2 | 13.3 | 24.9 | +76% |
| E2B | Q8_0 | 7.6 | 17.8 | - | - | +136% |
| E2B | Q4_K_M | 8.3 | 17.8 | - | - | +114% |
| E4B | BF16 | 12.1 | 34.9 | 19.2 | 28.8 | +60% |
| E4B | Q8_0 | 11.0 | 24.6 | - | - | +124% |
| E4B | Q4_K_M | 13.0 | 23.3 | - | - | +79% |
| 12B | BF16 | 22.7 | 70.1 | 36.8 | 38.4 | +62% |
| 12B | Q8_0 | 18.8 | 58.7 | - | - | +212% |
| 12B | Q4_K_M | 25.4 | 56.4 | - | - | +122% |
| 26B-A4B | BF16 | 26.3 | 66.3 | 34.0 | 36.0 | +29% |
| 26B-A4B | Q8_0 | 21.1 | 47.5 | - | - | +125% |
| 26B-A4B | UD-Q4_K_M | 16.8 | 42.3 | - | - | +152% |
| 26B-A4B | MXFP4_MOE | 21.5 | 52.6 | - | - | +144% |
| 26B-A4B | NVFP4 | 15.5 | 46.5 | 21.8 | 32.6 | +40% |
| 31B | BF16 | 52.9 | 157.9 | 83.4 | 86.6 | +58% |
| 31B | Q8_0 | 47.7 | 126.2 | - | - | +165% |
| 31B | Q4_K_M | 55.9 | 128.7 | - | - | +130% |
| 31B | NVFP4 | 39.5 | - | 55.8 | 66.4 | +41% |

flyx is faster than every other engine of its format in every row, and on every set of every row but one, where it
is level (below):

- **Decode, plain**: 0.5-27% faster. `BF16` 2-11% (31B 23.7 tok/s against llama.cpp's 23.2; E2B 244.0 against
  vLLM's 220.4), `Q8_0` 1-25% (31B 41.7 against 41.1; 26B-A4B 246.0 against 197.6), `Q4_K_M` 0.5-27% (31B 66.4
  against 66.1; 26B-A4B `UD-Q4_K_M` 271.4 against 214.1), `MXFP4_MOE` 27% (267.1 against 210.3), `NVFP4` 1-11% (31B
  41.1 against SGLang's 40.6; 26B-A4B 189.7 against llama.cpp's 170.4).
- **With the assistant**: 5-80% faster. `BF16` 5-22% (E2B 659.2 tok/s against vLLM's 629.3 at 7 drafts; 12B 252.5
  against vLLM's 206.7), `Q8_0` 19-74% (31B 181.2 against llama.cpp's 152.6 at 8; E2B 750.5 against 430.8 at 4),
  `Q4_K_M` 17-80% (31B 247.3 against 211.0; E2B 830.1 against 461.3), `MXFP4_MOE` 59% (581.1 against 365.5),
  `NVFP4` 25-43% (31B 186.0 against vLLM's 149.2; 26B-A4B 505.7 against vLLM's 354.0). Tokens a round: E2B 3.68-3.84,
  E4B 4.15-4.48, 12B 5.17-5.58, 26B-A4B 4.95-5.19, 31B 5.89-6.27. Prompt lookup on top adds 2.1-2.8% on the 12B,
  0.3-1.3% on 26B-A4B and -0.2 to +1.6% elsewhere.
- **Prefill**: 29-212% faster. `BF16` 29-76% (26B-A4B 26.3 ms against vLLM's 34.0; E2B 7.6 against 13.3), `Q8_0`
  124-212% (E4B 11.0 against llama.cpp's 24.6; 12B 18.8 against 58.7), `Q4_K_M` 79-152% (E4B 13.0 against 23.3;
  26B-A4B `UD-Q4_K_M` 16.8 against 42.3), `MXFP4_MOE` 144% (21.5 against 52.6), `NVFP4` 40-41% (26B-A4B 15.5 against
  vLLM's 21.8; 31B 39.5 against 55.8).

The thinnest margins are the 31B's plain decode, 0.5-2% in every format: a token of plain decoding reads all of the
31B's weights, 61.4 GB in `BF16` (1.46 TB/s at 23.7 tok/s, of the GPU's 1.8), so every engine's decode sits near the
same memory bound. On one set flyx and llama.cpp are level: `Q4_K_M` on HumanEval, 66.2 tok/s each (flyx 0.02%
behind). With the assistant flyx is faster on every set.

### Long prompts

`bench/prompts/make_coding_prompt.py`'s coding prompt, a passphrase at half its depth: 199,971 of Gemma 4's tokens,
and for E2B and E4B, whose context is 128K, 119,973; greedy, 512 new tokens. flyx `--ctx 204800` (E2B and E4B:
`122880`), llama.cpp `-c` the same, vLLM `--max-model-len 210000` (`130000`), SGLang `--context-length 210000`
(`130000`) with `--mem-fraction-static 0.93` (E2B and E4B: 0.85); with the assistant llama.cpp's 4 drafts, vLLM's 4
tokens and SGLang's 3 steps. Prefill in seconds. Every flyx record with the assistant gives its plain record's tokens
(36 of 36). The empty cells: llama.cpp has no `NVFP4` 31B; the 12B's long runs of vLLM and SGLang took unsloth's
upload of its checkpoint (`unsloth/gemma-4-12b-it` at `55cdba07`), which SGLang did not load (its vision config has
no `model_patch_size`); SGLang's K/V pool held 40,728 tokens on the 31B (`BF16`) and 162,632 on its `NVFP4`
checkpoint, and it refused the prompt; vLLM's 31B `BF16` (at `--gpu-memory-utilization 0.97 --max-num-seqs 1`) did
not start with its assistant, its K/V for 210,000 tokens 29.36 GiB with 28.88 free.

| model | format | prefill s: flyx | llama.cpp | vLLM | SGLang | decode tok/s: flyx | llama.cpp | vLLM | SGLang | with the assistant: flyx | llama.cpp | vLLM | SGLang |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| E2B | BF16 | 2.3 | 4.1 | 12.0 | 16.3 | 180.9 | 159.1 | 144.9 | 43.6 | 858.8 | 269.9 | 308.1 | 17.6 |
| E2B | Q8_0 | 2.4 | 5.0 | - | - | 240.4 | 198.1 | - | - | 418.9 | 285.1 | - | - |
| E2B | Q4_K_M | 2.7 | 4.5 | - | - | 270.8 | 232.4 | - | - | 493.1 | 228.3 | - | - |
| E4B | BF16 | 4.5 | 7.2 | 13.4 | 18.9 | 100.1 | 92.6 | 84.8 | 38.1 | 240.6 | 133.7 | 194.4 | 11.6 |
| E4B | Q8_0 | 4.6 | 7.8 | - | - | 138.7 | 123.4 | - | - | 282.8 | 156.5 | - | - |
| E4B | Q4_K_M | 5.6 | 8.0 | - | - | 165.7 | 145.6 | - | - | 379.7 | 200.5 | - | - |
| 12B | BF16 | 40.2 | 53.0 | 73.9 | - | 51.7 | 49.1 | 44.7 | - | 156.1 | 94.3 | 115.0 | - |
| 12B | Q8_0 | 40.5 | 56.5 | - | - | 80.4 | 75.0 | - | - | 201.4 | 126.4 | - | - |
| 12B | Q4_K_M | 46.0 | 57.2 | - | - | 112.0 | 102.7 | - | - | 256.2 | 140.1 | - | - |
| 26B-A4B | BF16 | 21.4 | 54.7 | 43.8 | 67.0 | 105.5 | 94.6 | 92.5 | 35.8 | 196.9 | 129.6 | 150.7 | 11.7 |
| 26B-A4B | Q8_0 | 21.0 | 37.8 | - | - | 144.3 | 122.3 | - | - | 286.9 | 139.3 | - | - |
| 26B-A4B | UD-Q4_K_M | 23.0 | 37.1 | - | - | 152.5 | 128.7 | - | - | 293.0 | 133.6 | - | - |
| 26B-A4B | MXFP4_MOE | 22.6 | 36.5 | - | - | 151.1 | 126.5 | - | - | 290.3 | 139.5 | - | - |
| 26B-A4B | NVFP4 | 22.4 | 34.4 | 25.8 | 34.5 | 123.4 | 110.8 | 113.7 | 49.3 | 281.8 | 131.0 | 221.9 | 25.0 |
| 31B | BF16 | 101.0 | 174.5 | 183.3 | - | 18.7 | 18.3 | 17.6 | - | 65.7 | 51.7 | - | - |
| 31B | Q8_0 | 117.9 | 183.3 | - | - | 28.3 | 27.8 | - | - | 95.8 | 75.3 | - | - |
| 31B | Q4_K_M | 113.3 | 184.3 | - | - | 37.8 | 36.9 | - | - | 111.7 | 84.5 | - | - |
| 31B | NVFP4 | 77.7 | - | 96.8 | - | 28.1 | - | 27.3 | - | 91.3 | - | 81.6 | - |

flyx is faster than every other engine of its format in every row:

- **Prefill**: 15-109% faster. `BF16` 32-105% (12B 40.2 s against llama.cpp's 53.0; 26B-A4B 21.4 s against vLLM's
  43.8), `Q8_0` 39-109% (12B 40.5 s against llama.cpp's 56.5; E2B 2.4 s against 5.0), `Q4_K_M` 24-66% (12B 46.0 s
  against 57.2; E2B 2.7 s against 4.5), `MXFP4_MOE` 61% (22.6 s against 36.5), `NVFP4` 15-25% (26B-A4B 22.4 s
  against vLLM's 25.8; 31B 77.7 s against vLLM's 96.8).
- **Decode, plain**: 2-21% faster. `BF16` 2-14% (31B 18.7 tok/s against llama.cpp's 18.3; E2B 180.9 against 159.1),
  `Q8_0` 2-21% (31B 28.3 against 27.8; E2B 240.4 against 198.1), `Q4_K_M` 3-19% (31B 37.8 against 36.9; 26B-A4B
  `UD-Q4_K_M` 152.5 against 128.7), `MXFP4_MOE` 19% (151.1 against 126.5), `NVFP4` 3-9% (31B 28.1 against vLLM's
  27.3; 26B-A4B 123.4 against vLLM's 113.7).
- **With the assistant**: 12-179% faster. `BF16` 24-179% (E4B 240.6 tok/s against vLLM's 194.4 at 4 drafts; E2B
  858.8 against vLLM's 308.1), `Q8_0` 27-106% (31B 95.8 against llama.cpp's 75.3; 26B-A4B 286.9 against 139.3),
  `Q4_K_M` 32-119% (31B 111.7 against 84.5; 26B-A4B `UD-Q4_K_M` 293.0 against 133.6), `MXFP4_MOE` 108% (290.3
  against 139.5), `NVFP4` 12-27% (31B 91.3 against vLLM's 81.6; 26B-A4B 281.8 against vLLM's 221.9). Tokens a round
  2.73-5.06 but on E2B `BF16`, whose reply (flyx's and llama.cpp's alike) ends in a loop of `, int`: 9.46 tokens a
  round there, where the others' drafts hold a round to 5 tokens at most; without that row the widest margin is
  26B-A4B `UD-Q4_K_M`'s 119%. Prompt lookup on top moves these by -4.6 to +1.8%, but E2B `BF16`'s loop by +35%
  (1161.2 tok/s).

The thinnest margins: the 31B's decode in every format (2-3%), as with short prompts, and 26B-A4B `NVFP4`'s prefill
against vLLM, which serves NVIDIA's checkpoint (+15%: 22.4 s against 25.8). Every reply finds the passphrase: flyx's
54, plain and with the assistant, and every other engine's.

```sh
# flyx (M: a GGUF above or the .flyx; A: the model's assistant directory; S: each set of section 3's sets/)
PYTHONPATH=python/convert python -m flyx_convert --model Gemma-4-31B-IT-NVFP4 -o gemma-4-31B-it-nvfp4.flyx
flyx bench M --prompts S -n 512 --no-spec --json flyx_S.json
flyx bench M --prompts S -n 512 --drafter mtp --drafter-file A --no-lookup --json flyx_mtp_S.json
flyx bench M --prompts S -n 512 --drafter mtp --drafter-file A --json flyx_lookup_S.json
# the long prompt (E2B and E4B: --tokens 120000, then --ctx 122880), each of the three runs above on it
python -I bench/prompts/make_coding_prompt.py --flyx flyx --model gemma-4-E2B-it-Q4_K_M.gguf --tokens 200000 \
  -o long200k.txt
python -I -c 'import json, sys; t = open(sys.argv[1], encoding="utf-8").read()
print(json.dumps({"messages": [{"role": "user", "content": t}]}))' long200k.txt > long200k.jsonl
flyx bench M --prompts long200k.jsonl -n 512 --no-spec --ctx 204800 --json flyx_long.json
# the others, each server up alone on the GPU, the flyx record's prompts token for token (D: the GGUF repository's
# MTP/mtp-*-BF16.gguf; NVIDIA's 26B-A4B through llama.cpp's converter)
python convert_hf_to_gguf.py Gemma-4-26B-A4B-NVFP4 --outfile gemma-4-26B-A4B-it-NVFP4.gguf --outtype bf16
llama-server -m M -ngl 999 -c 8192 -np 1 -fa on --port 8080 [-md D --spec-type draft-mtp --spec-draft-n-max 8]
python -I bench/ab/server_bench.py flyx_S.json --api llamacpp --json llamacpp_S.json
vllm serve google/gemma-4-12B-it --served-model-name gemma --max-model-len 8192 --gpu-memory-utilization 0.90 \
  [--speculative-config '{"model": "google/gemma-4-12B-it-assistant", "num_speculative_tokens": 7}']
python -I bench/ab/server_bench.py flyx_S.json --api vllm --model gemma --json vllm_S.json
python -m sglang.launch_server --model-path google/gemma-4-12B-it --context-length 8192 --mem-fraction-static 0.85 \
  [--speculative-algorithm NEXTN --speculative-draft-model-path google/gemma-4-12B-it-assistant \
   --speculative-num-steps 6 --speculative-eagle-topk 1 --speculative-num-draft-tokens 7]
python -I bench/ab/server_bench.py flyx_S.json --api sglang --json sglang_S.json
```

---

## 6. Muse Glimmer 1.5 30B and Qwen4-35B-A3B on five GPUs (v0.4.1)

Greedy decode measurements for `v0.4.1` across five NVIDIA GPUs (Ampere, Ada, Hopper, and Blackwell) using the
per-GPU tuning tables shipped under `backends/cuda/variants/` and default FP8 K/V (`--kv fp8`). Every drafted answer
was checked token for token against plain decoding (`bench/ab/same_runs.py --answers-only`): **100% Gate 4 parity**
across every prompt and width. `—` marks cells not measured in this sweep.

### Hardware and models

| GPU | Exact device | Arch | OS | Driver | CUDA | Tuning table |
|---|---|---|---|---|---|---|
| **RTX 5090** (32 GB) | `NVIDIA GeForce RTX 5090` | `sm_120` | Linux | `615.71.09` | `13.0.1` | `variants/sm120/tables/rtx5090.toml` |
| **H100 SXM** (80 GB) | `NVIDIA H100 80GB HBM3` | `sm_90` | Linux | `610.57.04` | `13.0.88` | `variants/sm90/tables/h100sxm.toml` |
| **RTX 4090** (24 GB) | `NVIDIA GeForce RTX 4090` | `sm_89` | Linux | `615.71.09` | `13.0.1` | `variants/sm89/tables/rtx4090.toml` |
| **A100 PCIe** (40 GB) | `NVIDIA A100-PCIE-40GB` | `sm_80` | Linux | `595.91.07` | `13.0.88` | `variants/sm80/tables/a100pcie40gb.toml` |
| **RTX 5070 Ti** (16 GB) | `NVIDIA GeForce RTX 5070 Ti` | `sm_120` | Windows 11 (WDDM) | `610.88` | `13.0.88` | `variants/sm120/tables/rtx5070ti.toml` |

Models and companion drafters:

- **Muse-Glimmer-1.5-30B (`UD-IQ2_M`)**: `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-UD-IQ2_M.gguf`) with DFlash2 companion `dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf` from the same repository.
- **Muse-Glimmer-1.5-30B (`INT4-Q4_K`)**: `meta-models/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`) with `dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf`.
- **Qwen4-35B-A3B (`NVFP4`)**: `noctem-alveare/Qwen4-35B-A3B-NVFP4-GGUF` (`Qwen4-35B-A3B-NVFP4.gguf`, with PLE shard `--shard ple-Qwen4-35B-A3B-NVFP4.gguf`) and causal DFlash2 drafter `RadixArk/Qwen4-35B-A3B-Dflash2`.

### Qwen4-35B-A3B (`NVFP4`) + DFlash2

Decode `tok/s` (greedy, `--ctx 4096 --kv fp8`, `tok/rd` in parentheses where recorded; same-prompt-set speedups
computed from unrounded rates). Linux GPUs ran `bench/prompts/chat_short.jsonl` and `bench/prompts/code_short.jsonl`
(`--limit 4`; `--width 7` and `--width 15` used `--limit 2` on RTX 5090 / 4090 and `--limit 4` on H100 / A100). On the
16 GB RTX 5070 Ti (Windows 11), `Qwen4-35B-A3B-NVFP4` ran paged with `138..219` hot experts per layer, `0` ungraphed
rounds, and `0` WDDM paging (`1.49–1.56 GB` free VRAM) on a 3-prompt mixed set (`all3`, 3 × 256 tokens).

| GPU | Plain (`chat_short`) | Plain (`code_short` / `all3`) | DFlash2 `auto` | DFlash2 `--width 7` | DFlash2 `--width 15` | Gate 4 parity |
|---|---:|---:|---:|---:|---:|---|
| **RTX 5090** (32 GB) | 279.6 | — | **712.1** *(code)* | **720.2** *(code)* | 649.1 *(code)* | 100% (`230/230` plain==DF; `870/870` ship==tuned) |
| **H100 SXM** (80 GB) | 210.2 | 216.5 *(code)* | **625.6** *(5.10, 2.89×)* | 606.5 *(5.68)* | 569.1 *(7.08)* | 100% (`1,210/1,210` code; `1,617/1,617` chat) |
| **RTX 4090** (24 GB) | 178.2 | — | **530.3** *(code)* | 494.6 *(code)* | 473.5 *(code)* | 100% (`227/227` plain==DF; `777/777` ship==tuned) |
| **A100 PCIe** (40 GB) | 129.6 | 132.3 *(code)* | **324.4** *(4.74, 2.45×)* | 291.0 *(5.25)* | 239.7 *(6.29)* | 100% (`1,272/1,272` code; `1,591/1,591` chat) |
| **RTX 5070 Ti** (16 GB) | — | 146.4 *(all3)* | **255.3** *(2.95, 1.74×)* | 216.6 *(3.26)* | 160.2 *(3.42)* | 100% (`768/768` across all 4 modes) |

Repeat runs on the RTX 5070 Ti measured `252.1` (`auto`), `218.4` (`w7`), and `160.4 tok/s` (`w15`); a subsequent
`v0.4.1` verification run with CUDA-graphed `gather_probe` on the same card measured `151.4` plain, `256.9` `auto`,
`224.6` `w7`, and `169.2 tok/s` `w15` (`768/768` bit-exact, `0` ungraphed rounds).

### Muse-Glimmer-1.5-30B (`UD-IQ2_M`) + DFlash2

Decode `tok/s` (greedy, `--kv fp8`; `tok/rd` and same-prompt-set speedup in parentheses where recorded). `chat_short`
and `code_short` used `--limit 4` (`-n 128` / `-n 256` on RTX 5090, 4090, and 5070 Ti; up to 512 tokens on H100 and
A100); `Long4K` used 2 prompts of ~3.2K input tokens (`p=3204` on RTX 5090 / 4090, `p=3294, 3195` on H100 / A100);
**32K Strata** ran `--ctx 32768 --kv-method strata --kv fp8` on `chat_short` (`--limit 2 -n 128`).

| GPU | `chat_short` plain → DFlash2 | `code_short` plain → DFlash2 | `Long4K` plain → DFlash2 | 32K Strata plain → DFlash2 | Gate 4 parity |
|---|---|---|---|---|---|
| **RTX 5090** (32 GB) | 112.7 → — | — → **405.6** | — → **206.9** | — | 100% (`234/234` plain==DF; `1,563/1,563` ship==tuned) |
| **H100 SXM** (80 GB) | 103.9 → **182.3** *(2.95, 1.76×)* | 103.9 → **293.3** *(5.88, 2.82×)* | 99.1 → **179.6** *(2.83, 1.81×)* | 95.0 → **151.9** *(2.89, 1.60×)* | 100% (`3,832/3,832` across all 4 sets) |
| **RTX 4090** (24 GB) | 66.6 → — | — → **255.0** | — → **129.3** | — | 100% (`234/234` plain==DF; `1,543/1,543` ship==tuned) |
| **RTX 5070 Ti** (16 GB) | 59.2 → **112.9** *(2.78, 1.91×)* | 58.6 → **228.4** *(6.46, 3.90×)* | — | 57.2 → **117.6** *(3.18, 2.06×)* | 100% (`1,563/1,563` across all 3 sets; `0` ungraphed) |
| **A100 PCIe** (40 GB) | 62.4 → **107.0** *(3.04, 1.72×)* | 62.0 → **172.7** *(5.75, 2.79×)* | 60.1 → **114.8** *(3.08, 1.91×)* | 59.4 → **92.8** *(2.89, 1.56×)* | 100% (`3,803/3,803` across all 4 sets) |

Per-GPU tuning table impact on `Muse UD-IQ2_M`:
- **RTX 5070 Ti** (`rtx5070ti.toml` vs `tuning=defaults`, same build): `chat_short` DFlash2 rose from `91.3` to `112.9 tok/s` (**+23.7%**), with `0` ungraphed rounds across `4K` and `32K Strata`.
- **H100 SXM** (`h100sxm.toml` vs prior shipping table / defaults): `chat_short` DFlash2 `+14.6%`, `code_short` DFlash2 `+13.0%` (`+21.7%` vs `tuning=defaults`), `Long4K` DFlash2 `+16.3%`, `32K Strata` DFlash2 `+14.7%`.
- **A100 PCIe** (`a100pcie40gb.toml` vs prior shipping table / defaults): `chat_short` DFlash2 `+6.7%`, `code_short` DFlash2 `+12.8%` vs `tuning=defaults`, `32K Strata` DFlash2 `+6.0%`.
- **RTX 5090** (`rtx5090.toml` + `v0.4.1` sandwich-norm kernels vs pre-`v0.4.1` `main`): `code_short` DFlash2 `+7.3%` (`378.1 → 405.6 tok/s`), `Long4K` DFlash2 `+9.5%` (`189.0 → 206.9 tok/s`).

### Muse-Glimmer-1.5-30B (`INT4-Q4_K`) + DFlash2

| GPU | Workload | Plain (`tok/s`) | DFlash2 (`tok/s`) | Speedup | Gate 4 parity |
|---|---|---:|---:|---:|---|
| **RTX 5090** (32 GB) | `chat_short` (2 prompts) | 93.4 | **199.6** | **2.14×** | 100% (`256/256`) |
| **A100 PCIe** (40 GB) | `chat_short` (4 prompts) | 62.6 | **107.9** *(2.91 tok/rd)* | **1.72×** | 100% (`1,531/1,531`) |
| **A100 PCIe** (40 GB) | `code_short` (4 prompts) | — | **176.5** *(5.93 tok/rd)* | — | 100% (`886/886`) |
| **RTX 4090** (24 GB) | `chat_short` (2 prompts) | 53.8 | **115.7** | **2.15×** | 100% (`256/256`) |
| **RTX 5070 Ti** (16 GB, CPU Q4_K panel hybrid) | `chat_short` (2 × 64, `--ctx 2048 --ram-reserve 0`) | 22.6 | **42.6** *(3.50 tok/rd)* | **1.88×** | 100% (`128/128`) |

### Commands

Set `MODEL`, `PLE`, and `DRAFTER` to the local paths downloaded from the Hugging Face repositories listed above, then
run from the repository root:

```sh
# Muse-Glimmer-1.5-30B (UD-IQ2_M or INT4-Q4_K) + dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf
flyx bench "$MODEL" --ctx 4096 --kv fp8 --prompts bench/prompts/chat_short.jsonl --limit 4 -n 128 --no-spec --no-lookup --json muse-chat-plain.json
flyx bench "$MODEL" --ctx 4096 --kv fp8 --prompts bench/prompts/chat_short.jsonl --limit 4 -n 128 --drafter dflash2 --drafter-file "$DRAFTER" --json muse-chat-df.json
flyx bench "$MODEL" --ctx 4096 --kv fp8 --prompts bench/prompts/code_short.jsonl --limit 4 -n 256 --no-spec --no-lookup --json muse-code-plain.json
flyx bench "$MODEL" --ctx 4096 --kv fp8 --prompts bench/prompts/code_short.jsonl --limit 4 -n 256 --drafter dflash2 --drafter-file "$DRAFTER" --json muse-code-df.json

# Muse-Glimmer-1.5-30B 32K 2-bit StrataFlux KV
flyx bench "$MODEL" --ctx 32768 --kv-method strata --kv fp8 --prompts bench/prompts/chat_short.jsonl --limit 2 -n 128 --no-spec --no-lookup --json muse-strata-plain.json
flyx bench "$MODEL" --ctx 32768 --kv-method strata --kv fp8 --prompts bench/prompts/chat_short.jsonl --limit 2 -n 128 --drafter dflash2 --drafter-file "$DRAFTER" --json muse-strata-df.json

# Muse-Glimmer-1.5-30B INT4-Q4_K on 16 GB (CPU Q4_K panel + streamed-ring hybrid)
flyx bench "$MODEL" --ctx 2048 --ram-reserve 0 --kv fp8 --prompts bench/prompts/chat_short.jsonl --limit 2 -n 64 --no-spec --no-lookup --json muse-q4k-plain.json
flyx bench "$MODEL" --ctx 2048 --ram-reserve 0 --kv fp8 --prompts bench/prompts/chat_short.jsonl --limit 2 -n 64 --drafter dflash2 --drafter-file "$DRAFTER" --json muse-q4k-df.json

# Qwen4-35B-A3B-NVFP4 + RadixArk/Qwen4-35B-A3B-Dflash2
flyx bench "$MODEL" --shard "$PLE" --ctx 4096 --kv fp8 --prompts bench/prompts/code_short.jsonl --limit 4 -n 256 --drafter none --no-lookup --json qwen4-code-plain.json
flyx bench "$MODEL" --shard "$PLE" --ctx 4096 --kv fp8 --prompts bench/prompts/code_short.jsonl --limit 4 -n 256 --drafter dflash2 --drafter-file "$DRAFTER" --json qwen4-code-df.json
flyx bench "$MODEL" --shard "$PLE" --ctx 4096 --kv fp8 --prompts bench/prompts/code_short.jsonl --limit 4 -n 256 --drafter dflash2 --drafter-file "$DRAFTER" --width 7 --no-lookup --json qwen4-code-w7.json
flyx bench "$MODEL" --shard "$PLE" --ctx 4096 --kv fp8 --prompts bench/prompts/code_short.jsonl --limit 4 -n 256 --drafter dflash2 --drafter-file "$DRAFTER" --width 15 --no-lookup --json qwen4-code-w15.json

# Verify Gate 4 token-for-token parity (plain == drafted)
python -I bench/ab/same_runs.py muse-code-df.json muse-code-plain.json --answers-only
python -I bench/ab/same_runs.py muse-strata-df.json muse-strata-plain.json --answers-only
python -I bench/ab/same_runs.py qwen4-code-df.json qwen4-code-plain.json --answers-only
```

---

## 7. Mistral 5 (NemoChonk) against llama.cpp (RTX PRO 6000, RTX 5090)

Mistral's NemoChonk-Nano-95B-A7B-Preview and NemoChonk-Flash-422B-A24B-Preview as ggml-org's GGUFs, `MXFP4` experts with
their MTP sidecars (`ggml-org/NemoChonk-Nano-95B-A7B-Preview-GGUF` at `f3fb9c7e`,
`ggml-org/NemoChonk-Flash-422B-A24B-Preview-GGUF` at `0ae3ff01`). Nano (53.4 GB) runs with every weight on an RTX PRO
6000 and with its experts in host memory on an RTX 5090; Flash (227 GB) with its experts in host memory on the RTX PRO
6000. flyx at PR #646's `fd42349d` (CUDA 13.0, `cmake --preset dev -DFLYX_CUDA_ARCHS=120-real`), every option at its
default; llama.cpp `e251ff1f` (CUDA 13.0) with the flags of the commands below. Both engines served one request at a
time over the OpenAI API (`bench/ab/chat_bench.py`), greedy, thinking off (`reasoning_effort` low), the same requests,
no prompt reused but in the follow-ups (which reuse their conversation's as each engine does by default):

- decode: `chat_short` 1-10 and `code_short` 1-8 of `bench/prompts/` (Flash: 1-5 of each), 256 tokens each with
  `ignore_eos`; the tokens after the first over the time from the first to the last;
- TTFT: the median time to the first streamed token over those sets; follow-up: 5 conversations (`chat_short` 1-5) of
  3 turns of 24 tokens, the median of the second and third turns;
- prefill: prompts of 1,003, 5,577 and 33,384 tokens (`bench/prompts/prompt_6k.txt`'s first 4,029 bytes, the whole
  file, and 6 copies of it), 1 output token, the prompt's tokens over the request's time end to end, the best of 3,
  each request with a first line of its own so that nothing is reused.

flyx learns which experts decoding routes to (the decode expert profile). Every flyx server started from a profile
learned on 14 prompts that no timed set uses (`chat_short` 11-24). Every cell is the slower and the faster of 2 runs,
the engines run by turns; in brackets, how much faster flyx is than the llama.cpp row above it on the means of the
runs (for a time to the first token, llama.cpp's time over flyx's). Decode and prefill in tokens a second, TTFT in ms.

### RTX PRO 6000: Nano with every weight on the GPU

One RTX PRO 6000 Blackwell Server Edition in the cloud (96 GB, driver `595.112.07`, PCIe 5 x16; 27 CPU threads of two
EPYC 9554, 175 GiB of host memory), `--ctx 16384` for decode and TTFT, 40960 for prefill.

| | decode, chat | decode, code | TTFT, chat | TTFT, code | TTFT, follow-up |
|---|---|---|---|---|---|
| llama.cpp | 151.4-151.8 | 151.9-152.1 | 98-108 | 104-114 | 107-117 |
| flyx | 180.8-183.5 (+20%) | 197.9-202.8 (+32%) | 93-94 (+10%) | 84-87 (+27%) | 68-69 (+64%) |
| llama.cpp + MTP | 179.9-184.3 | 216.1-219.2 | 136-148 | 130-147 | 136-148 |
| flyx + MTP | 232-241 (+30%) | 322.6-323.1 (+48%) | 108-116 (+27%) | 95-98 (+44%) | 74-75 (+91%) |

Prefill (llama.cpp's default batch, and `-ub 8192 -b 8192`, its fastest here):

| | 1,003 tokens | 5,577 tokens | 33,384 tokens |
|---|---|---|---|
| llama.cpp | 3,204-3,355 | 4,367-4,391 | 4,455-4,467 |
| llama.cpp `-ub 8192` | 3,688-3,814 | 5,154-5,207 | 4,989-5,010 |
| flyx | 4,709-4,754 (+26%) | 10,684 (+106%) | 10,104-10,501 (+106%) |
| llama.cpp + MTP | 2,748-2,874 | 4,033-4,062 | 4,179-4,182 |
| flyx + MTP | 4,709-4,754 (+68%) | 9,819-10,196 (+147%) | 10,348-10,423 (+148%) |

### RTX PRO 6000: Flash with its experts in host memory

The same machine, `--ctx 16384`. flyx copies the experts a round routes to from host memory and keeps those that
decoding routes to most on the GPU; llama.cpp `--fit on` holds what fits and computes the other experts on the CPU.

| | decode, chat | decode, code | TTFT, chat | TTFT, code | TTFT, follow-up | 1,003 tokens | 5,577 tokens |
|---|---|---|---|---|---|---|---|
| llama.cpp | 28.6-30.9 | 26.8-29.6 | 609-685 | 925-934 | 724-780 | 281 | 266-268 |
| flyx | 20.6-20.9 (-30%) | 21.2-21.4 (-24%) | 854-901 (-26%) | 999-1,002 (-7%) | 638-640 (+18%) | 339-344 (+22%) | 1,212-1,225 (+356%) |
| llama.cpp + MTP | 29.3-30.1 | 29.9-31.2 | 792-798 | 1,030-1,094 | 860-887 | 263-264 | 254-257 |
| flyx + MTP | 21.6-21.8 (-27%) | 23.2-23.7 (-23%) | 940-1,037 (-20%) | 1,019-1,071 (+2%) | 645-652 (+35%) | 324-341 (+26%) | 1,021-1,054 (+306%) |

### RTX 5090: Nano with its experts in host memory

One RTX 5090 in the cloud (32 GB, driver `595.112.13`, PCIe 4 x16; 12 CPU threads of two EPYC 7543, 109 GiB of host
memory), `--ctx 16384` for decode and TTFT, 40960 for prefill; llama.cpp `--moe-cache-fit`, its fastest offload here.

| | decode, chat | decode, code | TTFT, chat | TTFT, code | TTFT, follow-up |
|---|---|---|---|---|---|
| llama.cpp | 110.4-115.8 | 103.4-111.8 | 367.5-433.5 | 532-552.5 | 270-272.5 |
| flyx | 145.3-154.1 (+32%) | 142.8-151 (+37%) | 198.5-205.5 (+98%) | 266.5-278 (+99%) | 93.5-102 (+177%) |
| llama.cpp + MTP | 116.4-138.9 | 128.3-147.1 | 320-509.5 | 456.5-650.5 | 273-321 |
| flyx + MTP | 164.7-169 (+31%) | 164.7-168.5 (+21%) | 226-233.5 (+81%) | 299-302.5 (+84%) | 103-103.5 (+188%) |

Prefill:

| | 1,003 tokens | 5,577 tokens | 33,384 tokens |
|---|---|---|---|
| llama.cpp | 965-969 | 2,625-2,846 | 2,822-2,934 |
| flyx | 1,051-1,052 (+9%) | 3,223-3,265 (+19%) | 8,584-8,666 (+200%) |
| llama.cpp + MTP | 927-945 | 2,569-2,664 | 2,812-2,902 |
| flyx + MTP | 907-936 (-2%) | 3,294-3,464 (+29%) | 8,512-8,797 (+203%) |

flyx is ahead of llama.cpp in every Nano cell on both cards but one, the RTX 5090's 1,003-token prompt with the MTP
(2% behind). On Flash it prefills 22-26% faster at 1,003 tokens, 4.1-4.6 times as fast at 5,577, and answers a
follow-up sooner, while llama.cpp decodes about 30% faster and answers a first short prompt sooner: llama.cpp computes
the experts it does not hold on the CPU (27 threads) in host memory, where flyx copies those a round routes to over
PCIe and computes every expert on the GPU, which pays at a prompt's many rows and costs at a round's one (Flash reads
24B parameters a token). llama.cpp's Flash rows without its MTP are its second and third runs: its first ran beside
other work on the host.

The MTP never changes flyx's replies: every reply with it, in every set on both cards, is the plain reply token for
token; llama.cpp's MTP changes some of its greedy replies. Against llama.cpp's exact path (its experts on the CPU,
`-cmoe --no-op-offload`; `bench/quality/kld --ref-llama-cpp` on the eight `bench/quality/texts`, Flash on
`code_py`, `design_en`, `models_en` and `zh`), the mean KL D(llama.cpp || flyx) is
0.0030 for Nano with every weight on the RTX PRO 6000 (the same top-1 at 97.4% of positions), 0.0031 with its experts
in host memory on the RTX 5090 (97.1%), and 0.0031 for Flash (97.5%).

SGLang's NemoChonk support (sgl-project/sglang#59465) serves neither model on one of these cards: its paths for
NemoChonk's MXFP4 experts are SM100's, or dequantize them to bf16, more than the card holds.

```sh
# flyx (M: the model's first GGUF, D: its mtp-*.gguf; C: 16384, or 40960 for the prefill prompts)
# the decode expert profile, learned once on prompts no timed set uses
sed -n 11,24p bench/prompts/chat_short.jsonl > learn.jsonl
flyx bench M --prompts learn.jsonl -n 256 --ignore-eos --ctx 16384 --no-spec
flyx serve M --ctx C --drafter none                  # flyx
flyx serve M --ctx C --drafter-file D                # flyx + MTP
# llama.cpp, T: the machine's CPU threads (27, 12)
llama-server -m M -fa on -c C -np 1 --jinja -t T -ngl 99 [-ub 8192 -b 8192] [-md D --spec-type draft-mtp]  # Nano, RTX PRO 6000
llama-server -m M -fa on -c C -np 1 --jinja -t T --fit on -lm dio [-md D --spec-type draft-mtp]             # Flash
llama-server -m M -fa on -c C -np 1 --jinja -t T --moe-cache-fit [-md D --spec-type draft-mtp]              # Nano, RTX 5090
# each server alone on the GPU (URL: its address, P: bench/prompts/); --reasoning-effort low: thinking off
python -I bench/ab/chat_bench.py URL decode P/chat_short.jsonl --limit 10 --tokens 256 --reasoning-effort low  # code_short: --limit 8
python -I bench/ab/chat_bench.py URL turns P/chat_short.jsonl --limit 5 --tokens 24 --reasoning-effort low
python -I bench/ab/chat_bench.py URL prefill P/prompt_6k.txt --head 4029 --label prompt_1k.txt --reasoning-effort low  # 1,003 tokens
python -I bench/ab/chat_bench.py URL prefill P/prompt_6k.txt --reasoning-effort low                                    # 5,577
python -I bench/ab/chat_bench.py URL prefill P/prompt_6k.txt --parts 6 --label prompt_32k.txt --reasoning-effort low   # 33,384
```

---

## 8. Benchmarking tools in this repo

| Tool | Purpose & Command |
|---|---|
| `flyx bench` | End-to-end decode speed + tokens/round + GPU clocks/power/throttling (`flyx bench MODEL -n 128 --json`). |
| `bench/prompts/make_coding_prompt.py` | Deterministic `1K–256K` long-context coding and 4-needle NIAH prompt generator from tracked repository sources. |
| `bench/prompts/make_long_chat_prompts.py` | Four chat prompts of up to 200,000 tokens, each with needles at fixed depths and a task after them, as a prompt set: from the repository's sources at a commit and a public-domain novel, counted with the target's tokenizer and chat template. |
| `bench/ab/ab.sh` | Interleaved A/B comparison across builds or env vars: `bench/ab/ab.sh decode\|prefill MODEL A B`. |
| `bench/drafters_27b.sh` + `bench/drafters_table.py` | Multi-workload drafter comparison across `code`, `cache`, `list` and `reason` prompts. |
| `bench/tiers/run_tiers.sh` + `bench/tiers/tiers_table.py` | One model's quantization tiers against its drafters on those workloads: decode speed, size, peak VRAM, KL against the unquantized model, every drafted text checked against plain decoding; every tier and drafter loaded on a real card of each size, with a display and headless, at each RAM size (`--vram-reserve`; `--ram-reserve` with `--kv-ram auto`, so that K/V and streamed layers share half of it) for the context it gets and timed there (flyx streams layers from RAM to hold a context the card cannot), and two tiers to offer per card, drafted at 100 tok/s or faster (the best KL with 32K of context, the best with the model's own), several models' merged into one card table by perplexity; the recommended tiers packed with their drafters in order (`flyx pack`), checked to decode as their GGUFs do and to load on a real card as measured, and the repository's `flyx-tiers.json` that `flyx run` picks a card's tier by. A configuration file per model (`bench/tiers/models/`); the steps and checks are [`bench/tiers/README.md`](../bench/tiers/README.md). |
| `bench/prompts/` | Fixed prefill prompt fixtures (`p512.txt`, `long.txt`, `prompt_6k.txt`) and long chat prompts. |
| `bench/replay/agent_replay.py` | Multi-turn tool-using OpenAI replay measuring recomputed prompt tokens and TTFT p50/p95. |
| `bench/replay/record_proxy.py`, `bench/replay/fetch_prompts.py` | A real Claude Code session recorded: a proxy between Claude Code and `flyx serve` that passes every stream through as it comes and writes each `/v1/messages` request (its `kind`: main, auxiliary, subagent, compaction, `count_tokens`) to a JSONL trace (`record_proxy.py --upstream URL --out trace.jsonl`); `fetch_prompts.py record --prompt NAME --upstream URL --out trace.jsonl` runs a multi-turn `claude -p` session on one of five coding prompts of `abilzerian/LLM-Prompt-Library` (MIT; fetched at a pinned commit, SHA-256 checked, into a cache outside the repository, never kept here) in a clone of this repository at a fixed commit. |
| `bench/replay/trace_replay.py` | Such a trace replayed as a deterministic benchmark: every request sent again with `max_tokens` N, `ignore_eos`, a fixed `seed` (preserving realistic recorded/default sampling and `thinking`; optional `--greedy`), streamed; per turn TTFT, engine prefill and decode (the request log's, by message id), e2e, tokens and a SHA-256 of the reply; `--abba --runs 5 --a-cmd ... --b-cmd ...` runs two builds on fresh servers in ABBA order; `--compare A B [--aa-baseline X Y]` fails when any reply differs and calls a regression where a median (TTFT, prefill, decode tok/s, e2e) is worse by more than max(A/A noise, `--threshold-pct` 1%), with a markdown table for a PR. |
| `cuda_bench` | Kernel microbenchmarks (`gemm`, `skinny`, `planes`, `planes4`, `fp4`, `decode`, `tc`, `tcg`, `w4a4`, `place`, `pick`, `gdn`, `attn`, `flash`, `flash_pack`, `relflash`, `relround`, `mlp`, `blocks`, `q8runs`, `passtiles`, `rounds`, `group`, `moe`, `moe_pass`, `route`, `moe_prefill`, `sublayer`, `loopctl`, `seqs`, `strata`, `mma`, `host_read`, `graphs`; `cuda_bench tcg [ROWS...]`: the prefill GEMM's configurations on Gemma 4's dense shapes at a short prompt's rows; `cuda_bench flash NH NKV TOKENS CHUNK [HD [WINDOW]]`: prefill attention of one prompt in passes of CHUNK rows, WINDOW > 0 a sliding window of that many keys (binary16 cache alone); `cuda_bench flash_pack` (the same arguments): `flash`'s passes on the per-head prefill attention kernel, a query head a block against two query heads of a KV head a block (GQA packing), ms each way and whether both gave the same bits; `cuda_bench moe_prefill [gptoss\|q8_0\|mxfp4\|bf16] [ROWS...]`: experts in prefill passes, each model's activation fused, Gemma 4 26B-A4B's and gpt-oss-20b's; `cuda_bench place KMAX [unlisted:]NxK...`: the 1..16-row GEMMs at 8 placements of a session's scratch, with the driver's shared memory carveout and with `skinny_l1`, the one the table's rule gives marked; `unlisted:` as a shape no table lists) and tuning table generator (`cuda_bench tune [FAMILIES] [FILE.gguf...] [NxK...]`; NxK: a model's bf16 GEMMs alone, for a table that inherits the rest). |
| `bench/quality/kld` | Next-token distributions on texts fed token by token (teacher forcing), against another setting's or llama.cpp's: KL divergence (mean, p90, p99), the same top-1 and both perplexities. Against another setting: `kld MODEL --text FILE [--text FILE ...] --start S --tokens N --save REF.bin`, then the same with the other setting and `--ref REF.bin`. Against llama.cpp on the same model file: `llama-perplexity -m MODEL -f TEXT -c 512 --kl-divergence-base llama.kld` (TEXT of at least twice `-c` tokens), then `kld MODEL --ref-llama-cpp llama.kld`: each of the file's chunks through flyx from its first token (the bos where llama.cpp's vocabulary adds one), its second half compared position by position; the KL is D(llama.cpp || flyx) over the entries above log-probability -16, as `llama-perplexity --kl-divergence` sums it, and llama.cpp's perplexity is the file's as it reads it (a next token below the floor counts as the floor). The file's layout is llama.cpp `075e6c75`'s; a file whose size its header does not give is refused, and a KL number goes with llama.cpp's commit and both command lines. With `--image` (a reply teacher forced after an image and `--prompt`) it prints each image's tokens in the prompt against its tokens at its own size: an image gets at most half of what the context leaves a prompt, so at the default context (2048) one of more than 888 tokens is shrunk; give `--ctx` room (another engine's context) where the comparison is with an engine that takes it whole. |
| `tree_bench` | Speculative tree verification latency and acceptance: `tree_bench MODEL [--ctx-at P] [--widths 1,15,31,63] [--drafted T]` (every width timed from the same context; trees of up to 63 drafts where the backend lowers them). |
| `flyx bench --prompts` | A prompt set (`{"question"}`, `{"messages"}` or `{"ids"}` a line), every prompt's tokens and rounds in the `--json` record: `flyx bench MODEL --prompts FILE.jsonl [--suffix S] [--limit N] --json OUT.json`. |
| `bench/ab/rounds_by_kind.py` | Such records' rounds by what they were (plain decoding's, a drafter's by the drafts it verified, a lookup round's): each kind's share and time from the gaps between the host's reads, a reply's first rounds (a fresh session's graph captures) left out, the steady rate, and several runs priced at the costs they share: `python -I bench/ab/rounds_by_kind.py RUN1.json RUN2.json [--skip N]`. |
| `bench/ab/paired_records.sh`, `bench/ab/summarize_records.py`, `bench/ab/same_runs.py` | Two builds' `flyx bench --prompts` runs in turns (waiting for a quiet GPU), their medians, and whether two runs give the same answers and rounds. |
| `bench/ab/server_bench.py` | A `flyx bench --prompts` record's prompts, token for token, through an SGLang, vLLM or llama.cpp server: its decode tok/s as flyx counts it, its time to the first token, its tokens a round (SGLang's), and how many answers are the record's (sections 3, 4 and 5). |
| `bench/ab/chat_bench.py` | An OpenAI-compatible chat server (flyx, llama.cpp, SGLang, vLLM) as a chat client sees it, one request at a time, streamed, greedy, the same body for every engine (`--reasoning-effort` sets the thinking where a template takes it): `decode` (a set's decode tok/s and median TTFT), `prefill` (a prompt file, or its first bytes, or copies of it: the best of three end-to-end 1-token requests and of three streamed TTFTs, each request with its own first line) and `turns` (two follow-ups in each conversation: their TTFT) (section 7). |
| `bench/ab/chat_bench_concurrent.py` | Prompt sets (`{"question"}` a line) through any OpenAI-compatible `/v1/chat/completions` server at a concurrency and a temperature, the same requests for every engine: decode tok/s, time to the first token, throughput. |
| `bench/trace/` | CUPTI kernel timeline analysis (`gaps.py`, `layer_times.py`, `per_matrix.py`, `prefill_kinds.py`). |
