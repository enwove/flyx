# Benchmarks

Reproducible measurements of `flyx` (decode and prefill, long context and needle recall, speculative drafters, and other engines on the same GPU and prompts) with exact hardware, models, and commands.

Each section is one model, or one family of drafters, on the hardware it was measured on: its setup, the results, notes
on them, then the commands that reproduce them. Every table names its GPU, driver and workload; decoding is
greedy unless a section says otherwise, rates are tokens a second, and "tokens a round" counts what one
speculative round accepted. Wherever a section says so, every drafted answer was checked against plain decoding's,
token for token.

1. [Qwen3.8-27B on consumer GPUs](#1-qwen38-27b-on-consumer-gpus): decode and prefill on four cards, `flyx bench` on six, coding at 262K context, needle recall, DFlash2 ring memory.
2. [Inkling-2-Mini with DSpark on consumer GPUs](#2-inkling-2-mini-with-dspark-on-consumer-gpus): plain against DSpark decode, prefill, Windows startup.
3. [Speculative drafters on the RTX PRO 6000](#3-speculative-drafters-on-the-rtx-pro-6000): DSpine, DFlash2, DFlash and MTP on Qwen3.8-27B and Qwen3-8B; EAGLE-4; against Tencent's and SGLang's implementations.
4. [MiniCPM5-1B with DV](#4-minicpm5-1b-with-dv-rtx-5060-ti-8-gb): DV drafting from private drafter inputs.
5. [Benchmarking tools in this repo](#5-benchmarking-tools-in-this-repo).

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
EAGLE-4 against their authors' own implementations in SGLang.

### Block drafters on Qwen3.8-27B and Qwen3-8B: DSpine, DFlash2, DFlash, MTP

An RTX PRO 6000 Blackwell Server Edition for each table (96 GB; flyx Release,
`cmake --preset dev -DFLYX_CUDA_ARCHS=120-real` with CUDA 13.0's `nvcc`), greedy, thinking off unless said, up to 1024
new tokens a prompt, each prompt in a fresh session, each table from one run of one build: the Qwen3.8-27B table flyx
at #9 (74fb8e61) on driver `595.112.07`, the Qwen3-8B table #95's series as it was on 9329c480, on a Modal instance
(driver `620.70.06`):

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
| GSM8K | 96.3 | 470.3 (5.88) | 703.5 (8.73) | 481.6 (6.10) | **768.2** (9.82) | 659.2 (10.00) |
| MATH-500 | 96.5 | 560.5 (7.11) | 667.7 (8.41) | 570.7 (7.24) | **692.5** (8.77) | 592.3 (8.81) |
| HumanEval | 96.4 | 480.9 (6.11) | 579.6 (7.27) | 488.7 (6.18) | **611.5** (7.73) | 531.3 (7.85) |
| MBPP | 96.4 | 474.6 (5.99) | 558.4 (6.95) | 487.2 (6.17) | **596.9** (7.56) | 513.5 (7.58) |
| MT-Bench | 96.3 | 220.1 (2.67) | **294.9** (3.50) | 214.5 (2.71) | 285.3 (3.58) | 242.1 (3.58) |
| chat | 96.5 | 262.5 (3.20) | 364.1 (4.37) | 259.4 (3.27) | **365.8** (4.58) | 306.1 (4.57) |
| GSM8K, thinking | 96.6 | 261.0 (3.17) | 340.3 (4.06) | 260.3 (3.27) | **345.1** (4.32) | 294.5 (4.39) |
| MBPP, thinking | 96.6 | 249.4 (3.01) | **298.4** (3.50) | 246.2 (3.09) | 293.0 (3.67) | 248.5 (3.76) |

- DFlash's round costs about what DSpine's does (the load-time timings: 12.36 / 12.63 / 13.34 ms for 3 / 7 / 15 drafts
  against 11.56 / 11.89 / 13.35; plain decoding's 10.56), and DSpine accepts 1.2 to 1.6 times as many tokens a round
  and is that much faster: GSM8K at 15 drafts 9.82 against 6.10 tokens a round, 768.2 against 481.6 tok/s.
- On GSM8K DSpine accepts about what its authors report (at 15 drafts 9.82 tokens a round from its NVFP4 layer copies,
  9.99 from its exact weights; theirs 10.55), DFlash too (6.10; theirs 6.32); on MT-Bench both less (3.58 and 2.71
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
python -I bench/ab/sglang_bench.py plain_gsm8k.json --json sglang_gsm8k.json
```

Its column was measured on another RTX PRO 6000 Blackwell Server Edition (driver `620.70.06`, as the flyx rows').
Against the plugin at 15 drafts flyx is 15.1-19.5% faster on every set (21.8% on MT-Bench with widths chosen every
round), at about the same tokens a round: its round is shorter. Every flyx answer is plain decoding's; SGLang's
speculative answers were its own plain decoding's in 8 of the 30 GSM8K prompts (`--same-as` a run of the server
without `--speculative-*`).

This GPU's table (`backends/cuda/variants/sm120/tables/rtxpro6000.toml`, `cuda_bench tune gemm` on the four bf16
GEMMs Qwen3-8B runs, on bf16 inputs, driver `620.70.06`) gives them rules of their own at 1..16 rows, bit-identical
configurations: q|k|v, attention out, mlp gate|up and mlp down read 1416, 1360, 1507 and 1431 GB/s at 1 row and 1354,
1327, 1447 and 1334 at 16 (the mlp down from 9 rows with each column tile's chunks split among four blocks).

### EAGLE-4 on Qwen3.8-27B BF16 against SGLang's EAGLE-4 (RTX PRO 6000 Server Edition)

One RTX PRO 6000 Blackwell Server Edition (96 GB, 600 W, driver `620.70.06`, a Modal instance; flyx built with `cmake
--preset dev-full` for `sm_120` with CUDA 13.0's `nvcc`, its GEMMs from `variants/sm120/tables/rtxpro6000.toml`); the
six sets of the block-drafter tables above (the same md5s; 174 prompts: chat 24, the others 30), up to 256 new tokens a
prompt, thinking off, both engines through their OpenAI `/v1/chat/completions` with the same requests
(`bench/ab/chat_bench.py`: request i of a set seed 7 + i, in a second round 1007 + i and in a third 2007 + i, top-p 1,
no penalties), every request once untimed first.

- **Model**: `Qwen/Qwen3.8-27B` (`37561816`, BF16), converted with `EAGLE-Corp/Qwen3.8-27B-EAGLE4` (`f58a5985`).
- **SGLang**: the EAGLE-4 release's SGLang (`eagle-harness 0.1.5`, `sglang 0.5.23.dev252+eagle.9`, its
  `EAGLE_HARNESS` worker) on the same GPU and checkpoints, its two documented recipes: the quickstart's
  (`--disable-overlap-schedule --speculative-num-steps 12 --speculative-eagle-topk 4
  --speculative-num-draft-tokens 16`, with `--max-running-requests 8 --mem-fraction-static 0.9`: at its defaults the
  mamba state reservation leaves no KV cache on one 96 GB GPU) and the measured one (`--dtype bfloat16
  --attention-backend flashinfer --page-size 1 --max-running-requests 32 --cuda-graph-max-bs-decode 32
  --cuda-graph-backend-decode full --chunked-prefill-size 16384 --mamba-ssm-dtype bfloat16
  --speculative-draft-model-quantization unquant --speculative-draft-attention-backend flashinfer
  --speculative-attention-mode prefill`, the same 12 steps, top 4, 16 tokens, `{"mode":"serve"}`), each case
  against the better of the two. Eight requests at a time both take `--max-mamba-cache-size 24` (and the
  measured recipe `--mem-fraction-static 0.86`): its mamba state cache holds three states a request, and at its
  defaults it runs at most 3 requests at once with the measured recipe and 4 with the quickstart's.

```sh
PYTHONPATH=python/convert python -m flyx_convert --model Qwen3.8-27B --draft Qwen3.8-27B-EAGLE4 -o q38-e4.flyx
flyx serve q38-e4.flyx --port 8080 --no-browser --ctx 16384 --presence-penalty 0 --drafter eagle4 --sessions 8
python -m sglang.launch_server --model-path Qwen3.8-27B --port 30000 --context-length 16384 \
  --speculative-algorithm EAGLE_HARNESS --speculative-draft-model-path Qwen3.8-27B-EAGLE4 ...   # a recipe above
python -I bench/ab/chat_bench.py --url URL --conc C --temp T --max-new 256 --json R.json chat_short.jsonl ...
```

One request at a time, the two engines in turn in one container (two rounds: SGLang's measured recipe, its quickstart's,
then flyx), SGLang restarted with the EAGLE-4 caches its first starts there wrote (one start of each recipe, the
measured one first, serving an untimed pass at each temperature; each recipe's timed starts load the caches its own
first start wrote): decode `tok/s` (tokens after the first over the time from the first to the last, per request),
SGLang's measured recipe (its quickstart recipe: 118.6, 113.7 and 106.4 over all at T = 0, 0.7 and 1, ahead of the
measured one only on HumanEval and MBPP at T = 0.7, 202.0 and 143.6), and the end-to-end throughput (every new token
over the wall time, time to the first token included).

| concurrency 1 | flyx T = 0 | SGLang T = 0 | flyx T = 0.7 | SGLang T = 0.7 | flyx T = 1 | SGLang T = 1 |
|---|---:|---:|---:|---:|---:|---:|
| chat (24) | **96.0** | 90.8 | **90.4** | 84.3 | **85.5** | 79.2 |
| GSM8K | **161.8** | 150.2 | **159.6** | 142.4 | **154.8** | 137.7 |
| HumanEval | **284.1** | 209.4 | **271.7** | 197.1 | **269.5** | 186.9 |
| MATH-500 | **151.4** | 138.4 | **149.4** | 133.5 | **141.1** | 127.8 |
| MBPP | **162.1** | 150.0 | **153.6** | 140.0 | **145.6** | 131.8 |
| MT-Bench | **88.6** | 80.8 | **85.2** | 77.4 | **79.5** | 74.5 |
| all 174 | **133.3** | 121.1 | **129.0** | 115.1 | **122.6** | 110.6 |
| throughput | **129.7** | 118.0 | **125.6** | 112.3 | **119.6** | 108.0 |

Eight requests at a time (`--sessions 8`; SGLang's measured recipe, its quickstart one 541.8, 513.2 and 490.9 in the
same rounds, from the caches its own first start wrote): throughput, every new token over the wall time of the 174
requests, the two engines in turn in one container (three rounds at each temperature, SGLang first in each; the mean of
the three), SGLang restarted with the EAGLE-4 caches its first start there wrote as above (live costs, served chain
widths; that first start's own 565.8, 481.5 and 533.6): flyx against SGLang a round 1.044 to 1.052 at T = 0, 1.071 to
1.075 at 0.7 and 1.071 to 1.116 at 1. A request decodes 2.8% faster on flyx at T = 0 (85.0 against 82.7 tok/s), 5.2%
faster at 0.7 (81.9 against 77.8) and 6.9% faster at 1 (79.6 against 74.5), and has its first token sooner (108 to 116
ms against 171 to 182).

| concurrency 8 | flyx | SGLang |
|---|---:|---:|
| T = 0 | **626.0** | 598.0 |
| T = 0.7 | **609.0** | 567.8 |
| T = 1 | **593.8** | 543.7 |

Greedy, every flyx reply is its plain decoding's, alone and eight at a time; sampled, every reply eight at a time is the
one it gets alone with the same seed. flyx's drafts are NVFP4 (`draft_weights=auto` beside a BF16 target; `exact`, its
bf16 weights, 9% slower one at a time on chat and MT-Bench, `q8` 3%), its rounds chosen by cost and acceptance among the
drafter's chains of 1 to 15, its trees of 15 drafts (a beam of 4 for 10 steps, best first greedy; sampled, the
candidates scored by how likely each is the target's choice, [tree verification](design/tree-verification.md)) and
prompt-lookup rounds; eight sessions' rounds are batched up to 64 rows (`wide`; in batches of 16 rows, `wide=0`, 322.5
tok/s at T = 0, two rounds in another container, 628.1 there with `wide`), the chains drafted in lockstep, trees alone,
each batch priced by rounds of eight sessions the engine times at load (the target's rows at the first and the last row
of each tile of 16, of plain decoding and lookup rounds of 3 and 7 drafts, beside a chain of 5 at 16 rows; the chains of
1, 3, 5 and 7 on every session, a lockstep step and a session's step fitted to them); each session's GDN mixer (where
every session's rows fit `gdn_round`: 8 at most, the layer without adapters; its blocks fold the state and window to the
session's last round's accepted rows first, the fold that round's commit leaves pending) and attention, each lockstep
draft step's own kernels and the sampling of the sessions that sample, one launch for all the sessions (`seq_batch`),
the head over all the batch's rows at once (the certified head, greedy and sampled from the top k as the server's
default 20 with top-p 1: an e4m3 screen of the vocabulary, each sampled row's key from the exact scores of the columns
leading its 40 best warps of lower bounds, the columns that may reach some row's key scored exactly, about 3% of the
vocabulary for a batch of 48 to 64 rows, and each sampled row's certificate; a sampled row's top-k from a list of its
largest logits), the GEMMs of 17..64 rows on the bf16 rows their fused producers write where they have them. Its bf16
GEMMs of rounds take their inputs rounded once to bf16 (against three bf16 parts: KL 0.00010, GSM8K 95.22% against
95.15%, [numerics](design/numerics.md)), its head three bf16 parts at every row count; most of its GEMMs of 5120 columns
split a column tile's chunks among four blocks at 9..16 rows (the mlp down from 5 rows: 1365 GB/s at 16), its GEMMs of
17..64 rows read each span of weights once for every tile of 16 rows, their 16 chunks of K four at a time (the gate|up's
two past 32 rows), each chunk's sum added to its row's total in chunk order (`k_gemm_skinny_fold`, a block's warps 8
columns each, from 7 to 11 a block as the shape's tiles fill the 188 SMs, the mlp down's and the out projections'
weights loaded evicted first, `ld.global.cs`: at 64 rows the gate|up 1486 GB/s, the mlp down 1519, the GDN in 1460,
q|k|v|gate 1453, the out projections 1439, the kernel alone on the bf16 rows), and its prefill GEMMs on bf16 weights a
TMA pipeline of 256 x 128 tiles (`k_gemm_tma`, `sm_120a`) where its blocks fill the SMs, else cp.async tiles of 64 rows
(a chat prompt's first token after about 47 ms).

#### 200,000-token prompts

Four chat prompts of up to 200,000 tokens with the chat template (`bench/prompts/make_long_chat_prompts.py --rev
86360f0`, MD5 `9bae93700eb1cec1a8629333ab30ed9a`, 199,985 to 199,998 tokens: flyx's C++ and CUDA sources with a
passphrase at half depth and an ISO 8601 parser to write, its backend's sources with four codes and the files to
explain, its Python sources with a passphrase and a file to repeat with docstrings, War and Peace with a phrase at three
quarters and a summary chapter by chapter), one at a time, up to 512 new tokens, the first prompt once untimed first.
Every timed question starts `[run c1 tT] ` and the untimed one `[warm c1 tT] ` (`--tag`), so neither engine's prefix
cache serves a timed prompt. flyx runs one session, its K/V binary16 on the GPU (SGLang's: bf16), in passes of 3968 rows
(`--prefill-chunk 4096` and the table's `[[prefill_rows]]` rule, every row the bits passes of 4096 give it); SGLang one
request (`--max-running-requests 1 --max-mamba-cache-size 6 --skip-server-warmup`, the measured recipe with
`--cuda-graph-max-bs-decode 1 --mem-fraction-static 0.86`, the quickstart's with `--mem-fraction-static 0.9`).

```sh
flyx serve q38-e4.flyx --port 8080 --no-browser --ctx 204800 --presence-penalty 0 --drafter eagle4 --sessions 1 \
  --kv 16 --kv-method exact --kv-ram 0 --prefill-chunk 4096
python -m sglang.launch_server --model-path Qwen3.8-27B --port 30000 --context-length 204800 \
  --max-running-requests 1 --max-mamba-cache-size 6 --skip-server-warmup ...   # a recipe above
python -I bench/ab/chat_bench.py --url URL --temp T --max-new 512 --warm-first 1 --tag "c1 tT" --json R.json \
  long200k.jsonl
```

Decode `tok/s` per request as above; the time to the first token, the mean of the twelve (four a temperature); the
throughput, every new token (2048) over the wall time. One round at each temperature, the engines in turn in one
container (each SGLang recipe restarted with the EAGLE-4 caches its own first start there wrote, serving an untimed
request), flyx's plain decoding after them; SGLang's measured recipe, ahead of its quickstart one in every row (the
quickstart's 57.3 s, 69.9, 67.8 and 63.3 tok/s, 7.93, 7.90 and 7.84). At T > 0 a round of SGLang's replies is one
sample: they follow its speculation's state, not the request's seed.

| 200k, one at a time | flyx | SGLang |
|---|---:|---:|
| time to the first token | **52.2 s** | 56.6 s |
| decode, T = 0 | **89.9** | 72.8 |
| decode, T = 0.7 | **83.3** | 72.4 |
| decode, T = 1 | **77.6** | 68.8 |
| throughput, T = 0 | **8.85** | 8.05 |
| throughput, T = 0.7 | **8.79** | 8.05 |
| throughput, T = 1 | **8.71** | 8.00 |

Every flyx reply at T = 0, 0.7 and 1 is its plain decoding's (23.0 tok/s at T = 0, the first token after 52.0 s) and
gives its needles, 7 of 7 (SGLang's measured recipe declined to write one at T = 1, a passphrase; its quickstart one
gave 7 of 7). flyx's prefill of such a
prompt (nsys, plain decoding, in another container) runs 49.8 s of kernels: its attention 23.4 s (`k_flash_gqa32`, which
this GPU's table gives the 27B's shape: about 340 TFLOPS of the 7.9 PFLOP), its GEMMs 24.0 s (`k_gemm_tma`, about 405
TFLOPS of the 9.7 PFLOP), its gated delta nets 2.0 s, the rest 0.5 s.

---

## 4. MiniCPM5-1B with DV (RTX 5060 Ti 8 GB)

Hardware: RTX 5060 Ti 8 GB, driver `610.88`, CUDA `13.5`, Windows 11 (native, MSVC), the desktop holding about 3.3 GB of the GPU. Model: `openbmb/MiniCPM5-1B` in BF16, its DV files made from bifill-dv's checkpoints on Hugging Face (`panmz/bifill-dv`, a private repository: without access to it the DV rows below cannot be reproduced; [models](models.md) has the commands, [DV](design/dv.md#the-description-and-the-file-abi-42) the files), binary16 K/V (`--kv 16`). Prompts: GSM8K's first 100 test questions as bifill-dv prompts them (`gsm8k_test.jsonl`, made from the public `openai/gsm8k` as below; the instruction below after each), greedy, at most 512 new tokens. Every DV run generates plain decoding's tokens for all 100 (`tests/e2e/check_dv.py`).

`gsm8k_test.jsonl` is GSM8K's test split, one `{"question", "answer"}` object a line in the dataset's order, as bifill-dv writes it (sha256 `ca6e7c5108b7ab7bc920c707e021b21bd9bdaf725e48a179b781ce4be1e9ad13`, its lines ending in CRLF; with LF line ends the same prompts, sha256 `752adc99f23132275139f1f7be57126b08735a55daf0c56859ee6df70abafbac`):

```python
import json
from datasets import load_dataset  # pip install datasets
with open("gsm8k_test.jsonl", "w", encoding="utf-8", newline="\r\n") as f:
    for r in load_dataset("openai/gsm8k", "main", split="test"):
        f.write(json.dumps({"question": r["question"], "answer": r["answer"]}, ensure_ascii=False) + "\n")
```

| File | Drafter | Decode `tok/s` | Tokens / round |
|---|---|---:|---:|
| `minicpm5-1b.flyx` | none (`--no-lookup`) | 226.7 | 1.00 |
| `minicpm5-1b-dv-res2.flyx` (beam 31:8:cov) | DV, 31 drafts every round (`--width 31`) | 320.1 | 5.02 |
| `minicpm5-1b-dv-res2.flyx` | DV, rounds chosen per round | **338.7** | 4.30 |
| `minicpm5-1b-dv-b2h.flyx` (with its V-LoRA) | none (`--drafter none --no-lookup`) | 179.2 | 1.00 |
| `minicpm5-1b-dv-b2h.flyx` | DV, 31 drafts every round (`--width 31`) | 387.2 | 7.08 |
| `minicpm5-1b-dv-b2h.flyx` | DV, rounds chosen per round | **426.1** | 6.37 |

Commands:

```sh
S='\nPlease reason step by step, and put your final answer within \boxed{}.'
C="--prompts gsm8k_test.jsonl --kv 16 --ctx 2048 --limit 100"
flyx bench minicpm5-1b.flyx $C --suffix "$S" --no-lookup --json plain.json
flyx bench minicpm5-1b-dv-res2.flyx $C --suffix "$S" --drafter dv --width 31 --json dv31.json
flyx bench minicpm5-1b-dv-res2.flyx $C --suffix "$S" --drafter dv --json dv.json
flyx bench minicpm5-1b-dv-b2h.flyx $C --suffix "$S" --drafter none --no-lookup --json b2h_plain.json
flyx bench minicpm5-1b-dv-b2h.flyx $C --suffix "$S" --drafter dv --width 31 --json b2h31.json
flyx bench minicpm5-1b-dv-b2h.flyx $C --suffix "$S" --drafter dv --json b2h.json
python -I tests/e2e/check_dv.py --drafted dv31.json --plain plain.json --same-target
python -I tests/e2e/check_dv.py --drafted dv.json --plain plain.json --same-target
python -I tests/e2e/check_dv.py --drafted b2h31.json --plain b2h_plain.json --same-target
python -I tests/e2e/check_dv.py --drafted b2h.json --plain b2h_plain.json --same-target
```

`check_dv.py` passes for each DV run against the plain run of its file's target (`plain.json` for the `-dv-res2`
file, `b2h_plain.json` for the `-dv-b2h` file): the same generated tokens for every question.

After long prompts (the three `bench/prompts/summarize_*.txt`, 3110 to 5949 tokens; 200 tokens, a new engine each) `minicpm5-1b-dv-res2.flyx`'s DV of 31 drafts every round gives 1.75 to 1.95 tokens a round and decodes at 0.31 to 0.42 times plain decoding; with its rounds chosen per round it runs plain decoding's and lookup rounds there (1.00 to 1.02 tokens a round), at about plain decoding's speed. Every text is plain decoding's. DV drafts only when named.

```sh
for p in bench/prompts/summarize_*.txt; do
  flyx run minicpm5-1b.flyx -f $p --chat --no-think -n 200 --kv 16 --ctx 8192 --no-spec --no-lookup
  flyx run minicpm5-1b-dv-res2.flyx -f $p --chat --no-think -n 200 --kv 16 --ctx 8192 --drafter dv --width 31
  flyx run minicpm5-1b-dv-res2.flyx -f $p --chat --no-think -n 200 --kv 16 --ctx 8192 --drafter dv
done
```

---

## 5. Benchmarking tools in this repo

| Tool | Purpose & Command |
|---|---|
| `flyx bench` | End-to-end decode speed + tokens/round + GPU clocks/power/throttling (`flyx bench MODEL -n 128 --json`). |
| `bench/prompts/make_coding_prompt.py` | Deterministic `1K–256K` long-context coding and 4-needle NIAH prompt generator from tracked repository sources. |
| `bench/ab/ab.sh` | Interleaved A/B comparison across builds or env vars: `bench/ab/ab.sh decode\|prefill MODEL A B`. |
| `bench/drafters_27b.sh` + `bench/drafters_table.py` | Multi-workload drafter comparison across `code`, `cache`, `list` and `reason` prompts. |
| `bench/tiers/run_tiers.sh` + `bench/tiers/tiers_table.py` | One model's quantization tiers against its drafters on those workloads: decode speed, size, peak VRAM, KL against the unquantized model, every drafted text checked against plain decoding; every tier and drafter loaded on a real card of each size, with a display and headless, at each RAM size (`--vram-reserve`; `--ram-reserve` with `--kv-ram auto`, so that K/V and streamed layers share half of it) for the context it gets and timed there (flyx streams layers from RAM to hold a context the card cannot), and two tiers to offer per card, drafted at 100 tok/s or faster (the best KL with 32K of context, the best with the model's own), several models' merged into one card table by perplexity; the recommended tiers packed with their drafters in order (`flyx pack`), checked to decode as their GGUFs do and to load on a real card as measured, and the repository's `flyx-tiers.json` that `flyx run` picks a card's tier by. A configuration file per model (`bench/tiers/models/`); the steps and checks are [`bench/tiers/README.md`](../bench/tiers/README.md). |
| `bench/prompts/` | Fixed prefill prompt fixtures (`p512.txt`, `long.txt`, `prompt_6k.txt`), and the long chat prompts and the prompt sets DV is measured on. |
| `bench/replay/agent_replay.py` | Multi-turn tool-using OpenAI replay measuring recomputed prompt tokens and TTFT p50/p95. |
| `cuda_bench` | Kernel microbenchmarks (`gemm`, `skinny`, `fp4`, `decode`, `tc`, `w4a4`, `w12`, `head`, `pick`, `gdn`, `attn`, `flash`, `mlp`, `blocks`, `q8runs`, `rounds`, `moe`, `strata`, `mma`, `host_read`, `graphs`) and tuning table generator (`cuda_bench tune [FAMILIES] [FILE.gguf...] [NxK...]`; NxK: a model's linears alone, the shapes `--backend-opt log_shapes=1` prints, of 1..16 rows with `gemm` and of 17..64 with `rows`, for a table that inherits the rest; an output head's 17..64-row rule comes from `cuda_bench head NxK`, on the head's own kernels; `cuda_bench head MODEL ROWS [TOP_K]` the certified head on a `.flyx` file's head and real rows of its input, greedy and top-k sampled: the columns it scores, its time against W12's, its tokens against the full head's). |
| `tree_bench` | Speculative tree verification latency and acceptance: `tree_bench MODEL [--ctx-at P] [--widths 1,15,31,63] [--drafted T]` (every width timed from the same context; trees of up to 63 drafts where the backend lowers them). |
| `flyx bench --prompts` | A prompt set (`{"question"}`, `{"messages"}` or `{"ids"}` a line), every prompt's tokens and rounds in the `--json` record: `flyx bench MODEL --prompts FILE.jsonl [--suffix S] [--limit N] --json OUT.json`; `tests/e2e/check_dv.py` scores and compares such records. |
| `bench/ab/paired_records.sh`, `bench/ab/summarize_records.py`, `bench/ab/same_runs.py` | Two builds' `flyx bench --prompts` runs in turns (waiting for a quiet GPU), their medians, and whether two runs give the same answers and rounds. |
| `bench/ab/sglang_bench.py` | A `flyx bench --prompts` record's prompts, token for token, through an SGLang server: its decode tok/s as flyx counts it, its tokens a round, and how many answers are the record's (section 3). |
| `bench/ab/chat_bench.py` | Prompt sets (`{"question"}` a line) through any OpenAI-compatible `/v1/chat/completions` server at a concurrency and a temperature, the same requests for every engine: decode tok/s, time to the first token, throughput (section 3). |
| `bench/replay/dv_choice` | DV's per-round choice replayed on recorded rounds (`bench/replay/dv_traces/`), each constant set otherwise: `python -I bench/replay/dv_choice.py table BUILD/bin/dv_choice`. |
| `bench/trace/dv_round_kernels.py` | Where a DV round's time goes, from an `nsys` trace of DV's rounds with graphs off. |
| `bench/trace/` | CUPTI kernel timeline analysis (`gaps.py`, `layer_times.py`, `per_matrix.py`, `prefill_kinds.py`). |
