<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/brand/flyx-readme-banner-dark.svg">
    <img alt="FLYX: fast, lightweight local inference." src="docs/brand/flyx-readme-banner.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2d6a4f" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-555" alt="Windows and Linux">
  <a href="https://discord.gg/ZtUPXBxYhN"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white" alt="Join FLYX Discord"></a>
  <a href="https://enwove.ai/flyx/wechatqr"><img src="https://img.shields.io/badge/WeChat-Join%20Group-07C160?logo=wechat&logoColor=white" alt="WeChat Group QR"></a>
</p>

<p align="center">
  <b>English</b> ·
  <a href="docs/i18n/README_zh.md">中文</a> ·
  <a href="docs/i18n/README_ja.md">日本語</a> ·
  <a href="docs/i18n/README_ko.md">한국어</a> ·
  <a href="docs/i18n/README_es.md">Español</a> ·
  <a href="docs/i18n/README_fr.md">Français</a> ·
  <a href="docs/i18n/README_de.md">Deutsch</a>
</p>

---

<p align="center">
  <a href="#quick-start">Quick Start</a> ·
  <a href="#performance">Performance</a> ·
  <a href="docs/models.md">Models</a> ·
  <a href="docs/server.md">CLI &amp; API</a> ·
  <a href="llms.txt">llms.txt</a>
</p>

**FLYX** is a zero-dependency local LLM engine paired with a native CPU-rendered desktop console (`flyx-ui`, 0 MiB VRAM / ~14 MB RAM) — fast speculative decoding, native long context, tuned per GPU, no setup required. Run supported GGUF models as they are and serve them to the native console, scripts, and coding agents over OpenAI- and Anthropic-compatible APIs.

## News

- **`v0.4.4`** — Faster decode where a model does not fit the card (one expert cache for all layers, whose experts change places with RAM; dense layers streamed evenly over the round), replies planned by their time (`--workload auto|chat|agent|batch`), faster prompts for Mistral 5 Nano at 256K, Gemma 4 NVFP4 and, on RTX 50 cards, GGUF K- and I-quants, a memory budget that follows other programs on the GPU, a fix for damaged images in PDFs that could end the server, and new [256K benchmarks](docs/benchmarks.md) on six models.
- **`v0.4.3`** — Mistral 5 (NemoChonk Nano and Flash: text, MTP & vision), a native desktop console in place of the browser dashboard, `--auto` picking the K/V format and drafters from what fits and what was measured, 1.8–2.5× faster drafted decode where a model and its drafter do not fit the card, faster Gemma 4, per-linear and 4-bit LoRA, `logprobs` & `/v1/score`, and a smaller Windows `.exe` (82.7 MB).
- **`v0.4.2`** — Nemotron-H MoE (`Nemotron-3-Nano-30B-A3B`, Cascade-3), Gemma 4 E2B/E4B on CUDA, 4-bit `--kv nvfp4` K/V cache (default on Muse Glimmer 1.5, opt-in on standard & QSA attention), calibrated best-first DFlash2 draft trees, shared-preamble sessions, Muse Q4_K on 8–16 GB GPUs, major Blackwell TMA / NVFP4 / flash-prefill / norm speedups, and updated RTX 5070 Ti / 5090 tuning tables.
- **`v0.4.1`** — Muse Glimmer 1.5 30B (vision, DFlash2 & 2-bit StrataFlux), Gemma 4 assistant & batched Gemma 4 / gpt-oss / MoE decode on CUDA, default FP8 K/V, CPU Q4_K panel hybrid for dense & MoE offload, major Qwen4 / Muse / Strata kernel speedups, and verified tuning tables across RTX 5070 Ti / 5090 / 4090 / H100 / A100.
- **`v0.4.0`** — Gemma 4, gpt-oss-20b/120b, Inkling-2 LoRA, unified paged offload & planner, major Qwen4/Blackwell kernel speedups, System telemetry strip, and updated RTX 5060 / 5060 Ti / 5090 tuning tables.

<p align="center">
  <img src="docs/media/dashboard-light.png" width="900" alt="FLYX native CPUI desktop console (flyx-ui) showing live throughput, long-context sessions, VRAM and RAM usage, and recent agent requests">
  <br><sub>Native CPUI desktop console (<code>flyx-ui</code>, 0 MiB VRAM / ~14 MB RAM): model management, chat, live throughput, memory breakdown, and one-click agent setup.</sub>
</p>

## Key Features

- **Up to 6× faster generation** — Built-in speculative decoding (MTP, DFlash2, DSpark, and prompt lookup): on an RTX 5090, **712.1 tok/s** on Qwen4-35B-A3B (`NVFP4 + DFlash2`; **625.6 tok/s** on H100 SXM) and **405.6 tok/s** on Muse-Glimmer-1.5-30B (`UD-IQ2_M + DFlash2`; **228.4 tok/s** on a 16 GB RTX 5070 Ti) ([Performance](#performance)).
- **Up to 1M native context on a consumer PC** — Runs Inkling-2-Mini at 1M context on 16 GB VRAM + 32 GB RAM.
- **Flash-Next QSA on 16 GB VRAM + 32 GB-class host memory** — Qwen3.8-Flash-Next UD-IQ1_S ran at 352,256 tokens of configured context on Linux with 28.7 GiB of available host memory at launch. [Measured setup and memory limits](docs/models.md#measured-flash-next-qsa-capacity).
- **Tuned per GPU, zero manual flags** — Ships measured kernel tuning tables for 23 NVIDIA GPUs and automatically sizes context length, K/V precision, and GPU/RAM placement from available memory. No guessing offload counts, batch sizes, or cache types.
- **No install, no dependencies** — CUDA and C++ runtimes are linked in; only the NVIDIA driver (≥ 580) is required. No CUDA Toolkit, Python, or Docker. Shipped as a single-file portable Windows `.exe` (backends + native `flyx-ui` console statically embedded, zero file extraction), a Windows ZIP (`flyx.exe` + `flyx-ui.exe` + C/Python SDK), or a Linux tarball (`flyx` + `flyx-ui`).
- **Native CPUI desktop console & terminal monitor** — `flyx serve` automatically launches `flyx-ui` (0 MiB VRAM / ~14 MB RAM, 7 languages) with guided next-step hints to search/download Hugging Face or local models, chat (text & images), read localized API docs, and watch live throughput, VRAM/RAM split, sessions, requests, and logs ([monitor guide](docs/monitor.md)).
- **One-click coding agent integration** — Speaks OpenAI (Chat Completions, Responses) and Anthropic Messages with tool calls and multi-turn prompt reuse. Launch **Claude Code** or **Codex CLI** straight into your project folder from **Integration** (Windows), or copy ready-to-run commands for **DeepSeek Harness, OpenCode, and Pi**.
- **Verified accuracy** — Every GPU kernel is tested against a `float64` reference; default FP8 K/V stays within **KL 0.0009–0.0016** of 16-bit on 27B; speculative decoding is **token-for-token identical** to plain decoding ([numerics](docs/design/numerics.md)).

## Performance

Decode speed in tokens/s (`v0.4.1`, greedy, FP8 K/V), verified across five GPUs with per-GPU tuning tables. **Plain** decodes with no drafter; **DFlash2** turns speculative decoding on, with same-prompt-set speedup over plain in parentheses.

**Qwen4-35B-A3B (`NVFP4`) + DFlash2** — `code_short` (4 prompts) on Linux GPUs; `all3` (3 mixed prompts × 256 tokens) on the 16 GB RTX 5070 Ti (Windows 11).

| GPU | Quant | Plain | Speculative · DFlash2 |
|---|---|---:|---:|
| **RTX 5090** (32 GB) | `NVFP4` | 279.6 *(chat)* | **712.1** *(code, `auto`; 720.2 `w7`)* |
| **H100 SXM** (80 GB) | `NVFP4` | 216.5 *(code)* | **625.6** (2.89×) |
| **RTX 4090** (24 GB) | `NVFP4` | 178.2 *(chat)* | **530.3** *(code, `auto`)* |
| **A100 PCIe** (40 GB) | `NVFP4` | 132.3 *(code)* | **324.4** (2.45×) |
| **RTX 5070 Ti** (16 GB) | `NVFP4` | 146.4 *(all3)* | **255.3** (1.74×) |

**Muse-Glimmer-1.5-30B (`UD-IQ2_M`) + DFlash2** — `chat_short` (4 prompts), `code_short` (4 prompts), and long context (`Long4K` ~3.2K prompt tokens or 32K 2-bit StrataFlux `--ctx 32768 --kv-method strata`).

| GPU | Quant | Plain | DFlash2 · chat | DFlash2 · code | DFlash2 · long / 32K Strata |
|---|---|---:|---:|---:|---:|
| **RTX 5090** (32 GB) | `UD-IQ2_M` | 112.7 | — | **405.6** | **206.9** *(4K)* |
| **H100 SXM** (80 GB) | `UD-IQ2_M` | 103.9 | **182.3** (1.76×) | **293.3** (2.82×) | **151.9** *(32K Strata, 1.60×)* |
| **RTX 4090** (24 GB) | `UD-IQ2_M` | 66.6 | — | **255.0** | **129.3** *(4K)* |
| **RTX 5070 Ti** (16 GB) | `UD-IQ2_M` | 59.2 | **112.9** (1.91×) | **228.4** (3.90×) | **117.6** *(32K Strata, 2.06×)* |
| **A100 PCIe** (40 GB) | `UD-IQ2_M` | 62.4 | **107.0** (1.72×) | **172.7** (2.79×) | **92.8** *(32K Strata, 1.56×)* |

<sub>**×** is the speedup over plain decoding on the same prompt set, computed from unrounded rates; in the Muse table, **Plain** shows `chat_short` (`code_short` and 32K Strata plain baselines are in [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041)). `—` marks cells not measured in this sweep. Every drafted run matched plain decoding **token for token** (100% Gate 4 parity). Linux, except the RTX 5070 Ti on native Windows 11.</sub>

<sub>**Also measured:** Muse `INT4-Q4_K` + DFlash2 reaches **199.6 tok/s** on `chat_short` on RTX 5090 (plain: 93.4, 2.14×) and **176.5 tok/s** on `code_short` on A100 PCIe (107.9 on `chat_short` vs 62.6 plain, 1.72×). Earlier **Qwen3.8-27B** (up to **565.5 tok/s** on RTX 5090, 6.03×; **15,496 tok/s** W4A4 prefill) and **Inkling-2-Mini** (**438.9 tok/s** with DSpark) tables, plus full `v0.4.1` hardware, drivers, and reproducible commands: [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041).</sub>

## Quick Start

### 1. Download and run (recommended)

Grab the latest release from [GitHub Releases](https://github.com/enwove/flyx/releases) — requires only an NVIDIA driver (≥ 580):

- **Windows:** Double-click the single-file `.exe` (`flyx-0.4.4-windows-x86_64-cuda13.exe` — embeds both backends and the native `flyx-ui` console directly with zero file extraction). It starts `flyx serve` and opens the native console automatically (picking another free port if `8080` is busy). Or extract the ZIP (`flyx-0.4.4-windows-x86_64-cuda13.zip`, which also ships `bin\flyx.exe`, `bin\flyx-ui.exe`, and the C/Python bindings) and run `.\bin\flyx.exe serve`.
- **Linux / WSL2:** Extract the tarball and run:

```sh
./bin/flyx serve
# Or load a Hugging Face GGUF directly into the standard HF cache:
./bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL
```

More to try — the DSpark drafter and vision projectors download with the model:

```sh
# Muse Glimmer 1.5 30B (2-bit UD-IQ2_M fits in 16 GB VRAM)
flyx serve unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ2_M
# Inkling-2-Mini, with DSpark attached automatically
flyx serve unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS
# Ask about an image
flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --image photo.png --chat -p "Describe the image."
```

In the `flyx-ui` console → pick or download a model in **Model** → launch **Claude Code / Codex** directly (or copy any agent command) from **Integration**.

| Client / Endpoint | Base URL |
|---|---|
| OpenAI SDKs (Chat Completions, Responses, Completions) | `http://127.0.0.1:8080/v1` |
| Anthropic SDKs & Claude Code (`ANTHROPIC_BASE_URL`) | `http://127.0.0.1:8080` |
| Native Console (`flyx-ui`) | Launched automatically by `flyx serve` (or `flyx ui --url http://127.0.0.1:8080`) |
| Telemetry JSON (`flyx monitor`) | `http://127.0.0.1:8080/v1/telemetry` |

<details>
<summary><b>Build from source</b> (CUDA 13, CMake 3.24+, Ninja, g++ 11+ / MSVC 2022)</summary>

```sh
cmake --preset dev && cmake --build --preset dev    # outputs in ~/flyx-build/bin

# Run or serve directly by Hugging Face name
~/flyx-build/bin/flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --chat -p "Write a haiku about GPUs."
~/flyx-build/bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --port 8080
```

> **WSL2 note:** Keep build trees and model files on the Linux filesystem (`~/models`, `~/flyx-build`); `/mnt/<drive>` degrades model load times severely.

</details>

<details>
<summary><b>Python usage &amp; curl example</b></summary>

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hello!"}]}'
```

```python
import flyx

eng = flyx.Engine("~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf", lib="~/flyx-build/bin/libflyx.so")
reply = eng.session().chat_full(
    [{"role": "user", "content": "Name the capital of France."}],
    enable_thinking=False,
    max_new_tokens=64,
)
print(reply["content"])
```

</details>

<details>
<summary><b>Run it in a container (optional)</b></summary>

```sh
docker build -f packaging/Dockerfile.server -t flyx:local .
docker run --gpus all --init -p 127.0.0.1:8080:8080 -v flyx-data:/data flyx:local    # prints API key & flyx-ui cmd
docker run --gpus all --init -p 8080:8080 -e FLYX_API_KEY=secret -v flyx-data:/data flyx:local

docker compose -f packaging/docker-compose.yml up -d --build           # the same, with volumes and a health probe
```

The image is the release build of this checkout — 218 MB for two GPU architectures (`86-real;89-real`, 12 minutes on a 16-job host), no CUDA toolkit in it. The binary needs no Docker: this is the path for a pinned deployment, a card per container. The container serves with a key — `FLYX_API_KEY`, or one `docker-entrypoint.sh` generates, keeps in the volume and prints as `Authorization: Bearer …` along with `FLYX_UI_API_KEY=… flyx-ui --url http://127.0.0.1:8080` — because a request that arrives through a published port is not localhost to the server, and a keyless one there refuses management and telemetry reads. [docs/building.md's Docker section](docs/building.md#5-docker).

</details>

## Supported Models & Hardware

| Dimension | Supported | Notes |
|---|---|---|
| Architectures | Qwen3.5 / Qwen3.8 (`qwen35`), Qwen4Exp (`qwen4exp`, `qwen4`, `qwen4moe`, `qwen4_moe`, `qwen4dense`, `qwen4_dense`, text and vision), Muse Glimmer 1.5 (`muse-glimmer`, 30B dense, text and vision, DFlash2 & 2-bit StrataFlux), Qwen3 (`qwen3`), Inkling-2-Mini (`inkling2_loop`, sparse MoE), gpt-oss-20b / 120b (`gpt-oss`, sparse MoE, GGUF), Gemma 4 31B / 12B, 26B-A4B (sparse MoE), E2B / E4B (`gemma4`, GGUF and `.flyx`; its assistant as its MTP drafter), Nemotron-H with experts (`nemotron_h_moe`, GGUF: Nemotron-3-Nano-30B-A3B, Cascade-3; Mamba-2, attention and sparse MoE), Mistral 5 (`nemochonk`, GGUF: NemoChonk-Nano-95B-A7B, NemoChonk-Flash-422B-A24B; latent MoE, text and vision, its MTP), Llama (MiniCPM5-1B) | Llama from `.flyx` only; Gemma 4 on CUDA: every size and its assistant ([details](docs/models.md#gemma-4-on-cuda)) |
| Speculative drafters | MTP, DFlash2, DFlash, DSpark, DSpine, EAGLE-4, prompt lookup | MTP and DSpark attach automatically; DFlash2, DFlash, DSpine and EAGLE-4 are companion files (`--drafter-file`, or **Draft with it** in `flyx-ui`) |
| Vision | Image input with an `mmproj` projector, fetched automatically from the model's Hub repo | Qwen3.5, Qwen3.8, Qwen4Exp, Muse Glimmer 1.5, Inkling-2-Mini and Mistral 5 |
| Documents | PDF, Word, PowerPoint, Excel and text files in the OpenAI and Anthropic APIs, read in process ([document input](docs/server.md#document-input)) | Scanned PDF pages go as images to a model with vision |
| Model formats | GGUF (`F32`, `F16`, `BF16`, `Q2_0`, `Q4_0–Q8_0`, `Q2_K–Q6_K`, `IQ1–IQ4`, `MXFP4`, GGML `NVFP4`, `F8_E4M3`); `.flyx` (BF16, NVFP4; format 2 with the target's own LoRA adapters, V-LoRA, run unmerged; a GGUF packed with its drafters and recommended settings by `flyx pack`, [models](docs/models.md#packing-a-gguf-with-its-drafters)) | Keep all split GGUF parts in the same folder. |
| GPUs | RTX 30 / 40 / 50 series, L4, L40S, A100, H100 (`sm_80`–`sm_120`; `sm_100` in Linux release) | Single GPU per process (`CUDA_VISIBLE_DEVICES`); driver ≥ 580 |
| Platforms | Windows (native MSVC), Linux, WSL2 | Windows single-file `.exe` (with built-in `flyx-ui`) / ZIP (`flyx.exe` + `flyx-ui.exe`) / wheel; Linux tarball (`flyx` + `flyx-ui`) / `manylinux` wheel |

## Documentation

For AI agents, start with [llms.txt](llms.txt).

- **Use & Integrate:** [docs/server.md](docs/server.md) · [docs/models.md](docs/models.md) · [docs/monitor.md](docs/monitor.md) · [docs/benchmarks.md](docs/benchmarks.md)
- **Build & Test:** [docs/building.md](docs/building.md) · [docs/testing.md](docs/testing.md)
- **Design & Contracts:** [docs/design/architecture.md](docs/design/architecture.md) · [docs/design/numerics.md](docs/design/numerics.md) · [docs/design/gguf.md](docs/design/gguf.md) · [docs/design/tree-verification.md](docs/design/tree-verification.md)
- **Contribute & Governance:** [AGENTS.md](AGENTS.md) · [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [docs/prior-art.md](docs/prior-art.md)

## Contact Us

- **Discord:** [Join the FLYX Discord](https://discord.gg/ZtUPXBxYhN)
- **WeChat:** [Scan the WeChat group QR code](https://enwove.ai/flyx/wechatqr)
- **Issues & Feedback:** [GitHub Issues](https://github.com/enwove/flyx/issues)

For collaborations and partnerships, please contact us at [contact@enwove.ai](mailto:contact@enwove.ai).

## License

Apache-2.0. Third-party attributions are listed in [NOTICE](NOTICE) and [docs/prior-art.md](docs/prior-art.md).
