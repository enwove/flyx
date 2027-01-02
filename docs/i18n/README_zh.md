<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../brand/flyx-readme-banner-dark.svg">
    <img alt="FLYX: fast, lightweight local inference." src="../brand/flyx-readme-banner.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2d6a4f" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-555" alt="Windows and Linux">
  <a href="https://discord.gg/ZtUPXBxYhN"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white" alt="加入 FLYX Discord"></a>
  <a href="https://enwove.ai/flyx/wechatqr"><img src="https://img.shields.io/badge/WeChat-Join%20Group-07C160?logo=wechat&logoColor=white" alt="微信交流群二维码"></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <b>中文</b> ·
  <a href="README_ja.md">日本語</a> ·
  <a href="README_ko.md">한국어</a> ·
  <a href="README_es.md">Español</a> ·
  <a href="README_fr.md">Français</a> ·
  <a href="README_de.md">Deutsch</a>
</p>

---

<p align="center">
  <a href="#快速开始">快速开始</a> ·
  <a href="#实测性能">实测性能</a> ·
  <a href="../models.md">模型支持</a> ·
  <a href="../server.md">CLI 与 API</a> ·
  <a href="../../llms.txt">llms.txt</a>
</p>

**FLYX** 是一款零依赖的本地大模型引擎，配备原生 CPU 渲染桌面控制台（`flyx-ui`，0 MiB 显存 / 约 14 MB 内存）：极速投机解码、原生长上下文、逐卡自动调优，免安装、免配置。直接加载受支持的 GGUF 模型，无需转换格式，通过 OpenAI 与 Anthropic 双协议 API 开箱接入原生控制台、脚本与主流 Coding Agent。

## 最新消息

- **`v0.4.4`** — 显存装不下模型时解码更快（所有层共用一个专家缓存，专家与内存中的专家直接对换；放不下的稠密层均匀分布在每轮中传输）、按回复耗时统一规划（`--workload auto|chat|agent|batch`）、Mistral 5 Nano 256K、Gemma 4 NVFP4 以及 RTX 50 系显卡上 GGUF K/I 量化模型的提示词处理提速、显存预算随其他程序的占用实时调整、修复 PDF 中损坏图片可能导致服务器退出的问题，以及六个模型的全新 [256K 基准测试](../benchmarks.md)。
- **`v0.4.3`** — 新增 Mistral 5（NemoChonk Nano 与 Flash：文本、MTP 与视觉）、以原生桌面控制台取代浏览器面板、`--auto` 按可用显存与实测数据自动选择 KV 格式与草稿器、显存装不下模型与草稿器时投机解码提速 1.8–2.5 倍、Gemma 4 提速、逐层 rank 与 4-bit LoRA、`logprobs` 与 `/v1/score`，以及更小的 Windows 单文件 `.exe`（82.7 MB）。
- **`v0.4.2`** — 新增 Nemotron-H MoE（`Nemotron-3-Nano-30B-A3B`、Cascade-3）、CUDA 上支持 Gemma 4 E2B/E4B、4-bit `--kv nvfp4` KV 缓存（Muse Glimmer 1.5 默认开启，标准与 QSA 注意力可选）、校准最佳优先 DFlash2 草稿树、共享前缀预热会话、8–16 GB 显卡运行 Muse Q4_K、Blackwell TMA / NVFP4 / 预填充 / 归一化算子大幅提速，以及更新的 RTX 5070 Ti / 5090 调优表。
- **`v0.4.1`** — 新增 Muse Glimmer 1.5 30B（视觉、DFlash2 与 2-bit StrataFlux）、CUDA 上支持 Gemma 4 助手草稿器及 Gemma 4 / gpt-oss / MoE 批处理解码、默认开启 FP8 KV、稠密与 MoE 卸载的 CPU Q4_K 面板混合加速、Qwen4 / Muse / Strata 算子大幅提速，以及 RTX 5070 Ti / 5090 / 4090 / H100 / A100 实测调优表。
- **`v0.4.0`** — Gemma 4、gpt-oss-20b/120b、Inkling-2 LoRA、统一分页卸载与规划器、Qwen4/Blackwell 算子大幅提速、控制台系统监控条，以及更新的 RTX 5060 / 5060 Ti / 5090 调优表。

<p align="center">
  <img src="../media/dashboard-zh-light.png" width="900" alt="FLYX 原生 CPUI 桌面控制台（flyx-ui）：实时吞吐曲线、长上下文会话、显存/内存占比与近期 Agent 请求记录">
  <br><sub>原生 CPUI 桌面控制台（<code>flyx-ui</code>，0 MiB 显存 / 约 14 MB 内存）：模型管理、对话、实时吞吐与显存/内存监控、Coding Agent 一键接入。</sub>
</p>

## 核心特性

- **最高 6× 生成加速** — 内置投机解码（MTP、DFlash2、DSpark 与提示查找）：在 RTX 5090 上，Qwen4-35B-A3B（`NVFP4 + DFlash2`）达 **712.1 tok/s**（H100 SXM 达 **625.6 tok/s**），Muse-Glimmer-1.5-30B（`UD-IQ2_M + DFlash2`）达 **405.6 tok/s**（16 GB RTX 5070 Ti 达 **228.4 tok/s**）（[实测性能](#实测性能)）。
- **消费级 PC 上最高 1M 原生上下文** — 16 GB 显存 + 32 GB 内存即可运行 Inkling-2-Mini 的 1M 上下文。
- **逐卡调优，告别反复试超参** — 内置 23 款主流 NVIDIA 显卡的实测 kernel 调优表，启动时根据可用显存与内存自动配置上下文长度、KV 精度与显存/内存配比，不再手动折腾卸载层数、batch 和缓存类型。
- **免安装、免依赖** — CUDA 与 C++ 运行库全部静态内置，只需 NVIDIA 驱动（≥ 580），不装 CUDA Toolkit、Python 或 Docker。Windows 提供便携单文件 `.exe`（静态内嵌后端与原生 `flyx-ui` 控制台，零磁盘解压）、自包含 ZIP 压缩包（含 `flyx.exe`、`flyx-ui.exe` 与 C/Python 绑定）；Linux 提供 tar.gz 压缩包（含 `flyx` + `flyx-ui`）。
- **原生 CPUI 桌面控制台 & 终端监控** — `flyx serve` 自动启动原生 `flyx-ui` 控制台（0 MiB 显存 / 约 14 MB 内存，支持中/英/日/韩/德/法/西 7 种语言），带实时状态引导与完整本地化 API 文档；可直接检索加载 Hugging Face 或本地模型、发起对话（文字与图片），并实时查看速度、显存/内存分布、会话上下文、请求详情与日志（[面板说明](../monitor.md)）。
- **一键接入多个 Coding Agent** — 同时兼容 OpenAI（Chat Completions / Responses）与 Anthropic Messages 协议，支持工具调用与多轮前缀缓存；在面板 **Integration** 页即可**一键选目录拉起 Claude Code 或 Codex CLI**（Windows），或复制命令接入 **DeepSeek Harness、OpenCode、Pi**。
- **精度可验证，绝不暗中掉点** — 全算子对标 `float64` 参考实现回归测试；默认 FP8 KV 在 27B 上相对 16-bit 的 KL 仅 **0.0009–0.0016**；投机解码与普通解码**逐 token 完全一致**（[精度与数值契约](../design/numerics.md)）。

## 实测性能

解码速度（tok/s，`v0.4.1`，贪心解码，FP8 KV），基于各卡实测调优表在五款 GPU 上验证。**普通解码**不使用草稿器；**DFlash2** 开启投机解码，括号内为同一提示集上相对普通解码的加速比。

**Qwen4-35B-A3B（`NVFP4`）+ DFlash2** — Linux GPU 使用 `code_short`（4 条提示）；16 GB RTX 5070 Ti（Windows 11）使用 `all3`（3 条混合提示 × 256 token）。

| GPU | 量化 | 普通解码 | 投机解码 · DFlash2 |
|---|---|---:|---:|
| **RTX 5090** (32 GB) | `NVFP4` | 279.6 *（chat）* | **712.1** *（code，`auto`；`w7` 为 720.2）* |
| **H100 SXM** (80 GB) | `NVFP4` | 216.5 *（code）* | **625.6** (2.89×) |
| **RTX 4090** (24 GB) | `NVFP4` | 178.2 *（chat）* | **530.3** *（code，`auto`）* |
| **A100 PCIe** (40 GB) | `NVFP4` | 132.3 *（code）* | **324.4** (2.45×) |
| **RTX 5070 Ti** (16 GB) | `NVFP4` | 146.4 *（all3）* | **255.3** (1.74×) |

**Muse-Glimmer-1.5-30B（`UD-IQ2_M`）+ DFlash2** — `chat_short`（4 条提示）、`code_short`（4 条提示）及长上下文（`Long4K` 约 3.2K 输入 token，或 32K 2-bit StrataFlux `--ctx 32768 --kv-method strata`）。

| GPU | 量化 | 普通解码 | DFlash2 · 对话 | DFlash2 · 代码 | DFlash2 · 长文 / 32K Strata |
|---|---|---:|---:|---:|---:|
| **RTX 5090** (32 GB) | `UD-IQ2_M` | 112.7 | — | **405.6** | **206.9** *（4K）* |
| **H100 SXM** (80 GB) | `UD-IQ2_M` | 103.9 | **182.3** (1.76×) | **293.3** (2.82×) | **151.9** *（32K Strata，1.60×）* |
| **RTX 4090** (24 GB) | `UD-IQ2_M` | 66.6 | — | **255.0** | **129.3** *（4K）* |
| **RTX 5070 Ti** (16 GB) | `UD-IQ2_M` | 59.2 | **112.9** (1.91×) | **228.4** (3.90×) | **117.6** *（32K Strata，2.06×）* |
| **A100 PCIe** (40 GB) | `UD-IQ2_M` | 62.4 | **107.0** (1.72×) | **172.7** (2.79×) | **92.8** *（32K Strata，1.56×）* |

<sub>**×** 为同一提示集上相对普通解码的加速比，按未取整速度计算；Muse 表中的**普通解码**一列展示 `chat_short`（`code_short` 与 32K Strata 的普通解码基线见 [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041)）。`—` 表示本次实测未覆盖该项。全部投机解码均与普通解码**逐 token 完全一致**（100% Gate 4 一致）。除 RTX 5070 Ti 为原生 Windows 11 外，其余均为 Linux。</sub>

<sub>**其他实测：** Muse `INT4-Q4_K` + DFlash2 在 RTX 5090 上 `chat_short` 达 **199.6 tok/s**（普通解码：93.4，2.14×），在 A100 PCIe 上 `code_short` 达 **176.5 tok/s**（`chat_short` 为 107.9 vs 普通解码 62.6，1.72×）。早前的 **Qwen3.8-27B**（RTX 5090 最高 **565.5 tok/s**，6.03×；W4A4 预填充 **15,496 tok/s**）与 **Inkling-2-Mini**（DSpark 达 **438.9 tok/s**）数据，以及完整的 `v0.4.1` 硬件、驱动与复现命令见 [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041)。</sub>

## 快速开始

### 1. 下载即用（推荐）

从 [GitHub Releases](https://github.com/enwove/flyx/releases) 下载对应平台包，只需 NVIDIA 驱动（≥ 580）：

- **Windows**：直接双击便携单文件 `.exe`（`flyx-0.4.4-windows-x86_64-cuda13.exe`，静态内置双后端与原生 `flyx-ui` 控制台，零磁盘解压）即可自动启动 `flyx serve` 并打开原生控制台（若 8080 端口被占会自动顺延空闲端口）。也可下载并解压 ZIP 包（`flyx-0.4.4-windows-x86_64-cuda13.zip`，另含 `bin\flyx.exe`、`bin\flyx-ui.exe` 与 C/Python 绑定）后运行 `.\bin\flyx.exe serve`。
- **Linux / WSL2**：解压发布包后运行：

```sh
./bin/flyx serve
# 或直接按 Hugging Face 仓库名启动（自动下载到标准 HF 缓存目录）：
./bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL
```

更多示例——DSpark 草稿器与视觉投影器会随模型一同下载：

```sh
# Muse Glimmer 1.5 30B（2-bit UD-IQ2_M 可装入 16 GB 显存）
flyx serve unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ2_M
# Inkling-2-Mini，自动挂载 DSpark
flyx serve unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS
# 让模型看一张图片
flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --image photo.png --chat -p "Describe the image."
```

在 `flyx-ui` 控制台的 **Model** 页下载或选择本地模型，随后到 **Integration** 页直接一键启动 **Claude Code / Codex**（或复制其他 Agent 的接入命令）。

| 客户端 / 接口 | 地址 |
|---|---|
| OpenAI SDK（Chat Completions、Responses、Completions） | `http://127.0.0.1:8080/v1` |
| Anthropic SDK 与 Claude Code（`ANTHROPIC_BASE_URL`） | `http://127.0.0.1:8080` |
| 原生控制台（`flyx-ui`） | 由 `flyx serve` 自动启动（或运行 `flyx ui --url http://127.0.0.1:8080`） |
| 实时遥测 JSON（`flyx monitor`） | `http://127.0.0.1:8080/v1/telemetry` |

<details>
<summary><b>从源码编译</b>（CUDA 13、CMake 3.24+、Ninja、g++ 11+ / MSVC 2022）</summary>

```sh
cmake --preset dev && cmake --build --preset dev    # 产物位于 ~/flyx-build/bin

# 直接按 Hugging Face 名称运行或启动服务
~/flyx-build/bin/flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --chat -p "用中文写一首关于 GPU 的俳句。"
~/flyx-build/bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --port 8080
```

> **WSL2 提示：** 请将构建目录与模型文件放在 Linux 文件系统下（如 `~/models`、`~/flyx-build`）；放在 `/mnt/<盘符>` 会严重拖慢模型加载速度。

</details>

<details>
<summary><b>Python SDK 与 curl 示例</b></summary>

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "你好！"}]}'
```

```python
import flyx

eng = flyx.Engine("~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf", lib="~/flyx-build/bin/libflyx.so")
reply = eng.session().chat_full(
    [{"role": "user", "content": "介绍一下 FLYX。"}],
    enable_thinking=False,
    max_new_tokens=64,
)
print(reply["content"])
```

</details>

## 支持的模型与硬件

| 维度 | 支持范围 | 说明 |
|---|---|---|
| 模型架构 | Qwen3.5 / Qwen3.8（`qwen35`）、Qwen4Exp（`qwen4exp`，`qwen4`，`qwen4moe`，`qwen4_moe`，`qwen4dense`，`qwen4_dense`，文本与视觉）、Muse Glimmer 1.5（`muse-glimmer`，30B 稠密，文本与视觉，DFlash2 与 2-bit StrataFlux）、Qwen3（`qwen3`）、Inkling-2-Mini（`inkling2_loop`，稀疏 MoE）、gpt-oss-20b / 120b（`gpt-oss`，稀疏 MoE，GGUF）、Gemma 4 31B / 12B、26B-A4B（稀疏 MoE）、E2B / E4B（`gemma4`，GGUF 与 `.flyx`；以其助手模型作为 MTP 草稿器）、Llama（MiniCPM5-1B） | Llama 仅支持 `.flyx`；Gemma 4 在 CUDA 上支持 12B、31B、26B-A4B 及其助手模型；E2B / E4B 暂时仅可用 CPU 参考后端（[详情](../models.md#gemma-4-on-cuda)） |
| 投机草稿器 | MTP、DFlash2、DFlash、DSpark、DSpine、EAGLE-4、提示查找 | MTP 与 DSpark 自动挂载；DFlash2、DFlash、DSpine 与 EAGLE-4 为配套文件（`--drafter-file`，或 `flyx-ui` 中的 **Draft with it**） |
| 视觉 | 配合 `mmproj` 投影器输入图像，投影器自动从模型所在的 Hub 仓库下载 | Qwen3.5 / Qwen3.8 / Qwen4Exp / Muse Glimmer 1.5 / Inkling-2-Mini |
| 模型格式 | GGUF（`F32`、`F16`、`BF16`、`Q4_0–Q8_0`、`Q2_K–Q6_K`、`IQ1–IQ4`、`MXFP4`, `Q2_0`, GGML NVFP4）；`.flyx`（BF16、NVFP4；格式 2 可带目标模型自带的 LoRA 适配器（V-LoRA，不合并运行）） | 分片 GGUF 的所有文件须放在同一目录。 |
| 显卡 | RTX 30 / 40 / 50 系、L4、L40S、A100、H100（`sm_80`–`sm_120`；Linux 发布包另含 `sm_100`） | 单进程单卡（`CUDA_VISIBLE_DEVICES`）；驱动 ≥ 580 |
| 平台与形态 | Windows（原生 MSVC）、Linux、WSL2 | Windows 提供单文件 `.exe`（内置 `flyx-ui`）/ ZIP（`flyx.exe` + `flyx-ui.exe`）/ wheel；Linux 提供 tar.gz（`flyx` + `flyx-ui`）/ `manylinux` wheel |

## 文档导航

AI Agent 请直接从 [llms.txt](../../llms.txt) 索引进入。

- **使用与集成：** [docs/server.md](../server.md) · [docs/models.md](../models.md) · [docs/monitor.md](../monitor.md) · [docs/benchmarks.md](../benchmarks.md)
- **编译与测试：** [docs/building.md](../building.md) · [docs/testing.md](../testing.md)
- **架构与数值契约：** [docs/design/architecture.md](../design/architecture.md) · [docs/design/numerics.md](../design/numerics.md) · [docs/design/gguf.md](../design/gguf.md) · [docs/design/tree-verification.md](../design/tree-verification.md)
- **贡献与规范：** [AGENTS.md](../../AGENTS.md) · [CONTRIBUTING.md](../../CONTRIBUTING.md) · [SECURITY.md](../../SECURITY.md) · [docs/prior-art.md](../prior-art.md)

## 联系我们

- **Discord 社区：** [加入 FLYX Discord](https://discord.gg/ZtUPXBxYhN)
- **微信交流群：** [点击查看最新入群二维码](https://enwove.ai/flyx/wechatqr)
- **问题反馈与建议：** [GitHub Issues](https://github.com/enwove/flyx/issues)

商务合作与技术交流请联系：[contact@enwove.ai](mailto:contact@enwove.ai)。

## 开源协议

Apache-2.0。第三方组件与算法致谢详见 [NOTICE](../../NOTICE) 与 [docs/prior-art.md](../prior-art.md)。
