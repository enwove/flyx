<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../brand/flyx-readme-banner-dark.svg">
    <img alt="FLYX: fast, lightweight local inference." src="../brand/flyx-readme-banner.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2d6a4f" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-555" alt="Windows and Linux">
  <a href="https://discord.gg/ZtUPXBxYhN"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white" alt="FLYX Discord に参加"></a>
  <a href="https://enwove.ai/flyx/wechatqr"><img src="https://img.shields.io/badge/WeChat-Join%20Group-07C160?logo=wechat&logoColor=white" alt="WeChat グループ QR"></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README_zh.md">中文</a> ·
  <b>日本語</b> ·
  <a href="README_ko.md">한국어</a> ·
  <a href="README_es.md">Español</a> ·
  <a href="README_fr.md">Français</a> ·
  <a href="README_de.md">Deutsch</a>
</p>

---

<p align="center">
  <a href="#クイックスタート">クイックスタート</a> ·
  <a href="#パフォーマンス">パフォーマンス</a> ·
  <a href="../models.md">対応モデル</a> ·
  <a href="../server.md">CLI と API</a> ·
  <a href="../../llms.txt">llms.txt</a>
</p>

**FLYX** は依存関係ゼロのローカル LLM 推論エンジンで、CPU レンダリングのネイティブデスクトップコンソール（`flyx-ui`、0 MiB VRAM / 約 14 MB RAM）を備えています。高速な投機デコード、ネイティブな長文コンテキスト、GPU ごとの自動チューニングを提供し、面倒なセットアップは一切不要です。対応する GGUF モデルをそのまま読み込み、OpenAI / Anthropic 互換 API を通じてネイティブコンソール、スクリプト、コーディングエージェントへ即座に提供できます。

## ニュース

- **`v0.4.4`** — モデルが GPU に収まらない場合のデコードを高速化（全層で共有する 1 つのエキスパートキャッシュと RAM との入れ替え、収まらない密な層の転送をラウンド内で均等に分散）、応答時間に基づく計画（`--workload auto|chat|agent|batch`）、Mistral 5 Nano の 256K、Gemma 4 NVFP4、RTX 50 シリーズでの GGUF の K・I 量子化のプロンプト処理の高速化、他のプログラムの使用量に追従する GPU メモリ予算、PDF 内の壊れた画像でサーバーが終了しうる問題の修正、6 モデルの新しい [256K ベンチマーク](../benchmarks.md)。
- **`v0.4.3`** — Mistral 5（NemoChonk Nano・Flash：テキスト、MTP、ビジョン）、ブラウザー版に代わるネイティブデスクトップコンソール、空きメモリと実測値から K/V 形式とドラフターを選ぶ `--auto`、モデルとドラフターが GPU に収まらない場合の投機デコードが 1.8–2.5 倍高速化、Gemma 4 の高速化、線形層ごとの rank と 4-bit の LoRA、`logprobs` と `/v1/score`、より小さな Windows `.exe`（82.7 MB）。
- **`v0.4.2`** — Nemotron-H MoE（`Nemotron-3-Nano-30B-A3B`・Cascade-3）、CUDA 上での Gemma 4 E2B/E4B、4-bit `--kv nvfp4` K/V キャッシュ（Muse Glimmer 1.5 で既定、標準および QSA アテンションで任意有効化）、キャリブレーション済み最良優先 DFlash2 ドラフトツリー、共有プリアンブルセッション、8–16 GB GPU での Muse Q4_K 実行、Blackwell TMA / NVFP4 / フラッシュプリフィル / 正規化カーネルの大幅高速化、RTX 5070 Ti / 5090 チューニング表を更新。
- **`v0.4.1`** — Muse Glimmer 1.5 30B（ビジョン・DFlash2・2-bit StrataFlux）、CUDA 上での Gemma 4 アシスタント＆Gemma 4 / gpt-oss / MoE バッチデコード、デフォルト FP8 K/V、密モデル＆MoE オフロード向け CPU Q4_K パネルハイブリッド、Qwen4 / Muse / Strata カーネル大幅高速化、RTX 5070 Ti / 5090 / 4090 / H100 / A100 向け検証済みチューニング表を追加。
- **`v0.4.0`** — Gemma 4、gpt-oss-20b/120b、Inkling-2 LoRA、統合ページドオフロード＆プランナー、Qwen4/Blackwell カーネル大幅高速化、システム監視バー、RTX 5060 / 5060 Ti / 5090 チューニング表を更新。

<p align="center">
  <img src="../media/dashboard-light.png" width="900" alt="FLYX ネイティブ CPUI デスクトップコンソール（flyx-ui）：リアルタイムスループット、長文コンテキストセッション、VRAM / RAM 使用量、最近のエージェントリクエストを表示">
  <br><sub>ネイティブ CPUI デスクトップコンソール（<code>flyx-ui</code>、0 MiB VRAM / 約 14 MB RAM）：モデル管理、チャット、リアルタイムスループット・メモリ内訳、ワンクリックのエージェント連携。</sub>
</p>

## 主な特長

- **生成を最大 6× 高速化** — 投機デコード（MTP・DFlash2・DSpark・プロンプト検索）を内蔵。RTX 5090 で Qwen4-35B-A3B（`NVFP4 + DFlash2`）は **712.1 tok/s**（H100 SXM で **625.6 tok/s**）、Muse-Glimmer-1.5-30B（`UD-IQ2_M + DFlash2`）は **405.6 tok/s**（16 GB RTX 5070 Ti で **228.4 tok/s**）に達します（[パフォーマンス](#パフォーマンス)）。
- **コンシューマー PC で最大 1M のネイティブコンテキスト** — 16 GB VRAM + 32 GB RAM で Inkling-2-Mini を 1M コンテキストで実行できます。
- **GPU 別チューニング済み・手動フラグ不要** — 23 種類の NVIDIA GPU 向け実測カーネルチューニング表を内蔵し、利用可能なメモリに応じてコンテキスト長・K/V 精度・GPU/RAM 配置を自動決定します。オフロード層数やバッチサイズ、キャッシュ形式を試行錯誤する必要はありません。
- **インストール不要・依存関係ゼロ** — CUDA および C++ ランタイムを静的リンク済み。必要なのは NVIDIA ドライバ（≥ 580）のみで、CUDA Toolkit・Python・Docker は不要です。両バックエンドとネイティブ `flyx-ui` コンソールをファイル展開ゼロで静的内蔵した単一 Windows `.exe`、Windows ZIP（`flyx.exe` + `flyx-ui.exe` + C/Python SDK）、および Linux 向け tar.gz アーカイブ（`flyx` + `flyx-ui`）を提供しています。
- **ネイティブ CPUI デスクトップコンソール＆ターミナルモニター** — `flyx serve` 起動時にネイティブ `flyx-ui`（0 MiB VRAM / 約 14 MB RAM、7 言語対応）が自動で開き、次の操作ガイドとともに Hugging Face / ローカルモデルの検索・ダウンロード、チャット（テキストと画像）、多言語 API ドキュメント閲覧、リアルタイムのスループット・VRAM/RAM 内訳・セッション・リクエスト・ログ監視が行えます（[モニターガイド](../monitor.md)）。
- **コーディングエージェントへワンクリック連携** — ツール呼び出しとマルチターン接頭辞キャッシュを備えた OpenAI（Chat Completions / Responses）および Anthropic Messages API に対応。**連携（Integration）**画面からプロジェクトフォルダを選んで **Claude Code** や **Codex CLI** を直接起動できるほか（Windows）、**DeepSeek Harness / OpenCode / Pi** 向けの即実行コマンドもコピーできます。
- **検証済みの数値精度** — すべての GPU カーネルを `float64` リファレンス実装と照合テスト済み。デフォルトの FP8 K/V は 27B モデルで 16-bit 比 **KL 0.0009–0.0016** に収まり、投機デコードの出力は通常デコードと**トークン単位で完全一致**します（[数値仕様](../design/numerics.md)）。

## パフォーマンス

5 種の GPU で各 GPU 別チューニング表を用いて検証したデコード速度（トークン/秒、`v0.4.1`、greedy、FP8 K/V）。**通常**はドラフターなしのデコード、**DFlash2** は投機デコード有効時の結果で、括弧内は同一プロンプト集合での通常デコードに対する高速化率です。

**Qwen4-35B-A3B（`NVFP4`）+ DFlash2** — Linux GPU は `code_short`（4 件）、16 GB RTX 5070 Ti（Windows 11）は `all3`（混合プロンプト 3 件 × 256 トークン）。

| GPU | 量子化 | 通常 | 投機 · DFlash2 |
|---|---|---:|---:|
| **RTX 5090** (32 GB) | `NVFP4` | 279.6 *（chat）* | **712.1** *（code、`auto`；`w7` で 720.2）* |
| **H100 SXM** (80 GB) | `NVFP4` | 216.5 *（code）* | **625.6** (2.89×) |
| **RTX 4090** (24 GB) | `NVFP4` | 178.2 *（chat）* | **530.3** *（code、`auto`）* |
| **A100 PCIe** (40 GB) | `NVFP4` | 132.3 *（code）* | **324.4** (2.45×) |
| **RTX 5070 Ti** (16 GB) | `NVFP4` | 146.4 *（all3）* | **255.3** (1.74×) |

**Muse-Glimmer-1.5-30B（`UD-IQ2_M`）+ DFlash2** — `chat_short`（4 件）、`code_short`（4 件）、長文コンテキスト（`Long4K` 約 3.2K 入力トークン、または 32K 2-bit StrataFlux `--ctx 32768 --kv-method strata`）。

| GPU | 量子化 | 通常 | DFlash2 · チャット | DFlash2 · コード | DFlash2 · 長文 / 32K Strata |
|---|---|---:|---:|---:|---:|
| **RTX 5090** (32 GB) | `UD-IQ2_M` | 112.7 | — | **405.6** | **206.9** *（4K）* |
| **H100 SXM** (80 GB) | `UD-IQ2_M` | 103.9 | **182.3** (1.76×) | **293.3** (2.82×) | **151.9** *（32K Strata、1.60×）* |
| **RTX 4090** (24 GB) | `UD-IQ2_M` | 66.6 | — | **255.0** | **129.3** *（4K）* |
| **RTX 5070 Ti** (16 GB) | `UD-IQ2_M` | 59.2 | **112.9** (1.91×) | **228.4** (3.90×) | **117.6** *（32K Strata、2.06×）* |
| **A100 PCIe** (40 GB) | `UD-IQ2_M` | 62.4 | **107.0** (1.72×) | **172.7** (2.79×) | **92.8** *（32K Strata、1.56×）* |

<sub>**×** は同一プロンプト集合での通常デコードに対する高速化率（丸め前の速度から算出）。Muse 表の**通常**列は `chat_short` の値です（`code_short` および 32K Strata の通常デコード基準値は [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041) を参照）。`—` は今回の計測で未測定の項目を示します。すべての投機デコード実行で通常デコードと**トークン単位で完全一致**（Gate 4 100% 一致）を確認しました。RTX 5070 Ti のみネイティブ Windows 11、ほかは Linux です。</sub>

<sub>**そのほかの測定：** Muse `INT4-Q4_K` + DFlash2 は RTX 5090 の `chat_short` で **199.6 tok/s**（通常：93.4、2.14×）、A100 PCIe の `code_short` で **176.5 tok/s**（`chat_short` は 107.9、通常 62.6、1.72×）。従来の **Qwen3.8-27B**（RTX 5090 で最大 **565.5 tok/s**・6.03×、W4A4 プリフィル **15,496 tok/s**）や **Inkling-2-Mini**（DSpark で **438.9 tok/s**）の測定表、ならびに `v0.4.1` のハードウェア・ドライバ・再現コマンドの詳細は [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041) を参照してください。</sub>

## クイックスタート

### 1. ダウンロードして実行（推奨）

[GitHub Releases](https://github.com/enwove/flyx/releases) から最新版をダウンロードしてください。必要なのは NVIDIA ドライバ（≥ 580）のみです：

- **Windows：** 単一ファイルの `.exe`（`flyx-0.4.4-windows-x86_64-cuda13.exe` — 両バックエンドとネイティブ `flyx-ui` コンソールをファイル展開ゼロで直接内蔵）をダブルクリックするだけで、`flyx serve` が起動しネイティブコンソールが自動で開きます（`8080` が使用中の場合は別の空きポートを自動選択）。あるいは ZIP（`flyx-0.4.4-windows-x86_64-cuda13.zip`、`bin\flyx.exe`・`bin\flyx-ui.exe`・C/Python バインディングを同梱）を展開して `.\bin\flyx.exe serve` を実行してください。
- **Linux / WSL2：** アーカイブを展開して実行：

```sh
./bin/flyx serve
# または Hugging Face の GGUF を指定して標準 HF キャッシュへ直接読み込み：
./bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL
```

そのほかの実行例——DSpark ドラフターとビジョンプロジェクターはモデルと一緒にダウンロードされます：

```sh
# Muse Glimmer 1.5 30B（2-bit UD-IQ2_M は 16 GB VRAM に収まります）
flyx serve unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ2_M
# Inkling-2-Mini（DSpark を自動で接続）
flyx serve unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS
# 画像について質問する
flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --image photo.png --chat -p "Describe the image."
```

`flyx-ui` コンソールで **モデル（Model）**画面からモデルを選択またはダウンロードした後、**連携（Integration）**画面から **Claude Code / Codex** を直接起動（または各エージェント用コマンドをコピー）できます。

| クライアント / エンドポイント | ベース URL |
|---|---|
| OpenAI SDK（Chat Completions, Responses, Completions） | `http://127.0.0.1:8080/v1` |
| Anthropic SDK・Claude Code（`ANTHROPIC_BASE_URL`） | `http://127.0.0.1:8080` |
| ネイティブコンソール（`flyx-ui`） | `flyx serve` により自動起動（または `flyx ui --url http://127.0.0.1:8080`） |
| テレメトリ JSON（`flyx monitor`） | `http://127.0.0.1:8080/v1/telemetry` |

<details>
<summary><b>ソースからビルド</b>（CUDA 13, CMake 3.24+, Ninja, g++ 11+ / MSVC 2022）</summary>

```sh
cmake --preset dev && cmake --build --preset dev    # 出力先: ~/flyx-build/bin

# Hugging Face 名を指定して直接実行またはサーバー起動
~/flyx-build/bin/flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --chat -p "GPUについての俳句を詠んでください。"
~/flyx-build/bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --port 8080
```

> **WSL2 での注意：** ビルドディレクトリとモデルファイルは Linux ファイルシステム（`~/models`, `~/flyx-build`）に配置してください。`/mnt/<drive>` 上ではモデル読み込み速度が大幅に低下します。

</details>

<details>
<summary><b>Python SDK と curl の使用例</b></summary>

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "こんにちは！"}]}'
```

```python
import flyx

eng = flyx.Engine("~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf", lib="~/flyx-build/bin/libflyx.so")
reply = eng.session().chat_full(
    [{"role": "user", "content": "フランスの首都を教えてください。"}],
    enable_thinking=False,
    max_new_tokens=64,
)
print(reply["content"])
```

</details>

## 対応モデル・ハードウェア

| 項目 | 対応範囲 | 備考 |
|---|---|---|
| アーキテクチャ | Qwen3.5 / Qwen3.8（`qwen35`）、Qwen4Exp（`qwen4exp`、`qwen4`、`qwen4moe`、`qwen4_moe`、`qwen4dense`、`qwen4_dense`、テキストとビジョン）、Muse Glimmer 1.5（`muse-glimmer`、30B 密モデル、テキストとビジョン、DFlash2＆2-bit StrataFlux）、Qwen3（`qwen3`）、Inkling-2-Mini（`inkling2_loop`、疎な MoE）、gpt-oss-20b / 120b（`gpt-oss`、疎な MoE、GGUF）、Gemma 4 31B / 12B、26B-A4B（疎な MoE）、E2B / E4B（`gemma4`、GGUF と `.flyx`；専用アシスタントを MTP ドラフターとして使用）、Llama（MiniCPM5-1B） | Llama は `.flyx` のみ。Gemma 4 は CUDA で 12B・31B・26B-A4B およびそれらのアシスタントに対応。E2B / E4B は現在 CPU リファレンスのみ（[詳細](../models.md#gemma-4-on-cuda)） |
| 投機ドラフター | MTP、DFlash2、DFlash、DSpark、DSpine、EAGLE-4、プロンプト検索 | MTP と DSpark は自動で接続。DFlash2、DFlash、DSpine、EAGLE-4 は付属ファイル（`--drafter-file`、または `flyx-ui` の **Draft with it**） |
| ビジョン | `mmproj` プロジェクターによる画像入力（モデルの Hub リポジトリから自動取得） | Qwen3.5 / Qwen3.8 / Qwen4Exp / Muse Glimmer 1.5 / Inkling-2-Mini |
| モデル形式 | GGUF（`F32`, `F16`, `BF16`, `Q4_0–Q8_0`, `Q2_K–Q6_K`, `IQ1–IQ4`, `MXFP4`, `Q2_0`, GGML NVFP4）；`.flyx`（BF16, NVFP4；フォーマット 2 では対象モデル付属の LoRA アダプター V-LoRA を未マージのまま実行可能） | 分割 GGUF の全ファイルは同じフォルダーに置きます。 |
| GPU | RTX 30 / 40 / 50 シリーズ、L4、L40S、A100、H100（`sm_80`–`sm_120`、Linux リリースは `sm_100` も収録） | 1 プロセス 1 GPU（`CUDA_VISIBLE_DEVICES`）、ドライバ ≥ 580 |
| プラットフォーム | Windows（ネイティブ MSVC）、Linux、WSL2 | Windows は単一 `.exe`（`flyx-ui` 内蔵）/ ZIP（`flyx.exe` + `flyx-ui.exe`）/ wheel、Linux は tar.gz（`flyx` + `flyx-ui`）/ `manylinux` wheel |

## ドキュメント

AI エージェントは [llms.txt](../../llms.txt) から開始してください。

- **利用・連携：** [docs/server.md](../server.md) · [docs/models.md](../models.md) · [docs/monitor.md](../monitor.md) · [docs/benchmarks.md](../benchmarks.md)
- **ビルド・テスト：** [docs/building.md](../building.md) · [docs/testing.md](../testing.md)
- **設計・数値仕様：** [docs/design/architecture.md](../design/architecture.md) · [docs/design/numerics.md](../design/numerics.md) · [docs/design/gguf.md](../design/gguf.md) · [docs/design/tree-verification.md](../design/tree-verification.md)
- **コントリビュート・ガバナンス：** [AGENTS.md](../../AGENTS.md) · [CONTRIBUTING.md](../../CONTRIBUTING.md) · [SECURITY.md](../../SECURITY.md) · [docs/prior-art.md](../prior-art.md)

## お問い合わせ

- **Discord：** [FLYX Discord に参加](https://discord.gg/ZtUPXBxYhN)
- **WeChat：** [WeChat グループの QR コードを表示](https://enwove.ai/flyx/wechatqr)
- **不具合報告・ご要望：** [GitHub Issues](https://github.com/enwove/flyx/issues)

協業やパートナーシップに関するお問い合わせは [contact@enwove.ai](mailto:contact@enwove.ai) までご連絡ください。

## ライセンス

Apache-2.0。サードパーティ帰属表示は [NOTICE](../../NOTICE) および [docs/prior-art.md](../prior-art.md) に記載しています。
