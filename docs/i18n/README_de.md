<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../brand/flyx-readme-banner-dark.svg">
    <img alt="FLYX: fast, lightweight local inference." src="../brand/flyx-readme-banner.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2d6a4f" alt="Apache-2.0-Lizenz"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-555" alt="Windows und Linux">
  <a href="https://discord.gg/ZtUPXBxYhN"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white" alt="FLYX-Discord beitreten"></a>
  <a href="https://enwove.ai/flyx/wechatqr"><img src="https://img.shields.io/badge/WeChat-Join%20Group-07C160?logo=wechat&logoColor=white" alt="WeChat-Gruppen-QR-Code"></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README_zh.md">中文</a> ·
  <a href="README_ja.md">日本語</a> ·
  <a href="README_ko.md">한국어</a> ·
  <a href="README_es.md">Español</a> ·
  <a href="README_fr.md">Français</a> ·
  <b>Deutsch</b>
</p>

---

<p align="center">
  <a href="#schnellstart">Schnellstart</a> ·
  <a href="#leistung">Leistung</a> ·
  <a href="../models.md">Modelle</a> ·
  <a href="../server.md">CLI &amp; API</a> ·
  <a href="../../llms.txt">llms.txt</a>
</p>

**FLYX** ist eine lokale LLM-Inferenz-Engine ohne Abhängigkeiten mit nativer CPU-gerenderter Desktop-Konsole (`flyx-ui`, 0 MiB VRAM / ~14 MB RAM) — schnelles spekulatives Dekodieren, nativer Langkontext, pro GPU abgestimmt, ganz ohne Einrichtung. Führen Sie unterstützte GGUF-Modelle direkt aus und stellen Sie sie der nativen Konsole, Skripten und Coding-Agenten über OpenAI- und Anthropic-kompatible APIs bereit.

## Aktuell

- **`v0.4.4`** — Schnelleres Dekodieren, wenn ein Modell nicht auf die Karte passt (ein Experten-Cache für alle Schichten, dessen Experten mit dem RAM die Plätze tauschen; gleichmäßig über die Runde verteilte Übertragung dichter Schichten), Planung nach der Dauer der Antwort (`--workload auto|chat|agent|batch`), schnellere Prompts für Mistral 5 Nano bei 256K, Gemma 4 NVFP4 und, auf RTX-50-Karten, K- und I-Quants im GGUF-Format, ein GPU-Speicherbudget, das anderen Programmen folgt, eine Korrektur für beschädigte Bilder in PDFs, die den Server beenden konnten, und neue [256K-Benchmarks](../benchmarks.md) für sechs Modelle.
- **`v0.4.3`** — Mistral 5 (NemoChonk Nano und Flash: Text, MTP und Bilder), eine native Desktop-Konsole anstelle des Browser-Dashboards, `--auto`, das K/V-Format und Drafter danach wählt, was passt und was gemessen wurde, 1,8–2,5× schnelleres spekulatives Dekodieren, wenn Modell und Drafter nicht auf die Karte passen, schnelleres Gemma 4, LoRA mit Rang je Linearschicht und in 4 Bit, `logprobs` und `/v1/score` sowie eine kleinere Windows-`.exe` (82.7 MB).
- **`v0.4.2`** — Nemotron-H MoE (`Nemotron-3-Nano-30B-A3B`, Cascade-3), Gemma 4 E2B/E4B auf CUDA, 4-Bit-`--kv nvfp4`-K/V-Cache (standardmäßig für Muse Glimmer 1.5, opt-in für Standard- & QSA-Attention), kalibrierte Best-First-DFlash2-Entwurfsbäume, Shared-Preamble-Sitzungen, Muse Q4_K auf 8–16-GB-GPUs, deutliche Blackwell-TMA- / NVFP4- / Flash-Prefill- / Norm-Beschleunigungen und aktualisierte RTX 5070 Ti / 5090 Tuning-Tabellen.
- **`v0.4.1`** — Muse Glimmer 1.5 30B (Vision, DFlash2 & 2-Bit-StrataFlux), Gemma-4-Assistent & gebatchtes Gemma-4- / gpt-oss- / MoE-Dekodieren auf CUDA, standardmäßiges FP8-K/V, CPU-Q4_K-Panel-Hybrid für Dense- & MoE-Offload, deutliche Qwen4- / Muse- / Strata-Kernel-Beschleunigungen und verifizierte Tuning-Tabellen für RTX 5070 Ti / 5090 / 4090 / H100 / A100.
- **`v0.4.0`** — Gemma 4, gpt-oss-20b/120b, Inkling-2 LoRA, vereinheitlichtes Paged-Offload & Planer, deutliche Qwen4/Blackwell-Kernel-Beschleunigungen, System-Telemetriezeile und aktualisierte Tuning-Tabellen für RTX 5060 / 5060 Ti / 5090.

<p align="center">
  <img src="../media/dashboard-light.png" width="900" alt="Native FLYX-CPUI-Desktop-Konsole (flyx-ui) mit Live-Durchsatz, Langkontext-Sitzungen, VRAM- und RAM-Auslastung sowie aktuellen Agenten-Anfragen">
  <br><sub>Native CPUI-Desktop-Konsole (<code>flyx-ui</code>, 0 MiB VRAM / ~14 MB RAM): Modellverwaltung, Chat, Live-Durchsatz, Speicheraufteilung und Agenten-Einrichtung per Klick.</sub>
</p>

## Kernfunktionen

- **Bis zu 6× schnellere Generierung** — Integriertes spekulatives Dekodieren (MTP, DFlash2, DSpark und Prompt-Lookup): auf einer RTX 5090 **712.1 tok/s** mit Qwen4-35B-A3B (`NVFP4 + DFlash2`; **625.6 tok/s** auf H100 SXM) und **405.6 tok/s** mit Muse-Glimmer-1.5-30B (`UD-IQ2_M + DFlash2`; **228.4 tok/s** auf einer 16-GB-RTX 5070 Ti) ([Leistung](#leistung)).
- **Bis zu 1M nativer Kontext auf einem Consumer-PC** — Führt Inkling-2-Mini mit 1M Kontext auf 16 GB VRAM + 32 GB RAM aus.
- **Pro GPU abgestimmt, keine manuellen Flags** — Liefert gemessene Kernel-Tuning-Tabellen für 23 NVIDIA-GPUs mit und bestimmt Kontextlänge, K/V-Präzision und GPU/RAM-Aufteilung automatisch anhand des verfügbaren Speichers. Kein Rätselraten bei Offload-Schichten, Batch-Größen oder Cache-Typen.
- **Keine Installation, keine Abhängigkeiten** — CUDA- und C++-Laufzeiten sind statisch eingebunden; nur der NVIDIA-Treiber (≥ 580) wird benötigt. Kein CUDA Toolkit, Python oder Docker. Ausgeliefert als portable Einzeldatei-`.exe` für Windows (Backends + native `flyx-ui`-Konsole statisch eingebettet, ohne Entpacken auf die Festplatte), als Windows-ZIP (`flyx.exe` + `flyx-ui.exe` + C/Python-SDK) oder als Linux-Tarball (`flyx` + `flyx-ui`).
- **Native CPUI-Desktop-Konsole & Terminal-Monitor** — `flyx serve` startet automatisch `flyx-ui` (0 MiB VRAM / ~14 MB RAM, 7 Sprachen) mit geführten Hinweisen zum Suchen/Herunterladen von Hugging-Face- oder lokalen Modellen, Chatten (Text & Bilder), lokalisierten API-Dokumenten sowie Live-Überwachung von Durchsatz, VRAM/RAM-Aufteilung, Sitzungen, Anfragen und Protokollen ([Monitor-Leitfaden](../monitor.md)).
- **Ein-Klick-Integration für Coding-Agenten** — Spricht OpenAI (Chat Completions, Responses) und Anthropic Messages inklusive Tool-Calls und Multi-Turn-Präfix-Wiederverwendung. Starten Sie **Claude Code** oder **Codex CLI** unter **Integration** direkt in Ihrem Projektordner (Windows) oder kopieren Sie sofort ausführbare Befehle für **DeepSeek Harness, OpenCode und Pi**.
- **Verifizierte Genauigkeit** — Jeder GPU-Kernel wird gegen eine `float64`-Referenz geprüft; standardmäßiges FP8-K/V bleibt auf 27B innerhalb von **KL 0.0009–0.0016** zu 16-Bit; spekulatives Dekodieren liefert **Token-für-Token identische** Ausgaben wie die normale Dekodierung ([Numerik](../design/numerics.md)).

## Leistung

Dekodiergeschwindigkeit in Token/s (`v0.4.1`, greedy, FP8-K/V), verifiziert auf fünf GPUs mit GPU-spezifischen Tuning-Tabellen. **Normal** dekodiert ohne Drafter; **DFlash2** aktiviert spekulatives Dekodieren, mit der Beschleunigung auf demselben Prompt-Set in Klammern.

**Qwen4-35B-A3B (`NVFP4`) + DFlash2** — `code_short` (4 Prompts) auf Linux-GPUs; `all3` (3 gemischte Prompts × 256 Tokens) auf der 16-GB-RTX 5070 Ti (Windows 11).

| GPU | Quantisierung | Normal | Spekulativ · DFlash2 |
|---|---|---:|---:|
| **RTX 5090** (32 GB) | `NVFP4` | 279.6 *(chat)* | **712.1** *(code, `auto`; 720.2 `w7`)* |
| **H100 SXM** (80 GB) | `NVFP4` | 216.5 *(code)* | **625.6** (2.89×) |
| **RTX 4090** (24 GB) | `NVFP4` | 178.2 *(chat)* | **530.3** *(code, `auto`)* |
| **A100 PCIe** (40 GB) | `NVFP4` | 132.3 *(code)* | **324.4** (2.45×) |
| **RTX 5070 Ti** (16 GB) | `NVFP4` | 146.4 *(all3)* | **255.3** (1.74×) |

**Muse-Glimmer-1.5-30B (`UD-IQ2_M`) + DFlash2** — `chat_short` (4 Prompts), `code_short` (4 Prompts) und Langkontext (`Long4K` ~3.2K Eingabe-Tokens oder 32K 2-Bit-StrataFlux `--ctx 32768 --kv-method strata`).

| GPU | Quantisierung | Normal | DFlash2 · Chat | DFlash2 · Code | DFlash2 · Lang / 32K Strata |
|---|---|---:|---:|---:|---:|
| **RTX 5090** (32 GB) | `UD-IQ2_M` | 112.7 | — | **405.6** | **206.9** *(4K)* |
| **H100 SXM** (80 GB) | `UD-IQ2_M` | 103.9 | **182.3** (1.76×) | **293.3** (2.82×) | **151.9** *(32K Strata, 1.60×)* |
| **RTX 4090** (24 GB) | `UD-IQ2_M` | 66.6 | — | **255.0** | **129.3** *(4K)* |
| **RTX 5070 Ti** (16 GB) | `UD-IQ2_M` | 59.2 | **112.9** (1.91×) | **228.4** (3.90×) | **117.6** *(32K Strata, 2.06×)* |
| **A100 PCIe** (40 GB) | `UD-IQ2_M` | 62.4 | **107.0** (1.72×) | **172.7** (2.79×) | **92.8** *(32K Strata, 1.56×)* |

<sub>**×** ist die Beschleunigung gegenüber normaler Dekodierung auf demselben Prompt-Set, berechnet aus ungerundeten Raten; in der Muse-Tabelle zeigt **Normal** `chat_short` (die normalen Baselines für `code_short` und 32K Strata stehen in [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041)). `—` kennzeichnet in diesem Durchlauf nicht gemessene Zellen. Jeder spekulative Lauf stimmte **Token für Token** mit der normalen Dekodierung überein (100 % Gate-4-Parität). Linux, außer der RTX 5070 Ti unter nativem Windows 11.</sub>

<sub>**Außerdem gemessen:** Muse `INT4-Q4_K` + DFlash2 erreicht **199.6 tok/s** auf `chat_short` auf der RTX 5090 (normal: 93.4, 2.14×) und **176.5 tok/s** auf `code_short` auf der A100 PCIe (107.9 auf `chat_short` gegenüber 62.6 normal, 1.72×). Frühere Tabellen zu **Qwen3.8-27B** (bis zu **565.5 tok/s** auf RTX 5090, 6.03×; **15 496 tok/s** W4A4-Prefill) und **Inkling-2-Mini** (**438.9 tok/s** mit DSpark) sowie vollständige `v0.4.1`-Hardware, Treiber und reproduzierbare Befehle: [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041).</sub>

## Schnellstart

### 1. Herunterladen und starten (empfohlen)

Laden Sie das aktuelle Release von [GitHub Releases](https://github.com/enwove/flyx/releases) herunter — es wird lediglich ein NVIDIA-Treiber (≥ 580) benötigt:

- **Windows:** Doppelklicken Sie auf die Einzeldatei-`.exe` (`flyx-0.4.4-windows-x86_64-cuda13.exe` — bettet beide Backends und die native `flyx-ui`-Konsole direkt ohne Dateiextraktion ein). Sie startet `flyx serve` und öffnet die native Konsole automatisch (und wählt einen anderen freien Port, falls `8080` belegt ist). Alternativ entpacken Sie das ZIP-Archiv (`flyx-0.4.4-windows-x86_64-cuda13.zip`, das zudem `bin\flyx.exe`, `bin\flyx-ui.exe` und die C/Python-Bindings enthält) und führen `.\bin\flyx.exe serve` aus.
- **Linux / WSL2:** Archiv entpacken und starten:

```sh
./bin/flyx serve
# Oder ein Hugging-Face-GGUF direkt in den Standard-HF-Cache laden:
./bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL
```

Weitere Befehle zum Ausprobieren — der DSpark-Drafter und die Vision-Projektoren werden mit dem Modell heruntergeladen:

```sh
# Muse Glimmer 1.5 30B (2-Bit UD-IQ2_M passt in 16 GB VRAM)
flyx serve unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ2_M
# Inkling-2-Mini, DSpark wird automatisch angehängt
flyx serve unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS
# Eine Frage zu einem Bild stellen
flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --image photo.png --chat -p "Describe the image."
```

In der `flyx-ui`-Konsole → wählen oder laden Sie ein Modell unter **Modell** → starten Sie **Claude Code / Codex** direkt (oder kopieren Sie beliebige Agenten-Befehle) unter **Integration**.

| Client / Endpunkt | Basis-URL |
|---|---|
| OpenAI-SDKs (Chat Completions, Responses, Completions) | `http://127.0.0.1:8080/v1` |
| Anthropic-SDKs & Claude Code (`ANTHROPIC_BASE_URL`) | `http://127.0.0.1:8080` |
| Native Konsole (`flyx-ui`) | Wird von `flyx serve` automatisch gestartet (oder `flyx ui --url http://127.0.0.1:8080`) |
| Telemetrie-JSON (`flyx monitor`) | `http://127.0.0.1:8080/v1/telemetry` |

<details>
<summary><b>Aus dem Quellcode bauen</b> (CUDA 13, CMake 3.24+, Ninja, g++ 11+ / MSVC 2022)</summary>

```sh
cmake --preset dev && cmake --build --preset dev    # Ausgaben in ~/flyx-build/bin

# Direkt per Hugging-Face-Name ausführen oder bereitstellen
~/flyx-build/bin/flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --chat -p "Schreibe ein Haiku über GPUs."
~/flyx-build/bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --port 8080
```

> **WSL2-Hinweis:** Belassen Sie Build-Verzeichnisse und Modelldateien im Linux-Dateisystem (`~/models`, `~/flyx-build`); `/mnt/<drive>` verlangsamt das Laden von Modellen erheblich.

</details>

<details>
<summary><b>Python-Nutzung &amp; curl-Beispiel</b></summary>

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Hallo!"}]}'
```

```python
import flyx

eng = flyx.Engine("~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf", lib="~/flyx-build/bin/libflyx.so")
reply = eng.session().chat_full(
    [{"role": "user", "content": "Wie heißt die Hauptstadt von Frankreich?"}],
    enable_thinking=False,
    max_new_tokens=64,
)
print(reply["content"])
```

</details>

## Unterstützte Modelle & Hardware

| Bereich | Unterstützt | Hinweise |
|---|---|---|
| Architekturen | Qwen3.5 / Qwen3.8 (`qwen35`), Qwen4Exp (`qwen4exp`, `qwen4`, `qwen4moe`, `qwen4_moe`, `qwen4dense`, `qwen4_dense`, Text und Vision), Muse Glimmer 1.5 (`muse-glimmer`, 30B Dense, Text und Vision, DFlash2 & 2-Bit-StrataFlux), Qwen3 (`qwen3`), Inkling-2-Mini (`inkling2_loop`, Sparse MoE), gpt-oss-20b / 120b (`gpt-oss`, Sparse MoE, GGUF), Gemma 4 31B / 12B, 26B-A4B (Sparse MoE), E2B / E4B (`gemma4`, GGUF und `.flyx`; sein Assistent als MTP-Drafter), Llama (MiniCPM5-1B) | Llama nur aus `.flyx`; Gemma 4 auf CUDA: 12B, 31B, 26B-A4B und ihre Assistenten; E2B / E4B vorerst nur auf der CPU-Referenz ([Details](../models.md#gemma-4-on-cuda)) |
| Spekulative Drafter | MTP, DFlash2, DFlash, DSpark, DSpine, EAGLE-4, Prompt-Lookup | MTP und DSpark werden automatisch angehängt; DFlash2, DFlash, DSpine und EAGLE-4 sind Begleitdateien (`--drafter-file` oder **Draft with it** in `flyx-ui`) |
| Vision | Bildeingabe mit einem `mmproj`-Projektor, automatisch aus dem Hub-Repository des Modells geladen | Qwen3.5 / Qwen3.8 / Qwen4Exp / Muse Glimmer 1.5 / Inkling-2-Mini |
| Modellformate | GGUF (`F32`, `F16`, `BF16`, `Q4_0–Q8_0`, `Q2_K–Q6_K`, `IQ1–IQ4`, `MXFP4`, `Q2_0`, GGML NVFP4); `.flyx` (BF16, NVFP4; Format 2 mit eigenen LoRA-Adaptern des Zielmodells, V-LoRA, ungemergt ausgeführt) | Alle Teile eines geteilten GGUF müssen im selben Ordner liegen. |
| GPUs | RTX-30-/40-/50-Serie, L4, L40S, A100, H100 (`sm_80`–`sm_120`; `sm_100` im Linux-Release) | Eine GPU pro Prozess (`CUDA_VISIBLE_DEVICES`); Treiber ≥ 580 |
| Plattformen | Windows (natives MSVC), Linux, WSL2 | Windows-Einzeldatei-`.exe` (mit integriertem `flyx-ui`) / ZIP (`flyx.exe` + `flyx-ui.exe`) / Wheel; Linux-Tarball (`flyx` + `flyx-ui`) / `manylinux`-Wheel |

## Dokumentation

Für KI-Agenten empfiehlt sich der Einstieg über [llms.txt](../../llms.txt).

- **Nutzung & Integration:** [docs/server.md](../server.md) · [docs/models.md](../models.md) · [docs/monitor.md](../monitor.md) · [docs/benchmarks.md](../benchmarks.md)
- **Build & Tests:** [docs/building.md](../building.md) · [docs/testing.md](../testing.md)
- **Design & Verträge:** [docs/design/architecture.md](../design/architecture.md) · [docs/design/numerics.md](../design/numerics.md) · [docs/design/gguf.md](../design/gguf.md) · [docs/design/tree-verification.md](../design/tree-verification.md)
- **Mitwirken & Governance:** [AGENTS.md](../../AGENTS.md) · [CONTRIBUTING.md](../../CONTRIBUTING.md) · [SECURITY.md](../../SECURITY.md) · [docs/prior-art.md](../prior-art.md)

## Kontakt

- **Discord:** [Dem FLYX-Discord beitreten](https://discord.gg/ZtUPXBxYhN)
- **WeChat:** [QR-Code der WeChat-Gruppe scannen](https://enwove.ai/flyx/wechatqr)
- **Fehler & Feedback:** [GitHub Issues](https://github.com/enwove/flyx/issues)

Für Kooperationen und Partnerschaften erreichen Sie uns unter [contact@enwove.ai](mailto:contact@enwove.ai).

## Lizenz

Apache-2.0. Hinweise zu Drittanbietern finden sich in [NOTICE](../../NOTICE) und [docs/prior-art.md](../prior-art.md).
