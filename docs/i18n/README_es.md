<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../brand/flyx-readme-banner-dark.svg">
    <img alt="FLYX: fast, lightweight local inference." src="../brand/flyx-readme-banner.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2d6a4f" alt="Licencia Apache-2.0"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-555" alt="Windows y Linux">
  <a href="https://discord.gg/ZtUPXBxYhN"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white" alt="Unirse al Discord de FLYX"></a>
  <a href="https://enwove.ai/flyx/wechatqr"><img src="https://img.shields.io/badge/WeChat-Join%20Group-07C160?logo=wechat&logoColor=white" alt="Código QR del grupo de WeChat"></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README_zh.md">中文</a> ·
  <a href="README_ja.md">日本語</a> ·
  <a href="README_ko.md">한국어</a> ·
  <b>Español</b> ·
  <a href="README_fr.md">Français</a> ·
  <a href="README_de.md">Deutsch</a>
</p>

---

<p align="center">
  <a href="#inicio-rápido">Inicio rápido</a> ·
  <a href="#rendimiento">Rendimiento</a> ·
  <a href="../models.md">Modelos</a> ·
  <a href="../server.md">CLI y API</a> ·
  <a href="../../llms.txt">llms.txt</a>
</p>

**FLYX** es un motor de inferencia local de LLM sin dependencias acompañado de una consola de escritorio nativa renderizada por CPU (`flyx-ui`, 0 MiB de VRAM / ~14 MB de RAM): decodificación especulativa rápida, contexto largo nativo, optimizado por GPU y sin configuración. Ejecuta los modelos GGUF compatibles tal como están y sírvelos a la consola nativa, scripts y agentes de programación mediante APIs compatibles con OpenAI y Anthropic.

## Noticias

- **`v0.4.4`** — Decodificación más rápida cuando un modelo no cabe en la GPU (una sola caché de expertos para todas las capas, cuyos expertos se intercambian con la RAM; capas densas transferidas de forma uniforme a lo largo de la ronda), planificación según la duración de la respuesta (`--workload auto|chat|agent|batch`), prompts más rápidos en Mistral 5 Nano a 256K, Gemma 4 NVFP4 y, en tarjetas RTX 50, cuantizaciones K e I de GGUF, un presupuesto de memoria que sigue a los demás programas de la GPU, una corrección para imágenes dañadas en PDF que podían cerrar el servidor, y nuevos [benchmarks de 256K](../benchmarks.md) con seis modelos.
- **`v0.4.3`** — Mistral 5 (NemoChonk Nano y Flash: texto, MTP y visión), una consola de escritorio nativa en lugar del panel web, `--auto`, que elige el formato K/V y los drafters según lo que cabe y lo medido, decodificación especulativa 1,8–2,5× más rápida cuando el modelo y su drafter no caben en la GPU, Gemma 4 más rápido, LoRA con rango por capa lineal y de 4 bits, `logprobs` y `/v1/score`, y un `.exe` de Windows más pequeño (82.7 MB).
- **`v0.4.2`** — Nemotron-H MoE (`Nemotron-3-Nano-30B-A3B`, Cascade-3), Gemma 4 E2B/E4B en CUDA, caché K/V `--kv nvfp4` de 4 bits (predeterminada en Muse Glimmer 1.5, opcional en atención estándar y QSA), árboles de borrador DFlash2 best-first calibrados, sesiones con preámbulo compartido, Muse Q4_K en GPUs de 8–16 GB, grandes mejoras de kernels Blackwell TMA / NVFP4 / flash-prefill / norm y tablas de ajuste actualizadas para RTX 5070 Ti / 5090.
- **`v0.4.1`** — Muse Glimmer 1.5 30B (visión, DFlash2 y StrataFlux de 2 bits), asistente de Gemma 4 y decodificación por lotes de Gemma 4 / gpt-oss / MoE en CUDA, FP8 K/V predeterminado, híbrido de panel CPU Q4_K para descarga densa y MoE, grandes mejoras de kernels Qwen4 / Muse / Strata y tablas de ajuste verificadas para RTX 5070 Ti / 5090 / 4090 / H100 / A100.
- **`v0.4.0`** — Gemma 4, gpt-oss-20b/120b, Inkling-2 LoRA, descarga paginada y planificador unificados, grandes mejoras de kernels Qwen4/Blackwell, barra de telemetría del sistema y tablas de ajuste actualizadas para RTX 5060 / 5060 Ti / 5090.

<p align="center">
  <img src="../media/dashboard-light.png" width="900" alt="Consola de escritorio nativa CPUI de FLYX (flyx-ui) mostrando rendimiento en tiempo real, sesiones de contexto largo, uso de VRAM y RAM, y solicitudes recientes de agentes">
  <br><sub>Consola de escritorio nativa CPUI (<code>flyx-ui</code>, 0 MiB de VRAM / ~14 MB de RAM): gestión de modelos, chat, rendimiento en vivo, desglose de memoria y configuración de agentes en un clic.</sub>
</p>

## Características principales

- **Generación hasta 6× más rápida** — Decodificación especulativa integrada (MTP, DFlash2, DSpark y búsqueda en el prompt): en una RTX 5090, **712.1 tok/s** con Qwen4-35B-A3B (`NVFP4 + DFlash2`; **625.6 tok/s** en H100 SXM) y **405.6 tok/s** con Muse-Glimmer-1.5-30B (`UD-IQ2_M + DFlash2`; **228.4 tok/s** en una RTX 5070 Ti de 16 GB) ([Rendimiento](#rendimiento)).
- **Hasta 1M de contexto nativo en un PC de consumo** — Ejecuta Inkling-2-Mini con 1M de contexto en 16 GB de VRAM + 32 GB de RAM.
- **Ajustado por GPU, cero flags manuales** — Incluye tablas de ajuste de kernels medidas para 23 GPUs NVIDIA y calcula automáticamente la longitud de contexto, la precisión K/V y la distribución entre GPU y RAM según la memoria disponible. Sin adivinar capas de descarga, tamaños de lote ni tipos de caché.
- **Sin instalación, sin dependencias** — Los runtimes de CUDA y C++ están enlazados estáticamente; solo se requiere el controlador NVIDIA (≥ 580). Sin CUDA Toolkit, Python ni Docker. Disponible como un `.exe` portable de un solo archivo para Windows (backends + consola nativa `flyx-ui` integrados estáticamente, sin extracción a disco), un ZIP para Windows (`flyx.exe` + `flyx-ui.exe` + SDK C/Python) o un archivo tar.gz para Linux (`flyx` + `flyx-ui`).
- **Consola de escritorio nativa CPUI y monitor de terminal** — `flyx serve` lanza automáticamente `flyx-ui` (0 MiB de VRAM / ~14 MB de RAM, 7 idiomas) con sugerencias guiadas para buscar y descargar modelos de Hugging Face o locales, chatear (texto e imágenes), consultar documentación de API localizada y supervisar en tiempo real el rendimiento, el uso de VRAM/RAM, sesiones, solicitudes y registros ([guía del monitor](../monitor.md)).
- **Integración en un clic con agentes de programación** — Compatible con OpenAI (Chat Completions, Responses) y Anthropic Messages con llamadas a herramientas y reutilización de prefijos en múltiples turnos. Lanza **Claude Code** o **Codex CLI** directamente en tu carpeta de proyecto desde **Integración** (Windows), o copia comandos listos para ejecutar para **DeepSeek Harness, OpenCode y Pi**.
- **Precisión verificada** — Cada kernel GPU se verifica frente a una referencia en `float64`; el formato FP8 K/V predeterminado se mantiene en **KL 0.0009–0.0016** respecto a 16-bit en 27B; la decodificación especulativa es **idéntica token a token** a la decodificación normal ([numérica](../design/numerics.md)).

## Rendimiento

Velocidad de decodificación en tokens/s (`v0.4.1`, greedy, FP8 K/V), verificada en cinco GPUs con tablas de ajuste por GPU. **Normal** decodifica sin drafter; **DFlash2** activa la decodificación especulativa, con la aceleración sobre el mismo conjunto de prompts entre paréntesis.

**Qwen4-35B-A3B (`NVFP4`) + DFlash2** — `code_short` (4 prompts) en GPUs Linux; `all3` (3 prompts mixtos × 256 tokens) en la RTX 5070 Ti de 16 GB (Windows 11).

| GPU | Cuantización | Normal | Especulativa · DFlash2 |
|---|---|---:|---:|
| **RTX 5090** (32 GB) | `NVFP4` | 279.6 *(chat)* | **712.1** *(code, `auto`; 720.2 `w7`)* |
| **H100 SXM** (80 GB) | `NVFP4` | 216.5 *(code)* | **625.6** (2.89×) |
| **RTX 4090** (24 GB) | `NVFP4` | 178.2 *(chat)* | **530.3** *(code, `auto`)* |
| **A100 PCIe** (40 GB) | `NVFP4` | 132.3 *(code)* | **324.4** (2.45×) |
| **RTX 5070 Ti** (16 GB) | `NVFP4` | 146.4 *(all3)* | **255.3** (1.74×) |

**Muse-Glimmer-1.5-30B (`UD-IQ2_M`) + DFlash2** — `chat_short` (4 prompts), `code_short` (4 prompts) y contexto largo (`Long4K` ~3.2K tokens de entrada o StrataFlux 32K de 2 bits `--ctx 32768 --kv-method strata`).

| GPU | Cuantización | Normal | DFlash2 · chat | DFlash2 · código | DFlash2 · largo / 32K Strata |
|---|---|---:|---:|---:|---:|
| **RTX 5090** (32 GB) | `UD-IQ2_M` | 112.7 | — | **405.6** | **206.9** *(4K)* |
| **H100 SXM** (80 GB) | `UD-IQ2_M` | 103.9 | **182.3** (1.76×) | **293.3** (2.82×) | **151.9** *(32K Strata, 1.60×)* |
| **RTX 4090** (24 GB) | `UD-IQ2_M` | 66.6 | — | **255.0** | **129.3** *(4K)* |
| **RTX 5070 Ti** (16 GB) | `UD-IQ2_M` | 59.2 | **112.9** (1.91×) | **228.4** (3.90×) | **117.6** *(32K Strata, 2.06×)* |
| **A100 PCIe** (40 GB) | `UD-IQ2_M` | 62.4 | **107.0** (1.72×) | **172.7** (2.79×) | **92.8** *(32K Strata, 1.56×)* |

<sub>**×** es la aceleración frente a la decodificación normal en el mismo conjunto de prompts, calculada a partir de tasas sin redondear; en la tabla de Muse, **Normal** muestra `chat_short` (las referencias normales de `code_short` y 32K Strata están en [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041)). `—` indica celdas no medidas en esta ronda. Cada ejecución especulativa coincidió **token a token** con la decodificación normal (100 % de paridad Gate 4). Linux, excepto la RTX 5070 Ti en Windows 11 nativo.</sub>

<sub>**También medido:** Muse `INT4-Q4_K` + DFlash2 alcanza **199.6 tok/s** en `chat_short` en RTX 5090 (normal: 93.4, 2.14×) y **176.5 tok/s** en `code_short` en A100 PCIe (107.9 en `chat_short` frente a 62.6 normal, 1.72×). Las tablas anteriores de **Qwen3.8-27B** (hasta **565.5 tok/s** en RTX 5090, 6.03×; prefill W4A4 de **15 496 tok/s**) e **Inkling-2-Mini** (**438.9 tok/s** con DSpark), junto con el hardware, controladores y comandos reproducibles de `v0.4.1`, figuran en [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041).</sub>

## Inicio rápido

### 1. Descargar y ejecutar (recomendado)

Descarga la última versión desde [GitHub Releases](https://github.com/enwove/flyx/releases) — solo necesitas un controlador NVIDIA (≥ 580):

- **Windows:** Haz doble clic en el `.exe` de un solo archivo (`flyx-0.4.4-windows-x86_64-cuda13.exe` — integra ambos backends y la consola nativa `flyx-ui` directamente sin extraer archivos en disco). Arranca `flyx serve` y abre la consola nativa automáticamente (eligiendo otro puerto libre si `8080` está ocupado). O bien extrae el ZIP (`flyx-0.4.4-windows-x86_64-cuda13.zip`, que además incluye `bin\flyx.exe`, `bin\flyx-ui.exe` y los bindings de C/Python) y ejecuta `.\bin\flyx.exe serve`.
- **Linux / WSL2:** Extrae el archivo y ejecuta:

```sh
./bin/flyx serve
# O carga un GGUF de Hugging Face directamente en la caché estándar de HF:
./bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL
```

Más comandos para probar: el drafter DSpark y los proyectores de visión se descargan junto con el modelo:

```sh
# Muse Glimmer 1.5 30B (UD-IQ2_M de 2 bits cabe en 16 GB de VRAM)
flyx serve unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ2_M
# Inkling-2-Mini, con DSpark acoplado automáticamente
flyx serve unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS
# Pregunta sobre una imagen
flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --image photo.png --chat -p "Describe the image."
```

En la consola `flyx-ui` → elige o descarga un modelo en **Modelo** → lanza **Claude Code / Codex** directamente (o copia cualquier comando de agente) desde **Integración**.

| Cliente / Endpoint | URL base |
|---|---|
| SDKs de OpenAI (Chat Completions, Responses, Completions) | `http://127.0.0.1:8080/v1` |
| SDKs de Anthropic y Claude Code (`ANTHROPIC_BASE_URL`) | `http://127.0.0.1:8080` |
| Consola nativa (`flyx-ui`) | Lanzada automáticamente por `flyx serve` (o `flyx ui --url http://127.0.0.1:8080`) |
| Telemetría JSON (`flyx monitor`) | `http://127.0.0.1:8080/v1/telemetry` |

<details>
<summary><b>Compilar desde el código fuente</b> (CUDA 13, CMake 3.24+, Ninja, g++ 11+ / MSVC 2022)</summary>

```sh
cmake --preset dev && cmake --build --preset dev    # binarios en ~/flyx-build/bin

# Ejecutar o servir directamente por nombre de Hugging Face
~/flyx-build/bin/flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --chat -p "Escribe un haiku sobre GPUs."
~/flyx-build/bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --port 8080
```

> **Nota sobre WSL2:** Mantén los directorios de compilación y los archivos de modelos en el sistema de archivos de Linux (`~/models`, `~/flyx-build`); usar `/mnt/<drive>` degrada gravemente los tiempos de carga.

</details>

<details>
<summary><b>Uso en Python y ejemplo con curl</b></summary>

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "¡Hola!"}]}'
```

```python
import flyx

eng = flyx.Engine("~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf", lib="~/flyx-build/bin/libflyx.so")
reply = eng.session().chat_full(
    [{"role": "user", "content": "¿Cuál es la capital de Francia?"}],
    enable_thinking=False,
    max_new_tokens=64,
)
print(reply["content"])
```

</details>

## Modelos y hardware compatibles

| Dimensión | Compatible | Notas |
|---|---|---|
| Arquitecturas | Qwen3.5 / Qwen3.8 (`qwen35`), Qwen4Exp (`qwen4exp`, `qwen4`, `qwen4moe`, `qwen4_moe`, `qwen4dense`, `qwen4_dense`, texto y visión), Muse Glimmer 1.5 (`muse-glimmer`, 30B denso, texto y visión, DFlash2 y StrataFlux de 2 bits), Qwen3 (`qwen3`), Inkling-2-Mini (`inkling2_loop`, MoE disperso), gpt-oss-20b / 120b (`gpt-oss`, MoE disperso, GGUF), Gemma 4 31B / 12B, 26B-A4B (MoE disperso), E2B / E4B (`gemma4`, GGUF y `.flyx`; su asistente como drafter MTP), Llama (MiniCPM5-1B) | Llama solo desde `.flyx`; Gemma 4 en CUDA: 12B, 31B, 26B-A4B y sus asistentes; E2B / E4B por ahora solo en la referencia de CPU ([detalles](../models.md#gemma-4-on-cuda)) |
| Drafters especulativos | MTP, DFlash2, DFlash, DSpark, DSpine, EAGLE-4, búsqueda en el prompt | MTP y DSpark se acoplan automáticamente; DFlash2, DFlash, DSpine y EAGLE-4 son archivos complementarios (`--drafter-file`, o **Draft with it** en `flyx-ui`) |
| Visión | Entrada de imágenes con un proyector `mmproj`, descargado automáticamente del repositorio del modelo en el Hub | Qwen3.5 / Qwen3.8 / Qwen4Exp / Muse Glimmer 1.5 / Inkling-2-Mini |
| Formatos de modelo | GGUF (`F32`, `F16`, `BF16`, `Q4_0–Q8_0`, `Q2_K–Q6_K`, `IQ1–IQ4`, `MXFP4`, `Q2_0`, GGML NVFP4); `.flyx` (BF16, NVFP4; formato 2 con adaptadores LoRA propios del objetivo, V-LoRA, sin fusionar) | Guarda todas las partes de un GGUF dividido en la misma carpeta. |
| GPUs | Series RTX 30 / 40 / 50, L4, L40S, A100, H100 (`sm_80`–`sm_120`; `sm_100` en la versión de Linux) | Una GPU por proceso (`CUDA_VISIBLE_DEVICES`); controlador ≥ 580 |
| Plataformas | Windows (MSVC nativo), Linux, WSL2 | `.exe` de un solo archivo (con `flyx-ui` integrado) / ZIP (`flyx.exe` + `flyx-ui.exe`) / wheel en Windows; tar.gz (`flyx` + `flyx-ui`) / wheel `manylinux` en Linux |

## Documentación

Para agentes de IA, comienza por [llms.txt](../../llms.txt).

- **Uso e integración:** [docs/server.md](../server.md) · [docs/models.md](../models.md) · [docs/monitor.md](../monitor.md) · [docs/benchmarks.md](../benchmarks.md)
- **Compilación y pruebas:** [docs/building.md](../building.md) · [docs/testing.md](../testing.md)
- **Diseño y contratos:** [docs/design/architecture.md](../design/architecture.md) · [docs/design/numerics.md](../design/numerics.md) · [docs/design/gguf.md](../design/gguf.md) · [docs/design/tree-verification.md](../design/tree-verification.md)
- **Contribución y gobernanza:** [AGENTS.md](../../AGENTS.md) · [CONTRIBUTING.md](../../CONTRIBUTING.md) · [SECURITY.md](../../SECURITY.md) · [docs/prior-art.md](../prior-art.md)

## Contacto

- **Discord:** [Únete al Discord de FLYX](https://discord.gg/ZtUPXBxYhN)
- **WeChat:** [Escanea el código QR del grupo de WeChat](https://enwove.ai/flyx/wechatqr)
- **Incidencias y comentarios:** [GitHub Issues](https://github.com/enwove/flyx/issues)

Para colaboraciones y alianzas, escríbenos a [contact@enwove.ai](mailto:contact@enwove.ai).

## Licencia

Apache-2.0. Las atribuciones de terceros figuran en [NOTICE](../../NOTICE) y [docs/prior-art.md](../prior-art.md).
