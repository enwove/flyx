<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../brand/flyx-readme-banner-dark.svg">
    <img alt="FLYX: fast, lightweight local inference." src="../brand/flyx-readme-banner.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2d6a4f" alt="Licence Apache-2.0"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-555" alt="Windows et Linux">
  <a href="https://discord.gg/ZtUPXBxYhN"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white" alt="Rejoindre le Discord FLYX"></a>
  <a href="https://enwove.ai/flyx/wechatqr"><img src="https://img.shields.io/badge/WeChat-Join%20Group-07C160?logo=wechat&logoColor=white" alt="QR Code du groupe WeChat"></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README_zh.md">中文</a> ·
  <a href="README_ja.md">日本語</a> ·
  <a href="README_ko.md">한국어</a> ·
  <a href="README_es.md">Español</a> ·
  <b>Français</b> ·
  <a href="README_de.md">Deutsch</a>
</p>

---

<p align="center">
  <a href="#démarrage-rapide">Démarrage rapide</a> ·
  <a href="#performances">Performances</a> ·
  <a href="../models.md">Modèles</a> ·
  <a href="../server.md">CLI et API</a> ·
  <a href="../../llms.txt">llms.txt</a>
</p>

**FLYX** est un moteur d'inférence LLM local sans dépendance doté d'une console de bureau native rendue sur CPU (`flyx-ui`, 0 Mio de VRAM / ~14 Mo de RAM) — décodage spéculatif rapide, contexte long natif, optimisé par GPU, aucune configuration requise. Exécutez les modèles GGUF pris en charge tels quels et servez-les à la console native, vos scripts et vos agents de code via des APIs compatibles OpenAI et Anthropic.

## À la une

- **`v0.4.4`** — Décodage plus rapide quand un modèle ne tient pas sur la carte (un seul cache d'experts pour toutes les couches, dont les experts échangent leur place avec la RAM ; couches denses transférées régulièrement au fil du tour), planification selon la durée de la réponse (`--workload auto|chat|agent|batch`), prompts plus rapides pour Mistral 5 Nano à 256K, Gemma 4 NVFP4 et, sur les cartes RTX 50, les quantifications K et I au format GGUF, un budget de mémoire GPU qui suit les autres programmes, un correctif pour les images endommagées dans les PDF qui pouvaient arrêter le serveur, et de nouveaux [benchmarks 256K](../benchmarks.md) sur six modèles.
- **`v0.4.3`** — Mistral 5 (NemoChonk Nano et Flash : texte, MTP et vision), une console de bureau native à la place du tableau de bord web, `--auto`, qui choisit le format K/V et les drafters selon ce qui tient en mémoire et ce qui a été mesuré, décodage spéculatif 1,8 à 2,5× plus rapide quand le modèle et son drafter ne tiennent pas sur la carte, Gemma 4 plus rapide, LoRA à rang par couche linéaire et en 4 bits, `logprobs` et `/v1/score`, et un `.exe` Windows plus petit (82.7 Mo).
- **`v0.4.2`** — Nemotron-H MoE (`Nemotron-3-Nano-30B-A3B`, Cascade-3), Gemma 4 E2B/E4B sur CUDA, cache K/V `--kv nvfp4` 4 bits (par défaut sur Muse Glimmer 1.5, en option pour l'attention standard et QSA), arbres de brouillon DFlash2 best-first calibrés, sessions à préambule partagé, Muse Q4_K sur GPUs 8–16 Go, importantes accélérations des kernels Blackwell TMA / NVFP4 / flash-prefill / norm et tables d'optimisation mises à jour pour RTX 5070 Ti / 5090.
- **`v0.4.1`** — Muse Glimmer 1.5 30B (vision, DFlash2 et StrataFlux 2 bits), assistant Gemma 4 et décodage par lots Gemma 4 / gpt-oss / MoE sur CUDA, cache K/V FP8 par défaut, mode hybride par panneaux CPU Q4_K pour le déchargement dense et MoE, importantes accélérations des kernels Qwen4 / Muse / Strata et tables d'optimisation vérifiées pour RTX 5070 Ti / 5090 / 4090 / H100 / A100.
- **`v0.4.0`** — Gemma 4, gpt-oss-20b/120b, Inkling-2 LoRA, déchargement paginé et planificateur unifiés, importantes accélérations des kernels Qwen4/Blackwell, bandeau de télémétrie système et tables d'optimisation mises à jour pour RTX 5060 / 5060 Ti / 5090.

<p align="center">
  <img src="../media/dashboard-light.png" width="900" alt="Console de bureau native CPUI de FLYX (flyx-ui) affichant le débit en direct, les sessions à contexte long, l'utilisation VRAM et RAM ainsi que les requêtes récentes d'agents">
  <br><sub>Console de bureau native CPUI (<code>flyx-ui</code>, 0 Mio de VRAM / ~14 Mo de RAM) : gestion des modèles, chat, débit en direct, répartition mémoire et intégration d'agents en un clic.</sub>
</p>

## Fonctionnalités clés

- **Une génération jusqu'à 6× plus rapide** — Décodage spéculatif intégré (MTP, DFlash2, DSpark et recherche dans le prompt) : sur une RTX 5090, **712.1 tok/s** avec Qwen4-35B-A3B (`NVFP4 + DFlash2` ; **625.6 tok/s** sur H100 SXM) et **405.6 tok/s** avec Muse-Glimmer-1.5-30B (`UD-IQ2_M + DFlash2` ; **228.4 tok/s** sur une RTX 5070 Ti 16 Go) ([Performances](#performances)).
- **Jusqu'à 1M de contexte natif sur un PC grand public** — Exécute Inkling-2-Mini avec 1M de contexte sur 16 Go de VRAM + 32 Go de RAM.
- **Optimisé par GPU, zéro option manuelle** — Embarque des tables d'optimisation de kernels mesurées pour 23 GPUs NVIDIA et ajuste automatiquement la longueur de contexte, la précision K/V et la répartition GPU/RAM selon la mémoire disponible. Plus besoin de deviner le nombre de couches déchargées, la taille de lot ou le type de cache.
- **Sans installation, sans dépendance** — Les runtimes CUDA et C++ sont liés statiquement ; seul le pilote NVIDIA (≥ 580) est requis. Aucun CUDA Toolkit, Python ou Docker nécessaire. Distribué sous forme d'un `.exe` portable en fichier unique pour Windows (backends + console native `flyx-ui` intégrés statiquement, zéro extraction sur disque), d'une archive ZIP Windows (`flyx.exe` + `flyx-ui.exe` + SDK C/Python), ou d'une archive tar.gz Linux (`flyx` + `flyx-ui`).
- **Console de bureau native CPUI et moniteur terminal** — `flyx serve` lance automatiquement `flyx-ui` (0 Mio de VRAM / ~14 Mo de RAM, 7 langues) avec des indications guidées pour rechercher/télécharger des modèles Hugging Face ou locaux, discuter (texte et images), lire la documentation API localisée et suivre en direct le débit, la répartition VRAM/RAM, les sessions, les requêtes et les journaux ([guide du moniteur](../monitor.md)).
- **Intégration en un clic avec les agents de code** — Prend en charge OpenAI (Chat Completions, Responses) et Anthropic Messages avec appels d'outils et réutilisation multi-tours du préfixe. Lancez **Claude Code** ou **Codex CLI** directement dans votre dossier de projet depuis **Intégration** (Windows), ou copiez les commandes prêtes à l'emploi pour **DeepSeek Harness, OpenCode et Pi**.
- **Précision vérifiée** — Chaque kernel GPU est testé par rapport à une référence `float64` ; le cache K/V FP8 par défaut reste entre **KL 0.0009–0.0016** par rapport au 16-bit sur 27B ; le décodage spéculatif est **strictement identique token par token** au décodage ordinaire ([numérique](../design/numerics.md)).

## Performances

Vitesse de décodage en tokens/s (`v0.4.1`, greedy, cache K/V FP8), vérifiée sur cinq GPUs avec les tables d'optimisation par GPU. **Ordinaire** décode sans drafter ; **DFlash2** active le décodage spéculatif, avec l'accélération sur le même jeu de prompts entre parenthèses.

**Qwen4-35B-A3B (`NVFP4`) + DFlash2** — `code_short` (4 prompts) sur les GPUs Linux ; `all3` (3 prompts mixtes × 256 tokens) sur la RTX 5070 Ti 16 Go (Windows 11).

| GPU | Quantification | Ordinaire | Spéculatif · DFlash2 |
|---|---|---:|---:|
| **RTX 5090** (32 GB) | `NVFP4` | 279.6 *(chat)* | **712.1** *(code, `auto` ; 720.2 `w7`)* |
| **H100 SXM** (80 GB) | `NVFP4` | 216.5 *(code)* | **625.6** (2.89×) |
| **RTX 4090** (24 GB) | `NVFP4` | 178.2 *(chat)* | **530.3** *(code, `auto`)* |
| **A100 PCIe** (40 GB) | `NVFP4` | 132.3 *(code)* | **324.4** (2.45×) |
| **RTX 5070 Ti** (16 GB) | `NVFP4` | 146.4 *(all3)* | **255.3** (1.74×) |

**Muse-Glimmer-1.5-30B (`UD-IQ2_M`) + DFlash2** — `chat_short` (4 prompts), `code_short` (4 prompts) et contexte long (`Long4K` ~3.2K tokens d'entrée ou StrataFlux 32K 2 bits `--ctx 32768 --kv-method strata`).

| GPU | Quantification | Ordinaire | DFlash2 · chat | DFlash2 · code | DFlash2 · long / 32K Strata |
|---|---|---:|---:|---:|---:|
| **RTX 5090** (32 GB) | `UD-IQ2_M` | 112.7 | — | **405.6** | **206.9** *(4K)* |
| **H100 SXM** (80 GB) | `UD-IQ2_M` | 103.9 | **182.3** (1.76×) | **293.3** (2.82×) | **151.9** *(32K Strata, 1.60×)* |
| **RTX 4090** (24 GB) | `UD-IQ2_M` | 66.6 | — | **255.0** | **129.3** *(4K)* |
| **RTX 5070 Ti** (16 GB) | `UD-IQ2_M` | 59.2 | **112.9** (1.91×) | **228.4** (3.90×) | **117.6** *(32K Strata, 2.06×)* |
| **A100 PCIe** (40 GB) | `UD-IQ2_M` | 62.4 | **107.0** (1.72×) | **172.7** (2.79×) | **92.8** *(32K Strata, 1.56×)* |

<sub>**×** est l'accélération par rapport au décodage ordinaire sur le même jeu de prompts, calculée à partir des débits non arrondis ; dans le tableau Muse, **Ordinaire** indique `chat_short` (les références ordinaires de `code_short` et 32K Strata figurent dans [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041)). `—` signale les cellules non mesurées dans cette série. Chaque exécution spéculative a correspondu **token par token** au décodage ordinaire (100 % de parité Gate 4). Linux, sauf la RTX 5070 Ti sous Windows 11 natif.</sub>

<sub>**Également mesuré :** Muse `INT4-Q4_K` + DFlash2 atteint **199.6 tok/s** sur `chat_short` sur RTX 5090 (ordinaire : 93.4, 2.14×) et **176.5 tok/s** sur `code_short` sur A100 PCIe (107.9 sur `chat_short` contre 62.6 ordinaire, 1.72×). Les tableaux antérieurs **Qwen3.8-27B** (jusqu'à **565.5 tok/s** sur RTX 5090, 6.03× ; prefill W4A4 à **15 496 tok/s**) et **Inkling-2-Mini** (**438.9 tok/s** avec DSpark), ainsi que le matériel, les pilotes et les commandes reproductibles de `v0.4.1`, sont dans [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041).</sub>

## Démarrage rapide

### 1. Télécharger et exécuter (recommandé)

Téléchargez la dernière version sur [GitHub Releases](https://github.com/enwove/flyx/releases) — seul un pilote NVIDIA (≥ 580) est requis :

- **Windows :** Double-cliquez sur le fichier unique `.exe` (`flyx-0.4.4-windows-x86_64-cuda13.exe` — intègre directement les deux backends et la console native `flyx-ui` sans aucune extraction sur disque). Il démarre `flyx serve` et ouvre automatiquement la console native (en choisissant un autre port libre si `8080` est occupé). Vous pouvez aussi extraire l'archive ZIP (`flyx-0.4.4-windows-x86_64-cuda13.zip`, qui inclut aussi `bin\flyx.exe`, `bin\flyx-ui.exe` et les bindings C/Python) et lancer `.\bin\flyx.exe serve`.
- **Linux / WSL2 :** Extrayez l'archive et lancez :

```sh
./bin/flyx serve
# Ou chargez directement un GGUF Hugging Face dans le cache HF standard :
./bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL
```

D'autres commandes à essayer — le drafter DSpark et les projecteurs de vision se téléchargent avec le modèle :

```sh
# Muse Glimmer 1.5 30B (UD-IQ2_M 2 bits tient dans 16 Go de VRAM)
flyx serve unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ2_M
# Inkling-2-Mini, avec DSpark attaché automatiquement
flyx serve unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS
# Poser une question sur une image
flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --image photo.png --chat -p "Describe the image."
```

Dans la console `flyx-ui` → sélectionnez ou téléchargez un modèle dans **Modèle** → lancez **Claude Code / Codex** directement (ou copiez la commande d'un autre agent) depuis **Intégration**.

| Client / Point de terminaison | URL de base |
|---|---|
| SDKs OpenAI (Chat Completions, Responses, Completions) | `http://127.0.0.1:8080/v1` |
| SDKs Anthropic et Claude Code (`ANTHROPIC_BASE_URL`) | `http://127.0.0.1:8080` |
| Console native (`flyx-ui`) | Lancée automatiquement par `flyx serve` (ou `flyx ui --url http://127.0.0.1:8080`) |
| Télémétrie JSON (`flyx monitor`) | `http://127.0.0.1:8080/v1/telemetry` |

<details>
<summary><b>Compiler depuis les sources</b> (CUDA 13, CMake 3.24+, Ninja, g++ 11+ / MSVC 2022)</summary>

```sh
cmake --preset dev && cmake --build --preset dev    # binaires dans ~/flyx-build/bin

# Exécuter ou servir directement par nom Hugging Face
~/flyx-build/bin/flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --chat -p "Écris un haïku sur les GPUs."
~/flyx-build/bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --port 8080
```

> **Note WSL2 :** Conservez les répertoires de compilation et les fichiers modèles sur le système de fichiers Linux (`~/models`, `~/flyx-build`) ; `/mnt/<drive>` dégrade fortement les temps de chargement.

</details>

<details>
<summary><b>Utilisation Python et exemple curl</b></summary>

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "Bonjour !"}]}'
```

```python
import flyx

eng = flyx.Engine("~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf", lib="~/flyx-build/bin/libflyx.so")
reply = eng.session().chat_full(
    [{"role": "user", "content": "Quelle est la capitale de la France ?"}],
    enable_thinking=False,
    max_new_tokens=64,
)
print(reply["content"])
```

</details>

## Modèles et matériel pris en charge

| Dimension | Pris en charge | Notes |
|---|---|---|
| Architectures | Qwen3.5 / Qwen3.8 (`qwen35`), Qwen4Exp (`qwen4exp`, `qwen4`, `qwen4moe`, `qwen4_moe`, `qwen4dense`, `qwen4_dense`, texte et vision), Muse Glimmer 1.5 (`muse-glimmer`, 30B dense, texte et vision, DFlash2 et StrataFlux 2 bits), Qwen3 (`qwen3`), Inkling-2-Mini (`inkling2_loop`, MoE clairsemé), gpt-oss-20b / 120b (`gpt-oss`, MoE clairsemé, GGUF), Gemma 4 31B / 12B, 26B-A4B (MoE clairsemé), E2B / E4B (`gemma4`, GGUF et `.flyx` ; son assistant comme drafter MTP), Llama (MiniCPM5-1B) | Llama uniquement depuis `.flyx` ; Gemma 4 sur CUDA : 12B, 31B, 26B-A4B et leurs assistants ; E2B / E4B pour l'instant sur la référence CPU uniquement ([détails](../models.md#gemma-4-on-cuda)) |
| Drafters spéculatifs | MTP, DFlash2, DFlash, DSpark, DSpine, EAGLE-4, recherche dans le prompt | MTP et DSpark s'attachent automatiquement ; DFlash2, DFlash, DSpine et EAGLE-4 sont des fichiers compagnons (`--drafter-file`, ou **Draft with it** dans `flyx-ui`) |
| Vision | Entrée d'images avec un projecteur `mmproj`, récupéré automatiquement depuis le dépôt Hub du modèle | Qwen3.5 / Qwen3.8 / Qwen4Exp / Muse Glimmer 1.5 / Inkling-2-Mini |
| Formats de modèle | GGUF (`F32`, `F16`, `BF16`, `Q4_0–Q8_0`, `Q2_K–Q6_K`, `IQ1–IQ4`, `MXFP4`, `Q2_0`, GGML NVFP4) ; `.flyx` (BF16, NVFP4 ; format 2 avec adaptateurs LoRA propres à la cible, V-LoRA, exécutés sans fusion) | Placez tous les fragments d’un GGUF dans le même dossier. |
| GPUs | Séries RTX 30 / 40 / 50, L4, L40S, A100, H100 (`sm_80`–`sm_120` ; `sm_100` dans la version Linux) | Un GPU par processus (`CUDA_VISIBLE_DEVICES`) ; pilote ≥ 580 |
| Plateformes | Windows (MSVC natif), Linux, WSL2 | `.exe` en fichier unique (avec `flyx-ui` intégré) / ZIP (`flyx.exe` + `flyx-ui.exe`) / wheel sous Windows ; tar.gz (`flyx` + `flyx-ui`) / wheel `manylinux` sous Linux |

## Documentation

Pour les agents IA, commencez par [llms.txt](../../llms.txt).

- **Utilisation et intégration :** [docs/server.md](../server.md) · [docs/models.md](../models.md) · [docs/monitor.md](../monitor.md) · [docs/benchmarks.md](../benchmarks.md)
- **Compilation et tests :** [docs/building.md](../building.md) · [docs/testing.md](../testing.md)
- **Conception et contrats :** [docs/design/architecture.md](../design/architecture.md) · [docs/design/numerics.md](../design/numerics.md) · [docs/design/gguf.md](../design/gguf.md) · [docs/design/tree-verification.md](../design/tree-verification.md)
- **Contribution et gouvernance :** [AGENTS.md](../../AGENTS.md) · [CONTRIBUTING.md](../../CONTRIBUTING.md) · [SECURITY.md](../../SECURITY.md) · [docs/prior-art.md](../prior-art.md)

## Nous contacter

- **Discord :** [Rejoindre le Discord FLYX](https://discord.gg/ZtUPXBxYhN)
- **WeChat :** [Scanner le QR code du groupe WeChat](https://enwove.ai/flyx/wechatqr)
- **Problèmes et retours :** [GitHub Issues](https://github.com/enwove/flyx/issues)

Pour toute collaboration ou partenariat, contactez-nous à [contact@enwove.ai](mailto:contact@enwove.ai).

## Licence

Apache-2.0. Les attributions tierces figurent dans [NOTICE](../../NOTICE) et [docs/prior-art.md](../prior-art.md).
