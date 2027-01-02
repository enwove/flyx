<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../brand/flyx-readme-banner-dark.svg">
    <img alt="FLYX: fast, lightweight local inference." src="../brand/flyx-readme-banner.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="../../LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-2d6a4f" alt="Apache-2.0 License"></a>
  <img src="https://img.shields.io/badge/platform-Windows%20%7C%20Linux-555" alt="Windows and Linux">
  <a href="https://discord.gg/ZtUPXBxYhN"><img src="https://img.shields.io/badge/Discord-Join-5865F2?logo=discord&logoColor=white" alt="FLYX Discord 참여"></a>
  <a href="https://enwove.ai/flyx/wechatqr"><img src="https://img.shields.io/badge/WeChat-Join%20Group-07C160?logo=wechat&logoColor=white" alt="WeChat 그룹 QR"></a>
</p>

<p align="center">
  <a href="../../README.md">English</a> ·
  <a href="README_zh.md">中文</a> ·
  <a href="README_ja.md">日本語</a> ·
  <b>한국어</b> ·
  <a href="README_es.md">Español</a> ·
  <a href="README_fr.md">Français</a> ·
  <a href="README_de.md">Deutsch</a>
</p>

---

<p align="center">
  <a href="#빠른-시작">빠른 시작</a> ·
  <a href="#성능">성능</a> ·
  <a href="../models.md">지원 모델</a> ·
  <a href="../server.md">CLI 및 API</a> ·
  <a href="../../llms.txt">llms.txt</a>
</p>

**FLYX**는 의존성 제로 로컬 LLM 추론 엔진과 CPU 렌더링 네이티브 데스크톱 콘솔(`flyx-ui`, 0 MiB VRAM / 약 14 MB RAM)을 함께 제공합니다. 빠른 추측 디코딩, 네이티브 롱 컨텍스트, GPU별 자동 튜닝을 제공하며 별도의 설정이 필요하지 않습니다. 지원하는 GGUF 모델을 변환 없이 그대로 실행하고 OpenAI 및 Anthropic 호환 API를 통해 네이티브 콘솔, 스크립트, 코딩 에이전트에 바로 연결할 수 있습니다.

## 뉴스

- **`v0.4.4`** — 모델이 GPU에 다 들어가지 않을 때 더 빠른 디코딩(모든 층이 함께 쓰는 하나의 전문가 캐시와 RAM 간 자리 교환, 들어가지 않는 밀집 층의 전송을 라운드에 고르게 분산), 응답 시간 기준 계획(`--workload auto|chat|agent|batch`), Mistral 5 Nano 256K, Gemma 4 NVFP4, 그리고 RTX 50 시리즈에서 GGUF K/I 양자화 모델의 프롬프트 처리 가속, 다른 프로그램의 사용량을 따라가는 GPU 메모리 예산, PDF 속 손상된 이미지로 서버가 종료될 수 있던 문제 수정, 여섯 모델의 새 [256K 벤치마크](../benchmarks.md).
- **`v0.4.3`** — Mistral 5(NemoChonk Nano·Flash: 텍스트, MTP, 비전), 브라우저 대시보드를 대체하는 네이티브 데스크톱 콘솔, 가용 메모리와 실측값으로 K/V 형식과 드래프터를 고르는 `--auto`, 모델과 드래프터가 GPU에 다 들어가지 않을 때 투기 디코딩 1.8–2.5배 가속, Gemma 4 가속, 선형층별 rank 및 4-bit LoRA, `logprobs`와 `/v1/score`, 더 작아진 Windows `.exe`(82.7 MB).
- **`v0.4.2`** — Nemotron-H MoE(`Nemotron-3-Nano-30B-A3B`, Cascade-3), CUDA에서 Gemma 4 E2B/E4B 지원, 4-bit `--kv nvfp4` K/V 캐시(Muse Glimmer 1.5 기본 적용, 표준 및 QSA 어텐션 옵션 지원), 보정된 최선 우선 DFlash2 드래프트 트리, 공유 프리앰블 세션, 8–16 GB GPU에서 Muse Q4_K 실행, Blackwell TMA / NVFP4 / 플래시 프리필 / 정규화 커널 대폭 가속, RTX 5070 Ti / 5090 튜닝 테이블 업데이트.
- **`v0.4.1`** — Muse Glimmer 1.5 30B(비전, DFlash2 및 2-bit StrataFlux), CUDA에서 Gemma 4 어시스턴트 및 Gemma 4 / gpt-oss / MoE 배치 디코딩 지원, 기본 FP8 K/V, 밀집 및 MoE 오프로드용 CPU Q4_K 패널 하이브리드, Qwen4 / Muse / Strata 커널 대폭 가속, RTX 5070 Ti / 5090 / 4090 / H100 / A100 검증 튜닝 테이블 추가.
- **`v0.4.0`** — Gemma 4, gpt-oss-20b/120b, Inkling-2 LoRA, 통합 페이징 오프로드 및 플래너, Qwen4/Blackwell 커널 대폭 가속, 시스템 텔레메트리 바, RTX 5060 / 5060 Ti / 5090 튜닝 테이블 업데이트.

<p align="center">
  <img src="../media/dashboard-light.png" width="900" alt="실시간 처리량, 롱 컨텍스트 세션, VRAM/RAM 사용량 및 최근 에이전트 요청을 표시하는 FLYX 네이티브 CPUI 데스크톱 콘솔 (flyx-ui)">
  <br><sub>네이티브 CPUI 데스크톱 콘솔 (<code>flyx-ui</code>, 0 MiB VRAM / 약 14 MB RAM): 모델 관리, 채팅, 실시간 처리량 및 메모리 분석, 원클릭 코딩 에이전트 연동.</sub>
</p>

## 주요 기능

- **최대 6× 빠른 생성** — 추측 디코딩(MTP, DFlash2, DSpark, 프롬프트 룩업)을 내장했습니다. RTX 5090에서 Qwen4-35B-A3B(`NVFP4 + DFlash2`)는 **712.1 tok/s**(H100 SXM에서 **625.6 tok/s**), Muse-Glimmer-1.5-30B(`UD-IQ2_M + DFlash2`)는 **405.6 tok/s**(16 GB RTX 5070 Ti에서 **228.4 tok/s**)에 이릅니다([성능](#성능)).
- **소비자용 PC에서 최대 1M 네이티브 컨텍스트** — 16 GB VRAM + 32 GB RAM에서 Inkling-2-Mini를 1M 컨텍스트로 실행합니다.
- **GPU별 사전 튜닝, 수동 플래그 불필요** — 23종의 NVIDIA GPU에 대한 실측 커널 튜닝 테이블을 내장하고 있으며, 가용 메모리를 기준으로 컨텍스트 길이, K/V 정밀도, GPU/RAM 배치를 자동 결정합니다. 오프로드 레이어 수, 배치 크기, 캐시 타입을 직접 맞출 필요가 없습니다.
- **설치 불필요, 의존성 제로** — CUDA 및 C++ 런타임이 정적으로 링크되어 있어 NVIDIA 드라이버(≥ 580)만 있으면 됩니다. CUDA Toolkit, Python, Docker가 필요 없습니다. 백엔드와 네이티브 `flyx-ui` 콘솔이 디스크 압축 해제 없이 정적으로 내장된 휴대용 단일 Windows `.exe`, Windows ZIP(`flyx.exe` + `flyx-ui.exe` + C/Python SDK), 또는 Linux tar.gz(`flyx` + `flyx-ui`)로 제공됩니다.
- **네이티브 CPUI 데스크톱 콘솔 및 터미널 모니터** — `flyx serve` 실행 시 네이티브 `flyx-ui` 콘솔(0 MiB VRAM / 약 14 MB RAM, 7개 언어 지원)이 자동으로 열리며, 단계별 안내와 함께 Hugging Face 또는 로컬 모델 검색·다운로드, 채팅(텍스트 및 이미지), 현지화된 API 문서 확인, 실시간 처리량·VRAM/RAM 분할·세션·요청·로그 모니터링을 제공합니다([모니터 가이드](../monitor.md)).
- **원클릭 코딩 에이전트 연동** — 도구 호출과 멀티턴 프롬프트 재사용을 지원하는 OpenAI(Chat Completions, Responses) 및 Anthropic Messages API를 제공합니다. **연동(Integration)** 탭에서 프로젝트 폴더를 선택해 **Claude Code** 또는 **Codex CLI**를 바로 실행할 수 있으며(Windows), **DeepSeek Harness, OpenCode, Pi**용 실행 명령도 원클릭 복사할 수 있습니다.
- **검증된 정확도** — 모든 GPU 커널을 `float64` 레퍼런스 구현과 대조 테스트합니다. 기본 FP8 K/V는 27B 모델에서 16-bit 대비 **KL 0.0009–0.0016** 이내를 유지하며, 추측 디코딩의 출력은 기본 디코딩과 **토큰 단위로 완전히 동일**합니다([수치 규격](../design/numerics.md)).

## 성능

GPU별 튜닝 테이블을 적용해 5종의 GPU에서 검증한 디코딩 속도(토큰/초, `v0.4.1`, greedy, FP8 K/V)입니다. **기본**은 드래프터 없이 디코딩한 값이고, **DFlash2**는 추측 디코딩을 켠 값이며 괄호 안은 같은 프롬프트 세트에서 기본 디코딩 대비 속도 향상 배수입니다.

**Qwen4-35B-A3B (`NVFP4`) + DFlash2** — Linux GPU는 `code_short`(4개 프롬프트), 16 GB RTX 5070 Ti(Windows 11)는 `all3`(혼합 프롬프트 3개 × 256토큰).

| GPU | 양자화 | 기본 | 추측 · DFlash2 |
|---|---|---:|---:|
| **RTX 5090** (32 GB) | `NVFP4` | 279.6 *(chat)* | **712.1** *(code, `auto`; `w7` 720.2)* |
| **H100 SXM** (80 GB) | `NVFP4` | 216.5 *(code)* | **625.6** (2.89×) |
| **RTX 4090** (24 GB) | `NVFP4` | 178.2 *(chat)* | **530.3** *(code, `auto`)* |
| **A100 PCIe** (40 GB) | `NVFP4` | 132.3 *(code)* | **324.4** (2.45×) |
| **RTX 5070 Ti** (16 GB) | `NVFP4` | 146.4 *(all3)* | **255.3** (1.74×) |

**Muse-Glimmer-1.5-30B (`UD-IQ2_M`) + DFlash2** — `chat_short`(4개), `code_short`(4개), 롱 컨텍스트(`Long4K` 약 3.2K 입력 토큰 또는 32K 2-bit StrataFlux `--ctx 32768 --kv-method strata`).

| GPU | 양자화 | 기본 | DFlash2 · 채팅 | DFlash2 · 코드 | DFlash2 · 장문 / 32K Strata |
|---|---|---:|---:|---:|---:|
| **RTX 5090** (32 GB) | `UD-IQ2_M` | 112.7 | — | **405.6** | **206.9** *(4K)* |
| **H100 SXM** (80 GB) | `UD-IQ2_M` | 103.9 | **182.3** (1.76×) | **293.3** (2.82×) | **151.9** *(32K Strata, 1.60×)* |
| **RTX 4090** (24 GB) | `UD-IQ2_M` | 66.6 | — | **255.0** | **129.3** *(4K)* |
| **RTX 5070 Ti** (16 GB) | `UD-IQ2_M` | 59.2 | **112.9** (1.91×) | **228.4** (3.90×) | **117.6** *(32K Strata, 2.06×)* |
| **A100 PCIe** (40 GB) | `UD-IQ2_M` | 62.4 | **107.0** (1.72×) | **172.7** (2.79×) | **92.8** *(32K Strata, 1.56×)* |

<sub>**×**는 같은 프롬프트 세트에서 기본 디코딩 대비 속도 향상 배수이며 반올림 전 속도로 계산했습니다. Muse 표의 **기본** 열은 `chat_short` 기준입니다(`code_short` 및 32K Strata 기본 기준값은 [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041) 참고). `—`는 이번 측정에서 제외된 항목입니다. 모든 추측 디코딩 실행이 기본 디코딩과 **토큰 단위로 완전히 일치**했습니다(Gate 4 100% 일치). RTX 5070 Ti만 네이티브 Windows 11이고 나머지는 Linux입니다.</sub>

<sub>**추가 측정:** Muse `INT4-Q4_K` + DFlash2는 RTX 5090의 `chat_short`에서 **199.6 tok/s**(기본: 93.4, 2.14×), A100 PCIe의 `code_short`에서 **176.5 tok/s**(`chat_short` 107.9 vs 기본 62.6, 1.72×)입니다. 이전 **Qwen3.8-27B**(RTX 5090 최대 **565.5 tok/s**, 6.03×; W4A4 프리필 **15,496 tok/s**) 및 **Inkling-2-Mini**(DSpark **438.9 tok/s**) 결과와 전체 `v0.4.1` 하드웨어·드라이버·재현 명령어는 [v0.4.1 benchmarks](https://github.com/enwove/flyx/blob/eb4de268d6a1728b4927cf74af9bf508095a97e5/docs/benchmarks.md#6-muse-glimmer-15-30b-and-qwen4-35b-a3b-on-five-gpus-v041)를 참고하세요.</sub>

## 빠른 시작

### 1. 다운로드 후 바로 실행 (권장)

[GitHub Releases](https://github.com/enwove/flyx/releases)에서 최신 버전을 다운로드하세요. NVIDIA 드라이버(≥ 580)만 있으면 됩니다:

- **Windows:** 단일 `.exe`(`flyx-0.4.4-windows-x86_64-cuda13.exe` — 두 백엔드와 네이티브 `flyx-ui` 콘솔을 디스크 압축 해제 없이 직접 내장)를 더블클릭하면 `flyx serve`가 시작되고 네이티브 콘솔이 자동으로 열립니다(`8080` 포트가 사용 중이면 다른 빈 포트를 자동 선택). 또는 ZIP(`flyx-0.4.4-windows-x86_64-cuda13.zip`, `bin\flyx.exe`, `bin\flyx-ui.exe` 및 C/Python 바인딩 포함)을 풀어 `.\bin\flyx.exe serve`를 실행할 수 있습니다.
- **Linux / WSL2:** 압축을 풀고 다음을 실행합니다:

```sh
./bin/flyx serve
# 또는 Hugging Face GGUF를 표준 HF 캐시로 직접 불러와 실행:
./bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL
```

더 실행해 보세요. DSpark 드래프터와 비전 프로젝터는 모델과 함께 다운로드됩니다:

```sh
# Muse Glimmer 1.5 30B (2-bit UD-IQ2_M은 16 GB VRAM에 적재 가능)
flyx serve unsloth/Muse-Glimmer-1.5-30B-GGUF:UD-IQ2_M
# Inkling-2-Mini (DSpark 자동 연결)
flyx serve unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS
# 이미지에 대해 질문하기
flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --image photo.png --chat -p "Describe the image."
```

`flyx-ui` 콘솔의 **모델(Model)** 탭에서 모델을 선택하거나 다운로드한 뒤, **연동(Integration)** 탭에서 **Claude Code / Codex**를 바로 실행하거나 다른 에이전트 명령을 복사하세요.

| 클라이언트 / 엔드포인트 | 기본 URL |
|---|---|
| OpenAI SDK (Chat Completions, Responses, Completions) | `http://127.0.0.1:8080/v1` |
| Anthropic SDK 및 Claude Code (`ANTHROPIC_BASE_URL`) | `http://127.0.0.1:8080` |
| 네이티브 콘솔 (`flyx-ui`) | `flyx serve`로 자동 실행 (또는 `flyx ui --url http://127.0.0.1:8080`) |
| 텔레메트리 JSON (`flyx monitor`) | `http://127.0.0.1:8080/v1/telemetry` |

<details>
<summary><b>소스에서 빌드</b> (CUDA 13, CMake 3.24+, Ninja, g++ 11+ / MSVC 2022)</summary>

```sh
cmake --preset dev && cmake --build --preset dev    # 출력 위치: ~/flyx-build/bin

# Hugging Face 이름으로 직접 실행 또는 서빙
~/flyx-build/bin/flyx run unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --chat -p "GPU에 대한 짧은 시를 써 주세요."
~/flyx-build/bin/flyx serve unsloth/Qwen3.8-27B-GGUF:UD-Q4_K_XL --port 8080
```

> **WSL2 참고:** 빌드 디렉토리와 모델 파일은 Linux 파일시스템(`~/models`, `~/flyx-build`)에 두세요. `/mnt/<drive>` 경로에서는 모델 로딩 속도가 크게 느려집니다.

</details>

<details>
<summary><b>Python SDK 및 curl 예제</b></summary>

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"messages": [{"role": "user", "content": "안녕하세요!"}]}'
```

```python
import flyx

eng = flyx.Engine("~/models/Qwen3.8-27B-UD-Q4_K_XL.gguf", lib="~/flyx-build/bin/libflyx.so")
reply = eng.session().chat_full(
    [{"role": "user", "content": "프랑스의 수도는 어디인가요?"}],
    enable_thinking=False,
    max_new_tokens=64,
)
print(reply["content"])
```

</details>

## 지원 모델 및 하드웨어

| 항목 | 지원 범위 | 참고 |
|---|---|---|
| 아키텍처 | Qwen3.5 / Qwen3.8 (`qwen35`), Qwen4Exp (`qwen4exp`, `qwen4`, `qwen4moe`, `qwen4_moe`, `qwen4dense`, `qwen4_dense`, 텍스트와 비전), Muse Glimmer 1.5 (`muse-glimmer`, 30B 밀집, 텍스트와 비전, DFlash2 및 2-bit StrataFlux), Qwen3 (`qwen3`), Inkling-2-Mini (`inkling2_loop`, 희소 MoE), gpt-oss-20b / 120b (`gpt-oss`, 희소 MoE, GGUF), Gemma 4 31B / 12B, 26B-A4B (희소 MoE), E2B / E4B (`gemma4`, GGUF 및 `.flyx`; 전용 어시스턴트를 MTP 드래프터로 사용), Llama (MiniCPM5-1B) | Llama는 `.flyx`만 지원; Gemma 4는 CUDA에서 12B, 31B, 26B-A4B 및 해당 어시스턴트 지원; E2B / E4B는 현재 CPU 레퍼런스만 ([자세히](../models.md#gemma-4-on-cuda)) |
| 추측 드래프터 | MTP, DFlash2, DFlash, DSpark, DSpine, EAGLE-4, 프롬프트 룩업 | MTP와 DSpark는 자동으로 연결됩니다. DFlash2, DFlash, DSpine, EAGLE-4는 별도 파일입니다(`--drafter-file` 또는 `flyx-ui`의 **Draft with it**) |
| 비전 | `mmproj` 프로젝터를 통한 이미지 입력(모델의 Hub 저장소에서 자동으로 가져옴) | Qwen3.5 / Qwen3.8 / Qwen4Exp / Muse Glimmer 1.5 / Inkling-2-Mini |
| 모델 형식 | GGUF (`F32`, `F16`, `BF16`, `Q4_0–Q8_0`, `Q2_K–Q6_K`, `IQ1–IQ4`, `MXFP4`, `Q2_0`, GGML NVFP4); `.flyx` (BF16, NVFP4; 포맷 2는 타깃 모델의 LoRA 어댑터인 V-LoRA를 병합 없이 실행 가능) | 분할 GGUF 파일은 모두 같은 폴더에 둡니다. |
| GPU | RTX 30 / 40 / 50 시리즈, L4, L40S, A100, H100 (`sm_80`–`sm_120`; Linux 릴리스는 `sm_100` 포함) | 프로세스당 단일 GPU (`CUDA_VISIBLE_DEVICES`); 드라이버 ≥ 580 |
| 플랫폼 | Windows (네이티브 MSVC), Linux, WSL2 | Windows는 단일 `.exe` (`flyx-ui` 내장) / ZIP (`flyx.exe` + `flyx-ui.exe`) / wheel; Linux는 tar.gz (`flyx` + `flyx-ui`) / `manylinux` wheel |

## 문서

AI 에이전트는 [llms.txt](../../llms.txt)부터 확인하세요.

- **사용 및 연동:** [docs/server.md](../server.md) · [docs/models.md](../models.md) · [docs/monitor.md](../monitor.md) · [docs/benchmarks.md](../benchmarks.md)
- **빌드 및 테스트:** [docs/building.md](../building.md) · [docs/testing.md](../testing.md)
- **설계 및 규격:** [docs/design/architecture.md](../design/architecture.md) · [docs/design/numerics.md](../design/numerics.md) · [docs/design/gguf.md](../design/gguf.md) · [docs/design/tree-verification.md](../design/tree-verification.md)
- **기여 및 거버넌스:** [AGENTS.md](../../AGENTS.md) · [CONTRIBUTING.md](../../CONTRIBUTING.md) · [SECURITY.md](../../SECURITY.md) · [docs/prior-art.md](../prior-art.md)

## 문의하기

- **Discord:** [FLYX Discord 참여](https://discord.gg/ZtUPXBxYhN)
- **WeChat:** [WeChat 그룹 QR 코드 보기](https://enwove.ai/flyx/wechatqr)
- **이슈 및 피드백:** [GitHub Issues](https://github.com/enwove/flyx/issues)

협업 및 파트너십 문의는 [contact@enwove.ai](mailto:contact@enwove.ai)로 연락해 주세요.

## 라이선스

Apache-2.0. 서드파티 고지는 [NOTICE](../../NOTICE)와 [docs/prior-art.md](../prior-art.md)에 명시되어 있습니다.
