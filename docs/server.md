# CLI, HTTP Server, and APIs

Single reference for the `flyx` CLI, `flyx serve` HTTP endpoints, environment variables, `--backend-opt` keys, and the C / Python APIs. `flyx-server` (symlink in Linux releases) aliases `flyx serve`.

---

## 1. CLI Subcommands

| Command | Synopsis | Description |
|---|---|---|
| `serve` | `flyx serve [MODEL] [serve-opts] [engine-opts]` | Start OpenAI + Anthropic HTTP API server and dashboard. Without `MODEL`, restores the last served model (`~/.config/flyx/serve.json` or `%APPDATA%\flyx\serve.json`), or starts unloaded (HTTP 503 until loaded via `/v1/load` or dashboard). |
| `run` | `flyx run MODEL (-p TEXT \| -f FILE) [--image FILE]... [--chat] [--no-think] [-n N] [opts]` | Single-shot generation. Use `-f FILE` for prompts > 128 KB; `--image` attaches local images (implies `--chat`). |
| `chat` | `flyx chat MODEL [opts]` | Interactive multi-turn terminal chat. |
| `bench` | `flyx bench MODEL [-n N] [--prompts FILE.jsonl] [--json [FILE]] [--strict] [opts]` | Benchmark decode `tok/s`, tokens/round, and GPU telemetry across 3 fixed prompts, or across a prompt set (`--prompts`). `--json` emits one JSON record on stdout, or into `FILE`. Loads elastically by default (reporting adjustments on `stderr` and in `load_adjustments`); pass `--strict` to refuse elastic load adjustments. |
| `tokenize` | `flyx tokenize MODEL "TEXT"` | Print token IDs for `TEXT`. |
| `template` | `flyx template MODEL MESSAGES.json [--no-think] [--chat-template-kwargs JSON]` | Render a JSON message array through the model's chat template. |
| `pack` | `flyx pack MODEL -o FILE.flyx [--drafter-file F]... [--no-auto-drafters] [--mmproj F] [--shard F]... [--recommended FILE]` | Pack a GGUF (a path or `org/name:QUANT`, with the files `--shard` names beside it) with its drafters (the repository's MTP file and DSpark drafter unless `--no-auto-drafters`, plus each `--drafter-file`), an optional vision projector and its measured settings into one `.flyx` file (format 2); the GGML blocks are kept byte for byte ([models](models.md#packing-a-gguf-with-its-drafters)). |
| `monitor` | `flyx monitor [URL] [--key KEY] [--interval S] [--once [--for S]]` | Read-only terminal monitor polling `GET /v1/telemetry` (default `http://127.0.0.1:8080`; `http://` URLs only). |
| `--version` | `flyx --version` | Print `flyx X.Y.Z` (also `server.version` in `GET /v1/telemetry`). `--help` after any command prints its usage on stdout with status 0; an option the command does not know is named in one line, status 2. |

---

## 2. Engine Flags (`serve`, `run`, `chat`, `bench`)

All commands that load a model share the parser in `apps/common/engine_flags.cpp`.

| Flag | Values | Default | Behavior |
|---|---|---|---|
| `--ctx` | `N` (`1..16777216`) \| `max` | `8192` (CLI) / `max` (`serve`) | Tokens per session. `serve` defaults to `max`: the longest context that fits on this machine up to the model's trained context (or `262144` if unnamed), offloading weights to host RAM when needed (unless pinned by `--gpu-experts` / `--gpu-layers`) so `--ctx max` is never shorter than an explicit `--ctx N` that succeeds with offloading. CLI defaults to `8192` (shrinking down to `4096` if VRAM is tight, keeping weights resident when they fit). A context cut by memory is logged with which memory cut it and what would give more (other programs' share of the GPU, `--kv-ram`), as a warning under 32,768 tokens. An explicit `--ctx N` that cannot fit fails fast—before opening weights when GPU-only K/V exceeds VRAM even with offloading, or without VRAM retry loops when host RAM caps tiered K/V—naming the missing GPU or host memory and the maximum supported context; a session's fixed state stays on the GPU whatever host RAM there is, so a load can be refused with RAM to spare. |
| `--prefill-chunk` | `N` (≥ 1) | `1024` to `4096` by free GPU memory | Prompt rows per prefill pass. Buffers are shared across all sessions. Without `--prefill-chunk`, the load widens passes into remaining GPU memory up to 4,096 rows once it has reserved room for full-context sessions: for a fully resident model, up to `--sessions N` or the default cap of 8 (whichever fits), so non-offloading servers keep their default `full_context_sessions`; for a model with mapped offloaded experts, `--sessions N` or 2 without it, trading extra resident sessions for a faster first request (RTX 5070 Ti, 71 of 128 experts per layer: NVFP4's town prompt 1,336 → 856 ms with 4,096-row passes where 1,024-row ones left room for 5 full-context sessions, now 2; Q2_K_XL fully resident keeps 8 and widens to 4,096, 948 → 780 ms). The tokens are the automatic size's (a pass's last rows end where its passes would). See `--sessions`. |
| `--kv` | `fp8` \| `16` | `16` where 32 GB of GPU memory remain after the weights and on Llama models, else `fp8` | Target KV cache dtype: `fp8` (`e4m3` + per-position/head float32 scale, half memory/bandwidth) or `16` (FP16). Llama models (MiniCPM5-1B) default to `16`: FP8 moved their next-token distributions visibly. |
| `--kv-ram` | `GB` \| `auto` | `auto` | Pinned host RAM budget for KV positions beyond GPU capacity. `auto` takes pinnable host RAM (excluding Linux `max(CmaTotal, CmaFree)` and capped to per-level cgroup v2 non-file headroom—excluding reclaimable file cache and `slab_reclaimable` from usage—plus cgroup-scoped `kernel_reclaimable` warm `cuMemCreate(HOST)` driver-pool pages when pinned memory is charged to `memory.stat` `kernel`) minus `--ram-reserve` (measured per-machine `host_keep`, scaled for observed pinning overhead). Non-`cuMemCreate(HOST)` allocations (host checkpoints, `pageable_kv`, `cpu_ref`, and `--host-cache` snapshots) are bounded separately by pageable cgroup headroom without driver-pool credit. `0` disables host KV offload. |
| `--kv-gpu` | `N` (≥ 0) | auto (max that fits) | Cap on KV positions kept on GPU; overflow goes to host RAM. |
| `--vram-reserve` | `GB` \| `auto` | `auto` | GPU VRAM kept free outside FLYX's ledger. `auto` keeps `max(384 MiB, total/40)` (`832 MiB` min on WSL2). Set `0` on a dedicated/headless Linux GPU to let FLYX use all available VRAM; backends report their own minimum floor (`256 MiB` on native Windows CUDA for WDDM, `0` on Linux/WSL2). |
| `--ple` | `auto`, `gpu`, `host`, `disk`, `hybrid` | `auto` | Placement of the packed PLE embedding table on models that use it. `auto` takes the GPU where the table fits beside the weights and the context's K/V, else host memory where it fits in the available RAM, less `--ram-reserve` and the host storage of weights offloaded from the GPU, else `hybrid` (with `--ple-hot-mb` above zero) or `disk`. `disk` and `hybrid` read 4 KiB coalesced pages via unbuffered direct I/O (bypassing the OS page cache where supported, with automatic fallback to buffered positioned reads) and do not poll idle drives in the background. Host storage the table takes counts against the room for offloaded weights. The CPU reference uses resident memory for the GPU tier. |
| `--ple-hot-mb` | MiB | 64 | Capacity for packed rows and 8-way set-associative CLOCK cache bookkeeping in the hybrid tier. Zero uses disk directly. |
| `--ram-reserve` | `GB` \| `auto` | `auto` | Host RAM kept free outside `--kv-ram`. `auto` computes a measured per-machine reserve (`watermark_headroom + exec_working_set + measured_extra`, or `load_runtime_growth` on a cold first load, persisted under `FLYX_STRATA_PROFILE_DIR` as `host-keep-*.txt`, [host_keep](design/weight-offload.md)) instead of a fixed RAM fraction. Set `0` on a dedicated VM/host to let FLYX use all available pinnable RAM. |
| `--kv-copy-gpu` | `N` (≥ 0) | auto (max that fits) | With host KV, max layers keeping their StrataFlux low-bit summary copy on GPU; remaining layers keep copies in host RAM and stage ahead. |
| `--kv-method` | `auto[:BITS]` \| `exact` \| `strata[:BITS]` | `auto` (`BITS=2`) | Decode KV read mode. `BITS` in `2..4` (default `2`). `auto` reads the exact prefix before its Strata switch, then uses StrataFlux. By default the load chooses one switch, the same for every session it makes: the backend's recommendation for the session's placement with the copy, its real GPU part counted (drafters, fixed state, stagings). Without measurements CUDA recommends the GPU part, at least the first 4,096 positions, and no later than the target-only estimate the open is given (its K/V that fits beside the target's weights); a session read exactly with every position on the GPU keeps that. CUDA also measures, once a load: one attention layer of each shape, exact against the copy, at a few depths before that switch, at plain decoding's and the widest drafter's rows, aiming at 150 ms and starting nothing past 250 ms, one budget for the whole load (the record's lookup, every retry and reopen of the model) on the engine's clock. A synchronous driver call already running when it passes can overrun it, but a call that ends past it is not used and writes no record. A measurement only moves the switch earlier: to the first depth where the copy makes every drafter round more than 10% faster, and only where no round, plain decoding's included, is more than 10% slower there or at any depth measured up to the switch it replaces (`strata_profile`). A session wholly on the GPU takes the copy only where that costs it no position on the GPU and the load's second session does no worse. Placements that keep K/V in pageable memory, and rounds not timed at load, are not measured; wherever rounds will read the copy and no measurement launched its kernels (no round timed, the switch at its floor, no depth worth measuring, a measurement from the user's cache), their modules are still loaded with the model, the kernels captured and not run, and not in the first request that reads the copy (CUDA loads a module at its first use). So are the kernels of every round the load plans, from the graphs it captures to size them. A complete measurement is kept in the user's cache for the next load of the same GPU, driver, link, model files and placement (`FLYX_STRATA_PROFILE_DIR`). A checkpoint taken under one switch restores into a load of another only below both. The load's log says which switch and why, and what reading the K/V exactly over the bus costs a round where any position before the switch is past the GPU's part. `--backend-opt strata_from=N` or `--kv-gpu N` sets the switch. `exact` reads every position exactly. `strata` uses StrataFlux throughout. A file with a DV drafter, or a Qwen3 or Llama model with a DSpark drafter (in its file or `--drafter-file`), reads exactly under `auto`, drafting or not. Their trees read every position, so naming the drafter preserves the target's output. Under `auto`, EAGLE-4 uses draft trees when the target's switch leaves the whole context exact. Otherwise it uses chains. `strata` with DV drafting or draft trees is refused, and keeps a DSpark or EAGLE-4 drafter to chains. |
| `--backend` | `cuda` \| `cpu_ref` | the build's (`cuda`; `cpu_ref` in a build without it) | Backend shared library to load. A CUDA backend that cannot run here (no GPU, compute capability below 8.0, an old driver) is an error, not the float64 reference in its place; `--backend cpu_ref` asks for it. Select GPU with `CUDA_VISIBLE_DEVICES`. |
| `--gpu-experts` | `N` | elastic | Set the average resident expert budget per physical sparse layer. The CUDA backend ranks expert weights across layers and keeps the remaining weights in host RAM, where the GPU's kernels read them (every split the same tokens). Zero keeps none resident and reads them all there. The CPU path (`expert_path=cpu`, `auto` where it measures faster, or `expert_direct=0`), or a driver or pinned budget that cannot map the pages, computes cold experts on the CPU; outside q8x its arithmetic makes the tokens depend on the split, and the load then says so and why. |
| `--gpu-layers` | `N` | elastic | Keep N dense target layers resident. Later attention, GDN and MLP projection weights stream from pinned RAM through two VRAM slots. |
| `--joint-fit` | `auto` \| `on` \| `off` | `auto` | Engine policy for fitting expert residency and session K/V together at load ([the joint fit](design/weight-offload.md)). `auto` and `off` keep the elastic fit's split (and AUTO's switch; per-request plans serve long requests); `on` runs the joint fit, whose placement freezes another AUTO switch than the elastic load's. |
| `--plan-switch` | `auto` \| `on` \| `off` | `auto` | Engine policy for per-request residency and session-placement switching at request boundaries ([per-request plans](design/weight-offload.md#per-request-plans)). `auto` and `on` switch where applicable (mapped experts, no `--gpu-experts`, `--kv-gpu` or `--kv-copy-gpu`); `off` keeps the load's plan throughout. |
| `--backend-opt` | `K=V` (repeatable) | none | Backend-specific option (also `FLYX_BACKEND_OPTIONS=K=V,...`). Unknown keys fail load. |
| `--drafter` | `mtp` \| `dflash2` \| `dflash` \| `dspark` \| `dspine` \| `eagle4` \| `dv` \| `all` \| `none` | auto | Active drafters. Default enables all `--drafter-file` drafters plus the model's embedded MTP (or embedded block drafter: DFlash2, DFlash, DSpark or DSpine); an EAGLE-4 drafter takes MTP's place, so under the default and `all` MTP does not draft beside it (name `mtp` to draft with MTP instead). Multiple active drafters are selected dynamically per round. A DV drafter (in a DV `.flyx` file, [DV](design/dv.md)) drafts only when named (`dv` or `all`): its warm-up, its trees of 15 and of the file's width, plain decoding and lookup rounds are then chosen every round. |
| `--drafter-file` | `PATH` \| `HF_REPO` (repeatable) | none | Sidecar MTP GGUF (`MTP/mtp-*.gguf`), or a block drafter: DFlash2 (`.flyx`, HF repo directory, or a `general.architecture=dflash` GGUF), z-lab's DFlash (`.flyx` or HF repo directory, e.g. `z-lab/Qwen3-8B-DFlash-b16`), DSpark (DeepSpec's `.flyx` or HF repo directory, e.g. `deepseek-ai/dspark_qwen3_8b_block7` beside Qwen3-8B; llama.cpp's DSpark GGUF, `dspark-*.gguf`, beside an Inkling-2 model), Tencent's DSpine (`.flyx` or HF repo directory, e.g. `tencent/Qwen3-8B-DSpine-b16` beside Qwen3-8B) or EAGLE-4 (`.flyx` or HF repo directory, e.g. `EAGLE-Corp/Qwen3.8-27B-EAGLE4` beside Qwen3.8-27B, in MTP's place): one of DFlash2's block, DSpine or EAGLE-4 a model, and llama.cpp's DSpark beside it. |
| `--shard` (`--ple-file`) | `PATH[,PATH...]` (repeatable) | none | More files of a GGUF model, as llama.cpp's `--shard` takes them ([models](models.md#a-ggufs-files-in-other-places---shard)): one of a split's numbered files from another directory (the same file name), or an extra shard whose tensors join the model's, such as llama.cpp's PLE-only GGUF (`convert_hf_to_gguf.py --ple-only`) beside the PLE-less one (`--no-ple`), so that one table file serves several quantizations. An extra file of one tensor replaces the model's tensor of that name, and a numbered split holding only that tensor is skipped or may be absent (the split's declared tensor count then has to add up). llama.cpp's `--ple` alias is `--ple-file` here: `--ple` is the n-gram table's placement, which applies to a table from such a file as to any. The command line's model takes them; a model loaded from the page takes the page's (`"shards"` of `POST /v1/load`). |
| `--lora` | `DIR` \| `HF` | none | A LoRA adapter as Hugging Face PEFT saves it (`adapter_config.json` and `adapter_model.safetensors`): its folder, or a Hub repository (`org/name`, `org/name:FOLDER` for one in a folder of it, `@REV`), run unmerged beside the model's linears in every pass (a Hub adapter whose `adapter_config.json` is listed past 16 MiB, what a load reads, is refused before either file is fetched; any rank; Llama, Qwen3 and Qwen3.5/3.8: attention, MLP and gated delta net linears; GGUF block weights included). The command line's model takes it; a model loaded from the page takes the page's (`"lora"` of `POST /v1/load`). |
| `--mmproj` | `PATH` | auto (HF Hub) / none (local) | Multimodal vision projector GGUF (`mmproj-*.gguf`, e.g., `mmproj-BF16.gguf`) paired with the model file. Auto-fetched from Hugging Face Hub repos when available, for the architectures this build reads vision for (`qwen35`, `qwen4exp` and `inkling2_loop`), unless `--no-vision` is set. |
| `--no-vision` | flag | off | Disable loading any vision encoder / `mmproj` projector even if available. |
| `--vision-offload` | flag | on (`disk`) | Shorthand for `--vision-device disk`: offload vision weights to an auto-deleted temp file on disk (0 VRAM, 0 locked host RAM) and stream via OS page cache into GPU staging. |
| `--vision-device` | `disk` \| `host` \| `gpu` \| `auto` | `disk` | Where vision encoder weights live (`disk`: auto-deleted temp file, 0 VRAM & 0 locked host RAM so host KV budget is untouched, 3-stage streamed with bit-identical outputs; `host`: pinned host RAM, 0 VRAM; `gpu`: resident on GPU; `auto`: GPU when >= 8 GB VRAM remain free after weights, else `disk`). |
| `--vision-quant` | `q8` \| `exact` \| `nvfp4` | `q8` | On-the-fly quantization of floating-point vision linear weights (`q8`: Q8_0 ~46% smaller; `exact`: keep file precision; `nvfp4`: ~70% smaller; pre-quantized GGML `mmproj` files stay packed). |
| `--vision-max-tokens` | `N` (`16..max_ctx`) | auto | Cap merged visual tokens per image across CLI, OpenAI, Responses, and Anthropic endpoints. |
| `--width` | `N` (`0..64`) | adaptive | Pin model drafter width (up to drafter max). Prompt lookup still runs unless `--no-lookup`, but not beside a DV drafter: its widest tree of at most `N` drafts then runs every round. |
| `--cycle` | `I,J,...` | off | Measurements and tests: launch these rounds in turn (indices into the rounds `-v` lists), no lookup round, instead of the controller's choice. An index past the rounds fails the load. |
| `--no-spec` | flag | off | Disable all speculative decoding (drafters + lookup). |
| `--no-lookup` | flag | off | Disable prompt-lookup rounds (15 drafts, wider with the `wide` backend option) on repeated text. |
| `--draft-trees` | flag | off (on with a DSpark drafter on a Qwen3 or Llama target, or an EAGLE-4 drafter) | Enable best-first draft trees (DFlash2, DSpark, EAGLE-4) alongside chains, chosen per round by measured cost and acceptance (also `FLYX_DRAFT_TREES=1`). |
| `--no-draft-trees` | flag | off | Chains only, even with a DSpark or EAGLE-4 drafter (also `FLYX_DRAFT_TREES=0`). |
| `--activations` | `exact` \| `nvfp4` | format default | `exact` forces per-format exact activation rounding (`bf16`/`fp16`) everywhere; `nvfp4` forces NVFP4 prefill inputs on NVFP4 weights even if the file declares bf16 (requires `sm_120a` and `K % 128 == 0`). |
| `--chat-template` | `FILE` | model's template | Override model Jinja chat template from file. |
| `-v` | flag | off | Verbose logging (memory budget bill, load timings, per-request metrics, each CUDA round graph a session keeps and the size it is counted at, and as a session ends its rounds from a graph and without one). |

### Sampling & CLI-Specific Flags

| Flag | Commands | Values / Range | Default | Behavior |
|---|---|---|---|---|
| `--sampling-profile` | chat/serve | `thinking`, `thinking_coding` | `thinking` | Selects the preset used when thinking is enabled. |
| `--temperature` | all | `0..100` | `0` (`run`/`bench`) / model (`chat`/`serve`) | Sampling temperature (`0` = greedy). |
| `--top-p` | all | `0..1` | `1` (`run`/`bench`) / model (`chat`/`serve`) | Nucleus cutoff (`0` or `1` = off). |
| `--top-k` | all | `≥ 0` | `0` (`run`/`bench`) / model (`chat`/`serve`) | Top-k cutoff (`0` = off). |
| `--presence-penalty` | all | `-2..2` | `0` (`run`/`bench`) / model (`chat`/`serve`) | One-time logit penalty for tokens already in reply. |
| `--frequency-penalty` | all | `-2..2` | `0` (`run`/`bench`) / model (`chat`/`serve`) | Per-occurrence logit penalty for tokens in reply. |
| `--seed` | CLI only | `uint64` | `0` (random) | Seed for position-keyed Gumbel-max sampling. |
| `--accept-min-p` | CLI only | `0..1` | `0` (off) | Lossy relaxed draft acceptance: accept draft with prob ≥ `P * p_max`. |
| `--accept-typical` | CLI only | `0..1` | `0` (off) | Lossy relaxed draft acceptance: accept draft with prob ≥ `min(E, sqrt(E) * exp(-H))`. |
| `-p TEXT` / `-f FILE` | `run` | string / path | — | Prompt text or file path. |
| `--image FILE` | `run` | path (repeatable) | none | Attach one or more local image files (PNG, JPEG, BMP, GIF, TGA) to the prompt (implies `--chat`; requires a loaded vision encoder via `--mmproj` or Hub auto-fetch). |
| `--chat` | `run` | flag | off | Wrap prompt as a single user message through the chat template. |
| `--chat-template-kwargs JSON` | `run --chat`, `chat`, `template`, `serve` | JSON object | `{}` | Default variables for the loaded template, e.g. `'{"preserve_thinking":true,"reasoning_effort":"medium"}'`. Use a JSON boolean for `enable_thinking`. The renderer supplies `messages`, `tools`, `add_generation_prompt` and the model's own tokens. |
| `--no-think` | `run`, `chat`, `template`, `serve` | flag | off | Disable thinking block by default (`enable_thinking=false`; a template that reads a thinking effort instead, Inkling-2's, is given its `reasoning_effort` `none`, and the reply is held to no thinking section); `bench` always runs without it. |
| `-n N` | `run`, `chat`, `bench` | `≥ 0` | `256` | Maximum new tokens to generate; `0`: the model's own limit if its file has one (`generation.max_new_tokens`, from `generation_config.json`), else up to the end of the context. |
| `--ignore-eos` | `run` | flag | off | Continue past EOS tokens until `-n` or context limit (`bench` always does). |
| `--json [FILE]` | `bench` | flag, or path | off | Emit structured JSON benchmark output on stdout, or into `FILE` when the next argument is not an option. |
| `--rounds FILE` | `run` | path | — | Write one JSONL record per decode round (`position`, `tokens`, `drafts`, `accepted`, and `prob`/`margin` when the drafter reports per-draft confidence). |
| `--prompts FILE` | `bench` | path | — | A prompt set, one JSON object a line (`{"question": ...}`, `{"messages": [...]}` or `{"ids": [...]}`, the prompt as tokens), each prompt in a fresh session to its end token (`-n` defaults to 512 for a prompt set); `--json` then records every prompt's tokens and every round (for `tests/e2e/check_dv.py`). |
| `--suffix S` | `bench --prompts` | string | none | Text after each question (`\n` in `S` a newline, `\\` a backslash, any other backslash itself). |
| `--limit N` | `bench --prompts` | `≥ 0` | all | Run the set's first `N` prompts. |
| `--strict` | `bench` | flag | off | Refuse elastic VRAM load adjustments: fail load instead of stepping down drafters, vision placement, or prefill chunk size. Without `--strict`, `flyx bench` prints any elastic load adjustments to `stderr` and lists them in `--json`'s `load_adjustments`. |

---

## 3. Server Flags (`flyx serve`)

`--chat-template-kwargs` applies to Chat Completions, Responses, Anthropic Messages, and Anthropic token counts.
`--no-think` overrides the startup object's `enable_thinking` in either flag order. Explicit request fields
(such as `reasoning_effort`, `reasoning.effort`, or Anthropic `thinking` and `output_config.effort`) override the
corresponding defaults. The request's `chat_template_kwargs` object overrides individual keys last. Other defaults
carry through. A startup `reasoning_effort` of `"none"` disables thinking unless overridden. When the resolved
mode conflicts with the startup effort, the template uses its own effort for that mode. An effort set by the
request is preserved. Each template determines which variables it reads.

In Windows PowerShell 5.1, escape the double quotes inside the single-quoted argument when launching a native
executable, for example `--chat-template-kwargs '{\"preserve_thinking\":true,\"reasoning_effort\":\"medium\"}'`.

To connect from another device, open **Server settings → Serve on local network** in the dashboard. Close flyx and launch it again, then copy an **Active API address** into the other device's client. Choose the address on the network the devices share. If the PC's firewall prompts, allow access on the intended network.

The switch saves `lan_access` in `serve.json`. It takes effect on the next launch of `flyx.exe` or `flyx serve`. Turning it off and restarting restores loopback-only access. Until restart, the dashboard shows the current listener and any pending change. An explicit `--host` overrides the preference and locks the switch for that launch. Devices that can reach the port can use inference. Set `FLYX_API_KEY` or pass `--api-key KEY` to require authentication.

| Flag | Values | Default | Behavior |
|---|---|---|---|
| `--host` | IP / hostname | saved LAN setting, initially `127.0.0.1` | Sets the listen address for this launch. `flyx serve --host 0.0.0.0` listens on every IPv4 interface. |
| `--port` | `0..65535` | `8080` | With `--port 0`, the OS assigns a free port and the server prints the dashboard URL at startup. If omitted and 8080 is held by another program, picks the next free port automatically (if held by an existing `flyx serve`, Explorer launches open its dashboard). |
| `--name` | string | filename / HF name | Model ID reported in `/v1/models` and responses. |
| `--models-dir` | `DIR` (repeatable) | none | Extra local directories scanned (depth 6) for `.gguf`/`.flyx` in `/v1/hub/cached` and dashboard (never deleted by `flyx`). |
| `--sessions` | `N` (≥ 1) | up to `8` | Ceiling on active and idle resident sessions (`model.max_sessions`). `model.full_context_sessions` reports how many full contexts fit at load. The planner sizes one full context first. With automatic sizing, it keeps that layout if a second session would move more of AUTO's exact prefix to host RAM before its Strata switch, or more layers' Strata copies to host RAM, which a round past the switch reads over the bus whole. Set `--sessions 2` or higher to allow those host reads for concurrency. With an automatic `--prefill-chunk`, a fully resident model reserves room for up to `N` full contexts (8 without `--sessions`, capped by what fits) and widens passes only into VRAM left beyond them; a model with mapped offloaded experts reserves `N` full contexts (2 without `--sessions`) and spends the rest on wider prompt passes (give `--sessions N` to keep more sessions resident, at the cost of narrower passes and a slower first request; see `--prefill-chunk`). Past that room a new conversation takes an idle session's place (step 4 of the slot choice below) instead of a slot of its own. |
| `--host-cache` | `GB` (≥ 0) | `8` | Maximum pinned host RAM for parked checkpoints. The usable cache shrinks as live K/V host leases grow and expands when slots are freed. `0` disables host snapshots. |
| `--kv-disk` | `DIR[:GB]` | off | Disk directory + GB cap (default `min(64 GB, 50% free space)`) for incremental prompt-prefix snapshots and spilled host checkpoints. Files are owned by the process and cleaned up on shutdown. |
| `--no-batch` | flag | off | Advance concurrent sessions one round at a time instead of batching rounds across sessions. |
| `--keep-billing-header` | flag | off | Retain Claude Code's per-request `x-anthropic-billing-header` line in system prompt (stripped by default to preserve KV prefix reuse). |
| `--api-key` | `KEY` | `FLYX_API_KEY` / `FLYX_KEY` | Require `Authorization: Bearer KEY` or `x-api-key: KEY` on all API routes and remote management calls. |
| `--no-auth` | flag | off | Explicitly disable API-key requirement for LAN dashboard and management endpoints (trusted networks only; ignores `FLYX_API_KEY` / `FLYX_KEY`; cannot be combined with `--api-key`). Cross-site browser requests are still blocked. |
| `--cors` | `ORIGIN` \| `*` \| `none` (repeatable) | this machine's pages | Origins whose pages a browser lets call the inference API: `https://host[:port]`, an extension's origin (`chrome-extension://ID`), `null` (a page opened from a file; any sandboxed frame has it too). `*`: any page (said aloud at the start when no key is set). `none`: not even the pages of this machine (`localhost`, `127.0.0.1`, `[::1]`, any port), which may by default. See *Browser clients* below. |
| `--max-tokens` | `N` (≥ 0) | `0` | The most tokens a reply takes when its request names no limit (`max_tokens` / `max_output_tokens` absent). `0`: the model's own limit if its file has one, else up to the end of the context, as llama.cpp, Ollama, vLLM and SGLang do. |
| `--queue` | `N` (≥ 1) | `16` | Maximum queued requests waiting for admission. |
| `--queue-timeout` | `S` (seconds) | `600` | Maximum queue wait before rejecting request. |
| `--idle-unload` | `S` (seconds) | `0` (never) | Free GPU sessions—and any GPU memory reserved or held at load by `Scheduler::reserve_session()`—after `S` idle seconds (weights stay loaded; logs `flyx: idle for S s: sessions freed (...)`). |
| `--keep-alive` | `S` (seconds) | `0` (never) | Unload model completely after `S` idle seconds; reloads on next request. |
| `--threads` | `1..4096` | `64` | HTTP worker threads. A request holds one while it is queued or running, so keep it above `--sessions` + `--queue`; connections past the workers wait (as many again), and the ones past that are closed. |
| `--no-monitor` | flag | off | Disable terminal dashboard (auto-disabled if stdout is not a TTY). |
| `--no-browser` | flag | off | Do not auto-open browser dashboard (auto-disabled in SSH/headless sessions). |
| `--no-request-log` | flag | off | Disable in-memory ring buffer of last 50 requests (`GET /v1/requests`). |
| `--no-system-log` | flag | off | Disable in-memory ring buffer of last 2000 stderr lines (`GET /v1/logs`). |
| `--dashboard-dir` | `DIR` | embedded | Serve dashboard static files from `DIR` (e.g., `apps/flyx-server/dashboard`) before embedded assets. |

After tokenization the server reserves one contiguous sequence for the prompt, effective output limit, and in-flight verification and rollback. The server rounds the prompt plus output limit up to a tier (4K, 6K, 8K, 12K, 16K, 24K, 32K, and so on), then adds headroom in units of 1,024 positions. A 32,768-token total takes 33,792 physical positions, capped at the loaded context. Prewarms reserve the follow-up output limit, using the engine default when the request omits it. An unbounded request, a single resident slot (`--sessions 1`), or a model with a loaded drafter uses the full layout. The drafter's attention windows can depend on capacity. Telemetry reports the token count, physical capacity, device bytes, and host bytes of each resident slot.

On every model load, `Scheduler::reserve_session()` immediately claims GPU memory for one session sized for an unbounded request (the engine's default output limit, or the full layout when `--sessions 1`) so other GPU processes cannot take that VRAM before the first request arrives. When that session keeps every K/V position and low-bit copy on the GPU, the server allocates it as an idle reserved slot (`PrefixCache::reserve`, visible in `GET /v1/telemetry` under `memory.sessions` with `tokens: 0` and `session_key: null`) and logs `flyx: a session reserved at load for the first request: ...`; the first conversation reuses it (or grows it if needed). When that session would place K/V positions or copies in host RAM, the server avoids pinning host K/V while idle and holds only the GPU-sized portion in a placeholder sequence (`PrefixCache::hold`; `memory.sessions` stays empty while `memory.ledger_used` includes the held GPU bytes), logs `flyx: GPU memory held at load for the first request's session: ...`, and releases the hold as the first request allocates its own session. If reservation fails, the server logs `flyx: no session reserved at load (...): the first request makes its own`. With `--idle-unload S`, both a reserved slot and held GPU memory are freed after `S` idle seconds (`flyx: idle for S s: sessions freed (...)`).

An idle session keeps both byte leases and a continuation uses its live state while the request fits. When a conversation outgrows its slot, the server tries to allocate a replacement with at least twice the old capacity, capped at the loaded context. The replacement restores the longest compatible checkpoint from the snapshot cache and prefills the remaining prompt. If no checkpoint is usable, it recomputes from the start. This can happen with `--host-cache 0` and no disk cache, or when growth crosses the AUTO switch or changes the sliding-window attention ring. Under memory pressure it checks whether reclaiming idle slots can cover both bills before saving eligible checkpoints and freeing sequences, starting with other conversations. The oldest foreground request waiting for memory has priority over younger jobs until it starts, times out, or is cancelled. A waiting prewarm yields to foreground requests. When a host lease needs the incoming checkpoint's RAM, the cache tries to spill it to disk. If it cannot spill, the cache frees the memory and the request proceeds.

> **Remembered model settings:** Starting `flyx serve` with no `MODEL` reloads the last model and its saved model-level settings (`--ctx`, drafters, KV placement, `--vram-reserve`, `--ram-reserve`, the LoRA adapter, the files `--shard` named, and vision options `--mmproj`, `--no-vision`, `--vision-device`, `--vision-quant`, `--vision-max-tokens`) from `serve.json`. `serve.json` also persists `lan_access`, `remote_manage`, and a Hub mirror set via `POST /v1/hub/config` (`hub_endpoint`, applied at startup when `HF_ENDPOINT` is unset). To change saved model settings at startup, pass `MODEL` explicitly. Process flags (`--sessions`, `--kv-disk`, `--kv-method`, `--gpu-experts`, `--gpu-layers`, `--joint-fit`, `--plan-switch`, `--backend-opt`) are not saved in `serve.json` and must be passed on each launch.

---

## 4. Environment Variables

The engine and server register their environment variables in `core/os/env.h`. Explicit CLI flags take precedence where available.

| Variable | Values | Effect |
|---|---|---|
| `FLYX_BACKEND` | `cuda` \| `cpu_ref` | Default backend when `--backend` is unset. |
| `FLYX_BACKEND_DIR` | path | Directory searched for `libflyx-*.so` / `libflyx-*.dll`. |
| `FLYX_BACKEND_OPTIONS` | `K=V,K2=V2` | Prepended before `--backend-opt` flags. |
| `FLYX_DRAFTER` | `mtp` \| `dflash2` \| `dflash` \| `dspark` \| `dspine` \| `eagle4` \| `dv` \| `all` \| `none` | Default drafter mode when `--drafter` is unset. |
| `FLYX_ACTIVATIONS` | `exact` \| `nvfp4` | Default activation mode when `--activations` is unset. |
| `FLYX_LOOKUP` | `0` \| `1` | Enable/disable prompt lookup (`0` = `--no-lookup`). |
| `FLYX_DRAFT_TREES` | `0` \| `1` | Enable/disable draft trees (`1` = `--draft-trees`, `0` = `--no-draft-trees`; unset: on with a DSpark drafter on a Qwen3 or Llama target, or an EAGLE-4 drafter on a Qwen3, Qwen3.5/3.8 or Llama target, EAGLE-4's under `--kv-method auto` only where the whole context reads exactly). |
| `FLYX_ADAPTIVE` | `0` \| `1` | Enable/disable intra-round confidence optimal stopping on adaptive drafter plans (`1`, default). Enabled for sequential drafters (MTP) and for drafters (DSpark, with step-wise Markov early stopping and optimal prefix verification, and DFlash2) on targets whose verify cost scales steeply with width (such as sparse MoE `inkling2_loop`, across checkpoints up to the drafter's trained block `{1, 2, 3, 5, 7}`, with sustained high-acceptance runs widening past the trained block when supported); dense targets paired with block drafters (DFlash2) verify the chooser's fixed widths. |
| `FLYX_LEARN_COSTS` | `0` \| `1` | Learn each round's cost at the context from the rounds a session reads alone (`1`, default), the load's timings the start; `0` keeps the load's timings throughout. The output is the same either way. |
| `FLYX_STRATA_PROFILE_DIR` | path \| `off` | Where per-machine load measurements are kept between loads (unset: `%LOCALAPPDATA%\flyx\strata_profile_cache` on Windows, `$XDG_CACHE_HOME/flyx/strata_profile_cache` or `~/.cache/flyx/strata_profile_cache` elsewhere); `off`: none read or written. Holds `--kv-method auto`'s measured switches (one GPU, driver, PCIe link, model files, placement and set of rounds), `session-room-*.txt` (measured round-graph headroom), `pass-compute-*.txt` (measured per-width prefill compute times `C(rows)`), and `host-keep-*.txt` (measured host-memory reserve, pinning overhead, and cgroup v2 kernel accounting keyed by OS, driver, backend build, GPU, and cgroup mode); a damaged, other version's, or out-of-range record is ignored and measured again. See [Disk caches](design/weight-offload.md#disk-caches). |
| `FLYX_PLAN_SHADOW` | `0` \| `1` | The per-request plan chooser in shadow mode (`1`, default): at load it places every candidate plan's session (each cold-expert path's own load, the drafter's memory given back, wider prompt passes), and for each request that runs alone it records every candidate's predicted whole-request time beside the plan that ran (`plan` in `GET /v1/telemetry`, the `-v` log, `flyx bench --json` records). It changes nothing that runs. `0` turns it off. |
| `FLYX_PLAN` | `shadow` \| `live` \| `off` | `live`: the plan chooser acts between requests, where a request starts with the model to itself, on what the loaded representation takes without a reload: on a hybrid load it seeds the hybrid's online take with the share its forecast gives (low where it forecasts the mapped path faster, the hybrid's split where the hybrid) for the slots the take has not measured yet, never overriding what it measured; each plan applied starts a new epoch (`plan.epoch`, `plan.live` in `GET /v1/telemetry`). The take's share never changes a value, so tokens are the same as without it. `off` is `FLYX_PLAN_SHADOW=0`; `shadow` (default) is the shadow alone. |
| `FLYX_PLAN_CALIBRATION` | path | A per-machine calibration file for the plan chooser's cost model (`flyx plan calibration 1`, written by `tools/plan_calibrate.py` from forced-path runs); without one it predicts from the backend's measured rates alone. A file measured on another machine is ignored. |
| `FLYX_WIDE_PREFILL` | `mapped` \| `all` | Which cold-expert paths take automatically wider prompt passes in the device memory the load leaves after the experts, K/V and sessions: `mapped` (default) the mapped path only; `all` the CPU cold-expert path too, which stages every cold bank once a pass and so gains the most from fewer passes. Its tokens at another pass size differ slightly (another per-request plan); `--prefill-chunk` still pins the rows. |
| `FLYX_CHAT_NATIVE` | `0` \| `1` | Force Jinja engine (`0`) instead of native chat renderer (`1`, default). |
| `FLYX_API_KEY` / `FLYX_KEY` | string | Default server API key when `--api-key` is unset. |
| `FLYX_MODELS_DIR` | paths (`:` Linux / `;` Win) | Additional local model directories appended to `--models-dir`. |
| `FLYX_LIB` | path | Explicit `libflyx.so` / `flyx.dll` path for Python `flyx.Engine`. |
| `CUDA_VISIBLE_DEVICES` | GPU index list | Selects device 0 used by the CUDA backend. |
| `HF_HOME` / `HF_HUB_CACHE` | path | Hugging Face cache root / hub cache directory. |
| `HF_TOKEN` | token | Auth token for gated HF repositories (falls back to `hf auth login` token). |
| `HF_ENDPOINT` | URL | Hugging Face Hub mirror URL (takes precedence over a saved `hub_endpoint` in `serve.json` at startup; can still be overridden at runtime via `POST /v1/hub/config`). |
| `HF_HUB_OFFLINE` | `1` | Use local HF cache only; make no network requests. |
| `NO_COLOR` / `COLUMNS` | any / int | Terminal monitor formatting overrides. |

The CUDA backend also reads, at each model load, the environment spellings nine of its [Inkling-2 round options](#inkling-2-rounds) had before they were options: `FLYX_<NAME>=V` sets option `<name>`, and `FLYX_BACKEND_OPTIONS` and `--backend-opt` override it. A variable that is unset, empty, or not an integer (the whole value, no spaces) leaves the option's default; one that is not an integer also prints a warning. An integer keeps the meaning it had for the variable:

| Variable | Option | An integer `V` sets |
|---|---|---|
| `FLYX_SC_CLUSTER` | `sc_cluster` | `4` or `8`; any other `V`: `1` |
| `FLYX_MOE_VEC` | `moe_vec` | `1` for nonzero `V`, else `0` |
| `FLYX_WARM` | `warm` | the bits of `V` among `1`, `2`, `4` and `16` |
| `FLYX_EXPERT_PREFETCH` | `expert_prefetch` | `0` or `2`; any other `V`: `1` |
| `FLYX_GUESS` | `guess` | the low four bits of a positive `V`; zero or negative: `0` |
| `FLYX_GUESS_K` | `guess_k` | `V`; zero or negative: `0` |
| `FLYX_SIDE_LOOP_MSG` | `side_loop_msg` | `1` for nonzero `V`, else `0` |
| `FLYX_SIDE_COMPANION` | `side_companion` | `1` for nonzero `V`, else `0` |
| `FLYX_SIDE_KV` | `side_kv` | `1` for nonzero `V`, else `0` |

---

## 5. Backend Options (`--backend-opt K=V`)

Passed verbatim to the backend (`backends/cuda/backend.cpp`). Unknown keys or invalid values fail load immediately. Four legacy engine-policy keys (`gpu_experts`, `gpu_layers`, `joint_fit`, `plan_switch`) are still accepted in `--backend-opt` / `FLYX_BACKEND_OPTIONS` for compatibility, stripped by the engine with a deprecation warning (the CUDA backend still exposes `gpu_experts` and `gpu_layers` for direct ABI callers); use `--gpu-experts`, `--gpu-layers`, `--joint-fit`, and `--plan-switch` instead.

### Execution, Fusion, and Profiling

| Key | Allowed Values | Default | Effect |
|---|---|---|---|
| `profile` | `0` \| `1` | `0` | Print per-node GPU time (disables CUDA graphs). Also supported by `cpu_ref`. |
| `expert_simd` | nonnegative integer | 512 | Maximum cold-dot SIMD width in bits. Zero forces scalar. Values below the next implementation width use the narrower available path. |
| `expert_integer` | `0` or `1` | 1 | Use integer products for supported IQ weights with Q8 inputs. |
| `expert_cpu_profile` | `0` to `3` | 3 | CPU cold-expert path: place each layer's resident experts from the local decode profile at load (the file `expert_profile` names, as the mapped path records it at the same split), blended with the shipped default profile where the model's routers have one, as the mapped path blends it (that alone without a local profile); `2` also gives each layer its count from it, the uniform split's bytes going to the experts with the most routes a byte; `3` the same by routes, which leaves the CPU the fewest bytes to read. Its output depends on the placement, as the path's always does; plain decoding and speculation load the same one. |
| `expert_cpu_pool` | `0` or `1` | 1 | CPU cold-expert path: a layer visit's gate and up, then down, as one batch of small tasks its threads claim (an expert's down starts when its own gate and up are done); the threads spin `expert_cpu_spin_us` after a batch before they sleep. `expert_threads` sets their number; `0` takes the physical cores within the affinity and, on Linux, a cgroup CPU quota. The same results as without it. |
| `expert_cpu_spin_us` | `0` or more | 2000 | With `expert_cpu_pool`: how long the threads spin after a visit before they sleep; with `expert_cpu_driver`, how long the driver spins for a visit's routes before it yields between looks. |
| `expert_cpu_handoff` | `0` or `1` | 1 | CPU cold-expert path: queue each visit's weighted sum before the CPU computes; the sum waits on the GPU for the host's word that the CPU's rows are written, so no launch follows the CPU's end. The same results. |
| `expert_cpu_driver` | `0` or `1` | 1 | With `expert_cpu_handoff`: a decode round queues every layer's GPU work at once and a thread of its own computes the layers' cold experts as the GPU reaches them, so the engine hands out a round's tokens while the CPU works on the next round (`0`: the engine's thread computes them inside the round's launch, and each round's tokens wait for the next round's CPU work). The same results. |
| `expert_cpu_kernels` | `0` or `1` | 1 | CPU cold-expert path: GGUF NVFP4 and Q8_0 experts in llama.cpp's CPU arithmetic, as Basalt computes its RAM experts: inputs rounded to ggml's 8-bit Q8_0 blocks, exact integer dots (AVX-512 VNNI, AVX-512 BW, AVX2 or scalar, the same bits on each), float32 sums in ggml's order; a weight block decoded once for up to 8 rows. `0`: the generic float32 dots on inputs rounded as the GPU's rounds round them. Another arithmetic contract ([numerics](design/numerics.md), `cold_expert_dot`). |
| `expert_cpu_order` | `auto`, `ggml` or `gpu` | auto | CPU cold-expert path, with `expert_cpu_kernels`: the order of its GGUF NVFP4 and Q8_0 dots. `ggml`: llama.cpp's CPU arithmetic (above). `gpu`: the GPU's q8 rounds' order, on the GPU's own 8-bit inputs (32 lanes, one fused multiply-add a 16-value NVFP4 group or a Q8_0 block, the xor tree). With `moe_nvfp4_rounds=q8` and `moe_situ=exact` the path's output is then the mapped path's at every placement, bit for bit. `auto`: `gpu` on an NVFP4 expert file under the q8 rounds and the exact activation (q8x, the default there: [Inkling-2 Rounds](#inkling-2-rounds)), else `ggml`. Another arithmetic contract. |
| `expert_cpu_planes` | `0` or `1` | 0 | CPU cold-expert path, with `expert_cpu_order=gpu` and the packed bank archive (`expert_prefill_min > 0`): compute NVFP4 and Q8_0 dots directly from the bank planes (AVX-512 VNNI, AVX-512 BW, AVX-VNNI, AVX2 or scalar) and drop the duplicate pageable `ColdMatrix::data` copy. Bit-identical to `0`. |
| `expert_gather` | `0` or `1` | 1 | Gather repeated mapped expert reads in multirow rounds, each layer where its recent decode routes (else its routing scores) predict that at least a fifth of its verification rows need host weights. |
| `expert_overlap` | `0` or `1` | 1 | In a gathered round, copy only the experts with host pages, on a second stream, while the device-resident experts' GEMMs run in place. `0` copies every selected expert before the GEMMs. Same results. |
| `expert_split_strict` | `0` or `1` | 0 | Report every split that leaves cold experts to the CPU path as moving the tokens, as before q8x: beside a named drafter the load then keeps plain decoding's split (and fails where it does not fit). Under q8x (the default on NVFP4 expert files: `moe_nvfp4_rounds=q8`, `moe_situ=exact`, `expert_cpu_order=gpu`) the CPU path gives the GPU's bits at every placement, so without this option the target takes the split that fits beside the drafter. For tests. |
| `expert_direct` | `0` or `1` | 1 | Run expert kernels over device and pinned host pages when the mapping and host budget allow, any split including `--gpu-experts 0`. Setting 0 selects CPU cold experts (outside q8x their arithmetic makes the tokens depend on the split, which the load then says). |
| `expert_ticket` | `0` or `1` | 1 | Publish small CPU route packets through a mapped ticket with a bounded wait and CUDA event fallback. |
| `expert_mapped_output` | `0` or `1` | 1 | Have the weighted reduction read cold CPU outputs from mapped host memory when available. |
| `expert_profile` | `auto`, `0` or a directory | `auto` | Cache decode routing counts for mapped experts in `flyx/expert_profiles` under `%LOCALAPPDATA%` on Windows or `$XDG_CACHE_HOME` (default `~/.cache`) elsewhere. Inkling-2-Mini starts from embedded counts until a warm local profile takes over at load. Set `0` to disable both profiles and cache I/O. [Placement and precedence](design/weight-offload.md#routed-experts) |
| `expert_adapt` | `0` or `1` | 1 | Move experts by their routes. With mapped experts: the decode profiles (`expert_profile`), the ranking at a prompt's end and page exchanges between requests; on the CPU path: swaps between sessions. `0` keeps the load's placement for the model's lifetime and reads and writes no profile. |
| `expert_prefill_min` | nonnegative integer | GPU table, otherwise one routed slot per expert | The least prompt pass that copies a layer's host experts to the GPU in bulk (staged banks) rather than reading them where they are; a layer whose visits are expected to route to a host expert less than once never stages. With mapped experts both ways give the same bits. On the CPU path a pass of more than 16 rows stages whatever the value, so its rows keep numerics class K. Zero stages none and keeps no packed archive: mapped experts are then read in place, and on the CPU path the CPU computes every prompt's cold experts, so a prompt row's bits depend on its pass. |
| `prefill_layer_major` | `0`, `auto`, or 64 to 4096 | 0 | Layer-major prompt passes: a prompt pass of more rows runs each layer over sub-passes of at most this many rows in turn (`auto`: three sub-passes a pass in the memory of the plain pass the engine's load settled on, after its fit's retries and widening, or that `--prefill-chunk` names), so each layer's weights and an offloaded MoE layer's cold experts cross the bus once a pass instead of once a sub-pass. Only the rows a layer leaves to the next (the residual, the attention-residual and loop banks, the drafter's taps) are kept for the whole pass, so a pass of many rows needs much less memory than a plain pass as long (pair it with a larger `--prefill-chunk`). The same bits as passes of any length over 16 rows (numerics class K). A model whose weights are all resident (nothing staged a pass), and models with gated delta nets, hyper-connections, PLE, MTP, EAGLE-4, DV or adapters keep plain passes. While the option is on, the CPU cold-expert path's two staging slots hold a layer's whole cold set instead of a bank, from load on and in decode too (0.07-0.19 GB more on Inkling-2-Mini NVFP4 with 94-106 resident experts, which the server's fit takes from resident experts). `0` is off. |
| `expert_bank_experts` | nonnegative integer | 0 | The CPU path's staged banks of cold experts hold at most this many experts each (`0`: about 128 MiB of them). For tests: a bank's experts change no bit. |
| `expert_threads` | nonnegative integer | 0 | Maximum CPU threads for cold experts, including the submitting thread. Zero uses up to 16 logical CPUs. An explicit maximum is bounded by the reported logical CPU count. |
| `expert_hybrid` | `0`, `1`, or `2` | 0 | On the mapped path, hand part of a round's host experts to CPU workers, bit-identical to `0`, for at most 128 eligible physical layers (the mapped online share table holds 256 fixed slots, two row classes per layer; layers beyond 128 stay on the GPU). `1` hands gate\|up only (SiTU and down stay on the GPU) for IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, Q8_0, and NVFP4 (`moe_nvfp4_rounds=vec` or `q8`). `2` hands the whole cold expert (gate\|up, exact SiTU, and down) in one CPU visit for NVFP4 (`moe_nvfp4_rounds=q8`, `moe_situ=exact`) and Q8_0 (`moe_situ=exact`). |
| `ddr_probe` | boolean | 0 | Measure GPU mapped reads and CPU streaming reads alone and together on load. The machine-specific rates in bytes per second are saved in a separate `ddr-v2-*` file under `flyx/expert_paths`. Verbose mode prints each point. |
| `checkpoint_ahead` | 0 to 4 | 0 | At the end of each request, pin N more of the session's checkpoint slots (pinned host memory its budget already counts: the recurrent and window state at a prompt's end or before its last pass), between requests, so that the next request's checkpoints do not allocate them on its way to the first token (Inkling-2-Mini NVFP4 on an RTX 5070 Ti host: 14-67 ms a slot of 107-205 MiB). A session's first request still pins its own. The same bits. |
| `strata_warm` | `0` or `1` | 1 | Where the load's `--kv-method auto` advice has nothing to measure (its switch at its floor, or no depth worth measuring) but rounds past the switch read the low-bit copy, `1` launches the strata probe's kernels once at load all the same, as an unpriced switch's load does, so their modules load then and not in a request's first round past the switch (Inkling-2-Mini NVFP4 with DSpark at the server's defaults on an RTX 5070 Ti: 129 ms of the first token after a fresh 2.9K-token prompt; 1.4 s with a cold file cache). The same bits. |
| `bus_bill` | nonnegative integer | 0 | Sample one fixed-width decode round every N launches, after up to seven warmup launches. Zero disables collection. Verbose mode prints the last request's PCIe bill. See `device.bus_bill` in [monitor.md](monitor.md). |
| `expert_hybrid_mode` | `auto` or `fixed` | `auto` | Where the load can hand visits to the CPU workers either way (`moe_situ=exact`: gate\|up alone, or whole pairs, gate\|up with the SiTU and down), `auto` lets the online take choose the mode per row class beside its share, from the rounds' own lengths (mode trials inside the take's exploration budget, each mode at its own cap; both modes give the same bits), starting from the one `expert_hybrid` names; `fixed` keeps that one. |
| `expert_hybrid_share` | integer, -3 to 100 | -1 | `-3` compares time per committed token on matched narrow and wide rounds, using the shared DDR envelope to bound its share. Its trials include a zero-share control with the same polling lead. While its share is zero it runs the plain mapped rounds, without the hand-off's kernels (a second round graph, counted in the session's memory), and probes a positive share only within a quarter of a percent of the rounds' time, the hybrid graph's capture included; every trial stays within that budget, and one whose candidate is not ahead ends once past it. When calibration is unavailable it uses the ordinary online share. The share of a visit's host experts the CPU takes. `-1` starts at half and tunes it online: more while the CPU answers before the GPU looks, less while the GPU waits, and at most a cap that trials of the rounds' own length lower where a larger share makes them longer. A percent caps it there and starts there. `-2` takes what the load measures to pay instead (a round's visit timed with the GPU alone and with some of its host experts handed to the CPU), tuned online below it. |
| `expert_hybrid_threads` | nonnegative integer | 0 | CPU workers for `expert_hybrid`. Zero uses the cores but one within the CPUs the process may use (its affinity, a container's CPU quota), at most 16. An explicit count is capped at 64 workers (matching the per-visit chunking and bounded job budget). |
| `expert_hybrid_wait_us` | nonnegative integer | 2000 | How long a round waits for the CPU's answer before computing those experts itself. |
| `expert_hybrid_cache` | `auto`, `0` or a directory | `auto` | Keep the hybrid's measured take tables (`expert_hybrid_share=-2`) between loads, a file keyed by the machine (the GPU, its PCI slot and driver, the CPU, the workers), kernel dispatch (`fusion`, `moe_dp4a`, and the active tuning table) and the model's shapes, so a load that finds its tables skips their calibration (5 to 6 s). The default directory is `flyx/hybrid_takes` beside the expert profiles. A missing file, another key or a broken checksum is measured again. |
| `expert_path` | `auto`, `mapped`, `hybrid` or `cpu` | `auto` | Where NVFP4 expert offload computes its cold experts: `mapped` over the link (the GPU's bits), `hybrid` the same with part of gate\|up on CPU workers (`expert_hybrid=1`; the GPU's bits), `cpu` the CPU cold-expert path (`expert_direct=0`; on an NVFP4 expert file by default the GPU's q8 order, `expert_cpu_order`, whose output is the mapped path's at every placement; elsewhere its own arithmetic, for NVFP4 and Q8_0 llama.cpp's CPU dots with the same bits on every instruction set, so the output depends on the placement). `auto` chooses for a model whose offloaded experts are mostly NVFP4 from the machine's measured link and CPU rates, once a machine ([Expert path](design/weight-offload.md#routed-experts)), and takes the CPU path only where its host memory (its pinned planes and its own copy of the cold experts, about twice the mapped path's pages) fits in three quarters of the host memory the load has (on Windows also, with the VRAM the load may take, in three quarters of the commit headroom), else the faster of the other two; on any other model, or with `expert_direct` or `expert_hybrid` given, it keeps what those say. Two machines where `auto` picks different paths give different tokens for the same request, except on an NVFP4 expert file under q8x (the default there), where every path gives the mapped path's tokens. Where the CPU path's output depends on the split (outside q8x), beside a named drafter whose load the CPU path would fail (plain decoding's split does not fit beside it), `auto` loads the hybrid with `moe_nvfp4_rounds=q8` instead (the mapped path where `moe_nvfp4_rounds=mma` is named), as those options give plain decoding the same tokens; a named `cpu` still fails, naming a `--gpu-experts` split both fit. |
| `expert_path_cache` | `auto`, `0` or a directory | `auto` | Keep the rates `expert_path=auto` measured, a file for each machine (the GPU, its PCI slot and driver, the CPU, the CPU path's and the hybrid's threads), so every load there takes the same path; `auto` is `flyx/expert_paths` beside the decode profiles, `0` measures at every load (about 0.3 s). |
| `gpu_experts` | nonnegative integer | all | CUDA expert residency limit, also set by `--gpu-experts`. |
| `gpu_layers` | nonnegative integer | all | CUDA dense-layer residency limit, also set by `--gpu-layers`. |
| `joint_fit` | `auto` \| `on` \| `off` | `auto` | The engine's, not the backend's: whether an elastic load fits expert residency and the session's K/V together ([the joint fit](design/weight-offload.md)). `auto` and `off`: never, the elastic fit's load (per-request plans serve long requests); `on`: the joint fit, whose placement freezes another AUTO switch than the elastic load's, so other tokens. |
| `cost_fit` | `on` \| `off` | `off` | The engine's: where the cold experts run on the CPU path, the load takes the split and prompt pass rows its requests run fastest on (a prior: a chat to 16K weighed 0.9, a fresh full-context request 0.1), the chat's decode (its first turn, its mean and its last) and prompts kept within 1% and 5% against the load's own plan, its cold experts priced for that at the routing profile's and uniform routing's, the more ([the cost fit](design/weight-offload.md)); one reopen at load, the plan it places checked again (back to the load's own where it fails). The AUTO switch stays the load's unless `cost_switch=on`. |
| `cost_fit_long` | `0`-`1` | `0.1` | The engine's: the cost fit's prior, the long request's weight against a chat's. |
| `cost_switch` | `on` \| `off` | `off` | The engine's, with `cost_fit=on`: the AUTO switch follows the split the cost fit chooses, where that split's session keeps its exact K/V on the GPU (or earlier, where the load's measured attention reads the low-bit copy faster), priced with it and pinned for the reopen; a drafter's load takes plain decoding's (the target fitted alone first, so both read the same rows exactly). Rows below the switch read exactly: other tokens than the experts-first switch. The decision is kept for the next load of the same model, device, options and context (`FLYX_STRATA_PROFILE_DIR`), which opens at it ([the cost fit](design/weight-offload.md)). |
| `plan_switch` | `auto` \| `on` \| `off` | `auto` | The engine's: per-request plans, the residency and session placement moved at request boundaries ([per-request plans](design/weight-offload.md#per-request-plans)). `auto` and `on`: where they apply (mapped experts, no `--gpu-experts`, `--kv-gpu` or `--kv-copy-gpu`); `off`: the load's plan throughout. |
| `graphs` | `0` \| `1` | `1` | Capture and replay decode rounds as CUDA graphs (each session's memory budget includes room for its graphs; `0`: none counted). |
| `dv_conditional` | `0` \| `1` | `1` | DV's canvas pass in a round's graph as the body of a conditional node, skipped after a no-op round (`0`: inline, run every round; measurement and tests). |
| `fusion` | `0` \| `1` | `1` | Enable fused region overrides (`0` = generic ops only). |
| `gdn_round` | `0` \| `1` | `1` | Fused 1-kernel GDN round path for ≤ 4 rows. |
| `stacks` | `0` \| `1` | `1` | Combine adjacent mixed-type projection runs in one round launch. |
| `round_glu` | `0` \| `1` | `1` | Fuse SwiGLU into dp4a gate\|up GEMM on GGUF rounds. |
| `side_stream` | `0` \| `1` | `1` | Run narrow stack GEMMs concurrently on a side stream. |
| `lora_lanes` | `0` \| `1` \| `2` \| `4` \| `8` | `0` | Measurement: a LoRA adapter's second product with this many lanes an output (`0`: by its rank). Other bits than the default. |
| `lora_glu` | `0` \| `1` | `1` | The SwiGLU takes gate's and up's LoRA products for ranks of one lane (`0`: in their own launch). |
| `pdl` | `0` \| `1` | GPU table | Programmatic Dependent Launch (`sm_90+`). Default set by GPU tuning table (on for RTX 5090). |
| `wait` | `auto` \| `spin` \| `poll` | `auto` (Win) / `poll` (Linux) | Host wait mode for device completion (`auto` uses a high-resolution timer sleep followed by a short spin on Windows). |
| `tuning` | `table` \| `defaults` \| `NAME` | `table` | Kernel tuning table (`defaults` disables GPU table; `NAME` forces a named table e.g. `rtx4090`). |
| `log_shapes` | `0` \| `1` | `0` | Log each unique GEMM shape once at load/run. |
| `wide` | `auto` \| `0` \| `1` | `auto` | Wide prompt-lookup rounds: 31, 47 or 63 drafts verified at once (up to 64 rows, every row the bits of a 16-row round), taken after two 15-draft lookup rounds in a row are accepted whole (the width by the expected tokens per millisecond, from how often recent lookup drafts were rejected) and dropped when they yield fewer tokens per millisecond. `auto`: on where every layer's projections are NVFP4 and 24 GB of GPU memory remain after the weights; `0`: off; `1`: on (bf16 weights read once for every 16 rows, as NVFP4's; GGML block weights: 16-row strips). Not with penalties, relaxed acceptance or a grammar. The same rows carry a DV drafter's trees past 15 drafts: under `auto` a model that holds DV has the rows of DV's widest round (32 for MiniCPM5-1B's DV files, so lookup rounds of 31 there too), and with `0` DV drafts trees of 15 (its wider ones refused, said at load). Lookup rounds of any width run only where DV does not draft, and a lookup round leaves DV's canvas behind ([DV](design/dv.md)). Each session's buffers grow by the wider rows, and its graph room by the wider plans, both in the session size the session cap divides by (QUASAR's 27B: about 0.5 GB, most of it GDN replay inputs; 23.3 -> 23.8 GB a session at 262144 tokens; MiniCPM5-1B's DV files at 2048 tokens: 0.13 GB with `0`, 0.15 with DV's 32 rows, 0.17 with `1`). |

### Weights, Head, and Precision

| Key | Allowed Values | Default | Effect |
|---|---|---|---|
| `gemm` | `auto` \| `rows` | `auto` | Force CUDA-core row GEMMs (`rows`, debugging). |
| `blocks` | `packed` \| `bf16` | `packed` | `bf16` dequantizes GGUF block weights to bf16 at load (higher VRAM, outside packed contract). |
| `hc_quant` | `0` \| `1` \| `auto` | `0` | On-load Q8_0 quantization of floating-point Hyper-Connection projections (`0`: off, file precision; `1`: quantize `K % 32 == 0` projections to Q8_0; `auto`: enable Q8_0 on quantized models while keeping pure floating-point checkpoints exact). Ignored with `blocks=bf16`; tensors with `K % 32 != 0` stay floating-point. |
| `moe_mmq` | `0` \| `1` | `1` | GGUF block experts in prompt passes of more than 16 rows (IQ1_S, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_NL, MXFP4, Q2_0, Q2_K, Q4_K, Q8_0): 64-row tensor-core tiles with one float32 sum an output (`1`), within tolerance of the rounds; `0`: the 16-row kernel with the rounds' bits, 2 to 4 times slower ([Numerics](design/numerics.md)). Other types always take the 16-row kernel. |
| `moe_nvfp4` | `0` \| `1` \| `2` | `2` | NVFP4 experts (3D: GGML NVFP4 GGUFs) in prompt passes of more than 16 rows: `2` two FP4 terms an input on sm_120's block-scaled FP4 tensor cores, within tolerance of the rounds (on other GPUs as `1`); `1` the rounds' 16-row kernel over the whole pass, the rounds' bits; `0` the same kernel in 256-row chunks, the same bits, slower ([Numerics](design/numerics.md)). |
| `prefill_proj_fuse` | `0` \| `1` | `1` | Inkling-2 prompt passes: LoopCtrl's normed input written in bf16 where its down GEMM reads it, the MoE router's bf16 input written by the norm before it, and ShortConv and the LoopCtrl apply four columns a thread. The same bits as `0`. |
| `q8_tma` | `0` \| `1` | `1` | Q8_0 weights in prompt passes with 8-bit inputs (RTX 50 series, sm_120a): 64x64 tiles fed by the GPU's tensor memory accelerator (a loading warp, four computing warps, two stages). The same bits as `0`. |
| `attn_full_tiles` | `0` \| `1` | `1` | Inkling-2's relative-position attention in prompt passes of more than 16 rows: where all of a warp's query-key pairs in a key tile are in range and the relative bias (staged, `attn_rb_stage`) applies to all of them or to none, their logits are computed without a branch a pair, so the bias dot products can overlap. The same bits as `0`. |
| `attn_out_q8` | `0` \| `1` | `1` | Inkling-2's relative-position attention in prompt passes (FlashAttention kernel, FP8 K/V caches, no prefill windows): the kernel writes the output projection's 8-bit rows itself, instead of float32 rows that a separate kernel stages. The same bits as `0`. |
| `attn_res_lean` | `0` \| `1` | `1` | Inkling-2's Block Attention Residuals mixes in prompt passes (more than 16 rows): the four-query mixes (the loop messages') in a kernel that loads fewer values at a time, so that two blocks fit an SM instead of one. The same bits as `0`. |
| `loop_ctrl_up_fuse` | `0` \| `1` | `1` | Inkling-2's LoopCtrl in prompt passes: a controller's up projection (stacked bf16 gain and forget) and its apply in one kernel, so the gain and forget rows are never written and read back. The same bits as `0`. |
| `proj_norm_q8` | `0` \| `1` | `1` | Inkling-2's relative-position attention in prompt passes: where a projection and its companion (the sink, or a global layer's dynamic taps) both take 8-bit inputs, their input norm writes the 8-bit rows once for both, instead of float32 rows each GEMM stages again. The same bits as `0`. |
| `attn_prep_warp` | `0` \| `1` | `1` | Inkling-2's relative-position attention in prompt passes: the prep (query, key and relative clips, the value norm, the K/V cache writes) a warp per row and head instead of a block, with no barriers. The same bits as `0`. |
| `attn_gqa_block` | `0` \| `1` | `1` | Inkling-2's relative-position attention in prompt passes of more than 16 rows (head dim 128, three query heads a key/value head): a block takes a key/value head's three query heads, so each key tile is read and converted once for them. The same bits as `0`. |
| `attn_kv_prefetch` | `0` \| `1` | `1` | Inkling-2's relative-position attention in prompt passes of more than 16 rows on FP8 K/V caches: the next key tile's rows read while the current tile is computed. The same bits as `0`. |
| `attn_rb_stage` | `0` \| `1` | `1` | Inkling-2's relative-position attention in prompt passes of more than 16 rows: a key tile's relative-bias rows staged once in shared memory instead of read from device memory for every query and key. The same bits as `0`. |
| `moe_group_wide` | `0` \| `1` | `1` | MoE prompt passes (more than 16 rows): the routed pairs grouped into each expert's tiles by 1,024 threads that read the pairs' experts once, in one batch, instead of 256 threads that read them twice, one after another (once for each bank of the CPU path). The same bits as `0`. |
| `moe_pairs_f16` | `0` \| `1` | `1` | MoE prompt passes (more than 16 rows): the routed pairs' down outputs kept in binary16 (half the bytes written and read) where every expert kernel of the pass writes them so (NVFP4 experts on `moe_nvfp4=2`, Q8_0 experts on `moe_q8_fast`); each pair rounded once, then summed in float32 as before. `0`: float32 pairs, other bits, KL level with binary16 against the BF16 release (numerics.md). Rounds keep float32 pairs. |
| `moe_q8_fast` | `0` \| `1` | `1` | Q8_0 experts in prompt passes (with `moe_mmq`): a 64x128 tile with a three-stage asynchronous copy, and the weighted sums of the down rows four columns a thread. The same bits as `0`. |
| `moe_stage_once` | `0` \| `1` | `1` | The CPU cold-expert path's prompt passes (`expert_path=cpu`): the gate\|up inputs, then the down inputs, rounded for the expert GEMMs once for all the layer's banks instead of once a bank, and the stage buffer sized for a whole pass of the cold banks' 8-bit inputs (more prompt-pass memory under `moe_nvfp4=2`). The same bits as `0`. |
| `moe_w4a4_fast` | `0` \| `1` | `1` | `moe_nvfp4=2`'s FP4 input rounding in one pass over the values (sm_120's FP4 conversions), K up to 4,096. The same bits as `0`. |
| `embed` | `auto` \| `host` \| `gpu` | `auto` | Untied embedding table in host RAM (`host`, read over PCIe) or on the GPU (`gpu`); `auto`: `gpu` where 32 GB of GPU memory remain after the weights, else `host`. |
| `vision` | `disk` \| `host` \| `gpu` \| `auto` | `disk` | Vision encoder weight placement (`disk`: auto-deleted flushed temp file, 0 VRAM & 0 locked host RAM, 3-stage streamed via OS page cache + 16 MiB lazy pinned ring; `host`: pinned host RAM, 0 VRAM; `gpu`: GPU resident; `auto`: `gpu` when >= 8 GB free after weights, else `disk`). |
| `vision_quant` | `q8` \| `exact` \| `nvfp4` | `q8` | On-the-fly quantization of floating-point vision linears (`q8`: Q8_0, `exact`: file precision, `nvfp4`: NVFP4; pre-quantized GGML blocks stay packed). |
| `head_w12` | `0` \| `1` | `1` | Lossless 12-bit packed bf16 output head for 1..16 rows (`0` saves ~0.95 GB on 4B, ~5% slower plain). |
| `head_cert` | `0` \| `1` | `1` | Certified FP8-filtered exact greedy head (bit-identical greedy tokens; `0` saves ~0.64 GB on 4B). A softcapped head (Inkling-2) is never certified: capped scores can tie where the raw ones do not, so greedy decoding reads the whole head. |
| `head_fp8` | `0` \| `1` | `0` | Lossy FP8 output head (trades accuracy for decode speed). |
| `draft_head` | `pick` \| `full` | `pick` | Draft candidate scoring: 1-bit prefilter of the top 256 (a DSpark walk's top 1024) + exact score (`pick`) vs full NVFP4 head (`full`). |
| `eagle4_tree` | `BEAMxSTEPS` (BEAM 1..8, 1 + BEAM × STEPS ≤ 64; STEPS 0: by the width, else 7 or more, the trunk's chain) | `4x0` | EAGLE-4's draft trees (of 15 drafts): the nodes each step keeps and expands, and the steps a tree takes (0: two for every three drafts, 10). |
| `draft_weights` | `auto` \| `nvfp4` \| `q8` \| `exact` | `auto` | Drafter weight precision. `auto` selects target-matched precision when VRAM allows (BF16 beside BF16 except where the model asks otherwise for its block drafter: Q8_0 for a DeepSpec DSpark's or a DFlash's, NVFP4 for a DSpine's; Q8_0 beside GGUF, NVFP4 beside NVFP4; MTP uses NVFP4) and drops to `nvfp4` when VRAM is tight; `nvfp4` forces 4-bit streaming quantization; `q8` uses Q8_0; `exact` keeps file precision and uncompacted draft head. |
| `draft_kv` | `fp8` \| `16` | `fp8` | MTP drafter KV cache dtype when target KV is FP8. |
| `act_group` | `32` \| `64` \| `128` \| `256` | `32` | Measurement only: 8-bit activation scale group size (use with `fusion=0,round_glu=0`). |
| `act_fp4` | `0` \| `1` \| `2` | `0` | Measurement only: round staged activations as NVFP4 (`1`) or MXFP8 (`2`). |
| `moe_dp4a` | `default` \| `original` \| `1x1` \| `1x2` \| `2x1` \| `2x2` \| `4x1` \| `4x2` | `default` | Measure packed expert dp4a GEMMs with staged 8-bit activations for IQ3_XXS, IQ2_S, IQ2_XXS, IQ2_XS, IQ4_NL and Q4_K in one configuration (`backends/cuda/variants/candidates.toml`, `moe_dp4a`). The two numbers select output columns per warp (gate/up pairs when fused) and K/32 units in flight per lane; these specialize grouped tiles containing one row. `default` takes the GPU's tuning table's rules for fused gate/up GEMMs (`moe_gate_up` under `variants/<arch>/tables/<sku>.toml`; `candidates.toml` defaults keep original tiles where a table has none) and the original tiles elsewhere; `original` keeps the original tiles everywhere. A release build (`FLYX_TUNE_CANDIDATES=OFF`) compiles non-original configurations only for fused gate/up in the row bands and architectures its tables reach, so forcing any non-original override requires `FLYX_TUNE_CANDIDATES=ON`. |

### Attention, Tiered KV, StrataFlux, and MTP Cache

| Key | Allowed Values | Default | Effect |
|---|---|---|---|
| `attention` | `auto` \| `split` \| `head` | `auto` | Attention kernel selection (`split` = FP32 split prefill instead of FlashAttention; `head` = ungrouped per-head prefill and decode/verify attention, over binary16 K/V only: `--kv 16`). |
| `rows_attention` | `mma` \| `cores` | `mma` | Decode/verify attention on tensor cores (`mma`) or FP32 CUDA cores (`cores`). |
| `rows_attention_from` | `N` (≥ 0) | `8192` | Key count threshold for switching decode attention to tensor cores. |
| `rows_attention_parts` | `1` \| `2` \| `3` | auto (`1` or `3`) | Binary16 split precision parts for `q` and `p` in tensor-core decode attention (`1` on GQA > 4 & HD ≥ 256, else `3`). |
| `rows_attention_q` | `16` \| `fp8` | `16` | Over FP8 KV on `sm_89+`, quantize query `q` to e4m3 and score on FP8 MMA (`sm_90+`) or binary16 tensor cores (`sm_89`, avoiding Ada's 22-bit FP8 accumulator). |
| `stage_ahead` | `0` \| `1` | `1` | Prefetch host KV / hosted StrataFlux copies concurrently with preceding layers. |
| `stage_dma` | `0` \| `1` | `1` | Use async H2D DMA transfers for committed StrataFlux prefixes (single-session decode) and aligned historical FP8 prefill windows. |
| `stage_blocks` | `N` (≥ 1) | `4` | CUDA blocks allocated to kernel-based `kv_stage` copy. |
| `stage_window` | multiple of 64 | `16384` | Device staging window positions for prefill over host KV. |
| `strata_from` | `N` (≥ 0) | The load's own (`--kv-method auto`: the backend's recommendation for the session's placement, or the target-only estimate; `--kv-gpu N`) | Position threshold where `--kv-method auto` switches from exact attention to StrataFlux, for every session of the load. An explicit `N` outranks the load's choice. |
| `strata_profile` | `auto` \| `off` \| `nocache` | `auto` | Controls load-time probes and disk caching across the StrataFlux switch profile, dense elastic `session-room-*.txt`, prefill pass-compute `pass-compute-*.txt`, host-memory reserve `host-keep-*.txt`, and mapped-expert `learned-*.txt` ([Disk caches](design/weight-offload.md#disk-caches)). For `--kv-method auto`, measures the switch at load (one layer of each attention shape, exact against the copy, eagerly, at powers of two below the placement's switch, 250 ms in all for the load, the first launch of each kernel apart: a one-time module load, logged as such; each sample timed as a graph launch, as a round's; a measurement whose samples disagree widely decides its load and is not kept) and keeps complete records on disk (`auto`). `off`: skips the StrataFlux switch probe (using the placement's switch) and neither reads nor writes any of those five disk caches. `nocache`: runs load-time measurements (`strata`, `session_extra`, `pass_compute`, `host_keep`) and in-memory learning fresh on every load without reading or writing disk (cold-latency A/B). A StrataFlux measurement only moves the switch earlier, never past the placement's. Nothing is measured for StrataFlux where `strata_from`, `--kv-gpu N`, `--kv-ram 0` or `--kv-method exact`/`strata` sets the switch, where a round was not timed at load (there, as wherever rounds read the copy and nothing launched its kernels, their modules still load with the model), or where the placement keeps K/V in pageable memory. The load logs the switch, where it came from (measured, profile cache, placement rule, explicit) and the milliseconds it took. |
| `strata_denom` | `N` (≥ 0) | `16` (2-bit) / `64` (3–4-bit) | Refine 1 key pair in `N` per row (`0` = no refinement, scan copy only). |
| `strata_least` | `N` (≥ 1) | `32` | Minimum refined key pairs per row. |
| `strata_most` | `N` (≥ 0) | `256` | Maximum refined key pairs per row (`0` = unbounded). |
| `strata_recent` | `N` (≥ 0) | `0` | Extra most-recent positions always refined. |
| `strata_hot` | `0` or pow2 (`32..1048576`) | `2048` | Device LRU cache of refined host KV pairs per KV head (`0` = disabled). |
| `strata_copy_slots` | `2` \| `3` | `2` | Hosted StrataFlux copies staged at once when `stage_ahead=1`, no more than there are: the copy ring's buffers (twice as many when they hold chunks of a copy, and more where the session's pool holds them anyway). |
| `strata_copy_chunks` | `0`, or a power of two `1`..`64` | `0` | Stream a hosted StrataFlux copy through the copy ring in this many chunks of the scan's key splits at the full context (fewer at shorter ones): 170 MB of ring instead of 1.21 GB of whole-copy slots for Inkling-2-Mini at 1M positions, the same output bits. `0`: 16 chunks where the ring is what keeps copies on the GPU (the K/V positions the layout keeps there take less than one copy and than the whole copies' slots take past the ring's), whole copies elsewhere, such as with `--kv-copy-gpu` on a card with room to spare, since whole copies' DMA overlaps the layers between them. `1`: whole copies, which a model with wide lookup rounds (`wide`) always keeps, each copied once for all of a round's rows. |
| `copy_calendar` | `0` \| `1` | `1` | The copy ring's bytes as one ring of positions: a pass's chunks placed first-in first-out in the order the attentions read them, as many in flight as the bytes hold (at 300K on a 16 GB card at `--ctx 1048576`, about 6 of a copy's 8 chunks instead of 4), the ring deeper where the session's pool holds it anyway (up to a copy at the full context and two chunks); every copy on the stage lane (the ring's and `stage_dma`'s prefill windows) waits for the last one that wrote what it writes, and the lane starts them strictly in read order, in pieces of `copy_dma_us`. The same output bits and the same session size. `0`: the ring as fixed buffers of a chunk at the full context, each staging's first copy started at once and copies whole, as before: an off switch for measurement. At `--ctx 1048576` with 4 of 8 copies hosted, read at 300K positions: plain +3%, DSpark +6 to +13%, DSpark at width 7 +19% on an RTX 5070 Ti (PCIe 4.0 x16); +3%, +7%, +21% on an RTX 5060 Ti (PCIe 4.0 x8); short contexts within about 1%. |
| `copy_dma_us` | whole microseconds | `150` | With the calendar (`copy_calendar=1`, the default): the stage lane's copies in pieces of what it moves in this time at the rate the first session measured (a 16 MiB pinned copy), so a small copy on another stream waits at most one piece; `0`: whole copies. |
| `copy_lead` | whole number | `0` | With the calendar (`copy_calendar=1`, the default; measurement): chunks of up to a ring's Nth, fewer and wider scans; `0`: of a fixed buffer's positions, as without it. |
| `strata_compact` | `0` \| `1` | `0` | Pack 256-dim hosted 3-bit StrataFlux copies (24 words/pos instead of 26). |
| `strata_scan` | `mma` \| `cores` | `mma` | Tensor-core (`mma`) vs FP32 (`cores`, measurement) StrataFlux scan. |
| `strata_cta2` | `0` \| `1` | `1` | A 2-bit StrataFlux copy's tensor-core scan of a round's rows past one warp's eight columns (head dims 128 and 256) on the CTA-packed kernel, each key tile loaded once for all of them, as 3- and 4-bit copies always are; `0`: a warp each, re-reading the copy (the same output bits). |
| `pageable_kv` | `auto` \| `on` \| `off` | `auto` | Spill tiered StrataFlux K/V overflow layers past the pinned host budget (WDDM non-local cap on Windows) into OS pageable RAM (`VirtualAlloc`/`mmap`) while keeping low-bit Strata copies and within-budget K/V layers pinned. |
| `pinned_host_mb` | `N` (≥ 0) | unset (auto) | Override the pinned host K/V budget in MiB for `pageable_kv=auto` (unset: the DXGI non-local budget on Windows, unlimited on Linux). |
| `strata_grid` | `range` \| `normal` | `range` | StrataFlux low-bit quantization grid mode. |
| `strata_chunk` | `N` (≥ 1) | `16384` | Selection chunk size in pairs (test/debug knob). |
| `mtp_window` | `N` (≥ 0) | `4096` | Above `8 * N` context, MTP reads last `N` positions exact (`0` = full exact device cache). |
| `mtp_copy` | `0` \| `2..4` | `2` | StrataFlux bit-width for MTP layer beyond `mtp_window` (`0` = disabled). |
| `mtp_sink` | `N` (≥ 0) | `64` | Initial sink positions kept exact for MTP when `mtp_copy=0`. |
| `mtp_ring` | `0` \| `1` | `1` | Ring buffer storage for MTP exact window: the window, one prefill pass and the sink, copied to host memory with every checkpoint as a sliding-window layer's ring is (`0` = linear slots, tests). A rewind whose window later positions overwrote in the ring is refused, and the session recomputes instead. |
| `dflash_ring` | `0` \| `1` | `1` | Ring buffer storage for sliding-window DFlash2 context K/V (`0` = linear slots, tests). A checkpoint, snapshot or rewind whose drafter window later positions overwrote in the ring is refused, and the session recomputes instead. |

### Inkling-2 Rounds

Every option here but `moe_vec`, `moe_nvfp4_rounds` and `moe_situ` changes only where and when kernels run, never a result bit. Each but `moe_nvfp4_rounds` and `moe_situ` also has a legacy environment spelling ([Environment Variables](#4-environment-variables)).

| Key | Allowed Values | Default | Effect |
|---|---|---|---|
| `moe_vec` | `0` \| `1` | `0` | NVFP4 experts with float32 inputs on column-at-a-time vector kernels (`1`) instead of bf16 inputs on tensor cores in rounds (and in prompt passes when `moe_nvfp4 < 2` or W4A4 is unavailable; prompt passes of more than 16 rows with `moe_nvfp4=2` on sm_120a still use W4A4): another arithmetic contract (both are tested against float64, [Numerics](design/numerics.md)), kept for measurement. |
| `moe_nvfp4_rounds` | `auto` \| `mma` \| `vec` \| `q8` | `auto` | The kernels NVFP4 experts take in rounds and in prompt passes of 16 rows or fewer; longer prompt passes keep the tensor cores (`moe_nvfp4`). `auto`: `q8` on an NVFP4 expert file (every routed expert GGUF NVFP4 or Q8_0, as ggml-org's Inkling-2-Mini NVFP4), with `moe_situ` and `expert_cpu_order` following it (q8x: the mapped path, the hybrid and the CPU path then give the same tokens at every placement); `mma` on any other file (UD-Q2_K_XL's NVFP4 downs too). `mma`: bf16 inputs on the tensor cores. `vec`: the float32 vector kernels of `moe_vec`, an explicit summation order the CPU reproduces, so the hybrid cold experts can take NVFP4 experts with the GPU's bits. `q8`: the GGML experts' rounds' 8-bit inputs and exact integer dots a 16-value group (llama.cpp's MMVQ arithmetic on GGML's NVFP4), whose order a CPU also reproduces. Each is its own arithmetic contract. `moe_vec_rounds` (`1`, `0`) is an older spelling of `vec` and `mma`. |
| `moe_situ` | `auto` \| `fast` \| `exact` | `auto` | The experts' activation in the 8-bit rounds and prompt passes of 16 rows or fewer (GGML block experts, NVFP4 under `q8`). `auto`: `exact` on an NVFP4 expert file under the `q8` rounds (its Q8_0 experts too), else `fast` (never `exact` by default on a file of other GGML experts). `fast`: `tanhf` and `__expf`. `exact`: a fixed sequence of rounded float32 operations a CPU reproduces (the CPU path's `expert_cpu_order=gpu`), within 8 ulp of float64. Another arithmetic contract. |
| `sc_cluster` | `1` \| `4` \| `8` | `8` | A fused sublayer's row over a cluster of this many blocks (sm_90 and later, where the device fits the cluster; otherwise, and with `1`, one block). |
| `warm` | sum of `1`, `2`, `4`, `16` | `23` | L2 warming on the expert stream during rounds: the next MoE's router (`1`), loop controller (`2`), residual query and norm (`4`), and the next attention's small weights (`16`). `0`: none. |
| `expert_prefetch` | `0` \| `1` \| `2` | `2` | Guess the next MoE's experts from the residual and prefetch their weights: in rounds of 2 or more rows (`2`), in every round (`1`) or never (`0`). |
| `guess` | `0` to `15` | `5` | One-row rounds: a second guess from the mixed residual, prefetching these planes (bits: gate and up codes `1`, their scales `2`, down codes `4`, their scales `8`). `0`: none. |
| `guess_k` | `N` (≥ 0) | `4` | Prefetch the `N` best-scored guessed experts (`0`: all `top_k`). |
| `side_loop_msg` | `0` \| `1` | `1` | Loop messages on the side stream beside the sublayer's mix (needs `side_stream=1`). |
| `side_companion` | `0` \| `1` | `1` | A sink or tap projection on the side stream beside the wide GEMM that shares its input (needs `side_stream=1`). |
| `side_kv` | `0` \| `1` | `1` | A sliding-window round's K and V projections on the side stream beside the query path (needs `side_stream=1`). |

---

## 6. HTTP Endpoints & Schemas

Base URLs: OpenAI clients use `http://127.0.0.1:8080/v1`; Anthropic clients use `http://127.0.0.1:8080`. Max request body: `64 MiB`.

### Inference Endpoints

| Method & Path | API Family | Supported Request Fields & Output Contract |
|---|---|---|
| `POST /v1/chat/completions` | OpenAI Chat | `messages` (text or array of `text`, base64 `image_url` data URI and `file` parts; [documents](#document-input)), `tools` (`strict: false` allows arbitrary JSON object args), `tool_choice` (`auto`, `required`, `none`, `{"type":"function","function":{"name":...}}`), `parallel_tool_calls`, `response_format` (`json_object`, `json_schema`), `stream`, `stream_options.include_usage`, `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `presence_penalty`, `frequency_penalty`, `accept_min_p`, `accept_typical`, `stop`, `reasoning_effort`, `enable_thinking`, `chat_template_kwargs`. Template kwargs override the corresponding request fields. Template rendering, reply grammar, and sampling defaults share the resolved boolean `enable_thinking`. Returns `reasoning_content`, `tool_calls`, and `usage.prompt_tokens_details.cached_tokens`. |
| `POST /v1/responses` | OpenAI Responses | `input` (string or items: messages with `input_text` / base64 `input_image` / `input_file`, `reasoning`, `function_call`, `function_call_output`; [documents](#document-input)), `instructions` (current request only; developer messages in `input` persist), `previous_response_id`, `store`, function `tools` (top-level or `namespace`), `tool_choice`, `parallel_tool_calls`, `text.format` (`json_object`, `json_schema`), `reasoning.effort` (`none` disables thinking), `max_output_tokens`, `temperature`, `top_p`, `top_k`, `seed`, `stream` (`response.created` … `response.completed` / `response.incomplete`), `include: ["reasoning.encrypted_content"]`. Thinking returned as `reasoning` items (`reasoning_text`). Rejects built-in/custom tool types, `background`, `conversation`, `prompt` with HTTP 400. |
| `GET`, `DELETE /v1/responses/{id}` | OpenAI Responses | Fetch or delete a stored response. Serialized JSON store cap is `256 MiB` (FIFO eviction; responses exceeding cap are returned unstored). |
| `GET /v1/responses/{id}/input_items` | OpenAI Responses | Paginated input items: `order=asc\|desc` (default `desc`), `limit=1..100` (default `20`), `after=LAST_ID`. |
| `POST /v1/completions` | OpenAI Legacy | Raw string `prompt`. Omitting `max_tokens` (or `null`) defaults to `16` tokens. |
| `GET /v1/models` | OpenAI | Lists the active model (empty list when unloaded). |
| `POST /v1/messages` | Anthropic Messages | `system`, content blocks (`text`, base64 `image`, `document` ([documents](#document-input)), `tool_use`, `tool_result`, `thinking`), `tools`, `tool_choice` (`auto`, `any`, `tool`, `none`; `disable_parallel_tool_use`), `thinking` (`enabled`/`adaptive`/`disabled`; absent: no thinking, as Anthropic's API, unless the server's `--no-think` or `--chat-template-kwargs` set `enable_thinking` / `reasoning_effort`; `budget_tokens`: the reply's thinking ends at that many tokens, the format's closing marker written and the answer following), `output_config.format` (`json_schema`; incompatible with assistant prefill), `stop_sequences`, `stream`, `max_tokens`. Reused tokens reported in `usage.cache_read_input_tokens`. **Prewarm mode:** `max_tokens: 0` with `stream: false` prefills and caches the prompt (rejects enabled thinking, `output_config.format`, or required tool use with HTTP 400). |
| `POST /v1/messages/count_tokens` | Anthropic Messages | Returns prompt token count for a Messages payload without generating (including expanded vision tokens when a vision encoder is loaded). |

For image input, load a `qwen35` or `qwen4exp` target with its `qwen3vl_merger` projector, or an `inkling2_loop` target with its `inkling2v` projector. The Hub can fetch it automatically, or select a local companion with **Use as projector**. The dashboard accepts pasted or dropped images. In a user message, send one of these content blocks alongside a text instruction (replace `BASE64` with the encoded PNG bytes).

| Endpoint | Image content block |
|---|---|
| `/v1/chat/completions` | `{"type":"image_url","image_url":{"url":"data:image/png;base64,BASE64"}}` |
| `/v1/responses` | `{"type":"input_image","image_url":"data:image/png;base64,BASE64"}` |
| `/v1/messages` | `{"type":"image","source":{"type":"base64","media_type":"image/png","data":"BASE64"}}` |

### Document input

PDF, Word (`.docx`, `.docm`), PowerPoint (`.pptx`, `.pptm`), Excel (`.xlsx`, `.xlsm`) and text files (`text/*`,
JSON, XML, YAML, TOML, CSV, source code) can be sent in user messages and in tool results (an Anthropic `tool_result`,
a Responses `function_call_output`, an OpenAI `tool` message). Claude Code's Read tool on a PDF works this way. The
server reads each file in process, with no external tool or library, and the model gets its text:

| Endpoint | Document content block |
|---|---|
| `/v1/chat/completions` | `{"type":"file","file":{"filename":"r.pdf","file_data":"data:application/pdf;base64,BASE64","pages":"1-5,8"}}` |
| `/v1/responses` | `{"type":"input_file","filename":"r.pdf","file_data":"data:application/pdf;base64,BASE64","pages":"1-5,8"}` (or `file_url` with a data URI) |
| `/v1/messages` | `{"type":"document","source":{"type":"base64","media_type":"application/pdf","data":"BASE64"},"title":"r.pdf","context":"...","pages":"1-5,8"}` |

Anthropic's `source` can also be `{"type":"text","media_type":"text/plain","data":"..."}`, or
`{"type":"content","content":[...]}` (text and image blocks, in order). OpenAI's `file_data` can be bare base64. The
media type comes from the block, else from the file name, else from the bytes. `pages` (an extension) selects PDF
pages or presentation slides: numbers from 1, ranges such as `2-4`, or `3-` for the rest.

A document becomes a span of the user's text, on lines of its own (a line break is put before it when the text
before it ends without one):

```text
<document name="r.pdf" pages="12" selected="1-5,8">
<context>Anthropic's context, when given</context>
[page 1]
...
</document>
```

The tag carries `pages="N"` for a PDF, `slides="N"` for a presentation and `sheets="N"` for a workbook. Text is
marked `[page K]`, `[slide K]` (presentation order) and `[sheet NAME]`. A Word table, a slide table or a sheet row is
one line, with its cells separated by ` | `. A PDF page with fewer than 200 characters of text that draws a raster
image of at least 128 pixels a side counts as scanned. When the model reads images, the page's image follows its
marker (`[page K: scanned, as an image]`, or `[page K, with its image]` when it has some text). A JPEG goes as it is;
Flate or raw samples in gray, RGB, CMYK or indexed color go as a BMP, at most 2048 pixels a side. An image drawn on
several pages is decoded once and sent with each of them. At most 64 page images, of 256 MiB in all (an image counted
each time it is sent), go with the documents of one request; the pages past that read `[page K: no text; ...]`. A
decoded image is kept only while it is sent: the first that does not fit is released, and no page image after it is
decoded. Without vision, a scanned page reads `[page K: no text]`. The C API
reads documents with the loaded model's vision. `flyx bench --prompts` and `flyx template` read their messages
before a model is loaded, so scanned pages read as having no text there.

The PDF reader takes cross-reference tables and streams, object streams, and FlateDecode, LZWDecode, ASCIIHexDecode,
ASCII85Decode and RunLengthDecode streams with PNG or TIFF predictors. For text it uses ToUnicode maps and the
Standard, WinAnsi and MacRoman encodings with `/Differences`, and the text operators (`Tj`, `TJ`, `'`, `"`, `Td`,
`TD`, `Tm`, `T*`) with their positions, which give line breaks and spaces. A damaged cross-reference is rebuilt by
scanning the file. Text in annotations (form field values, comments) is not read.

The document text is the user's text, never template text, so special tokens written in a document are read as plain
text. The wrapper's markup stays the server's: `name` (cut at 1024 bytes), the context and sheet names have `&`, `<`,
`>` and `"` written as entities, and a `</document` in a document's text, in any case, is written `&lt;/document`, so
the text cannot close its wrapper early. Parsing is deterministic: the same bytes, `pages`, vision setting and page-image allowance give the same prompt
text, byte for byte. A cache keeps the last 32 documents parsed (64 MiB), keyed by the file's SHA-256, its `pages`,
the vision setting and the page images the request still allows. A conversation that sends a document on every turn
therefore reads it once and keeps its prompt prefix and K/V reuse (`totals.documents` in `GET /v1/telemetry`).

Reading a document is bounded as it happens, not afterwards: each reader stops the moment one of these runs out.

| Bound | Limit | Counts |
|---|---|---|
| One stream or archive member | 64 MiB | its decompressed bytes |
| Bytes taken out of one document, or kept from it | 256 MiB | every stream decoded, a raw (unfiltered) stream's copy included each time it is read, every archive member, a page's content streams together (at most 64 MiB a page), the strings and names of the PDF objects kept, a workbook's shared strings (32 bytes each and their text) |
| Objects kept while one document is read | 1,048,576 | PDF objects, CMap entries, font widths, object stream index entries, a workbook's shared strings; an operator's operands at most 131,072 more |
| Page content interpreted | 512 MiB | each page's content streams, and a form's each time it is drawn |
| Steps of reading one document | 134,217,728 | tokens, operators, glyphs, dictionary lookups, page-tree visits, XML elements and text, DEFLATE blocks (a block with its own code tables 64), decoded image pixels / 64, and every 16 bytes scanned (white space, comments, strings, names, XML, filters' input and output, searches) |
| Time reading one document | 10 s | checked every 4096 steps (64 KiB of bytes scanned) |
| Nesting | 256 elements, 32 tables | of an Office document's XML, and of Word tables inside tables |
| Pages, slides or sheets read | 600 | of one document; a `pages` value of at most 256 bytes |
| Text of one document | 16 MiB | counted before it is written: each page with its marker, each paragraph, table separator, slide marker, sheet cell, row separator (one per column up to the row's last, empty ones too) and sheet marker |
| Text of one request's documents | 16 MiB | as wrapped: the `<document>` markup, the context and the defused text |
| Decoded bytes of one request's documents | 64 MiB | |

Object stream entries that name the same offset are dropped after the first, and each object ends where the next one
starts, so no two objects are read from the same bytes; in a file whose cross-reference was rebuilt by scanning, each
object likewise ends where the next object found starts. At most 2 documents are read at once in the process; a
request with another waits for its turn, and its 10 s start when it gets one.

A request body over 64 MiB is refused before it is read (HTTP 413), so a base64 document can hold about 48 MiB. These
requests get HTTP 400, with the document named in the message:

- a document is over 64 MiB once decoded, or a request's documents together;
- any bound in the table above runs out (the message names it: "expands past its limits", "holds too many objects",
  "draws more than 512 MiB of page content", "is too complex to read", "nests its markup more than 256 levels deep",
  "holds more than 16 MiB of text", "the request's documents hold more than 16 MiB of text"); a ZIP member over 1 MiB
  that would expand more than 500 times its compressed size is a zip bomb, refused before it is inflated;
- more than 600 pages, slides or sheets at once, or a malformed `pages` value, one longer than 256 bytes, or one past
  the last page;
- an encrypted (password-protected) or damaged PDF, a legacy binary `.doc`/`.xls`/`.ppt`, an Excel binary workbook
  (`.xlsb`), or a ZIP that is not an Office file;
- text that is not UTF-8 (UTF-16 with a byte order mark is read), text with NUL bytes, or more than 16 MiB of text;
- any other media type (images go in image blocks);
- a `file_id` (the server keeps no uploaded files), or a URL that is not a `data:` URI. Remote and local URLs are never
  fetched or opened, as for images.

An Anthropic `content` source is the client's own blocks: its text counts against the request's 16 MiB of document
text like a file's. A document block's `citations` are not produced (the field is accepted and ignored), and a
document block in a Messages `system` prompt is dropped, as other non-text system blocks are. A document that is
refused is read again if it is sent again: only documents read are cached.

### Management, Telemetry, and Hub Endpoints

`GET /health` answers anyone who reaches the port. `GET /v1/telemetry` and `GET /v1/load` take the API key when one is set (HTTP 401 without it); without `--api-key`, they answer direct loopback clients and direct, unforwarded LAN clients sending a trusted `Host` matching the socket/listener address or configured/system hostname (HTTP 403 otherwise; cross-site browser requests are blocked). The others (`/v1/requests`, `/v1/logs`, `POST`/`DELETE /v1/load`, `/v1/unload`, `/v1/hub/*`, `/v1/settings/network`) are for this machine, with `--api-key` for the key's holder, or from a direct, unforwarded LAN client when bound to a non-loopback address with `--no-auth` or the saved `remote_manage` toggle enabled (HTTP 403 otherwise; cross-site browser requests are always blocked, loopback listeners require a loopback `Host`, and keyless LAN management requires a `Host` matching the socket/listener address or configured/system hostname while non-browser LAN inference clients keep flexible `Host` handling). `POST /v1/hub/config` always requires this machine or `--api-key`. This machine means a connection from the loopback address that no proxy passed on: a request carrying `Forwarded`, any `X-Forwarded-*` header, `X-Real-IP`, `Via`, `CF-Connecting-IP` or `True-Client-IP` is never treated as loopback or unforwarded LAN. An opaque TCP tunnel or a proxy that strips forwarding headers cannot be detected from HTTP headers alone, so always set `--api-key` behind a reverse proxy or tunnel.

| Method & Path | Behavior & Response Fields |
|---|---|
| `GET /health` | `{"status":"ok", "model": ID\|null, "queued": N, "loaded": bool, "load": state}`; `503` with `"status":"error"` and `"error"` once the GPU's context failed (a sticky CUDA error: an illegal address, a launch failure, an unknown error), after which every request is refused (`503`, the same message) until flyx restarts |
| `GET /v1/telemetry?recent=N` | Schema version 1 live metrics snapshot (`recent` default `20`, max `100`). See [docs/monitor.md](monitor.md). |
| `GET /v1/requests?limit=N` | Last ≤ 50 finished requests (in-memory only; supports `ETag` / `If-None-Match` → 304). Fields: `enabled`, `requests[]` (`id`, `api`, `model`, `started_at`, `finished_at`, `stream`, `status`, `error`, `usage`, `ttft_ms`, `request`, `reasoning`, `content`, `tool_calls`, optional `timing`, `cancel_reason`, `client_hints`). Clips large request/reply strings (64 KiB cap; down to 1 KiB if body > 256 KiB); of a reply's tool calls the first 64 are kept, each argument string clipped at 64 KiB. |
| `GET /v1/logs?after=SEQ&limit=N` | Last ≤ 2000 stderr lines (8 KiB/line, in-memory; default `limit=500`). Returns `enabled`, `lines[{seq, t, text}]`, `next`, `missed`. |
| `GET /v1/load` | Current load/served status: `state` (`none`, `fetching`, `loading`, `ready`, `failed`), `progress`, `error`, `fallback` (always `null`: a model that fails to load is not replaced by the one served before; kept for clients that read the field), `degraded` (list of `{kind, from, to, detail}` VRAM adjustments made during elastic load; empty when full settings fit), `notes`, `drafters` (actively loaded drafters), `suggested` (the verified drafters for the served model it was not given, as `/v1/hub/files` gives `known_drafters`: `[{repo, kind, base, exact, relation, size, tok_s}]`, `tok_s` for the model served), `vision_projector` (`{from, size}` or `null`), active options (`loaded`: the load as it was asked, for a reload), `loaded_file` (the model file served, an absolute path, whatever name or path the load was given), and `remembered` saved settings. |
| `POST /v1/load` | Async model load/switch (HTTP 202; HTTP 409 if another load is active). Body: `{"model", "drafters", "ctx" (N\|"max"), "drafter", "speculative", "kv" ("fp8"\|"16"\|"auto"), "kv_ram", "kv_gpu" (positions\|"auto": as many as fit, whatever the server's `--kv-gpu`; null/absent: the server's own), "vram_reserve" (GB\|"auto"), "ram_reserve" (GB\|"auto"), "width", "draft_trees" (`true`, `false`, or `null`/absent: the drafter's default, as saved), "lookup", "draft_head", "draft_weights" ("auto"\|"nvfp4"\|"q8"\|"exact"), "lora" (a PEFT adapter's folder or Hub name; null: none), "shards" (paths of the model's other files, `--shard`; null/absent: none), "vision", "mmproj", "vision_device" ("disk"\|"host"\|"gpu"\|"auto"), "vision_quant" ("q8"\|"exact"\|"nvfp4"), "vision_max_tokens", "name"}` (`"kv": "auto"`: the engine's default cache type, whatever the server's `--kv`; the dashboard's auto choice sends it). Fetches while current model serves; on load failure after unloading, stays in `state: "failed"` with no model served. Saved settings in `serve.json` always keep the requested configuration even if tight VRAM caused elastic load adjustments. `DELETE /v1/load` aborts an in-progress fetch. |
| `POST /v1/unload` | Stops active requests and unloads model (`state: "none"`, inference returns 503). Preserves `serve.json`. HTTP 409 if loading. |
| `GET /v1/device/processes?kind=vram\|ram` | On-demand list of other applications occupying GPU VRAM (`kind=vram`, default) or host RAM (`kind=ram`): `kind`, `supported`, `can_close`, `device`, `mem_total`, `mem_used`, `mem_free`, `own_bytes`, `others_bytes`, `system_bytes`, `idle_igpu`, `apps[]` (`id`, `name`, `process`, `bytes`, `local_bytes`, `processes`, `closable`, `reason`). |
| `POST /v1/device/close` | Closes (`{"id", "force": false, "kind": "vram"\|"ram"}`, default graceful `WM_CLOSE`/`SIGTERM`) or force-quits (`"force": true`) an application currently listed by `GET /v1/device/processes`. Loopback requests only (HTTP 403 otherwise); refuses system processes, ancestor processes running FLYX, and other users' processes (HTTP 403). Answers `{"status": "closed" \| "still_running" \| "no_window", "windows_signaled", "name", "snapshot"}`. |
| `POST /v1/agents/launch` | Starts a coding agent against the served model in a new Windows PowerShell window on the server's machine (body `{"agent": "claude" \| "codex", "dir"}`). For Claude Code, the optional `permission_mode` accepts `default`, `acceptEdits`, `auto`, or `bypassPermissions`. Omitting it uses Claude Code's settings. Without `dir`, the desktop's folder dialog asks for the project folder. The server writes the command itself (the Integration page's, Codex's profile as `-c` overrides, no file of the user's written); an API key reaches the window as `FLYX_KEY` in its environment, never on a command line. Answers `{"launched": true, "dir"}`, or `{"launched": false}` when the dialog is cancelled. Loopback requests only (HTTP 403 otherwise); HTTP 409 with no model served, a dialog already open, or (Codex) a model id with one of `" & \| < > ^ %`, which PowerShell or `codex.cmd`'s cmd.exe cannot pass on; Codex is run as `codex.cmd` or `codex.exe`, so a system that runs no PowerShell scripts still starts it; HTTP 501 where no window can be opened (not Windows, SSH, a service). `telemetry.server.agent_launch` lists the agents it can start. |
| `GET /v1/settings/network` | Returns the saved `lan_access`, saved/active `remote_manage`, `remote_manage_effective` (true only when `serving_lan` is true, no API key is set, and `--no-auth` or `remote_manage` is active), `no_auth_from_cli`, `api_key_set`, effective `listen_host` and `port`, `serving_lan`, `host_from_cli`, `restart_required`, client `api_urls`, and `settings_error` (null, or why `serve.json` was not read: its lock held by another flyx server, or the file unreadable, not JSON or no object, which a save then leaves as it is; the values are then the last this server read or wrote). Both network settings operations require management access. |
| `POST /v1/settings/network` | Updates `lan_access` (takes effect on next launch; HTTP 409 if `--host` was passed) and/or `remote_manage` (takes effect immediately while `serving_lan` is active, else after LAN access is enabled and flyx is restarted; HTTP 409 if `--no-auth` or `--api-key` is active), persists in `serve.json`, and returns the updated network settings. |
| `GET /v1/hub/config` | Returns the active Hugging Face Hub endpoint configuration: `{"endpoint", "default_endpoint", "source" ("setting"\|"HF_ENDPOINT"\|"default"), "offline"}`. |
| `POST /v1/hub/config` | Updates the active Hugging Face Hub endpoint (`{"endpoint": URL}` or `""` to reset), normalizes/validates the URL, persists it as `hub_endpoint` in `serve.json`, and returns the updated config JSON. Requires loopback or `--api-key` (never keyless LAN); `HF_TOKEN` is never forwarded to runtime-saved mirrors or `http://` URLs. HTTP 400 on invalid URLs. |
| `GET /v1/hub/search?q=TEXT&sort=S&limit=N&cursor=C&arch=A` | Lists HF repos holding GGUF files whose names match `q` and, after them on each page, the matching drafters whose files are safetensors (DFlash2, DFlash, DSpark, DSpine, EAGLE-4 configs: a drafter is one by what the Hub says of its config or GGUF architecture, never by words of the query). The two are lists of their own, each in `sort`'s order and up to `limit` long: a page can hold twice `limit` rows (one more where a `q` naming a repository, `org/name`, is looked up directly on the first page) and is not one list sorted across both. Each repository is on a page once, and an `org/name` repository shown on the first page is on no later page; the paging keeps no other state, so a repository the Hub's listing moves between two requests (or a drafter the Hub lists without its GGUF architecture, in both lists) can come again. `next_cursor` (opaque) resumes both; a drafter list the Hub does not answer beside GGUF results ends with that page, and the only list left unanswered returns the Hub's error (`429` with `Retry-After`, `502`), the same `cursor` good to ask again; a cursor of this search's form that is not one is `400` (`sort`: `trending` (default), `downloads`, `likes`, `updated`, `created`; `limit` 1-100, default 20; `cursor` from previous `next_cursor`): `{"query", "family", "architectures", "arch", "endpoint", "next_cursor", "models": [{"id", "downloads", "likes", "updated", "created", "pipeline", "gated", "cached", "architecture", "runs", "drafter"}]}`. Without `q`, browses supported architectures (`"family": true`), optionally narrowed to `arch`. Returns typed HTTP errors (`400`, `403`, `404`, `429` with `Retry-After`, or `502` when unreachable / `HF_HUB_OFFLINE`). |
| `GET /v1/hub/files?repo=ORG/NAME[@REV]` | Lists a HF repo's GGUF quants (preserving `@REV` in `ggufs[].name`, `flyx[].name` and `companions[].name` when pinned), sizes, cache status (`ggufs[].disk`: the cached file's path, else `null`), `flyx` (a repository of `.flyx` tiers, `flyx pack`'s, and no GGUF model nor `config.json` with safetensors: `[{name, quant, file, size, cached, disk}]`, `name` the one that loads it, `org/name:QUANT`, or `org/name:FILE` where two tiers carry one quantization or a file's name carries none; a cached drafter's `.flyx` is no tier), `mtp` and `mmproj` defaults, full `companions` list (`[{name, path, file, kind, drafter_kind, size, cached, disk, default}]` covering drafters, `kind` `mtp`, `dflash2`, `dflash`, `dspark`, `dspine` or `eagle4` (from a cached file's header, else its name), `drafter_kind` the same from a cached file's header alone (`""` otherwise: the mode a load may be told), and `mmproj` projectors; no projector is listed, and `mmproj` is `null`, for a repository whose architecture this build reads no vision for; the default DSpark drafter is the one a load takes by default), `known_drafters` (the verified drafters for its base models, `[{repo, kind, base, exact, relation, size, tok_s}]`: `exact` for one made for this repository, else inferred from a base model it names, `relation` how the Hub says it was made from it; each tier the fastest first, `tok_s` this machine's own mean decode speed drafting with it for this repository's models, `null` before a run: [models.md](models.md)), `drafter` (a drafter repository's `size` and `kind`), `drafter_repo` (`true` for `general.architecture=dflash` GGUF drafter repos), `endpoint`, `info` (`downloads`, `likes`, `updated`, `license`, `pipeline`, `gated`, the GGUFs' `architecture`, `context`, `parameters`; `null` when answered from the cache), `runs` (whether this build opens that architecture; `null` if unknown) and `build_architectures`. |
| `GET /v1/hub/cached` | Lists all cached HF snapshots (`org/name:QUANT` or `org/name:QUANT@COMMIT`, a repository's `.flyx` tiers each by its file, `org/name:FILE`, which loads it whatever the snapshot leaves out, and a drafter's `.flyx` with `"kind": "drafter"`; GGUF models (a `.flyx` carries its own drafter) with `"mmproj": "in-repo"` (only for a model of an architecture this build reads vision for) or `"dflash2": "in-repo"` for companions in the same snapshot, and `"mtp": "in-repo"` for a separate MTP layer in any cached snapshot of the repository) and local `--models-dir` files (each tagged with its configured `"root"`), plus `"dirs"` (canonicalized `--models-dir` roots) and `"win_paths"` (server path semantics); a vision projector, cached or local, is listed with `"kind": "mmproj"`. Every GGUF is classified by its header (read once and cached), its name deciding only where the header cannot be read: a drafter is listed with `"kind": "drafter"` and its `"drafter_kind"` (`mtp`, `dflash2`, `dflash`, `dspark`, `dspine` or `eagle4`): a drafter's directory, an `mtp-*.gguf`, and any GGUF whose header says `general.architecture=dflash` (`dspark` with `dflash.has_markov_context`), cached or local; and its `"drafter_mode"`, the kind its header (or a drafter directory's config) proves, which is what a load is told (`""` where only the name says: an `mtp-*.gguf` of an ordinary model with no MTP layers is `drafter_kind` `mtp`, `drafter_mode` `""`); a model's entry its `known_drafters`, as `/v1/hub/files` gives them, for the repositories its file says it comes from. LoRA adapters are listed with `"kind": "lora"` (a PEFT folder, or a cached repository's `org/name[:FOLDER]`), which `"lora"` of `POST /v1/load` takes. |
| `GET /v1/hub/drafter?name=NAME` | The drafter a path or a Hugging Face name holds, as its own fields say: `{"name", "kind"}` (`mtp`, `dflash2`, `dflash`, `dspark`, `dspine`, `eagle4`; `null` when they say none). A path is read from its header (a GGUF's `general.architecture`, a drafter directory's `config.json`, a `.flyx` file's `draft`), a Hub name from what the Hub says of the repository (a drafter repository's `config.json`) and, for a GGUF, from the header of the file it selects once that is in the cache (`null` until then: a `dflash` GGUF is DFlash2's or DSpark's by its header alone, and the dashboard then leaves the mode to the loader); nothing is fetched, and no name is read for a kind. `400` for a `name` that is neither, `404` for a Hub name the Hub does not have. |
| `GET /v1/hub/loras?base=ORG/NAME` or `?model=NAME` | The LoRA adapters Hugging Face lists as made for a base model (`filter=base_model:adapter:BASE`), most downloaded first: `{"base", "from", "models": [{"id", "downloads", "likes", "updated", "gated", "cached"}], "next_cursor"}`. With `model` (a Hub name or a file of the HF cache) the base is that repository's model card's first `base_model` (`"from": "model card"`), or the repository itself; for another file `"base": null`. `limit` (1–100, default 30), `cursor`. HTTP 502 when the Hub cannot be asked (offline, unreachable). |
| `GET /v1/hub/lora?repo=ORG/NAME[@REV]` | A repository's adapters, one per folder with an `adapter_config.json` (at most 32): `{"repo", "revision", "adapters": [{"folder", "name", "rank", "scale", "base", "targets", "linears", "layers", "size", "why"}]}`. `name` is what `--lora` and `"lora"` take; `why` is `null` when `--lora` reads it, else the reason a load would give: the config (at most 64 KiB) checked as a load checks it, and the tensors' names, dtypes, rank and pairs (each linear's `lora_A` with its `lora_B`, as a load pairs them) from the safetensors header alone (two ranged requests). Both are read into memory: nothing is downloaded to the cache. `base` and `targets` are the config's strings (a regex `target_modules` is one), cut at 120 bytes. |
| `GET /v1/hub/dir?path=PATH` | Browses a folder of the server's machine: `{"path", "parent", "kind": "dir", "dirs": [{"name", "path"}], "models"}` with its subfolders and the `.gguf`/`.flyx` model files in it and two folders down (entries as in `/v1/hub/cached`, loadable by `name`). A model file's path answers `"kind": "file"` with that file. Without `path`: `"kind": "start"` with where to begin (`--models-dir` folders, the home directory, on Windows the local disks). Remote requests refuse Windows UNC/device paths, mapped network drives (`DRIVE_REMOTE`), and reparse points / symlinks targeting them outside `--models-dir`. HTTP 404 for a path that is neither. |
| `POST /v1/hub/dir` | Opens the desktop's own folder dialog on the server's machine (body `{"title", "start"}`, both optional) and waits: answers as `GET /v1/hub/dir` for the folder chosen, `{"path": null}` when cancelled. Loopback requests only (HTTP 403 otherwise); HTTP 501 where no dialog can be shown (SSH session, no display, a service; Linux needs `zenity` or `kdialog`); HTTP 409 while one is open. |
| `DELETE /v1/hub/cached?name=NAME` | Deletes a cached HF snapshot + unreferenced blobs (`{"deleted", "freed"}`). Refuses active models (409) and `--models-dir` files (400). |
| `GET /`, `GET /dashboard` | Browser dashboard UI (non-browser clients at `/` get JSON endpoint index). |

To load Inkling and discover its DSpark and vision projector companions, post `{"model":"unsloth/Inkling-2-Mini-GGUF:UD-IQ3_XXS"}` to `/v1/load`. To choose files explicitly, pass their paths in the `drafters` array and the mode in `drafter`. A 202 starts the operation. Poll `GET /v1/load` until `ready` or `failed`. **Draft with it** applies a companion to the chosen target. Local and cached GGUF classification uses header metadata, including the Markov discriminator. Remote listings can use repository metadata and filenames until the file is available locally.

### Semantics & Error Codes Agents Should Expect

| Condition | Behavior / HTTP Status |
|---|---|
| Unloaded server | `503` until a model is loaded. |
| Context length exceeded | `400` before stream starts: OpenAI `context_length_exceeded` (`"This model's maximum context length is ..."`), Anthropic `"prompt is too long: N tokens > M maximum"`. If queued > 10 s on a streamed request, delivered as an in-stream error event. |
| Unsupported modality / tool format | `400` for remote image or document URLs, images sent when no vision encoder (`--mmproj`) is loaded, audio/video inputs, documents the server cannot read ([document input](#document-input)), or `tools` on a model whose template has no supported tool-call format. Request fields not listed above (`logprobs`, `logit_bias`, `repetition_penalty`, `min_p`, the legacy `functions`, ...) are ignored. |
| Auth failure | `401` (invalid/missing API key); `403` (remote client accessing local-only management endpoint without API key). |
| Request superseded (same conversation retry) | Running request cancelled (`cancel_reason: "superseded"`). A legacy `/v1/completions` prompt never supersedes another request, nor is it superseded: raw text carries no conversation, so two clients sending the same or overlapping prompts each get their own reply. When both requests carry a conversation id, different ids never replace each other: on `/v1/chat/completions` the id is the session key ([Session affinity](#session-affinity)), on `/v1/messages` `x-claude-code-session-id` with `x-claude-code-agent-id`, on `/v1/responses` the `thread-id` header. Equal ids, or a request without one, are compared by their messages. Anthropic queued/non-streaming returns `409` (`conflict_error`, `x-should-retry: false`); OpenAI Responses returns `status: "incomplete"` / `response.incomplete`. |
| Client isolation headers | Claude Code session/subagent headers and Codex `thread-id` headers isolate independent threads even with identical prompt histories. |
| Session affinity headers | A request naming its session (`x-flyx-session-id`, `x-session-id`, `x-claude-code-session-id`, `x-codex-session-id`, `x-conversation-id`, `thread-id`, then the body's `prompt_cache_key`) prefers the resident slot and checkpoints its session last used, and never takes or waits for another session's slot because their prompts match. See [Session affinity](#session-affinity). |
| Default sampling | Each field inherits the CLI override, the model's mode-aware recommendation, verified checkpoint profile, flat file metadata, then a truncated fallback. Explicit request fields take priority. See [Sampling defaults](#sampling-defaults). |
| Grammar enforcement | Enabled automatically when `tools` or `response_format` / `output_config.format` is set. Compiled once per tool/schema set and cached; checked after each speculative round with rollback on rejected tokens. |
| Tools or a schema no grammar can be made from | `400` (`invalid_request_error`, the message beginning `reply grammar:`) when the request requires the grammar (`response_format`, `tool_choice` `required` or a named tool); with `tool_choice: auto` the request runs unconstrained and the server logs why. |
| Browser clients (CORS) | A page of an allowed origin (see `--cors`) may call `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/models` and `/health`: its preflight (`OPTIONS`, which carries no key) is answered `204`, Chrome's `Access-Control-Request-Private-Network` included, and answers carry `Access-Control-Allow-Origin` with that origin. A page of any other origin gets `403`, whose message and the server's log name the `--cors` value that would let it in. The model panel, the request log, the logs and the telemetry are never another origin's, whatever `--cors` says. A request without an `Origin` (an SDK, `curl`) is as before. A page of a public site also needs the browser's own leave to reach this machine: Chrome and Edge ask the user before a public page may call a loopback address (Local Network Access), whatever the server answers; a page served from this machine is not asked. |
| Request limits | Body over 64 MiB: `413` (chunked bodies included). JSON nested more than 64 levels deep: `400`. Request target over 8 KiB: `414`. A client that sends nothing for 30 s is disconnected. |
| Server stopped serving before the request ran | `503` for a request still queued when the model is unloaded or switched, or that waited in the queue past `--queue-timeout`: send it again. |

---

### Session affinity

Without a session key, a request goes to the resident slot whose history its prompt continues furthest. Two agents
that share a long system prompt and the same first question then look like one conversation: the second can take over
or wait for the first's slot. A request that names its session keeps to that session's slots instead.

The server reads the key from the first of these that holds a value: the headers `x-flyx-session-id`, `x-session-id`,
`x-claude-code-session-id`, `x-codex-session-id`, `x-conversation-id` and `thread-id`, then the body field
`prompt_cache_key` (OpenAI Chat Completions and Responses). `prompt_cache_key` comes last because a client may give one
key to several conversations that share a prefix. A Claude Code subagent's `x-claude-code-agent-id` is part of the key,
so a main agent and its subagents keep separate slots. Anthropic's `metadata.user_id` is not read: it names a user,
who may run many conversations at once. The value is trimmed of spaces and tabs. A value longer than 512 bytes, or one
with control characters, is ignored, and the next source is tried. The server keeps only a SHA-256 digest of the value,
never the value itself. Logs (`-v`) and `GET /v1/telemetry` show the digest's first 8 hex digits.

With a key, slot selection works as follows:

1. The request continues the best slot its own key last ran, when the prompt continues that slot's history by the
   usual test (it shares the history up to the end of the first user message, or most of the turns after the system
   prompt).
2. Otherwise, it can continue a slot no key ran, by the usual test. It can also continue another key's idle slot whose
   whole history the prompt extends, such as a conversation resent under a new session id. Nothing of that
   conversation is lost: its history is the start of this prompt.
3. Otherwise, it takes a new slot while the slot ceiling (`--sessions`) and both byte budgets allow one.
4. When all slots are taken, it takes the place of an idle slot. It prefers its own key's slot that shares its prefix,
   then a keyless slot sharing the most, then the least recently used slot of other keys. Its own key's other slots go
   last: they hold the conversation it is about to come back to. It never waits for a busy slot of another session.
5. A conversation that outgrows its slot moves to a larger one, and the new slot stays its key's.

Parked checkpoints are found by their tokens, and the snapshot cache keeps one snapshot per token prefix. A session's
own parked checkpoint is therefore the one that holds the most of its prompt. A request without a key chooses exactly
as before, whatever keys the slots hold.

On `/v1/chat/completions` the key is also the conversation identity a new request is compared by before it replaces a
running one: two chat requests with different keys, from any of the sources above, never replace each other. On the
other endpoints the key affects placement only. `/v1/messages` reads its identity from `x-claude-code-session-id` with
`x-claude-code-agent-id`, and `/v1/responses` from the `thread-id` header, so two Messages requests that differ only in
`x-flyx-session-id` and send the same messages still replace each other. Ids decide only when both requests carry one:
equal ids, or a request without one, are compared by their messages.

### Sampling defaults

Interactive `flyx chat` and the HTTP generation routes resolve temperature, top-p, top-k and additive penalties per field. From highest to lowest priority:

1. An explicit request value. HTTP `top_p: 0` requests top-k 1. A null field inherits.
2. An explicit startup flag such as `--top-k 0`.
3. The target file's `recommended.sampling` map for the selected mode, then its `default` map. Mode names are `thinking`, `non_thinking` and `thinking_coding`. With thinking enabled, HTTP clients can send `"sampling_profile": "thinking_coding"` for precise coding or `"sampling_profile": "thinking"` to switch back to general thinking on a server started with `--sampling-profile thinking_coding`.
4. The publisher's per-mode profile for a recognized official checkpoint. An official checkpoint is identified by its repository (`source.repo`), a GGUF name with matching upstream provenance, or a `.flyx` conversion from HF safetensors whose directory name and `source.base_models` match the official checkpoint (including pure post-training quantization conversions such as `Qwen3.5-4B-NVFP4`). A declared fine-tune, attached adapter or architecture name alone cannot select it.
5. Explicit `generation.sampling` fields from HF conversion, then GGUF `general.sampling.temp`, `.top_k` and `.top_p`. At this layer `do_sample: false` sets temperature to zero.
6. Missing fields inherit temperature .6 for thinking or .7 for non-thinking, top-p .95, top-k 20 and zero penalties.

For coding sessions use `flyx serve MODEL --sampling-profile thinking_coding` or `flyx chat MODEL --sampling-profile thinking_coding`. On verified Qwen3.5 this selects .6/.95/20/0 for thinking. Requests with thinking disabled still use the non-thinking row, and an HTTP request with thinking enabled can still pass `"sampling_profile": "thinking"` to use the general thinking row. Numeric startup and request overrides apply to the selected row.

Verified Qwen3.5 general thinking uses temperature 1, top-p .95, top-k 20 and presence 1.5. Non-thinking uses .7/.8/20/1.5. The 0.8B text exception uses 1/1/20/2 with thinking off. With image input, 0.8B uses .7/.8/20/1.5 with thinking off and .6/.95/20/0 with thinking on. Qwen3 uses .6/.95/20/0 with thinking on and .7/.8/20/0 with thinking off. These mode-specific values take priority over a checkpoint's flat generation config. A publisher can customize each row in a `.flyx` recommendation. [Qwen3.5](https://huggingface.co/Qwen/Qwen3.5-27B#best-practices), [Qwen3.5-0.8B](https://huggingface.co/Qwen/Qwen3.5-0.8B#best-practices) and [Qwen3](https://huggingface.co/Qwen/Qwen3-8B#best-practices)

The load log and `GET /v1/telemetry` publish `sampling_defaults`. Each mode lists the effective `value` and `origin` for every field. A server without a selected model returns null. The `warnings` list identifies invalid file settings and active values requested for unsupported samplers such as `min_p` and `penalty_repeat`. The CLI `run` and `bench` commands and zero-initialized C API requests retain greedy decoding.

## 7. Coding Agent Integrations

The dashboard's **Integration** page (`http://127.0.0.1:8080/`) generates exact shell commands pre-filled with your host, port, API key, loaded model ID, and context size for **Claude Code**, **Codex CLI**, **DeepSeek Harness**, **OpenCode**, and **Pi**. On Windows, with the browser on the server's machine, **Open in PowerShell** starts Claude Code or Codex CLI in a project folder you pick (`POST /v1/agents/launch`). For any other agent, its **Others** entry gives a text to paste to the agent (base URLs, model ID, context, how the key is passed) by which it sets itself up.

The Claude Code guide defaults to `bypassPermissions`, so tool calls generally run without asking for approval. Choose `acceptEdits` to allow project edits and prompt for other commands as needed. The permission picker applies to both the copied command and **Open in PowerShell**. Choosing `auto` lets a model review commands. On a single-slot server, those reviews can displace the active conversation and cause another prefill.

Quick environment templates:

```sh
# Claude Code (Anthropic Messages API)
export ANTHROPIC_BASE_URL=http://127.0.0.1:8080
export ANTHROPIC_AUTH_TOKEN=local-key   # or server's --api-key
export CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096

# OpenAI-compatible SDKs / Codex / OpenCode
export OPENAI_BASE_URL=http://127.0.0.1:8080/v1
export OPENAI_API_KEY=local-key
```

> For long Claude Code sessions on a single GPU slot, pass `--kv-disk ./flyx-cache:40` to `flyx serve`. `flyx` writes incremental prefix snapshots (honoring Anthropic `cache_control` breakpoints) so title/permission sub-requests do not force a full re-prefill.

---

## 8. Python and C APIs

### Python (`python/flyx/__init__.py`)

Zero external dependencies (`ctypes` over `libflyx.so` / `flyx.dll`, `FLYX_API_VERSION = 3`). Automatically locates the native library inside wheels or unpacked release archives; override via `lib=` or `FLYX_LIB`.

```python
import flyx

eng = flyx.Engine("~/models/qwen35-4b.flyx", lib="~/flyx-build/bin/libflyx.so")
s = eng.session()

city_schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
weather_tool = {"type": "function", "function": {"name": "get_weather", "parameters": city_schema}}

# Tool call (schema-constrained)
reply = s.chat_full(
    [{"role": "user", "content": "Look up the weather in Paris."}],
    tools=[weather_tool],
    tool_choice="required",
    parallel_tool_calls=False,
    enable_thinking=False,
    max_new_tokens=128,
)
print(reply["tool_calls"])

# Structured JSON output
reply = s.chat_full(
    [{"role": "user", "content": "Give the capital city of France as JSON."}],
    response_format={"type": "json_schema", "json_schema": {"name": "city", "schema": city_schema}},
    enable_thinking=False,
    max_new_tokens=128,
)
print(reply["content"])
```

Concurrency & lifecycle:
- Multiple sessions on one `Engine` may generate concurrently on separate threads; one `Session` serves one generation at a time.
- `s.close()` is thread-safe and callable from a stream callback (cancels active generation and releases session on return). Closing `eng` keeps existing sessions alive until they close. Operations on closed handles raise `flyx.FlyxError`.

### C API (`include/flyx/flyx.h`)

Check `flyx_api_version() == FLYX_API_VERSION` (`3u`) before using struct layouts. Core entrypoints:
- Engine lifecycle: `flyx_load(path, &opts, &err)`, `flyx_unload(engine)`, `flyx_backend_name(engine)`, `flyx_tokenize(engine, text, out, cap)`.
- Session lifecycle: `flyx_session_new(engine)`, `flyx_generate(session, &req, on_event, user, &usage, &err)`, `flyx_cancel(session)` (thread-safe), `flyx_session_free(session)`.
- Events (`flyx_event_kind`): `FLYX_EVENT_TEXT` (1), `FLYX_EVENT_DONE` (2), `FLYX_EVENT_REASONING` (3), `FLYX_EVENT_TOOL_CALL` (4). Return non-zero from `on_event` to cancel.
- Wait for `flyx_generate` and concurrent calls on a session to return before calling `flyx_session_free`; open sessions hold a reference keeping the engine loaded past `flyx_unload`.
