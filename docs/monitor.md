# Monitoring, Telemetry, and Dashboard

`flyx serve` exposes real-time metrics over `GET /v1/telemetry`, renders a live terminal dashboard (unless `--no-monitor` or non-TTY), and serves a built-in web UI at `GET /` (`/dashboard`, auto-opened unless `--no-browser` or headless/SSH).

---

## 1. `GET /v1/telemetry` Schema (Version 1)

Read-only JSON snapshot (`Cache-Control: no-store`). Query parameters: `?recent=N` (`0..100`, default `20`); `?pcie=1` for the GPU link's traffic (`device.pcie_to_gpu_bytes_s`, `null` without it). Requires API key when `--api-key` is set. Unknown/unavailable fields are `null`.

```json
{
  "schema_version": 1,
  "sampled_at": 1763500000.12,
  "server": {
    "name": "flyx-server",
    "version": "0.4.0",
    "pid": 12345,
    "started_at": 1763499900.0,
    "uptime_s": 100.12,
    "api_key_required": false,
    "agent_launch": ["claude", "codex"],
    "enable_thinking": null,
    "cors": { "loopback": true, "any": false, "origins": [] }
  },
  "model": {
    "id": "Qwen3.8-27B-UD-IQ3_XXS",
    "loaded": true,
    "context": 262144,
    "device": "NVIDIA GeForce RTX 5070 Ti",
    "backend": "cuda",
    "drafter": "mtp",
    "draft_weights": "nvfp4",
    "max_width": 7,
    "chat_format": "qwen35",
    "max_sessions": 2,
    "full_context_sessions": 1,
    "vision": true,
    "vision_device": "disk",
    "vision_quant": "q8",
    "vision_max_tokens": 0,
    "memory": "weights: model 10.83 GB, workspace: kernels 0.33 GB | 11.17 GB of 13.78 GB budget | one session (262144 tokens) 2.61 GB on the GPU (K/V of 4096 tokens) and 10.41 GB in host memory",
    "load_s": 3.4,
    "loaded_at": 1763499903.5,
    "degraded": []
  },
  "state": {
    "phase": "decode",
    "queued": 0,
    "running": 1,
    "label": "chat",
    "id": "chatcmpl-...",
    "session": 1,
    "prompt_tokens": 1024,
    "reused_tokens": 900,
    "prefilled": 1024,
    "generated": 128,
    "tokens_per_round": 3.2,
    "rounds": 39,
    "drafted": 117,
    "accepted": 85,
    "decode_tok_s": 145.0,
    "prefill_tok_s": 3850.0,
    "max_new_tokens": 512,
    "elapsed_s": 0.92
  },
  "rates": { "decode_tok_s": 145.0, "tokens_per_round": 3.2, "acceptance": 0.73,
             "output_per_second": [0, 0, 96, 141, 138], "prefill_per_second": [0, 124, 0, 0, 0],
             "rounds_per_second": [0, 0, 30, 44, 43], "drafted_per_second": [0, 0, 90, 132, 129],
             "accepted_per_second": [0, 0, 66, 97, 95] },
  "memory": {
    "ledger_used": 14800000000,
    "ledger_budget": 15900000000,
    "device_reserve": 534773760,
    "runtime": 540585984,
    "host_mapped": 9987850240,
    "sessions": [{ "id": 1, "tokens": 1152, "capacity": 262144, "device_bytes": 2610000000, "host_bytes": 10410000000,
                   "session_key": "3f9a01c2" }]
  },
  "device": {
    "name": "NVIDIA GeForce RTX 5070 Ti",
    "util": 98, "mem_util": 85, "mem_used": 14900000000, "mem_total": 17095000000,
    "temp_c": 62, "power_w": 240.0, "power_limit_w": 300.0,
    "sm_clock_mhz": 2850, "mem_clock_mhz": 14000,
    "pcie_gen": 5, "pcie_width": 16, "fan": 35, "clock_limits": "power cap", "process_host": 11210000000,
    "pcie_to_gpu_bytes_s": 8100000000.0, "pcie_from_gpu_bytes_s": 210000000.0
  },
  "process": { "cpu_s": 12.4, "rss": 1570000000, "ram": 12780000000 },
  "system": { "ram_total": 34000000000, "ram_available": 18000000000, "cpus": 16, "cpu_s": 51234.5,
              "disk_read_bytes": 33024857286656, "disk_written_bytes": 2463909807616 },
  "totals": {
    "requests": 10, "errors": 0, "cancelled": 1,
    "prompt_tokens": 5000, "reused_tokens": 4100, "output_tokens": 1200,
    "tool_calls": 4, "grammar_fixes": 0,
    "images": { "count": 3, "capped": 1 },
    "session_keys": { "requests": 6, "own": 5, "adopted": 0, "other": 1 },
    "documents": { "read": 2, "cache_hits": 5, "cached": 2, "cached_bytes": 183000 }
  },
  "recent": [
    {
      "finished_at": 1763499990.5, "label": "messages", "status": "stop", "id": "...",
      "session": 1, "prompt_tokens": 500, "reused_tokens": 420, "output_tokens": 80,
      "queue_ms": 0.2, "ttft_ms": 42.1, "prefill_ms": 38.0, "decode_ms": 510.0,
      "grammar_ms": 1.3, "grammar_cached": false,
      "decode_tok_s": 156.9, "tokens_per_round": 3.4, "drafted": 69, "accepted_drafts": 56,
      "tool_calls": 1, "grammar_fixes": 0, "session_key": "3f9a01c2", "session_slot": "own"
    }
  ],
  "load": { "state": "ready", "model": "Qwen3.8-27B-UD-IQ3_XXS", "error": null, "fallback": null, "degraded": [], "vision_projector": { "from": "mmproj-BF16.gguf", "size": 912345678 } }
}
```

Field semantics (defined in `apps/flyx-server/telemetry.cpp`):
- `recent[].grammar_ms` measures the reply grammar lookups before queueing and during session preparation, including compilation. `grammar_cached` is true when the request used a previously compiled grammar without a cache miss. Requests that skip both lookups report zero and false. Both fields also appear under `timing` in `/v1/requests`. Token masks are built as sampling needs them and are outside this measurement.
- `model.draft_weights` reports the active drafter weight precision (`"nvfp4"`, `"q8"`, `"exact"`, or `null` when no neural drafter is active or on `cpu_ref`). The compatibility fields `model.degraded` and `load.degraded` always contain empty arrays. A load that cannot honor the selected configuration fails.
- `model.vision`, `model.vision_device`, `model.vision_quant`, `model.vision_max_tokens`: Whether a vision encoder is loaded (`true`/`false`), where its weights live (`"disk"`, `"host"`, `"gpu"`, `"auto"`), its linear quantization mode (`"q8"`, `"exact"`, `"nvfp4"`), and any per-image token cap (`0` = auto). `load.vision_projector` reports `{"from", "size"}` for a companion `mmproj` file, or `null` when absent or vision is off.
- `model.max_sessions` is the resident slot ceiling. `model.full_context_sessions` is the estimated number of simultaneous full contexts at load, capped by that ceiling. Paged sessions share physical capacity. The scheduler checks the actual request lengths and live mappings before admission.
- Each `memory.sessions` entry reports its resident tokens, its immutable `capacity` in token positions, and the device and host leases in bytes (`device_bytes` and `host_bytes`). Idle sequences keep these leases until reclamation. `session_key` is the first 8 hex digits of the session key of the request the slot last ran (`null`: a request that named no session). The key is a SHA-256 digest of the client's session header, so these digits do not reveal the header's value ([session affinity](server.md#session-affinity)). Immediately after model load, `Scheduler::reserve_session()` claims GPU memory for one unbounded session: when that session fits wholly on the GPU, `memory.sessions` reports one idle reserved slot (`tokens: 0`, `session_key: null`) and `memory.ledger_used` includes its GPU lease; when that session would use host K/V or host copies, `memory.sessions` starts empty (`[]`) while `memory.ledger_used` includes the held GPU-only placeholder until the first request allocates its session. With `--idle-unload`, idle reclamation frees both reserved slots and held GPU memory, resetting `memory.sessions` to `[]` and dropping `memory.ledger_used` back to weights and workspace.
- `totals.session_keys`: requests that named a session, and where each ran: `own` on a slot its key last ran (continued, grown into a larger slot, or reused), `adopted` on another key's idle slot whose whole history it extends, `other` on any other slot (new, keyless, or reclaimed from another key). A `recent[]` entry of such a request carries `session_key` (8 hex digits) and `session_slot` (`own`, `adopted` or `other`).
- `plan`: the per-request plans ([weight placement](design/weight-offload.md#per-request-plans)), `null` without a model. `dynamic` whether the engine moves expert residency and the session's placement at request boundaries, `off` why not (`null` when it does), `epoch` the plan's count of changes, `changes` the recent ones, oldest first: `{"epoch", "type": "layout", "from", "to", "seconds", "bytes", "pages", "why"}` (bytes: the expert pages moved and the session's state out to host memory and back). Each `recent[]` entry carries the plan it ran on: `plan.epoch`, `plan.experts` (resident experts a layer, `null` without an expert axis), `plan.prefill_rows` (prefill pass width in rows), `plan.device_positions` and `plan.copies_host` (its session's exact positions on the GPU and low-bit copies in host memory) and `plan.note` (what its boundary decided: kept and why, or moved from and to).
- `totals.images`: requests' images (`count`), and of them those the GPU's memory capped (`capped`: encoded at fewer tokens than their budget, [models](models.md)). A `recent[]` entry of a request with images carries `images`: `{"count", "capped", "tokens", "tokens_uncapped"}`, the tokens (embedding rows) its images took and those their budgets give.
- `totals.documents`: PDF and Office documents in requests ([document input](server.md#document-input)): `read` the ones parsed, `cache_hits` those found already parsed (a conversation resending a document), `cached` and `cached_bytes` what the parse cache holds now (at most 32 documents, 64 MiB).
- `model.context_limit`: Present when memory limits the automatic context below the training length or, if unknown, the supported maximum. Omitting `--ctx` and passing `--ctx max` have the same effect. `by` is `gpu` or `host`; `wanted` the context it would have had; `short` whether what it got is under 32,768 tokens; `left` the bytes that side had (GPU: what the sessions share after the weights and the workspace; host: what K/V may take); `need_more` extra bytes needed on `by`'s side to reach `wanted` (`null` if unknown); `gpu_tokens` the K/V positions placed on the GPU (`0..context`, the rest in host RAM). For `gpu`: `others` is what other programs and the driver hold of the GPU, `runtime` flyx's own CUDA runtime beside the model where the system counts a process's share (Windows), else `null` with that runtime inside `others`; `closable` whether other programs hold enough for closing them to matter. Example: `{"by": "gpu", "wanted": 262144, "short": true, "left": 823806362, "need_more": 5120000000, "gpu_tokens": 8192, "others": 3600134144, "closable": true, "runtime": 540585984}`.
- `server.enable_thinking`: What a request that sets no thinking mode gets, as inference resolves the server's defaults: `false` under `--no-think` or a `--chat-template-kwargs` with `enable_thinking: false` or `reasoning_effort: "none"`, `true` where they turn it on (an `enable_thinking: true`, another `reasoning_effort`), `null` where they say nothing of either (the chat template's own default). The dashboard's Chat shows it until the viewer picks a mode, and sends `enable_thinking` only then.
- `server.cors`: Which pages a browser lets call the inference API from another origin (`--cors`): `loopback` this machine's own pages, `any` every page, `origins` the ones named.
- `model.loaded_at`: When the served model finished loading (unix seconds). The totals and `recent[]` are the server's, across the models it served one after another; the figures of "the last request" beside the served model's drafter (the dashboard's sidebar and Overview, `flyx monitor`'s tiles) are of the requests since `loaded_at`.
- `sampling_defaults` is a top-level object for the loaded model, or `null` when unloaded. `profile_model` is the matched publisher checkpoint ID or `null`. `thinking_profile` names the operator's selection (`thinking` or `thinking_coding`).
- `sampling_defaults.thinking`, `non_thinking` and `thinking_coding` each contain `temperature`, `top_p`, `top_k`, `presence_penalty` and `frequency_penalty`. Each field has a numeric `value` and an `origin`, for example `{"value": 0, "origin": "model_metadata"}`. Origins in the load snapshot are `fallback`, `model_metadata`, `model_profile`, `model_recommended` or `cli`. The thinking row reflects the operator's selection. Per-request overrides affect only that request.
- `thinking_vision` and `non_thinking_vision` are additional rows for checkpoints with image-specific defaults. `warnings` lists invalid file settings and unsupported sampler settings that would change generation. [Sampling defaults](server.md#sampling-defaults)
- `model.memory`: The engine's memory report, one line of text. `rates.output_per_second`: tokens generated in each of the last 60 whole seconds, oldest first (60 entries; the example shows five). `rates.prefill_per_second`: prompt tokens computed (not reused) in the same seconds, each prefill pass distributed proportionally across the seconds it ran; a prefill shorter than a second shows as the tokens it computed, not as its rate (that is `state.prefill_tok_s`, and `recent[]`'s `prompt_tokens - reused_tokens` over `prefill_ms`).
- `memory.device_reserve`: the GPU memory the planner keeps free, in bytes: the loaded model's, else what a load would keep (from the device's total); `null` without a device reading. With `memory.ledger_budget` (`null` with no model loaded) it is what the Model page's fit tags compare a file with.
- `memory.runtime`: flyx's own GPU memory beside the ledger (the CUDA context and kernel modules), as the system counted it at the load where it counts a process's share (Windows); `null` elsewhere. `ledger_used + runtime` is what flyx holds of `device.mem_used`.
- `device`: the GPU's live figures (load, memory, temperature, power, clocks, PCIe), with a model loaded (the backend's) and without one (NVML's alone, which makes no CUDA context: a server that unloaded its model holds no GPU memory for its figures; `null` where NVML is missing). `flyx monitor` shows them either way, and flyx's host memory as `process.ram` (in MiB below 1 GiB).
- `process.ram`: the host memory flyx holds in all. `process.rss` (Linux's resident set, Windows' working set) does not count `memory.host_mapped`, the sessions' K/V past the GPU's part, which the GPU reads over the bus from page-locked memory mapped for it alone (10 GB for the 27B at 253K tokens): `ram` is `rss + host_mapped`, and where the system counts every page-locked byte the process holds for the GPU (`device.process_host`, Windows' "Shared GPU memory" of the process) that figure plus the working set past its other page-locked part, because Windows' working set holds page-locked pages only until it is emptied or trimmed (they stay locked): short of the real figure by at most the pageable rest. Measured on an RTX 5070 Ti: 1 GiB of `cudaHostAlloc` counts in the resident set (WSL2), the working set and `process_host`; 1 GiB of K/V host memory (`cuMemCreate`) only in `process_host`. `device.clock_limits`: what holds the GPU's clocks down, as text (`""` when nothing does). `load`: as `GET /v1/load` answers (`progress` only while `state` is `fetching`).
- `device.pcie_to_gpu_bytes_s`, `device.pcie_from_gpu_bytes_s` (with `?pcie=1`): the GPU link's traffic each way, every process's, in bytes a second: the mean of NVML's samples of the last second (`nvmlDeviceGetPcieThroughput`, each a 20 ms window; its byte counters are 32 bits and wrap within a second at offload rates). A thread of the server takes four samples a second while someone asks for them and stops 5 s after the last ask; `null` until its first sample and where NVML is missing. `system.disk_read_bytes`, `system.disk_written_bytes`: the bytes the machine's disks have read and written since boot, every process's (Windows: each physical drive's counters; Linux: `/proc/diskstats`' whole disks, partitions and device-mapper volumes left out so nothing counts twice); `null` elsewhere. A rate is the difference of two snapshots over their `sampled_at`.
- `state.phase`: `unloaded` | `loading` | `idle` | `prefill` | `decode`. When multiple requests run concurrently, `state` reflects the oldest running request.
- `state.decode_tok_s`: Per-request rate since the first emitted token group (`null` until the second delivery). `rates.decode_tok_s` is aggregate decode throughput across all running requests over the recent window.
- Speculative decoding: `state.rounds`, `state.drafted`, `state.accepted` are the running request's rounds verified so far, the drafts they verified (the rounds' widths, lookup rounds among them) and the drafts accepted; `recent[].drafted` and `recent[].accepted_drafts` a finished request's. `rates.tokens_per_round` (`1 + accepted / rounds`) and `rates.acceptance` (`accepted / drafted`, in `0..1`, `null` without drafts) aggregate across all running requests over the same recent window as `rates.decode_tok_s`. `rates.rounds_per_second`, `drafted_per_second` and `accepted_per_second` count the same for every running request in each of the last 60 seconds: a second's tokens a round is `1 + accepted / rounds`, its acceptance `accepted / drafted`.
- `state.prefill_tok_s`: The request's prompt tokens computed (not reused) a second, from its start to its first token (while it prefills: to now, counting the passes sent to the device); `null` when it reused the whole prompt. Measured as `recent[].prefill_ms` is.
- `recent[].ttft_ms`: Milliseconds from request arrival to first non-empty reasoning, text, or tool-call event (`null` for prewarms or requests rejected before output).
- `recent[].cancel_reason`: Present (`"superseded"`) when replaced by a newer request for the same conversation.

---

On the native Windows 5070 Ti capture, a 4,096-token Inkling session reported `drafter: "dspark"`, `draft_weights: "q8"`, `max_width: 7` and an empty `degraded` array. The saved load request can still say `auto`.

The planner reports a byte shortfall only if increasing the indicated budget alone can reach `wanted`. If both budgets would need to change, or replaying its host/exact placement cannot reach that window, `need_more` is null. The driver's process memory counter and the planner's session budget measure different allocations.

## 2. Terminal Monitor (`flyx monitor`)

Attach a read-only terminal UI to any running server (default `http://127.0.0.1:8080`):

```sh
flyx monitor http://127.0.0.1:18080 --key YOUR_KEY --interval 1
flyx monitor http://127.0.0.1:8080 --once --for 4   # single plain-text frame after 4 s of history
```

The panel shows the model's state and the running request, then tiles: decode speed, speculation and time to first token, then the machine as the web dashboard's System strip shows it. That is the CPU (with flyx's cores), RAM and VRAM (flyx's part `█`, other programs' `▒`), the disks (read and written), the GPU's link (to and from the GPU) and the GPU (load, temperature, power, and what limits its clocks where the tile has room). The link, GPU and VRAM tiles appear only when the server reports device figures. The machine's tiles go six to a row at 161 columns or more, three at 80 or more, and two below that. Under the tiles come the sessions' context fill, the totals and the recent requests. The panel polls `/v1/telemetry?pcie=1`, so the server samples the GPU link for as long as a monitor or the `flyx serve` panel runs. `--once` writes a frame cut to `COLUMNS` (default 120) when stdout is not a terminal.

| Mode | Hotkeys |
|---|---|
| `flyx serve` embedded panel | `l` full log · `o` open browser dashboard · `space` freeze · `q` twice stop server |
| `flyx monitor` standalone | `q` quit monitor (server keeps running) · `space` freeze · `r` refresh |

---

## 3. Built-in Web Dashboard

Located in `apps/flyx-server/dashboard/`, written as zero-build ES modules using vendored Preact + `htm` (`third_party/preact/`, `third_party/htm/`) and embedded directly into the `flyx` executable.

| Path | Role |
|---|---|
| `index.html`, `style.css`, `app.js` | Shell, light/dark themes, keyboard navigation (`1`–`7`, `[`), telemetry poller |
| `pages/` | `overview.js`, `model.js`, `requests.js`, `chat.js`, `logs.js`, `integration.js`, `settings.js` |
| `components/` | `topbar.js`, `sidebar.js`, `conversation.js`, `agent_setup.js`, `system_strip.js` |
| `lib/` | `html.js`, `api.js`, `telemetry.js`, `i18n.js`, `theme.js`, `format.js`, `charts.js`, `markdown.js`, `ui.js`, `actions.js`, `chats.js` |
| `i18n/` | Localization dictionaries: `zh`, `es`, `fr`, `de`, `ja`, `ko` |

When `--api-key` is active, auto-opening the browser passes the key in the URL fragment (`#key=...`) so it never appears in HTTP request lines.

What the pages do:

| Page | Shows |
|---|---|
| Overview | Live phase; throughput (decode tokens out on the left axis, prompt tokens computed on the right, with the decode and prefill speeds of now, the running request or the last one); speculative decoding (tokens a round on the left axis, the share of drafts accepted on the right, with both of now or the last request); the System strip over the same two minutes, a tile each for the machine's CPU, RAM, disks (read and written), the GPU's link (to and from the GPU, `?pcie=1`), the GPU (load, temperature, power) and VRAM, each its figure now, its scale's top and its samples, flyx's part of the CPU, RAM and VRAM the deeper fill, pointing at a tile marking the same second in all of them (the GPU's three tiles only with a device's figures); recent requests with each one's cache hit (prompt tokens reused), "View all" with the count since start; engine facts; device: temperature, clocks, PCIe; host: VRAM and RAM as bars of flyx's part and the rest in use, uptime. With no model loaded, a button to the model library. A context memory cut short (`model.context_limit.short`) is flagged in the engine facts with its cause. |
| Model | Two views behind tabs. **Current model**: state, facts (including active drafter precision), Reload/Unload actions and load progress of what is served, and its load settings across sub-tabs (General: context, K/V, API model id; Speculative decoding, with status dot reflecting whether a drafter is actually loaded, active drafter details inside the tab (with two in use, as a drafter file loaded without a kind runs beside the model's own MTP layer, a line says one of them drafts each round and either can be dropped for the next reload, or kept again), and `draft_weights` auto/nvfp4/q8/exact under Advanced; Vision encoder: projector file, active projector details, storage, precision, max tokens/image; plus the equivalent command line; a change is applied by reloading). Where memory cut the context under the model's own, a line says which memory did (the GPU's part left for sessions and what other programs hold of it, or the host memory K/V may take) and what would give more; as a warning when the context is short. With nothing loaded: only *load the last model again* and *explore the model library*. Each place a load starts has a gear beside its button (the library's load and *load the last model again*) that opens these same load settings in a dialog over the page before the load starts: from what is loaded, else from the last load beside *load the last model again*, else from the defaults a load takes; with the model they are for and what is known of it before it loads (its file's size, its fit tag as below, a Hugging Face repository's own context), an option left at auto being decided as the model loads. The gear is marked with the count of settings changed; what is chosen there goes in that load's one `POST /v1/load` (a field the server refuses says why in the dialog, which stays open), and a load whose settings were never opened posts what it always did. A drafter or projector picked in the list goes into these settings when the gear opens, and like the list's picks it goes with that model's load only: once another model is chosen, the settings it replaced come back. **Model library**: *Hugging Face* (multi-architecture browsing with filter pills and pagination via `GET /v1/hub/search`, configurable Hub mirror via `GET`/`POST /v1/hub/config`, a repository's quantizations (its GGUFs, or the `.flyx` tiers `flyx pack` wrote, tagged `.flyx`), companion drafters and `mmproj` projectors with up to one drafter + one projector selectable together from `GET /v1/hub/files`; standalone model repositories of an unsupported architecture are not loadable) and *On this machine* (folders with distinct icons for models, drafters, and `mmproj` projectors in each: the Hugging Face cache, `--models-dir`, and folders added through the system's folder dialog, `POST /v1/hub/dir`). Each GGUF's tag, a Hub file's or one on this machine (in its row and its detail), says where a load with default options puts its bytes, as the server counts them (`ggufs[].fit`, `models[].fit`): the GPU as far as the memory a model may take goes (`memory.ledger_budget` with a model loaded, else the device's free memory less `memory.device_reserve`; a model a keep-alive unload released counts as gone, its memory free again), the rest in host memory when the planner places experts and layers there (on Windows within the page-locked memory it lends a load, past which the experts' pages cannot be mapped), and a table the model reads from its file (Qwen4's n-gram table, in a split file of its own) in the host memory left, else mapped from the disk: *fits*, *fits with RAM* or *file too big*, `?` where a split's other file was not read (the model's architecture not known here, or its header unreadable) and whether it is that table decides it. A file the server did not count compares its size alone with the GPU's memory (*file fits* or *file too big*), `?` where the server does not say; its context, drafter and projector are not in it, and the engine sizes them as it loads. The model served shows *fits* from the engine's own bill. Switching to a different model does not silently carry the previous model's custom companions or API model id; companion files can be applied directly or paired with a model load in one step. |
| Requests, Logs | The request log with a conversation reader; the server's log lines. |
| Chat | A streamed conversation with the served model (with image upload, paste, and drag-and-drop when a vision encoder is loaded). The Thinking box starts at the server's default (`server.enable_thinking`), and a request names `enable_thinking` only once the viewer has picked a mode. Conversations are kept in the browser (`localStorage`, at most 100 and about 3 MB; the history button lists, reopens and deletes them, *New conversation* beside it at the top right starts another); the server stores none. |
| Server settings | Choose whether to serve on the local network after restart, optionally allow LAN dashboard/management without an API key on trusted networks, and copy the active API address for a client. |
| Integration | Setup for Claude Code, Codex CLI, DeepSeek Harness, OpenCode and Pi, a text to hand any other agent, SDK snippets, and the API reference. For the agents in `server.agent_launch` (Claude Code and Codex CLI on Windows), with the browser on the server's machine: **Open in PowerShell** asks for the project folder in a dialog (the one used last in this browser, or another chosen in the system's folder dialog) and starts the agent there in a new window (`POST /v1/agents/launch`). |

The sidebar keeps decode speed, prefill speed, tokens per round, TTFT, VRAM, RAM, context, queue, GPU and CPU load in view on every page. The top bar's theme menu (beside the language) shows the dashboard light, dark, or as the system's setting says (the default, following it as it changes); the choice is applied before the page is first drawn, so a dark page never flashes white. Folders added to the library, the chat history, the language and the theme are the browser's own (per browser and address).

### Live Dashboard Development (No Rebuild)

```sh
flyx serve MODEL --dashboard-dir apps/flyx-server/dashboard
```

Validation tools:
- Missing translations check: `python tools/dashboard_sweep.py --lang ja --dir apps/flyx-server/dashboard`
- Offline Integration guide check (all 7 languages, keyed/open): `python tests/apps/flyx-server/check_dashboard_integration.py` (uses Playwright + PyYAML; pass `--browser msedge` for Edge)
- Offline Model page check (load settings, shell quoting of the command line, the library): `python tests/apps/flyx-server/check_dashboard_model.py`
- Offline Chat check (reply streams, the browser-kept history): `python tests/apps/flyx-server/check_dashboard_chat.py`
- Offline theme check (light unchanged, dark before the first paint and across a reload, the system's setting, no storage, all 7 languages): `python tests/apps/flyx-server/check_dashboard_theme.py`
- Live endpoint & asset serving check: `python tests/apps/flyx-server/check_server.py --url http://127.0.0.1:8080`

### Sampled PCIe traffic

With CUDA backend option `bus_bill=N`, `device.bus_bill` holds the most recent completed instrumented request in this process. `decode` is the device-wide NVML counter delta from the first decode launch to the request boundary. RX means bytes arriving at the GPU and TX means bytes leaving it. A sampler thread reads 32-bit counters often enough to unwrap them (four times a full turn at the link's top rate, at most every 20 ms) and reads the reference windows' edges, so a round's completion never waits for a counter read. Unavailable counters and intervals long enough to miss a wrap produce null bytes. With `-v` the request's log line also counts the counter reads the decoding thread waited for (a sampled visit's edges and the request's), their time, and the fences around sampled visits.

`per_sampled_round` gives mean bytes and wall seconds for the sampled fixed-width rounds. Each sample runs eagerly. At stride one every class visit is measured. Larger strides measure one representative from every block of up to sixteen visits of the same class. The representative rotates on successive sampled rounds. The estimated class totals weight that visit by the block size. The raw observations and both visit counts are included. Time includes the kernel and synchronization in that visit. The classes group expert visits, hosted-copy attention (including refinement), exact host-row attention, streamed layers and other work. All ordinary rounds keep their normal transfer overlap. Conditional and joint batch graphs contribute to decode totals only. `maintenance` measures page placement on session open, request boundaries and prompt end. A new session charges its opening interval to its first request. A reused session only charges the callbacks it runs. `maintenance_per_round` amortizes this work over the completed decode rounds. The last instrumented request's figures expire when its model closes. `hosted_copy_count` counts allocated hosted states, `max_scanned_prefix` is the largest committed history preceding a hosted-copy scan, measured at round completion. The two scan payload fields count logical K/V history bytes from the stored layout and actual completed positions, including visits repeated by the program. They exclude refinement and transport overhead. `estimated_bytes_per_round` preserves sampled scan and staged-layer traffic, then assigns the remaining bytes in alternating four-round reference windows to routed experts. When the fixed classes exceed the reference total or no expert traffic was sampled, it uses sampled class proportions. Its sum predicts traffic on the held-out rounds. `copy_transitions` measures a pooled K/V copy moving between its prefill and decode homes. Staging includes this actual traffic amortized across all rounds. `reference_transitions` removes those bytes from reference windows before extrapolation. `reference_rounds` and `reference` expose the calibration sample, and `decode` reports the full independent counter interval. CPU milliseconds are process CPU time over decode divided by committed decode tokens. `overlapping_requests` flags overlapping instrumented requests. Other GPU clients also contribute to the hardware counters. `owner_paths` lists the loaded owner's cold-expert path, `hybrid` marks CPU assistance on the mapped path, and `epoch` is zero for this load-fixed path.

### Plan chooser compatibility

`plan_chooser` is `null` with unified loading. To inspect a fresh session's first prefill, use
`flyx solve-plan MODEL --rows N`. A live request can have a shorter uncached prefix or a different
budget. See [per-request plans](design/weight-offload.md#per-request-plans).

<details>
<summary>Reading shadow records from older builds</summary>

`plan_chooser` (null without one) is the per-request plan chooser's shadow record of the last request that ran alone on a model with offloaded experts (`FLYX_PLAN_SHADOW`, on by default; it changes nothing that runs). `ran` names the plan that ran (cold-expert path of the prompt and of the decode, `-gpu`/`-ggml` the CPU path's order and `-whole` the hybrid's whole pairs (`expert_hybrid=2`), NVFP4 rounds kernel, prompt pass rows, `w` drafting, `p` plain, `P` plain on the drafter-free layout, `L` a hypothetical wider pass using unwritten K/V capacity), `chosen` what the chooser would have picked from this request's measurements, `chosen_at_start` from the previous request's, `chosen_plain` the pick among drafter-free plans; `path_vector` the cold-expert path per owner (`sm_mapped`, `cpu_compute`) and `epoch` the plan epoch (0 while nothing switches; each plan `FLYX_PLAN=live` applies starts one). Under `FLYX_PLAN=live`, `live` says what it did at this request's start: `applied` the plan applied there (null: none), `why_not` why the chooser's pick there was not one a live plan takes (another representation, rounds kernel, prompt passes, the drafter's memory), and `hybrid` the hybrid's online take as the request ended (its mode, cap and ceiling of 255, the lowest and highest share a slot took, visits and plain rounds since the load); `ran` is then the plan applied. `measured` holds the request (fresh prompt rows and where they start, passes, outputs), its prompt and decode milliseconds, a decode round's milliseconds, rows and committed tokens, its routed cold pairs (and, on the mapped path, those the CPU path's placement would miss on the same routes), the CPU path's cold milliseconds, the inferred GPU-side round time `gpu_ms` and, with `bus_bill`, the bill's bytes a round. `matched` lists forecasts (each candidate's layout: device positions, AUTO switch, hosted copies; its round, milliseconds a committed token, prompt, switch, decode and whole-request milliseconds, and the round's parts): in telemetry the plan that ran, the pick and the fastest eligible candidate of each decode path; `flyx bench --json` records carry every candidate, the model's inputs and the prompt's other orders (`prompt_plans`). `switch_clocks` are what an in-process switch would redo, as this load timed it. On a hybrid load, `hybrid` is its online take as the request ended: the mode of narrow and of wide rounds (`mode`, `mode_wide`: 1 gate\|up, 2 whole pairs), the modes the load takes (`modes`, bit m for mode m: with both the take chooses the mode itself, `expert_hybrid_mode`), its cap, and its mode trials and the moves they made; `measured.hybrid_whole` is whether the request's own rounds handed whole pairs.

In `matched`, the loaded plan uses the request's session layout, including a shorter session's actual `capacity` and QSA placement. `chosen_at_start` uses the previous observation and its layout as the baseline for the current session. Each CPU or mapped reload that changes the load's path estimates its own automatic switch from the target-only memory estimate, with an explicit switch or device cap still taking precedence. For CUDA layouts, `exact_host_row_bytes` and `hosted_copy_row_bytes` describe the total across the participating caches, per position. They account for resident-only caches and compact hosted three-bit copies. The backend's selected-group estimates, `qsa_round_bytes` and `qsa_prompt_bytes`, apply to rows past the earliest hosted QSA sink, `qsa_sink`. Hypothetical K/V-capacity loans appear in benchmark forecasts with `hypothetical: true` and are ineligible for `chosen`.

</details>
