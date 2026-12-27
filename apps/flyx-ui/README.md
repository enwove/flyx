<!-- Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0 -->

# `flyx-ui` — Native CPU-Rendered Desktop Console

`flyx-ui` is a standalone, CPU-rendered (`cpui`) desktop console for `flyx-server`. Because it renders entirely on the CPU, it uses **0 MiB of GPU VRAM** and keeps every byte of GPU memory available for model weights and KV cache.

## Building & Testing

```sh
cargo test --manifest-path apps/flyx-ui/Cargo.toml
cargo clippy --manifest-path apps/flyx-ui/Cargo.toml --all-targets -- -D warnings
cargo build --release --manifest-path apps/flyx-ui/Cargo.toml
cargo build --release --lib --manifest-path apps/flyx-ui/Cargo.toml
```

On Linux, install `pkg-config`, `libfontconfig1-dev`, and `libwayland-dev` before building.

CMake can also build `flyx-ui` beside `flyx` when `-DFLYX_BUILD_UI=ON` is passed. The library crate (`flyx_ui`) also compiles as a `staticlib` exporting the C ABI entry point `flyx_ui_run(argc, argv)` from `src/app.rs` for direct embedding into single-file `flyx-standalone` binaries without disk extraction.

## Running

`flyx serve` launches `flyx-ui` automatically when installed beside `flyx` (pass `--ui none` for headless mode). You can also run it directly:

```sh
flyx-ui [--url URL] [--page TAB] [--lang CODE] [--theme MODE]
```

| Flag / Env | Values |
|---|---|
| `--url <URL>` | Target `flyx-server` address (default: saved URL or `http://127.0.0.1:8080`) |
| `--page <TAB>` | `overview`, `model`, `requests`, `chat`, `logs`, `integration`, `settings` |
| `--lang <CODE>` | `en`, `zh`, `es`, `fr`, `de`, `ja`, `ko` (auto-detected from OS language by default) |
| `--theme <MODE>` | `system`, `light`, `dark` |
| `FLYX_UI_API_KEY` | Bearer API key held in session memory only (never written to `ui.json`; falls back to `FLYX_API_KEY` / `FLYX_KEY`) |

## Architecture & i18n

- Talks exclusively to `flyx-server`'s HTTP/SSE API (`/v1/telemetry`, `/v1/load`, `/v1/hub/*`, `/v1/chat/completions`, `/v1/requests`, `/v1/logs`, `/v1/device/*`, `/v1/settings/*`, `/v1/agents/launch`).
- `build.rs` compiles all 7 locale tables and regex/arrow-function rules from `apps/flyx-ui/i18n/` at build time into a static UTF-8 string pool and PikeVM regex engine.
- Persists UI preferences and chat history atomically to `%APPDATA%\flyx\ui.json` (Windows) or `$XDG_CONFIG_HOME/flyx/ui.json` (Unix). API keys are never persisted to disk.
