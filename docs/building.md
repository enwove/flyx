# Building and Packaging

Build prerequisites, CMake presets, CMake options, and release packaging for Linux and Windows.

---

## 1. Prerequisites

| Target | Required Tools |
|---|---|
| **Linux / WSL2 (CUDA)** | CUDA 13 (`nvcc` on `PATH`), CMake ≥ 3.24, Ninja, `g++` ≥ 11, Python 3.11+ for table generation, Python 3.12+ for the pinned test requirements, `libcurl` (not linked: loaded at run time for HF Hub fetch, which the hub tests exercise). For the native `flyx-ui` console (`FLYX_BUILD_UI=AUTO` / `ON`): Rust/Cargo (stable, edition 2024), `pkg-config`, `libfontconfig1-dev`, and `libwayland-dev` (pass `-DFLYX_BUILD_UI=OFF` for headless builds). |
| **Windows (native MSVC + CUDA)** | Visual Studio 2022 or newer with C++ Build Tools, CMake ≥ 3.24, Ninja, Python 3.11+ (Python 3.12+ for tests), CUDA 13 (`nvcc`, or auto-installed from PyPI wheels by `packaging\package_windows.ps1`). For the native `flyx-ui.exe` console (`FLYX_BUILD_UI=AUTO` / `ON`): Rust/Cargo (stable, edition 2024; pass `-DFLYX_BUILD_UI=OFF` for headless builds). |
| **CPU-only CLI (`-DFLYX_CUDA=OFF -DFLYX_TESTS=OFF -DFLYX_BUILD_UI=OFF`)** | CMake ≥ 3.24, Ninja, C++20 compiler (no Python or Rust required) |
| **Runtime (release packages)** | Linux x86-64 engine binaries (`bin/flyx`, `lib/*.so`) require glibc ≥ 2.35, the NVIDIA driver ≥ 580 for CUDA, and the system's `libcurl` to fetch models by name; `bin/flyx-ui` additionally uses standard Linux desktop libraries (`libfontconfig`, `libwayland-client`, etc.). Windows requires only Windows and the NVIDIA driver ≥ 580 for CUDA (both `bin\flyx.exe` and `bin\flyx-ui.exe` link their runtimes statically). The wheel requires Python ≥ 3.9. |

**CUDA 13.0 on Linux.** On glibc 2.42 or newer (Ubuntu 26.04 and recent Fedora and Arch releases), CUDA 13.0's `nvcc` fails because the declarations of `rsqrt` and `rsqrtf` in its `crt/math_functions.h` have different exception specifications from glibc's. CUDA 13.5, the release's compiler (what `tools/quickstart.sh` installs into its venv where no toolkit is found outside it), declares them as glibc does.

---

## 2. CMake Presets

Defined in [CMakePresets.json](../CMakePresets.json).

| Preset | Platform | Build Dir | Purpose |
|---|---|---|---|
| `dev` | Linux / WSL2 | `~/flyx-build` | Release + tests, auto-detects local GPU arch (`nvidia-smi`; falls back to `sm_120`), keeps tuning candidates & lineinfo |
| `debug` | Linux / WSL2 | `~/flyx-build-debug` | `RelWithDebInfo` (line info) + tests |
| `cpu` | Linux / WSL2 | `~/flyx-build-cpu` | CPU-only (`cpu_ref` float64 backend) + tests |
| `dev-windows` | Windows (MSVC) | `%USERPROFILE%\flyx-build` | Release + tests, local GPU arch |
| `cpu-windows` | Windows (MSVC) | `%USERPROFILE%\flyx-build-cpu` | CPU-only + tests |
| `release-linux` | Linux / WSL2 | `~/flyx-build-release` | Static runtime, multi-arch (`sm_80,89,90,100,120` + `compute_120` PTX), compressed fatbins, pruned candidates |
| `release-windows` | Windows (MSVC) | `%USERPROFILE%\flyx-build-release` | Windows desktop/workstation multi-arch (`sm_80,89,120` plus the specialized `120a-real` W4A4 target, zero PTX; omits datacenter-only `sm_90,100`), `FLYX_TESTS=OFF` |

```sh
# Linux / WSL2 development build + tests
cmake --preset dev && cmake --build --preset dev
ctest --preset dev --output-on-failure
```

Build outputs in `<build-dir>/bin`: `flyx` (CLI + `flyx serve`; `flyx-server` symlink on Linux), `flyx-ui` / `flyx-ui.exe` (native CPUI desktop console, when `FLYX_BUILD_UI` is enabled), `libflyx.so` / `flyx.dll` (C API), `libflyx-cuda.so` / `libflyx-cuda.dll`, `libflyx-cpu_ref.so` / `libflyx-cpu_ref.dll`, and test/benchmark executables.

### Incremental builds

Give each worktree and configuration its own build directory. Keep using it as you edit. The CLI loads the
backends at run time, so building just `flyx-cli` can leave an old plugin in place. The `flyx-runtime` target
builds the CLI, C API and configured backend modules together. Add individual tests or benchmarks as needed.

```sh
build="$HOME/flyx-build-experiment"
cmake --preset dev -B "$build" -DFLYX_BUILD_UI=OFF
cmake --build "$build" --target flyx-runtime
cmake --build "$build" --target flyx-runtime golden_test cuda_op_test  # CUDA build
# Finish the full build and verification in the same directory.
cmake --build "$build"
ctest --preset gpu --test-dir "$build" --overwrite BuildDirectory=.
```

When combining a preset with `--test-dir`, keep `--overwrite BuildDirectory=.` on the command line. CTest
changes into the selected directory before it resolves `.`. Without the override, it can write test logs,
failure lists and timing history into the preset's default directory, shared by unrelated worktrees.

On Windows, dot-source `tools/windows/vsenv.ps1` before both configuration and compilation. Use `dev-windows` and
`gpu-windows` in place of `dev` and `gpu`. A change in console encoding can prevent Ninja from recognizing MSVC's
localized header paths. If `ninja -C BUILD -t deps` reports zero dependencies for objects with headers, configure
a fresh build directory in the same environment before relying on incremental builds.

Install a compiler cache before configuring. To select one explicitly, pass `-DFLYX_COMPILER_CACHE=ON` and
`-DFLYX_CACHE_PROGRAM=/path/to/ccache`. Check `ccache -s` or `sccache --show-stats` after a rebuild. In an
ephemeral container, keep `CCACHE_DIR` or `SCCACHE_DIR` on trusted persistent storage if available. Use the same
compiler, source paths and flags for the best chance of reuse. Choose `CMAKE_BUILD_PARALLEL_LEVEL` to fit the
container's CPU and memory limits, especially for concurrent `nvcc` processes.

When flyx selects ccache 4.8 or newer directly, it passes `sloppiness=pch_defines,time_macros` only for C++
targets using precompiled headers. These headers are included before the source and the code avoids time macros.
To use your own policy, set `CCACHE_SLOPPINESS` before configuring (an empty value keeps strict checks), or
supply your own `CMAKE_CXX_COMPILER_LAUNCHER`. Reconfigure after changing the policy.

On Linux and WSL, `STEP=runtime bash tools/quickstart.sh` builds the same runtime target. `STEP=build` builds
everything and `STEP=test` runs the GPU preset. Set `BUILD` to the same path for all three steps.

---

## 3. Key CMake Options

| Option | Default (`dev` / `release`) | Effect |
|---|---|---|
| `FLYX_CUDA` | `ON` | Build CUDA backend (`OFF` for CPU-only). |
| `FLYX_CUDA_ARCHS` | local GPU / Linux: `80-real;89-real;90-real;100-real;120-real;120-virtual`, Win: `80-real;89-real;120-real` (no PTX: a GPU of a later architecture than sm_120 needs the Linux package or a build of its own) | Semicolon-separated SM architectures (≥ 8.0). |
| `FLYX_TESTS` | `ON` (`dev`) / `OFF` (`release-windows`) | Build unit, op, golden, and server tests (plus `flyx-trace` when CUPTI is present). |
| `FLYX_FIXTURE_SHARE` | empty | Existing trusted directory for [sharing tiny test models across machines](testing.md#2-tiers-labels-and-presets). Local worktrees share a cache by default. |
| `FLYX_STATIC_RUNTIME` | `OFF` / `ON` | Statically link C++/CUDA runtimes for portable release binaries. |
| `FLYX_STANDALONE_EXE` | `OFF` | Also build a single-file `flyx-standalone` executable with `cuda` and `cpu_ref` backends statically linked in — plus the native `flyx-ui` console statically embedded (zero file extraction, launched via `flyx ui`) whenever `FLYX_BUILD_UI` is enabled. |
| `FLYX_BUILD_UI` | `AUTO` (`dev`) / `ON` (`release`) | Build the native CPUI desktop console (`flyx-ui`, `apps/flyx-ui/`). `AUTO` (default) builds `flyx-ui` whenever Cargo and (on Linux) `pkg-config`, `libfontconfig1-dev`, and `libwayland-dev` are present, skipping it otherwise; `ON` requires them and fails configure if missing (set by `base-release-pkg` for release packages); `OFF` skips the UI for headless server or CI builds. When `FLYX_STANDALONE_EXE=ON`, also builds `flyx-ui-static` (`flyx_ui.lib` / `libflyx_ui.a`) and links it directly into `flyx-standalone`. |
| `FLYX_CUDA_LINEINFO` | `ON` / `OFF` | Emit `-lineinfo` for profilers. The line tables and the PTX text they point into are most of the device code's bytes, which the NVIDIA driver handles with the code at every load and keeps in its compute cache (1 GiB by default, `CUDA_CACHE_MAXSIZE`, its oldest entries dropped first): builds with line tables used in turns can push each other's kernels out of it, and each then finalizes them again at its next load ([`CUDA_BINARY_LOADER_THREAD_COUNT`](server.md#4-environment-variables)). |
| `FLYX_CUDA_COMPRESS` | empty (`nvcc`'s default) / `size` | `nvcc --compress-mode` of the CUDA fatbins. |
| `FLYX_TUNE_CANDIDATES` | `ON` / `OFF` | Compile all tuning candidates. `OFF` keeps what a released model runs by default: each cubin's configurations are those of the tables it runs, for the architectures in `FLYX_CUDA_ARCHS`; kernels that only a measurement option asks for are left out, and the option refused ([server.md](server.md) names them); and so are attention shapes of no released model ([below](#attention-shapes-of-a-release-build)). |
| `FLYX_HOST_SIZE` | `OFF` / `ON` | MSVC: compile the host code for size (`/Os`), all but the files that work through a prompt, a file's bytes, a picture or a plan's candidates (`flyx_for_size` in [CMakeLists.txt](../CMakeLists.txt)). |
| `FLYX_COMPILER_CACHE` | `ON` (Linux) / `OFF` (Win) | Use `sccache` or `ccache` if on `PATH`. Cache support for MSVC, precompiled headers and `nvcc` depends on the tool and version. |

### Attention shapes of a release build

With `FLYX_TUNE_CANDIDATES=OFF`, the kernels are compiled for the shapes of the models flyx names in [models.md](models.md):

- **Attention of 64, 128 and 256 dims a head** runs with any number of query heads a K/V head that a build with the candidates takes, and the same K/V formats. Outside sliding windows, a round of 1, 2 or 4 query heads of 64 dims, 1 or 6 of 128, or 1 of 256 reads its keys on tensor cores at every length, where the float32 kernel would take those of fewer than 8,192 keys.
- **Heads of 32 dims** (small test models) have binary16 K/V only.
- **StrataFlux** (`--kv-method strata`) takes 2, 3, 4, 8 or 16 query heads of 128 dims, or 2, 4, 6 or 8 of 256.
- **Sparse attention** (Qwen4Exp's QSA, NemoChonk's DSA) takes heads of 256 dims and an indexer of 65 to 128 dims a key; **Inkling-2's relative attention** Inkling-2-Mini's shape.

A model of another shape is refused at load with a message that names the option, but for StrataFlux, which `auto` then leaves off.

---

## 4. Release Packaging

Version comes from `project(flyx VERSION ...)` in [CMakeLists.txt](../CMakeLists.txt).

### Linux Tarball and Python Wheel

Build releases against **Ubuntu 22.04 (glibc 2.35)**. The same x86-64 packages target Debian 12 (glibc 2.36), Ubuntu 24.04, and Fedora and Arch systems with glibc 2.35 or newer.

On a Linux release host with Docker, NVIDIA Container Toolkit and a supported GPU, run

```sh
JOBS=6 bash packaging/package_linux_docker.sh
```

The helper uses the pinned CUDA 13.5.1 development image for Ubuntu 22.04. An optional positional argument selects another CUDA development image. `JOBS` limits parallel compiles. The container runs the release tests, then smoke-tests the unpacked tarball and installed wheel before placing both in `dist/`.

For a native build on the same baseline, activate a Python 3.12+ environment, install the Linux build prerequisites above (including Rust/Cargo, `pkg-config`, `libfontconfig1-dev`, `libwayland-dev`, and GNU binutils), then run

```sh
python -m pip install -r tests/requirements.txt wheel auditwheel patchelf
JOBS=6 bash packaging/package.sh
```

`packaging/smoke.sh` verifies `bin/flyx-ui` is packaged, checks the dynamic symbols of every packaged ELF against `MAX_GLIBC` (default `2.35`), enforces the strict libc-only allowlist on `bin/flyx` and `lib/*.so` (and standard desktop runtime libraries on `bin/flyx-ui`, forbidding `libstdc++` and CUDA libraries), and runs the CLI and server smoke tests. After auditwheel repair, `packaging/package.sh` checks both the wheel's manylinux platform tags and its bundled ELF files. Both scripts pass `MAX_GLIBC` (default `2.35`) to the checker. To inspect an extracted tarball and a wheel independently, run

```sh
python3 packaging/check_glibc.py --max-glibc 2.35 /path/to/extracted-package dist/*.whl
```

### Windows ZIP, Standalone EXE, and Python Wheel

```powershell
powershell -ExecutionPolicy Bypass -File packaging\package_windows.ps1 -Assets DIR [-Exe]
```

- Installs the pinned CUDA 13.5 PyPI wheels into `~\.venvs\flyx-win` where that environment holds other versions or none, and builds with them (an installed CUDA toolkit is not used).
- Produces:
  - `dist\flyx-<version>-windows-x86_64-cuda13.zip` (`bin\flyx.exe`, `bin\flyx-ui.exe`, `lib\flyx.dll`, `lib\flyx.lib`, `lib\flyx\`, `include\`, `python\`; both executables link the CRT statically with zero external runtime DLL dependencies beyond Windows + NVIDIA driver; note Windows uses `flyx.exe serve`, with no `flyx-server.exe`).
  - `dist\flyx-<version>-py3-none-win_amd64.whl` (self-contained ctypes Python wheel with the same DLLs bundled inside, no PyTorch required).
  - With `-Exe`: `dist\flyx-<version>-windows-x86_64-cuda13.exe` (single-file portable executable with both `cuda` and `cpu_ref` backends and the built-in native CPUI console `flyx-ui` statically linked in — zero file extraction and zero external DLLs; double-clicking launches `flyx serve` and opens the native console automatically).
- Pass `-BuildDir DIR` for a custom build directory; `-Assets DIR` points to the directory holding `tiny.flyx` (`<build>/assets/core`) to smoke-test both the unpacked ZIP (`cpu_ref`, `cuda`, HTTP server) and the wheel in an isolated virtual environment.
- Windows executables embed `core/os/utf8.manifest` (UTF-8 active code page); CUDA 13.1+ MSVC `/Zc:preprocessor` flags are handled automatically by `CMakeLists.txt`.

Native Windows development build (in PowerShell, dot-source `tools\windows\vsenv.ps1` to configure Visual Studio 2022 or newer, Ninja, CMake, `nvcc`, and `~\.venvs\flyx` / `~\.venvs\flyx-win`):

```powershell
. .\tools\windows\vsenv.ps1
cmake --preset dev-windows; cmake --build --preset dev-windows
ctest --preset dev-windows --output-on-failure
```

### Smoke-Testing an Unpacked Release

```sh
# Python from an unpacked archive
PYTHONPATH=<archive>/python python -c "import flyx; print(flyx.__all__)"

# Backend smoke check against a tiny model
python packaging/smoke_model.py <archive>/bin/flyx <tiny.flyx> --backend cuda
python packaging/smoke_model.py <archive>/bin/flyx <tiny.flyx> --backend cpu_ref
```

## 5. Docker

[Dockerfile.server](../packaging/Dockerfile.server) builds the engine and its HTTP server from this checkout into one image; [docker-compose.yml](../packaging/docker-compose.yml) runs it with the GPU reservation, the volumes and the environment. The project publishes no image of its own — the build is the release package's configuration, [CMakePresets.json](../CMakePresets.json)'s `release-linux` cache variables passed directly (static CUDA and C++ runtimes, compressed fatbins, tuning candidates pruned to what the GPU tables select) with `-DFLYX_TESTS=OFF -DFLYX_BUILD_UI=OFF`, so the runtime stage needs no CUDA toolkit or desktop UI libraries, only what the NVIDIA Container Toolkit mounts in from the host driver and the system's `libcurl`.

Building needs nothing but Docker; running the result needs the **NVIDIA Container Toolkit** and a driver ≥ 580 (the CPU-only image needs neither). The builder is the pinned Ubuntu 22.04 CUDA 13 image [packaging/Dockerfile.linux](../packaging/Dockerfile.linux) names, which [packaging/package_linux_docker.sh](../packaging/package_linux_docker.sh) builds its release tarballs in, and the runtime stage is the same Ubuntu 22.04: the glibc the binary asks for is fixed by the image, so the host needs no particular glibc of its own — the 2.35 baseline is what the *tarballs* demand of a host that runs them directly. The image pins its runtime base by digest as well, and the build ends by checking both: the CUDA plugin is installed, and the newest glibc symbol the binary references is at or below 2.35.

```sh
docker build -f packaging/Dockerfile.server -t flyx:local .                                       # every release architecture
docker build -f packaging/Dockerfile.server -t flyx:local --build-arg FLYX_CUDA_ARCHS=89-real .    # one GPU: a fifth of the compiles
docker build -f packaging/Dockerfile.server -t flyx:local --build-arg FLYX_CUDA=OFF .              # the float64 reference backend

docker run --gpus all --init -p 127.0.0.1:8080:8080 -v flyx-data:/data flyx:local                  # prints API key & flyx-ui command
docker run --gpus all --init -p 8080:8080 -e FLYX_API_KEY=secret -v flyx-data:/data flyx:local     # published to the network
```

`--init` matters for a container that will hold tens of gigabytes: PID 1 ignores SIGTERM while a model is downloading, before `flyx` installs its own handler, and `docker stop` then waits out the full grace period. The published port is the boundary — see the two consequences below — so a `-p 8080:8080` is a server on every interface of the machine, and `-p 127.0.0.1:8080:8080` is one you reach over an SSH tunnel.

Measured on a 16-job host: `86-real;89-real` builds in 12 minutes into a 218 MB image, 52 MB of it `/opt/flyx` (`flyx` and `flyx-server`); the release's six architectures cost about three times that. A CUDA server image that links the toolkit dynamically and ships it runs to gigabytes for the same server, which is what static linking buys here.

With Compose — the file lives in `packaging/`, so its build context is the repository (`context: ..`) and it reads `packaging/.env`, which is git-ignored and excluded from the build context by [packaging/Dockerfile.server.dockerignore](../packaging/Dockerfile.server.dockerignore):

```sh
cp packaging/.env.example packaging/.env            # optional: model, API key, GPU, architectures
docker compose -f packaging/docker-compose.yml up -d --build
docker compose -f packaging/docker-compose.yml logs -f flyx
curl http://127.0.0.1:8080/health
```

The compose file publishes `127.0.0.1:8080` and sets `init: true`, so the two `docker run` lines above are what you write by hand to change one of those choices.

`packaging/docker-entrypoint.sh` starts `flyx serve` from the environment, so a container needs no arguments; arguments given to `docker run` replace that line and keep the same binding (a port published by Docker reaches nothing bound to the container's own loopback). It binds `0.0.0.0` always and it supplies a key when nothing names one, which is what serving through a published port takes. Two consequences of that serving are worth knowing before the first `403`:

- a request that arrives through the port carries the bridge's gateway address rather than localhost, so the endpoints that fetch and load models answer `loading models is for this machine (use --api-key KEY, or --no-auth on a trusted LAN)` even from the machine itself;
- a client names the host machine in its `Host` header, and inside a container that name is none of the addresses the server trusts, so keyless management and telemetry reads (`GET /v1/telemetry`, `GET /v1/load`, etc.) are refused with `HTTP 403`.

One key answers both. `FLYX_API_KEY` names it (its alias `FLYX_KEY` works the same); with nothing set, the entrypoint generates one, keeps it in the volume as `docker-api-key` so a restart keeps the same key, and prints both the `Authorization: Bearer <key>` header value and the native console command — `FLYX_UI_API_KEY=<key> flyx-ui --url http://127.0.0.1:8080`. The key travels to the server in the environment, never on its command line, where every local user would read it in `/proc/<pid>/cmdline`. `--no-auth` (in `FLYX_ARGS` or in the container's arguments) declines the generated key, and `flyx-ui`'s remote-management toggle ([server.md](server.md)) opens management to the LAN; neither is an answer under bridge networking, because both still check `Host` against the container's own addresses — they are the keyless answer for `network_mode: host`, where the container has the machine's addresses and a LAN client's `Host` matches one of them.

| Variable | Effect |
|---|---|
| `FLYX_MODEL` | Served at startup: a Hugging Face name (`org/repo:QUANT`, fetched into the cache) or a file under `/models` by its full path. Unset starts unloaded; load one via `flyx-ui` or `POST /v1/load`. |
| `FLYX_ARGS` | More `flyx serve` flags, split on whitespace, no shell evaluation ([server.md](server.md) lists them). A value with a space in it belongs in the container's arguments instead. |
| `FLYX_PORT` | The port the server listens on and Compose publishes. Default 8080. |
| `FLYX_HOST` | The address the server binds *inside* the container. Default `0.0.0.0`, which a port mapping needs; it does not limit what the host publishes. |
| `FLYX_PUBLISH_ADDR` | Compose only: the host address the port is published on. Default `127.0.0.1`; `0.0.0.0` serves the network. |
| `FLYX_API_KEY` | Names the key the API and `flyx-ui` use (alias `FLYX_KEY`). Unset (and no `--api-key`, `--no-auth`), the entrypoint generates one, keeps it in the volume as `docker-api-key`, and prints the Bearer key and `flyx-ui` connect command. |
| `GPU_DEVICE` | Compose only: the card to serve, its number as `nvidia-smi` shows it, reserved by `device_ids`. Default `0`. |
| `CUDA_VISIBLE_DEVICES` | With `count: all` (every card visible to the container) this picks the card; with `device_ids` the container sees one card and the variable must name it `0`, so the compose file leaves it alone. |
| `HF_TOKEN`, `HF_ENDPOINT` | Gated repositories; a mirror's endpoint. |
| `MODELS_DIR` | A folder of your own `.gguf` files, bound read-only at `/models` (uncomment its volume line). |
| `CUDA_IMAGE`, `RUNTIME_IMAGE`, `FLYX_CUDA_ARCHS`, `FLYX_JOBS`, `FLYX_IMAGE_TAG` | The build: base images, architectures (80, 86, 89, 90, 100, 120), parallel jobs, the image's tag. |

CUDA's own device numbering orders devices by speed, so a card chosen as `1` today names a different card the day a second one is added. The compose file sets `CUDA_DEVICE_ORDER=PCI_BUS_ID`, which pins it to `nvidia-smi`'s order, and reserves the card by Compose's `device_ids`, which takes `nvidia-smi`'s number directly. A service that reserves by `device_ids` sees exactly one card, and there `CUDA_VISIBLE_DEVICES` must name it as `0` — the number from `nvidia-smi` fails the load with `no CUDA-capable device is detected`.

`memlock` is raised in the compose file as a knob, not a requirement. A long context's K/V in host RAM (`--kv-ram`, [models.md](models.md)) is allocated through CUDA — `cudaHostAlloc`, `cuMemCreate` — and no part of flyx reads `RLIMIT_MEMLOCK`. Measured: a server with `--ctx 65536 --kv-ram 4`, whose plan puts 3.69 GB of K/V in host memory, inside a container given `--ulimit memlock=67108864:67108864`, loaded in 17 s and served an 11,215-token prompt — fifty times the locked-memory limit it ran under. Docker's own default is 64 MiB and the NVIDIA Container Toolkit raises it, so on a GPU host the question rarely comes up; rootless Docker and Podman can refuse to raise hard limits, and a platform that rejects the `ulimits` block loses nothing.

