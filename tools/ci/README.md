# CI

Every workflow runs on GitHub's hosted runners, none of which has a GPU: CI compiles the CUDA backend but runs no
test of it. The GPU suite runs on a maintainer's machine (`tools/ci/gpu.sh`, below).

| Workflow | Check | When | What |
|---|---|---|---|
| [`ci.yml`](../../.github/workflows/ci.yml) | `cpu` | every pull request, every push to `main` | `tools/ci/cpu.sh`: the `cpu` preset's build and every test (`ctest --preset cpu`), the static checks |
| [`cuda-compile.yml`](../../.github/workflows/cuda-compile.yml) | `cuda-compile` | pull requests and pushes to `main` matching the workflow's CUDA paths | `tools/ci/cuda-compile.sh`: the `dev` preset with CUDA 13.5's `nvcc` from PyPI, `FLYX_CUDA_ARCHS=120-real`, compiled, nothing run |
| [`nightly.yml`](../../.github/workflows/nightly.yml) | `cuda-compile`, `windows-cpu` | every night (18:17 UTC) on `main`; by hand (Actions, Nightly, Run workflow) | the CUDA build with `dev`; on Windows the full `cpu-windows` build and suite with quick tier timings from the same report |
| [`release-smoke.yml`](../../.github/workflows/release-smoke.yml) | `checksums`, `linux`, `windows` | a release published; by hand with its tag | the release's assets as people download them, on machines without a GPU (below) |

The nightly CUDA build covers `main` regardless of which paths changed.

## Scripts

| Script | Runs | Output in `logs/ci/` (gitignored) |
|---|---|---|
| `tools/ci/cpu.sh [cpu] [ctest arguments]` | configure the preset, build, `ctest --preset` it | `<preset>.log`, `ctest.xml` (JUnit) |
| `tools/ci/cuda-compile.sh [dev]` | configure the preset into `$BUILD` (default `~/flyx-build-cuda-compile`) with `$CUDACXX` and `FLYX_CUDA_ARCHS` (default `120-real`), build, check that the CUDA backend, `cuda_op_test` and `cuda_bench` were built | `cuda-compile.log` |
| `tools/ci/gpu.sh` | a maintainer's machine with an NVIDIA GPU and the converted models under `$MODELS` (`tools/quickstart.sh` provisions both): the `dev` preset's CUDA build, `ctest --preset gpu` (every test, after `gpu_preflight`), the real-model check against `transformers`, the HTTP API suite, `flyx bench`. **No workflow runs it**: there is no GPU runner | `gpu.log`, `ctest.xml` (JUnit), `bench.txt` |
| `tools/check_test_tiers.py JUNIT.xml... [--build DIR] [--warn-only]` | names every test labelled `quick` that took longer than 20 s in the reports (fixture setups such as `make_assets` apart); the nightly runs warn | |
| `tools/ci/release_smoke.sh`, `tools/ci/release_smoke_windows.ps1`, `tools/ci/tiny_model.py`, `tools/ci/release_smoke_report.py` | the release smoke test's pieces (below) | |

Every script can be run by hand on a matching machine. The one-architecture CUDA compile leaves out device code under
another architecture's `#if`: only the release package's build (`80`, `89`, `90`, `100`, `120`) compiles all of it.

## Caches

The Ubuntu [build action](../../.github/actions/compile/action.yml) keeps four ccache directories for each build
(CPU and CUDA). [The launcher](../../.github/actions/compile/ccache.sh) routes Ninja object outputs to the engine,
models, backends or tests (including benchmarks). Each directory restores by commit, falling back to the latest
snapshot for its module. GitHub looks in the current ref first, then on the default branch. ccache checks each
compilation's source and headers. CUDA uses `CCACHE_COMPILERCHECK=content` because installing `nvcc` from PyPI
gives it a new timestamp on every run.

Pull requests can read [caches on the default branch](https://docs.github.com/en/actions/reference/workflows-and-actions/dependency-caching#restrictions-for-accessing-a-cache).
Only `main` publishes Ubuntu pip downloads. On `main`, each build saves the modules with cache misses. This includes
the CUDA build after a matching push and the nightly build. A pull request only saves modules it could not restore.
It may recompile its own changes on later pushes. A new push cancels an older run on the same pull request.

[PR cache cleanup](../../.github/workflows/pr-cache-cleanup.yml) deletes private `refs/pull/<number>/merge` caches
when a pull request from this repository closes or merges. A daily sweep covers forks, Dependabot and late
uploads. Both check that the pull request is still closed and leave branch caches alone.

Ubuntu and Windows share [one fixture cache action](../../.github/actions/cache-test-fixtures/action.yml) with
separate entries per OS under [the build's assets directory](../../docs/testing.md#2-tiers-labels-and-presets).

- `python tests/core/modelfile/make_gguf.py --cache-groups ASSET_DIR` reports the paths and input digests of
  five groups in `core/`. Gemma 4, gpt-oss, Nemotron-H and Muse Glimmer each have their own entry. The tiny
  models generated together by `make_tiny.py` share the remaining entry. A tokenizer change can reuse the
  matching model files. The core entry excludes derived GGUF
  exports, which depend on the actual tiny model files. The Muse entry omits the small random drafter
  generated by the separate GGUF writer.
- `nemochonk/` uses `python tests/e2e/make_nemochonk.py --digest`, the same digest as `.inputs-nemochonk`.

CTest still runs the setup tests. Each generator checks its input digest and the checksums of its outputs before reuse.
Keep new independent fixtures in their own subdirectory. Only cache a directory if its generator can validate
restored files and rebuilding them is expensive.

## Release smoke test

`release-smoke.yml` downloads a release's assets with `gh release download` and checks:

- every asset against `SHA256SUMS.txt` (`sha256sum -c --strict`), and no asset the file leaves out;
- the Linux tarball and wheel in containers of `ubuntu:22.04`, `ubuntu:24.04`, `ubuntu:26.04`, `debian:12`,
  `debian:13`, `fedora:latest` and `archlinux:latest`, as pulled (`tools/ci/release_smoke.sh`, run as root): the
  libraries each binary needs and the GLIBC version they ask for (`ldd`), `flyx --version` (it must say the tag's
  version, as the tarball's and the wheel's names must), `flyx --help`, `flyx-server --help`, a run on the CUDA
  backend refused with a reason and not a crash, a run on the default backend refused the same way with the hint to
  `--backend cpu_ref` (from 0.2.2 a CUDA package never falls back to the float64 reference on its own; before it, it
  did and generated), a first token of the tiny model with `--backend cpu_ref` (timed), then, with the
  distribution's own Python installed, the tarball's Python binding and its server (`packaging/smoke_model.py`) and
  the wheel installed by `pip` and generating (`packaging/smoke_binding.py`);
- the Windows executable and the zip's `flyx.exe` on a Windows runner (`tools/ci/release_smoke_windows.ps1`): the
  DLLs they import (no Visual C++ runtime, no CUDA or driver DLL: `dumpbin /dependents`), the same CLI checks, the
  server (and the zip's Python binding), then the wheel installed by `pip`.

The tiny model (`tiny.flyx`) is made by the release's own sources checked out at its tag (`tools/ci/tiny_model.py`:
`make_tiny.py`'s first model, seconds), so it is a file of the format that release reads. Each platform's results
are a table on its job's page; the `report` job puts them on one. A release published by a workflow with
`GITHUB_TOKEN` starts no other workflow: run this one by hand then.

## Requirements

CMake ≥ 3.24, Ninja, Python 3.12+ with the packages pinned in [`tests/requirements.txt`](../../tests/requirements.txt)
(`pip install -r tests/requirements.txt`; the hosted workflows install exactly these). For `cuda-compile.sh`, CUDA 13
(`nvcc`: an installed toolkit, or PyPI's `nvidia-cuda-nvcc==13.5.79.post1` with `nvidia-nvvm`, `nvidia-cuda-runtime`,
`nvidia-cuda-cccl` and `nvidia-cuda-crt` as `cuda-compile.yml` and `tools/quickstart.sh` install them). For
`gpu.sh`, an NVIDIA GPU (driver 580 or newer) and the converted models.
