# Testing

This document explains how to install the test dependencies and run the tests: test-data generation, kernel checks,
GPU tracing and end-to-end verification. Read [AGENTS.md](../AGENTS.md) before changing any test.

---

## 1. Testing Setup

```sh
pip install -r tests/requirements.txt    # test fixtures & HF reference (pinned, CPU torch; Python 3.12+)
ctest --preset quick                     # while editing: unit and tiny tests, the smoke tests (section 2)
ctest --preset dev --output-on-failure   # GPU + CPU suite, every test but DV's
ctest --preset cpu --output-on-failure   # CPU-only (no GPU required)
cmake --preset dev-full && ctest --preset full --output-on-failure   # DV's tests too (the same build tree)
```

End-to-end verification (http request to the qwen model server):

```sh
python tests/e2e/check_real_model.py --hf ~/models/Qwen3.5-4B --model ~/models/qwen35-4b.flyx --lib ~/flyx-build/bin/libflyx.so
python tests/apps/flyx-server/check_server.py --url http://127.0.0.1:8080
```

CI runs on hosted runners without a GPU: every pull request the `cpu` preset on Ubuntu (`tools/ci/cpu.sh`), and
DV's tests (`cpu-dv`) or the CUDA build, compiled and not run (`cuda-compile`), when it touches their paths; every
night `cpu-full`, the CPU tests on Windows and the CUDA build with DV's tests registered; and a published release's
assets on seven Linux distributions and Windows. The GPU suite (`tools/ci/gpu.sh`) runs on a maintainer's machine:
there is no GPU runner. See [tools/ci/README.md](../tools/ci/README.md).

---

## 2. Tiers, Labels and Presets

Every test has one **tier**, what it needs and so about what it costs, and any number of **aspects**. The test presets
select by these labels (`ctest -L` / `-LE` select by them too: `ctest --preset dev -L '^golden$'`). An `-LE` beside a
preset that excludes a label itself (`dev`, `gpu`, `cpu` and their Windows twins exclude `^dv$`) drops both exclusions
(CTest 4.4): give it with `--test-dir` instead of the preset.

| Label | Kind | Meaning | Given by |
|---|---|---|---|
| `unit` | tier | no fixture, no model file: seconds | inferred: no `FIXTURES_REQUIRED` |
| `tiny` | tier | the tiny models `make_assets` makes, not a whole golden run: seconds | inferred: a `FIXTURES_REQUIRED` |
| `golden` | tier | a whole `golden_test` or `gguf_e2e_test` run: seconds to minutes | `flyx_add_golden_test`; the `gguf_*` runs by hand |
| `tools` | tier | a bench or tools script's own test, not the engine's | `flyx_add_py_test` for scripts under `bench/`; others by hand |
| `gpu` | aspect | needs a CUDA device | every test registered in the CUDA block of `tests/CMakeLists.txt`; `vision` and `residual_decision`, registered before it but taking the CUDA backend too, by hand at its end |
| `gpu_serial` | aspect | measures the device's free memory, so runs alone (`RUN_SERIAL`) | `flyx_add_golden_test(... SERIAL)` |
| `smoke` | aspect | a golden or GPU test the quick preset runs anyway | by hand, at the end of `tests/CMakeLists.txt` |
| `dv` | aspect | DV's tests (DV is not in production), registered with `FLYX_TEST_DV=ON` alone | every test of `tests/dv.cmake` |
| `server` | aspect | starts a `flyx serve` | `flyx_add_py_test` for scripts under `tests/apps/flyx-server/` |
| `quick` | derived | `unit` or `tiny`, neither `gpu` nor `dv`; or `smoke` | `flyx_finish_test_labels()` |

`flyx_finish_test_labels()` runs at the end of `tests/CMakeLists.txt` and `bench/CMakeLists.txt`. It gives a test
without a tier one, adds `quick`, gives every `gpu` test a slot of the GPU (`RESOURCE_GROUPS gpus:1`) and
`gpu_preflight` before it (`FIXTURES_REQUIRED`, below), and refuses the
configure (`FATAL_ERROR`, naming the test) on a test with two tiers, an unknown label, `RUN_SERIAL` without
`gpu_serial`, `gpu_serial` without `gpu`, `smoke` on a DV test, or a DV test (named as one: `dv`, `_dv`, `dv31_`, ...;
or needing DV's assets) outside `tests/dv.cmake`. Labels are only ever appended
(`set_property(TEST ... APPEND PROPERTY LABELS ...)`), so a label given in one place is never lost in another.

A new test usually needs nothing: its tier and aspects follow from where and how it is registered. Label it by hand
when that is not enough: a test registered outside the CUDA block that takes the CUDA backend (`gpu`), a golden run
not made by `flyx_add_golden_test` (`golden`), a new smoke test (keep them a few seconds each: `quick` takes as long
as its longest tests, `cuda_ops`, about 35 s on an RTX 5070 Ti, and `golden_cuda_pdl`, 24 to 30 s). The inference cannot
see how long a test takes: a slow test inferred `tiny` lands in `quick`, so look at its time in the JUnit report
(`ctest --output-junit`): `python tools/check_test_tiers.py REPORT.xml` names every quick test over 20 s (the nightly
CI runs warn of them).

| Test preset (Windows: `-windows` suffix) | Runs | When |
|---|---|---|
| `quick` / `cpu-quick` | label `quick` | after each build while editing (a minute or two with the GPU's smoke tests) |
| `dev` (= `gpu`) / `cpu` | every test but DV's (`-LE ^dv$`) | before a pull request; CI's `cpu` |
| `full` / `cpu-full` | every test, DV's too | a change to DV's code (AGENTS.md gate 3), before a release; CI's nightly `cpu-full` (and `cpu-dv`: DV's alone) |

**The shell's settings stay out.** No test runs on the engine's and server's settings of the shell that starts it
(`FLYX_BACKEND_DIR`, `FLYX_BACKEND_OPTIONS`, `FLYX_API_KEY`, ..., the names `test-base` in `CMakePresets.json` clears,
and `PYTHONOPTIMIZE`): the presets clear them, and `flyx_finish_test_labels` unsets them for a plain `ctest` too, but
for the ones a test sets itself (its `ENVIRONMENT`). The tests' own variables (`FLYX_OPS_SEED`,
`FLYX_TEST_GPU_MAX_USED_MIB`) still pass.

**DV's tests are opt-in.** DV is not in production, so its tests (`tests/dv.cmake`) and their fixtures (`make_tiny.py
--group dv`, test `make_dv_assets`) are registered only in a tree configured with `FLYX_TEST_DV=ON`: the configure
presets `dev-full`, `cpu-full`, `dev-windows-full` and `cpu-windows-full` turn it on in the same build tree as `dev`,
`cpu`, `dev-windows` and `cpu-windows` (a configure of seconds, nothing to compile: DV's code is built either way),
and configuring with the plain preset again turns it off. The test presets `full` and `cpu-full` name those configure
presets. In a tree without DV's tests, `dv_not_configured` stands in for them: skipped by plain `ctest`, not selected by
`dev`, `gpu` or `cpu`, and failed by `full` (which sets `FLYX_TEST_REQUIRE_DV`), so that a full run cannot pass short.
Six of DV's CUDA tests are known red in a tree on Linux (draft agreement under its floor, no token wrong; the reason is
in `tests/dv.cmake`) and disabled there: they show as Not Run (Disabled), and `-DFLYX_TEST_DV_KNOWN_RED=ON` runs them.

The fixtures come in two groups, each with its own digest and stamp in the assets directory (`.inputs-core`,
`.inputs-dv`): `make_assets` makes core's (`make_tiny.py --group core`), `make_dv_assets` DV's from them. DV's
draw their random weights from generators of their own, so core's files are the same bytes with or without DV's.

**The GPU's slots.** Every test preset runs 8 tests at once and hands the GPU tests out over
`tests/gpu_resources.json`: one GPU of 8 slots, a slot a test, the same as `-j 8` alone gave them. CPU tests take no
slot, so `-j` can go higher than the slots. Without a preset (and without `--resource-spec-file`) ctest ignores the
slots. Eight suit a 16 GB card: on an RTX 5070 Ti, sampled every second, the `gpu` preset's tests held at most 3.2 GB
of it at once and `full`'s 4.8 GB, beside the 0.3 GB the idle desktop held (the `cuda_device_memory*` tests, which run
alone, fill what is free on purpose whatever the slots). A card of 8 GB, or a desktop holding several GB of one, wants
fewer. Write a file of your own outside the source tree, `my_gpu.json` here:

```json
{ "version": { "major": 1, "minor": 0 }, "local": [ { "gpus": [ { "id": "0", "slots": 4 } ] } ] }
```

and pass it to each run in the preset's stead (`ctest --preset gpu --resource-spec-file /path/to/my_gpu.json`), or
once, in a test preset of your `CMakeUserPresets.json` that inherits `gpu` and sets `execution.resourceSpecFile`.
Four is an estimate (half the peaks above if the memory halves with the slots), not a measurement on an 8 GB card.

**`gpu_preflight`.** Every GPU test requires the fixture `gpu_preflight` (`tests/gpu_preflight.py`), so it runs first,
in a fraction of a second, whenever a GPU test is selected. It fails when the GPU already has more than 2560 MiB in use
before the GPU tests start: tests beside another program's memory fail for its reasons (an engine load refused, "Not
enough VRAM ... used by other apps"; a `cuda_device_memory*` test reading the other program's allocations as its own).
`FLYX_TEST_GPU_MAX_USED_MIB` in the environment changes the limit (`FLYX_TEST_GPU_MAX_USED_MIB=4096 ctest --preset
gpu`; in PowerShell `$env:FLYX_TEST_GPU_MAX_USED_MIB = 4096` first). The GPU checked is the first of
`CUDA_VISIBLE_DEVICES`, else `nvidia-smi`'s GPU 0. It fails too on a GPU of compute capability below 8.0 (a T4, a V100),
which no kernel of the CUDA backend runs on, naming it once instead of every GPU test aborting. Without `nvidia-smi` on
`PATH` (or a GPU it can read) it is skipped and the GPU tests run. When it fails, the CPU tests still run, every GPU
test is Not Run, and the output says who holds the GPU (`nvidia-smi`'s processes; on Windows, where `nvidia-smi` gives
no process's memory, Windows' GPU Process Memory counter):

```text
 4/93 Test  #93: gpu_preflight ....................***Failed    1.34 sec
gpu_preflight: GPU 0 (NVIDIA GeForce RTX 5070 Ti): 13387 of 16303 MiB already in use before the GPU tests, more than 2560 MiB (FLYX_TEST_GPU_MAX_USED_MIB).
Beside it engine loads would be refused ("Not enough VRAM ... used by other apps") and the tests measuring free memory (cuda_device_memory*) would fail.
In use on GPU 0 (NVIDIA GeForce RTX 5070 Ti), MiB (Windows' GPU Process Memory counter, read after the check):
    12844  pid 52228   D:\flyx-wt\b-pr38\bin\flyx.exe
      154  pid 54032   C:\Windows\explorer.exe
      ...
  ... and 19 more, 15 MiB or less each
  (pid 2652 dwm.exe, the desktop's compositor: 8361 MiB counted, the surfaces it shares with other programs included)
Stop what holds it or wait for it, or allow more: FLYX_TEST_GPU_MAX_USED_MIB=<MiB> (docs/testing.md, section 2).

      Start  98: gguf_cuda_pdl
Failed test dependencies: gpu_preflight
 5/93 Test  #98: gguf_cuda_pdl ....................***Not Run   0.00 sec
...
The following tests FAILED:
         56 - vision (Not Run)                                  gpu quick smoke unit
         93 - gpu_preflight (Failed)                            gpu unit
         ...
```

---

## 3. Test Suite Map

| Test(s) | Scope |
|---|---|
| `layering`, `numerics`, `docs` | Static gates: directory include boundaries (`tools/check_layering.py`), `docs/design/numerics.md` launcher/test coverage (`tools/check_numerics.py`), public doc links and hygiene (`tools/check_docs.py`). |
| `gpu_preflight` | Before every GPU test (their fixture): fails, naming the processes, when the GPU already has more than `FLYX_TEST_GPU_MAX_USED_MIB` (2560) in use; skipped without `nvidia-smi` (section 2). |
| `make_assets`, `make_gguf_assets` | Fixture generators: tiny Qwen3.5 + DFlash2 (BF16/NVFP4), + DFlash, + DSpine (and with a window of 8) and a tiny DSpark as DeepSpec saves one, with float64 reference golden outputs, tiny Qwen3 with `transformers` golden outputs, and GGUF fixtures across all GGML block types. |
| `reference_vs_transformers` | Checks `python/reference` float64 reference against HuggingFace `transformers`. |
| `cuda_ops` | Every CUDA kernel (`tests/backends/cuda/op_test_*.cu`; DSpine's bridge and walk in `op_test_dspine.cu`) against `ops/<op>/ref.h` and `ops/sampling/sampling.h` (seeded; override via `FLYX_OPS_SEED`). |
| `golden_cpu_ref*`, `golden_cuda*` | End-to-end token-for-token checks: plain, MTP, DFlash2 (and DFlash or DSpine in its place, `_dflash`, a DFlash of a block of 8 `_dflash8` (batched rounds each drafted alone), `_dspine`, `_dspine_window`, a drafter of one layer `_dspine1`, a block of 8 `_dspine8`, beside the NVFP4 copy `_dspine_nvfp4`; EAGLE-4 in MTP's place `_eagle4`, `_eagle4_unfused`, `_eagle4_window`, `_eagle4_nvfp4`, its trees with its chains on CUDA; on the tiny Qwen3, `_qwen3_dflash`, `_qwen3_dspine`, `_qwen3_eagle4`, and in the default run its drafts against the reference drafter's from `transformers`' hidden states), lookup drafts, forced long accepted runs, rollback, checkpoint restore, edited prompts, seeded sampling, stop strings, penalties, grammar enforcement, tree rounds, FP8 KV, tiered host KV, 2-bit StrataFlux & `auto` switch, fused vs unfused (`fusion=0`), PDL on/off, Qwen3 second architecture, sliding-window DFlash2, adaptive stopping on and off; DSpark's drafts against the float64 reference beside Qwen3.5 and Qwen3, spec == plain greedy and sampled (coupled drafts), its draft trees, its bf16 projections (`draft_weights=exact`). |
| `golden_cuda_copy_ring` | StrataFlux copies in host memory read through the copy ring in two to four chunks (21,000 to 29,600 positions, `strata_copy_chunks=16`): staged by DMA and by the stage kernel, copied on the attention's stream, both scans, MTP's and the block drafter's rows, two sessions' rounds batched, all through the ring's fixed buffers (`copy_calendar=0`); whole copies, as the default chooses here and asked for, and wide lookup rounds (whole copies staged once for their rows), and the same with the ring's calendar (the default: staged by DMA, by the stage kernel and in 64 KiB pieces, on the attention's stream, in chunks of half the ring, with each drafter's rows, whole copies and batched), across an edited prompt's rewind and past 4,096 more positions: the tokens of the same engine with its copies on the GPU, and graphs holding more than whole copies' where the chunks run. |
| `cuda_device_memory*` (`_dv*`: `FLYX_TEST_DV`) | Serial tests verifying engines and sessions release all allocated VRAM back to the device, and that sessions' CUDA round graphs (every round kind, drafted trees, MTP's window and batched rounds included) stay inside the room `seq_bytes` counts, measured by the device's free memory (`_tiers`: K/V and StrataFlux copies in host memory, across the `auto` switch; `_dspine`: DSpine's per-session buffers and rounds), and that a session going between batched and lone rounds keeps its graphs (`_dv`, `_dv_lora`: the tiny Llama's DV files, every kind of DV round, its warm-ups batched too, beside a V-LoRA; `_dv_graphs`, `_dv_lora_graphs`: DV's round graphs within what they are counted at and under twice what they took, the canvas pass the body of a conditional node and inline (backend option `dv_conditional=0`), and the conditional nodes with their bodies on their own: the sessions as many as free memory holds for three engines, 32 to 64, or the test says why it checks nothing). |
| `gguf_reader`, `flyx_pack`, `cli_pack`, `ggml_blocks`, `gguf_models`, `gguf_cpu_ref`, `gguf_cuda*` | GGUF container validation, a `.flyx` file packed from a GGUF (`flyx pack`) read as its GGUF and the files beside it byte for byte (every block type, a split file, an MTP layer, DFlash2 and DSpine drafters of their own; what the writer and the reader refuse: a header nested too deep, numbers that are no integers, a tensor off its alignment or over another; a projector and a drafter in each other's place; `flyx pack`'s output one of its inputs; a single GGUF named as a split's part packed as one file; a list of recommended drafters packed when each opens, refused with `auto`, `all`, `none`, a repeat or a drafter the file lacks), and run as them round for round (its recommended drafter when none is named), exact per-block float64 dequant vs `gguf` Python package, layout equivalence vs `.flyx`, packed GPU execution across all block types + GGML NVFP4 + the 27B's other GGUF quantizations' mixes (gate projections in another format than their stack, NVFP4 and F8_E4M3 with their per-tensor scales; a Hadamard-rotated basis refused) + sidecar MTP/DFlash2/DSpine (a DSpine drafter file or tencent's directory beside a GGUF model: the reference's drafts; beside the quantized one, plain decoding's tokens); NVFP4 inputs (`tiny_w4a4.flyx`): the float64 backend's tokens teacher forced, and `fusion=0` leaving a pass the fused path's state bit for bit, with float32 embeddings injected too; a `--prefill-chunk` of the backend's pass limit (`max_prefill_rows`) loads and one past it is refused at load. |
| `inkling2_cpu_ref`, `inkling2_cuda` | Tiny sparse MoE and Markov DSpark model execution, fused/generic rounds, mixed quantization and fixed-seed comparisons with plain decode. |
| `model_source` | Target/companion classification and discovery, including the Markov header and adjacent DSpark files; `--shard` and `--ple-file` taking a value that names a file whole, a comma in its folder's name and all, else as a comma-separated list; a cached repository of `.flyx` tiers fetched by the tier its `flyx-tiers.json` picks, with the drafter it was measured with (`none`: `--no-spec`, prompt lookup off; none where a tier is named), taken by a load that drafts and names no drafter (`--drafter`, `FLYX_DRAFTER`, a drafter file, `--no-spec` each keeping it out), and refused, with its tiers listed, for a card too small, a bad manifest or a backend that did not open (its reason given); with no GPU the manifest not read; from the cache with one tier fetched the manifest's pick and drafter, a pick not cached refused (one other tier, or one in a directory alone, listed and not served); a manifest that is one name with another on a case-insensitive file system (kept beside the cache) refused rather than taken as none, and a pick that is one name with a path that is no `.flyx` refused without the run-by-path hint for a file in a directory. |
| `draft_ring`, `window_ring`, `gguf_cuda_unfused`, `gguf_cuda_pdl` | Window wrap, refused restores after overwrites and DFlash2 execution with packed GGUF weights; the rings checkpoints copy (sliding-window layers', the MTP layer's): their slots and rewind floor, and the MTP ring's checkpoints restored and saved after it went round with a fresh prefill's drafts. |
| `strata_profile`, `strata_snapshot` | `--kv-method auto`'s measured switch, host side (`backends/cuda/runtime/strata_profile.h`): the rule that turns a probe's measurements into a switch (only ever earlier; the copy 10% faster on every primary width; no width 10% slower at the depth or deeper up to the old switch, the audit's 1.20/1.00 then 1.20/0.80 case refused; the stagings' and hosted copies' DMA priced serial and overlapped; the spread, round_at's as time and a depth's own as a ratio, an RTX 5090's noisy round_at deciding as its quiet one does; the 4,096 floor; evidence of another placement or incomplete, a device part past the evidence's reach the same placement), the depths a probe takes (powers of two: the same for a fallback and a device part that move with free memory), the evidence a probe may give, the records a later load reads (key, round trip, damaged, stale, other keys', widths' or schedules' records as misses, writes through a file of their own; one key for a jittering fallback and device part, another for a device part before the reach, other hosted copies, another resolution or option), and what a load publishes and keeps (a complete probe within its time alone, its kernels' first launches outside that time, 500 ms of them then a measurement inside the budget published and stored, a record found running no probe, a probe whose deep pairs disagree by more than 20% used for its load and not kept; the load's one deadline debited by the record's lookup; incomplete, late, short-only, zero-timed or failing probes neither change the switch nor write a record, and a record whose commit would come past the deadline is not renamed into place; every option the kernels depend on, `rows_attention*` included, its own record); option `strata_profile`'s spellings; a snapshot's exact rows under two switches. `golden_cuda` loads a checkpoint into a load of another switch below both, refuses it between them. |
| `core_ledger`, `cpu_budget`, `hybrid_cache` | The process's CPU core ledger (`core/resources/core_ledger.h`): the backend's CPU pools' threads, the same as before without a quota (the CPU path's pool the physical cores, the hybrid's workers one fewer), within the quota rounded down with one, a document read's lease taking a core from them under a quota only, once the quota rounded down has no room for it beside them (none taken on 6 cores under 11.52 CPUs until a sixth lease), and never their last; the budget's parsers (cgroup v1/v2 quotas and paths, physical cores, a Windows job's rate); the hybrid's take tables kept between loads. `cold_expert_dot` checks the CPU path's pool under the ledger's cap (two threads at most under a cap of 2, the caller alone under 1, every task once). |
| `copy_calendar` | The copy ring's calendar (`copy_calendar`, on by default, `backends/cuda/runtime/copy_calendar.h`): four fixed buffers' bytes as one ring of positions, chunks placed first-in first-out in read order, each item of a pass's stage order waiting for the last earlier one that wrote what it writes, the lane starting items strictly in read order; against a brute-force ring over random passes (no held item overwritten, no deadlock) and on the RTX 5070 Ti's 1M layout at 300K and 900K (more chunks in flight than four buffers), and the DMA cap's pieces. |
| `elastic_load`, `elastic_load_cuda`, `cuda_loader`, `strata_copy_bytes_cuda`, `runtime_estimate_cuda` | VRAM-constrained load policy (a packed file's recommended drafters tried in order, the longest context kept: the first while it gets the context asked without the fit streaming target layers (a caller's `--gpu-layers` is no such streaming), a later one where the GPU or host memory cut it (not where `--kv-gpu` and `--kv-ram` fix both parts of the K/V) or the fit streamed layers, of equal contexts the one with the most target layers on the GPU (their counts reported), back to the earlier of equal ones, past one that does not open or load or that the backend refuses once another loaded, none tried past the last that opens; each with plain decoding's switch the cost switch pinned and its own cold-expert path; the best loaded again reported as it loads then, the next best where it no longer loads; never past a drafter named; GPU-only K/V pre-open fast-fail with slack and host-RAM diagnostics, `--ctx max` offloading, host-RAM-capped explicit `--ctx` without VRAM retry loops, and in-place expert reclaim guarded by dense-layer axis, `--ram-reserve`, kept progress, and prefill plan re-lowering), protected target arithmetic (AUTO's switch frozen for the load from the backend's advice for the session's placement, priced at that position, the same in every session; a backend that measures asked once, with the rounds the load timed, the files' identity and `FLYX_STRATA_PROFILE_DIR`; a backend option, `--kv-gpu`, `--kv-ram 0` and the other methods their own) and CUDA loader estimates (the K/V a position without sliding windows' rings), storage and precision; the copies' layout core prices against the backend's (`copy_words` against `strata_words`, and the bytes CUDA sessions of the tiny Qwen3.5, Inkling-2 and Qwen4Exp take for them at 2, 3 and 4 bits). A device whose context fails while the load times its rounds, with no round's status saying so, fails the load with the backend's message (plain and drafted). The load estimate's session at the context and prefill buffers (ABI 63), sized on the description's shapes and post-weight free VRAM, against the opened model's `seq_size` and workspace on the tiny Qwen3.5 (and with MTP / DFlash2 / DSpark / DSpine), Inkling-2 (with DSpark), Qwen4Exp (QSA, narrow and wide), and the tiny Llama in NVFP4. A later member of a serial batch whose submission fails before its round went out (its round's graph launch refused, `round_graph_launch` injected, nothing of it queued), the first member's round gone out: `launch_batch` returning 0, the member's reads the round it launched alone before the batch, then the failure, once (its `ready()` saying it is due), then the round it launched after the batch (before any read, and once the round before was read), the one it gets alone, and its checkpoint and next rounds those it gets alone. |
| `speed_copies` | The K/V of the context asked for before the copies the backend keeps only for speed: given back a step at a time where the context then fits on the GPU, kept where it would not or `--kv-gpu` limits the GPU's part. |
| `dflash2_models` | The shared DFlash2 drafter (`models/drafters/`), and DeepSpec's DSpark (taken beside the tiny Qwen3.5, refused with DFlash2's convolutions or a block past 15): config validation before tensor binding, drafter GGUFs beside the tiny Qwen3 and Llama (block, taps, context nodes), a soft-capped selector and a tap after the output norm, drafter files refused for what they say or for the model they were made for, a DFlash2 file from before `draft_from` and `sel_gate` read as DFlash2's block, a DSpark file refused beside a model whose programs do not tap for it; a DSpine drafter file taken beside its model, refused beside another, beside a block drafter already there and for a config its block does not run. |
| `tokenizer`, `bpe_merges`, `gguf_qwen2_*` | BPE merge exactness, pre-tokenizer splits, streaming UTF-8 decode. |
| `flyx_reader`, `flag_numbers`, `known_drafters`, `pick_tier`, `drafter_speeds`, `hub_search`, `cli_usage`, `hub`, `hub_concurrent`, `drafter_dir` | Malformed `.flyx` refusal, strict CLI numeric parsing, the verified drafters list (made for the model, then inferred; the kinds the build runs; a list not version 1 throughout refused whole), a repository's `flyx-tiers.json` choosing its tier (the largest card measured that the GPU holds with its display state, a headless card's own entry of a size first, the RAM column, the long-context or quality pick and the other in its place, a card no entry suits naming the smaller repository, manifests refused field by field: a drafter that is no `--drafter` word, absent or empty, a `tok_s_card` no boolean, one nested past 64 levels before it is parsed, a value of the wrong type named by its type; the repository's listing not known, a file named as no tier can be) and this machine's speeds with them (a malformed file replaced), a Hub search's pages (GGUF repositories and safetensors drafters paged together, each once, by a stand-in Hub), the command line where it is asked something or cannot be followed (`--version`, `--help`, an unknown option, a `bench --json` or `run --rounds` file that is one the command reads, under another path or a hard link, refused with the file left whole, before a Hub model is fetched), Hub SHA-256 & multi-process lock/resume (a resumed fetch's disk room counting what its partial file already holds on disk; a mirror that answers a range with the whole file refused before its answer is read through, a file of one piece still fetched from it), a repository of `.flyx` files chosen by quantization (one at its top, never one in a directory for a quantization; a refusal listing each by the name that loads it, the revision asked kept; a name no name can take, such as one with a space, no tier; every file no name loads listed by path with why (in a directory, a name none can take, another's the same name on a case-insensitive file system), no name offered for it, a bare name's refusal included; names that differ in case alone, or by trailing spaces and dots, loading neither, such a file named refused as that, not read as a third's quantization; a quantization that is a file's name at the top not offered as a selector; by a stand-in Hub, such names kept from its listing so that offline the cache, holding one of them with the other's bytes, refuses both, fetching either refused with nothing requested, the other tier loading, and nothing written for a repository not cached; from an empty cache, kept by the fetch of another tier, so that offline the name refused online is refused still, not read as that tier's quantization; offline, the cache holding a third spelling of two such names, a bare name not served it nor a fetch of it; the record of them written whole, never through a link (the repository's own included), and one that cannot be read (a path alone in it, or one spelling twice) leaving its snapshot unused and unlisted, a listing with none of them removing it; listing refused where the record cannot be kept beside a snapshot of the commit; a lone `.flyx` file beside a path of its name served by no name; online, a snapshot entry of a file's length that is not its blob fetched again, a copy of the file served as it is (beside a damaged blob too) with nothing requested, a damaged copy placed from the blob or, the blob damaged too, fetched), drafter kinds of cached repos, direct DFlash2, DFlash and DSpine directory loading. |
| `chat`, `chat_qwen35`, `chat_replies`, `reply_grammars`, `xgrammar_local_changes` | Template rendering vs `transformers`, native Qwen3.5 renderer vs Jinja on 3000 generated conversations, XML/JSON reply parsing, the APIs' tool_choice and answer formats (a required or named call with a JSON answer refused, and a format that is no JSON answer's, in each API's names for them), XGrammar structural tags, and the vendored XGrammar's differences from upstream (`third_party/xgrammar/README.flyx.md`) on vocabularies made by hand: mask and acceptance for every token at every step. |
| `request`, `generation_edges`, `reply_text`, `round_chooser`, `lookup_memory`, `round_costs_learned`, `thinking_budget`, `memory_budget`, `plan_chooser`, `snapshot_store`, `strata_snapshot`, `parked_edit`, `telemetry`, `response_store`, `request_log` | Core request pipeline (thinking asked of a template without thinking refused as it renders; a required or named tool call with a JSON answer refused before any format is asked), stop-string boundary handling, speculation width/drafter chooser and the round costs it learns at the context from the rounds read, a long prompt's lookup index that host memory refuses (no lookup rounds, nothing thrown to the scheduler's thread), a reply's thinking counted and closed at its budget (a drafter's reply under it plain decoding's), a reply's limit where its request names none (`serve --max-tokens`, the model's own, the context's end), VRAM/RAM tier planner (and AUTO's switch, measured where the backend measures: prepared once for the copied placement and forgotten where another placement is frozen, a whole exact session tried with the copy only where it keeps every position and the second session `fit_second_session` would seat for it does no worse, `--sessions 2` included; a pair the second session's fit places otherwise than the measured session taking the switch without the measurements, and the 30 MB host case's measured session kept with its own placement; a switch the backend's placement check turns the measurements down for reported as the rule's, never as measured; with no copy kept, a backend option at or past the context named as the switch's reason (the backend's forgetting reports it pinned), a model the backend keeps no copy for as the backend's; at a plain session's GPU part: the copies' bytes by architecture and bits, the 27B at 163,840 and 262,144 tokens on a 16 GB RTX 5060 Ti with the elastic pair guard, Inkling-2 at 1M on 16 GB and on an RTX 5090), the per-request plan chooser's cost model (a plan predicts its own round, layouts decide between the paths, the TTFT and inter-token guardrail, hysteresis), host/disk snapshot stores, telemetry snapshot. |
| `scheduler_*`, `session_host_budget`, `model_host`, `capi`, `python_binding`, `convert_*` | Multi-session scheduling, concurrent generation (`scheduler_member_failure`: a batch member whose submission fails after the other's round went out (the reference backend refusing its plan), with a round of its own unread, in batches two a session deep: its read reports the failure after that round and before the rounds launched since, and its request ends there with the backend's message, no round of it going out after and what it streamed before being what it gives alone, the other reply its own alone), prewarm/superseding semantics, session keys (`scheduler_session_keys`: slots of their own, eviction order, adoption, growth), refused-session guards, a model switch that loads only once the old model is closed, C API & Python `ctypes` binding (a required or named tool call with a JSON `response_format` refused in the reader's words, `tool_choice` `auto` with one taken), converter UTF-8/CLI checks. |
| `server_hardening` | What a hostile or broken client sends a live `flyx serve`, and what a browser brings: none of it ends the process, fills its memory, holds its workers or reads what it should not (`tests/apps/flyx-server/hardening.py` lists the checks). |
| `api_compat`, `streaming_tool_calls`, `queued_request_*`, `stream_cancel_log`, `client_conversations`, `codex_threads`, `session_affinity`, `server_documents`, `remembered_model`, `server_load_options`, `kv_method_flags`, `cli_utf8_paths` | Live `flyx serve` and CLI integration tests (OpenAI Chat/Responses, Anthropic Messages, a required or named tool call with a JSON answer refused on each, streamed too, and by `count_tokens`, and `tool_choice: auto` with one taken, streamed too, Anthropic's thinking: none unless asked, a budget kept, `enabled` refused with HTTP 400, streamed too, where the template has no thinking markers and `adaptive` and `disabled` taken, a `chat_template_kwargs` `enable_thinking` that is no boolean refused with HTTP 400 on `/v1/messages` and `count_tokens` as on chat completions, `count_tokens` refusing an assistant prefill with `output_config.format` as `/v1/messages` does and taking a `stream` or `max_tokens: 0` it does not check; cancellation, a stream stopped logged with its usage, session isolation, named sessions kept on their own slots, documents in all three APIs read as their text with the limits' refusals, remembered `serve.json`, a server started with no model taking its first load's settings from one `POST /v1/load` as the dashboard posts them). |
| `document_reader` | `core/document/` on files the test makes: DEFLATE and ZIP within their limits (zip bombs refused before inflating), Word, PowerPoint and Excel text, PDFs (cross-reference tables and streams, object streams, Flate, ToUnicode and simple encodings, page ranges, rebuilt cross-references, encrypted files refused, scanned pages as images), text files, the parse cache, the APIs' document blocks, 1200 damaged files read or refused without a crash, and hostile files refused within their budgets, each in under 3 s (about 200 ms at most on a desktop) (an inline page tree kept while the file is scanned, a raw stream named 65536 times, text bombs from forms and shared strings, an object stream of 1.3 million objects, nested trailers, repeated object numbers, streams with no end, shared page-tree kids, a 200000-range CMap, 65000 ZIP members, a 1 MiB `pages`; object-stream entries aliasing or overlapping one huge string, strings left open in 200000 objects, XLSX rows padded to column 1024 and sheet names that escape past 16 MiB, 15 MiB of `</document` in a file and in an Anthropic content source, a 32 MiB comment form drawn 1000 times, tables nested 100000 deep, unclosed elements, 1.7 million empty shared strings, 8 MiB of `&`, a 12 MiB scan on 30 pages, 600 pages of distinct 12 MiB page images, a row of 2 million empty Word cells), with the most memory each held checked too (the test counts its own allocations; ten times the time under sanitizers and in debug builds). `document_test FILE [PAGES] [vision]` prints what the model reads of a file. |
| `gemm_tables` | `tools/codegen/gen_gemm_tables.py` validation, table inheritance, and invalid-table rejection (`cuda_ops` additionally verifies compiled table reachability via `test_gemm_tables_compiled`, rows 1..64, MoE `moe_gate_up` rule reachability via `test_moe_gate_up_rules`, and a drafting pass's K partition by K alone in every table via `test_gemm_draft_tables`). |
| `golden_cpu_ref_llama*`, `golden_cuda_llama*`, `tokenizer_minicpm5`, `llama_models` (`llama_models_dv`: with DV's file too, `FLYX_TEST_DV`), `converter` | The tiny Llama (MiniCPM5-1B's layers: no q/k norms, 16 query heads on 2 KV heads of 128) against `transformers` in float64 (plain decoding, unfused, `rows_mma`, NVFP4, prompt passes of up to 64 rows, batched rounds, `--kv-method auto` reading every position exactly: strata has no kernels for its heads, an explicit strata is refused, and past the switch's place auto gives exact's tokens), MiniCPM5's pre-tokenizer, Llama descriptions and refusals, the converter's Llama path. |
| `golden_cuda_llama_dv*`, `golden_cpu_ref_llama_dv*`, `dv_models`, `dv_trees`, `dv_canvas`, `dv_convert*`, `reference_dv*`, `dv_counts` (`FLYX_TEST_DV`) | DV: plain decoding's tokens in every mode (15 and 31 drafts, beam and pool, 8/16/32 slots, causal, two rounds in flight, graphs on and off, rewind, restore, stop strings, sampled and with penalties, FP8 and host K/V, rounds mixed with lookup rounds, wide ones too (`wide=1`), and `wide=0`'s trees of 15, rounds of several sequences, a chat's checkpoint at a message boundary inside a prefill pass restored, adaptive stopping on and off, none planned for DV); DV's drafts against `flyx_ref/dv.py` in float64; the description and its refusals; the float64 tree and canvas pieces; the converter byte for byte; the Python reference against bifill-dv's functions; `check_dv.py`'s counts. |
| `golden_cuda_llama_lora*`, `golden_cuda_llama_dv31_lora*` and `dv_convert_lora` (`FLYX_TEST_DV`), `lora_convert`, `residual_decision` | The V-LoRA: the tiny Llama with a target LoRA against `transformers` with it merged (float64), on both backends, unfused and `rows_mma`, its NVFP4 linears, DV beside it; `.flyx` format 2 and the converter; each backend's bf16 prefill residual decision (`-v`), taken by the NVFP4 Llama with NVFP4 inputs and never with adapters (a device without FP4 tensor cores, or a build without their kernels, is held to its refusal of NVFP4 inputs instead: which one, from `nvidia-smi`'s compute capability and the build, not from the backend's own say). |
| `golden_*_qwen3_lora*`, `golden_*_qwen3_gguf_lora`, `golden_*_qwen35_lora*`, `golden_*_qwen35_gguf_lora`, `peft_dir`, `hub`, `model_source`, `lora_load`, `residual_decision`, `cuda_ops` (`test_lora_kernels`) | A PEFT adapter given with `--lora`: the tiny Qwen3 (rank 6, the padded path) and Qwen3.5 (attention, MLP and gated delta net linears) against `transformers` with it merged (float64), `.flyx` and GGUF, both backends, unfused and with `lora_glu=0`; the adapter folder's reader and what it refuses by name (DoRA, aLoRA, base-changing initializations, a head's or vision tower's adapter, an over-long tensor name, a linear's lora_A or lora_B alone or twice: the listing of a repository's adapters and the load alike; a config or safetensors header of more than 16 MiB, before it is read); a repository's adapter folders and their names (`hub`); an adapter's config listed past 16 MiB refused before either file is fetched (`model_source`); the server's way in (listed, loaded, remembered, refused with its reason; a cached repository's adapters listed as the load then finds them; the Hub endpoints offline); the bf16 residual's decision beside adapters on GDN layers alone, and a GDN-only adapter beside `tiny_w4a4.flyx` run through 40-token prefill passes with NVFP4 inputs, its tokens held to the float64 backend's, teacher forced; each adapter kernel against float64 and its rows' bits alone. |
| `golden_cuda_quant_q4_k`, `golden_cuda_quant_q8_0`, `tree_bench_context` | Tree rounds of up to 64 rows on quantized Qwen3 GGUFs held to their own decoding; `tree_bench` timing every width from the same context. |
| `round_plans`, `plans_test`, `calibrate_test`, `round_costs_plausible`, `scheduler_cuda_dv` and `dv_choice_replay` (`FLYX_TEST_DV`) | DV's rounds chosen per round: the plans (widths, warm-up, refusals), costs at the context and their re-timing (a round said timed had none of its reads fail, against a backend failing each read in turn; a round of any kind that finds the GPU's context failed fails the load), a DV file's rounds in requests that run at once, and the chooser's replay on the traces in `bench/replay/dv_traces/`. |
| `bench_prompts`, `same_runs`, `tiers_table`, `host_ram` | `flyx bench --prompts` (a prompt set, its JSON record), `bench/ab/same_runs.py` (two runs' answers and rounds compared) and `bench/tiers/tiers_table.py` on loads made up (the tier table, a fit load not measured unless flyx exited (`.ok`, `.fail`), a tier no finished `speed` run (its header closed once every run was compared) ran on the timing GPU (one a stopped run began, whatever its logs; a card's: one a stopped run there began, a finished run's empty directory of it no failure there) leaving the card incomplete whether `fit` measured it or not, a tier every run of which failed in a finished run a failure and no tier not run, a decode report cut short before its `| finish N]` or of a rep with no `.ok` (it exited non-zero) no timing, a card of `--cards` `fit` made no directory of (a headless one too) incomplete, a load not measured that a measured drafter of its tier at the model's own context outruns on the card (or is as fast as, before it in `DRAFTERS`; plain decoding, whatever its speed, where a drafter of its tier passing there gets that context) changing nothing, a card's quality, long-context and no-drafter tiers and their drafters (no no-drafter row where a drafter of the tier was not measured), models merged by their own picks' ppl, the card's own speeds (a headless card's apart), `--min-tok-s`, the layers flyx streamed from RAM, one block drafter a tier (`--files`: the fastest card's, every card picking among it, one it does not hold not measured leaving the card complete unless the card's vote could change the tier's file (a tie won by the card voting first; a vote for the drafter already winning changing nothing; one not timed counting), plain decoding a card's pick where only a drafter the file does not hold runs, and `--order` keeping it alone and every card's pick, slower and larger too, refusing a `speed` run not finished, a `cards.json` it cannot read, one with no or a wrong `files` entry, or a choice not timed; `--manifest` refusing a pick its packed file does not hold or with no packed file, or a `speed-header.txt` not closed, the drafters read from the file's own header (one recommending other settings alone records none, one that is no `.flyx`, of a format flyx does not read (its version, a root that is no object, `requires`), is cut short, holds no lists of names or records a configuration under another `--drafter` word than `--words` refused); `--verify` comparing configurations, not `--drafter` words, on the load's last run's report and log alone, from `run_tiers.sh`'s line on (a report cut short or a later load's line after it none, drafting read from its `--rounds` file, sparse drafting too, the file the report's run (as many rounds; an empty one none) with drafts of the drafter kept alone, none of another drafter's, of a round of no drafter's or of prompt lookup's; a plain pick taking no drafter and drafting nothing, its report giving no drafts or drafter's rounds either), `--drafted` (`pack`'s check of the packed file's own drafter by its `--rounds` file, alike, the drafter not dropped, on the last run alone), under the policy `cards.json` was ranked by, `--pick-flags` loading plain decoding's pick with `--no-spec`), `flyx-tiers.json`, `--verify` against the card table's picks, the inputs refused) and `bench/tiers/host_ram.py` (the RAM flyx counts as available, cgroup limits included, on a `/proc` made up; a RAM size that is no positive number, or past an exbibyte, refused). |

---

## 4. CUDA Graph Tracing on Windows (CUPTI)

When configured with `FLYX_TESTS=ON` and CUPTI headers + `cupti.lib` present (optional `cufilt.lib` + `nv_decode.h` for symbol demangling), CMake builds `flyx-trace`. Place the matching CUPTI runtime DLL on `PATH`:

```powershell
cmake --build $BuildDir --target flyx-trace
$env:CUDA_INJECTION64_PATH = (Resolve-Path "$BuildDir\bin\libflyx-trace.dll").Path
$env:FLYX_TRACE = Join-Path $PWD 'rounds.tsv'
& "$BuildDir\bin\flyx.exe" run $Model -p hello --no-spec --ignore-eos -n 128
Remove-Item Env:\CUDA_INJECTION64_PATH, Env:\FLYX_TRACE
python bench\trace\gaps.py rounds.tsv --sequence
```

The TSV logs GPU kernel, copy, and memset intervals (`%p` expands PID for multi-process runs). Measure end-to-end throughput separately without CUPTI injection.

---

## 5. Coding Agent & Dashboard Checks

### Dashboard Tests

```sh
# Render Integration page across all 7 languages (open + keyed) without running a server
python tests/apps/flyx-server/check_dashboard_integration.py    # Playwright + PyYAML; --browser msedge for Edge

# Replay complete, interrupted, and error SSE streams in the Chat tab, and its browser-kept history
python tests/apps/flyx-server/check_dashboard_chat.py

# Model page: load settings and what a reload posts (--prefer kept, not carried to another model), the command line
# through this system's shells, the library (Hugging Face, this machine's folders, the fit tags of both), a server with
# nothing loaded, the load settings a load's gear opens before it starts (what that first load posts)
python tests/apps/flyx-server/check_dashboard_model.py

# Light and dark themes: light as it was, dark before the first paint and across a reload, the system's setting
# followed while nothing is chosen, a browser without storage, the menu in all 7 languages
python tests/apps/flyx-server/check_dashboard_theme.py

# The frame: at a phone's width no page wider than the screen and the sidebar a drawer (the menu button, a page
# chosen, a tap beside it, Escape); at both widths the chat, request log and server log within the window
python tests/apps/flyx-server/check_dashboard_layout.py
```

### Coding Agent Integration Tests

Verified agents: **Claude Code** (Anthropic Messages), **Codex CLI** (OpenAI Responses), **DeepSeek Harness**, **OpenCode**, and **Pi** (OpenAI Chat Completions), on both Linux/WSL2 and native Windows (loopback open and `--api-key`).

To verify an agent end-to-end:
1. Start `flyx serve MODEL` and copy the client configuration from `http://127.0.0.1:8080/` → **Integration**.
2. In an empty temporary workspace, write a random string to `probe.txt` (keep the string out of the prompt).
3. Ask the agent to read `probe.txt` and return its exact content; verify both directions of the tool protocol in the agent's reply and in `GET /v1/requests`.
4. Note for Claude Code: set `CLAUDE_CODE_MAX_OUTPUT_TOKENS=4096` if the client defaults to an oversized `max_tokens` for custom local model IDs. For Codex CLI on native Windows, use `-c windows.sandbox=mxc --sandbox read-only` if default shell probing is restricted.
