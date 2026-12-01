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
| `make_assets`, `make_gguf_assets` | Fixture generators: tiny Qwen3.5 + DFlash2 (BF16/NVFP4), + DFlash, + DSpine (and with a window of 8) and a tiny DSpark as DeepSpec saves one, with float64 reference golden outputs, tiny Qwen3 with `transformers` golden outputs, and GGUF fixtures across all GGML block types. `make_gguf_assets` also writes the tiny gpt-oss (`tests/core/modelfile/tiny_gpt_oss.py`), the tiny Gemma 4 (`tests/core/modelfile/tiny_gemma4.py`: dense in Q8_0 and float32; with experts in Q8_0, float32 and GGML NVFP4; E2B's and E4B's layers with global heads of 512, `tiny_gemma4_e.*`; the assistants as Google ships them and as llama.cpp's GGUF; the same weights through python/convert as `.flyx` files, `tiny_gemma4_moe_f32.flyx` through its MoE rules; `transformers`' tokens and first drafts) and a tokenizer of Gemma 4's kind (`gemma4_tokenizer.py`). Each of the three makes its files again where one is missing or its stamp is not the digest of what they are made from now (the script, the files it reads, python/convert's where it writes `.flyx` files, the packages' versions: `fixture_common.py`, which also holds the byte tokens and GGML blocks the tiny gpt-oss and Gemma 4 share). |
| `reference_vs_transformers` | Checks `python/reference` float64 reference against HuggingFace `transformers`. |
| `cuda_ops` | Every CUDA kernel (`tests/backends/cuda/op_test_*.cu`; DSpine's bridge and walk in `op_test_dspine.cu`; Gemma 4's per-layer inputs, norms after projections, scales, GELU (tanh), proportional rotary, clustered head and experts in `op_test_gemma4.cu`, `--filter gemma4`; attention at head dim 512 beside the other head dims) against `ops/<op>/ref.h` and `ops/sampling/sampling.h` (seeded; override via `FLYX_OPS_SEED`). |
| `golden_cpu_ref*`, `golden_cuda*` | End-to-end token-for-token checks: plain, MTP, DFlash2 (and DFlash or DSpine in its place, `_dflash`, a DFlash of a block of 8 `_dflash8` (batched rounds each drafted alone), `_dspine`, `_dspine_window`, a drafter of one layer `_dspine1`, a block of 8 `_dspine8`, beside the NVFP4 copy `_dspine_nvfp4`; EAGLE-4 in MTP's place `_eagle4`, `_eagle4_unfused`, `_eagle4_window`, `_eagle4_nvfp4`, its trees with its chains on CUDA; on the tiny Qwen3, `_qwen3_dflash`, `_qwen3_dspine`, `_qwen3_eagle4`, and in the default run its drafts against the reference drafter's from `transformers`' hidden states), lookup drafts, forced long accepted runs, rollback, checkpoint restore, edited prompts, seeded sampling, stop strings, penalties, grammar enforcement, tree rounds, FP8 KV, tiered host KV, 2-bit StrataFlux & `auto` switch, fused vs unfused (`fusion=0`), PDL on/off, Qwen3 second architecture, sliding-window DFlash2, adaptive stopping on and off; DSpark's drafts against the float64 reference beside Qwen3.5 and Qwen3, spec == plain greedy and sampled (coupled drafts), its draft trees, its bf16 projections (`draft_weights=exact`). |
| `golden_cuda_copy_ring` | StrataFlux copies in host memory read through the copy ring in two to four chunks (21,000 to 29,600 positions, `strata_copy_chunks=16`): staged by DMA and by the stage kernel, copied on the attention's stream, both scans, MTP's and the block drafter's rows, two sessions' rounds batched; whole copies, as the default chooses here and asked for, and wide lookup rounds (whole copies staged once for their rows), across an edited prompt's rewind and past 4,096 more positions: the tokens of the same engine with its copies on the GPU, and graphs holding more than whole copies' where the chunks run. |
| `cuda_device_memory*` (`_dv*`: `FLYX_TEST_DV`) | Serial tests verifying engines and sessions release all allocated VRAM back to the device, and that sessions' CUDA round graphs (every round kind, drafted trees, MTP's window and batched rounds included) stay inside the room `seq_bytes` counts, measured by the device's free memory (`_tiers`: K/V and StrataFlux copies in host memory, across the `auto` switch; `_dspine`: DSpine's per-session buffers and rounds), and that a session going between batched and lone rounds keeps its graphs (`_dv`, `_dv_lora`: the tiny Llama's DV files, every kind of DV round, its warm-ups batched too, beside a V-LoRA; `_dv_graphs`, `_dv_lora_graphs`: DV's round graphs within what they are counted at and under twice what they took, the canvas pass the body of a conditional node and inline (backend option `dv_conditional=0`), and the conditional nodes with their bodies on their own: the sessions as many as free memory holds for three engines, 32 to 64, or the test says why it checks nothing). |
| `gguf_reader`, `flyx_pack`, `cli_pack`, `ggml_blocks`, `gguf_models`, `gguf_cpu_ref`, `gguf_cuda*` | GGUF container validation, a `.flyx` file packed from a GGUF (`flyx pack`) read as its GGUF and the files beside it byte for byte (every block type, a split file, an MTP layer, DFlash2 and DSpine drafters of their own; what the writer and the reader refuse: a header nested too deep, numbers that are no integers, a tensor off its alignment or over another; a projector and a drafter in each other's place; `flyx pack`'s output one of its inputs; a single GGUF named as a split's part packed as one file; a list of recommended drafters packed when each opens, refused with `auto`, `all`, `none`, a repeat or a drafter the file lacks), and run as them round for round (its recommended drafter when none is named), exact per-block float64 dequant vs `gguf` Python package, layout equivalence vs `.flyx` (Gemma 4's three pairs of one model's values, dense, E2B / E4B and float32 experts: the same description, flags and programs), packed GPU execution across all block types + GGML NVFP4 + the 27B's other GGUF quantizations' mixes (gate projections in another format than their stack, NVFP4 and F8_E4M3 with their per-tensor scales; a Hadamard-rotated basis refused) + sidecar MTP/DFlash2/DSpine (a DSpine drafter file or tencent's directory beside a GGUF model: the reference's drafts; beside the quantized one, plain decoding's tokens); NVFP4 inputs (`tiny_w4a4.flyx`): the float64 backend's tokens teacher forced, and `fusion=0` leaving a pass the fused path's state bit for bit, with float32 embeddings injected too; the tiny gpt-oss's thinking budget through the request path (its analysis closed at the budget, the model's own tokens after the `<\|end\|>`, prompt lookup's reply plain decoding's; the tokens harmony's rule asks one by one where it holds tokens free, as the tokenizer writes them, `<\|message\|>` and `<` and no letter; a refusal of harmony's own held in a sampled reply, a token after the budget's `<\|end\|>` that the rule refuses there and another chosen, plain and looked up; an analysis it ends itself as the budget runs out, its own `<\|end\|>` the close with nothing written for it, the rule holding after that close); the tiny gpt-oss at heads of 32 and of 64 (the CUDA backend's kernels for gpt-oss's heads) against `transformers` with exact inputs, and a prompt's last row the same logits bit for bit after one prefill pass, two, and one with `fusion=0`, in each mode of the experts' inputs; `--prefill-chunk` past the CUDA backend's 16384 rows refused at load. Gemma 4 (`tests/core/modelfile/tiny_gemma4.py`, `gguf_e2e_test`'s `gemma4_*` checks): the tiny model in Q8_0 and float32, with experts beside every MLP (26B-A4B's layers, in Q8_0, in float32 and in GGML NVFP4, gate and up apart, each over per-expert scales of its own), with E2B's and E4B's layers (an input of its own for every layer, global heads of 512, shared K/V layers, a clustered assistant head), and the same weights from transformers' layout through python/convert (`tiny_gemma4.flyx`, `tiny_gemma4_e.flyx`, `tiny_gemma4_moe_f32.flyx`, and the MLPs in NVFP4 as NVIDIA's checkpoints): transformers' tokens, prefill in passes of up to 16 and of 64 rows; prompt lookup's rounds and `fusion=0` plain decoding's tokens, the float64 backend's teacher forced; two sessions decoding at once each its own tokens, and a session's continuation and edited prompt a fresh session's, plain and beside its assistant; its assistant, from its directory and from its GGUF: transformers' first drafts and plain decoding's tokens, greedy and seeded, its linears as stored under `draft_weights=auto` on CUDA (32 wide: narrow), and refused beside a model of other K/V heads, beside another architecture's and as a second MTP drafter; on CUDA, head dim 512's rounds with rows on both sides of `rows_attention_from=16` (the assistant's, lookup's and `fusion=0` plain decoding's tokens) and its passes under `attention=split` (transformers' tokens); a prompt's last row the same logits bit for bit after one prefill pass, two, and one with `fusion=0` (`gemma4_passes`: its experts in Q8_0 and in bf16, and E2B's and E4B's layers, whose pass that samples nothing skips the layers on another's K/V and so leaves `replay_head` no pre-head vector, where the dense model's leaves its end's). |
| `inkling2_cpu_ref`, `inkling2_cuda` | Tiny sparse MoE and Markov DSpark model execution, fused/generic rounds, mixed quantization and fixed-seed comparisons with plain decode. |
| `model_source` | Target/companion classification and discovery, including the Markov header and adjacent DSpark files, and a GGUF repository's MTP file (Gemma 4's assistant) taken for a model without an MTP layer, but not beside a named MTP drafter (the assistant's directory). |
| `draft_ring`, `window_ring`, `gguf_cuda_unfused`, `gguf_cuda_pdl` | Window wrap, refused restores after overwrites and DFlash2 execution with packed GGUF weights; the rings checkpoints copy (sliding-window layers', the MTP layer's): their slots and rewind floor, and the MTP ring's checkpoints restored and saved after it went round with a fresh prefill's drafts. |
| `strata_profile`, `strata_snapshot` | `--kv-method auto`'s measured switch, host side (`backends/cuda/runtime/strata_profile.h`): the rule that turns a probe's measurements into a switch (only ever earlier; the copy 10% faster on every primary width; no width 10% slower at the depth or deeper up to the old switch, the audit's 1.20/1.00 then 1.20/0.80 case refused; the stagings' and hosted copies' DMA priced serial and overlapped; the spread, round_at's as time and a depth's own as a ratio, an RTX 5090's noisy round_at deciding as its quiet one does; the 4,096 floor; evidence of another placement or incomplete, a device part past the evidence's reach the same placement), the depths a probe takes (powers of two: the same for a fallback and a device part that move with free memory), the evidence a probe may give, the records a later load reads (key, round trip, damaged, stale, other keys', widths' or schedules' records as misses, writes through a file of their own; one key for a jittering fallback and device part, another for a device part before the reach, other hosted copies, another resolution or option), and what a load publishes and keeps (a complete probe within its time alone, its kernels' first launches outside that time, 500 ms of them then a measurement inside the budget published and stored, a record found running no probe, a probe whose deep pairs disagree by more than 20% used for its load and not kept; the load's one deadline debited by the record's lookup; incomplete, late, short-only, zero-timed or failing probes neither change the switch nor write a record, and a record whose commit would come past the deadline is not renamed into place; every option the kernels depend on, `rows_attention*` included, its own record); option `strata_profile`'s spellings; a snapshot's exact rows under two switches. `golden_cuda` loads a checkpoint into a load of another switch below both, refuses it between them. |
| `elastic_load`, `elastic_load_cuda`, `cuda_loader`, `strata_copy_bytes_cuda` | VRAM-constrained load policy (a packed file's recommended drafters tried in order, the longest context kept: the first while it gets the context asked, a later one where it does not, back to the earlier of equal ones, past one that does not load; never past a drafter named), protected target arithmetic (AUTO's switch frozen for the load from the backend's advice for the session's placement, priced at that position, the same in every session; a backend that measures asked once, with the rounds the load timed, the files' identity and `FLYX_STRATA_PROFILE_DIR`; a backend option, `--kv-gpu`, `--kv-ram 0` and the other methods their own) and CUDA loader estimates (the K/V a position without sliding windows' rings), storage and precision (Gemma 4's: its assistant counted as the drafter bind() binds, its linears under every `draft_weights` (under `auto` as stored where it is 512 wide or narrower, NVFP4 where wider, as its block asks over that), its clustered head given no 1-bit copy; a token table, the embedding's or the per-layer inputs', counted where bind() puts it; refused at load: an FP8 cache at head dim 512, a clustered head its pick cannot score, adapters on an attention with a norm after o, MTP's, EAGLE-4's and DV's gathers beside a scaled embedding; no batched rounds of an attention on another's K/V); the copies' layout core prices against the backend's (`copy_words` against `strata_words`, and the bytes CUDA sessions of the tiny Qwen3.5, Inkling-2 and Qwen4Exp take for them at 2, 3 and 4 bits). |
| `cpu_ref_open` | The MLP and attention blocks the float64 backend refuses at open, as the CUDA backend does at load (so that it runs no file the engine turns away): adapters on any MLP but SwiGLU added as it is (another activation, a norm after down, a layer scalar: Gemma's MLPs and the one beside an MoE block's experts) and on an attention block with a norm after o, a layer scalar without the norm after down; the plain SwiGLU MLP and attention with adapters, and Gemma's without them, open. |
| `speed_copies` | The K/V of the context asked for before the copies the backend keeps only for speed: given back a step at a time where the context then fits on the GPU, kept where it would not or `--kv-gpu` limits the GPU's part. |
| `dflash2_models` | The shared DFlash2 drafter (`models/drafters/`), and DeepSpec's DSpark (taken beside the tiny Qwen3.5, refused with DFlash2's convolutions or a block past 15): config validation before tensor binding, drafter GGUFs beside the tiny Qwen3 and Llama (block, taps, context nodes), a soft-capped selector and a tap after the output norm, drafter files refused for what they say or for the model they were made for, a DFlash2 file from before `draft_from` and `sel_gate` read as DFlash2's block, a DSpark file refused beside a model whose programs do not tap for it; a DSpine drafter file taken beside its model, refused beside another, beside a block drafter already there and for a config its block does not run. |
| `tokenizer`, `bpe_merges`, `gguf_qwen2_*`, `gguf_gemma4_tok`, `flyx_gemma4_tok` | BPE merge exactness, pre-tokenizer splits, streaming UTF-8 decode; Gemma 4's SentencePiece BPE (spaces as U+2581, byte tokens `<0x00>`..`<0xFF>`) from a `gemma4` GGUF vocabulary and from its `tokenizer.json` through python/convert (`tests/core/modelfile/gemma4_tokenizer.py`), against `tokenizers` (the tables python/convert writes and what it refuses: `converter`); its cut at newlines, and refused as they load: a vocabulary with a piece that mixes a newline with other text, the `gemma4` pipeline without its byte tokens or after NFC, byte tokens beside another pre-tokenizer (`bpe_merges`). |
| `flyx_reader`, `flag_numbers`, `known_drafters`, `drafter_speeds`, `hub_search`, `cli_usage`, `hub`, `hub_concurrent`, `drafter_dir` | Malformed `.flyx` refusal, strict CLI numeric parsing, the verified drafters list (made for the model, then inferred; the kinds the build runs; a list not version 1 throughout refused whole) and this machine's speeds with them (a malformed file replaced), a Hub search's pages (GGUF repositories and safetensors drafters paged together, each once, by a stand-in Hub), the command line where it is asked something or cannot be followed (`--version`, `--help`, an unknown option), Hub SHA-256 & multi-process lock/resume, a repository of `.flyx` files chosen by quantization (one at its top, never one in a directory for a quantization), drafter kinds of cached repos (Gemma 4's assistants: `mtp`), direct DFlash2, DFlash and DSpine directory loading, and Gemma 4's assistant's directory (its kind, the width and vocabulary it was made for; refused beside a Qwen3.5 by its kind; its rotary read as transformers 5.22 reads its `config.json`, as python/convert reads a target's (`converter`): a global rotary without `partial_rotary_factor` turns the whole head, the config's own share stands in for it, no `rope_parameters` is `Gemma4TextConfig`'s, and what transformers fails on or turns another way is refused). |
| `chat`, `chat_qwen35`, `chat_replies`, `chat_harmony`, `chat_gemma4`, `reply_grammars`, `xgrammar_local_changes` | Template rendering vs `transformers` (every template, Gemma 4's two among them, renders every chat case, thinking on and off), native Qwen3.5 renderer vs Jinja on 3000 generated conversations, XML/JSON reply parsing, the APIs' tool_choice and answer formats (a required or named call with a JSON answer refused, and a format that is no JSON answer's, in each API's names for them), harmony's channels and calls (from inside an analysis message a generation prompt opened, a call on analysis none, and a tool call, its recipient after the channel or in the role, or the final channel after a thinking budget's close; what a spent budget refuses, with and without tools, against what the parser reads: a header's end where it reads the final channel's text or a call, with or without a content type, refused where it reads other text; a header's channel word only a beginning of `final` or, with tools, of `commentary`, ` final`, ` analysis`, `Final`, `finally` refused; `commentary`'s recipient only a beginning of `functions.`; no end of the reply before the reply's first message; what the rule keeps a few dozen bytes however long a header grows, read as the whole text; every header reached from the close by three tokens able to end, and read by the parser as final's or a call where it ends), Gemma 4's replies (the thought channel as thinking, `<\|tool_call>` calls with Gemma's arguments, unclosed, empty and stray channel marks, whole and byte by byte) and its template's chat with its thinking marks wherever the engine looks for them (a generation prompt's open thought, a thinking budget's markers, the reply grammar), XGrammar structural tags (reply grammars in both call languages and in Gemma 4's, compiled and run token by token), and the vendored XGrammar's differences from upstream (`third_party/xgrammar/README.flyx.md`) on vocabularies made by hand: mask and acceptance for every token at every step. |
| `request`, `generation_edges`, `reply_text`, `round_chooser`, `round_costs_learned`, `thinking_budget`, `memory_budget`, `prefill_chunk`, `snapshot_store`, `strata_snapshot`, `parked_edit`, `telemetry`, `response_store`, `request_log` | Core request pipeline (thinking asked of a template without thinking refused as it renders; a required or named tool call with a JSON answer refused before any format is asked), stop-string boundary handling, speculation width/drafter chooser and the round costs it learns at the context from the rounds read, a reply's thinking counted and closed at its budget (a drafter's reply under it plain decoding's, greedy and sampled, the model's own continuation after the close; where the budget runs out the model chooses first, at the first round's first token and later, a close of one token: the close the model writes there itself its own, the reply the one with no budget, another token refused and the close chosen in its place; once the budget is spent, by its close or the model's own, a token the format's rule refuses chosen again, another in its place, plain and drafted alike, greedy, sampled and under a presence penalty, a stop token of the request's refused where the rule says the reply may not end yet (where it may, the reply ends at it), two refused at once and a third coming in their place, and the budget giving way where the reply's grammar takes only tokens it refuses; sampled replies unlike the greedy ones, drafts given so that the budget runs out, or the refused token comes, in a drafted row; the budget's refusals counted apart from the grammar's; a budget of 0 refused; harmony's analysis messages, a message with a recipient none while the budget lasts, a tool call after the budget's close, its recipient after the channel or in the role; once the budget is spent harmony's rule: a header ends only as the final channel's or a call's (the recipient in the role or after the channel, typed in pieces or not, with a content type, `<\|constrain\|>` and one, or none), one that may yet become either refused at `<\|message\|>` and at the `<` that would begin to spell it, a header's channel word only a beginning of `final` (with tools of `commentary`) in whatever pieces it comes (` final`, `Final`, `finally`, `anal` then `ysis` refused), `commentary`'s recipient only a beginning of `functions.`, until the reply's first message no stop token, control tokens spelled in ordinary tokens read as theirs; the rule's mask at every state reached from the close by three tokens every token's verdict, and every header reached able to end; on the tiny gpt-oss's tokenizer each such header as it writes them, with tools and without, read by the request's parser as the rule has it, the model file's stop tokens refused until final's message), a reply's limit where its request names none (`serve --max-tokens`, the model's own, the context's end), VRAM/RAM tier planner (and AUTO's switch, measured where the backend measures: prepared once for the copied placement and forgotten where another placement is frozen, a whole exact session tried with the copy only where it keeps every position and the second session `fit_second_session` would seat for it does no worse, `--sessions 2` included; a pair the second session's fit places otherwise than the measured session taking the switch without the measurements, and the 30 MB host case's measured session kept with its own placement; a switch the backend's placement check turns the measurements down for reported as the rule's, never as measured; with no copy kept, a backend option at or past the context named as the switch's reason (the backend's forgetting reports it pinned), a model the backend keeps no copy for as the backend's; at a plain session's GPU part: the copies' bytes by architecture and bits, the 27B at 163,840 and 262,144 tokens on a 16 GB RTX 5060 Ti with the elastic pair guard, Inkling-2 at 1M on 16 GB and on an RTX 5090), the rows of a prefill pass of an automatic size (by the memory the weights leave and the model's MoE blocks), host/disk snapshot stores, telemetry snapshot. |
| `scheduler_*`, `session_host_budget`, `model_host`, `capi`, `python_binding`, `convert_*` | Multi-session scheduling, concurrent generation, prewarm/superseding semantics, session keys (`scheduler_session_keys`: slots of their own, eviction order, adoption, growth), refused-session guards, a model switch that loads only once the old model is closed, C API & Python `ctypes` binding (a required or named tool call with a JSON `response_format` refused in the reader's words, `tool_choice` `auto` with one taken), converter UTF-8/CLI checks. |
| `server_hardening` | What a hostile or broken client sends a live `flyx serve`, and what a browser brings: none of it ends the process, fills its memory, holds its workers or reads what it should not (`tests/apps/flyx-server/hardening.py` lists the checks). |
| `api_compat`, `streaming_tool_calls`, `queued_request_*`, `stream_cancel_log`, `client_conversations`, `codex_threads`, `session_affinity`, `server_documents`, `remembered_model`, `kv_method_flags`, `cli_utf8_paths` | Live `flyx serve` and CLI integration tests (OpenAI Chat/Responses, Anthropic Messages, a required or named tool call with a JSON answer refused on each, streamed too, and by `count_tokens`, and `tool_choice: auto` with one taken, streamed too, Anthropic's thinking: none unless asked, a budget kept, `enabled` refused with HTTP 400, streamed too, where the template has no thinking markers and `adaptive` and `disabled` taken, a `chat_template_kwargs` `enable_thinking` that is no boolean refused with HTTP 400 on `/v1/messages` and `count_tokens` as on chat completions, `count_tokens` refusing an assistant prefill with `output_config.format` as `/v1/messages` does and taking a `stream` or `max_tokens: 0` it does not check; cancellation, a stream stopped logged with its usage, session isolation, named sessions kept on their own slots, documents in all three APIs read as their text with the limits' refusals, remembered `serve.json`). |
| `document_reader` | `core/document/` on files the test makes: DEFLATE and ZIP within their limits (zip bombs refused before inflating), Word, PowerPoint and Excel text, PDFs (cross-reference tables and streams, object streams, Flate, ToUnicode and simple encodings, page ranges, rebuilt cross-references, encrypted files refused, scanned pages as images), text files, the parse cache, the APIs' document blocks, 1200 damaged files read or refused without a crash, and hostile files refused within their budgets, each in under 3 s (about 200 ms at most on a desktop) (an inline page tree kept while the file is scanned, a raw stream named 65536 times, text bombs from forms and shared strings, an object stream of 1.3 million objects, nested trailers, repeated object numbers, streams with no end, shared page-tree kids, a 200000-range CMap, 65000 ZIP members, a 1 MiB `pages`; object-stream entries aliasing or overlapping one huge string, strings left open in 200000 objects, XLSX rows padded to column 1024 and sheet names that escape past 16 MiB, 15 MiB of `</document` in a file and in an Anthropic content source, a 32 MiB comment form drawn 1000 times, tables nested 100000 deep, unclosed elements, 1.7 million empty shared strings, 8 MiB of `&`, a 12 MiB scan on 30 pages, 600 pages of distinct 12 MiB page images, a row of 2 million empty Word cells), with the most memory each held checked too (the test counts its own allocations; ten times the time under sanitizers and in debug builds). `document_test FILE [PAGES] [vision]` prints what the model reads of a file. |
| `gemm_tables` | `tools/codegen/gen_gemm_tables.py` validation, table inheritance (each launch flag, `pdl`, `skinny_l1` and `moe_bf16_k64`, a table's own or inherited; `skinny_l1` rule by rule, for listed shapes and the rules for shapes no table lists), and invalid-table rejection (`cuda_ops` additionally verifies compiled table reachability via `test_gemm_tables_compiled`, rows 1..64, MoE `moe_gate_up` rule reachability via `test_moe_gate_up_rules`, and a drafting pass's K partition by K alone in every table via `test_gemm_draft_tables`). |
| `golden_cpu_ref_llama*`, `golden_cuda_llama*`, `tokenizer_minicpm5`, `llama_models` (`llama_models_dv`: with DV's file too, `FLYX_TEST_DV`), `converter` | The tiny Llama (MiniCPM5-1B's layers: no q/k norms, 16 query heads on 2 KV heads of 128) against `transformers` in float64 (plain decoding, unfused, `rows_mma`, NVFP4, prompt passes of up to 64 rows, batched rounds, `--kv-method auto` reading every position exactly: strata has no kernels for its heads, an explicit strata is refused, and past the switch's place auto gives exact's tokens), MiniCPM5's pre-tokenizer, Llama descriptions and refusals, the converter's Llama path. |
| `golden_cuda_llama_dv*`, `golden_cpu_ref_llama_dv*`, `dv_models`, `dv_trees`, `dv_canvas`, `dv_convert*`, `reference_dv*`, `dv_counts` (`FLYX_TEST_DV`) | DV: plain decoding's tokens in every mode (15 and 31 drafts, beam and pool, 8/16/32 slots, causal, two rounds in flight, graphs on and off, rewind, restore, stop strings, sampled and with penalties, FP8 and host K/V, rounds mixed with lookup rounds, wide ones too (`wide=1`), and `wide=0`'s trees of 15, rounds of several sequences, a chat's checkpoint at a message boundary inside a prefill pass restored, adaptive stopping on and off, none planned for DV); DV's drafts against `flyx_ref/dv.py` in float64; the description and its refusals; the float64 tree and canvas pieces; the converter byte for byte; the Python reference against bifill-dv's functions; `check_dv.py`'s counts. |
| `golden_cuda_llama_lora*`, `golden_cuda_llama_dv31_lora*` and `dv_convert_lora` (`FLYX_TEST_DV`), `lora_convert`, `residual_decision` | The V-LoRA: the tiny Llama with a target LoRA against `transformers` with it merged (float64), on both backends, unfused and `rows_mma`, its NVFP4 linears, DV beside it; `.flyx` format 2 and the converter; each backend's bf16 prefill residual decision (`-v`), taken by the NVFP4 Llama with NVFP4 inputs and never with adapters (a device without FP4 tensor cores, or a build without their kernels, is held to its refusal of NVFP4 inputs instead: which one, from `nvidia-smi`'s compute capability and the build, not from the backend's own say). |
| `golden_*_qwen3_lora*`, `golden_*_qwen3_gguf_lora`, `golden_*_qwen35_lora*`, `golden_*_qwen35_gguf_lora`, `peft_dir`, `hub`, `model_source`, `lora_load`, `residual_decision`, `cuda_ops` (`test_lora_kernels`) | A PEFT adapter given with `--lora`: the tiny Qwen3 (rank 6, the padded path) and Qwen3.5 (attention, MLP and gated delta net linears) against `transformers` with it merged (float64), `.flyx` and GGUF, both backends, unfused and with `lora_glu=0`; the adapter folder's reader and what it refuses by name (DoRA, aLoRA, base-changing initializations, a head's or vision tower's adapter, an over-long tensor name, a linear's lora_A or lora_B alone or twice: the listing of a repository's adapters and the load alike; a config or safetensors header of more than 16 MiB, before it is read); a repository's adapter folders and their names (`hub`); an adapter's config listed past 16 MiB refused before either file is fetched (`model_source`); the server's way in (listed, loaded, remembered, refused with its reason; a cached repository's adapters listed as the load then finds them; the Hub endpoints offline); the bf16 residual's decision beside adapters on GDN layers alone, and a GDN-only adapter beside `tiny_w4a4.flyx` run through 40-token prefill passes with NVFP4 inputs, its tokens held to the float64 backend's, teacher forced; each adapter kernel against float64 and its rows' bits alone. |
| `golden_cuda_quant_q4_k`, `golden_cuda_quant_q8_0`, `golden_cuda_gpt_oss_hd64`, `tree_bench_context` | Tree rounds of up to 64 rows on quantized Qwen3 GGUFs and on the tiny gpt-oss of heads of 64 held to their own decoding (the latter's rows each at its depth's position, its prompts' long passes not held to it: they round apart from its rounds); `tree_bench` timing every width from the same context. |
| `round_plans`, `plans_test`, `calibrate_test`, `round_costs_plausible`, `scheduler_cuda_dv` and `dv_choice_replay` (`FLYX_TEST_DV`) | DV's rounds chosen per round: the plans (widths, warm-up, refusals), costs at the context and their re-timing (a round said timed had none of its reads fail, against a backend failing each read in turn), a DV file's rounds in requests that run at once, and the chooser's replay on the traces in `bench/replay/dv_traces/`. |
| `bench_prompts`, `same_runs` | `flyx bench --prompts` (a prompt set, its JSON record) and `bench/ab/same_runs.py` (two runs' answers and rounds compared). |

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

# Model page: load settings and what a reload posts, the command line through this system's shells,
# the library (Hugging Face, this machine's folders), a server with nothing loaded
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
