# One-row round rules for GGUF weights

`blocks_round` picks the kernel configuration of a decode round's GEMMs over GGML block weights. This is how a GPU's
one-row rules of it (plain decoding's) are chosen: two tuner sweeps have to agree on a rule, and the table that gets
the rules has to beat the one the GPU runs without them. [`gguf_tables.py`](gguf_tables.py) writes the prompts,
selects the rules and checks the runs.

A rule matches a weight type and an exact output width N, and covers every K at that width. The tables of the
[RTX 3060 Ti](../../backends/cuda/variants/sm86/tables/rtx3060ti.toml),
[3070](../../backends/cuda/variants/sm86/tables/rtx3070.toml),
[3070 Ti](../../backends/cuda/variants/sm86/tables/rtx3070ti.toml),
[3080 Ti](../../backends/cuda/variants/sm86/tables/rtx3080ti.toml),
[5060 Ti](../../backends/cuda/variants/sm120/tables/rtx5060ti.toml) and
[5080](../../backends/cuda/variants/sm120/tables/rtx5080.toml) have such rules and name the driver and power limit they
were measured at. The runs are plain decoding of one checkpoint: they say nothing about speculative rounds or
sessions that share a round.

## 1. Build

`MODEL` is [Qwen3.5-4B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523)
(SHA-256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`). The tuner needs every candidate
configuration compiled in, and `gguf_tables.py` Python 3.11 or newer. From the repository root:

```sh
arch=86  # 89 on RTX 40 series, 120 on RTX 50 series
cmake -G Ninja -S . -B b -DCMAKE_BUILD_TYPE=Release -DFLYX_CUDA_ARCHS=$arch-real \
  -DFLYX_TUNE_CANDIDATES=ON -DFLYX_CUDA_LINEINFO=OFF
cmake --build b --target cuda_bench flyx-cli flyx-cuda flyx-cpu_ref
cp -a b/bin base  # build A: the table the GPU runs now
```

## 2. Select the rules

```sh
base/cuda_bench tune blocks_round "$MODEL" > round.toml
base/cuda_bench tune blocks_round "$MODEL" > repeat.toml
python3 bench/ab/gguf_tables.py --select-rounds round.toml repeat.toml
```

It prints the rules whose configuration won both sweeps and saved at least 1 microsecond and 0.5% in each. Put them at
the start of `blocks_round` in `backends/cuda/variants/sm$arch/tables/SKU.toml`. A GPU without a table gets one laid
out as the RTX 3060 Ti's: the exact device name, `inherit` (`rtx3080` for sm_86, `rtx4080super` for sm_89, `rtx5090`
for sm_120) and a trailing `{ inherit = true }`.

## 3. Compare the tables

```sh
cmake --build b --target flyx-cuda  # build B: with the rules
python3 bench/ab/gguf_tables.py --prompts prompts.jsonl
mkdir -p runs
run_bench() {
  FLYX_STRATA_PROFILE_DIR=off "$1"/flyx bench "$MODEL" --prompts prompts.jsonl \
    --ctx 4096 --kv-method exact --backend cuda --no-spec --no-lookup --ignore-eos -n 128 --json "runs/$2.json"
}
run_bench base ref
for i in 0 1 2 3 4 5; do
  if [ $((i % 2)) = 0 ]; then
    run_bench base A$i
    run_bench b/bin B$i
  else
    run_bench b/bin B$i
    run_bench base A$i
  fi
done
python3 bench/ab/gguf_tables.py --compare runs
```

Every run has to give the reference's tokens and rounds on all nine prompts; the first prompt warms the process up and
is not timed. The rules ship when build B wins all six pairs on decode time and on plan, prefill and decode together,
and its median decode speedup is at least 0.5%.
