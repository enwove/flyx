# GGUF round tuning on RTX 30, 40 and 50 series GPUs

## Initial pair

The RTX 3060 Ti gets [seven one-row rules](../../backends/cuda/variants/sm86/tables/rtx3060ti.toml).
Every other round uses the RTX 3080 rules in their original order. The RTX 4080 retains the sm_89
fallback. Its candidate lost two of six pairs on combined time.

| GPU | Driver | Power limit | Decode | Prefill | Plan | Combined | Combined wins |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| RTX 3060 Ti 8 GB | 580.82.09 | 175 W | +1.458% | -0.753% | -1.979% | +1.084% | 6/6 |
| RTX 4080 16 GB | 580.178.04 | 300 W | +0.264% | +0.111% | -1.055% | +0.281% | 4/6 |

Each figure is the median of six paired speedups, `100 * (A_ms / B_ms - 1)`. Combined time sums
plan, prefill and decode for the same eight prompts before taking each ratio. It excludes loading,
process startup and the first warm-up question. All nine prompts matched the reference for input
IDs, generated IDs and full round trace in all 24 runs. These measurements cover plain decoding
on this checkpoint. They do not predict other models, speculative verification or concurrent sessions.

## Nine more GPUs

These runs used the same Qwen3.5-4B Q4_K_M checkpoint, prompts and timing method as the initial
pair. Each GPU ran two independent `blocks_round` sweeps. Only single-row rules with the same
winner and savings of at least 1 microsecond and 0.5% in **both** sweeps entered build B.
A rule matches a weight type and an exact output width N. It covers all K at that width.
No prefill rules changed. The shipped 5060 table also preserves the two sm_120 Flash GQA
choices at 32,832 keys. These are matched by SKU and fall outside this 4,096-token experiment.
The generator test checks that both match the prior architecture table.

| GPU | Driver | Power limit | Rules tested | Decode (wins) | Prefill | Plan | Combined (wins) | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| [RTX 3070](../../backends/cuda/variants/sm86/tables/rtx3070.toml) | 620.73.04 | 220 W | 6 | +1.282% (6/6) | -0.256% | -1.039% | +1.077% (6/6) | Ship |
| [RTX 3070 Ti](../../backends/cuda/variants/sm86/tables/rtx3070ti.toml) | 620.73.04 | 310 W | 6 | +1.535% (6/6) | +0.015% | +0.288% | +1.339% (6/6) | Ship |
| [RTX 3080 Ti](../../backends/cuda/variants/sm86/tables/rtx3080ti.toml) | 580.178.04 | 350 W | 6 | +1.415% (6/6) | +0.023% | -0.791% | +1.203% (6/6) | Ship |
| RTX 4060 | 610.57.04 | 115 W | 4 | +0.173% (6/6) | +0.541% | +19.835% | +0.283% (5/6) | Keep baseline |
| RTX 4070 | 620.73.04 | 200 W | 6 | +0.218% (6/6) | +0.266% | -1.678% | +0.202% (4/6) | Keep baseline |
| [RTX 5060](../../backends/cuda/variants/sm120/tables/rtx5060.toml) | 580.126.09 | 145 W | 6 | +0.665% (6/6) | +1.792% | +1.414% | +0.661% (6/6) | Ship |
| [RTX 5060 Ti](../../backends/cuda/variants/sm120/tables/rtx5060ti.toml) | 595.91.07 | 180 W | 6 | +0.993% (6/6) | -0.269% | -6.176% | +0.831% (6/6) | Ship |
| RTX 5070 Ti | 610.88 | 300 W | 5 | +0.416% (4/6) | +0.521% | -9.060% | +0.305% (4/6) | Keep baseline |
| [RTX 5080](../../backends/cuda/variants/sm120/tables/rtx5080.toml) | 620.73.04 | 360 W | 5 | +2.122% (6/6) | +0.086% | +0.558% | +1.965% (6/6) | Ship |

All 108 timed runs reproduced their own GPU's reference input IDs, generated IDs and complete
round traces on all nine prompts. The [paired timings](gguf_round_pairs.csv) give milliseconds
summed over the eight prompts after warm-up. We kept a candidate only when it won all six pairs
on both decode and combined time and its median decode speedup reached 0.5%. These are repeated
runs on one machine per GPU, so small changes may vary with clocks and power limits.
Planning is a small part of these runs. Its percentage on the 4060 reflects variation in host
time and should not be attributed to a change in the planner.

## Reproduction

Use Linux with CUDA 13.0.88 and [Qwen3.5-4B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523)
as `/root/model.gguf` (SHA-256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`).
The initial pair used `7672238f7` with the W4A4 stub signature fix from `c1cdad37a`.
For the nine additional GPUs use `0013413ce` as build A. Use the benchmark script from this
change (Python 3.11 or newer). Start in a fresh checkout at `/root/fx` with the candidate outside
the source tree. Use the host driver libraries first on the 3060 Ti and the eight additional Linux GPUs.
The 5070 Ti ran on Windows with CUDA 13.0.88, MSVC, the same tuning and CLI arguments, and
`OMP_NUM_THREADS=2` and `OPENBLAS_NUM_THREADS=1`. Substitute local paths and use `.exe` binaries.
Skip the Linux library path setting on Windows.

```sh
cd /root/fx
export LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64:${LD_LIBRARY_PATH:-}
arch=86  # 89 on RTX 40 series, 120 on RTX 50 series
cmake -G Ninja -S . -B b -DCMAKE_BUILD_TYPE=Release -DFLYX_CUDA_ARCHS=$arch-real \
  -DFLYX_TUNE_CANDIDATES=ON -DFLYX_CUDA_LINEINFO=OFF
cmake --build b -j 12 --target cuda_bench flyx-cli flyx-cuda flyx-cpu_ref
cp -a b/bin /root/base
python3 bench/ab/gguf_tables.py --prompts /root/prompts.jsonl
cd /root
base/cuda_bench tune blocks_round /root/model.gguf >round.toml
run_bench() {
  FLYX_STRATA_PROFILE_DIR=off "$1"/flyx bench /root/model.gguf --prompts /root/prompts.jsonl \
    --ctx 4096 --kv-method exact --backend cuda --no-spec --no-lookup --ignore-eos -n 128 --json "$2".json
}
run_bench /root/base ref
base/cuda_bench tune blocks_round /root/model.gguf >repeat.toml
python3 fx/bench/ab/gguf_tables.py --select-rounds round.toml repeat.toml
# Only for the initial pair
base/cuda_bench tune blocks_q8 /root/model.gguf >prefill.toml
```

For one-row rules, keep widths where both round reports chose the same winner and saved
at least 1 microsecond and 0.5% each. The 3060 Ti prefill proposal failed the generator's
group coverage check, so the measured build uses only the round overrides. For the 4080
experiment use the candidate below. For the other GPUs, copy the linked table for build B
or insert the replay rules below at the start of `blocks_round`. For a new SKU, follow the
3060 Ti file layout with the exact device name and a trailing `{ inherit = true }`. The parents
are `rtx3080` for sm_86, `rtx4080super` for sm_89 and `rtx5090` for sm_120. On the 5060 Ti,
5070 Ti and 5080 the starting point is the existing SKU file. Put the result in `/root/candidate.toml`.

```sh
sku=rtx3060ti  # replace with the lowercase device name without spaces
cp candidate.toml "fx/backends/cuda/variants/sm$arch/tables/$sku.toml"
cmake --build fx/b -j 10 --target flyx-cuda
for i in 0 1 2 3 4 5; do
  if [ $((i % 2)) = 0 ]; then
    run_bench /root/base A$i
    run_bench /root/fx/b/bin B$i
  else
    run_bench /root/fx/b/bin B$i
    run_bench /root/base A$i
  fi
done
python3 fx/bench/ab/gguf_tables.py --compare .
```

<details>
<summary>RTX 4080 experimental table for replay only</summary>

```toml
# Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
sku = "rtx4080"
devices = ["NVIDIA GeForce RTX 4080"]
inherit = "rtx4080super"

[rules]
blocks_round = [
  { types = ["Q8_0"], rows = [1, 1], n_min = 31, n_max = 32, kernel = 2, columns = 1, ahead = 0 },
  { types = ["Q4_K"], rows = [1, 1], n_min = 2559, n_max = 2560, columns = 2, ahead = 0 },
  { types = ["Q4_K"], rows = [1, 1], n_min = 4095, n_max = 4096, columns = 2, ahead = 0 },
  { types = ["Q4_K"], rows = [1, 1], n_min = 9215, n_max = 9216, columns = 1, ahead = 2 },
  { types = ["Q5_K"], rows = [1, 1], n_min = 2559, n_max = 2560, columns = 1, ahead = 2 },
  { types = ["Q5_K"], rows = [1, 1], n_min = 8191, n_max = 8192, kernel = 2, columns = 1, ahead = 0 },
  { inherit = true },
]
blocks_q8_of = "rtx4080super"
blocks_q8 = [
  { types = ["Q4_K"], rows = [17, 128], bn = 64, qk = 128, bm = 64 },
  { types = ["Q4_K"], rows = [129, 2147483647], n_max = 5120, bn = 64, qk = 128, bm = 64 },
  { types = ["Q4_K"], bn = 64, qk = 64, bm = 128 },
  { types = ["Q5_K"], rows = [17, 128], bn = 64, qk = 128, bm = 64 },
  { types = ["Q5_K"], rows = [129, 2147483647], n_max = 5120, bn = 64, qk = 128, bm = 64 },
  { types = ["Q5_K"], bn = 64, qk = 64, bm = 128 },
  { types = ["Q6_K"], rows = [17, 128], n_max = 2048, bn = 64, qk = 128, bm = 64 },
  { types = ["Q6_K"], rows = [17, 128], n_max = 5120, bn = 128, qk = 256, bm = 64 },
  { types = ["Q6_K"], rows = [17, 128], bn = 64, qk = 128, bm = 64 },
  { types = ["Q6_K"], rows = [129, 2147483647], n_max = 64, bn = 64, qk = 128, bm = 64 },
  { types = ["Q6_K"], rows = [129, 2147483647], n_max = 2048, bn = 128, qk = 256, bm = 64 },
  { types = ["Q6_K"], bn = 64, qk = 64, bm = 128 },
  { types = ["Q8_0"], rows = [17, 128], bn = 64, qk = 128, bm = 64 },
  { types = ["Q8_0"], rows = [129, 2147483647], n_max = 5120, bn = 64, qk = 128, bm = 64 },
  { types = ["Q8_0"], bn = 64, qk = 64, bm = 128 },
]
```

</details>

### RTX 4060 candidate for replay only

```toml
  { types = ["Q4_K"], rows = [1, 1], n_min = 1023, n_max = 1024, columns = 2, ahead = 0 },
  { types = ["Q4_K"], rows = [1, 1], n_min = 2559, n_max = 2560, columns = 2, ahead = 0 },
  { types = ["Q5_K"], rows = [1, 1], n_min = 2559, n_max = 2560, kernel = 2, columns = 1, ahead = 0 },
  { types = ["Q6_K"], rows = [1, 1], n_min = 1023, n_max = 1024, tensor_cores = "warps" },
```

### RTX 4070 candidate for replay only

```toml
  { types = ["Q4_K"], rows = [1, 1], n_min = 1023, n_max = 1024, columns = 2, ahead = 0 },
  { types = ["Q4_K"], rows = [1, 1], n_min = 2559, n_max = 2560, columns = 2, ahead = 0 },
  { types = ["Q4_K"], rows = [1, 1], n_min = 4095, n_max = 4096, columns = 2, ahead = 0 },
  { types = ["Q4_K"], rows = [1, 1], n_min = 8191, n_max = 8192, columns = 2, ahead = 0 },
  { types = ["Q4_K"], rows = [1, 1], n_min = 9215, n_max = 9216, columns = 2, ahead = 0 },
  { types = ["Q5_K"], rows = [1, 1], n_min = 2559, n_max = 2560, kernel = 2, columns = 1, ahead = 0 },
```

### RTX 5070 Ti candidate for replay only

```toml
  { types = ["Q4_K"], rows = [1, 1], n_min = 9215, n_max = 9216, kernel = 2, columns = 2, ahead = 0 },
  { types = ["Q5_K"], rows = [1, 1], n_min = 8191, n_max = 8192, kernel = 2, columns = 2, ahead = 0 },
  { types = ["Q6_K"], rows = [1, 1], n_min = 1023, n_max = 1024, kernel = 2, columns = 4, ahead = 0 },
  { types = ["Q6_K"], rows = [1, 1], n_min = 2559, n_max = 2560, columns = 2, ahead = 0 },
  { types = ["Q6_K"], rows = [1, 1], n_min = 248319, n_max = 248320, kernel = 2, columns = 4, ahead = 0 },
```
