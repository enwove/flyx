# GGUF round tuning on RTX 3060 Ti and RTX 4080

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

## Reproduction

Use Linux with CUDA 13.0.88 and [Qwen3.5-4B-Q4_K_M.gguf](https://huggingface.co/unsloth/Qwen3.5-4B-GGUF/tree/e87f176479d0855a907a41277aca2f8ee7a09523)
as `/root/model.gguf` (SHA-256 `00fe7986ff5f6b463e62455821146049db6f9313603938a70800d1fb69ef11a4`).
The measured source was `7672238f7` with the W4A4 stub signature fix from `c1cdad37a`.
Use the generator and benchmark script from this change. Save the candidate table outside
the source tree for build A. Run in a fresh checkout at `/root/fx`. On the 3060 Ti the host
driver libraries came first in `LD_LIBRARY_PATH=/usr/lib/x86_64-linux-gnu:/usr/local/cuda/lib64`.

```sh
cd /root/fx
arch=86  # 89 on the RTX 4080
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
base/cuda_bench tune blocks_q8 /root/model.gguf >prefill.toml
```

For one-row rules, keep widths where both round reports chose the same winner and saved
at least 1 microsecond and 0.5% each. The 3060 Ti prefill proposal failed the generator's
group coverage check, so the measured build uses only the round overrides. For the 4080
experiment use the candidate below. Put the selected file in `/root/candidate.toml`.

```sh
sku=rtx3060ti  # rtx4080 on the RTX 4080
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
