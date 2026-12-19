// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// cuda_bench loopstack [ROWS]: Inkling-2-Mini's loop gate controllers in a prompt pass of ROWS rows (4096; H 2304,
// rank 64; an attention block's q, k and v, which read one input): a controller's own launches in turn
// (loop_ctrl_prep_bf16, the down GEMM on its rows, loop_ctrl_up_apply) against the block's controllers together
// (option loop_ctrl_stack: loop_ctrl_prep_planes, loop_ctrl_down, then each controller's loop_ctrl_up_apply), us a
// block's three controllers after each step.  The inputs and the weights come from sets that together exceed L2: a
// pass reads them cold.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <vector>

#include "bench/microbench/bench.cuh"

namespace flyx::bench {

void bench_loopstack(int argc, char** argv) {
  header();
  const int R = argc > 2 ? std::atoi(argv[2]) : 4096, H = 2304, rank = 64, n = 3;
  if (R <= 16 || R > 16384) {
    std::printf("usage: cuda_bench loopstack [ROWS 17..16384]\n");
    return;
  }
  const size_t RH = size_t(R) * H, RK = size_t(R) * rank;
  const int sets = int(std::max<size_t>(2, (640ull << 20) / (4 * RH * sizeof(float)) + 1));
  auto fdev = [](size_t count, uint32_t seed, float lo, float span) {
    float* p;
    CK(cudaMalloc(&p, count * sizeof(float)));
    k_fill_f<<<1024, 256>>>(p, count, seed, lo, span);
    return p;
  };
  auto bdev = [](size_t count, uint32_t seed) {
    bf16* p;
    CK(cudaMalloc(&p, count * sizeof(bf16)));
    k_fill_bf16<<<1024, 256>>>(p, count, seed, -0.05f, 0.1f);
    return p;
  };
  std::vector<float*> cur(sets), msg(sets);
  for (int i = 0; i < sets; ++i) {
    cur[i] = fdev(RH, 11u + i, -2.f, 4.f);
    msg[i] = fdev(3 * RH, 31u + i, -2.f, 4.f);
  }
  // the controllers' weights from sets that exceed L2 too: every visit of a pass reads its own, cold
  constexpr int kWeightSets = 64;
  std::vector<bf16*> wd(kWeightSets * n), wgf(kWeightSets * n);
  float *gate[3], *out[3];
  for (int j = 0; j < kWeightSets * n; ++j) {
    wd[j] = bdev(size_t(rank) * 2 * H, 51u + j);
    wgf[j] = bdev(size_t(2 * H) * rank, 1061u + j);
  }
  for (int c = 0; c < n; ++c) {
    gate[c] = fdev(RK, 71u + c, -1.f, 2.f);
    out[c] = fdev(RH, 81u + c, 0.f, 1.f);
  }
  bf16* cat = bdev(2 * RH, 91u);  // a controller's concat (the scratch's bf16 rows)
  bf16* planes = bdev(4 * RH, 93u);
  Scratch sc = g_bench_scratch;
  sc.abuf = cat;
  sc.abuf_cap = 2 * RH;
  const Launch L{0, &sc, &g_bench_opts};
  int at = 0;
  auto own = [&](int steps) {  // a launch a controller a step
    const int i = at % sets, j = n * (at % kWeightSets);
    ++at;
    for (int c = 0; c < n; ++c) {
      loop_ctrl_prep_bf16(cur[i], msg[i] + c * RH, R, H, cat, 0);
      if (steps > 1) gemm_presplit(wd[j + c], rank, 2 * H, gate[c], rank, R, false, L);
      if (steps > 2) loop_ctrl_up_apply(gate[c], wgf[j + c], rank, cur[i], msg[i] + c * RH, R, H, out[c], 0);
    }
  };
  auto stacked = [&](int steps) {
    const int i = at % sets, j = n * (at % kWeightSets);
    ++at;
    LoopPlanes p;
    LoopDown d;
    p.src[0] = cur[i];
    p.dst[0] = planes;
    for (int c = 0; c < n; ++c) {
      p.src[1 + c] = msg[i] + c * RH;
      p.dst[1 + c] = planes + (1 + c) * RH;
      d.cur[c] = planes;
      d.msg[c] = p.dst[1 + c];
      d.w[c] = wd[j + c];
      d.gate[c] = gate[c];
    }
    loop_ctrl_prep_planes(p, 1 + n, R, H, 0);
    if (steps > 1) loop_ctrl_down(d, n, rank, R, H, 0);
    if (steps > 2)
      for (int c = 0; c < n; ++c)
        loop_ctrl_up_apply(gate[c], wgf[j + c], rank, cur[i], msg[i] + c * RH, R, H, out[c], 0);
  };
  const int reps = 40;
  std::printf("loop control of a prompt pass, %d rows, H %d, rank %d, three controllers of one input; us\n", R, H,
              rank);
  double t[3];
  for (int s = 1; s <= 3; ++s) t[s - 1] = 1e3 * time_ms([&] { own(s); }, reps);
  std::printf("  a controller a launch: prep %.1f | + down GEMM %.1f (%.1f) | + up, apply %.1f (%.1f)\n", t[0], t[1],
              t[1] - t[0], t[2], t[2] - t[1]);
  for (int s = 1; s <= 3; ++s) t[s - 1] = 1e3 * time_ms([&] { stacked(s); }, reps);
  std::printf("  the controllers together: prep %.1f | + down %.1f (%.1f) | + up, apply %.1f (%.1f)\n", t[0], t[1],
              t[1] - t[0], t[2], t[2] - t[1]);
  for (float* p : cur) cudaFree(p);
  for (float* p : msg) cudaFree(p);
  for (bf16* p : wd) cudaFree(p);
  for (bf16* p : wgf) cudaFree(p);
  for (int c = 0; c < n; ++c) {
    cudaFree(gate[c]);
    cudaFree(out[c]);
  }
  cudaFree(cat);
  cudaFree(planes);
}

}  // namespace flyx::bench
