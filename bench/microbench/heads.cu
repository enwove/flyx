// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The drafts' heads and the choice of a round's tokens.
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

// The drafts' two-stage head on Qwen3.5's head shape: the 1-bit rough GEMM and the whole draft_pick, against the NVFP4
// head GEMM they replace; us.
void bench_pick() {
  header();
  const int N = 248320, K = 2560;
  Buffers mem;
  bf16* w = mem.bf16s(size_t(N) * K, 101u, -0.05f, 0.1f);
  SignHead h;
  h.bits = mem.alloc<uint32_t>(sign_head_bytes(N, K) / sizeof(uint32_t));
  h.scales = mem.alloc<bf16>(sign_head_bytes(N, K) / sizeof(bf16));
  make_sign_head(w, N, K, &h, 0);
  uint8_t* q = mem.alloc<uint8_t>(size_t(N) * K / 2);
  uint8_t* s = mem.alloc<uint8_t>(size_t(N) * K / 16);
  float* rs = mem.alloc<float>(size_t(N));
  quantize_nvfp4(w, N, K, q, s, rs, 0);
  float* x = mem.floats(size_t(16) * K, 7u, -1.f, 2.f);
  float* rough = mem.alloc<float>(size_t(16) * N);
  int* idx = mem.alloc<int>(16 * 16);
  float* val = mem.alloc<float>(16 * 16);
  std::printf("draft head %d x %d, us: NVFP4 head GEMM | 1-bit rough GEMM | draft_pick (rough + pick)\n", N, K);
  for (int rows : {1, 4, 7, 15}) {
    const double a = time_ms([&] { gemm_fp4(x, K, q, s, rs, N, K, rough, N, rows, false, BL(0)); }, 20);
    const double b = time_ms([&] { gemm_sign_rough(x, K, h, N, K, rough, N, rows, BL(0)); }, 20);
    const double c = time_ms([&] { draft_pick(x, K, h, w, N, K, rows, rows == 1 ? 1 : 16, idx, val, rough, BL(0)); }, 20);
    std::printf("  rows %2d: %7.1f | %7.1f | %7.1f\n", rows, a * 1e3, b * 1e3, c * 1e3);
  }
  {  // the 27B's hidden size (its head packed: the rough GEMM alone, on a 1-bit copy of random signs)
    const int K2 = 5120;
    SignHead h2;
    h2.bits = reinterpret_cast<uint32_t*>(mem.floats(sign_head_bytes(N, K2) / 4, 11u, -1.f, 2.f));
    h2.scales = mem.bf16s(sign_head_bytes(N, K2) / 2, 13u, 0.f, 0.01f);
    float* x2 = mem.floats(size_t(16) * K2, 7u, -1.f, 2.f);
    std::printf("1-bit rough GEMM %d x %d, us:", N, K2);
    for (int rows : {1, 3, 7, 15})
      std::printf(" %d rows %.1f%s", rows,
                  1e3 * time_ms([&] { gemm_sign_rough(x2, K2, h2, N, K2, rough, N, rows, BL(0)); }, 20),
                  rows == 15 ? "\n" : ",");
  }
}

// The drafts' exact candidate scores on a packed head (dots_blocks, draft_pick_blocks' second stage): the 27B's
// Q4_K head (248320 x 5120), 512 candidates a row at random, rows 1 and 7 (an MTP draft; a DFlash2 block's); us.
void bench_dots() {
  header();
  const int N = 248320, K = 5120, cap = kDraftCandCap;
  Buffers mem;
  const std::vector<BlockMat> w = block_copies(mem, FLYX_DT_GGML_Q4_K, N, K);
  const size_t ld = 3 * cap;
  std::vector<int> buf(16 * ld, 0);
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < cap; ++c) buf[r * ld + c] = int((uint32_t(r * 7919 + c) * 2654435761u) % uint32_t(N));
    buf[r * ld + 2 * cap] = cap;
  }
  int* dbuf = mem.copy(buf);
  float* x = mem.floats(size_t(16) * K, 7u, -1.f, 2.f);
  std::printf("dots_blocks, the 27B's Q4_K head, %d candidates a row, us:", cap);
  for (int rows : {1, 7}) {
    const double ms = time_ms([&] { dots_blocks(w[0], K, dbuf, dbuf + 2 * cap, reinterpret_cast<float*>(dbuf + cap),
                                                ld, cap, x, K, rows, 0); }, 20);
    std::printf(" %d rows %.1f%s", rows, ms * 1e3, rows == 7 ? "\n" : ",");
  }
}

// A round's tokens chosen on the GPU (choose_rows), greedy and sampled, us a graph replay by row count:
//   cuda_bench sample [V]   (a vocabulary of 248320 by default)
void bench_sample(int argc, char** argv) {
  header();
  const int V = argc > 2 ? std::max(64, std::atoi(argv[2])) : 248320;
  const int max_rows = 16;
  const int chunks = (V + 4095) / 4096;
  std::vector<float> h_logits(size_t(max_rows) * V);
  for (int r = 0; r < max_rows; ++r) {
    float* row = h_logits.data() + size_t(r) * V;
    for (int v = 0; v < V; ++v) {
      // Realistic LLM logit distribution: bulk in [-8, 8], top ~64 logits up to ~18 so nc ~= V at T=1.
      const uint32_t h1 = uint32_t((uint64_t(r) * 1000003ULL + uint64_t(v) * 2654435761ULL) ^ 0x9E3779B9u);
      const uint32_t h2 = (h1 ^ (h1 >> 15)) * 2246822519u;
      const float u = float(h2 >> 8) * (1.f / 16777216.f);  // [0, 1)
      row[v] = -8.f + 16.f * u;
    }
    for (int j = 0; j < 64 && j < V; ++j) {
      const int idx = int((uint64_t(r) * 131 + uint64_t(j) * 3877 + 17) % uint64_t(V));
      row[idx] = 18.f - 0.12f * float(j);
    }
  }
  Buffers mem;
  float* d_logits = mem.copy(h_logits);
  float* d_cz = mem.alloc<float>(size_t(max_rows) * V);
  int* d_ci = mem.alloc<int>(size_t(max_rows) * V);
  float* d_sv = mem.alloc<float>(size_t(max_rows) * chunks);
  int* d_si = mem.alloc<int>(size_t(max_rows) * chunks);
  int* d_out = mem.alloc<int>(max_rows);
  DevParams* d_P = mem.alloc<DevParams>(1);
  DevGen* d_G = mem.alloc<DevGen>(1);
  DevParams hp{};
  hp.position = 1024;
  CK(cudaMemcpy(d_P, &hp, sizeof(hp), cudaMemcpyHostToDevice));

  struct Cfg {
    const char* name;
    float T, top_p;
    int top_k;
  } cfgs[] = {
      {"greedy (T=0)", 0.f, 1.f, 0},
      {"chat (T=1 k=20 p=.95)", 1.f, 0.95f, 20},
      {"top_p (T=1 k=0 p=.95)", 1.f, 0.95f, 0},
      {"temp (T=1 k=0 p=1)", 1.f, 1.f, 0},
      {"top_k (T=.7 k=40 p=1)", 0.7f, 1.f, 40},
  };
  const int row_counts[] = {1, 4, 8, 16};
  std::printf("choose_rows V=%d (us / call, CUDA graph replay)\n", V);
  std::printf("  %-24s", "config");
  for (int nr : row_counts) std::printf(" %9s", (std::to_string(nr) + " rows").c_str());
  std::printf("\n");

  cudaStream_t st = nullptr;
  CK(cudaStreamCreate(&st));
  for (const Cfg& c : cfgs) {
    DevGen hg{};
    hg.temperature = c.T;
    hg.top_p = c.top_p;
    hg.top_k = c.top_k;
    hg.seed = 42;
    CK(cudaMemcpy(d_G, &hg, sizeof(hg), cudaMemcpyHostToDevice));
    std::printf("  %-24s", c.name);
    for (int nr : row_counts) {
      const double us = graph_us(st, [&] {
        choose_rows(d_logits, V, V, nr, d_P, 1, d_G, nullptr, d_cz, d_ci, d_sv, d_si, d_out, st);
      }, 50);
      std::printf(" %7.1f us", us);
    }
    std::printf("\n");
  }
  CK(cudaStreamDestroy(st));
}

}  // namespace

std::vector<Benchmark> head_benchmarks() {
  return {
      {"pick", "", "the drafts' two-stage head against the NVFP4 head", kScratch,
       [](int, char**) { return bench_pick(), 0; }},
      {"dots", "", "the drafts' exact candidate scores on a packed head", kScratch,
       [](int, char**) { return bench_dots(), 0; }},
      {"sample", "[V]", "choose_rows, greedy and sampled, by row count", kOwnMemory,
       [](int c, char** v) { return bench_sample(c, v), 0; }},
  };
}

}  // namespace flyx::bench
