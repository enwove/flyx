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
  bf16* w;
  CK(cudaMalloc(&w, size_t(N) * K * 2));
  k_fill_bf16<<<1024, 256>>>(w, size_t(N) * K, 101u, -0.05f, 0.1f);
  SignHead h;
  CK(cudaMalloc(&h.bits, sign_head_bytes(N, K)));
  CK(cudaMalloc(&h.scales, sign_head_bytes(N, K)));
  make_sign_head(w, N, K, &h, 0);
  uint8_t *q, *s;
  float* rs;
  CK(cudaMalloc(&q, size_t(N) * K / 2));
  CK(cudaMalloc(&s, size_t(N) * K / 16));
  CK(cudaMalloc(&rs, size_t(N) * 4));
  quantize_nvfp4(w, N, K, q, s, rs, 0);
  float *x, *rough;
  CK(cudaMalloc(&x, size_t(16) * K * 4));
  k_fill_f<<<64, 256>>>(x, size_t(16) * K, 7u, -1.f, 2.f);
  CK(cudaMalloc(&rough, size_t(16) * N * 4));
  int* idx;
  float* val;
  CK(cudaMalloc(&idx, 16 * 16 * 4));
  CK(cudaMalloc(&val, 16 * 16 * 4));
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
    CK(cudaMalloc(&h2.bits, sign_head_bytes(N, K2)));
    CK(cudaMalloc(&h2.scales, sign_head_bytes(N, K2)));
    k_fill_f<<<1024, 256>>>(reinterpret_cast<float*>(h2.bits), sign_head_bytes(N, K2) / 4, 11u, -1.f, 2.f);
    k_fill_bf16<<<1024, 256>>>(h2.scales, sign_head_bytes(N, K2) / 2, 13u, 0.f, 0.01f);
    float* x2;
    CK(cudaMalloc(&x2, size_t(16) * K2 * 4));
    k_fill_f<<<64, 256>>>(x2, size_t(16) * K2, 7u, -1.f, 2.f);
    std::printf("1-bit rough GEMM %d x %d, us:", N, K2);
    for (int rows : {1, 3, 7, 15})
      std::printf(" %d rows %.1f%s", rows,
                  1e3 * time_ms([&] { gemm_sign_rough(x2, K2, h2, N, K2, rough, N, rows, BL(0)); }, 20),
                  rows == 15 ? "\n" : ",");
    for (void* p : {(void*)h2.bits, (void*)h2.scales, (void*)x2}) cudaFree(p);
  }
  for (void* p : {(void*)w, (void*)h.bits, (void*)h.scales, (void*)q, (void*)s, (void*)rs, (void*)x, (void*)rough,
                  (void*)idx, (void*)val})
    cudaFree(p);
}

// The drafts' exact candidate scores on a packed head (dots_blocks, draft_pick_blocks' second stage): the 27B's
// Q4_K head (248320 x 5120), 512 candidates a row at random, rows 1 and 7 (an MTP draft; a DFlash2 block's); us.
void bench_dots() {
  header();
  const int N = 248320, K = 5120, cap = kDraftCandCap;
  std::vector<BlockMat> w = block_copies(FLYX_DT_GGML_Q4_K, N, K);
  const size_t ld = 3 * cap;
  std::vector<int> buf(16 * ld, 0);
  for (int r = 0; r < 16; ++r) {
    for (int c = 0; c < cap; ++c) buf[r * ld + c] = int((uint32_t(r * 7919 + c) * 2654435761u) % uint32_t(N));
    buf[r * ld + 2 * cap] = cap;
  }
  int* dbuf;
  CK(cudaMalloc(&dbuf, buf.size() * 4));
  CK(cudaMemcpy(dbuf, buf.data(), buf.size() * 4, cudaMemcpyHostToDevice));
  float* x;
  CK(cudaMalloc(&x, size_t(16) * K * 4));
  k_fill_f<<<64, 256>>>(x, size_t(16) * K, 7u, -1.f, 2.f);
  std::printf("dots_blocks, the 27B's Q4_K head, %d candidates a row, us:", cap);
  for (int rows : {1, 7}) {
    const double ms = time_ms([&] { dots_blocks(w[0], K, dbuf, dbuf + 2 * cap, reinterpret_cast<float*>(dbuf + cap),
                                                ld, cap, x, K, rows, 0); }, 20);
    std::printf(" %d rows %.1f%s", rows, ms * 1e3, rows == 7 ? "\n" : ",");
  }
  free_copies(w);
  for (void* q : {(void*)dbuf, (void*)x}) cudaFree(q);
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
  float *d_logits = nullptr, *d_cz = nullptr, *d_sv = nullptr;
  int *d_ci = nullptr, *d_si = nullptr, *d_out = nullptr;
  DevParams* d_P = nullptr;
  DevGen* d_G = nullptr;
  CK(cudaMalloc(&d_logits, size_t(max_rows) * V * sizeof(float)));
  CK(cudaMalloc(&d_cz, size_t(max_rows) * V * sizeof(float)));
  CK(cudaMalloc(&d_ci, size_t(max_rows) * V * sizeof(int)));
  CK(cudaMalloc(&d_sv, size_t(max_rows) * chunks * sizeof(float)));
  CK(cudaMalloc(&d_si, size_t(max_rows) * chunks * sizeof(int)));
  CK(cudaMalloc(&d_out, size_t(max_rows) * sizeof(int)));
  CK(cudaMalloc(&d_P, sizeof(DevParams)));
  CK(cudaMalloc(&d_G, sizeof(DevGen)));
  CK(cudaMemcpy(d_logits, h_logits.data(), h_logits.size() * sizeof(float), cudaMemcpyHostToDevice));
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
      cudaGraph_t graph = nullptr;
      cudaGraphExec_t exec = nullptr;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
      choose_rows(d_logits, V, V, nr, d_P, 1, d_G, nullptr, d_cz, d_ci, d_sv, d_si, d_out, st);
      CK(cudaStreamEndCapture(st, &graph));
      CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
      CK(cudaGraphDestroy(graph));
      for (int i = 0; i < 5; ++i) CK(cudaGraphLaunch(exec, st));
      CK(cudaStreamSynchronize(st));
      const int reps = 50;
      cudaEvent_t a, b;
      CK(cudaEventCreate(&a));
      CK(cudaEventCreate(&b));
      CK(cudaEventRecord(a, st));
      for (int i = 0; i < reps; ++i) CK(cudaGraphLaunch(exec, st));
      CK(cudaEventRecord(b, st));
      CK(cudaEventSynchronize(b));
      float ms = 0.f;
      CK(cudaEventElapsedTime(&ms, a, b));
      CK(cudaEventDestroy(a));
      CK(cudaEventDestroy(b));
      CK(cudaGraphExecDestroy(exec));
      std::printf(" %7.1f us", (ms * 1000.f) / reps);
    }
    std::printf("\n");
  }
  CK(cudaStreamDestroy(st));
  CK(cudaFree(d_logits));
  CK(cudaFree(d_cz));
  CK(cudaFree(d_ci));
  CK(cudaFree(d_sv));
  CK(cudaFree(d_si));
  CK(cudaFree(d_out));
  CK(cudaFree(d_P));
  CK(cudaFree(d_G));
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
