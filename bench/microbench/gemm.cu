// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GEMMs on bf16 and NVFP4 weights.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <optional>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

const Shape kShapes[] = {{"attn qkv", 10240, 2560}, {"gdn in", 12352, 2560},    {"mlp gate|up", 18432, 2560},
                         {"mlp down", 2560, 9216},  {"attn/gdn out", 2560, 4096}, {"lm_head", 248320, 2560}};

// Copies of a weight matrix, more than L2 holds together, so a GEMM reads its
// weights from DRAM: zeros, or random values.
struct Weights {
  std::vector<bf16*> copies;
  size_t i = 0;
  Weights(const Shape& s, bool random = false) {
    const size_t bytes = size_t(s.N) * s.K * 2;
    const size_t n = (512ull << 20) / bytes + 1;  // > 512 MB in total
    for (size_t k = 0; k < n; ++k) {
      bf16* w;
      CK(cudaMalloc(&w, bytes));
      if (random) k_fill_bf16<<<1024, 256>>>(w, bytes / 2, 101u + uint32_t(k), -0.05f, 0.1f);
      else CK(cudaMemset(w, 0, bytes));
      copies.push_back(w);
    }
  }
  ~Weights() {
    for (auto* w : copies) cudaFree(w);
  }
  bf16* next() { return copies[i++ % copies.size()]; }
};

void bench_gemm() {
  header();
  std::printf("%-14s %6s %5s      | %-20s %-20s %-20s\n", "shape", "N", "K", "rows path GB/s (us)", "skinny GB/s (us)",
              "mma GB/s (us)");
  for (const auto& s : kShapes) {
    Weights W(s);
    float *x, *y;
    CK(cudaMalloc(&x, size_t(2048) * s.K * 4));
    CK(cudaMemset(x, 0, size_t(2048) * s.K * 4));
    CK(cudaMalloc(&y, size_t(2048) * s.N * 4));
    const double gb = double(s.N) * s.K * 2 / 1e9;
    for (int rows : {1, 2, 4, 8, 16, 64, 256, 512, 1024, 2048}) {
      auto fmt = [&](double ms) {
        char buf[64];
        if (rows > 16)  // compute bound: report TFLOPS
          std::snprintf(buf, sizeof(buf), "%6.1f (%8.1f)", 2.0 * rows * s.N * s.K / (ms / 1e3) / 1e12, ms * 1e3);
        else
          std::snprintf(buf, sizeof(buf), "%6.0f (%8.1f)", gb / (ms / 1e3), ms * 1e3);
        return std::string(buf);
      };
      std::string a = "-", b = "-", c = "-";
      if (rows <= 16) {
        a = fmt(time_ms([&] { gemm_rows(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, 0); }, 20));
        b = fmt(time_ms([&] { gemm_skinny(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 20));
      }
      if (rows >= 16) c = fmt(time_ms([&] { gemm_tc(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 10));
      std::printf("%-14s %6d %5d r%-3d | %-20s %-20s %-20s\n", s.name, s.N, s.K, rows, a.c_str(), b.c_str(), c.c_str());
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
  }
}

void bench_skinny() {
  header();
  std::printf("GB/s of weights streamed, per skinny configuration\n%-14s %-5s", "shape", "rows");
  for (int c = 0; c < kSkinnyConfigs; ++c) std::printf("  cfg%-3d", c);
  std::printf("\n");
  for (const auto& s : kShapes) {
    Weights W(s);
    float *x, *y;
    CK(cudaMalloc(&x, size_t(16) * s.K * 4));
    CK(cudaMemset(x, 0, size_t(16) * s.K * 4));
    CK(cudaMalloc(&y, size_t(16) * s.N * 4));
    const double gb = double(s.N) * s.K * 2 / 1e9;
    for (int rows : {1, 4, 8, 16}) {
      std::printf("%-14s r%-4d", s.name, rows);
      for (int c = 0; c < kSkinnyConfigs; ++c) {
        double ms = time_ms([&] { gemm_skinny_cfg(c, x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 20);
        std::printf("  %6.0f", gb / (ms / 1e3));
      }
      std::printf("\n");
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
  }
}

// MiniCPM5-1B's bf16 GEMMs over 17..64 rows, a tree round's verify pass: cuda_bench mt [ROWS].  The prefill kernel, the
// 1..16-row kernel a tile of 16 rows at a time, and every configuration of k_gemm_skinny_mt (bf16_mt); us, GB/s.
const Shape kRowsShapes[] = {{"w_in q|k|v", 2560, 1536}, {"w_out", 1536, 2048}, {"w_gu", 9216, 1536},
                             {"w_down", 1536, 4608},     {"head", 130560, 1536}};

void bench_mt(int argc, char** argv) {
  header();
  std::vector<int> rows_list = {17, 32, 48, 64};
  if (argc > 2) rows_list = {std::atoi(argv[2])};
  const int max_rows = *std::max_element(rows_list.begin(), rows_list.end());
  if (*std::min_element(rows_list.begin(), rows_list.end()) < 1 || max_rows > kMtMostRows) {
    std::printf("usage: cuda_bench mt [ROWS]  (ROWS 1..%d)\n", kMtMostRows);
    std::exit(2);
  }
  int max_k = 0;
  for (const auto& s : kRowsShapes) max_k = std::max(max_k, s.K);
  if (!bench_scratch_reserve(max_rows, max_k)) std::exit(2);  // the prefill GEMM's rows staged
  std::printf("us (GB/s of weights) per GEMM: prefill = gemm_tc, tiles = the 1..16-row kernel 16 rows at a time; "
              "mt c = bf16_mt configuration c (nt, chunks, unroll, parts)\n");
  for (int c = 0; c < kMtConfigCount; ++c)
    std::printf("  mt %2d: nt %d, chunks %2d, unroll %d, parts %d\n", c, kMtConfigs[c].nt, kMtConfigs[c].chunks,
                kMtConfigs[c].unroll, kMtConfigs[c].parts);
  for (const auto& s : kRowsShapes) {
    Weights W(s, true);
    float *x, *y;
    CK(cudaMalloc(&x, size_t(max_rows) * s.K * 4));
    k_fill_f<<<64, 256>>>(x, size_t(max_rows) * s.K, 7u, -1.f, 2.f);
    CK(cudaMalloc(&y, size_t(max_rows) * s.N * 4));
    const double gb = double(s.N) * s.K * 2 / 1e9;
    for (int rows : rows_list) {
      auto cell = [&](double ms) { std::printf(" %7.1f (%3.0f)", ms * 1e3, gb / (ms / 1e3)); };
      std::printf("%-13s %6d x %5d r%-3d prefill", s.name, s.N, s.K, rows);
      cell(time_ms([&] { gemm_tc(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 20));
      std::printf(" tiles");
      cell(time_ms([&] {
        bf16* w = W.next();
        for (int r0 = 0; r0 < rows; r0 += 16)
          gemm_skinny(x + size_t(r0) * s.K, s.K, w, s.N, s.K, y + size_t(r0) * s.N, s.N, std::min(16, rows - r0),
                      false, BL(0));
      }, 20));
      std::printf("\n%-38s", "");
      for (int c = 0; c < kMtConfigCount; ++c) {
        std::printf(" mt%d", c);
        cell(time_ms([&] { gemm_skinny_mt_cfg(c, x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 20));
        if (c % 6 == 5 && c + 1 < kMtConfigCount) std::printf("\n%-38s", "");
      }
      std::printf("\n");
      std::fflush(stdout);
    }
    CK(cudaFree(x));
    CK(cudaFree(y));
  }
}

// Every NVFP4 configuration of one shape as decoding runs it, a graph of 24 calls on rotating weights, GB/s:
//   cuda_bench fp4cfgs N K [cfgs=A,B,...] [rows=R,...] [hold=SECONDS]
// cfgs, rows: only those configurations and row counts.  hold: each for SECONDS of graphs back to back, at the clocks a
// long decode settles at under the board's power limit: us a call over the last three quarters of it, GB/s, and NVML's
// mean and lowest SM clock and mean board power over them.
void bench_fp4cfgs(int argc, char** argv) {
  header();
  auto usage = [] {
    std::printf("usage: cuda_bench fp4cfgs N K [cfgs=A,B,...] [rows=R,...] [hold=SECONDS]  (K %% 64 == 0; rows "
                "1..16)\n");
  };
  if (argc < 4) return usage();
  const int N = std::atoi(argv[2]), K = std::atoi(argv[3]), calls = 24;
  std::vector<int> rows_list = {1, 2, 4, 8, 12, 16}, only;
  double hold = 0;
  auto ints = [](const char* s) {
    std::vector<int> v;
    for (const char* p = s; *p;) {
      char* e;
      v.push_back(int(std::strtol(p, &e, 10)));
      p = *e ? e + 1 : e;
    }
    return v;
  };
  for (int a = 4; a < argc; ++a) {
    const std::string arg = argv[a];
    if (arg.rfind("cfgs=", 0) == 0) only = ints(argv[a] + 5);
    else if (arg.rfind("rows=", 0) == 0) rows_list = ints(argv[a] + 5);
    else if (arg.rfind("hold=", 0) == 0) hold = std::atof(argv[a] + 5);
    else return usage();
  }
  if (N < 1 || K < 64 || K % 64 || rows_list.empty()) return usage();
  for (int rows : rows_list)
    if (rows < 1 || rows > 16) return usage();
  // The staged input: the scratch's planes, 16 rows of K (any K: the scratch grows to it); and the split
  // configurations' partial sums (fp4_parts), as a round set holds them where its table names one.
  size_t parts = 0;
  for (int c = 0; c < kFp4ConfigCount; ++c)
    if (K % kFp4Configs[c].span == 0 && (only.empty() || std::find(only.begin(), only.end(), c) != only.end()))
      parts = std::max(parts, gemm_fp4_tma_split_floats(N, 16, kFp4Configs[c]));
  if (!bench_scratch_reserve(16, K, parts)) std::exit(2);
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const size_t qb = size_t(N) * K / 2, sb = size_t(N) * K / 16;
  const int copies = int(std::clamp<size_t>((768ull << 20) / (qb + sb) + 1, 2, calls));
  std::vector<uint8_t*> Q(copies), S(copies);
  for (int i = 0; i < copies; ++i) {
    CK(cudaMalloc(&Q[i], qb + sb));
    CK(cudaMemset(Q[i], 0x11, qb));
    S[i] = Q[i] + qb;
    CK(cudaMemset(S[i], 0x38, sb));
  }
  float *rs, *x, *y;
  CK(cudaMalloc(&rs, size_t(N) * 4));
  CK(cudaMemset(rs, 0, size_t(N) * 4));
  CK(cudaMalloc(&x, size_t(16) * K * 4));
  CK(cudaMemset(x, 0, size_t(16) * K * 4));
  CK(cudaMalloc(&y, size_t(16) * N * 4));
  auto graph_us = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 30);  // time_ms's events are on stream 0
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1e3 / calls;
  };
  // `hold` seconds of the graph back to back, three in flight: us a call over the last three quarters, and NVML's
  // SM clock (mean, lowest) and board power (mean) sampled every 50 ms over them.
  auto held = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    cudaEvent_t ev[3], t0, t1;
    for (auto& e : ev) CK(cudaEventCreate(&e));
    CK(cudaEventCreate(&t0));
    CK(cudaEventCreate(&t1));
    using clock = std::chrono::steady_clock;
    const auto start = clock::now();
    auto since = [&] { return std::chrono::duration<double>(clock::now() - start).count(); };
    long launched = 0, window_from = -1;
    double mhz_sum = 0, w_sum = 0, next_sample = 0;
    unsigned mhz_min = ~0u;
    int samples = 0;
    while (since() < hold) {
      if (launched >= 3) CK(cudaEventSynchronize(ev[launched % 3]));
      CK(cudaGraphLaunch(ge, st));
      CK(cudaEventRecord(ev[launched % 3], st));
      ++launched;
      const double now = since();
      if (window_from < 0 && now >= hold / 4) {
        CK(cudaEventRecord(t0, st));
        window_from = launched;
      }
      if (window_from >= 0 && now >= next_sample) {
        unsigned mhz;
        double w;
        if (gpu_clock_power(&mhz, &w)) mhz_sum += mhz, w_sum += w, mhz_min = std::min(mhz_min, mhz), ++samples;
        next_sample = now + 0.05;
      }
    }
    CK(cudaEventRecord(t1, st));
    CK(cudaEventSynchronize(t1));
    float ms = 0;
    if (window_from >= 0) CK(cudaEventElapsedTime(&ms, t0, t1));
    for (auto& e : ev) cudaEventDestroy(e);
    cudaEventDestroy(t0);
    cudaEventDestroy(t1);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    struct Held {
      double us, mhz, mhz_min, watts;
    };
    const long graphs = window_from >= 0 ? launched - window_from : 0;
    return Held{graphs ? ms * 1e3 / (double(graphs) * calls) : 0.0, samples ? mhz_sum / samples : 0.0,
                samples ? double(mhz_min) : 0.0, samples ? w_sum / samples : 0.0};
  };
  const double gb = double(qb + sb) / 1e3;
  std::printf("%d x %d (%.1f MB, %d copies), GB/s by rows; span chunks nt warps unroll bn cw stages split wa\n", N, K,
              (qb + sb) / 1e6, copies);
  for (int c = 0; c < kFp4ConfigCount; ++c) {
    const Fp4Config& f = kFp4Configs[c];
    if (K % f.span || (!only.empty() && std::find(only.begin(), only.end(), c) == only.end())) continue;
    auto body = [&](int rows) {
      return [&, rows] {
        for (int i = 0; i < calls; ++i)  // staged input
          gemm_fp4_skinny_cfg(c, nullptr, K, Q[i % copies], S[i % copies], rs, N, K, y, N, rows, false, BL(st));
      };
    };
    const auto keys = [&] {
      std::printf("cfg %2d: %3d %2d %d %2d %d %3d %d %d %d %d |", c, f.span, f.chunks, f.nt, f.warps, f.unroll, f.bn,
                  f.cw, f.stages, f.split, f.wa);
    };
    if (hold > 0) {
      for (int rows : rows_list) {
        const auto h = held(body(rows));
        CK(cudaGetLastError());
        keys();
        std::printf(" r%-2d %8.1f us %5.0f GB/s  SM %4.0f MHz (lowest %4.0f)  %5.1f W\n", rows, h.us,
                    h.us > 0 ? gb / h.us : 0.0, h.mhz, h.mhz_min, h.watts);
        std::fflush(stdout);
      }
      continue;
    }
    keys();
    for (int rows : rows_list) {
      const double us = graph_us(body(rows));
      CK(cudaGetLastError());
      std::printf(" r%-2d %5.0f", rows, gb / us);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  for (auto* q : Q) cudaFree(q);
  cudaFree(rs);
  cudaFree(x);
  cudaFree(y);
}

// A round's NVFP4 GEMM of many rows (gemm_fp4_rows: up to four 16-row tiles a weight decode)
// against 16 rows at a time, as decoding runs them (a graph of 24 calls on rotating weights): us a call and GB/s of
// weights.  cuda_bench fp4rows N K
void bench_fp4rows(int argc, char** argv) {
  header();
  const int N = argc > 3 ? std::atoi(argv[2]) : 0, K = argc > 3 ? std::atoi(argv[3]) : 0, calls = 24;
  if (N < 1 || K < 64 || K % 64) {
    std::printf("usage: cuda_bench fp4rows N K  (K %% 64 == 0: gemm_fp4's 1..16-row path)\n");
    return;
  }
  // Up to 64 rows staged at once (gemm_fp4_rows), 16 at a time otherwise (any K: the scratch grows to it).
  if (!bench_scratch_reserve(64, K)) std::exit(2);
  cudaStream_t st;  // captured on, launched on stream 0 (time_ms's events)
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  const size_t qb = size_t(N) * K / 2, sb = size_t(N) * K / 16;
  std::vector<uint8_t*> Q(calls), S(calls);
  for (int i = 0; i < calls; ++i) {
    CK(cudaMalloc(&Q[i], qb + sb));
    CK(cudaMemset(Q[i], 0x11, qb));
    S[i] = Q[i] + qb;
    CK(cudaMemset(S[i], 0x38, sb));
  }
  float *rs, *x, *y;
  CK(cudaMalloc(&rs, size_t(N) * 4));
  CK(cudaMemset(rs, 0, size_t(N) * 4));
  CK(cudaMalloc(&x, size_t(64) * K * 4));
  CK(cudaMemset(x, 0, size_t(64) * K * 4));
  CK(cudaMalloc(&y, size_t(64) * N * 4));
  auto graph_us = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 30);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1e3 / calls;
  };
  const double gb = double(qb + sb) / 1e3;
  std::printf("%d x %d (%.1f MB): us a call (GB/s of weights)\n", N, K, (qb + sb) / 1e6);
  // W4A4 (NVFP4 activations on the FP4 tensor cores, sm_120a): the rows quantized, then the GEMM
  uint8_t *aq = nullptr, *as = nullptr;
  float* ainv = nullptr;
  const bool w4a4 = gemm_w4a4_supported();
  if (w4a4) {
    CK(cudaMalloc(&aq, size_t(64) * K / 2));
    CK(cudaMalloc(&as, size_t(64) * K / 16));
    CK(cudaMalloc(&ainv, 64 * 4));
  }
  std::printf("rows | many rows       | 16 at a time    | W4A4 (rows in 4 bits)\n");
  for (int rows : {1, 16, 24, 32, 40, 48, 64}) {
    const double many = graph_us([&] {
      for (int i = 0; i < calls; ++i) gemm_fp4_rows(x, K, Q[i], S[i], rs, N, K, y, N, rows, false, BL(st));
    });
    const double slices = graph_us([&] {
      for (int i = 0; i < calls; ++i)
        for (int r0 = 0; r0 < rows; r0 += 16)
          gemm_fp4(x + size_t(r0) * K, K, Q[i], S[i], rs, N, K, y + size_t(r0) * N, N, std::min(16, rows - r0), false,
                   BL(st));
    });
    const double a4 = !w4a4 ? 0.0 : graph_us([&] {
      for (int i = 0; i < calls; ++i) {
        quantize_rows_nvfp4(x, K, rows, K, aq, as, ainv, st);
        gemm_w4a4(aq, as, ainv, Q[i], S[i], rs, N, K, y, N, rows, false, st);
      }
    });
    CK(cudaGetLastError());
    std::printf("%4d | %7.1f (%5.0f) | %7.1f (%5.0f) | %7.1f (%5.0f)\n", rows, many, gb / many, slices, gb / slices, a4,
                a4 > 0 ? gb / a4 : 0.0);
    std::fflush(stdout);
  }
  for (void* p : {(void*)aq, (void*)as, (void*)ainv}) cudaFree(p);
  for (auto* q : Q) cudaFree(q);
  cudaFree(rs);
  cudaFree(x);
  cudaFree(y);
}

// The decode GEMMs as a round runs them (NVFP4, input already split, one
// row), each shape as a CUDA graph of 24 calls on rotating weights, against a
// streaming read of the same bytes in a graph: what a call costs beyond its
// bytes.
void bench_decode() {
  header();
  struct D {
    const char* name;
    int N, K;
  };
  const D shapes[] = {{"gdn in", 12352, 2560},      {"attn in", 10240, 2560},     {"mlp gate|up", 18432, 2560},
                      {"mlp down", 2560, 9216},      {"out", 2560, 4096},          {"27B gdn in", 16480, 5120},
                      {"27B attn in", 14336, 5120},  {"27B gate|up", 34816, 5120}, {"27B down", 5120, 17408},
                      {"27B out", 5120, 6144}};
  const int calls = 24;
  int sms = 0;
  CK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0));
  unsigned* sink;
  CK(cudaMalloc(&sink, 4));
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  auto graph_us = [&](auto&& body) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeGlobal));
    body();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    const double ms = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 30);
    cudaGraphExecDestroy(ge);
    cudaGraphDestroy(g);
    return ms * 1e3 / calls;
  };
  std::printf("us per call (graph of %d), rows 1     |  GEMM    GB/s |  read    GB/s | GEMM - read\n", calls);
  for (const auto& d : shapes) {
    const size_t qb = size_t(d.N) * d.K / 2, sb = size_t(d.N) * d.K / 16;
    std::vector<uint8_t*> Q(calls), S(calls);
    for (int i = 0; i < calls; ++i) {
      CK(cudaMalloc(&Q[i], qb + sb));
      CK(cudaMemset(Q[i], 0x11, qb));
      S[i] = Q[i] + qb;
      CK(cudaMemset(S[i], 0x38, sb));
    }
    float *rs, *y;
    CK(cudaMalloc(&rs, size_t(d.N) * 4));
    CK(cudaMemset(rs, 0, size_t(d.N) * 4));
    CK(cudaMalloc(&y, size_t(16) * d.N * 4));
    const double gemm = graph_us([&] {
      for (int i = 0; i < calls; ++i) gemm_fp4_presplit(Q[i], S[i], rs, d.N, d.K, y, d.N, 1, true, BL(st));
    });
    const double read = graph_us([&] {
      for (int i = 0; i < calls; ++i)
        k_read<<<sms * 8, 256, 0, st>>>(reinterpret_cast<const uint4*>(Q[i]), (qb + sb) / 16, sink);
    });
    const double gb = double(qb + sb) / 1e3;  // bytes / 1e3 / us = GB/s
    std::printf("%-12s %6d x %5d %5.1f MB | %5.1f %5.0f  | %5.1f %5.0f  | %+5.1f\n", d.name, d.N, d.K,
                (qb + sb) / 1e6, gemm, gb / gemm, read, gb / read, gemm - read);
    for (auto* q : Q) cudaFree(q);
    cudaFree(rs);
    cudaFree(y);
  }
  cudaFree(sink);
}

// The prefill GEMM's configurations (gemm_tc cfg) by shape and rows, TFLOPS,
// bf16 and NVFP4 weights.  Each call includes the float32 -> bf16 rounding of
// the activations (k_to_bf16), which a prefill pass mostly leaves to the
// producer kernels (gemm_tc_staged): the trace of a real pass shows the GEMM
// alone (bench/trace).
void bench_tc() {
  header();
  std::printf("prefill GEMM TFLOPS per configuration (bf16 | nvfp4), random weights and activations\n");
  for (const auto& s : kShapes) {
    if (s.N == 248320) continue;
    Weights W(s, true);
    const size_t qb = size_t(s.N) * s.K / 2, sb = size_t(s.N) * s.K / 16;
    uint8_t *q, *sc;
    float *rs, *x, *y;
    CK(cudaMalloc(&q, qb));
    k_fill<<<1024, 256>>>(q, qb, 7u, 0, 0);
    CK(cudaMalloc(&sc, sb));
    k_fill<<<1024, 256>>>(sc, sb, 13u, 0x28, 0x18);  // e4m3 scales around 0.125 .. 1
    CK(cudaMalloc(&rs, size_t(s.N) * 4));
    k_fill_f<<<64, 256>>>(rs, size_t(s.N), 17u, 0.01f, 0.01f);
    CK(cudaMalloc(&x, size_t(2048) * s.K * 4));
    k_fill_f<<<1024, 256>>>(x, size_t(2048) * s.K, 19u, -2.f, 4.f);
    CK(cudaMalloc(&y, size_t(2048) * s.N * 4));
    for (int rows : {32, 64, 128, 256, 512, 1024, 2048}) {
      std::printf("%-14s r%-5d", s.name, rows);
      const double tf = 2.0 * rows * s.N * s.K / 1e12;
      for (int fp4 = 0; fp4 < 2; ++fp4) {
        for (int c = 0; c < kTcConfigs; ++c) {
          const double ms = time_ms([&] {
            if (fp4) gemm_fp4_tc(x, s.K, q, sc, rs, s.N, s.K, y, s.N, rows, true, BL(0), c);
            else gemm_tc(x, s.K, W.next(), s.N, s.K, y, s.N, rows, true, BL(0), c);
          }, 10);
          std::printf(" cfg%d %5.1f", c, tf / (ms / 1e3));
        }
        std::printf(fp4 ? "\n" : "  |");
      }
    }
    cudaFree(q);
    cudaFree(sc);
    cudaFree(rs);
    cudaFree(x);
    cudaFree(y);
  }
}

// The prefill GEMM's configurations on Gemma 4's dense shapes at the row counts of short prompts
// (`cuda_bench tcg [ROWS...]`): us a call and the weights' GB/s, bf16 weights; auto: the default's choice.
void bench_tcg(int argc, char** argv) {
  header();
  const Shape shapes[] = {{"12B qkv", 8192, 3840},    {"12B o", 3840, 4096},     {"12B gate|up", 30720, 3840},
                          {"12B down", 3840, 15360},  {"31B qkv", 16384, 5376},  {"31B o", 5376, 8192},
                          {"31B gate|up", 43008, 5376}, {"31B down", 5376, 21504}, {"E4B qkv", 3072, 2560},
                          {"E4B gate|up", 20480, 2560}, {"E4B down", 2560, 10240}, {"E2B gate|up", 12288, 1536},
                          {"E2B down", 1536, 6144}};
  std::vector<int> rows_list;
  for (int i = 2; i < argc; ++i) rows_list.push_back(std::atoi(argv[i]));
  if (rows_list.empty()) rows_list = {24, 48, 64, 96, 128, 160, 192, 256};
  const int max_rows = *std::max_element(rows_list.begin(), rows_list.end());
  int max_k = 0;
  for (const auto& s : shapes) max_k = std::max(max_k, s.K);
  if (*std::min_element(rows_list.begin(), rows_list.end()) < 1) {
    std::printf("usage: cuda_bench tcg [ROWS...]  (ROWS >= 1)\n");
    std::exit(2);
  }
  if (!bench_scratch_reserve(max_rows, max_k)) std::exit(2);  // any rows: the scratch grows to them
  std::printf("us a call (GB/s of weights): auto, then cfg 0..%d\n", kTcConfigs - 1);
  for (const auto& s : shapes) {
    Weights W(s, true);
    float *x, *y;
    CK(cudaMalloc(&x, size_t(max_rows) * s.K * 4));
    k_fill_f<<<1024, 256>>>(x, size_t(max_rows) * s.K, 19u, -2.f, 4.f);
    CK(cudaMalloc(&y, size_t(max_rows) * s.N * 4));
    const double gb = double(s.N) * s.K * 2 / 1e9;
    for (int rows : rows_list) {
      std::printf("%-12s r%-4d", s.name, rows);
      for (int c = -1; c < kTcConfigs; ++c) {
        const double ms =
            time_ms([&] { gemm_tc(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0), c); }, 20);
        std::printf(" %s%7.1f(%4.0f)", c < 0 ? "auto" : "", ms * 1e3, gb / (ms / 1e3));
      }
      std::printf("\n");
    }
    cudaFree(x);
    cudaFree(y);
  }
}

// NVFP4 prefill GEMMs: bf16 activations on bf16 tensor cores (gemm_fp4_tc,
// configuration 0, the one used) against NVFP4 activations on FP4 tensor
// cores (quantize_rows_nvfp4 + gemm_w4a4), TFLOPS.
// cuda_bench w4a4 [ROWS,ROWS,...]: each shape at those rows (512, 1024, 2048, 4096 unless given; any rows), the clocks
// settled on the first shape first; the quantization's us alone (quantize_rows_nvfp4) beside the GEMMs.
void bench_w4a4(const char* rows_arg) {
  header();
  if (!gemm_w4a4_supported()) {
    std::printf("no W4A4 GEMM on this device or build\n");
    return;
  }
  std::vector<int> row_list = {512, 1024, 2048, 4096};
  if (rows_arg) {
    row_list.clear();
    for (const char* p = rows_arg; *p;) {
      const int r = std::atoi(p);
      if (r >= 1) row_list.push_back(r);
      while (*p && *p != ',') ++p;
      if (*p == ',') ++p;
    }
  }
  if (row_list.empty()) {
    std::printf("usage: cuda_bench w4a4 [ROWS,ROWS,...]  (ROWS >= 1)\n");
    std::exit(2);
  }
  std::printf("NVFP4 prefill GEMM TFLOPS: bf16 activations | W4A4 with quantization (the engine's tiles) | W4A4 GEMM alone"
              " | quantization us\n");
  bool warmed = false;
  const Shape shapes[] = {{"gdn in", 12352, 2560},      {"attn in", 10240, 2560},     {"mlp gate|up", 18432, 2560},
                          {"mlp down", 2560, 9216},      {"out", 2560, 4096},          {"27B gdn in", 16480, 5120},
                          {"27B attn in", 14336, 5120},  {"27B gate|up", 34816, 5120}, {"27B down", 5120, 17408},
                          {"27B out", 5120, 6144}};
  // The buffers hold the most rows asked, and the rows the clocks come up at at least.
  constexpr int kWarmRows = 4096;
  const int buf_rows = std::max(kWarmRows, *std::max_element(row_list.begin(), row_list.end()));
  // The bf16 path stages its rows in the scratch: grown to the most rows asked of the longest K, or, where the device
  // has not the memory for that, timed at the rows of a shape the scratch holds.
  int max_k = 0;
  for (const auto& sh : shapes) max_k = std::max(max_k, sh.K);
  bench_scratch_reserve(*std::max_element(row_list.begin(), row_list.end()), max_k);
  for (const auto& sh : shapes) {
    const size_t qb = size_t(sh.N) * sh.K / 2, sb = size_t(sh.N) * sh.K / 16;
    uint8_t *q, *sc, *aq, *as;
    float *rs, *x, *y, *ainv;
    CK(cudaMalloc(&q, qb));
    CK(cudaMemset(q, 0x37, qb));
    CK(cudaMalloc(&sc, sb));
    CK(cudaMemset(sc, 0x38, sb));
    CK(cudaMalloc(&rs, size_t(sh.N) * 4));
    CK(cudaMemset(rs, 0, size_t(sh.N) * 4));
    CK(cudaMalloc(&x, size_t(buf_rows) * sh.K * 4));
    CK(cudaMemset(x, 0x3f, size_t(buf_rows) * sh.K * 4));  // 0.747 each
    CK(cudaMalloc(&aq, size_t(buf_rows) * sh.K / 2));
    CK(cudaMalloc(&as, size_t(buf_rows) * sh.K / 16));
    CK(cudaMalloc(&ainv, size_t(buf_rows) * 4));
    CK(cudaMalloc(&y, size_t(buf_rows) * sh.N * 4));
    if (!warmed) {  // the clocks up before the first timing
      for (int i = 0; i < 200; ++i) gemm_w4a4(aq, as, ainv, q, sc, rs, sh.N, sh.K, y, sh.N, kWarmRows, true, 0);
      CK(cudaDeviceSynchronize());
      warmed = true;
    }
    for (int rows : row_list) {
      const double tf = 2.0 * rows * sh.N * sh.K / 1e12;
      const double a = size_t(rows) * sh.K <= g_bench_scratch.abuf_cap ? time_ms([&] {
        gemm_fp4_tc(x, sh.K, q, sc, rs, sh.N, sh.K, y, sh.N, rows, true, BL(0), 0);
      }, 10) : 1e30;
      const double b = time_ms([&] {
        quantize_rows_nvfp4(x, sh.K, rows, sh.K, aq, as, ainv, 0);
        gemm_w4a4(aq, as, ainv, q, sc, rs, sh.N, sh.K, y, sh.N, rows, true, 0,
                  gemm_w4a4_cfg(g_bench_opts.tuning, rows, sh.K));
      }, 10);
      std::printf("%-12s r%-5d %6.1f | %6.1f |", sh.name, rows, tf / (a / 1e3), tf / (b / 1e3));
      for (int cfg = 0; cfg < 5; ++cfg) {
        const double c = time_ms([&] { gemm_w4a4(aq, as, ainv, q, sc, rs, sh.N, sh.K, y, sh.N, rows, true, 0, cfg); }, 10);
        std::printf(" cfg%d %6.1f", cfg, tf / (c / 1e3));
      }
      const double qt = time_ms([&] { quantize_rows_nvfp4(x, sh.K, rows, sh.K, aq, as, ainv, 0); }, 10);
      std::printf(" | q %5.1f us  (%.0f -> %.0f us)\n", qt * 1e3, a * 1e3, b * 1e3);
    }
    for (void* p : {(void*)q, (void*)sc, (void*)rs, (void*)x, (void*)aq, (void*)as, (void*)ainv, (void*)y})
      cudaFree(p);
  }
}

// cuda_bench w4a4glu [ROWS,ROWS,...]: the NVFP4 gate|up GEMM with its activation in the epilogue (gemm_glu_staged's
// W4A4 path) in each tile configuration, us, at those rows (short passes by default; at most 4096).
void bench_w4a4_glu(const char* rows_arg) {
  header();
  if (!gemm_w4a4_supported()) {
    std::printf("no W4A4 GEMM on this device or build\n");
    return;
  }
  std::vector<int> row_list = {17, 24, 32, 48, 64, 96, 128, 160, 192, 224, 256, 320, 384, 448, 512, 1024};
  if (rows_arg) {
    row_list.clear();
    for (const char* p = rows_arg; *p;) {
      const int r = std::atoi(p);
      if (r >= 1 && r <= 4096) row_list.push_back(r);
      while (*p && *p != ',') ++p;
      if (*p == ',') ++p;
    }
  }
  constexpr int kMaxRows = 4096;
  const Shape shapes[] = {{"4B gate|up", 18432, 2560}, {"27B gate|up", 34816, 5120}, {"Muse gate|up", 39936, 6656}};
  for (const auto& sh : shapes) {
    const size_t qb = size_t(sh.N) * sh.K / 2, sb = size_t(sh.N) * sh.K / 16;
    uint8_t *q, *sc, *aq, *as;
    float *rs, *ainv, *amax;
    bf16* glu;
    CK(cudaMalloc(&q, qb));
    CK(cudaMemset(q, 0x37, qb));
    CK(cudaMalloc(&sc, sb));
    CK(cudaMemset(sc, 0x38, sb));
    CK(cudaMalloc(&rs, size_t(sh.N) * 4));
    CK(cudaMemset(rs, 0, size_t(sh.N) * 4));
    CK(cudaMalloc(&aq, size_t(kMaxRows) * sh.K / 2));
    CK(cudaMemset(aq, 0x25, size_t(kMaxRows) * sh.K / 2));
    CK(cudaMalloc(&as, size_t(kMaxRows) * sh.K / 16));
    CK(cudaMemset(as, 0x38, size_t(kMaxRows) * sh.K / 16));
    CK(cudaMalloc(&ainv, kMaxRows * 4));
    CK(cudaMemset(ainv, 0, kMaxRows * 4));
    CK(cudaMalloc(&amax, kMaxRows * 4));
    CK(cudaMalloc(&glu, size_t(kMaxRows) * (sh.N / 2) * sizeof(bf16)));
    auto run = [&](int rows, int cfg) {
      gemm_w4a4(aq, as, ainv, q, sc, rs, sh.N, sh.K, nullptr, sh.N, rows, false, 0, cfg, glu, amax);
    };
    for (int i = 0; i < 100; ++i) run(1024, 4);  // the clocks up before the first timing
    CK(cudaDeviceSynchronize());
    for (int rows : row_list) {
      std::printf("%-12s r%-5d", sh.name, rows);
      for (int cfg : {0, 2, 3, 4}) std::printf(" cfg%d %7.1f us", cfg, time_ms([&] { run(rows, cfg); }, 20) * 1e3);
      std::printf("\n");
    }
    for (void* p : {(void*)q, (void*)sc, (void*)rs, (void*)aq, (void*)as, (void*)ainv, (void*)amax, (void*)glu})
      cudaFree(p);
  }
}

// The 1..16-row GEMMs where a session's scratch lands: cuda_bench place KMAX [unlisted:]NxK...
// Every block reads all of its rows' K values from the scratch's three planes, and which L2 slices serve them follows
// their physical addresses.  The scratch is a round set's for 16 rows of KMAX values (plane_gap(K), lay_out), at 8
// placements 256 KB apart in a 2 MB page, its rows presplit as a fused producer leaves them.  Each shape and row count
// in this GPU's table's configuration (unlisted: by the rules for shapes no table lists): us a launch at the best,
// median and worst placement, with the driver's carveout and with skinny_l1; the one the table's rule gives is marked.
void bench_place(int argc, char** argv) {
  header();
  const int kmax = argc > 2 ? std::atoi(argv[2]) : 0;
  if (kmax <= 0 || kmax % 32) {
    std::printf("usage: cuda_bench place KMAX [unlisted:]NxK...\n");
    return;
  }
  constexpr int kPlacements = 8;
  const size_t page = size_t(2) << 20, sbytes = scratch_bytes(16, kmax, false, false, true, true, 0);
  char* region = nullptr;
  CK(cudaMalloc(&region, sbytes + 2 * page));
  const uintptr_t base = (reinterpret_cast<uintptr_t>(region) + page - 1) / page * page;
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  float* y = nullptr;
  KernelOptions off = g_bench_opts, on = g_bench_opts;
  off.skinny_l1 = 0;
  on.skinny_l1 = 1;
  // us a launch of `launches` calls of f(i) as one graph (captured as the engine captures a round's): the median of
  // three timings of three replays
  auto graph_us = [&](int launches, auto&& f) {
    cudaGraph_t g;
    cudaGraphExec_t ge;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
    for (int i = 0; i < launches; ++i) f(i);
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&ge, g, 0));
    double t[3];
    for (double& v : t) v = time_ms([&] { CK(cudaGraphLaunch(ge, 0)); }, 3) * 1e3 / launches;
    CK(cudaGraphExecDestroy(ge));
    CK(cudaGraphDestroy(g));
    std::sort(t, t + 3);
    return t[1];
  };
  auto spread = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    char s[64];
    std::snprintf(s, sizeof s, "%7.2f %7.2f %7.2f", v.front(), v[v.size() / 2], v.back());
    return std::string(s);
  };
  std::printf("a round set's planes for 16 rows of %d values (plane_gap(K) apart), %d placements 256 KB apart; us a "
              "launch: best, median, worst placement\n", kmax, kPlacements);
  for (int a = 3; a < argc; ++a) {
    const std::string arg = argv[a];
    const bool listed = arg.rfind("unlisted:", 0) != 0;
    int N = 0, K = 0;
    if (std::sscanf(arg.c_str() + (listed ? 0 : 9), "%dx%d", &N, &K) != 2 || N <= 0 || K <= 0 || K > kmax ||
        K % 32) {
      std::printf("%s: not a shape this scratch takes\n", arg.c_str());
      continue;
    }
    CK(cudaMalloc(&y, size_t(16) * N * 4));
    std::vector<bf16*> W;  // bf16 copies past the L2
    const size_t wbytes = size_t(N) * K * 2;
    for (size_t i = 0, copies = std::max<size_t>(2, (size_t(384) << 20) / wbytes + 1); i < copies; ++i) {
      bf16* w = nullptr;
      CK(cudaMalloc(&w, wbytes));
      k_fill_bf16<<<1024, 256>>>(w, size_t(N) * K, 11u + uint32_t(i), -0.05f, 0.1f);
      W.push_back(w);
    }
    // times[rows][0 the driver's carveout, 1 skinny_l1][placement]
    const int rows_of[] = {1, 4, 8, 16};
    std::vector<std::vector<std::vector<double>>> times(4, std::vector<std::vector<double>>(2));
    for (int p = 0; p < kPlacements; ++p) {
      const Scratch sc = scratch_carve(reinterpret_cast<void*>(base + p * (page / kPlacements)), sbytes, 16, kmax,
                                       false, false, true, true, 0);
      k_fill_bf16<<<1024, 256>>>(sc.planes, 2 * plane_gap(kmax) + size_t(16) * kmax, 7u, -1.f, 2.f);
      CK(cudaDeviceSynchronize());
      for (int r = 0; r < 4; ++r) {
        const int rows = rows_of[r];
        const int cfg = gemm_config(g_bench_opts.tuning, 0, N, K, rows, listed);
        const int launches = int(std::clamp<size_t>((size_t(2048) << 20) / wbytes, 20, 400));
        std::vector<double> t[2];
        for (int rep = 0; rep < 3; ++rep)  // the two in turn, each first in turn
          for (int m = 0; m < 2; ++m) {
            const int l1 = (rep + m) % 2;
            const Launch L{st, &sc, l1 ? &on : &off};
            t[l1].push_back(graph_us(launches, [&](int i) {
              gemm_skinny_cfg(cfg, nullptr, K, W[size_t(i) % W.size()], N, K, y, N, rows, false, L);
            }));
          }
        for (int l1 = 0; l1 < 2; ++l1) {
          std::sort(t[l1].begin(), t[l1].end());
          times[r][l1].push_back(t[l1][1]);
        }
      }
    }
    for (int r = 0; r < 4; ++r) {
      const int rows = rows_of[r];
      const int cfg = gemm_config(g_bench_opts.tuning, 0, N, K, rows, listed);
      int slower = 0;  // placements where skinny_l1 takes over 1% longer
      for (int p = 0; p < kPlacements; ++p) slower += times[r][1][p] > 1.01 * times[r][0][p];
      std::printf("%s %5d x %5d r%-2d cfg%d | driver's %s | skinny_l1 (%2d%%) %s | %d slower | the table's: %s\n",
                  listed ? "bf16    " : "unlisted", N, K, rows, cfg, spread(times[r][0]).c_str(),
                  gemm_skinny_least_carveout(cfg, rows), spread(times[r][1]).c_str(), slower,
                  gemm_skinny_l1(g_bench_opts.tuning, N, K, rows, listed) ? "skinny_l1" : "driver's");
    }
    std::fflush(stdout);
    for (bf16* w : W) cudaFree(w);
    cudaFree(y);
  }
  cudaStreamDestroy(st);
  cudaFree(region);
}

// Where a round set's planes lie (lay_out): the 1..16-row GEMM on inputs a producer left there (gemm_presplit).
//   cuda_bench planes N K ROWS K_MAX [PAGES [KIB,...]]
// The planes from the start of each of PAGES 2 MiB pages (8), plane_gap(K) apart and each spacing listed (KiB) apart,
// against planes 16 rows of K_MAX values apart from 24 random 256-byte offsets of each page.  Every placement in a
// shuffled order, three times, the median of each.
// fp4 (`cuda_bench planes4`, the same arguments): the NVFP4 GEMM (gemm_fp4_presplit), which reads the high plane alone:
// that plane where an NVFP4 stack's round set has it (gemm_tuning_nvfp4_planes_at) and at each offset listed (KiB).
void bench_planes(int argc, char** argv, bool fp4) {
  const int N = argc > 2 ? std::atoi(argv[2]) : 0, K = argc > 3 ? std::atoi(argv[3]) : 0;
  const int rows = argc > 4 ? std::atoi(argv[4]) : 0, k_max = argc > 5 ? std::atoi(argv[5]) : 0;
  const int pages = argc > 6 ? std::atoi(argv[6]) : 8;
  std::vector<size_t> list{0};  // bytes: a spacing (bf16) or an offset (fp4), after the engine's placement
  for (const char* at = argc > 7 ? argv[7] : ""; *at;) {
    char* stop = nullptr;
    const long kib = std::strtol(at, &stop, 10);
    if (stop == at || kib < 0) break;
    list.push_back(size_t(kib) * 1024);
    at = *stop == ',' ? stop + 1 : stop;
  }
  bool fit = true;
  for (size_t i = 1; i < list.size(); ++i)
    fit = fit && (fp4 ? list[i] % 256 == 0 : list[i] >= size_t(rows) * K * sizeof(bf16));
  if (N < 1 || rows < 1 || rows > 16 || K < 64 || K % 64 || k_max % 64 || K > k_max || pages < 1 || !fit) {
    std::printf("usage: cuda_bench planes|planes4 N K ROWS K_MAX [PAGES [KIB,...]]  (ROWS 1..16, K %% 64 == 0, K <= "
                "K_MAX, K_MAX %% 64 == 0; planes: each spacing ROWS x K values or more; planes4: offsets)\n");
    return;
  }
  header();
  constexpr size_t kPage = size_t(2) << 20;
  constexpr int kRandom = 24;
  // where an NVFP4 stack's round set, or another's, has them on this GPU
  const size_t where = fp4 ? gemm_tuning_nvfp4_planes_at(g_bench_opts.tuning) : 0;
  const size_t bytes = scratch_bytes(16, k_max, false, false, true, true, where);
  const size_t most = *std::max_element(list.begin(), list.end()) + 2 * plane_gap(k_max) * sizeof(bf16);
  const size_t span = size_t(pages + 1) * kPage + 2 * most + size_t(96) * k_max + bytes;
  unsigned char* raw = nullptr;
  CK(cudaMalloc(&raw, span + kPage));
  unsigned char* region = raw + (kPage - reinterpret_cast<uintptr_t>(raw) % kPage) % kPage;
  k_fill_bf16<<<1024, 256>>>(reinterpret_cast<bf16*>(region), span / sizeof(bf16), 7u, -1.f, 2.f);
  // bf16 weights, or NVFP4 codes, block scales and row factors, in copies past the L2
  std::optional<Weights> W;
  if (!fp4) W.emplace(Shape{"", N, K}, true);
  const size_t qb = size_t(N) * K / 2, sb = size_t(N) * K / 16;
  const size_t copies = fp4 ? (512ull << 20) / (qb + sb) + 1 : 0;
  std::vector<uint8_t*> Q(copies), S(copies);
  for (size_t i = 0; i < copies; ++i) {
    CK(cudaMalloc(&Q[i], qb));
    CK(cudaMemset(Q[i], 0x11, qb));
    CK(cudaMalloc(&S[i], sb));
    CK(cudaMemset(S[i], 0x38, sb));
  }
  float *rs = nullptr, *y = nullptr;
  CK(cudaMalloc(&rs, size_t(N) * sizeof(float)));
  CK(cudaMemset(rs, 0, size_t(N) * sizeof(float)));
  CK(cudaMalloc(&y, size_t(16) * N * sizeof(float)));
  std::vector<Scratch> at;  // a page's: its list's, then its random offsets'
  uint32_t h = 12345u;
  for (int p = 0; p < pages; ++p) {
    unsigned char* page = region + size_t(p) * kPage;
    const Scratch sc = scratch_carve(page, bytes, 16, k_max, false, false, true, true, where);
    for (size_t j = 0; j < list.size(); ++j) {  // the first the engine's placement, the rest the list's
      Scratch s = sc;
      if (j && fp4) {  // the high plane at page + list[j]
        s.planes = reinterpret_cast<bf16*>(page + list[j]);
      } else if (j) {
        s.planes_gap = list[j] / sizeof(bf16);
      }
      at.push_back(s);
    }
    for (int i = 0; i < kRandom; ++i) {
      h = h * 1664525u + 1013904223u;
      Scratch r = sc;
      r.planes = reinterpret_cast<bf16*>(page + size_t(h >> 8) % (kPage / 256) * 256);
      r.planes_gap = size_t(16) * k_max;
      at.push_back(r);
    }
  }
  std::vector<std::vector<double>> us(at.size());
  std::vector<size_t> order(at.size());
  std::iota(order.begin(), order.end(), size_t(0));
  size_t next = 0;
  for (int rep = 0; rep < 3; ++rep) {
    for (size_t i = order.size(); i > 1; --i) {  // a shuffle of its own: the same order on every run
      h = h * 1664525u + 1013904223u;
      std::swap(order[i - 1], order[size_t(h >> 8) % i]);
    }
    for (size_t i : order) {
      const Launch L{nullptr, &at[i], &g_bench_opts};
      us[i].push_back(1e3 * time_ms([&] {
        if (fp4) {
          const size_t c = next++ % copies;
          gemm_fp4_presplit(Q[c], S[c], rs, N, K, y, N, rows, false, L);
        } else {
          gemm_presplit(W->next(), N, K, y, N, rows, false, L);
        }
      }, 48));
    }
  }
  auto median = [](std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
  };
  const size_t per_page = list.size() + kRandom;
  std::vector<double> random;
  for (size_t i = 0; i < at.size(); ++i)
    if (i % per_page >= list.size()) random.push_back(median(us[i]));
  std::sort(random.begin(), random.end());
  const double mean = std::accumulate(random.begin(), random.end(), 0.0) / double(random.size());
  auto pct = [&](double t) { return 100.0 * (t / mean - 1.0); };
  const char* table = gemm_tuning_name(g_bench_opts.tuning);
  const int c = gemm_config(g_bench_opts.tuning, fp4 ? 1 : 0, N, K, rows);
  if (fp4)
    std::printf("%d x %d, %d rows, NVFP4 (table %s: configuration %d): us a launch, the median of 3, on %d pages\n", N,
                K, rows, table ? table : "defaults", c, pages);
  else
    std::printf("%d x %d, %d rows (table %s: nt %d, %d warps, unroll %d): us a launch, the median of 3, on %d pages\n",
                N, K, rows, table ? table : "defaults", kBf16Configs[c].nt, kBf16Configs[c].warps,
                kBf16Configs[c].unroll, pages);
  for (size_t v = 0; v < list.size(); ++v) {
    std::vector<double> t;
    for (int p = 0; p < pages; ++p) t.push_back(median(us[size_t(p) * per_page + v]));
    const double m = std::accumulate(t.begin(), t.end(), 0.0) / double(t.size());
    const double worst = *std::max_element(t.begin(), t.end());
    const unsigned char* page0 = region;
    if (fp4)
      std::printf("  high plane at %4zu KiB%s from each page's start:",
                  size_t(reinterpret_cast<const unsigned char*>(at[v].plane(0, rows, K, "planes4")) - page0) / 1024,
                  v ? "" : " (lay_out)");
    else
      std::printf("  %4zu KiB apart%s from each page's start:", (v ? list[v] : plane_gap(K) * sizeof(bf16)) / 1024,
                  v ? "" : " (plane_gap)");
    for (double x : t) std::printf(" %.2f", x);
    std::printf("  mean %.2f (%+.1f%%) worst %.2f (%+.1f%%)\n", m, pct(m), worst, pct(worst));
  }
  std::printf("  %zu random offsets, planes %zu KiB apart: min %.2f (%+.1f%%) mean %.2f p90 %.2f (%+.1f%%) max %.2f "
              "(%+.1f%%)\n", random.size(), size_t(32) * k_max / 1024, random.front(), pct(random.front()), mean,
              random[random.size() * 9 / 10], pct(random[random.size() * 9 / 10]), random.back(), pct(random.back()));
  for (size_t i = 0; i < copies; ++i) {
    CK(cudaFree(Q[i]));
    CK(cudaFree(S[i]));
  }
  CK(cudaFree(rs));
  CK(cudaFree(y));
  CK(cudaFree(raw));
}

}  // namespace

std::vector<Benchmark> gemm_benchmarks() {
  return {
      {"gemm", "", "bf16 weight bandwidth of each GEMM path by row count (the default)", kScratch,
       [](int, char**) { return bench_gemm(), 0; }},
      {"skinny", "", "every 1..16-row bf16 configuration, by shape and rows", kScratch | kCandidates,
       [](int, char**) { return bench_skinny(), 0; }},
      {"mt", "[ROWS]", "bf16 GEMMs of 17..64 rows: the prefill kernel, 16 rows at a time, every bf16_mt configuration",
       kScratch, [](int c, char** v) { return bench_mt(c, v), 0; }},
      {"fp4cfgs", "N K [cfgs=A,B,...] [rows=R,...] [hold=SECONDS]", "every 1..16-row NVFP4 configuration of one shape",
       kScratch | kCandidates, [](int c, char** v) { return bench_fp4cfgs(c, v), 0; }},
      {"fp4rows", "N K", "a round's NVFP4 GEMM of many rows against 16 rows at a time", kScratch | kCandidates,
       [](int c, char** v) { return bench_fp4rows(c, v), 0; }},
      {"decode", "", "the NVFP4 decode GEMMs in graphs, against a read of their bytes", kScratch,
       [](int, char**) { return bench_decode(), 0; }},
      {"tc", "", "the prefill GEMM's configurations by shape and rows, bf16 and NVFP4", kScratch,
       [](int, char**) { return bench_tc(), 0; }},
      {"tcg", "[ROWS...]", "the same on Gemma 4's dense shapes at a short prompt's rows", kScratch,
       [](int c, char** v) { return bench_tcg(c, v), 0; }},
      {"w4a4", "[ROWS,...]", "NVFP4 prefill GEMMs: bf16 activations against NVFP4 ones (sm_120a)", kScratch,
       [](int c, char** v) { return bench_w4a4(arg_or(c, v, 2, nullptr)), 0; }},
      {"w4a4glu", "[ROWS,...]", "their gate|up GEMM with the activation in the epilogue, by tile configuration", kScratch,
       [](int c, char** v) { return bench_w4a4_glu(arg_or(c, v, 2, nullptr)), 0; }},
      {"place", "KMAX [unlisted:]NxK...", "the 1..16-row GEMMs at 8 placements of a session's scratch", kScratch,
       [](int c, char** v) { return bench_place(c, v), 0; }},
      {"planes", "N K ROWS K_MAX [PAGES [KIB,...]]", "the 1..16-row bf16 GEMM by where its input's planes lie", kScratch,
       [](int c, char** v) { return bench_planes(c, v, false), 0; }},
      {"planes4", "N K ROWS K_MAX [PAGES [KIB,...]]", "the same for the NVFP4 GEMM", kScratch,
       [](int c, char** v) { return bench_planes(c, v, true), 0; }},
  };
}

}  // namespace flyx::bench
