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
  Buffers mem;
  std::vector<bf16*> copies;
  size_t i = 0;
  Weights(const Shape& s, bool random = false) {
    const size_t values = size_t(s.N) * s.K;
    const size_t n = (512ull << 20) / (values * sizeof(bf16)) + 1;  // > 512 MB in total
    for (size_t k = 0; k < n; ++k)
      copies.push_back(random ? mem.bf16s(values, 101u + uint32_t(k), -0.05f, 0.1f) : mem.zeroed<bf16>(values));
  }
  bf16* next() { return copies[i++ % copies.size()]; }
};

void bench_gemm() {
  header();
  std::printf("%-14s %6s %5s      | %-20s %-20s %-20s\n", "shape", "N", "K", "rows path GB/s (us)", "skinny GB/s (us)",
              "mma GB/s (us)");
  for (const auto& s : kShapes) {
    Weights W(s);
    Buffers mem;
    float* x = mem.zeroed<float>(size_t(2048) * s.K);
    float* y = mem.alloc<float>(size_t(2048) * s.N);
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
  }
}

void bench_skinny() {
  header();
  std::printf("GB/s of weights streamed, per skinny configuration\n%-14s %-5s", "shape", "rows");
  for (int c = 0; c < kSkinnyConfigs; ++c) std::printf("  cfg%-3d", c);
  std::printf("\n");
  for (const auto& s : kShapes) {
    Weights W(s);
    Buffers mem;
    float* x = mem.zeroed<float>(size_t(16) * s.K);
    float* y = mem.alloc<float>(size_t(16) * s.N);
    const double gb = double(s.N) * s.K * 2 / 1e9;
    for (int rows : {1, 4, 8, 16}) {
      std::printf("%-14s r%-4d", s.name, rows);
      for (int c = 0; c < kSkinnyConfigs; ++c) {
        double ms = time_ms([&] { gemm_skinny_cfg(c, x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 20);
        std::printf("  %6.0f", gb / (ms / 1e3));
      }
      std::printf("\n");
    }
  }
}

// MiniCPM5-1B's bf16 GEMMs over 17..64 rows, a tree round's verify pass, or the shape given's (a head's: its vocabulary
// by its hidden size): cuda_bench mt [ROWS [N K]].  The prefill kernel, the 1..16-row kernel a tile of 16 rows at a
// time (a wide round's head 16 rows at a time), a round's GEMM by this GPU's table (its head's rows at once), and every
// configuration of k_gemm_skinny_mt (bf16_mt); us, GB/s.
const Shape kRowsShapes[] = {{"w_in q|k|v", 2560, 1536}, {"w_out", 1536, 2048}, {"w_gu", 9216, 1536},
                             {"w_down", 1536, 4608},     {"head", 130560, 1536}};

void bench_mt(int argc, char** argv) {
  header();
  std::vector<int> rows_list = {17, 32, 48, 64};
  if (argc > 2) rows_list = {std::atoi(argv[2])};
  // A shape of the command line (a head's: N its vocabulary, K its hidden size) in place of MiniCPM5-1B's.
  std::vector<Shape> shapes(std::begin(kRowsShapes), std::end(kRowsShapes));
  if (argc > 4) shapes = {{"N x K", std::atoi(argv[3]), std::atoi(argv[4])}};
  const int max_rows = *std::max_element(rows_list.begin(), rows_list.end());
  if (*std::min_element(rows_list.begin(), rows_list.end()) < 1 || max_rows > kMtMostRows || argc == 4 ||
      shapes[0].N < 1 || shapes[0].K < 32 || shapes[0].K % 32 != 0) {
    std::printf("usage: cuda_bench mt [ROWS [N K]]  (ROWS 1..%d, K a multiple of 32)\n", kMtMostRows);
    std::exit(2);
  }
  int max_k = 0;
  for (const auto& s : shapes) max_k = std::max(max_k, s.K);
  if (!bench_scratch_reserve(max_rows, max_k)) std::exit(2);  // the prefill GEMM's rows staged
  std::printf("us (GB/s of weights) per GEMM: prefill = gemm_tc, tiles = the 1..16-row kernel 16 rows at a time, "
              "round = a round's GEMM of these rows by this GPU's table (gemm, Launch::round_rows: a head's bf16 "
              "rows at once); mt c = bf16_mt configuration c (nt, chunks, unroll, parts)\n");
  for (int c = 0; c < kMtConfigCount; ++c)
    std::printf("  mt %2d: nt %d, chunks %2d, unroll %d, parts %d\n", c, kMtConfigs[c].nt, kMtConfigs[c].chunks,
                kMtConfigs[c].unroll, kMtConfigs[c].parts);
  Launch as_round = BL(0);
  as_round.round_rows = true;
  for (const auto& s : shapes) {
    Weights W(s, true);
    Buffers mem;
    float* x = mem.floats(size_t(max_rows) * s.K, 7u, -1.f, 2.f);
    float* y = mem.alloc<float>(size_t(max_rows) * s.N);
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
      std::printf(" round");
      cell(time_ms([&] { gemm(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, as_round); }, 20));
      std::printf("\n%-38s", "");
      for (int c = 0; c < kMtConfigCount; ++c) {
        std::printf(" mt%d", c);
        cell(time_ms([&] { gemm_skinny_mt_cfg(c, x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0)); }, 20));
        if (c % 6 == 5 && c + 1 < kMtConfigCount) std::printf("\n%-38s", "");
      }
      std::printf("\n");
      std::fflush(stdout);
    }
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
  Buffers mem;
  const size_t bytes = size_t(N) * K * 9 / 16;
  const int copies = int(std::clamp<size_t>((768ull << 20) / bytes + 1, 2, calls));
  const Fp4Copies w = fp4_copies(mem, N, K, copies);
  float* x = mem.zeroed<float>(size_t(16) * K);
  float* y = mem.alloc<float>(size_t(16) * N);
  // `hold` seconds of the graph back to back, three in flight: us a call over the last three quarters, and NVML's
  // SM clock (mean, lowest) and board power (mean) sampled every 50 ms over them.
  auto held = [&](auto&& body) {
    const Graph graph(st, body);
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
      graph.launch();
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
    struct Held {
      double us, mhz, mhz_min, watts;
    };
    const long graphs = window_from >= 0 ? launched - window_from : 0;
    return Held{graphs ? ms * 1e3 / (double(graphs) * calls) : 0.0, samples ? mhz_sum / samples : 0.0,
                samples ? double(mhz_min) : 0.0, samples ? w_sum / samples : 0.0};
  };
  const double gb = double(bytes) / 1e3;
  std::printf("%d x %d (%.1f MB, %d copies), GB/s by rows; span chunks nt warps unroll bn cw stages split wa\n", N, K,
              bytes / 1e6, copies);
  for (int c = 0; c < kFp4ConfigCount; ++c) {
    const Fp4Config& f = kFp4Configs[c];
    if (K % f.span || (!only.empty() && std::find(only.begin(), only.end(), c) == only.end())) continue;
    auto body = [&](int rows) {
      return [&, rows] {
        for (int i = 0; i < calls; ++i)  // staged input
          gemm_fp4_skinny_cfg(c, nullptr, K, w.q[i % copies], w.s[i % copies], w.rs, N, K, y, N, rows, false, BL(st));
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
      const double us = graph_us(st, body(rows), 30) / calls;
      CK(cudaGetLastError());
      std::printf(" r%-2d %5.0f", rows, gb / us);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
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
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  Buffers mem;
  const Fp4Copies w = fp4_copies(mem, N, K, calls);
  float* x = mem.zeroed<float>(size_t(64) * K);
  float* y = mem.alloc<float>(size_t(64) * N);
  const double gb = double(w.bytes) / 1e3;
  std::printf("%d x %d (%.1f MB): us a call (GB/s of weights)\n", N, K, w.bytes / 1e6);
  // W4A4 (NVFP4 activations on the FP4 tensor cores, sm_120a): the rows quantized, then the GEMM
  uint8_t *aq = nullptr, *as = nullptr;
  float* ainv = nullptr;
  const bool w4a4 = gemm_w4a4_supported();
  if (w4a4) {
    aq = mem.alloc<uint8_t>(size_t(64) * K / 2);
    as = mem.alloc<uint8_t>(size_t(64) * K / 16);
    ainv = mem.alloc<float>(64);
  }
  std::printf("rows | many rows       | 16 at a time    | W4A4 (rows in 4 bits)\n");
  for (int rows : {1, 16, 24, 32, 40, 48, 64}) {
    const double many = graph_us(st, [&] {
      for (int i = 0; i < calls; ++i) gemm_fp4_rows(x, K, w.q[i], w.s[i], w.rs, N, K, y, N, rows, false, BL(st));
    }, 30) / calls;
    const double slices = graph_us(st, [&] {
      for (int i = 0; i < calls; ++i)
        for (int r0 = 0; r0 < rows; r0 += 16)
          gemm_fp4(x + size_t(r0) * K, K, w.q[i], w.s[i], w.rs, N, K, y + size_t(r0) * N, N, std::min(16, rows - r0),
                   false, BL(st));
    }, 30) / calls;
    const double a4 = !w4a4 ? 0.0 : graph_us(st, [&] {
      for (int i = 0; i < calls; ++i) {
        quantize_rows_nvfp4(x, K, rows, K, aq, as, ainv, st);
        gemm_w4a4(aq, as, ainv, w.q[i], w.s[i], w.rs, N, K, y, N, rows, false, st);
      }
    }, 30) / calls;
    CK(cudaGetLastError());
    std::printf("%4d | %7.1f (%5.0f) | %7.1f (%5.0f) | %7.1f (%5.0f)\n", rows, many, gb / many, slices, gb / slices, a4,
                a4 > 0 ? gb / a4 : 0.0);
    std::fflush(stdout);
  }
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
  Buffers sinks;
  unsigned* sink = sinks.alloc<unsigned>(1);
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  std::printf("us per call (graph of %d), rows 1     |  GEMM    GB/s |  read    GB/s | GEMM - read\n", calls);
  for (const auto& d : shapes) {
    Buffers mem;
    const Fp4Copies w = fp4_copies(mem, d.N, d.K, calls);
    float* y = mem.alloc<float>(size_t(16) * d.N);
    const double gemm = graph_us(st, [&] {
      for (int i = 0; i < calls; ++i) gemm_fp4_presplit(w.q[i], w.s[i], w.rs, d.N, d.K, y, d.N, 1, true, BL(st));
    }, 30) / calls;
    const double read = graph_us(st, [&] {
      for (int i = 0; i < calls; ++i)
        k_read<<<sms * 8, 256, 0, st>>>(reinterpret_cast<const uint4*>(w.q[i]), w.bytes / 16, sink);
    }, 30) / calls;
    const double gb = double(w.bytes) / 1e3;  // bytes / 1e3 / us = GB/s
    std::printf("%-12s %6d x %5d %5.1f MB | %5.1f %5.0f  | %5.1f %5.0f  | %+5.1f\n", d.name, d.N, d.K,
                w.bytes / 1e6, gemm, gb / gemm, read, gb / read, gemm - read);
  }
}

// The prefill GEMM's configurations (gemm_tc cfg) by shape and rows, TFLOPS, bf16 and NVFP4 weights, then the
// default's choice (auto: the GPU table's rule for the shape, else tc_auto_config's); "-" for kTcTma where
// gemm_tc_tma's kernels do not run (NVFP4 weights, a device without them: it would time configuration 1's tile).
// Each call includes the float32 -> bf16 rounding of the activations (k_to_bf16), which a prefill pass mostly leaves
// to the producer kernels (gemm_tc_staged): the trace of a real pass shows the GEMM alone (bench/trace).
// cuda_bench tc [NxK ...] [ROWS ...]: the shapes given (kShapes unless any) at the rows given (32..2048 unless any).
void bench_tc(int argc, char** argv) {
  header();
  std::vector<Shape> shapes;
  std::vector<int> rows_list;
  bool usage = false;
  for (int i = 2; i < argc; ++i) {
    int n = 0, k = 0;
    if (std::sscanf(argv[i], "%dx%d", &n, &k) == 2) {
      shapes.push_back({argv[i], n, k});
      usage |= n < 1 || k < 32 || k % 32 != 0;
    } else {
      rows_list.push_back(std::atoi(argv[i]));
      usage |= rows_list.back() < 17;
    }
  }
  if (usage) {
    std::printf("usage: cuda_bench tc [NxK ...] [ROWS ...]  (K %% 32 == 0, ROWS >= 17)\n");
    std::exit(2);
  }
  if (shapes.empty())
    for (const auto& s : kShapes)
      if (s.N != 248320) shapes.push_back(s);
  if (rows_list.empty()) rows_list = {32, 64, 128, 256, 512, 1024, 2048};
  const int most = *std::max_element(rows_list.begin(), rows_list.end());
  int k_most = 0;
  for (const auto& s : shapes) k_most = std::max(k_most, s.K);
  if (!bench_scratch_reserve(most, k_most)) std::exit(2);  // any rows: the scratch grows to them
  std::printf("prefill GEMM TFLOPS per configuration, then the default's (bf16 | nvfp4), random weights and "
              "activations\n");
  for (const auto& s : shapes) {
    Weights W(s, true);
    Buffers mem;
    const size_t qb = size_t(s.N) * s.K / 2, sb = size_t(s.N) * s.K / 16;
    uint8_t* q = mem.bytes(qb, 7u);
    uint8_t* sc = mem.bytes(sb, 13u, 0x28, 0x18);  // e4m3 scales around 0.125 .. 1
    float* rs = mem.floats(size_t(s.N), 17u, 0.01f, 0.01f);
    float* x = mem.floats(size_t(most) * s.K, 19u, -2.f, 4.f);
    float* y = mem.alloc<float>(size_t(most) * s.N);
    for (int rows : rows_list) {
      std::printf("%-14s r%-5d", s.name, rows);
      const double tf = 2.0 * rows * s.N * s.K / 1e12;
      for (int fp4 = 0; fp4 < 2; ++fp4) {
        for (int c = 0; c <= kTcConfigs; ++c) {  // the default's (cfg -1) last
          const int cfg = c < kTcConfigs ? c : -1;
          if (cfg == kTcTma && (fp4 || !gemm_tc_tma_supported())) {
            std::printf(" cfg%d     -", cfg);
            continue;
          }
          const double ms = time_ms([&] {
            if (fp4) gemm_fp4_tc(x, s.K, q, sc, rs, s.N, s.K, y, s.N, rows, true, BL(0), cfg);
            else gemm_tc(x, s.K, W.next(), s.N, s.K, y, s.N, rows, true, BL(0), cfg);
          }, 10);
          if (cfg >= 0) std::printf(" cfg%d %5.1f", cfg, tf / (ms / 1e3));
          else std::printf(" auto %5.1f", tf / (ms / 1e3));
        }
        std::printf(fp4 ? "\n" : "  |");
      }
    }
  }
}

// The prefill GEMM's configurations on Gemma 4's dense shapes at the row counts of short prompts
// (`cuda_bench tcg [ROWS...]`): us a call and the weights' GB/s, bf16 weights; auto: the default's choice; "-" for
// kTcTma where gemm_tc_tma's kernels do not run.
void bench_tcg(int argc, char** argv) {
  header();
  const Shape shapes[] = {{"12B qkv", 8192, 3840},    {"12B o", 3840, 4096},     {"12B gate|up", 30720, 3840},
                          {"12B down", 3840, 15360},  {"31B qkv", 16384, 5376},  {"31B o", 5376, 8192},
                          {"31B gate|up", 43008, 5376}, {"31B down", 5376, 21504}, {"E4B qkv", 3072, 2560},
                          {"E4B gate|up", 20480, 2560}, {"E4B down", 2560, 10240}, {"E2B gate|up", 12288, 1536},
                          {"E2B down", 1536, 6144}};
  const std::vector<int> rows_list = ints_from(argc, argv, 2, {24, 48, 64, 96, 128, 160, 192, 256});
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
    Buffers mem;
    float* x = mem.floats(size_t(max_rows) * s.K, 19u, -2.f, 4.f);
    float* y = mem.alloc<float>(size_t(max_rows) * s.N);
    const double gb = double(s.N) * s.K * 2 / 1e9;
    for (int rows : rows_list) {
      std::printf("%-12s r%-4d", s.name, rows);
      for (int c = -1; c < kTcConfigs; ++c) {
        if (c == kTcTma && !gemm_tc_tma_supported()) {  // it would time configuration 1's tile
          std::printf(" %13s", "-");
          continue;
        }
        const double ms =
            time_ms([&] { gemm_tc(x, s.K, W.next(), s.N, s.K, y, s.N, rows, false, BL(0), c); }, 20);
        std::printf(" %s%7.1f(%4.0f)", c < 0 ? "auto" : "", ms * 1e3, gb / (ms / 1e3));
      }
      std::printf("\n");
    }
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
  const std::vector<int> row_list = ints(rows_arg ? rows_arg : "512,1024,2048,4096");
  if (row_list.empty() || *std::min_element(row_list.begin(), row_list.end()) < 1) {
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
    Buffers mem;
    const Fp4Copies w = fp4_copies(mem, sh.N, sh.K, 1, 0x37);
    const uint8_t *q = w.q[0], *sc = w.s[0];
    const float* rs = w.rs;
    float* x = mem.filled<float>(size_t(buf_rows) * sh.K, 0x3f);  // 0.747 each
    uint8_t* aq = mem.alloc<uint8_t>(size_t(buf_rows) * sh.K / 2);
    uint8_t* as = mem.alloc<uint8_t>(size_t(buf_rows) * sh.K / 16);
    float* ainv = mem.alloc<float>(size_t(buf_rows));
    float* y = mem.alloc<float>(size_t(buf_rows) * sh.N);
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
  constexpr int kMaxRows = 4096;
  const std::vector<int> row_list =
      ints(rows_arg ? rows_arg : "17,24,32,48,64,96,128,160,192,224,256,320,384,448,512,1024");
  if (row_list.empty() || *std::min_element(row_list.begin(), row_list.end()) < 1 ||
      *std::max_element(row_list.begin(), row_list.end()) > kMaxRows) {
    std::printf("usage: cuda_bench w4a4glu [ROWS,ROWS,...]  (ROWS 1..%d)\n", kMaxRows);
    std::exit(2);
  }
  const Shape shapes[] = {{"4B gate|up", 18432, 2560}, {"27B gate|up", 34816, 5120}, {"Muse gate|up", 39936, 6656}};
  for (const auto& sh : shapes) {
    Buffers mem;
    const Fp4Copies w = fp4_copies(mem, sh.N, sh.K, 1, 0x37);
    const uint8_t *q = w.q[0], *sc = w.s[0];
    const float* rs = w.rs;
    uint8_t* aq = mem.filled<uint8_t>(size_t(kMaxRows) * sh.K / 2, 0x25);
    uint8_t* as = mem.filled<uint8_t>(size_t(kMaxRows) * sh.K / 16, 0x38);
    float* ainv = mem.zeroed<float>(kMaxRows);
    float* amax = mem.alloc<float>(kMaxRows);
    bf16* glu = mem.alloc<bf16>(size_t(kMaxRows) * (sh.N / 2));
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
  Buffers mem;
  uint8_t* region = mem.alloc<uint8_t>(sbytes + 2 * page);
  const uintptr_t base = (reinterpret_cast<uintptr_t>(region) + page - 1) / page * page;
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  KernelOptions off = g_bench_opts, on = g_bench_opts;
  off.skinny_l1 = 0;
  on.skinny_l1 = 1;
  // us a launch of `launches` calls of f(i) as one graph: the median of three timings of three replays
  auto launch_us = [&](int launches, auto&& f) {
    const Graph graph(st, [&] { for (int i = 0; i < launches; ++i) f(i); });
    double t[3];
    for (double& v : t) v = 1e3 * time_ms([&] { graph.launch(); }, 3, st) / launches;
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
    Buffers shape;
    float* y = shape.alloc<float>(size_t(16) * N);
    std::vector<bf16*> W;  // bf16 copies past the L2
    const size_t wbytes = size_t(N) * K * 2;
    for (size_t i = 0, copies = std::max<size_t>(2, (size_t(384) << 20) / wbytes + 1); i < copies; ++i)
      W.push_back(shape.bf16s(size_t(N) * K, 11u + uint32_t(i), -0.05f, 0.1f));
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
            t[l1].push_back(launch_us(launches, [&](int i) {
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
  }
  cudaStreamDestroy(st);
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
  bool fit = true;
  for (int kib : ints(arg_or(argc, argv, 7, ""))) {
    fit = fit && kib >= 0;
    list.push_back(size_t(std::max(kib, 0)) * 1024);
  }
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
  Buffers mem;
  unsigned char* raw = mem.alloc<unsigned char>(span + kPage);
  unsigned char* region = raw + (kPage - reinterpret_cast<uintptr_t>(raw) % kPage) % kPage;
  k_fill_bf16<<<1024, 256>>>(reinterpret_cast<bf16*>(region), span / sizeof(bf16), 7u, -1.f, 2.f);
  // bf16 weights, or NVFP4 codes, block scales and row factors, in copies past the L2
  std::optional<Weights> W;
  if (!fp4) W.emplace(Shape{"", N, K}, true);
  const size_t copies = fp4 ? (512ull << 20) / (size_t(N) * K * 9 / 16) + 1 : 0;
  const Fp4Copies w = fp4_copies(mem, N, K, copies);
  float* y = mem.alloc<float>(size_t(16) * N);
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
          gemm_fp4_presplit(w.q[c], w.s[c], w.rs, N, K, y, N, rows, false, L);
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
}

}  // namespace

std::vector<Benchmark> gemm_benchmarks() {
  return {
      {"gemm", "", "bf16 weight bandwidth of each GEMM path by row count (the default)", kScratch,
       [](int, char**) { return bench_gemm(), 0; }},
      {"skinny", "", "every 1..16-row bf16 configuration, by shape and rows", kScratch | kCandidates,
       [](int, char**) { return bench_skinny(), 0; }},
      {"mt", "[ROWS [N K]]",
       "bf16 GEMMs of 17..64 rows: the prefill kernel, 16 rows at a time, a round's GEMM, every bf16_mt configuration",
       kScratch, [](int c, char** v) { return bench_mt(c, v), 0; }},
      {"fp4cfgs", "N K [cfgs=A,B,...] [rows=R,...] [hold=SECONDS]", "every 1..16-row NVFP4 configuration of one shape",
       kScratch | kCandidates, [](int c, char** v) { return bench_fp4cfgs(c, v), 0; }},
      {"fp4rows", "N K", "a round's NVFP4 GEMM of many rows against 16 rows at a time", kScratch | kCandidates,
       [](int c, char** v) { return bench_fp4rows(c, v), 0; }},
      {"decode", "", "the NVFP4 decode GEMMs in graphs, against a read of their bytes", kScratch,
       [](int, char**) { return bench_decode(), 0; }},
      {"tc", "[NxK ...] [ROWS ...]", "the prefill GEMM's configurations by shape and rows, bf16 and NVFP4", kScratch,
       [](int c, char** v) { return bench_tc(c, v), 0; }},
      {"tcg", "[ROWS...]", "the same on Gemma 4's dense shapes at a short prompt's rows", kScratch,
       [](int c, char** v) { return bench_tcg(c, v), 0; }},
      {"w4a4", "[ROWS,...]", "NVFP4 prefill GEMMs: bf16 activations against NVFP4 ones (sm_120a)", kScratch,
       [](int c, char** v) { return bench_w4a4(arg_or(c, v, 2, nullptr)), 0; }},
      {"w4a4glu", "[ROWS,...]", "their gate|up GEMM with the activation in the epilogue, by tile configuration",
       kScratch, [](int c, char** v) { return bench_w4a4_glu(arg_or(c, v, 2, nullptr)), 0; }},
      {"place", "KMAX [unlisted:]NxK...", "the 1..16-row GEMMs at 8 placements of a session's scratch", kScratch,
       [](int c, char** v) { return bench_place(c, v), 0; }},
      {"planes", "N K ROWS K_MAX [PAGES [KIB,...]]", "the 1..16-row bf16 GEMM by where its input's planes lie",
       kScratch, [](int c, char** v) { return bench_planes(c, v, false), 0; }},
      {"planes4", "N K ROWS K_MAX [PAGES [KIB,...]]", "the same for the NVFP4 GEMM", kScratch,
       [](int c, char** v) { return bench_planes(c, v, true), 0; }},
  };
}

}  // namespace flyx::bench
