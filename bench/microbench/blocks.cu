// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// GEMMs on GGML block weights.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#include "backends/cuda/kernels/common/device.cuh"
#include "bench/microbench/bench.cuh"

namespace flyx::bench {
namespace {

// GEMMs on packed GGML block weights, per block type, on the layers of Qwen3.8-27B and Qwen3.5-4B (kBlockShapes): us
// per GEMM and GB/s of the packed bytes it reads, by row count (the input staged once).  Random bytes are valid blocks
// of every type.
// `cuda_bench blocks [TYPE [configs]]`: the default configuration, or with `configs` every compiled one.
void bench_blocks(const char* only, bool configs) {
  header();
  const int k_max = 17408;
  void* mem = nullptr;
  const int prefill_rows = 512;  // a prefill pass: the other kernel
  const size_t bytes = scratch_bytes(prefill_rows, k_max);
  CK(cudaMalloc(&mem, bytes));
  const Scratch scratch = scratch_in(mem, bytes, prefill_rows, k_max);
  const Launch L{0, &scratch, &g_bench_opts};
  float *x, *y;
  CK(cudaMalloc(&x, size_t(prefill_rows) * k_max * 4));
  k_fill_f<<<64, 256>>>(x, size_t(prefill_rows) * k_max, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(prefill_rows) * 17408 * 4));  // (the head runs 16 rows at most: 16 x 248320 fits too)
  for (const BlockType& t : kBlockTypes) {
    if (only && std::string(only) != t.name) continue;
    const BlockLayout l = blocks_layout(t.dtype);
    for (const Shape& s : kBlockShapes) {
      const bool head = s.N > 100000;
      if (head && t.dtype != FLYX_DT_GGML_Q4_K && !only) continue;
      const size_t bytes = size_t(s.N) * s.K / l.values * (l.stride + 2 * l.scales);
      std::vector<BlockMat> w = block_copies(t, s);
      for (int cfg = -1; cfg < (configs ? kBlocksConfigCount : 0); ++cfg) {
        if (cfg < 0) std::printf("%-8s %-13s %6d x %5d  %5.1f MB", t.name, s.name, s.N, s.K, bytes / 1e6);
        else std::printf("    nt %d nw %-2d kw %d                          ", kBlocksConfigs[cfg].nt, kBlocksConfigs[cfg].nw, kBlocksConfigs[cfg].kw);
        for (int rows : {1, 4, 8, 16}) {
          blocks_stage(x, k_max, s.K, rows, L);
          size_t i = 0;
          bool fits = true;
          const double ms = time_ms(
              [&] {
                const BlockMat& m = w[i++ % w.size()];
                if (cfg < 0) gemm_blocks_staged(m, s.K, y, s.N, rows, false, L);
                else fits = gemm_blocks_cfg(cfg, m, s.K, y, s.N, rows, false, L);
              },
              30);
          if (fits) std::printf(" | r%-2d %7.0f us %4.0f GB/s", rows, ms * 1e3, bytes / (ms * 1e6));
          else std::printf(" | r%-2d       no room     ", rows);
        }
        if (cfg < 0) {  // rounds with inputs in 8 bits (FLYX_ACT_Q8): GB/s of the dp4a kernel / the tensor cores'
                        // with the rows in the MMA's first operand / with the columns there
          std::printf(" | in 8 bits, dp4a / mma / cols");
          for (int rows : {1, 2, 4, 8, 16}) {
            blocks_stage(x, k_max, s.K, rows, L, true);
            std::printf(" r%-2d", rows);
            for (int kernel : {0, 1, 2}) {
              size_t i = 0;
              const double ms = time_ms(
                  [&] {
                    BlockMat b = w[i++ % w.size()];
                    b.q8 = true;
                    gemm_blocks_round_q8_kernel(kernel, b, s.K, y, s.N, rows, false, L);
                  },
                  30);
              std::printf("%s%4.0f", kernel ? " / " : " ", bytes / (ms * 1e6));
            }
          }
        }
        if (cfg < 0 && !head) {  // the prefill kernel: TFLOPS of 2 M N K
          blocks_stage(x, k_max, s.K, prefill_rows, L);
          size_t i = 0;
          const double ms = time_ms([&] { gemm_blocks_staged(w[i++ % w.size()], s.K, y, s.N, prefill_rows, false, L); }, 10);
          std::printf(" | r%d %6.2f ms %5.1f TFLOPS", prefill_rows, ms, 2.0 * prefill_rows * s.N * s.K / (ms * 1e9));
          blocks_stage(x, k_max, s.K, prefill_rows, L, true);  // the same rows in 8 bits (FLYX_ACT_Q8)
          const double ms8 = time_ms([&] {
            BlockMat b = w[i++ % w.size()];
            b.q8 = true;
            gemm_blocks_staged(b, s.K, y, s.N, prefill_rows, false, L);
          }, 10);
          std::printf(" | in 8 bits %6.2f ms %5.1f TOPS", ms8, 2.0 * prefill_rows * s.N * s.K / (ms8 * 1e9));
          if (const int runs = gemm_blocks_q8_runs(g_bench_opts.tuning, s.N, s.K); runs > 1) {  // in turn / side by side
            std::printf(" | %d runs", runs);
            for (int spread : {0, 1}) {
              const double msr = time_ms([&] {
                BlockMat b = w[i++ % w.size()];
                b.q8 = true;
                gemm_blocks_q8_cfg(gemm_blocks_q8_default(g_bench_opts.tuning, t.dtype, s.N, prefill_rows), b, s.K, y,
                                   s.N, prefill_rows, false, L, spread);
              }, 10);
              std::printf("%s%.3f ms", spread ? " / " : " ", msr);
            }
          }
          for (int c = 0; configs && c < kBlocksQ8ConfigCount; ++c) {
            const double msc = time_ms([&] {
              BlockMat b = w[i++ % w.size()];
              b.q8 = true;
              gemm_blocks_q8_cfg(c, b, s.K, y, s.N, prefill_rows, false, L);
            }, 10);
            std::printf(" bn%d/qk%d/bm%d %.3f", kBlocksQ8Configs[c].bn, kBlocksQ8Configs[c].qk, kBlocksQ8Configs[c].bm,
                        msc);
          }
        }
        std::printf("\n");
      }
      free_copies(w);
    }
  }
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// The prefill GEMM with inputs in 8 bits on the layers above (type T, else IQ2_XXS): every configuration with K in
// 1, 2, 4, 8 and 16 runs, in turn / side by side, at passes of 32, 64, 128 and 512 rows; ms a GEMM.  The numbers behind
// variants' blocks_q8 and blocks_q8_runs: runs other than the table's give other bits, and are only timed here.
// table_only: each configuration with the table's runs, run as the launch chooses (the numbers behind blocks_q8).
void bench_q8runs(const char* only, bool table_only) {
  header();
  const int k_max = 17408, max_rows = 512;
  void* mem = nullptr;
  const size_t bytes = scratch_bytes(max_rows, k_max);
  CK(cudaMalloc(&mem, bytes));
  const Scratch scratch = scratch_in(mem, bytes, max_rows, k_max);
  const Launch L{0, &scratch, &g_bench_opts};
  float *x, *y;
  CK(cudaMalloc(&x, size_t(max_rows) * k_max * 4));
  k_fill_f<<<64, 256>>>(x, size_t(max_rows) * k_max, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(max_rows) * 17408 * 4));
  std::printf("ms a GEMM; runs R: in turn/side by side (/= the scratch cannot hold the parts: in turn);\n"
              "* the defaults' configuration, [R] the table's runs\n");
  for (const BlockType& t : kBlockTypes) {
    if (only ? std::string(only) != t.name : t.dtype != FLYX_DT_GGML_IQ2_XXS) continue;
    for (const Shape& s : kBlockShapes) {
      if (s.N > 100000) continue;  // the head runs as rounds
      std::vector<BlockMat> w = block_copies(t, s);
      size_t i = 0;
      const int table = gemm_blocks_q8_runs(g_bench_opts.tuning, s.N, s.K), windows = (s.K + 255) / 256;
      for (int rows : {32, 64, 128, 512}) {
        blocks_stage(x, k_max, s.K, rows, L, true);
        for (int c = 0; c < kBlocksQ8ConfigCount; ++c) {
          std::printf("%-8s %-13s %6d x %5d r%-4d bn%-3d qk%-3d bm%-3d%s", t.name, s.name, s.N, s.K, rows,
                      kBlocksQ8Configs[c].bn, kBlocksQ8Configs[c].qk, kBlocksQ8Configs[c].bm,
                      c == gemm_blocks_q8_default(g_bench_opts.tuning, t.dtype, s.N, rows) ? "*" : " ");
          if (table_only) {
            const double ms = time_ms([&] {
              BlockMat b = w[i++ % w.size()];
              b.q8 = true;
              gemm_blocks_q8_cfg(c, b, s.K, y, s.N, rows, false, L);
            }, 10);
            std::printf(" | the table's %d runs %.3f\n", table, ms);
            continue;
          }
          for (int runs : {1, 2, 4, 8, 16}) {
            if (runs > windows) break;
            std::printf(" |%s%d%s", runs == table ? "[" : " ", runs, runs == table ? "]" : " ");
            for (int spread : {0, 1}) {
              if (runs == 1 && spread) break;
              if (spread && size_t(runs) * rows * s.N > scratch.q8_parts_cap) {
                std::printf("/=    ");
                break;
              }
              const double ms = time_ms([&] {
                BlockMat b = w[i++ % w.size()];
                b.q8 = true;
                gemm_blocks_q8_cfg(c, b, s.K, y, s.N, rows, false, L, spread, runs);
              }, 10);
              std::printf("%s%.3f", spread ? "/" : " ", ms);
            }
          }
          std::printf("\n");
        }
      }
      free_copies(w);
    }
  }
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// Rounds with inputs in 8 bits on the layers above (type T, else every type): GB/s of every compiled configuration of
// the dp4a kernel (variants blocks_round: columns a warp x groups ahead, 0 by the type's unit) whose kernel holds the
// round's 1, 2, 4, 6 or 8 rows (and the kernel of 2 rows for 1 row: a round of 1 row can run it), and of the two
// tensor-core kernels (mma: the rows in the MMA's first operand, cols: the columns there); * the defaults'.
void bench_rounds(const char* only) {
  header();
  const int k_max = 17408, max_rows = 16;
  void* mem = nullptr;
  const size_t bytes = scratch_bytes(max_rows, k_max);
  CK(cudaMalloc(&mem, bytes));
  const Scratch scratch = scratch_in(mem, bytes, max_rows, k_max);
  const Launch L{0, &scratch, &g_bench_opts};
  float *x, *y;
  CK(cudaMalloc(&x, size_t(max_rows) * k_max * 4));
  k_fill_f<<<64, 256>>>(x, size_t(max_rows) * k_max, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(max_rows) * 248320 * 4));
  std::printf("GB/s of the weights a round; rRxCxU: the kernel of R rows, C columns a warp, U groups ahead (0: by the "
              "type's unit); * the default\n");
  for (const BlockType& t : kBlockTypes) {
    if (only && std::string(only) != t.name) continue;
    const BlockLayout l = blocks_layout(t.dtype);
    for (const Shape& s : kBlockShapes) {
      const bool head_type = t.dtype == FLYX_DT_GGML_Q4_K || t.dtype == FLYX_DT_GGML_Q6_K;
      if (s.N > 100000 && !head_type && !only) continue;  // the head: the types files give it
      const size_t wbytes = size_t(s.N) * s.K / l.values * (l.stride + 2 * l.scales);
      std::vector<BlockMat> w = block_copies(t, s);
      for (int rows : {1, 2, 4, 6, 8}) {
        blocks_stage(x, k_max, s.K, rows, L, true);
        std::printf("%-8s %-13s %6d x %5d r%d", t.name, s.name, s.N, s.K, rows);
        const int def_kernel = gemm_blocks_round_default_kernel(g_bench_opts.tuning, t.dtype, s.N, rows);
        const int def = def_kernel == 0 ? gemm_blocks_round_default(g_bench_opts.tuning, t.dtype, s.N, rows) : -1;
        const int held = rows <= 1 ? 1 : rows <= 2 ? 2 : rows <= 4 ? 4 : 8;
        // the candidates: dp4a configurations (>= 0) and the tensor-core kernels (-1 mma, -2 cols, -3 split)
        std::vector<int> cands;
        for (int c = 0; c < kBlocksRoundConfigCount; ++c)
          if (kBlocksRoundConfigs[c].rows == held || (rows == 1 && kBlocksRoundConfigs[c].rows == 2)) cands.push_back(c);
        cands.push_back(-1);
        cands.push_back(-2);
        cands.push_back(-3);
        if (rows <= 8) cands.push_back(-4);
        size_t i = 0;
        auto timed = [&](int c, int reps) {
          return time_ms(
              [&] {
                BlockMat b = w[i++ % w.size()];
                b.q8 = true;
                if (c >= 0) gemm_blocks_round_q8_cfg(c, b, s.K, y, s.N, rows, false, L);
                else gemm_blocks_round_q8_kernel(-c, b, s.K, y, s.N, rows, false, L);
              },
              reps);
        };
        // The clocks settle first; then every candidate twice, in order and in reverse, the faster of the two.
        timed(def_kernel == 0 ? def : -def_kernel, 200);
        std::vector<double> best(cands.size(), 1e30);
        for (int pass = 0; pass < 2; ++pass)
          for (size_t j = 0; j < cands.size(); ++j) {
            const size_t k = pass ? cands.size() - 1 - j : j;
            best[k] = std::min(best[k], timed(cands[k], 100));
          }
        for (size_t k = 0; k < cands.size(); ++k) {
          const int c = cands[k];
          const double gbs = wbytes / (best[k] * 1e6);
          if (c >= 0) {
            const BlocksRoundConfig& cf = kBlocksRoundConfigs[c];
            std::printf(" | r%dx%dx%d%s%s%s %4.0f", cf.rows, cf.columns, cf.ahead,
                        cf.staged == 2 ? (cf.warps == 16 ? "w16" : "w") : cf.staged ? (cf.warps == 16 ? "s16" : "s") : "", cf.parts > 1 ? (cf.parts == 2 ? "p2" : "p4") : "",
                        def_kernel == 0 && c == def ? "*" : " ", gbs);
          } else {
            std::printf(" | %s%s %4.0f", c == -1 ? "mma" : c == -2 ? "cols" : c == -3 ? "split" : "splitc", def_kernel == -c ? "*" : " ", gbs);
          }
        }
        std::printf("\n");
      }
      free_copies(w);
    }
  }
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// One round on one layer, for a profiler: cuda_bench round TYPE LAYER|NxK ROWS [KERNEL [CFG]]
// LAYER an index into kBlockShapes.  KERNEL -1 the rules' (the default), 0 dp4a, 1 the rows in the MMA's first operand,
// 2 the columns there, 3 as 1 with the streams split among blocks, 4 as 2 with the same (up to 8 rows), 5 the streams
// split among a block's warps (the types it takes; others: 3).  CFG the dp4a configuration (-1 the rules').
// us and GB/s of 20 launches after 23 to settle; then one more on the first copy of the weights, whose outputs' FNV-1a
// hash it prints: a profiler that replaces that launch can check it gave the same bits.
// ROWS 17 to 48: a wide round's rows (Launch::round_rows, no KERNEL or CFG), 16 rows a launch (option round_wide=16),
// then the rows a launch takes (round_wide=32), each with its checksum (the same bits).
void bench_round(int argc, char** argv) {
  const BlockType* t = nullptr;
  for (const BlockType& b : kBlockTypes)
    if (argc > 2 && std::string(argv[2]) == b.name) t = &b;
  Shape s{"NxK", 0, 0};
  if (argc > 3 && std::sscanf(argv[3], "%dx%d", &s.N, &s.K) != 2) {
    const int layer = std::atoi(argv[3]);
    if (layer >= 0 && layer < int(std::size(kBlockShapes))) s = kBlockShapes[layer];
  }
  const int rows = argc > 4 ? std::atoi(argv[4]) : 0;
  const int kernel = argc > 5 ? std::atoi(argv[5]) : -1, cfg = argc > 6 ? std::atoi(argv[6]) : -1;
  const bool wide = rows > 16;  // a wide round's rows
  if (!t || s.N < 1 || s.K < 256 || s.K % 256 || rows < 1 || rows > kWideBenchRows || kernel > 5 ||
      cfg >= kBlocksRoundConfigCount || (cfg >= 0 && rows > kBlocksRoundConfigs[cfg].rows) ||
      (wide && (kernel >= 0 || cfg >= 0))) {
    std::printf("usage: cuda_bench round TYPE LAYER|NxK ROWS [KERNEL [CFG]]  (ROWS 1..16, at most CFG's, or a wide "
                "round's 17..%d; K %% 256 == 0)\n", kWideBenchRows);
    std::exit(2);
  }
  header();
  const int k_max = s.K, max_rows = kWideBenchRows;  // the scratch for the shape asked, any N x K
  void* mem = nullptr;
  const Scratch scratch = round_scratch(size_t(max_rows) * s.K, k_max, &mem);
  const Launch L{0, &scratch, &g_bench_opts};
  float *x, *y;
  CK(cudaMalloc(&x, size_t(max_rows) * k_max * 4));
  k_fill_f<<<64, 256>>>(x, size_t(max_rows) * k_max, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(max_rows) * s.N * 4));
  // A wide round's launches: 16 rows each, or as many as a launch takes.
  KernelOptions strips = g_bench_opts, at_once = g_bench_opts;
  strips.round_wide = 16;
  at_once.round_wide = kRoundWideRows;
  Launch LS{0, &scratch, &strips}, LW{0, &scratch, &at_once};
  LS.round_rows = LW.round_rows = true;
  blocks_stage(x, k_max, s.K, rows, wide ? LW : L, true);
  const BlockLayout l = blocks_layout(t->dtype);
  const size_t wbytes = size_t(s.N) * s.K / l.values * (l.stride + 2 * l.scales);
  std::vector<BlockMat> w = block_copies(*t, s);
  auto timed = [&](const Launch& on, const char* how) {
    size_t i = 0;
    auto run = [&] {
      BlockMat b = w[i++ % w.size()];
      b.q8 = true;
      if (cfg >= 0) gemm_blocks_round_q8_cfg(cfg, b, s.K, y, s.N, rows, false, on);
      else if (kernel >= 0) gemm_blocks_round_q8_kernel(kernel, b, s.K, y, s.N, rows, false, on);
      else gemm_blocks_staged(b, s.K, y, s.N, rows, false, on);
    };
    for (int k = 0; k < 20; ++k) run();
    const double ms = time_ms(run, 20);
    if (how)
      std::printf("%s %s %d x %d, %d rows, %s: %.1f us, %.0f GB/s\n", t->name, s.name, s.N, s.K, rows, how, ms * 1e3,
                  wbytes / (ms * 1e6));
    else
      std::printf("%s %s %d x %d, %d rows, kernel %d, configuration %d: %.1f us, %.0f GB/s\n", t->name, s.name, s.N,
                  s.K, rows, kernel, cfg, ms * 1e3, wbytes / (ms * 1e6));
    i = 0;
    run();
    std::vector<float> out(size_t(rows) * s.N);
    const size_t output_bytes = out.size() * sizeof(float);
    CK(cudaMemcpy(out.data(), y, output_bytes, cudaMemcpyDeviceToHost));
    if (!std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); })) {
      std::fprintf(stderr, "non-finite output in %s round benchmark\n", t->name);
      std::exit(2);
    }
    const auto* bytes_out = reinterpret_cast<const uint8_t*>(out.data());
    uint64_t hash = 14695981039346656037ull;
    for (size_t j = 0; j < output_bytes; ++j) hash = (hash ^ bytes_out[j]) * 1099511628211ull;
    std::printf("checksum %016llx\n", static_cast<unsigned long long>(hash));
  };
  if (wide) {
    timed(LS, "16 rows a launch");
    const std::string how = std::to_string(kRoundWideRows) + " rows a launch";
    timed(LW, how.c_str());
  } else {
    timed(L, nullptr);
  }
  free_copies(w);
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// gemm_q8_0_pass's tiles against the configuration the table's blocks_q8 rules give k_gemm_blocks_q8, by rows: the
// median of 7 timings in turns, us a GEMM, and whether the two gave the same bits.
void bench_passtiles(int argc, char** argv) {
  const BlockType* t = nullptr;
  for (const BlockType& b : kBlockTypes)
    if (argc > 2 && std::string(argv[2]) == b.name) t = &b;
  if (!t || argc < 4 ||
      (t->dtype != FLYX_DT_GGML_Q8_0 && t->dtype != FLYX_DT_GGML_Q5_0 && t->dtype != FLYX_DT_GGML_Q4_0 &&
       t->dtype != FLYX_DT_GGML_IQ4_NL)) {
    std::fprintf(stderr, "usage: cuda_bench passtiles Q8_0|Q5_0|Q4_0|IQ4_NL NxK...\n");
    std::exit(2);
  }
  header();
  const int max_rows = 8192;
  for (int a = 3; a < argc; ++a) {
    int N = 0, K = 0;
    const int whole = t->dtype == FLYX_DT_GGML_Q8_0 || t->dtype == FLYX_DT_GGML_Q4_0 ? 64 : 128;  // the kernel's K
    if (std::sscanf(argv[a], "%dx%d", &N, &K) != 2 || N < 1024 || K < 128 || K % whole) {
      std::fprintf(stderr, "passtiles: %s is no NxK of 1,024 columns or more and K a multiple of %d\n", argv[a], whole);
      std::exit(2);
    }
    void* mem = nullptr;
    const size_t bytes = scratch_bytes(max_rows, K);
    CK(cudaMalloc(&mem, bytes));
    const Scratch scratch = scratch_in(mem, bytes, max_rows, K);
    const Launch L{0, &scratch, &g_bench_opts};
    float *x, *y;
    CK(cudaMalloc(&x, size_t(max_rows) * K * 4));
    CK(cudaMalloc(&y, size_t(max_rows) * N * 4));
    k_fill_f<<<64, 256>>>(x, size_t(max_rows) * K, 7u, -1.f, 2.f);
    std::vector<BlockMat> w = block_copies(t->dtype, N, K);
    for (BlockMat& b : w) b.q8 = true;
    for (int rows : {24, 32, 64, 96, 128, 192, 256, 384, 512, 588, 1024, 2048, 4096, 8192}) {
      blocks_stage(x, K, K, rows, L, true);
      const int cfg = gemm_blocks_q8_default(g_bench_opts.tuning, t->dtype, N, rows);
      size_t i = 0;
      auto blocks = [&] { gemm_blocks_q8_cfg(cfg, w[i++ % w.size()], K, y, N, rows, false, L); };
      auto tiles = [&] { gemm_q8_0_pass(w[i++ % w.size()], K, y, N, rows, false, L); };
      std::vector<double> tb, tp;
      for (int n = 0; n < 7; ++n) tb.push_back(time_ms(blocks, 10)), tp.push_back(time_ms(tiles, 10));
      std::sort(tb.begin(), tb.end()), std::sort(tp.begin(), tp.end());
      auto result = [&](auto&& gemm) {
        i = 0;
        gemm();
        std::vector<uint8_t> out(size_t(rows) * N * 4);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out.data(), y, out.size(), cudaMemcpyDeviceToHost));
        return out;
      };
      const bool same = result(blocks) == result(tiles);
      std::printf("%-5s %6d x %5d r%-5d blocks_q8 %8.1f us, pass tiles %8.1f us (%+5.1f%%), %s bits\n", t->name, N, K,
                  rows, tb[3] * 1e3, tp[3] * 1e3, 100 * (tp[3] / tb[3] - 1), same ? "the same" : "OTHER");
    }
    free_copies(w);
    for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
  }
}

// The orders of gemm_q8_0_pass's tiles on one layer, by rows: the column tiles fastest (band 1), bands of 8 to 64
// tiles of rows, and the launcher's own choice (pass_band: by the weights' size and the device's L2); medians of 7
// timings in turns, us a GEMM, and whether every order gave the first one's bits.
void bench_passbands(int argc, char** argv) {
  const BlockType* t = nullptr;
  for (const BlockType& b : kBlockTypes)
    if (argc > 2 && std::string(argv[2]) == b.name) t = &b;
  if (!t || argc < 4 ||
      (t->dtype != FLYX_DT_GGML_Q8_0 && t->dtype != FLYX_DT_GGML_Q5_0 && t->dtype != FLYX_DT_GGML_Q4_0 &&
       t->dtype != FLYX_DT_GGML_IQ4_NL)) {
    std::fprintf(stderr, "usage: cuda_bench passbands Q8_0|Q5_0|Q4_0|IQ4_NL NxK...\n");
    std::exit(2);
  }
  header();
  const int max_rows = 8192;
  const int bands[] = {1, 8, 16, 32, 64, 0};  // 0: the launcher's
  for (int a = 3; a < argc; ++a) {
    int N = 0, K = 0;
    if (std::sscanf(argv[a], "%dx%d", &N, &K) != 2 || N < 1024 || K < 128 || K % 128) {
      std::fprintf(stderr, "passbands: %s is no NxK of 1,024 columns or more and K a multiple of 128\n", argv[a]);
      std::exit(2);
    }
    void* mem = nullptr;
    const size_t bytes = scratch_bytes(max_rows, K);
    CK(cudaMalloc(&mem, bytes));
    const Scratch scratch = scratch_in(mem, bytes, max_rows, K);
    const Launch L{0, &scratch, &g_bench_opts};
    float *x, *y;
    CK(cudaMalloc(&x, size_t(max_rows) * K * 4));
    CK(cudaMalloc(&y, size_t(max_rows) * N * 4));
    k_fill_f<<<64, 256>>>(x, size_t(max_rows) * K, 7u, -1.f, 2.f);
    std::vector<BlockMat> w = block_copies(t->dtype, N, K);
    for (BlockMat& b : w) b.q8 = true;
    const BlockLayout layout = blocks_layout(t->dtype);
    const size_t weights = size_t(N) * (K / layout.values) * layout.bytes;
    std::printf("%-5s %6d x %5d, weights %.1f MB; us a GEMM: columns fastest | bands of 8 | 16 | 32 | 64 | "
                "the launcher's\n",
                t->name, N, K, weights / 1e6);
    for (int rows : {1024, 2048, 4096, 8192}) {
      blocks_stage(x, K, K, rows, L, true);
      size_t i = 0;
      std::vector<double> ms[std::size(bands)];
      for (int n = 0; n < 7; ++n)
        for (size_t b = 0; b < std::size(bands); ++b)
          ms[b].push_back(time_ms(
              [&] { gemm_q8_0_pass(w[i++ % w.size()], K, y, N, rows, false, L, -1, 0, nullptr, bands[b]); }, 10));
      std::vector<uint8_t> first;
      bool same = true;
      for (const int band : bands) {
        gemm_q8_0_pass(w[0], K, y, N, rows, false, L, -1, 0, nullptr, band);
        std::vector<uint8_t> out(size_t(rows) * N * 4);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(out.data(), y, out.size(), cudaMemcpyDeviceToHost));
        if (first.empty()) first = std::move(out);
        else same = same && out == first;
      }
      std::printf("  r%-5d", rows);
      for (auto& m : ms) {
        std::sort(m.begin(), m.end());
        std::printf(" %9.1f", m[3] * 1e3);
      }
      std::printf("  %s bits\n", same ? "the same" : "OTHER");
    }
    free_copies(w);
    for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
  }
}

// Prefill blocks_q8 vs gemm_blocks_decode_once across row counts for any GGML block type and (N, K) shape:
// verifies bit-equivalence / max diff vs blocks_q8, prints decode-once workspace bytes, and computes the crossover
// row count (behind [[blocks_decode_once]] in per-GPU tables).
void bench_decode_once(int argc, char** argv) {
  auto usage = [] {
    std::fprintf(stderr,
                 "usage: cuda_bench decode_once [TYPE[,TYPE...]|all] [NxK|LAYER ...] "
                 "[--rows R1,R2,...] [--samples S] [--reps R]\n");
  };
  std::vector<int> rows_list{17, 32, 64, 96, 128, 192, 256, 384, 512, 1024, 2048};
  int samples = 7, reps = 10;
  std::vector<std::string> pos;
  for (int a = 2; a < argc; ++a) {
    const std::string arg = argv[a];
    if (arg == "-h" || arg == "--help") {
      usage();
      std::exit(0);
    }
    if (arg == "--rows") {
      if (a + 1 >= argc) {
        usage();
        std::exit(2);
      }
      rows_list = parse_rows_csv(argv[++a], 17, 16384, "decode_once");
    } else if (arg == "--samples") {
      if (a + 1 >= argc || (samples = std::atoi(argv[++a])) < 1) {
        std::fprintf(stderr, "decode_once: --samples requires an integer >= 1\n");
        std::exit(2);
      }
    } else if (arg == "--reps") {
      if (a + 1 >= argc || (reps = std::atoi(argv[++a])) < 1) {
        std::fprintf(stderr, "decode_once: --reps requires an integer >= 1\n");
        std::exit(2);
      }
    } else if (arg.rfind("--", 0) == 0) {
      std::fprintf(stderr, "decode_once: unknown option \"%s\"\n", arg.c_str());
      usage();
      std::exit(2);
    } else {
      pos.push_back(arg);
    }
  }
  std::sort(rows_list.begin(), rows_list.end());
  rows_list.erase(std::unique(rows_list.begin(), rows_list.end()), rows_list.end());

  const std::string type_arg = pos.empty() ? "all" : pos[0];
  std::vector<const BlockType*> types;
  if (type_arg == "all") {
    for (const BlockType& b : kBlockTypes)
      if (gemm_blocks_decode_once_supported(b.dtype, 256)) types.push_back(&b);
  } else {
    for (const std::string& tok : split_csv(type_arg)) {
      const BlockType* found = nullptr;
      for (const BlockType& b : kBlockTypes)
        if (tok == b.name) found = &b;
      if (!found) {
        std::fprintf(stderr, "decode_once: unknown GGML block type \"%s\"\n", tok.c_str());
        std::exit(2);
      }
      types.push_back(found);
    }
    if (types.empty()) {
      usage();
      std::exit(2);
    }
  }

  struct NamedShape {
    std::string name;
    int N, K;
  };
  std::vector<NamedShape> shapes;
  if (pos.size() > 1) {
    for (size_t k = 1; k < pos.size(); ++k) {
      const std::string& arg = pos[k];
      int N = 0, K = 0;
      if (std::sscanf(arg.c_str(), "%dx%d", &N, &K) == 2) {
        if (N < 1 || K < 32 || K % 32 != 0) {
          std::fprintf(stderr, "decode_once: invalid shape \"%s\" (expected NxK with N>=1, K%%32==0)\n", arg.c_str());
          std::exit(2);
        }
        shapes.push_back({arg, N, K});
      } else {
        char* end = nullptr;
        const long layer = std::strtol(arg.c_str(), &end, 10);
        if (!end || *end != '\0' || layer < 0 || layer >= long(std::size(kBlockShapes))) {
          std::fprintf(stderr, "decode_once: invalid shape or layer index \"%s\"\n", arg.c_str());
          std::exit(2);
        }
        const Shape& ks = kBlockShapes[size_t(layer)];
        shapes.push_back({ks.name, ks.N, ks.K});
      }
    }
  } else {
    const Shape defaults[] = {
        {"27b gate|up", 34816, 5120}, {"27b gate/up", 17408, 5120}, {"27b down", 5120, 17408},
        {"27b attn q", 12288, 5120},  {"27b gdn qkv", 10240, 5120}, {"27b gdn z", 6144, 5120},
        {"27b gdn out", 5120, 6144},  {"27b attn k", 1024, 5120},   {"4b gate/up", 9216, 2560},
        {"4b down", 2560, 9216},
    };
    for (const Shape& ks : defaults) shapes.push_back({ks.name, ks.N, ks.K});
  }

  header();
  blocks_init();
  std::printf("blocks_q8 vs gemm_blocks_decode_once: median of %d interleaved samples (%d reps each), "
              "rotating weight copies (>512 MiB)\n",
              samples, reps);
  const int max_rows = rows_list.back();
  int failures = 0;

  for (const BlockType* t : types) {
    const BlockLayout layout = blocks_layout(t->dtype);
    for (const NamedShape& s : shapes) {
      if (s.K % layout.values != 0) {
        std::printf("\n== %-7s %-12s %6d x %-5d  skipped: K=%d is not a multiple of block size %d ==\n", t->name,
                    s.name.c_str(), s.N, s.K, s.K, layout.values);
        continue;
      }
      const bool supported = gemm_blocks_decode_once_supported(t->dtype, s.K);
      const size_t codes_bytes = supported ? gemm_blocks_decode_once_codes_bytes(t->dtype, s.N, s.K) : 0;
      const size_t scales_bytes = supported ? gemm_blocks_decode_once_scales_bytes(t->dtype, s.N, s.K) : 0;
      const size_t work_bytes = codes_bytes + scales_bytes;
      const int runs = gemm_blocks_q8_runs(g_bench_opts.tuning, s.N, s.K);
      const int min_rows = supported ? gemm_blocks_decode_once_min_rows(g_bench_opts.tuning, t->dtype, s.N, s.K)
                                     : std::numeric_limits<int>::max();
      const std::string min_str =
          min_rows == std::numeric_limits<int>::max() ? "off" : std::to_string(min_rows);
      if (supported) {
        std::printf("\n== %-7s %-12s %6d x %-5d  runs=%d  table_min=%s  "
                    "workspace=%zu B (%.2f MiB: codes %zu B + scales %zu B) ==\n"
                    "  rows     q8_us     do_us  speedup  q8_TOPS  do_TOPS  bit_diffs    max_diff  checksum          "
                    "check\n",
                    t->name, s.name.c_str(), s.N, s.K, runs, min_str.c_str(), work_bytes,
                    double(work_bytes) / (1024.0 * 1024.0), codes_bytes, scales_bytes);
      } else {
        std::printf("\n== %-7s %-12s %6d x %-5d  runs=%d  decode_once unsupported "
                    "(requires MINS=0, kValues=256, K%%256==0; timing blocks_q8 only) ==\n"
                    "  rows     q8_us  q8_TOPS  checksum          check\n",
                    t->name, s.name.c_str(), s.N, s.K, runs);
      }

      void* sc_mem = nullptr;
      const size_t sc_bytes = scratch_bytes(max_rows, s.K);
      CK(cudaMalloc(&sc_mem, sc_bytes));
      Scratch scratch = scratch_in(sc_mem, sc_bytes, max_rows, s.K);
      int8_t* w_q8 = nullptr;
      float* w_sc = nullptr;
      if (supported) {
        CK(cudaMalloc(&w_q8, codes_bytes));
        CK(cudaMalloc(&w_sc, scales_bytes));
        scratch.w_stage_q8 = w_q8;
        scratch.w_stage_scale = w_sc;
        scratch.w_stage_q8_cap = codes_bytes;
        scratch.w_stage_scale_cap = scales_bytes;
      }
      const Launch L{0, &scratch, &g_bench_opts};
      float *x = nullptr, *y = nullptr;
      CK(cudaMalloc(&x, size_t(max_rows) * size_t(s.K) * sizeof(float)));
      CK(cudaMalloc(&y, size_t(max_rows) * size_t(s.N) * sizeof(float)));
      k_fill_f<<<64, 256>>>(x, size_t(max_rows) * size_t(s.K), 7u, -1.f, 2.f);
      std::vector<BlockMat> w = block_copies(t->dtype, s.N, s.K);
      for (BlockMat& b : w) b.q8 = true;

      struct RowOutcome {
        int rows;
        bool do_faster;
      };
      std::vector<RowOutcome> outcomes;
      for (int rows : rows_list) {
        blocks_stage(x, s.K, s.K, rows, L, true);
        const int cfg = gemm_blocks_q8_default(g_bench_opts.tuning, t->dtype, s.N, rows);
        size_t idx = 0;
        auto run_q8 = [&] { gemm_blocks_q8_cfg(cfg, w[idx++ % w.size()], s.K, y, s.N, rows, false, L); };
        auto capture_copy0 = [&](auto&& fn, std::vector<float>& host_out) {
          const size_t n = size_t(rows) * size_t(s.N);
          CK(cudaMemset(y, 0xFF, n * sizeof(float)));
          idx = 0;
          fn();
          CK(cudaDeviceSynchronize());
          host_out.resize(n);
          CK(cudaMemcpy(host_out.data(), y, n * sizeof(float), cudaMemcpyDeviceToHost));
        };

        std::vector<float> ref;
        capture_copy0(run_q8, ref);
        const double ops = 2.0 * double(rows) * double(s.N) * double(s.K);

        if (!supported) {
          bool finite = true;
          for (float v : ref)
            if (!std::isfinite(v)) {
              finite = false;
              break;
            }
          if (!finite) ++failures;
          const uint64_t ref_hash = fnv1a_bytes(ref.data(), ref.size() * sizeof(float));
          std::vector<double> t_q8;
          t_q8.reserve(size_t(samples));
          for (int k = 0; k < samples; ++k) t_q8.push_back(time_ms(run_q8, reps));
          std::sort(t_q8.begin(), t_q8.end());
          const double q8_ms = t_q8[size_t(samples / 2)];
          std::printf("%6d %9.1f %8.2f  %016llx  %s\n", rows, q8_ms * 1e3, ops / (q8_ms * 1e9),
                      static_cast<unsigned long long>(ref_hash), finite ? "ok" : "NAN/INF");
          std::fflush(stdout);
          continue;
        }

        auto run_do = [&] { gemm_blocks_decode_once(w[idx++ % w.size()], s.K, y, s.N, rows, false, L); };
        std::vector<float> got;
        capture_copy0(run_do, got);
        size_t bit_diffs = 0, non_finite = 0;
        float max_diff = 0.f;
        for (size_t k = 0; k < ref.size(); ++k) {
          if (!std::isfinite(ref[k]) || !std::isfinite(got[k])) ++non_finite;
          uint32_t a_bits = 0, b_bits = 0;
          std::memcpy(&a_bits, &ref[k], sizeof(uint32_t));
          std::memcpy(&b_bits, &got[k], sizeof(uint32_t));
          if (a_bits != b_bits) {
            ++bit_diffs;
            const float d = std::fabs(ref[k] - got[k]);
            if (d > max_diff) max_diff = d;
          }
        }
        const uint64_t got_hash = fnv1a_bytes(got.data(), got.size() * sizeof(float));
        const char* status = non_finite ? "NAN/INF" : (bit_diffs ? "DIFF!" : "ok");
        if (bit_diffs > 0 || non_finite > 0) ++failures;

        std::vector<double> t_q8, t_do;
        t_q8.reserve(size_t(samples));
        t_do.reserve(size_t(samples));
        for (int k = 0; k < samples; ++k) {
          if ((k & 1) == 0) {
            t_q8.push_back(time_ms(run_q8, reps));
            t_do.push_back(time_ms(run_do, reps));
          } else {
            t_do.push_back(time_ms(run_do, reps));
            t_q8.push_back(time_ms(run_q8, reps));
          }
        }
        std::sort(t_q8.begin(), t_q8.end());
        std::sort(t_do.begin(), t_do.end());
        const double q8_ms = t_q8[size_t(samples / 2)];
        const double do_ms = t_do[size_t(samples / 2)];
        const double speedup = q8_ms / do_ms;
        outcomes.push_back({rows, do_ms < q8_ms});
        std::printf("%6d %9.1f %9.1f %7.3fx %8.2f %8.2f %10zu %11.3e  %016llx  %s\n", rows, q8_ms * 1e3, do_ms * 1e3,
                    speedup, ops / (q8_ms * 1e9), ops / (do_ms * 1e9), bit_diffs, double(max_diff),
                    static_cast<unsigned long long>(got_hash), status);
        std::fflush(stdout);
      }

      if (supported && !outcomes.empty()) {
        int first_win = -1, last_lose = -1, stable_win = -1;
        for (const RowOutcome& o : outcomes) {
          if (o.do_faster && first_win < 0) first_win = o.rows;
          if (!o.do_faster) last_lose = o.rows;
        }
        for (size_t k = 0; k < outcomes.size(); ++k) {
          bool all_win = true;
          for (size_t j = k; j < outcomes.size(); ++j)
            if (!outcomes[j].do_faster) {
              all_win = false;
              break;
            }
          if (all_win) {
            stable_win = outcomes[k].rows;
            break;
          }
        }
        const std::string fw_str = first_win < 0 ? "none" : std::to_string(first_win);
        const std::string ll_str = last_lose < 0 ? "none" : std::to_string(last_lose);
        if (stable_win < 0) {
          std::printf("  crossover: none (decode_once slower at max sampled rows %d; first_win=%s, table_min=%s)\n",
                      outcomes.back().rows, fw_str.c_str(), min_str.c_str());
        } else {
          std::printf("  crossover: stable_win >= %d (first_win=%s, last_lose=%s, table_min=%s)\n", stable_win,
                      fw_str.c_str(), ll_str.c_str(), min_str.c_str());
        }
        std::fflush(stdout);
      }

      free_copies(w);
      CK(cudaFree(x));
      CK(cudaFree(y));
      CK(cudaFree(sc_mem));
      if (w_q8) CK(cudaFree(w_q8));
      if (w_sc) CK(cudaFree(w_sc));
    }
  }
  if (failures > 0) {
    std::fprintf(stderr, "decode_once: %d bit-equivalence/finiteness failure(s) detected\n", failures);
    std::exit(1);
  }
}

// One prefill pass's GEMM on one layer with inputs in 8 bits, for a profiler: cuda_bench pass TYPE LAYER|NxK ROWS
// (LAYER as for `round`, ROWS 17..8192): 10 runs to settle, 10 timed (ms and int8 TOPS of 2 M N K), then one more on
// the first copy of the weights whose outputs' FNV-1a hash it prints, as `round` does.
void bench_pass(int argc, char** argv) {
  const BlockType* t = nullptr;
  for (const BlockType& b : kBlockTypes)
    if (argc > 2 && std::string(argv[2]) == b.name) t = &b;
  Shape s{"NxK", 0, 0};
  if (argc > 3 && std::sscanf(argv[3], "%dx%d", &s.N, &s.K) != 2) {
    const int layer = std::atoi(argv[3]);
    if (layer >= 0 && layer < int(std::size(kBlockShapes))) s = kBlockShapes[layer];
  }
  const int rows = argc > 4 ? std::atoi(argv[4]) : 0;
  if (!t || s.N < 1 || s.K < 256 || s.K % 256 || rows < 17 || rows > 8192) {
    std::printf("usage: cuda_bench pass TYPE LAYER|NxK ROWS  (ROWS 17..8192; K %% 256 == 0)\n");
    std::exit(2);
  }
  header();
  void* mem = nullptr;
  const size_t bytes = scratch_bytes(rows, s.K);
  CK(cudaMalloc(&mem, bytes));
  const Scratch scratch = scratch_in(mem, bytes, rows, s.K);
  const Launch L{0, &scratch, &g_bench_opts};
  float *x, *y;
  CK(cudaMalloc(&x, size_t(rows) * s.K * 4));
  k_fill_f<<<64, 256>>>(x, size_t(rows) * s.K, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(rows) * s.N * 4));
  blocks_stage(x, s.K, s.K, rows, L, true);
  std::vector<BlockMat> w = block_copies(*t, s);
  size_t i = 0;
  auto run = [&] {
    BlockMat b = w[i++ % w.size()];
    b.q8 = true;
    gemm_blocks_staged(b, s.K, y, s.N, rows, false, L);
  };
  for (int k = 0; k < 10; ++k) run();
  const double ms = time_ms(run, 10);
  std::printf("%s %s %d x %d, %d rows: %.3f ms, %.1f TOPS\n", t->name, s.name, s.N, s.K, rows, ms,
              2.0 * rows * s.N * s.K / (ms * 1e9));
  i = 0;
  run();
  std::vector<uint8_t> out(size_t(rows) * s.N * 4);
  CK(cudaMemcpy(out.data(), y, out.size(), cudaMemcpyDeviceToHost));
  uint64_t hash = 14695981039346656037ull;
  for (uint8_t b : out) hash = (hash ^ b) * 1099511628211ull;
  std::printf("checksum %016llx\n", static_cast<unsigned long long>(hash));
  free_copies(w);
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

// A round's MLP gate|up GEMM and its SwiGLU in 8 bits: cuda_bench glu GATE[:UP] I K ROWS.  us for the GEMM alone, the
// GEMM and swiglu_split, and the GEMM writing the SwiGLU itself (Launch::glu), whose 8-bit rows it checks against
// swiglu_split's, bit for bit.  UP: the up projection's own type (a launch each), else one run of 2 I columns.
void bench_glu(int argc, char** argv) {
  const BlockType *tg = nullptr, *tu = nullptr;
  const std::string types = argc > 2 ? argv[2] : "";
  const size_t colon = types.find(':');
  for (const BlockType& b : kBlockTypes) {
    if (types.substr(0, colon) == b.name) tg = &b;
    if (colon != std::string::npos && types.substr(colon + 1) == b.name) tu = &b;
  }
  const int I = argc > 3 ? std::atoi(argv[3]) : 0, K = argc > 4 ? std::atoi(argv[4]) : 0;
  const int rows = argc > 5 ? std::atoi(argv[5]) : 1;
  if (!tg || (colon != std::string::npos && !tu) || I < 64 || I % 64 || K < 256 || K % 256 || rows < 1 ||
      rows > 16) {
    std::printf("usage: cuda_bench glu GATE[:UP] I K ROWS  (I %% 64 == 0, K %% 256 == 0, ROWS 1..16)\n");
    std::exit(2);
  }
  header();
  // The round's rows in 8 bits (K values each) and its SwiGLU's (I each): the scratch grows to the wider.
  if (!bench_scratch_reserve(rows, std::max(I, K))) std::exit(2);
  const Launch L{0, &g_bench_scratch, &g_bench_opts};
  const Scratch& sc = g_bench_scratch;
  float *x, *y;
  CK(cudaMalloc(&x, size_t(rows) * K * 4));
  k_fill_f<<<64, 256>>>(x, size_t(rows) * K, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(rows) * 2 * I * 4));
  const int n = tu ? 2 : 1;
  std::vector<std::vector<BlockMat>> w(static_cast<size_t>(n));  // copies of each run, more than L2 holds
  const BlockType* ts[2] = {tg, tu};
  for (int r = 0; r < n; ++r) w[size_t(r)] = block_copies(*ts[r], Shape{"glu", n == 1 ? 2 * I : I, K});
  size_t i = 0;
  auto runs = [&] {
    std::vector<BlockMat> W;
    for (int r = 0; r < n; ++r) {
      BlockMat b = w[size_t(r)][i % w[size_t(r)].size()];
      b.q8 = true;
      W.push_back(b);
    }
    ++i;
    return W;
  };
  const RoundGlu glu{y, 2 * I, I};
  Launch fused = L;
  fused.glu = &glu;
  {  // the engine takes it at one row (gemm_blocks_round_glu_takes); the kernel, wherever the rules give a
     // configuration compiled with it
    const std::vector<BlockMat> W = runs();
    for (const BlockMat& b : W) {
      const int tuning = g_bench_opts.tuning;
      const BlocksRoundConfig& c = kBlocksRoundConfigs[std::max(0, gemm_blocks_round_default(tuning, b.dtype, b.rows,
                                                                                             rows))];
      if (gemm_blocks_round_default_kernel(tuning, b.dtype, b.rows, rows) != 0 || c.rows > 4 || c.parts != 1 ||
          c.staged == 2 || (n == 2 && I <= 2048)) {
        std::printf("the rules do not run this GEMM in a dp4a configuration compiled with a SwiGLU\n");
        std::exit(1);
      }
    }
    if (!gemm_blocks_round_glu_takes(W.data(), n, rows, I, L)) std::printf("(the engine takes it at one row only)\n");
  }
  auto gemm = [&](const Launch& on) {
    blocks_stage(x, K, K, rows, L, true);
    const std::vector<BlockMat> W = runs();
    gemm_blocks_staged_runs(W.data(), n, K, y, 2 * I, rows, false, on);
  };
  auto staging = [&] { blocks_stage(x, K, K, rows, L, true); };
  auto alone = [&] { gemm(L); };
  auto apart = [&] {
    gemm(L);
    swiglu_split(y, 2 * I, I, rows, L, true);
  };
  auto together = [&] { gemm(fused); };
  for (int k = 0; k < 20; ++k) apart(), together();
  const double t_stage = time_ms(staging, 50), t_alone = time_ms(alone, 50) - t_stage,
               t_apart = time_ms(apart, 50) - t_stage, t_fused = time_ms(together, 50) - t_stage;
  std::printf("%s%s%s I %d K %d, %d rows: GEMM %.1f us, GEMM + swiglu %.1f us, fused %.1f us (%+.1f)\n", tg->name,
              tu ? ":" : "", tu ? tu->name : "", I, K, rows, t_alone * 1e3, t_apart * 1e3, t_fused * 1e3,
              (t_fused - t_apart) * 1e3);
  auto q8_bytes = [&](const int8_t* q, const float* d, const float* s) {
    std::vector<uint8_t> b(size_t(rows) * I + size_t(rows) * I / 32 * 4 + size_t(rows) * I / 16 * 4);
    CK(cudaMemcpy(b.data(), q, size_t(rows) * I, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data() + size_t(rows) * I, d, size_t(rows) * I / 32 * 4, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(b.data() + size_t(rows) * I * 9 / 8, s, size_t(rows) * I / 16 * 4, cudaMemcpyDeviceToHost));
    return b;
  };
  i = 0;
  apart();
  const std::vector<uint8_t> want = q8_bytes(sc.q8, sc.q8_scale, sc.q8_sums);
  i = 0;
  together();
  const bool same = q8_bytes(sc.q8_glu, sc.q8_glu_scale, sc.q8_glu_sums) == want;
  std::printf("%s: the fused SwiGLU's 8-bit rows are swiglu_split's\n", same ? "same bits" : "DIFFERENT");
  for (auto& c : w) free_copies(c);
  for (void* q : {(void*)x, (void*)y}) cudaFree(q);
  if (!same) std::exit(1);
}

// A stack of projections of one input (rows of different block types side by side) on the rows staged once, as the
// engine runs it (regions/linear.cpp gemm_packed: gemm_blocks_staged_runs): cuda_bench stack ROWS K TYPE:N [TYPE:N
// ...].  us for each run alone; for the stack a launch a run (KernelOptions::stacks off), what the runs after the
// first add to it against what their bytes take at the first run's rate (one launch for the whole stack could cost no
// less); and the stack as the engine runs it, with a run and the next in one launch where that pair is compiled,
// whose outputs it checks against the first's, bit for bit.
void bench_stack(int argc, char** argv) {
  struct Run {
    const BlockType* t = nullptr;
    int N = 0;
    std::vector<BlockMat> w;
    size_t bytes = 0;
  };
  const int rows = argc > 2 ? std::atoi(argv[2]) : 0, K = argc > 3 ? std::atoi(argv[3]) : 0;
  std::vector<Run> runs;
  bool ok = rows >= 1 && rows <= 16 && K >= 256 && K % 256 == 0 && argc > 4;
  long long columns = 0;  // the outputs' row: every run's columns side by side (an int stride)
  for (int a = 4; ok && a < argc; ++a) {
    const std::string arg = argv[a];
    const size_t colon = arg.find(':');
    Run r;
    for (const BlockType& b : kBlockTypes)
      if (colon != std::string::npos && arg.substr(0, colon) == b.name) r.t = &b;
    r.N = colon == std::string::npos ? 0 : std::atoi(arg.c_str() + colon + 1);
    columns += r.N;
    ok = r.t && r.N >= 1 && columns <= std::numeric_limits<int>::max();
    runs.push_back(std::move(r));
  }
  if (!ok) {
    std::printf("usage: cuda_bench stack ROWS K TYPE:N [TYPE:N ...]  (ROWS 1..16; K %% 256 == 0)\n");
    std::exit(2);
  }
  header();
  const int k_max = K, max_rows = 16;  // the scratch for the shape asked, any K
  void* mem = nullptr;
  const size_t bytes = scratch_bytes(max_rows, k_max);
  CK(cudaMalloc(&mem, bytes));
  const Scratch scratch = scratch_in(mem, bytes, max_rows, k_max);
  const Launch L{0, &scratch, &g_bench_opts};
  int ldy = 0;
  for (Run& r : runs) {
    const BlockLayout l = blocks_layout(r.t->dtype);
    r.bytes = size_t(r.N) * K / l.values * (l.stride + 2 * l.scales);
    r.w = block_copies(r.t->dtype, r.N, K);
    ldy += r.N;
  }
  float *x, *y;
  CK(cudaMalloc(&x, size_t(max_rows) * k_max * 4));
  k_fill_f<<<64, 256>>>(x, size_t(max_rows) * k_max, 7u, -1.f, 2.f);
  CK(cudaMalloc(&y, size_t(max_rows) * ldy * 4));
  blocks_stage(x, k_max, K, rows, L, true);
  size_t i = 0;
  auto one = [&](size_t r, int n0) {
    BlockMat b = runs[r].w[i % runs[r].w.size()];
    b.q8 = true;
    gemm_blocks_staged(b, K, y + n0, ldy, rows, false, L);
  };
  std::vector<BlockMat> mats(runs.size());
  auto engine = [&] {
    for (size_t r = 0; r < runs.size(); ++r) {
      mats[r] = runs[r].w[i % runs[r].w.size()];
      mats[r].q8 = true;
    }
    gemm_blocks_staged_runs(mats.data(), int(mats.size()), K, y, ldy, rows, false, L);
    ++i;
  };
  auto outputs = [&](bool stacks) {  // the first copies' outputs
    g_bench_opts.stacks = stacks;
    CK(cudaMemset(y, 0xFF, size_t(rows) * ldy * 4));
    i = 0;
    engine();
    std::vector<float> out(size_t(rows) * ldy);
    CK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
    return out;
  };
  const std::vector<float> apart = outputs(false), merged_out = outputs(true);
  const bool same = std::memcmp(apart.data(), merged_out.data(), apart.size() * 4) == 0;
  std::vector<double> alone;
  for (size_t r = 0; r < runs.size(); ++r) {
    auto run = [&] {
      one(r, 0);
      ++i;
    };
    for (int k = 0; k < 20; ++k) run();
    alone.push_back(time_ms(run, 40) * 1e3);
  }
  auto stack = [&] {
    int n0 = 0;
    for (size_t r = 0; r < runs.size(); ++r) {
      one(r, n0);
      n0 += runs[r].N;
    }
    ++i;
  };
  for (int k = 0; k < 20; ++k) stack();
  const double together = time_ms(stack, 40) * 1e3;
  g_bench_opts.stacks = true;
  for (int k = 0; k < 20; ++k) engine();
  const double merged = time_ms(engine, 40) * 1e3;
  size_t rest = 0;
  double sum = 0;
  for (size_t r = 0; r < runs.size(); ++r) {
    std::printf("  %s:%d alone %.2f us, %.0f GB/s\n", runs[r].t->name, runs[r].N, alone[r],
                runs[r].bytes / (alone[r] * 1e3));
    sum += alone[r];
    if (r) rest += runs[r].bytes;
  }
  const double at_first = rest / (runs[0].bytes / alone[0]);
  std::printf("stack, %d rows, K %d: %.2f us (alone, summed: %.2f); the runs after the first add %.2f us, their bytes "
              "at the first's rate %.2f; as the engine runs it %.2f us (%s bits)\n", rows, K, together, sum,
              together - alone[0], at_first, merged, same ? "the same" : "OTHER");
  for (Run& r : runs) free_copies(r.w);
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
  if (!same) std::exit(1);
}

// A group's runs in one round launch (gemm_blocks_round_group):
//   cuda_bench group TYPE K N:IN[,N:IN ...] [ROWS[,ROWS ...]]
// Run i: N columns on the rows of input IN, 0..2.  Per row count, us and GB/s of weights: a launch a run by each run's
// own rules, the group as the rules run it, every dp4a configuration that holds the rows, and the split kernels.
// Every launch's outputs are checked against a launch a run's (the same bits).
// ROWS 17 to 48: a wide round's rows, a launch a run and 16 rows against the rows a launch takes (option round_wide), a
// run and the group.
//   FLYX_BENCH_BUS=GBPS   also what the weights' bytes take at that rate plus a microsecond
//   FLYX_BENCH_L2=1       one set of weights, read from L2 (blocks_ahead), instead of more than L2 holds
void bench_group(int argc, char** argv) {
  const BlockType* t = nullptr;
  for (const BlockType& b : kBlockTypes)
    if (argc > 2 && std::string(argv[2]) == b.name) t = &b;
  const int K = argc > 3 ? std::atoi(argv[3]) : 0;
  std::vector<int> widths, input_of, row_counts;
  auto list = [](const char* arg, auto&& item) {  // the comma-separated items of arg
    std::stringstream in(arg);
    for (std::string part; std::getline(in, part, ',');) item(part);
  };
  int inputs = 0, columns = 0;
  if (argc > 4)
    list(argv[4], [&](const std::string& part) {
      int n = 0, in = 0;
      if (std::sscanf(part.c_str(), "%d:%d", &n, &in) < 1) n = 0;
      widths.push_back(n);
      input_of.push_back(in);
      inputs = std::max(inputs, in + 1);
      columns += n;
    });
  if (argc > 5) list(argv[5], [&](const std::string& part) { row_counts.push_back(std::atoi(part.c_str())); });
  else row_counts = {1, 2, 3, 4, 6, 8, 16};
  bool ok = t && K >= 256 && K % 256 == 0 && !widths.empty() && int(widths.size()) <= kRoundGroupRuns &&
            inputs <= kRoundGroupInputs && gemm_blocks_round_group_compiled(t->dtype);
  for (size_t i = 0; i < widths.size(); ++i) ok = ok && widths[i] >= 1 && widths[i] <= 65536 && input_of[i] >= 0;
  for (int rows : row_counts) ok = ok && rows >= 1 && rows <= kWideBenchRows;
  if (!ok) {
    std::printf("usage: cuda_bench group TYPE K N:IN[,N:IN ...] [ROWS[,ROWS ...]]  (a type compiled for groups; "
                "K %% 256 == 0; 1..%d runs on inputs 0..%d; ROWS 1..%d)\n", kRoundGroupRuns,
                kRoundGroupInputs - 1, kWideBenchRows);
    std::exit(2);
  }
  header();
  const int n = int(widths.size()), max_rows = kWideBenchRows;
  void* mem = nullptr;  // every input's rows of the widest round, staged one input after the other, any K
  const Scratch scratch = round_scratch(size_t(inputs) * max_rows * K, K, &mem);
  const Launch L{0, &scratch, &g_bench_opts};
  const BlockLayout l = blocks_layout(t->dtype);
  const size_t bytes = size_t(columns) * K / l.values * (l.stride + 2 * l.scales);
  const bool in_l2 = std::getenv("FLYX_BENCH_L2") != nullptr;
  const size_t sets = in_l2 ? 1 : (512ull << 20) / bytes + 1;  // more than L2 holds
  std::vector<std::vector<BlockMat>> w(n);
  for (int i = 0; i < n; ++i) {
    const size_t blocks = size_t(widths[i]) * K / l.values;
    for (size_t c = 0; c < sets; ++c) {
      uint8_t* data;
      uint16_t* scales;
      CK(cudaMalloc(&data, blocks * l.stride));
      CK(cudaMalloc(&scales, blocks * l.scales * 2));
      k_fill<<<1024, 256>>>(data, blocks * l.stride, 101u + uint32_t(c) + 977u * uint32_t(i), 0, 0);
      k_fill_block_scales<<<1024, 256>>>(scales, blocks * l.scales, 7u + uint32_t(c) + 977u * uint32_t(i));
      w[i].push_back({data, scales, t->dtype, widths[i], true});
    }
  }
  float *x, *y;
  CK(cudaMalloc(&x, size_t(inputs) * max_rows * K * 4));
  k_fill_f<<<64, 256>>>(x, size_t(inputs) * max_rows * K, 7u, -1.f, 2.f);
  std::vector<int> at(n);
  int floats = 0;
  for (int i = 0; i < n; ++i) at[i] = floats, floats += max_rows * widths[i];
  CK(cudaMalloc(&y, size_t(floats) * 4));
  std::printf("%s, K %d, %d runs (", t->name, K, n);
  for (int i = 0; i < n; ++i) std::printf("%s%d:%d", i ? ", " : "", widths[i], input_of[i]);
  std::printf("), %d inputs, %d columns, %.2f MB of weights", inputs, columns, bytes / 1e6);
  if (const char* given = std::getenv("FLYX_BENCH_BUS")) {
    const double bus = std::atof(given);
    std::printf(": %.2f us at %.0f GB/s plus 1 us", bytes / (bus * 1e3) + 1, bus);
  }
  std::printf("\n");
  size_t set = 0;
  RoundGroupRun runs[kRoundGroupRuns];
  auto take = [&](size_t c) {
    for (int i = 0; i < n; ++i) runs[i] = RoundGroupRun{w[i][c % sets], input_of[i], y + at[i], widths[i]};
  };
  for (int rows : row_counts) {
    // Input g's rows 16 at a time, where the group reads them (one input's after the other's, a row after the
    // other): staged as a round stages 16, and launched so by the rules.
    auto strips = [&](int g, auto&& strip) {
      for (int r0 = 0; r0 < rows; r0 += 16) {
        const Scratch in = round_rows_from(scratch, size_t(g) * rows + r0, K);
        Launch on = L;
        on.scratch = &in;
        strip(r0, std::min(16, rows - r0), on);
      }
    };
    for (int g = 0; g < inputs; ++g)
      strips(g, [&](int r0, int count, const Launch& on) {
        blocks_stage(x + (size_t(g) * max_rows + r0) * K, K, K, count, on, true);
      });
    auto alone = [&] {
      take(set++);
      for (int i = 0; i < n; ++i)
        strips(input_of[i], [&](int r0, int count, const Launch& on) {
          gemm_blocks_staged(runs[i].W, K, runs[i].y + size_t(r0) * runs[i].ldy, runs[i].ldy, count, false, on);
        });
    };
    auto outputs = [&](auto&& launch) {  // the first set's outputs
      CK(cudaMemset(y, 0xFF, size_t(floats) * 4));
      set = 0;
      launch();
      CK(cudaDeviceSynchronize());
      std::vector<float> out(static_cast<size_t>(floats));
      CK(cudaMemcpy(out.data(), y, out.size() * 4, cudaMemcpyDeviceToHost));
      return out;
    };
    const std::vector<float> want = outputs(alone);
    bool same = true;
    // us of a way to run the group (0: it did not run), its outputs first held to a launch a run's.
    auto timed = [&](auto&& launch) {
      bool ran = true;
      const std::vector<float> got = outputs([&] {
        take(set++);
        ran = launch();
      });
      if (!ran) return 0.0;
      same = same && std::memcmp(got.data(), want.data(), got.size() * 4) == 0;
      auto run = [&] {
        take(set++);
        launch();
      };
      for (int k = 0; k < 40; ++k) run();
      double best = 1e30;
      for (int pass = 0; pass < 3; ++pass) best = std::min(best, time_ms(run, 100) * 1e3);
      return best;
    };
    auto line = [&](const std::string& what, double us) {
      if (us > 0) std::printf("  %2d rows  %-44s %7.2f us  %5.0f GB/s\n", rows, what.c_str(), us, bytes / (us * 1e3));
    };
    for (int k = 0; k < 40; ++k) alone();
    double alone_us = 1e30;
    for (int pass = 0; pass < 3; ++pass) alone_us = std::min(alone_us, time_ms(alone, 100) * 1e3);
    line(rows > 16 ? "a launch a run and 16 rows (each run's rules)" : "a launch a run (each run's rules)", alone_us);
    if (rows > 16) {  // a wide round's rows: the launches the option gives them
      KernelOptions at_once = g_bench_opts, strips16 = g_bench_opts;
      at_once.round_wide = kRoundWideRows;
      strips16.round_wide = 16;
      Launch LW{0, &scratch, &at_once}, LS{0, &scratch, &strips16};
      LW.round_rows = LS.round_rows = true;
      char wide_name[96];
      std::snprintf(wide_name, sizeof wide_name, "a launch a run, %d rows a launch", kRoundWideRows);
      line(wide_name, timed([&] {
        for (int i = 0; i < n; ++i) {
          const Scratch in = round_rows_from(scratch, size_t(input_of[i]) * rows, K);
          Launch on = LW;
          on.scratch = &in;
          gemm_blocks_staged(runs[i].W, K, runs[i].y, runs[i].ldy, rows, false, on);
        }
        return true;
      }));
      if (rows <= kRoundWideRows)  // (one part: every input's rows one after the other, as staged above)
        line("the group in one launch (split, 16 rows a slice)",
             timed([&] { return gemm_blocks_round_group_split(false, runs, n, inputs, K, rows, LW); }));
      // The group as a wide round runs it: the rows staged a part after the other (round_parts), a part's inputs one
      // after the other, and a part a launch.
      auto parts_of = [&](const Launch& on) {
        RoundPart parts[kRoundParts16];
        const int count = round_parts(rows, on, parts);
        for (int p = 0; p < count; ++p)
          for (int g = 0; g < inputs; ++g)
            for (int a = 0; a < parts[p].rows; a += 16) {
              const Scratch in = round_rows_from(
                  scratch, size_t(inputs) * parts[p].row0 + size_t(g) * parts[p].rows + a, K);
              Launch to = L;
              to.scratch = &in;
              blocks_stage(x + (size_t(g) * max_rows + parts[p].row0 + a) * K, K, K, std::min(16, parts[p].rows - a),
                           to, true);
            }
        return count;
      };
      for (const Launch* on : {&LS, &LW}) {
        const int count = parts_of(*on);
        std::snprintf(wide_name, sizeof wide_name, "the group, %d rows a launch (%d launch%s%s)", round_wide_rows(*on),
                      count, count == 1 ? "" : "es",
                      gemm_blocks_round_group_takes(runs, n, inputs, K, rows, *on) ? "" : ", or a launch a run");
        line(wide_name, timed([&] {
          gemm_blocks_round_group(runs, n, inputs, K, rows, *on);
          return true;
        }));
      }
      std::printf("  %2d rows  %s bits as a launch a run and 16 rows\n", rows, same ? "the same" : "OTHER");
      if (!same) std::exit(1);
      continue;
    }
    const int kernel = gemm_blocks_round_default_kernel(g_bench_opts.tuning, t->dtype, columns, rows);
    const int rule = gemm_blocks_round_default(g_bench_opts.tuning, t->dtype, columns, rows);
    char name[96];
    std::snprintf(name, sizeof name, "the rules' (kernel %d, configuration %d): %s", kernel, rule,
                  gemm_blocks_round_group_takes(runs, n, inputs, K, rows, L) ? "one launch" : "a launch a run");
    line(name, timed([&] {
      gemm_blocks_round_group(runs, n, inputs, K, rows, L, in_l2);
      return true;
    }));
    for (int c = 0; c < kBlocksRoundConfigCount; ++c) {
      const BlocksRoundConfig& cfg = kBlocksRoundConfigs[c];
      if (rows > cfg.rows) continue;
      std::snprintf(name, sizeof name, "dp4a %2d: rows %d columns %d ahead %d warps %d staged %d parts %d", c, cfg.rows,
                    cfg.columns, cfg.ahead, cfg.warps, cfg.staged, cfg.parts);
      line(name, timed([&] { return gemm_blocks_round_group_cfg(c, runs, n, inputs, K, rows, L, in_l2); }));
    }
    line("split", timed([&] { return gemm_blocks_round_group_split(false, runs, n, inputs, K, rows, L, in_l2); }));
    line("split, the columns in the MMA's first operand",
         timed([&] { return gemm_blocks_round_group_split(true, runs, n, inputs, K, rows, L, in_l2); }));
    std::printf("  %2d rows  %s bits as a launch a run\n", rows, same ? "the same" : "OTHER");
    if (!same) std::exit(1);
  }
  for (auto& copies : w) free_copies(copies);
  for (void* q : {(void*)x, (void*)y, mem}) cudaFree(q);
}

}  // namespace

std::vector<Benchmark> block_benchmarks() {
  return {
      {"blocks", "[TYPE [configs]]", "the GEMMs on GGML blocks by type and layer; configs: every configuration", kScratch,
       [](int c, char** v) {
         if (c > 3 && !has_candidates("blocks configs")) return 2;
         return bench_blocks(arg_or(c, v, 2, nullptr), c > 3), 0;
       }},
      {"q8runs", "[TYPE [table]]", "the prefill GEMM in 8 bits: configurations by runs of K (blocks_q8, blocks_q8_runs)",
       kScratch | kCandidates,
       [](int c, char** v) {
         return bench_q8runs(arg_or(c, v, 2, nullptr), std::string(arg_or(c, v, 3, "")) == "table"), 0;
       }},
      {"rounds", "[TYPE]", "rounds of 1 to 8 rows in 8 bits: every configuration (blocks_round)", kScratch | kCandidates,
       [](int c, char** v) { return bench_rounds(arg_or(c, v, 2, nullptr)), 0; }},
      {"round", "TYPE LAYER|NxK ROWS [KERNEL [CFG]]", "one round on one layer, for a profiler", kScratch,
       [](int c, char** v) { return bench_round(c, v), 0; }},
      {"pass", "TYPE LAYER|NxK ROWS", "one prefill pass's GEMM on one layer, for a profiler", kScratch,
       [](int c, char** v) { return bench_pass(c, v), 0; }},
      {"passtiles", "TYPE NxK...", "a prompt pass on gemm_q8_0_pass's tiles against the blocks_q8 rules' configuration",
       kScratch, [](int c, char** v) { return bench_passtiles(c, v), 0; }},
      {"passbands", "TYPE NxK...", "the orders of gemm_q8_0_pass's tiles on one layer: columns fastest, bands of rows",
       kOwnMemory, [](int c, char** v) { return bench_passbands(c, v), 0; }},
      {"decode_once", "[TYPE[,TYPE...]|all] [NxK|LAYER ...] [--rows R,...] [--samples S] [--reps R]",
       "blocks_q8 against gemm_blocks_decode_once by prompt rows: bits, workspace and where it starts to pay",
       kOwnMemory, [](int c, char** v) { return bench_decode_once(c, v), 0; }},
      {"glu", "GATE[:UP] I K ROWS", "a round's gate|up GEMM and its SwiGLU in 8 bits", kScratch | kCandidates,
       [](int c, char** v) { return bench_glu(c, v), 0; }},
      {"stack", "ROWS K TYPE:N [TYPE:N ...]", "a stack of projections of one input against each run alone", kScratch,
       [](int c, char** v) { return bench_stack(c, v), 0; }},
      {"group", "TYPE K N:IN[,N:IN ...] [ROWS[,ROWS ...]]", "a group's runs in one round launch", kScratch,
       [](int c, char** v) { return bench_group(c, v), 0; }},
  };
}

}  // namespace flyx::bench
