// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Reproducible CPU microbenchmark for Q4_K 16-row panel repacking and multi-row (M = 1..8) x86 SIMD GEMM/GEMV on
// 30B/27B Dense MLP shapes:
//   - Shape A (Muse-Glimmer-1.5-30B MLP): gate_up [39936, 6656] + down [6656, 19968] (~224.28 MB Q4_K / layer)
//   - Shape B (Qwen3.8-27B MLP):          gate_up [34816, 5120] + down [5120, 17408] (~150.41 MB Q4_K / layer)
//
// Rotates across >= 900 MB of independent layer copies (4 copies = ~922 MB for 30B; 6 copies = ~927 MB for 27B)
// with a monotonic ring cursor so every timed pass streams genuinely cold from DDR5 DRAM rather than retaining
// layers inside large L3 caches (e.g., 96 MB 3D V-Cache).
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/expert_store.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/q4k_panel.h"
#include "backends/cuda/runtime/row_pool.h"
#include "ops/dtype/ggml.h"

namespace {

using namespace flyx;
using cuda::ColdPool;
using cuda::CpuIsa;
using cuda::Q4KPanelIsa;
using cuda::Q4KPanelMatrix;
using cuda::Q8CudaSB;
using cuda::Q8KBlock;
using cuda::RowPool;

struct MlpShape {
  const char* name;
  int hidden;
  int inter;
  int layers;
  int gu_n() const { return 2 * inter; }
  int gu_k() const { return hidden; }
  int dn_n() const { return hidden; }
  int dn_k() const { return inter; }
  size_t gu_raw_bytes() const { return size_t(gu_n()) * size_t(gu_k() / 256) * sizeof(ops::ggml::block_q4_K); }
  size_t dn_raw_bytes() const { return size_t(dn_n()) * size_t(dn_k() / 256) * sizeof(ops::ggml::block_q4_K); }
  size_t layer_raw_bytes() const { return gu_raw_bytes() + dn_raw_bytes(); }
};

std::vector<uint8_t> make_q4k_weights(int N, int K, uint32_t seed) {
  const size_t n_blocks = size_t(N) * size_t(K / 256);
  std::vector<uint8_t> w(n_blocks * sizeof(ops::ggml::block_q4_K));
  // Fast deterministic fill (LCG) with valid finite fp16 scales so initialization stays sub-second.
  uint32_t s = seed;
  uint32_t* w32 = reinterpret_cast<uint32_t*>(w.data());
  const size_t n32 = w.size() / 4;
  for (size_t i = 0; i < n32; ++i) {
    s = s * 1664525u + 1013904223u;
    w32[i] = s;
  }
  for (size_t b = 0; b < n_blocks; ++b) {
    uint8_t* p = w.data() + b * sizeof(ops::ggml::block_q4_K);
    const uint16_t d = uint16_t(0x2800u | (b & 0x03FFu));      // ~2^-5
    const uint16_t dmin = uint16_t(0x2400u | ((b * 7) & 0x03FFu));
    std::memcpy(p, &d, 2);
    std::memcpy(p + 2, &dmin, 2);
  }
  return w;
}

int g_rows_chunk = 32;  // --rows-chunk: rows a task of the raw rows kernel
bool g_cuda_only = false;  // --cuda-only: the CUDA-order kernels (and the un-repacked baseline) alone
int g_threads = 0;  // --threads: this many threads alone (0: 1, 4, 8 and every physical core)
std::vector<int> g_m_list;  // --m 1,2,8: these row counts alone

double median_ms(std::vector<double>& v) {
  std::sort(v.begin(), v.end());
  const size_t n = v.size();
  return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

// Measure raw sequential DDR5 read bandwidth (GB/s) over 512 MiB buffer with T threads.
double measure_raw_ddr_gbps(int threads) {
  const size_t n_u64 = (size_t(512) << 20) / sizeof(uint64_t);
  std::vector<uint64_t> buf(n_u64, 0x0123456789abcdefull);
  RowPool pool(size_t(threads), true);
  std::vector<uint64_t> sinks(static_cast<size_t>(threads), 0);
  auto sweep = [&] {
    pool.run(size_t(threads), [&](size_t t0, size_t t1) {
      for (size_t t = t0; t < t1; ++t) {
        const size_t begin = n_u64 * t / size_t(threads);
        const size_t end = n_u64 * (t + 1) / size_t(threads);
        uint64_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        size_t i = begin;
        for (; i + 4 <= end; i += 4) {
          a0 += buf[i];
          a1 += buf[i + 1];
          a2 += buf[i + 2];
          a3 += buf[i + 3];
        }
        sinks[t] = a0 + a1 + a2 + a3;
      }
    });
  };
  sweep();  // warmup
  std::vector<double> times;
  for (int it = 0; it < 5; ++it) {
    const auto t0 = std::chrono::steady_clock::now();
    sweep();
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    times.push_back(ms);
  }
  volatile uint64_t keep = std::accumulate(sinks.begin(), sinks.end(), uint64_t{0});
  (void)keep;
  const double med_s = median_ms(times) / 1000.0;
  return double(n_u64 * sizeof(uint64_t)) / med_s / 1e9;
}

// Execute SwiGLU in parallel over M x inter elements using dynamic ColdPool tiles (straggler-resilient).
void run_swiglu(const float* gu, float* act, int M, int inter, ColdPool& pool) {
  const int ld = 2 * inter;
  const int chunk = 2048;
  const int total = M * inter;
  const int tasks = (total + chunk - 1) / chunk;
  auto work = [&](int t) {
    const int a = t * chunk;
    const int b = std::min(total, a + chunk);
    for (int idx = a; idx < b; ++idx) {
      const int m = idx / inter;
      const int i = idx % inter;
      const float* g = gu + size_t(m) * size_t(ld);
      const float gv = g[i];
      act[idx] = (gv / (1.f + std::exp(-gv))) * g[size_t(inter) + i];
    }
  };
  if (pool.threads() > 1 && tasks > 1) {
    pool.run(tasks, work);
  } else {
    for (int t = 0; t < tasks; ++t) work(t);
  }
}

void quantize_q8k_rows(const float* x, Q8KBlock* out, int M, int cols, ColdPool& pool) {
  const int n_sb = cols / 256;
  if (M == 1 || pool.threads() <= 1) {
    for (int m = 0; m < M; ++m)
      cuda::quantize_q8k(x + size_t(m) * size_t(cols), out + size_t(m) * size_t(n_sb), cols);
    return;
  }
  pool.run(M, [&](int m) { cuda::quantize_q8k(x + size_t(m) * size_t(cols), out + size_t(m) * size_t(n_sb), cols); });
}

void quantize_q8_cuda_rows(const float* x, Q8CudaSB* out, int M, int cols, ColdPool& pool) {
  const int n_sb = cols / 256;
  if (M == 1 || pool.threads() <= 1) {
    for (int m = 0; m < M; ++m)
      cuda::quantize_q8_cuda(x + size_t(m) * size_t(cols), out + size_t(m) * size_t(n_sb), cols);
    return;
  }
  pool.run(M,
           [&](int m) { cuda::quantize_q8_cuda(x + size_t(m) * size_t(cols), out + size_t(m) * size_t(n_sb), cols); });
}

void run_unrepacked_mt(const uint8_t* raw, int rows, int cols, const Q8KBlock* const* A, int M, float* Y,
                       ColdPool& pool, Q4KPanelIsa isa) {
  if (pool.threads() <= 1) {
    cuda::q4k_unrepacked_q8k_gemm(raw, rows, cols, A, M, Y, rows, 0, rows, isa);
    return;
  }
  const int chunk = std::max(16, std::min(256, rows / (pool.threads() * 4)));
  const int tasks = (rows + chunk - 1) / chunk;
  pool.run(tasks, [&](int t) {
    const int r0 = t * chunk;
    const int r1 = std::min(rows, r0 + chunk);
    cuda::q4k_unrepacked_q8k_gemm(raw, rows, cols, A, M, Y, rows, r0, r1, isa);
  });
}

void bench_shape(const MlpShape& sh, const std::vector<int>& thread_counts, const std::vector<int>& m_list,
                 int trials, bool run_existing_f32, bool run_isa_sweep) {
  std::printf("\n==========================================================================================\n");
  std::printf("SHAPE: %s  (gate_up [%d, %d] + down [%d, %d], %d layers)\n", sh.name, sh.gu_n(), sh.gu_k(), sh.dn_n(),
              sh.dn_k(), sh.layers);
  std::printf("  Raw Q4_K bytes: gate_up=%.2f MB, down=%.2f MB, 1 layer=%.2f MB, %d layers=%.2f GB\n",
              sh.gu_raw_bytes() / 1e6, sh.dn_raw_bytes() / 1e6, sh.layer_raw_bytes() / 1e6, sh.layers,
              double(sh.layer_raw_bytes()) * sh.layers / 1e9);

  // Allocate enough independent layer copies to exceed 900 MB (> 9x 96 MB 3D V-Cache) so every timed pass is cold.
  const int n_copies = std::max(3, int((size_t(900) * 1000 * 1000 + sh.layer_raw_bytes() - 1) / sh.layer_raw_bytes()));
  std::printf("  Cold DRAM ring: %d independent layer copies (%.2f MB raw / %.2f MB packed)\n", n_copies,
              double(n_copies) * double(sh.layer_raw_bytes()) / 1e6,
              double(n_copies) * double(sh.layer_raw_bytes()) * 1.027778 / 1e6);
  std::vector<std::vector<uint8_t>> raw_gu(static_cast<size_t>(n_copies)), raw_dn(static_cast<size_t>(n_copies));
  for (int c = 0; c < n_copies; ++c) {
    raw_gu[size_t(c)] = make_q4k_weights(sh.gu_n(), sh.gu_k(), 100u + uint32_t(c));
    raw_dn[size_t(c)] = make_q4k_weights(sh.dn_n(), sh.dn_k(), 200u + uint32_t(c));
  }

  // 1. Measure repack time (1T and N_phys T) and memory overhead.
  std::vector<Q4KPanelMatrix> pan_gu(static_cast<size_t>(n_copies)), pan_dn(static_cast<size_t>(n_copies));
  const int n_phys = thread_counts.back();
  {
    const auto t0 = std::chrono::steady_clock::now();
    pan_gu[0] = cuda::repack_q4k_panels(raw_gu[0].data(), sh.gu_n(), sh.gu_k(), nullptr);
    pan_dn[0] = cuda::repack_q4k_panels(raw_dn[0].data(), sh.dn_n(), sh.dn_k(), nullptr);
    const double ms_1t = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

    ColdPool pool(n_phys, 200);
    const auto t1 = std::chrono::steady_clock::now();
    pan_gu[1] = cuda::repack_q4k_panels(raw_gu[1].data(), sh.gu_n(), sh.gu_k(), &pool);
    pan_dn[1] = cuda::repack_q4k_panels(raw_dn[1].data(), sh.dn_n(), sh.dn_k(), &pool);
    const double ms_mt = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

    for (int c = 2; c < n_copies; ++c) {
      pan_gu[size_t(c)] = cuda::repack_q4k_panels(raw_gu[size_t(c)].data(), sh.gu_n(), sh.gu_k(), &pool);
      pan_dn[size_t(c)] = cuda::repack_q4k_panels(raw_dn[size_t(c)].data(), sh.dn_n(), sh.dn_k(), &pool);
    }

    const size_t packed_layer = pan_gu[0].packed_bytes() + pan_dn[0].packed_bytes();
    const double overhead_pct = 100.0 * (double(packed_layer) / double(sh.layer_raw_bytes()) - 1.0);
    std::printf("  Packed 16-row panel: 1 layer=%.2f MB (+%.2f%%), %d layers=%.2f GB\n", packed_layer / 1e6,
                overhead_pct, sh.layers, double(packed_layer) * sh.layers / 1e9);
    std::printf("  Repack time (1 layer): 1T = %.1f ms (%dL: %.2f s) | %dT = %.1f ms (%dL: %.2f s)\n", ms_1t,
                sh.layers, ms_1t * sh.layers / 1000.0, n_phys, ms_mt, sh.layers, ms_mt * sh.layers / 1000.0);
  }

  const int max_m = std::max(8, *std::max_element(m_list.begin(), m_list.end()));
  std::mt19937 rng(42);
  std::vector<float> x_in(size_t(max_m) * size_t(sh.hidden));
  for (float& v : x_in) v = float(int(rng() % 1024) - 512) / 512.f;
  std::vector<float> y_gu(size_t(max_m) * size_t(sh.gu_n()));
  std::vector<float> act_mid(size_t(max_m) * size_t(sh.inter));
  std::vector<float> y_dn(size_t(max_m) * size_t(sh.hidden));

  const int gu_sb = sh.gu_k() / 256;
  const int dn_sb = sh.dn_k() / 256;
  std::vector<Q8KBlock> q8k_in(size_t(max_m) * size_t(gu_sb));
  std::vector<Q8KBlock> q8k_mid(size_t(max_m) * size_t(dn_sb));
  std::vector<Q8CudaSB> qcu_in(size_t(max_m) * size_t(gu_sb));
  std::vector<Q8CudaSB> qcu_mid(size_t(max_m) * size_t(dn_sb));
  std::vector<const Q8KBlock*> p_q8k_in(static_cast<size_t>(max_m)), p_q8k_mid(static_cast<size_t>(max_m));
  std::vector<const Q8CudaSB*> p_qcu_in(static_cast<size_t>(max_m)), p_qcu_mid(static_cast<size_t>(max_m));
  for (int m = 0; m < max_m; ++m) {
    p_q8k_in[size_t(m)] = q8k_in.data() + size_t(m) * size_t(gu_sb);
    p_q8k_mid[size_t(m)] = q8k_mid.data() + size_t(m) * size_t(dn_sb);
    p_qcu_in[size_t(m)] = qcu_in.data() + size_t(m) * size_t(gu_sb);
    p_qcu_mid[size_t(m)] = qcu_mid.data() + size_t(m) * size_t(dn_sb);
  }

  // Helper to time a layer callable over a monotonic ring of independent copies (returns median ms per layer).
  int ring_cursor = 0;
  auto next_copy = [&]() -> int {
    const int idx = ring_cursor % n_copies;
    ++ring_cursor;
    return idx;
  };
  auto time_layer = [&](auto&& fn, int n_trials) -> double {
    fn(next_copy());  // warmup
    fn(next_copy());
    std::vector<double> samples;
    samples.reserve(size_t(n_trials));
    for (int t = 0; t < n_trials; ++t) {
      const int c = next_copy();
      const auto t0 = std::chrono::steady_clock::now();
      fn(c);
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      samples.push_back(ms);
    }
    return median_ms(samples);
  };

  const double raw_gb = double(sh.layer_raw_bytes()) / 1e9;
  const Q4KPanelIsa best_isa = cuda::q4k_panel_resolve_isa(Q4KPanelIsa::auto_best);

  for (int threads : thread_counts) {
    ColdPool cpool(threads, 200);
    std::printf("\n--- Threads = %d (auto ISA = %s) ---\n", threads, cuda::q4k_panel_isa_name(best_isa));
    std::printf("  %-3s | %-22s | %8s | %8s | %8s | %8s | %9s | %10s\n", "M", "Kernel", "ms/layer", "GB/s raw",
                "vs F32", "vs Unrep", (std::to_string(sh.layers) + "L tok/s").c_str(), "checksum");
    std::printf("  ----+------------------------+----------+----------+----------+----------+-----------+-----------\n");

    for (int M : m_list) {
      // A) Existing flyx cold_dot AVX2 float32 Q4_K baseline (optional at lower thread counts to save time)
      double f32_ms = 0.0;
      if (run_existing_f32 && (threads == n_phys || (threads == 1 && M == 1))) {
        cuda::ExpertKernel gu_shared = nullptr, dn_shared = nullptr;
        const auto gu_dot = cuda::cold_float_kernel(FLYX_DT_GGML_Q4_K, sh.gu_k(), CpuIsa::avx2, &gu_shared);
        const auto dn_dot = cuda::cold_float_kernel(FLYX_DT_GGML_Q4_K, sh.dn_k(), CpuIsa::avx2, &dn_shared);
        const size_t gu_stride = size_t(gu_sb) * sizeof(ops::ggml::block_q4_K);
        const size_t dn_stride = size_t(dn_sb) * sizeof(ops::ggml::block_q4_K);
        int slots[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        cuda::ActRows gu_rows{slots, M, 1, sh.gu_k(), FLYX_DT_GGML_Q4_K, x_in.data(), nullptr, 1.f, gu_dot, nullptr};
        cuda::ActRows dn_rows{slots, M, 1, sh.dn_k(), FLYX_DT_GGML_Q4_K, act_mid.data(), nullptr, 1.f, dn_dot, nullptr};
        auto run_f32_mat = [&](const uint8_t* raw, int rows, int cols, size_t stride, const cuda::ActRows& ar,
                               const float* x_ptr, auto dot, cuda::ExpertKernel shared, float* out) {
          const int chunk = std::max(16, std::min(256, rows / std::max(1, threads * 4)));
          const int tasks = (rows + chunk - 1) / chunk;
          auto work = [&](int t) {
            const int a = t * chunk;
            const int b = std::min(rows, a + chunk);
            if (M > 1 && shared) {
              shared(raw, stride, a, b, ar, out + a, size_t(rows));
            } else {
              for (int j = a; j < b; ++j) out[j] = dot(raw + size_t(j) * stride, x_ptr, cols);
            }
          };
          if (threads > 1 && tasks > 1) cpool.run(tasks, work);
          else for (int t = 0; t < tasks; ++t) work(t);
        };
        f32_ms = time_layer(
            [&](int c) {
              run_f32_mat(raw_gu[size_t(c)].data(), sh.gu_n(), sh.gu_k(), gu_stride, gu_rows, x_in.data(), gu_dot,
                          gu_shared, y_gu.data());
              run_swiglu(y_gu.data(), act_mid.data(), M, sh.inter, cpool);
              run_f32_mat(raw_dn[size_t(c)].data(), sh.dn_n(), sh.dn_k(), dn_stride, dn_rows, act_mid.data(), dn_dot,
                          dn_shared, y_dn.data());
            },
            std::max(3, trials / 2));
        const double bw = raw_gb / (f32_ms / 1000.0);
        const double tok_s = double(M) / (f32_ms * sh.layers / 1000.0);
        std::printf("  %-3d | %-22s | %8.3f | %8.2f | %7.2fx | %8s | %9.2f | %.4g\n", M, "existing_f32_avx2",
                    f32_ms, bw, 1.0, "-", tok_s, double(y_dn[0]));
      }

      // B) Un-repacked row-by-row Q4_K x Q8_K baseline (using best ISA)
      const double unrep_ms = time_layer(
          [&](int c) {
            quantize_q8k_rows(x_in.data(), q8k_in.data(), M, sh.gu_k(), cpool);
            run_unrepacked_mt(raw_gu[size_t(c)].data(), sh.gu_n(), sh.gu_k(), p_q8k_in.data(), M, y_gu.data(), cpool,
                              best_isa);
            run_swiglu(y_gu.data(), act_mid.data(), M, sh.inter, cpool);
            quantize_q8k_rows(act_mid.data(), q8k_mid.data(), M, sh.dn_k(), cpool);
            run_unrepacked_mt(raw_dn[size_t(c)].data(), sh.dn_n(), sh.dn_k(), p_q8k_mid.data(), M, y_dn.data(), cpool,
                              best_isa);
          },
          trials);
      {
        const double bw = raw_gb / (unrep_ms / 1000.0);
        const double tok_s = double(M) / (unrep_ms * sh.layers / 1000.0);
        const std::string vs_f32 = f32_ms > 0.0 ? (std::to_string(f32_ms / unrep_ms).substr(0, 5) + "x") : "-";
        std::printf("  %-3d | %-22s | %8.3f | %8.2f | %8s | %7.2fx | %9.2f | %.4g\n", M,
                    (std::string("unrepacked_") + cuda::q4k_panel_isa_name(best_isa)).c_str(), unrep_ms, bw,
                    vs_f32.c_str(), 1.0, tok_s, double(y_dn[0]));
      }

      // C) 16-row Panel Q4_K x Q8_K (fast mode) — auto ISA (and optional per-ISA sweep at n_phys)
      std::vector<Q4KPanelIsa> isas_to_run = {best_isa};
      if (run_isa_sweep && threads == n_phys) {
        isas_to_run = {Q4KPanelIsa::avx2, Q4KPanelIsa::avx_vnni, Q4KPanelIsa::avx512, Q4KPanelIsa::avx512_vnni};
      }
      for (Q4KPanelIsa isa : isas_to_run) {
        if (!cuda::q4k_panel_isa_available(isa) || g_cuda_only) continue;
        const double pan_ms = time_layer(
            [&](int c) {
              quantize_q8k_rows(x_in.data(), q8k_in.data(), M, sh.gu_k(), cpool);
              cuda::q4k_panel_gemm_q8k_mt(pan_gu[size_t(c)], p_q8k_in.data(), M, y_gu.data(), sh.gu_n(), &cpool, isa);
              run_swiglu(y_gu.data(), act_mid.data(), M, sh.inter, cpool);
              quantize_q8k_rows(act_mid.data(), q8k_mid.data(), M, sh.dn_k(), cpool);
              cuda::q4k_panel_gemm_q8k_mt(pan_dn[size_t(c)], p_q8k_mid.data(), M, y_dn.data(), sh.dn_n(), &cpool, isa);
            },
            trials);
        const double bw = raw_gb / (pan_ms / 1000.0);
        const double tok_s = double(M) / (pan_ms * sh.layers / 1000.0);
        const std::string vs_f32 = f32_ms > 0.0 ? (std::to_string(f32_ms / pan_ms).substr(0, 5) + "x") : "-";
        const std::string label = std::string("panel_q8k_") + cuda::q4k_panel_isa_name(isa);
        std::printf("  %-3d | %-22s | %8.3f | %8.2f | %8s | %7.2fx | %9.2f | %.4g\n", M, label.c_str(), pan_ms, bw,
                    vs_f32.c_str(), unrep_ms / pan_ms, tok_s, double(y_dn[0]));
      }

      // D) 16-row Panel Q4_K x Q8_Cuda (Gate-4 0-ULP CUDA-exact 32-stream mode)
      {
        const double cu_ms = time_layer(
            [&](int c) {
              quantize_q8_cuda_rows(x_in.data(), qcu_in.data(), M, sh.gu_k(), cpool);
              cuda::q4k_panel_gemm_cuda_exact_mt(pan_gu[size_t(c)], p_qcu_in.data(), M, y_gu.data(), sh.gu_n(), &cpool,
                                                 best_isa);
              run_swiglu(y_gu.data(), act_mid.data(), M, sh.inter, cpool);
              quantize_q8_cuda_rows(act_mid.data(), qcu_mid.data(), M, sh.dn_k(), cpool);
              cuda::q4k_panel_gemm_cuda_exact_mt(pan_dn[size_t(c)], p_qcu_mid.data(), M, y_dn.data(), sh.dn_n(), &cpool,
                                                 best_isa);
            },
            trials);
        const double bw = raw_gb / (cu_ms / 1000.0);
        const double tok_s = double(M) / (cu_ms * sh.layers / 1000.0);
        const std::string vs_f32 = f32_ms > 0.0 ? (std::to_string(f32_ms / cu_ms).substr(0, 5) + "x") : "-";
        const std::string label = std::string("panel_cu32_") + cuda::q4k_panel_isa_name(best_isa);
        std::printf("  %-3d | %-22s | %8.3f | %8.2f | %8s | %7.2fx | %9.2f | %.4g\n", M, label.c_str(), cu_ms, bw,
                    vs_f32.c_str(), unrep_ms / cu_ms, tok_s, double(y_dn[0]));
      }

      // E) Raw Q4_K rows x Q8_Cuda: the same CUDA order on the bytes the GPU reads (no repacked copy), rows taken in
      // chunks of g_rows_chunk by whichever thread is free (P and E cores finish together); rows8: more than one input
      // row side by side (the input rows transposed once a GEMV, inside the timing)
      for (const bool side_by_side : {false, true}) {
        if (side_by_side && M == 1) continue;
        std::vector<cuda::Q8CudaT8> t8(cuda::q4k_rows_transposed_blocks(M, std::max(sh.gu_k(), sh.dn_k())));
        auto rows_mt = [&](const uint8_t* raw, int rows, int cols, const Q8CudaSB* const* A, float* Y) {
          const size_t row_bytes = size_t(cols / 256) * sizeof(ops::ggml::block_q4_K);
          const cuda::Q8CudaT8* T = nullptr;
          if (side_by_side) {
            cuda::q4k_rows_transpose(A, M, cols, t8.data());
            T = t8.data();
          }
          const int chunk = g_rows_chunk;
          const int tasks = (rows + chunk - 1) / chunk;
          auto work = [&](int t) {
            const int a = t * chunk;
            cuda::q4k_rows_cuda_exact(raw, row_bytes, cols, A, T, M, Y, size_t(rows), a, std::min(rows, a + chunk),
                                      best_isa);
          };
          if (threads > 1 && tasks > 1) cpool.run(tasks, work);
          else for (int t = 0; t < tasks; ++t) work(t);
        };
        auto layer = [&](int c) {
          quantize_q8_cuda_rows(x_in.data(), qcu_in.data(), M, sh.gu_k(), cpool);
          rows_mt(raw_gu[size_t(c)].data(), sh.gu_n(), sh.gu_k(), p_qcu_in.data(), y_gu.data());
          run_swiglu(y_gu.data(), act_mid.data(), M, sh.inter, cpool);
          quantize_q8_cuda_rows(act_mid.data(), qcu_mid.data(), M, sh.dn_k(), cpool);
          rows_mt(raw_dn[size_t(c)].data(), sh.dn_n(), sh.dn_k(), p_qcu_mid.data(), y_dn.data());
        };
        // the panel kernel's bits on copy 0 first, then the rows kernel's on the same inputs
        quantize_q8_cuda_rows(x_in.data(), qcu_in.data(), M, sh.gu_k(), cpool);
        cuda::q4k_panel_gemm_cuda_exact_mt(pan_gu[0], p_qcu_in.data(), M, y_gu.data(), sh.gu_n(), &cpool, best_isa);
        const std::vector<float> want(y_gu.begin(), y_gu.begin() + size_t(M) * size_t(sh.gu_n()));
        rows_mt(raw_gu[0].data(), sh.gu_n(), sh.gu_k(), p_qcu_in.data(), y_gu.data());
        const bool same = std::memcmp(want.data(), y_gu.data(), want.size() * sizeof(float)) == 0;
        const double rw_ms = time_layer(layer, trials);
        const double bw = raw_gb / (rw_ms / 1000.0);
        const double tok_s = double(M) / (rw_ms * sh.layers / 1000.0);
        const std::string label = std::string(side_by_side ? "rows8_cu32_" : "rows_cu32_") +
                                  cuda::q4k_panel_isa_name(best_isa) + (same ? "" : "!");
        std::printf("  %-3d | %-22s | %8.3f | %8.2f | %8s | %7.2fx | %9.2f | %.4g\n", M, label.c_str(), rw_ms, bw,
                    "-", unrep_ms / rw_ms, tok_s, double(y_dn[0]));
        if (!same) std::printf("  %s differs from panel_cu32 (gate|up, copy 0)\n", label.c_str());
      }
    }
  }
}

struct MoeColdShape {
  const char* name;
  int hidden;
  int inter;
  int experts;
  int gu_n() const { return 2 * inter; }
  int gu_k() const { return hidden; }
  int dn_n() const { return hidden; }
  int dn_k() const { return inter; }
  size_t gu_expert_raw_bytes() const { return size_t(gu_n()) * size_t(gu_k() / 256) * sizeof(ops::ggml::block_q4_K); }
  size_t dn_expert_raw_bytes() const { return size_t(dn_n()) * size_t(dn_k() / 256) * sizeof(ops::ggml::block_q4_K); }
  size_t visit_raw_bytes() const { return size_t(experts) * (gu_expert_raw_bytes() + dn_expert_raw_bytes()); }
};

std::vector<uint8_t> extract_q4k_scales(const std::vector<uint8_t>& raw_payload) {
  const size_t n_blocks = raw_payload.size() / sizeof(ops::ggml::block_q4_K);
  std::vector<uint8_t> scales(n_blocks * 4);
  for (size_t b = 0; b < n_blocks; ++b) {
    std::memcpy(scales.data() + b * 4, raw_payload.data() + b * sizeof(ops::ggml::block_q4_K), 4);
  }
  return scales;
}

void bench_hybrid_moe_shape(const MoeColdShape& sh, const std::vector<int>& thread_counts,
                            const std::vector<int>& m_list, int trials) {
  std::printf("\n==========================================================================================\n");
  std::printf("HYBRID MOE SHAPE: %s  (hidden=%d, moe_inter=%d, %d cold experts, Mode 2 whole-expert)\n", sh.name,
              sh.hidden, sh.inter, sh.experts);
  std::printf("  Raw Q4_K bytes per visit (%d experts): %.2f MB (gate_up=%.2f MB/E, down=%.2f MB/E)\n", sh.experts,
              sh.visit_raw_bytes() / 1e6, sh.gu_expert_raw_bytes() / 1e6, sh.dn_expert_raw_bytes() / 1e6);

  // Allocate >= 400 MB of independent cold copies (> 4x 96 MiB 3D V-Cache) so every timed visit streams from DRAM.
  const int n_copies =
      std::max(4, int((size_t(400) * 1000 * 1000 + sh.visit_raw_bytes() - 1) / sh.visit_raw_bytes()));
  std::printf("  Cold DRAM ring: %d independent copies (%.2f MB raw)\n", n_copies,
              double(n_copies) * double(sh.visit_raw_bytes()) / 1e6);

  struct ExpertCopy {
    std::vector<std::vector<uint8_t>> gu_p, gu_s, dn_p, dn_s;
  };
  std::vector<ExpertCopy> copies(static_cast<size_t>(n_copies));
  for (int c = 0; c < n_copies; ++c) {
    auto& cp = copies[size_t(c)];
    cp.gu_p.resize(size_t(sh.experts));
    cp.gu_s.resize(size_t(sh.experts));
    cp.dn_p.resize(size_t(sh.experts));
    cp.dn_s.resize(size_t(sh.experts));
    for (int e = 0; e < sh.experts; ++e) {
      cp.gu_p[size_t(e)] = make_q4k_weights(sh.gu_n(), sh.gu_k(), 1000u + uint32_t(c * 32 + e));
      cp.gu_s[size_t(e)] = extract_q4k_scales(cp.gu_p[size_t(e)]);
      cp.dn_p[size_t(e)] = make_q4k_weights(sh.dn_n(), sh.dn_k(), 5000u + uint32_t(c * 32 + e));
      cp.dn_s[size_t(e)] = extract_q4k_scales(cp.dn_p[size_t(e)]);
    }
  }

  // Deterministic staged Q8 inputs matching GPU k_moe_stage_q8.
  const int max_m = 8;
  std::mt19937 rng(12345);
  std::vector<float> x_f32(size_t(max_m) * size_t(sh.hidden));
  for (float& v : x_f32) v = float(int(rng() % 1024) - 512) / 512.f;
  const int n_sb = sh.hidden / 256;
  std::vector<Q8CudaSB> x_q8(size_t(max_m) * size_t(n_sb));
  for (int m = 0; m < max_m; ++m)
    cuda::quantize_q8_cuda(x_f32.data() + size_t(m) * size_t(sh.hidden), x_q8.data() + size_t(m) * size_t(n_sb),
                           sh.hidden);

  const int max_n = std::max(sh.gu_n(), sh.dn_n());
  cuda::HybridMailbox layout{};
  const size_t box_bytes = cuda::hybrid_mailbox_layout(sh.hidden, max_n, &layout);
  std::vector<uint8_t> raw_box(box_bytes + 64, 0);
  auto* box =
      reinterpret_cast<cuda::HybridMailbox*>((reinterpret_cast<uintptr_t>(raw_box.data()) + 63u) & ~uintptr_t(63u));
  *box = layout;
  const int q8_units = sh.hidden / 32;
  for (int m = 0; m < max_m; ++m) {
    for (int sb = 0; sb < n_sb; ++sb) {
      const Q8CudaSB& src = x_q8[size_t(m) * size_t(n_sb) + size_t(sb)];
      for (int g = 0; g < 8; ++g) {
        std::memcpy(box->x() + size_t(m) * size_t(sh.hidden) + size_t(sb * 8 + g) * 32, src.q[g], 32);
        box->dx()[size_t(m) * size_t(q8_units) + size_t(sb * 8 + g)] = src.d[g];
      }
    }
  }

  const double raw_gb = double(sh.visit_raw_bytes()) / 1e9;
  for (int threads : thread_counts) {
    cuda::HybridPool pool(threads, cuda::cold_fast_isa());
    for (int c = 0; c < n_copies; ++c) {
      const auto& cp = copies[size_t(c)];
      for (int e = 0; e < sh.experts; ++e) {
        pool.register_readable_slab(cp.gu_p[size_t(e)].data(), cp.gu_p[size_t(e)].size());
        pool.register_readable_slab(cp.gu_s[size_t(e)].data(), cp.gu_s[size_t(e)].size());
        pool.register_readable_slab(cp.dn_p[size_t(e)].data(), cp.dn_p[size_t(e)].size());
        pool.register_readable_slab(cp.dn_s[size_t(e)].data(), cp.dn_s[size_t(e)].size());
      }
    }
    cuda::HybridScratchShape sc{};
    sc.max_K = sh.hidden;
    sc.need_q8 = true;
    sc.max_down_I = sh.inter;
    sc.need_down_q4k = true;
    if (!pool.reserve_scratch(sc)) {
      std::fprintf(stderr, "HybridPool::reserve_scratch failed!\n");
      std::exit(1);
    }
    pool.add(box);
    pool.wake();

    std::vector<cuda::HybridPool::Q4KPanelDesc> panel_descs;
    panel_descs.reserve(size_t(n_copies) * size_t(sh.experts) * 2);
    const size_t gu_pr = cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, sh.gu_k());
    const size_t gu_sr = cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, sh.gu_k());
    const size_t dn_pr = cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, sh.dn_k());
    const size_t dn_sr = cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, sh.dn_k());
    for (int c = 0; c < n_copies; ++c) {
      const auto& cp = copies[size_t(c)];
      for (int e = 0; e < sh.experts; ++e) {
        const uint64_t base_tag = uint64_t(c) * 64ull + uint64_t(e) * 2ull + 1ull;
        panel_descs.push_back(
            {cp.gu_p[size_t(e)].data(), cp.gu_s[size_t(e)].data(), gu_pr, gu_sr, sh.gu_n(), sh.gu_k(), base_tag});
        panel_descs.push_back(
            {cp.dn_p[size_t(e)].data(), cp.dn_s[size_t(e)].data(), dn_pr, dn_sr, sh.dn_n(), sh.dn_k(), base_tag + 1});
      }
    }
    const auto rep_t0 = std::chrono::steady_clock::now();
    if (!pool.sync_q4k_panels(panel_descs)) {
      std::fprintf(stderr, "HybridPool::sync_q4k_panels failed!\n");
      std::exit(1);
    }
    const double rep_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - rep_t0).count();
    const double total_raw_mb = double(n_copies) * double(sh.visit_raw_bytes()) / 1e6;
    const double total_pan_mb = double(pool.panel_bytes()) / 1e6;
    const double ovh_pct = 100.0 * (total_pan_mb / total_raw_mb - 1.0);

    uint32_t gen = 0;
    int ring_cursor = 0;
    auto run_one_visit = [&](int copy_idx, int M) {
      const auto& cp = copies[size_t(copy_idx)];
      box->dtype = FLYX_DT_GGML_Q4_K;
      box->up_dtype = 0;
      box->K = sh.hidden;
      box->N = sh.gu_n();
      box->jobs = sh.experts;
      box->active_rows = M;
      box->work_kind = 0;
      box->down_dtype = FLYX_DT_GGML_Q4_K;
      box->down_N = sh.dn_n();
      box->I = sh.inter;
      box->situ_beta = 0.f;
      box->situ_linear_beta = 0.f;
      for (int e = 0; e < sh.experts; ++e) {
        cuda::HybridJob& hj = box->job[e];
        hj = {};
        hj.payload = reinterpret_cast<uintptr_t>(cp.gu_p[size_t(e)].data());
        hj.scales = reinterpret_cast<uintptr_t>(cp.gu_s[size_t(e)].data());
        hj.down_payload = reinterpret_cast<uintptr_t>(cp.dn_p[size_t(e)].data());
        hj.down_scales = reinterpret_cast<uintptr_t>(cp.dn_s[size_t(e)].data());
        hj.gain = 1.f;
        hj.down_gain = 1.f;
        hj.rows = M;
        for (int r = 0; r < M; ++r) {
          hj.x_rows[r] = r;
          hj.out_rows[r] = e * M + r;
        }
      }
      gen = cuda::hybrid_next_gen(gen);
      pool.wake();
      std::atomic_thread_fence(std::memory_order_release);
      box->doorbell = gen;
      while (box->ticket != gen && box->ticket != (gen | cuda::kHybridRefused)) {
        std::this_thread::yield();
      }
      std::atomic_thread_fence(std::memory_order_acquire);
      if (box->ticket != gen) {
        std::fprintf(stderr, "HybridPool refused Q4_K MoE visit (ticket=0x%x gen=0x%x)!\n", box->ticket, gen);
        std::exit(1);
      }
    };

    std::printf("\n--- HybridPool Threads = %d (Q4_K Mode 2 whole-expert, panels=%.2f MB / +%.2f%%, repack=%.1f ms) ---\n",
                threads, total_pan_mb, ovh_pct, rep_ms);
    std::printf("  %-3s | %-24s | %9s | %9s | %12s\n", "M", "Mode", "ms/visit", "GB/s raw", "out[0]");
    std::printf("  ----+--------------------------+-----------+-----------+-------------\n");
    for (int M : m_list) {
      // Warmup
      run_one_visit((ring_cursor++) % n_copies, M);
      run_one_visit((ring_cursor++) % n_copies, M);
      std::vector<double> samples;
      samples.reserve(size_t(trials));
      for (int t = 0; t < trials; ++t) {
        const int c = (ring_cursor++) % n_copies;
        const auto t0 = std::chrono::steady_clock::now();
        run_one_visit(c, M);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        samples.push_back(ms);
      }
      const double med_ms = median_ms(samples);
      const double bw = raw_gb / (med_ms / 1000.0);
      std::printf("  %-3d | %-24s | %9.3f | %9.2f | %12.6g\n", M, "hybrid_panel_cu32", med_ms, bw,
                  double(box->out()[0]));
    }
    pool.remove(box);
  }
}

}  // namespace

int main(int argc, char** argv) {
  int trials = 7;
  bool isa_sweep = true;
  bool run_f32 = true;
  bool moe_only = false;
  std::string only_shape;
  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--trials" && i + 1 < argc) trials = std::max(1, std::atoi(argv[++i]));
    else if (arg == "--no-isa-sweep") isa_sweep = false;
    else if (arg == "--no-f32") run_f32 = false;
    else if (arg == "--moe") moe_only = true;
    else if (arg == "--shape" && i + 1 < argc) only_shape = argv[++i];
    else if (arg == "--rows-chunk" && i + 1 < argc) g_rows_chunk = std::max(1, std::atoi(argv[++i]));
    else if (arg == "--cuda-only") g_cuda_only = true;
    else if (arg == "--threads" && i + 1 < argc) g_threads = std::max(1, std::atoi(argv[++i]));
    else if (arg == "--m" && i + 1 < argc) {
      for (const char* p = argv[++i]; *p;) {
        g_m_list.push_back(std::max(1, std::atoi(p)));
        while (*p && *p != ',') ++p;
        if (*p == ',') ++p;
      }
    }
  }

  const cuda::ColdCpu& cpu = cuda::cold_cpu();
  const int n_phys = cuda::cpu_static_threads(0);
  const int n_log = int(std::thread::hardware_concurrency());
  std::printf("q4k_panel_bench: physical_cores=%d logical_threads=%d avx2=%d avx_vnni=%d avx512=%d avx512_vnni=%d\n",
              n_phys, n_log, int(cpu.avx2), int(cpu.avx_vnni), int(cpu.avx512), int(cpu.vnni));
  if (moe_only) {
    std::vector<int> moe_threads;
    const int hybrid_default = std::max(1, n_phys - 1);
    moe_threads.push_back(hybrid_default);
    if (n_phys != hybrid_default) moe_threads.push_back(n_phys);
    std::printf("\nStartup Q4_K panel calibration (measure_q4k_panel_rates, 256 MiB cold DRAM stream):\n");
    for (int t : moe_threads) {
      const cuda::Q4KPanelRates qr = cuda::measure_q4k_panel_rates(t, cuda::cold_fast_isa());
      std::printf("  threads=%2d : bw_gbs=%6.2f GB/s (raw Q4_K), compute=%7.2f GFLOP/s (L2 M=8)\n", t, qr.bw_gbs,
                  qr.gflops);
    }
    const MoeColdShape moe_shapes[] = {
        {"MoE-2048x1024-8E", 2048, 1024, 8},
        {"MoE-4096x1536-8E", 4096, 1536, 8},
    };
    const std::vector<int> moe_m = {1, 4, 8};
    for (const MoeColdShape& sh : moe_shapes) {
      if (!only_shape.empty() && std::string(sh.name).find(only_shape) == std::string::npos) continue;
      bench_hybrid_moe_shape(sh, moe_threads, moe_m, trials);
    }
    return 0;
  }
  std::printf("  Trials per point: %d (median reported; >=900 MB cold layer ring to bypass 96 MB L3)\n", trials);
  std::printf("  PCIe 4.0 x16 reference: 24.0 GB/s | PCIe 5.0 x16 reference: 53.0 GB/s\n");

  std::vector<int> thread_counts;
  for (int t : {1, 4, 8}) {
    if (t <= n_phys) thread_counts.push_back(t);
  }
  if (thread_counts.empty() || thread_counts.back() != n_phys) thread_counts.push_back(n_phys);
  if (g_threads > 0) thread_counts = {g_threads};

  std::printf("\nRaw sequential DRAM read ceiling (512 MiB buffer):\n");
  for (int t : thread_counts) {
    std::printf("  threads=%2d : %6.2f GB/s\n", t, measure_raw_ddr_gbps(t));
  }

  const MlpShape shapes[] = {
      {"Muse-Glimmer-1.5-30B", 6656, 19968, 52},
      {"Qwen3.8-27B", 5120, 17408, 64},
  };
  const std::vector<int> m_list = g_m_list.empty() ? std::vector<int>{1, 2, 4, 6, 8} : g_m_list;

  for (const MlpShape& sh : shapes) {
    if (!only_shape.empty() && std::string(sh.name).find(only_shape) == std::string::npos) continue;
    bench_shape(sh, thread_counts, m_list, trials, run_f32, isa_sweep);
  }
  return 0;
}
