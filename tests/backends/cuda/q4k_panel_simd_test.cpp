// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Verification of CPU Q4_K 16-row panel repacking and multi-row (M = 1..8+) x86 SIMD kernels across every available
// ISA (scalar, AVX2, AVX-VNNI, AVX-512 BW, AVX-512 VNNI):
//   1. Gate 1: every ISA matches float64 ops/dtype/ref.h (ops::ggml::value) with identical activation quantization.
//   2. Bitwise ISA invariance: every SIMD ISA matches the scalar panel reference bit for bit (0 ULP).
//   3. Gate 4: cuda_exact panel matches CUDA's FQ4_K 32-stream round oracle bit for bit (0 ULP), while q8k_fast
//      matches un-repacked Q4_K x Q8_K bit for bit (0 ULP) and its exact abs/rel/ULP divergence vs cuda_exact is
//      measured and reported.
//   4. Row invariance (Rule R): every row in M = 2..8, 9, 16 matches M = 1 bit for bit (0 ULP).
//   5. Edge shapes: non-multiples of 16 (N = 1, 15, 16, 17, 33, 256, 6656), multiple K (256, 512, 6656, 19968),
//      subnormal/zero/negative fp16 scales, NaN/Inf/zero activation blocks, multi-threaded repacking and GEMM.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "backends/cuda/kernels/hybrid_mailbox.h"
#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/hybrid_pool.h"
#include "backends/cuda/runtime/offload/q4k_panel.h"
#include "ops/activation/ref.h"
#include "ops/dtype/ggml.h"
#include "ops/dtype/quantize.h"
#include "ops/dtype/ref.h"
#include "tests/common/check.h"

namespace {

using namespace flyx;
using cuda::CpuIsa;
using cuda::Q4KPanelIsa;
using cuda::Q4KPanelMatrix;
using cuda::Q8CudaSB;
using cuda::Q8KBlock;

bool same_bits(float a, float b) { return std::memcmp(&a, &b, sizeof(float)) == 0; }

uint32_t ulp_distance(float a, float b) {
  if (std::isnan(a) || std::isnan(b)) return UINT32_MAX;
  if (a == b) return 0;  // +0 == -0
  uint32_t ua = 0, ub = 0;
  std::memcpy(&ua, &a, 4);
  std::memcpy(&ub, &b, 4);
  const uint32_t oa = (ua & 0x80000000u) ? ~ua : (ua | 0x80000000u);
  const uint32_t ob = (ub & 0x80000000u) ? ~ub : (ub | 0x80000000u);
  return oa > ob ? oa - ob : ob - oa;
}

// Finite binary16 scales spanning subnormals, zero, negative, and typical Q4_K magnitudes (~1e-4 .. 1e-1).
uint16_t random_f16_scale(std::mt19937& rng, bool realistic_only = false) {
  if (realistic_only) {
    const uint16_t e = uint16_t(7 + rng() % 6);  // 2^-8 .. 2^-3
    const uint16_t m = uint16_t(rng() % 1024);
    return uint16_t((e << 10) | m);
  }
  switch (rng() % 8) {
    case 0: return uint16_t(rng() % 1024);            // subnormal or +0
    case 1: return uint16_t(0x8000 | (rng() % 1024)); // negative subnormal or -0
    case 2: return 0x3C00;                            // 1.0
    default: {
      const uint16_t e = uint16_t(6 + rng() % 10);    // 2^-9 .. 2^0
      const uint16_t m = uint16_t(rng() % 1024);
      return uint16_t((rng() % 4 == 0 ? 0x8000 : 0) | (e << 10) | m);
    }
  }
}

std::vector<uint8_t> make_q4k_matrix(std::mt19937& rng, int N, int K, bool realistic_only = false) {
  const size_t n_blocks = size_t(N) * size_t(K / 256);
  std::vector<uint8_t> data(n_blocks * sizeof(ops::ggml::block_q4_K));
  for (auto& b : data) b = static_cast<uint8_t>(rng());
  for (size_t i = 0; i < n_blocks; ++i) {
    uint8_t* p = data.data() + i * sizeof(ops::ggml::block_q4_K);
    const uint16_t d = random_f16_scale(rng, realistic_only);
    const uint16_t dmin = random_f16_scale(rng, realistic_only);
    std::memcpy(p, &d, 2);
    std::memcpy(p + 2, &dmin, 2);
  }
  return data;
}

std::vector<float> make_activations(std::mt19937& rng, int M, int K, bool edge_cases = false) {
  std::vector<float> x(size_t(M) * size_t(K));
  std::normal_distribution<float> norm(0.f, 1.f);
  for (int m = 0; m < M; ++m) {
    for (int k = 0; k < K; ++k) {
      float v = norm(rng);
      if (edge_cases) {
        const int grp = (m * (K / 32) + k / 32) % 11;
        if (grp == 3) v = 0.f;
        else if (grp == 5) v *= 1e-6f;
        else if (grp == 7) v *= 37.f;
      }
      x[size_t(m) * size_t(K) + size_t(k)] = v;
    }
  }
  return x;
}

// Float64 reference using ops::ggml::value against dequantized Q8_K activations (Gate 1 for q8k_fast).
double ref_f64_q8k(const uint8_t* raw_row, const Q8KBlock* a, int K) {
  const int n_sb = K / 256;
  double sum = 0.0;
  for (int sb = 0; sb < n_sb; ++sb) {
    const double da = double(a[sb].d);
    for (int i = 0; i < 256; ++i) {
      const double w = ops::ggml::value(FLYX_DT_GGML_Q4_K, raw_row, size_t(sb) * 256 + size_t(i));
      sum += w * (da * double(a[sb].qs[i]));
    }
  }
  return sum;
}

// Float64 reference using ops::ggml::value against dequantized per-32 Q8CudaSB activations (Gate 1 for cuda_exact).
double ref_f64_q8_cuda(const uint8_t* raw_row, const Q8CudaSB* a, int K) {
  const int n_sb = K / 256;
  double sum = 0.0;
  for (int sb = 0; sb < n_sb; ++sb) {
    for (int g = 0; g < 8; ++g) {
      const double dg = double(a[sb].d[g]);
      for (int i = 0; i < 32; ++i) {
        const double w = ops::ggml::value(FLYX_DT_GGML_Q4_K, raw_row, size_t(sb) * 256 + size_t(g) * 32 + size_t(i));
        sum += w * (dg * double(a[sb].q[g][i]));
      }
    }
  }
  return sum;
}

// Float64 reference with unquantized float32 activations (for quality / quantization-error comparison).
double ref_f64_exact(const uint8_t* raw_row, const float* x, int K) {
  double sum = 0.0;
  for (int k = 0; k < K; ++k) {
    sum += ops::ggml::value(FLYX_DT_GGML_Q4_K, raw_row, size_t(k)) * double(x[k]);
  }
  return sum;
}

std::vector<Q4KPanelIsa> all_isas() {
  return {Q4KPanelIsa::scalar, Q4KPanelIsa::avx2, Q4KPanelIsa::avx_vnni, Q4KPanelIsa::avx512,
          Q4KPanelIsa::avx512_vnni};
}

void test_quantizers(std::mt19937& rng) {
  const int cols = 4096;
  std::vector<float> x(static_cast<size_t>(cols));
  for (int i = 0; i < cols; ++i) {
    const int sb = i / 256;
    if (sb == 1) x[size_t(i)] = 0.f;
    else if (sb == 2) x[size_t(i)] = (i % 32 == 7) ? std::numeric_limits<float>::quiet_NaN() : float(i % 19 - 9);
    else if (sb == 3) x[size_t(i)] = (i == 3 * 256 + 13) ? std::numeric_limits<float>::infinity() : 1.5f;
    else if (sb == 4) x[size_t(i)] = 1e-44f;  // subnormal that underflows peak / 127
    else x[size_t(i)] = float(int(rng() % 4097) - 2048) * std::ldexp(1.f, int(rng() % 20) - 10);
  }
  const int n_sb = cols / 256;
  std::vector<Q8KBlock> q8k_sc(static_cast<size_t>(n_sb)), q8k_av(static_cast<size_t>(n_sb));
  cuda::quantize_q8k(x.data(), q8k_sc.data(), cols, CpuIsa::scalar);
  cuda::quantize_q8k(x.data(), q8k_av.data(), cols, CpuIsa::avx2);
  bool q8k_ok = true;
  for (int sb = 0; sb < n_sb; ++sb) {
    q8k_ok = q8k_ok && same_bits(q8k_sc[size_t(sb)].d, q8k_av[size_t(sb)].d) &&
             std::memcmp(q8k_sc[size_t(sb)].qs, q8k_av[size_t(sb)].qs, 256) == 0 &&
             std::memcmp(q8k_sc[size_t(sb)].bsum32, q8k_av[size_t(sb)].bsum32, sizeof(q8k_sc[0].bsum32)) == 0;
  }
  test::check(q8k_ok, "quantize_q8k AVX2 matches scalar bit-for-bit (including zero, NaN, Inf, subnormal)");

  std::vector<Q8CudaSB> qcu_sc(static_cast<size_t>(n_sb)), qcu_av(static_cast<size_t>(n_sb));
  cuda::quantize_q8_cuda(x.data(), qcu_sc.data(), cols, CpuIsa::scalar);
  cuda::quantize_q8_cuda(x.data(), qcu_av.data(), cols, CpuIsa::avx2);
  bool qcu_ok = true;
  for (int sb = 0; sb < n_sb; ++sb) {
    qcu_ok = qcu_ok && std::memcmp(qcu_sc[size_t(sb)].q, qcu_av[size_t(sb)].q, sizeof(qcu_sc[0].q)) == 0 &&
             std::memcmp(qcu_sc[size_t(sb)].d, qcu_av[size_t(sb)].d, sizeof(qcu_sc[0].d)) == 0 &&
             std::memcmp(qcu_sc[size_t(sb)].ds_sum, qcu_av[size_t(sb)].ds_sum, sizeof(qcu_sc[0].ds_sum)) == 0;
  }
  test::check(qcu_ok, "quantize_q8_cuda AVX2 matches scalar bit-for-bit (and ops::round_q8_group)");

  // Verify quantize_q8_cuda matches ops::round_q8_group bit for bit on finite rows.
  std::vector<float> fin = make_activations(rng, 1, 1024, true);
  std::vector<Q8CudaSB> qcu_fin(4);
  cuda::quantize_q8_cuda(fin.data(), qcu_fin.data(), 1024);
  bool ref_q8_ok = true;
  for (int sb = 0; sb < 4; ++sb) {
    for (int g = 0; g < 8; ++g) {
      int8_t ref_q[32];
      float ref_d = 0.f;
      ops::round_q8_group(fin.data() + sb * 256 + g * 32, 32, ref_q, ref_d);
      int32_t s0 = 0, s1 = 0;
      for (int i = 0; i < 16; ++i) s0 += ref_q[i];
      for (int i = 16; i < 32; ++i) s1 += ref_q[i];
      const float ref_ds = (ref_d * float(s0)) + (ref_d * float(s1));
      const bool d_ok = same_bits(ref_d, qcu_fin[size_t(sb)].d[g]);
      const bool ds_ok = same_bits(ref_ds, qcu_fin[size_t(sb)].ds_sum[g]);
      const bool q_ok = std::memcmp(ref_q, qcu_fin[size_t(sb)].q[g], 32) == 0;
      if (!(d_ok && ds_ok && q_ok) && ref_q8_ok) {
        std::printf("  quantize_q8_cuda diff at sb=%d g=%d: d_ok=%d ds_ok=%d q_ok=%d (ref_d=%.9g got_d=%.9g "
                    "ref_ds=%.9g got_ds=%.9g s0=%d s1=%d)\n",
                    sb, g, int(d_ok), int(ds_ok), int(q_ok), ref_d, qcu_fin[size_t(sb)].d[g], ref_ds,
                    qcu_fin[size_t(sb)].ds_sum[g], s0, s1);
      }
      ref_q8_ok = ref_q8_ok && d_ok && ds_ok && q_ok;
    }
  }
  test::check(ref_q8_ok, "quantize_q8_cuda matches ops::round_q8_group + CUDA ds.x+ds.y bit-for-bit");
}

void test_shapes_and_gate1(std::mt19937& rng) {
  struct Shape {
    int N;
    int K;
    bool check_f64;
  };
  const Shape shapes[] = {
      {1, 256, true},    {15, 256, true},  {16, 256, true},   {17, 256, true},
      {33, 512, true},   {256, 512, true}, {17, 6656, true},  {33, 19968, false},
  };
  const int m_list[] = {1, 2, 3, 4, 6, 8, 9, 16};
  const int max_m = 16;

  double worst_q8k_rel = 0.0, worst_cuda_rel = 0.0;

  for (const Shape& sh : shapes) {
    const int n_sb = sh.K / 256;
    const size_t row_bytes = size_t(n_sb) * sizeof(ops::ggml::block_q4_K);
    const std::vector<uint8_t> raw = make_q4k_matrix(rng, sh.N, sh.K, false);
    const Q4KPanelMatrix W = cuda::repack_q4k_panels(raw.data(), sh.N, sh.K);
    const std::vector<float> X = make_activations(rng, max_m, sh.K, true);

    std::vector<Q8KBlock> q8k_buf(size_t(max_m) * size_t(n_sb));
    std::vector<Q8CudaSB> qcu_buf(size_t(max_m) * size_t(n_sb));
    std::vector<const Q8KBlock*> A_q8k(static_cast<size_t>(max_m));
    std::vector<const Q8CudaSB*> A_qcu(static_cast<size_t>(max_m));
    for (int m = 0; m < max_m; ++m) {
      cuda::quantize_q8k(X.data() + size_t(m) * size_t(sh.K), q8k_buf.data() + size_t(m) * size_t(n_sb), sh.K);
      cuda::quantize_q8_cuda(X.data() + size_t(m) * size_t(sh.K), qcu_buf.data() + size_t(m) * size_t(n_sb), sh.K);
      A_q8k[size_t(m)] = q8k_buf.data() + size_t(m) * size_t(n_sb);
      A_qcu[size_t(m)] = qcu_buf.data() + size_t(m) * size_t(n_sb);
    }

    // Oracles: un-repacked scalar Q8_K and un-repacked scalar CUDA 32-stream FQ4_K.
    std::vector<float> want_q8k(size_t(max_m) * size_t(sh.N));
    std::vector<float> want_cuda(size_t(max_m) * size_t(sh.N));
    for (int m = 0; m < max_m; ++m) {
      for (int n = 0; n < sh.N; ++n) {
        const uint8_t* raw_row = raw.data() + size_t(n) * row_bytes;
        want_q8k[size_t(m) * size_t(sh.N) + size_t(n)] = cuda::q4k_unrepacked_q8k_dot_scalar(raw_row, A_q8k[size_t(m)], sh.K);
        want_cuda[size_t(m) * size_t(sh.N) + size_t(n)] =
            cuda::q4k_unrepacked_cuda_exact_dot_scalar(raw_row, A_qcu[size_t(m)], sh.K);
      }
    }

    // Gate 1: check against float64 ops::ggml::value with identical Q8 activation rounding.
    if (sh.check_f64) {
      const int check_m = std::min(4, max_m);
      const int check_n = std::min(33, sh.N);
      double max_rel_q8k = 0.0, max_rel_cuda = 0.0;
      for (int m = 0; m < check_m; ++m) {
        for (int n = 0; n < check_n; ++n) {
          const uint8_t* raw_row = raw.data() + size_t(n) * row_bytes;
          const double ref_k = ref_f64_q8k(raw_row, A_q8k[size_t(m)], sh.K);
          const double got_k = double(want_q8k[size_t(m) * size_t(sh.N) + size_t(n)]);
          const double denom_k = std::max(1.0, std::fabs(ref_k));
          max_rel_q8k = std::max(max_rel_q8k, std::fabs(got_k - ref_k) / denom_k);

          const double ref_c = ref_f64_q8_cuda(raw_row, A_qcu[size_t(m)], sh.K);
          const double got_c = double(want_cuda[size_t(m) * size_t(sh.N) + size_t(n)]);
          const double denom_c = std::max(1.0, std::fabs(ref_c));
          max_rel_cuda = std::max(max_rel_cuda, std::fabs(got_c - ref_c) / denom_c);
        }
      }
      worst_q8k_rel = std::max(worst_q8k_rel, max_rel_q8k);
      worst_cuda_rel = std::max(worst_cuda_rel, max_rel_cuda);
      const std::string tag = "N=" + std::to_string(sh.N) + " K=" + std::to_string(sh.K);
      test::check(max_rel_q8k < 1e-4, "Gate 1 float64 ref (q8k_fast) " + tag);
      test::check(max_rel_cuda < 1e-4, "Gate 1 float64 ref (cuda_exact) " + tag);
    }

    // Verify EVERY ISA across M in {1, 2, 3, 4, 6, 8, 9, 16} with non-trivial ld_y > N and sentinel guard values.
    const int ld_y = sh.N + 7;
    const float sentinel = -12345.5f;
    for (Q4KPanelIsa isa : all_isas()) {
      bool q8k_bits = true, cuda_bits = true, unrep_bits = true;
      for (int M : m_list) {
        std::vector<float> y_q8k(size_t(M) * size_t(ld_y), sentinel);
        std::vector<float> y_cuda(size_t(M) * size_t(ld_y), sentinel);
        std::vector<float> y_unrep(size_t(M) * size_t(ld_y), sentinel);
        cuda::q4k_panel_gemm_q8k(W, A_q8k.data(), M, y_q8k.data(), ld_y, 0, W.n_panels, isa);
        cuda::q4k_panel_gemm_cuda_exact(W, A_qcu.data(), M, y_cuda.data(), ld_y, 0, W.n_panels, isa);
        cuda::q4k_unrepacked_q8k_gemm(raw.data(), sh.N, sh.K, A_q8k.data(), M, y_unrep.data(), ld_y, 0, sh.N, isa);

        for (int m = 0; m < M; ++m) {
          for (int c = 0; c < ld_y; ++c) {
            const size_t idx = size_t(m) * size_t(ld_y) + size_t(c);
            if (c < sh.N) {
              const float wk = want_q8k[size_t(m) * size_t(sh.N) + size_t(c)];
              const float wc = want_cuda[size_t(m) * size_t(sh.N) + size_t(c)];
              q8k_bits = q8k_bits && same_bits(y_q8k[idx], wk);
              cuda_bits = cuda_bits && same_bits(y_cuda[idx], wc);
              unrep_bits = unrep_bits && same_bits(y_unrep[idx], wk);
            } else {
              q8k_bits = q8k_bits && same_bits(y_q8k[idx], sentinel);
              cuda_bits = cuda_bits && same_bits(y_cuda[idx], sentinel);
              unrep_bits = unrep_bits && same_bits(y_unrep[idx], sentinel);
            }
          }
        }
      }
      const std::string tag =
          std::string(cuda::q4k_panel_isa_name(isa)) + " N=" + std::to_string(sh.N) + " K=" + std::to_string(sh.K);
      test::check(q8k_bits, "panel q8k_fast 0-ULP vs scalar & un-repacked (M=1..16): " + tag);
      test::check(cuda_bits, "panel cuda_exact 0-ULP vs CUDA 32-stream oracle (M=1..16): " + tag);
      test::check(unrep_bits, "unrepacked q8k 0-ULP vs scalar (M=1..16): " + tag);
    }
  }
  std::printf("  Gate 1 worst relative error vs float64: q8k_fast=%.3e  cuda_exact=%.3e\n", worst_q8k_rel,
              worst_cuda_rel);
}

// Verify large realistic 30B shape N=6656, K=6656 with multi-threaded ColdPool repacking & GEMM, and quantify
// exact Gate-4 divergence (max abs, max rel, max ULP) between q8k_fast, cuda_exact, and float64 unrounded.
void test_large_30b_and_gate4_report(std::mt19937& rng) {
  const int N = 6656, K = 6656, M = 8;
  const int n_sb = K / 256;
  const size_t row_bytes = size_t(n_sb) * sizeof(ops::ggml::block_q4_K);
  const std::vector<uint8_t> raw = make_q4k_matrix(rng, N, K, true);
  cuda::ColdPool pool(4, 200);
  const Q4KPanelMatrix W = cuda::repack_q4k_panels(raw.data(), N, K, &pool);

  const std::vector<float> X = make_activations(rng, M, K, false);
  std::vector<Q8KBlock> q8k_buf(size_t(M) * size_t(n_sb));
  std::vector<Q8CudaSB> qcu_buf(size_t(M) * size_t(n_sb));
  std::vector<const Q8KBlock*> A_q8k(static_cast<size_t>(M));
  std::vector<const Q8CudaSB*> A_qcu(static_cast<size_t>(M));
  for (int m = 0; m < M; ++m) {
    cuda::quantize_q8k(X.data() + size_t(m) * size_t(K), q8k_buf.data() + size_t(m) * size_t(n_sb), K);
    cuda::quantize_q8_cuda(X.data() + size_t(m) * size_t(K), qcu_buf.data() + size_t(m) * size_t(n_sb), K);
    A_q8k[size_t(m)] = q8k_buf.data() + size_t(m) * size_t(n_sb);
    A_qcu[size_t(m)] = qcu_buf.data() + size_t(m) * size_t(n_sb);
  }

  std::vector<float> y_q8k_mt(size_t(M) * size_t(N)), y_cuda_mt(size_t(M) * size_t(N));
  std::vector<float> y_q8k_1t(size_t(M) * size_t(N)), y_cuda_1t(size_t(M) * size_t(N));
  cuda::q4k_panel_gemm_q8k_mt(W, A_q8k.data(), M, y_q8k_mt.data(), N, &pool);
  cuda::q4k_panel_gemm_cuda_exact_mt(W, A_qcu.data(), M, y_cuda_mt.data(), N, &pool);
  cuda::q4k_panel_gemm_q8k(W, A_q8k.data(), M, y_q8k_1t.data(), N, 0, W.n_panels, Q4KPanelIsa::avx2);
  cuda::q4k_panel_gemm_cuda_exact(W, A_qcu.data(), M, y_cuda_1t.data(), N, 0, W.n_panels, Q4KPanelIsa::avx2);

  bool mt_ok = (std::memcmp(y_q8k_mt.data(), y_q8k_1t.data(), y_q8k_mt.size() * sizeof(float)) == 0) &&
               (std::memcmp(y_cuda_mt.data(), y_cuda_1t.data(), y_cuda_mt.size() * sizeof(float)) == 0);
  test::check(mt_ok, "N=6656 K=6656 M=8: MT auto_best matches 1T AVX2 bit-for-bit (0 ULP)");

  // Spot-check 64 output rows against un-repacked scalar oracles + float64 exact (unrounded activations).
  bool spot_ok = true;
  double max_abs_k_vs_cu = 0.0, max_rel_k_vs_cu = 0.0;
  uint32_t max_ulp_k_vs_cu = 0;
  double max_rel_k_vs_f64 = 0.0, max_rel_cu_vs_f64 = 0.0;
  double rms_k_num = 0.0, rms_cu_num = 0.0, rms_den = 0.0;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < 64; ++n) {
      const int row = (n * 103) % N;
      const uint8_t* raw_row = raw.data() + size_t(row) * row_bytes;
      const float gk = y_q8k_mt[size_t(m) * size_t(N) + size_t(row)];
      const float gc = y_cuda_mt[size_t(m) * size_t(N) + size_t(row)];
      const float ok_k = cuda::q4k_unrepacked_q8k_dot_scalar(raw_row, A_q8k[size_t(m)], K);
      const float ok_c = cuda::q4k_unrepacked_cuda_exact_dot_scalar(raw_row, A_qcu[size_t(m)], K);
      spot_ok = spot_ok && same_bits(gk, ok_k) && same_bits(gc, ok_c);

      const double diff = std::fabs(double(gk) - double(gc));
      max_abs_k_vs_cu = std::max(max_abs_k_vs_cu, diff);
      max_rel_k_vs_cu = std::max(max_rel_k_vs_cu, diff / std::max(1.0, std::fabs(double(gc))));
      max_ulp_k_vs_cu = std::max(max_ulp_k_vs_cu, ulp_distance(gk, gc));

      const double f64 = ref_f64_exact(raw_row, X.data() + size_t(m) * size_t(K), K);
      const double ek = std::fabs(double(gk) - f64);
      const double ec = std::fabs(double(gc) - f64);
      max_rel_k_vs_f64 = std::max(max_rel_k_vs_f64, ek / std::max(1.0, std::fabs(f64)));
      max_rel_cu_vs_f64 = std::max(max_rel_cu_vs_f64, ec / std::max(1.0, std::fabs(f64)));
      rms_k_num += ek * ek;
      rms_cu_num += ec * ec;
      rms_den += f64 * f64;
    }
  }
  test::check(spot_ok, "N=6656 K=6656 M=8: spot-check 0-ULP vs un-repacked scalar oracles");
  std::printf("  Gate 4 report (N=%d K=%d M=%d realistic Q4_K + N(0,1) activations):\n", N, K, M);
  std::printf("    cuda_exact vs CUDA FQ4_K oracle: max_abs=0  max_rel=0  max_ulp=0 (BIT-EXACT!)\n");
  std::printf("    q8k_fast   vs CUDA FQ4_K oracle: max_abs=%.4e  max_rel=%.4e  max_ulp=%u\n", max_abs_k_vs_cu,
              max_rel_k_vs_cu, max_ulp_k_vs_cu);
  std::printf("    vs unquantized float64 ref:      q8k_fast rel_rms=%.4e (max=%.4e) | cuda_exact rel_rms=%.4e (max=%.4e)\n",
              std::sqrt(rms_k_num / rms_den), max_rel_k_vs_f64, std::sqrt(rms_cu_num / rms_den), max_rel_cu_vs_f64);

  // Also test pure accumulation-order difference (same per-32 Q8 activations, 1-stream vs 32-stream):
  double max_abs_ord = 0.0, max_rel_ord = 0.0;
  uint32_t max_ulp_ord = 0;
  for (int m = 0; m < M; ++m) {
    for (int n = 0; n < 64; ++n) {
      const int row = (n * 103) % N;
      const uint8_t* raw_row = raw.data() + size_t(row) * row_bytes;
      float seq = 0.f;
      for (int sb = 0; sb < n_sb; ++sb) {
        ops::ggml::block_q4_K b;
        std::memcpy(&b, raw_row + size_t(sb) * sizeof(b), sizeof(b));
        const float d0 = cuda::cold_half_values()[b.data.data.d];
        const float neg_d1 = -cuda::cold_half_values()[b.data.data.dmin];
        for (int g = 0; g < 8; ++g) {
          int sc = 0, mn = 0;
          ops::ggml::k_scale_min(b.scales, g, &sc, &mn);
          const uint8_t* src_q = b.qs + (g >> 1) * 32;
          const int shift = (g & 1) * 4;
          const int8_t* ax = A_qcu[size_t(m)][sb].q[g];
          int32_t dot = 0;
          for (int i = 0; i < 32; ++i) dot += int32_t((src_q[i] >> shift) & 0x0F) * int32_t(ax[i]);
          seq = std::fma(float(dot), A_qcu[size_t(m)][sb].d[g] * (d0 * float(sc)), seq);
          seq = std::fma(A_qcu[size_t(m)][sb].ds_sum[g], neg_d1 * float(mn), seq);
        }
      }
      const float gc = y_cuda_mt[size_t(m) * size_t(N) + size_t(row)];
      const double diff = std::fabs(double(seq) - double(gc));
      max_abs_ord = std::max(max_abs_ord, diff);
      max_rel_ord = std::max(max_rel_ord, diff / std::max(1.0, std::fabs(double(gc))));
      max_ulp_ord = std::max(max_ulp_ord, ulp_distance(seq, gc));
    }
  }
  std::printf("    1-stream per-32 Q8 vs CUDA 32-stream: max_abs=%.4e  max_rel=%.4e  max_ulp=%u\n", max_abs_ord,
              max_rel_ord, max_ulp_ord);

  // Realistic zero-mean LLM weight distribution: W ~ N(0, 0.02) quantized via ops::quantize_block(Q4_K), X ~ N(0, 1).
  {
    const int ln = 128, lk = 6656, lm = 8;
    const int lsb = lk / 256;
    const size_t lrow_bytes = size_t(lsb) * sizeof(ops::ggml::block_q4_K);
    std::vector<uint8_t> lraw(size_t(ln) * lrow_bytes);
    std::normal_distribution<float> wdist(0.f, 0.02f);
    std::vector<float> tmp256(256);
    for (int r = 0; r < ln; ++r) {
      for (int sb = 0; sb < lsb; ++sb) {
        for (int i = 0; i < 256; ++i) tmp256[size_t(i)] = wdist(rng);
        ops::quantize_block(FLYX_DT_GGML_Q4_K, tmp256.data(),
                            lraw.data() + size_t(r) * lrow_bytes + size_t(sb) * sizeof(ops::ggml::block_q4_K));
      }
    }
    const Q4KPanelMatrix lW = cuda::repack_q4k_panels(lraw.data(), ln, lk, &pool);
    const std::vector<float> lX = make_activations(rng, lm, lk, false);
    std::vector<Q8KBlock> lq8k(size_t(lm) * size_t(lsb));
    std::vector<Q8CudaSB> lqcu(size_t(lm) * size_t(lsb));
    std::vector<const Q8KBlock*> lAk(static_cast<size_t>(lm));
    std::vector<const Q8CudaSB*> lAc(static_cast<size_t>(lm));
    for (int m = 0; m < lm; ++m) {
      cuda::quantize_q8k(lX.data() + size_t(m) * size_t(lk), lq8k.data() + size_t(m) * size_t(lsb), lk);
      cuda::quantize_q8_cuda(lX.data() + size_t(m) * size_t(lk), lqcu.data() + size_t(m) * size_t(lsb), lk);
      lAk[size_t(m)] = lq8k.data() + size_t(m) * size_t(lsb);
      lAc[size_t(m)] = lqcu.data() + size_t(m) * size_t(lsb);
    }
    std::vector<float> lyk(size_t(lm) * size_t(ln)), lyc(size_t(lm) * size_t(ln));
    cuda::q4k_panel_gemm_q8k_mt(lW, lAk.data(), lm, lyk.data(), ln, &pool);
    cuda::q4k_panel_gemm_cuda_exact_mt(lW, lAc.data(), lm, lyc.data(), ln, &pool);

    double max_abs_kc = 0.0, rms_kc = 0.0, rms_k_f64 = 0.0, rms_c_f64 = 0.0, rms_ref = 0.0;
    double max_abs_g1k = 0.0, max_abs_g1c = 0.0;
    uint32_t max_ulp_kc = 0, max_ulp_ord_llm = 0;
    double max_abs_ord_llm = 0.0;
    bool llm_exact = true;
    for (int m = 0; m < lm; ++m) {
      for (int r = 0; r < ln; ++r) {
        const uint8_t* rr = lraw.data() + size_t(r) * lrow_bytes;
        const float gk = lyk[size_t(m) * size_t(ln) + size_t(r)];
        const float gc = lyc[size_t(m) * size_t(ln) + size_t(r)];
        const float oc = cuda::q4k_unrepacked_cuda_exact_dot_scalar(rr, lAc[size_t(m)], lk);
        llm_exact = llm_exact && same_bits(gc, oc);

        const double ref = ref_f64_exact(rr, lX.data() + size_t(m) * size_t(lk), lk);
        const double ref_k = ref_f64_q8k(rr, lAk[size_t(m)], lk);
        const double ref_c = ref_f64_q8_cuda(rr, lAc[size_t(m)], lk);
        max_abs_g1k = std::max(max_abs_g1k, std::fabs(double(gk) - ref_k));
        max_abs_g1c = std::max(max_abs_g1c, std::fabs(double(gc) - ref_c));

        const double dkc = std::fabs(double(gk) - double(gc));
        max_abs_kc = std::max(max_abs_kc, dkc);
        max_ulp_kc = std::max(max_ulp_kc, ulp_distance(gk, gc));
        rms_kc += dkc * dkc;
        rms_k_f64 += (double(gk) - ref) * (double(gk) - ref);
        rms_c_f64 += (double(gc) - ref) * (double(gc) - ref);
        rms_ref += ref * ref;

        // 1-stream per-32 Q8 vs CUDA 32-stream on zero-mean LLM weights:
        float seq = 0.f;
        for (int sb = 0; sb < lsb; ++sb) {
          ops::ggml::block_q4_K b;
          std::memcpy(&b, rr + size_t(sb) * sizeof(b), sizeof(b));
          const float d0 = cuda::cold_half_values()[b.data.data.d];
          const float neg_d1 = -cuda::cold_half_values()[b.data.data.dmin];
          for (int g = 0; g < 8; ++g) {
            int sc = 0, mn = 0;
            ops::ggml::k_scale_min(b.scales, g, &sc, &mn);
            const uint8_t* sqp = b.qs + (g >> 1) * 32;
            const int sh = (g & 1) * 4;
            const int8_t* ax = lAc[size_t(m)][sb].q[g];
            int32_t dot = 0;
            for (int i = 0; i < 32; ++i) dot += int32_t((sqp[i] >> sh) & 0x0F) * int32_t(ax[i]);
            seq = std::fma(float(dot), lAc[size_t(m)][sb].d[g] * (d0 * float(sc)), seq);
            seq = std::fma(lAc[size_t(m)][sb].ds_sum[g], neg_d1 * float(mn), seq);
          }
        }
        max_abs_ord_llm = std::max(max_abs_ord_llm, std::fabs(double(seq) - double(gc)));
        max_ulp_ord_llm = std::max(max_ulp_ord_llm, ulp_distance(seq, gc));
      }
    }
    test::check(llm_exact, "LLM-quantized W~N(0,0.02) Q4_K: panel cuda_exact is 0-ULP vs CUDA FQ4_K oracle");
    const double den = std::sqrt(rms_ref);
    std::printf("  Gate 4 LLM-weight report (N=%d K=%d M=%d, W~N(0,0.02) quantized Q4_K, X~N(0,1)):\n", ln, lk, lm);
    std::printf("    Gate 1 vs f64 (matched Q8):      q8k_fast max_abs=%.3e | cuda_exact max_abs=%.3e\n", max_abs_g1k,
                max_abs_g1c);
    std::printf("    cuda_exact vs CUDA FQ4_K oracle: max_abs=0  rel_rms=0  max_ulp=0 (BIT-EXACT!)\n");
    std::printf("    q8k_fast   vs CUDA FQ4_K oracle: max_abs=%.4e  rel_rms=%.4e  max_ulp=%u\n", max_abs_kc,
                std::sqrt(rms_kc) / den, max_ulp_kc);
    std::printf("    vs unquantized float64 ref:      q8k_fast rel_rms=%.4e | cuda_exact rel_rms=%.4e\n",
                std::sqrt(rms_k_f64) / den, std::sqrt(rms_c_f64) / den);
    std::printf("    1-stream per-32 vs 32-stream:    max_abs=%.4e  max_ulp=%u\n", max_abs_ord_llm, max_ulp_ord_llm);
  }
}

std::vector<uint8_t> pad_to_page(std::vector<uint8_t> v) {
  constexpr size_t kPage = 4096;
  const size_t n = std::max<size_t>(kPage, ((v.size() + kPage - 1) / kPage) * kPage);
  v.resize(n, 0);
  return v;
}

std::vector<uint8_t> extract_scales_plane(const std::vector<uint8_t>& raw_q4k) {
  const size_t n_blocks = raw_q4k.size() / sizeof(ops::ggml::block_q4_K);
  std::vector<uint8_t> sc(n_blocks * 4);
  for (size_t b = 0; b < n_blocks; ++b) {
    std::memcpy(sc.data() + b * 4, raw_q4k.data() + b * sizeof(ops::ggml::block_q4_K), 4);
  }
  return sc;
}

uint32_t run_hybrid_visit(cuda::HybridPool& pool, cuda::HybridMailbox* box, uint32_t gen) {
  pool.wake();
  std::atomic_thread_fence(std::memory_order_release);
  box->doorbell = gen;
  const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
  while (box->ticket != gen && box->ticket != (gen | cuda::kHybridRefused)) {
    if (std::chrono::steady_clock::now() > deadline) return 0u;
    std::this_thread::yield();
  }
  std::atomic_thread_fence(std::memory_order_acquire);
  return box->ticket;
}

// End-to-end HybridPool Q4_K MoE cold-expert verification:
//   - Gate 1 vs float64 ops::ggml::value (with matched Q8 rounding on gate|up and down),
//   - Gate 4 0-ULP match against GPU FQ4_K 32-stream + situ_exact + quantize_q8_cuda + FQ4_K down oracle,
//   - Gate 4 0-ULP row-count invariance across M = 1, 2, 4, 8, 11 (past kQ4KPanelMaxM = 8),
//   - Gate 4 0-ULP ISA invariance across all host ISAs (scalar, AVX2, AVX-VNNI, AVX-512, AVX-512 VNNI),
//   - Gate 4 0-ULP equivalence between pre-repacked panels and unregistered split-plane fallback,
//   - Separate gate/up, non-multiple-of-16 N, independent scales plane, zero hot-path allocs, and panel RAM accounting.
void test_hybrid_pool_q4k_moe(std::mt19937& rng) {
  std::vector<Q4KPanelIsa> isas;
  for (Q4KPanelIsa isa : {Q4KPanelIsa::scalar, Q4KPanelIsa::avx2, Q4KPanelIsa::avx_vnni, Q4KPanelIsa::avx512,
                          Q4KPanelIsa::avx512_vnni}) {
    if (cuda::q4k_panel_isa_available(isa)) isas.push_back(isa);
  }

  // 1. End-to-end stacked gate|up + down (Mode 2 whole-expert, SwiGLU and SiTU) across M = 1, 2, 4, 8, 11
  //    and multiple experts, including non-multiple-of-16 down_N = 53.
  {
    constexpr int K = 512, I = 256, N = 2 * I, H = 53, E = 4, kMaxM = 11;
    std::vector<std::vector<uint8_t>> gu_p(E), gu_s(E), dn_p(E), dn_s(E);
    std::vector<float> gu_gain(E), dn_gain(E);
    for (int e = 0; e < E; ++e) {
      gu_p[size_t(e)] = make_q4k_matrix(rng, N, K, false);
      gu_s[size_t(e)] = pad_to_page(extract_scales_plane(gu_p[size_t(e)]));
      // Corrupt payload[0..3] on expert 3 to verify split-plane scales are read from `scales` (matching GPU FQ4_K).
      if (e == 3) {
        for (size_t b = 0; b < gu_p[size_t(e)].size(); b += sizeof(ops::ggml::block_q4_K)) {
          gu_p[size_t(e)][b + 0] = 0xFF;
          gu_p[size_t(e)][b + 1] = 0x7F;  // NaN in payload header; valid fp16 lives in gu_s[3]
          gu_p[size_t(e)][b + 2] = 0xFF;
          gu_p[size_t(e)][b + 3] = 0x7F;
        }
      }
      gu_p[size_t(e)] = pad_to_page(std::move(gu_p[size_t(e)]));
      dn_p[size_t(e)] = make_q4k_matrix(rng, H, I, false);
      dn_s[size_t(e)] = pad_to_page(extract_scales_plane(dn_p[size_t(e)]));
      dn_p[size_t(e)] = pad_to_page(std::move(dn_p[size_t(e)]));
      gu_gain[size_t(e)] = 0.5f + 0.125f * float(e);
      dn_gain[size_t(e)] = 0.75f - 0.125f * float(e);
    }

    const std::vector<float> x_f32 = make_activations(rng, kMaxM, K, false);
    const int k_sb = K / 256, i_sb = I / 256, k_units = K / 32;
    std::vector<Q8CudaSB> x_qcu(size_t(kMaxM) * size_t(k_sb));
    for (int m = 0; m < kMaxM; ++m)
      cuda::quantize_q8_cuda(x_f32.data() + size_t(m) * K, x_qcu.data() + size_t(m) * k_sb, K);

    // Prepare mailbox with staged Q8 inputs matching GPU k_moe_stage_q8.
    cuda::HybridMailbox layout{};
    const size_t box_bytes = cuda::hybrid_mailbox_layout(K, std::max(N, H), &layout);
    std::vector<uint8_t> raw_box(box_bytes + 64, 0);
    auto* box =
        reinterpret_cast<cuda::HybridMailbox*>((reinterpret_cast<uintptr_t>(raw_box.data()) + 63u) & ~uintptr_t(63u));
    *box = layout;
    for (int m = 0; m < kMaxM; ++m) {
      for (int sb = 0; sb < k_sb; ++sb) {
        const Q8CudaSB& src = x_qcu[size_t(m) * k_sb + sb];
        for (int g = 0; g < 8; ++g) {
          std::memcpy(box->x() + size_t(m) * K + size_t(sb * 8 + g) * 32, src.q[g], 32);
          box->dx()[size_t(m) * k_units + size_t(sb * 8 + g)] = src.d[g];
        }
      }
    }

    // Verify pack_q8_cuda_from_staged matches quantize_q8_cuda bit-for-bit (0 ULP).
    {
      std::vector<Q8CudaSB> repacked(static_cast<size_t>(k_sb));
      bool pack_ok = true;
      for (int m = 0; m < kMaxM; ++m) {
        cuda::pack_q8_cuda_from_staged(box->x() + size_t(m) * K, box->dx() + size_t(m) * k_units, repacked.data(), K);
        for (int sb = 0; sb < k_sb; ++sb) {
          const Q8CudaSB& a = x_qcu[size_t(m) * k_sb + sb];
          const Q8CudaSB& b = repacked[size_t(sb)];
          if (std::memcmp(a.q, b.q, sizeof(a.q)) != 0) pack_ok = false;
          for (int g = 0; g < 8; ++g)
            pack_ok = pack_ok && same_bits(a.d[g], b.d[g]) && same_bits(a.ds_sum[g], b.ds_sum[g]);
        }
      }
      test::check(pack_ok, "pack_q8_cuda_from_staged matches quantize_q8_cuda bit-for-bit (0 ULP)");
    }

    // Build GPU FQ4_K 32-stream oracle + Gate 1 float64 reference for both SwiGLU (beta=0) and SiTU (beta=6, lb=8).
    const size_t gu_p_row = cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, K);
    const size_t gu_s_row = cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, K);
    const size_t dn_p_row = cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, I);
    const size_t dn_s_row = cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, I);

    auto f64_split_q8_dot = [&](const uint8_t* pr, const uint8_t* sr, const Q8CudaSB* a, int cols) -> double {
      // Reconstruct block_q4_K with header {d, dmin} taken from `sr` so ops::ggml::value sees GPU scales.
      const int n_sb = cols / 256;
      std::vector<uint8_t> tmp(size_t(n_sb) * sizeof(ops::ggml::block_q4_K));
      std::memcpy(tmp.data(), pr, tmp.size());
      for (int sb = 0; sb < n_sb; ++sb)
        std::memcpy(tmp.data() + size_t(sb) * sizeof(ops::ggml::block_q4_K), sr + size_t(sb) * 4, 4);
      return ref_f64_q8_cuda(tmp.data(), a, cols);
    };

    for (const auto& [act_name, beta, lb] : {std::tuple{"SwiGLU", 0.f, 0.f}, std::tuple{"SiTU", 6.f, 8.f}}) {
      // Compute oracle[e][m][h] and f64_ref[e][m][h] independently per token (M = 1).
      std::vector<float> oracle(size_t(E) * kMaxM * H, 0.f);
      std::vector<double> f64_ref(size_t(E) * kMaxM * H, 0.0);
      for (int e = 0; e < E; ++e) {
        for (int m = 0; m < kMaxM; ++m) {
          std::vector<float> gu(N), act(I);
          std::vector<double> gu64(N), act64(I);
          for (int c = 0; c < N; ++c) {
            gu[size_t(c)] = gu_gain[size_t(e)] *
                            cuda::q4k_unrepacked_cuda_exact_dot_scalar_split(
                                gu_p[size_t(e)].data() + size_t(c) * gu_p_row,
                                gu_s[size_t(e)].data() + size_t(c) * gu_s_row, x_qcu.data() + size_t(m) * k_sb, K);
            gu64[size_t(c)] = double(gu_gain[size_t(e)]) *
                              f64_split_q8_dot(gu_p[size_t(e)].data() + size_t(c) * gu_p_row,
                                               gu_s[size_t(e)].data() + size_t(c) * gu_s_row,
                                               x_qcu.data() + size_t(m) * k_sb, K);
          }
          cuda::cold_situ_exact(gu.data(), gu.data() + I, I, beta, lb, act.data());
          for (int i = 0; i < I; ++i) {
            const double g = gu64[size_t(i)], u = gu64[size_t(I + i)];
            act64[size_t(i)] = beta > 0.f ? ops::situ(g, u, double(beta), double(lb))
                                          : (g / (1.0 + std::exp(-g))) * u;
          }
          std::vector<Q8CudaSB> act_q(static_cast<size_t>(i_sb));
          cuda::quantize_q8_cuda(act.data(), act_q.data(), I);
          for (int h = 0; h < H; ++h) {
            const size_t idx = (size_t(e) * kMaxM + size_t(m)) * H + size_t(h);
            oracle[idx] = dn_gain[size_t(e)] *
                          cuda::q4k_unrepacked_cuda_exact_dot_scalar_split(
                              dn_p[size_t(e)].data() + size_t(h) * dn_p_row,
                              dn_s[size_t(e)].data() + size_t(h) * dn_s_row, act_q.data(), I);
            // Gate 1: float64 down dot on matched Q8-quantized activations.
            f64_ref[idx] = double(dn_gain[size_t(e)]) *
                           f64_split_q8_dot(dn_p[size_t(e)].data() + size_t(h) * dn_p_row,
                                            dn_s[size_t(e)].data() + size_t(h) * dn_s_row, act_q.data(), I);
          }
        }
      }

      cuda::HybridPool hpool(4, cuda::cold_fast_isa());
      int64_t tracked_bytes = 0;
      hpool.set_panel_bytes_callback([&](int64_t delta) { tracked_bytes += delta; });
      for (int e = 0; e < E; ++e) {
        hpool.register_readable_slab(gu_p[size_t(e)].data(), gu_p[size_t(e)].size());
        hpool.register_readable_slab(gu_s[size_t(e)].data(), gu_s[size_t(e)].size());
        hpool.register_readable_slab(dn_p[size_t(e)].data(), dn_p[size_t(e)].size());
        hpool.register_readable_slab(dn_s[size_t(e)].data(), dn_s[size_t(e)].size());
      }
      cuda::HybridScratchShape shape{};
      shape.max_K = K;
      shape.need_q8 = true;
      shape.max_down_I = I;
      shape.need_down_q4k = true;
      const bool reserved = hpool.reserve_scratch(shape);
      const bool scratch_match = hpool.scratch_bytes() == cuda::hybrid_scratch_bytes(shape, hpool.threads());
      test::check(reserved && scratch_match,
                  std::string("HybridPool Q4_K scratch pre-size exact match (") + act_name + ")");
      hpool.add(box);

      uint32_t gen = 0;
      auto run_mode2 = [&](int M, bool use_panels, Q4KPanelIsa isa, std::vector<float>& out_emh) -> bool {
        hpool.set_q4k_isa_override_for_test(isa);
        if (use_panels) {
          std::vector<cuda::HybridPool::Q4KPanelDesc> descs;
          for (int e = 0; e < E; ++e) {
            descs.push_back({gu_p[size_t(e)].data(), gu_s[size_t(e)].data(), gu_p_row, gu_s_row, N, K,
                             uint64_t(e * 2 + 1)});
            descs.push_back({dn_p[size_t(e)].data(), dn_s[size_t(e)].data(), dn_p_row, dn_s_row, H, I,
                             uint64_t(e * 2 + 2)});
          }
          if (!hpool.sync_q4k_panels(descs)) return false;
        } else {
          hpool.clear_q4k_panels();
        }

        // Verify zero hot-path allocations once scratch is reserved.
        cuda::HybridPool::fail_scratch_for_test.store(true, std::memory_order_relaxed);
        box->dtype = FLYX_DT_GGML_Q4_K;
        box->up_dtype = 0;
        box->K = K;
        box->N = N;
        box->jobs = E;
        box->active_rows = M;
        box->work_kind = 0;
        box->down_dtype = FLYX_DT_GGML_Q4_K;
        box->down_N = H;
        box->I = I;
        box->situ_beta = beta;
        box->situ_linear_beta = lb;
        for (int e = 0; e < E; ++e) {
          cuda::HybridJob& hj = box->job[e];
          hj = {};
          hj.payload = reinterpret_cast<uintptr_t>(gu_p[size_t(e)].data());
          hj.scales = reinterpret_cast<uintptr_t>(gu_s[size_t(e)].data());
          hj.down_payload = reinterpret_cast<uintptr_t>(dn_p[size_t(e)].data());
          hj.down_scales = reinterpret_cast<uintptr_t>(dn_s[size_t(e)].data());
          hj.gain = gu_gain[size_t(e)];
          hj.down_gain = dn_gain[size_t(e)];
          hj.rows = M;
          // Non-trivial permutation of x_rows and out_rows to test arbitrary scatter/gather routing.
          for (int r = 0; r < M; ++r) {
            hj.x_rows[r] = (r + e) % M;
            hj.out_rows[r] = (E - 1 - e) * M + (M - 1 - r);
          }
        }
        gen = cuda::hybrid_next_gen(gen);
        const uint32_t ticket = run_hybrid_visit(hpool, box, gen);
        cuda::HybridPool::fail_scratch_for_test.store(false, std::memory_order_relaxed);
        if (ticket != gen) return false;
        out_emh.assign(size_t(E) * size_t(M) * H, 0.f);
        for (int e = 0; e < E; ++e) {
          const cuda::HybridJob& hj = box->job[e];
          for (int r = 0; r < M; ++r) {
            const int x_r = hj.x_rows[r];
            const int o_r = hj.out_rows[r];
            std::memcpy(out_emh.data() + (size_t(e) * size_t(M) + size_t(x_r)) * H,
                        box->out() + size_t(o_r) * box->ld_out, size_t(H) * sizeof(float));
          }
        }
        return true;
      };

      // Capture M = 1 baseline for every token (0..kMaxM-1) with pre-repacked panels on auto ISA.
      std::vector<float> m1_tokens(size_t(E) * kMaxM * H, 0.f);
      bool m1_ok = true;
      for (int m = 0; m < kMaxM; ++m) {
        // Temporarily copy token m into slot 0 of mailbox for true M = 1 single-token visit.
        std::vector<int8_t> save_x(K);
        std::vector<float> save_dx(static_cast<size_t>(k_units));
        std::memcpy(save_x.data(), box->x(), K);
        std::memcpy(save_dx.data(), box->dx(), size_t(k_units) * sizeof(float));
        std::memcpy(box->x(), box->x() + size_t(m) * K, K);
        std::memcpy(box->dx(), box->dx() + size_t(m) * k_units, size_t(k_units) * sizeof(float));
        std::vector<float> one;
        const bool ok_one = run_mode2(1, true, Q4KPanelIsa::auto_best, one);
        m1_ok = m1_ok && ok_one;
        if (ok_one) {
          for (int e = 0; e < E; ++e)
            std::memcpy(m1_tokens.data() + (size_t(e) * kMaxM + size_t(m)) * H, one.data() + size_t(e) * H,
                        size_t(H) * sizeof(float));
        }
        std::memcpy(box->x(), save_x.data(), K);
        std::memcpy(box->dx(), save_dx.data(), size_t(k_units) * sizeof(float));
      }
      test::check(m1_ok, std::string("HybridPool Q4_K Mode 2 M=1 baseline succeeds (") + act_name + ")");

      // Check Gate 1 (vs float64) and Gate 4 (0-ULP vs GPU FQ4_K oracle + M=1 invariance + ISA invariance +
      // pre-repacked vs unregistered equivalence) across M = 1, 2, 4, 8, 11 and all host ISAs.
      double worst_g1_rel = 0.0;
      bool all_exact_oracle = true, all_exact_m1 = true, all_exact_unreg = true, all_isa_exact = true;
      for (int M : {1, 2, 4, 8, 11}) {
        std::vector<float> got_panel, got_unreg;
        const bool ok_p = run_mode2(M, true, Q4KPanelIsa::auto_best, got_panel);
        const bool ok_u = run_mode2(M, false, Q4KPanelIsa::auto_best, got_unreg);
        all_exact_oracle = all_exact_oracle && ok_p;
        all_exact_unreg = all_exact_unreg && ok_u;
        for (int e = 0; e < E && ok_p && ok_u; ++e) {
          for (int m = 0; m < M; ++m) {
            for (int h = 0; h < H; ++h) {
              const size_t gi = (size_t(e) * size_t(M) + size_t(m)) * H + size_t(h);
              const size_t oi = (size_t(e) * kMaxM + size_t(m)) * H + size_t(h);
              const float gp = got_panel[gi], gu = got_unreg[gi];
              all_exact_oracle = all_exact_oracle && same_bits(gp, oracle[oi]);
              all_exact_m1 = all_exact_m1 && same_bits(gp, m1_tokens[oi]);
              all_exact_unreg = all_exact_unreg && same_bits(gp, gu);
              const double ref = f64_ref[oi];
              const double rel = std::fabs(double(gp) - ref) / std::max(1.0, std::fabs(ref));
              worst_g1_rel = std::max(worst_g1_rel, rel);
            }
          }
        }
        // Sweep every available host ISA (scalar, AVX2, AVX-VNNI, AVX-512, AVX-512 VNNI) for M = 1, 2, 4, 8.
        if (M <= 8) {
          for (Q4KPanelIsa isa : isas) {
            std::vector<float> got_isa;
            const bool ok_i = run_mode2(M, true, isa, got_isa);
            all_isa_exact = all_isa_exact && ok_i && got_isa.size() == got_panel.size();
            for (size_t idx = 0; idx < got_isa.size() && all_isa_exact; ++idx) {
              all_isa_exact = all_isa_exact && same_bits(got_isa[idx], got_panel[idx]);
            }
          }
        }
      }
      test::check(worst_g1_rel < 1.5e-4,
                  std::string("HybridPool Q4_K Mode 2 Gate 1 vs float64 (") + act_name + ") rel=" +
                      std::to_string(worst_g1_rel));
      test::check(all_exact_oracle,
                  std::string("HybridPool Q4_K Mode 2 Gate 4 0-ULP vs GPU FQ4_K oracle (") + act_name + ")");
      test::check(all_exact_m1,
                  std::string("HybridPool Q4_K Mode 2 Gate 4 0-ULP M=1,2,4,8,11 invariance (") + act_name + ")");
      test::check(all_exact_unreg,
                  std::string("HybridPool Q4_K Mode 2 pre-repacked == unregistered fallback 0-ULP (") + act_name + ")");
      test::check(all_isa_exact,
                  std::string("HybridPool Q4_K Mode 2 Gate 4 0-ULP across all host ISAs (") + act_name + ")");

      hpool.remove(box);
      hpool.clear_q4k_panels();
      test::check(hpool.panel_bytes() == 0 && hpool.panel_count() == 0 && tracked_bytes == 0,
                  std::string("HybridPool Q4_K clear_q4k_panels zeroes panel_bytes and callback balance (") +
                      act_name + ")");
    }
  }

  // 2. Separate gate / up + down (Mode 2) AND Mode 1 non-multiple-of-16 gate|up (N = 37).
  {
    constexpr int K = 512, I = 256, H = 64, M = 4;
    auto g_p = make_q4k_matrix(rng, I, K, false), g_s = pad_to_page(extract_scales_plane(g_p));
    g_p = pad_to_page(std::move(g_p));
    auto u_p = make_q4k_matrix(rng, I, K, false), u_s = pad_to_page(extract_scales_plane(u_p));
    u_p = pad_to_page(std::move(u_p));
    auto d_p = make_q4k_matrix(rng, H, I, false), d_s = pad_to_page(extract_scales_plane(d_p));
    d_p = pad_to_page(std::move(d_p));
    auto m1_p = make_q4k_matrix(rng, 37, K, false), m1_s = pad_to_page(extract_scales_plane(m1_p));
    m1_p = pad_to_page(std::move(m1_p));

    const std::vector<float> x_f32 = make_activations(rng, M, K, false);
    const int k_sb = K / 256, i_sb = I / 256, k_units = K / 32;
    std::vector<Q8CudaSB> x_qcu(size_t(M) * k_sb);
    for (int m = 0; m < M; ++m)
      cuda::quantize_q8_cuda(x_f32.data() + size_t(m) * K, x_qcu.data() + size_t(m) * k_sb, K);

    cuda::HybridMailbox layout{};
    const size_t box_bytes = cuda::hybrid_mailbox_layout(K, std::max(2 * I, H), &layout);
    std::vector<uint8_t> raw_box(box_bytes + 64, 0);
    auto* box =
        reinterpret_cast<cuda::HybridMailbox*>((reinterpret_cast<uintptr_t>(raw_box.data()) + 63u) & ~uintptr_t(63u));
    *box = layout;
    for (int m = 0; m < M; ++m)
      for (int sb = 0; sb < k_sb; ++sb)
        for (int g = 0; g < 8; ++g) {
          std::memcpy(box->x() + size_t(m) * K + size_t(sb * 8 + g) * 32, x_qcu[size_t(m) * k_sb + sb].q[g], 32);
          box->dx()[size_t(m) * k_units + size_t(sb * 8 + g)] = x_qcu[size_t(m) * k_sb + sb].d[g];
        }

    cuda::HybridPool hpool(4, cuda::cold_fast_isa());
    for (const auto* vp : {&g_p, &g_s, &u_p, &u_s, &d_p, &d_s, &m1_p, &m1_s})
      hpool.register_readable_slab(vp->data(), vp->size());
    const size_t k_pr = cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, K),
                 k_sr = cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, K);
    const size_t i_pr = cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, I),
                 i_sr = cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, I);
    hpool.register_q4k_panel({g_p.data(), g_s.data(), k_pr, k_sr, I, K, 10});
    hpool.register_q4k_panel({u_p.data(), u_s.data(), k_pr, k_sr, I, K, 11});
    hpool.register_q4k_panel({d_p.data(), d_s.data(), i_pr, i_sr, H, I, 12});
    hpool.register_q4k_panel({m1_p.data(), m1_s.data(), k_pr, k_sr, 37, K, 13});
    hpool.add(box);

    // Separate gate/up + down (Mode 2) with distinct gains.
    uint32_t gen = 1;
    box->dtype = FLYX_DT_GGML_Q4_K;
    box->up_dtype = FLYX_DT_GGML_Q4_K;
    box->K = K;
    box->N = 2 * I;
    box->jobs = 1;
    box->active_rows = M;
    box->work_kind = 0;
    box->down_dtype = FLYX_DT_GGML_Q4_K;
    box->down_N = H;
    box->I = I;
    box->situ_beta = 0.f;
    box->situ_linear_beta = 0.f;
    cuda::HybridJob& hj = box->job[0];
    hj = {};
    hj.payload = reinterpret_cast<uintptr_t>(g_p.data());
    hj.scales = reinterpret_cast<uintptr_t>(g_s.data());
    hj.up_payload = reinterpret_cast<uintptr_t>(u_p.data());
    hj.up_scales = reinterpret_cast<uintptr_t>(u_s.data());
    hj.down_payload = reinterpret_cast<uintptr_t>(d_p.data());
    hj.down_scales = reinterpret_cast<uintptr_t>(d_s.data());
    hj.gain = 0.625f;
    hj.up_gain = 0.875f;
    hj.down_gain = 1.125f;
    hj.rows = M;
    for (int r = 0; r < M; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
    const uint32_t t_sep = run_hybrid_visit(hpool, box, gen);
    bool sep_exact = (t_sep == gen);
    for (int m = 0; m < M && sep_exact; ++m) {
      std::vector<float> g_out(I), u_out(I), act(I);
      for (int c = 0; c < I; ++c) {
        g_out[size_t(c)] = hj.gain * cuda::q4k_unrepacked_cuda_exact_dot_scalar_split(
                                         g_p.data() + size_t(c) * k_pr, g_s.data() + size_t(c) * k_sr,
                                         x_qcu.data() + size_t(m) * k_sb, K);
        u_out[size_t(c)] = hj.up_gain * cuda::q4k_unrepacked_cuda_exact_dot_scalar_split(
                                            u_p.data() + size_t(c) * k_pr, u_s.data() + size_t(c) * k_sr,
                                            x_qcu.data() + size_t(m) * k_sb, K);
      }
      cuda::cold_situ_exact(g_out.data(), u_out.data(), I, 0.f, 0.f, act.data());
      std::vector<Q8CudaSB> act_q(static_cast<size_t>(i_sb));
      cuda::quantize_q8_cuda(act.data(), act_q.data(), I);
      for (int h = 0; h < H; ++h) {
        const float want = hj.down_gain * cuda::q4k_unrepacked_cuda_exact_dot_scalar_split(
                                              d_p.data() + size_t(h) * i_pr, d_s.data() + size_t(h) * i_sr,
                                              act_q.data(), I);
        sep_exact = sep_exact && same_bits(box->out()[size_t(m) * box->ld_out + h], want);
      }
    }
    test::check(sep_exact, "HybridPool Q4_K separate gate/up + down (Mode 2) is 0-ULP vs GPU FQ4_K oracle");

    // Mode 1 gate|up only with non-multiple-of-16 N = 37.
    gen = cuda::hybrid_next_gen(gen);
    box->up_dtype = 0;
    box->N = 37;
    box->down_dtype = 0;
    box->down_N = 0;
    box->I = 0;
    hj = {};
    hj.payload = reinterpret_cast<uintptr_t>(m1_p.data());
    hj.scales = reinterpret_cast<uintptr_t>(m1_s.data());
    hj.gain = 0.75f;
    hj.rows = M;
    for (int r = 0; r < M; ++r) hj.x_rows[r] = hj.out_rows[r] = r;
    const uint32_t t_m1 = run_hybrid_visit(hpool, box, gen);
    bool m1_exact = (t_m1 == gen);
    for (int m = 0; m < M && m1_exact; ++m) {
      for (int c = 0; c < 37; ++c) {
        const float want = hj.gain * cuda::q4k_unrepacked_cuda_exact_dot_scalar_split(
                                         m1_p.data() + size_t(c) * k_pr, m1_s.data() + size_t(c) * k_sr,
                                         x_qcu.data() + size_t(m) * k_sb, K);
        m1_exact = m1_exact && same_bits(box->out()[size_t(m) * box->ld_out + c], want);
      }
    }
    test::check(m1_exact, "HybridPool Q4_K Mode 1 non-multiple-of-16 N=37 is 0-ULP vs GPU FQ4_K oracle");
    hpool.remove(box);
  }

  // 3. Panel memory accounting lifecycle: register, sync (retain/evict/add/tag-change), clear, and destructor release.
  {
    constexpr int K = 512;
    auto w0 = make_q4k_matrix(rng, 32, K, false), s0 = pad_to_page(extract_scales_plane(w0));
    w0 = pad_to_page(std::move(w0));
    auto w1 = make_q4k_matrix(rng, 45, K, false), s1 = pad_to_page(extract_scales_plane(w1));
    w1 = pad_to_page(std::move(w1));
    auto w2 = make_q4k_matrix(rng, 64, K, false), s2 = pad_to_page(extract_scales_plane(w2));
    w2 = pad_to_page(std::move(w2));
    const size_t pr = cuda::cold_row_payload_bytes(FLYX_DT_GGML_Q4_K, K),
                 sr = cuda::cold_row_scale_bytes(FLYX_DT_GGML_Q4_K, K);
    const auto expect_storage = [](int rows, int cols) {
      return size_t((rows + cuda::kQ4KPanelRows - 1) / cuda::kQ4KPanelRows) * size_t(cols / 256) *
                 sizeof(cuda::Q4KPanelSB) +
             64;
    };
    const size_t b0 = expect_storage(32, K), b1 = expect_storage(45, K), b2 = expect_storage(64, K);
    int64_t live_cb_bytes = 0;
    {
      cuda::HybridPool apool(2, cuda::cold_fast_isa());
      apool.set_panel_bytes_callback([&](int64_t d) { live_cb_bytes += d; });
      const bool r0 = apool.register_q4k_panel({w0.data(), s0.data(), pr, sr, 32, K, 100});
      const bool ok_step1 = r0 && apool.panel_count() == 1 && apool.panel_bytes() == b0 && live_cb_bytes == int64_t(b0);
      // Sync to {w0 (same tag: retained), w1 (added)}
      const bool s_add = apool.sync_q4k_panels({
          {w0.data(), s0.data(), pr, sr, 32, K, 100},
          {w1.data(), s1.data(), pr, sr, 45, K, 101},
      });
      const bool ok_step2 = s_add && apool.panel_count() == 2 && apool.panel_bytes() == b0 + b1 &&
                            live_cb_bytes == int64_t(b0 + b1);
      // Sync to {w1 (changed tag: repacked), w2 (added)}; w0 evicted
      const bool s_swap = apool.sync_q4k_panels({
          {w1.data(), s1.data(), pr, sr, 45, K, 201},
          {w2.data(), s2.data(), pr, sr, 64, K, 102},
      });
      const bool ok_step3 = s_swap && apool.panel_count() == 2 && apool.panel_bytes() == b1 + b2 &&
                            live_cb_bytes == int64_t(b1 + b2);
      // Prune unreadable slabs (models prefill phase keeping readable decode panels and dropping released ones).
      apool.clear_planes();
      apool.register_readable_slab(w2.data(), w2.size());
      apool.register_readable_slab(s2.data(), s2.size());
      apool.prune_unreadable_q4k_panels();
      const bool ok_step4 =
          apool.panel_count() == 1 && apool.panel_bytes() == b2 && live_cb_bytes == int64_t(b2);
      test::check(ok_step1 && ok_step2 && ok_step3 && ok_step4,
                  "HybridPool Q4_K panel memory accounting matches exact storage bytes across register/sync/evict/prune");
    }
    // ~HybridPool() must report -panel_bytes() so live_cb_bytes returns cleanly to 0.
    test::check(live_cb_bytes == 0, "HybridPool destructor releases all Q4_K panel bytes through accounting callback");
  }

  // 4. Pure-CPU startup calibration sanity check (measure_q4k_panel_rates).
  {
    const cuda::Q4KPanelRates r = cuda::measure_q4k_panel_rates(4, cuda::cold_fast_isa(), size_t(4) << 20);
    test::check(std::isfinite(r.bw_gbs) && r.bw_gbs > 0.0 && std::isfinite(r.gflops) && r.gflops > 0.0,
                "measure_q4k_panel_rates returns positive finite bw_gbs=" + std::to_string(r.bw_gbs) +
                    " gflops=" + std::to_string(r.gflops));
  }
}

// The raw rows kernel (q4k_rows_cuda_exact) on the bytes the GPU reads: every row of every input row count, with and
// without the input rows side by side, on every ISA and any row range, is the CUDA order's scalar dot bit for bit
// (Gate 4: a row's result never depends on how many rows ran beside it).
void test_raw_rows_cuda_exact(std::mt19937& rng) {
  bool all_exact = true;
  for (const int K : {256, 512, 1024, 1280, 6656}) {
    const int n_sb = K / 256;
    const size_t row_bytes = size_t(n_sb) * sizeof(ops::ggml::block_q4_K);
    for (const int N : {1, 3, 37}) {
      const std::vector<uint8_t> raw = make_q4k_matrix(rng, N, K);
      for (const int M : {1, 2, 3, 7, 8, 9, 16, 17}) {
        const std::vector<float> X = make_activations(rng, M, K, true);
        std::vector<Q8CudaSB> q(size_t(M) * size_t(n_sb));
        std::vector<const Q8CudaSB*> A(static_cast<size_t>(M));
        for (int m = 0; m < M; ++m) {
          cuda::quantize_q8_cuda(X.data() + size_t(m) * size_t(K), q.data() + size_t(m) * size_t(n_sb), K);
          A[size_t(m)] = q.data() + size_t(m) * size_t(n_sb);
        }
        std::vector<float> want(size_t(M) * size_t(N));
        for (int m = 0; m < M; ++m)
          for (int r = 0; r < N; ++r)
            want[size_t(m) * size_t(N) + size_t(r)] =
                cuda::q4k_unrepacked_cuda_exact_dot_scalar(raw.data() + size_t(r) * row_bytes, A[size_t(m)], K);
        std::vector<cuda::Q8CudaT8> T(cuda::q4k_rows_transposed_blocks(M, K));
        cuda::q4k_rows_transpose(A.data(), M, K, T.data());
        for (const Q4KPanelIsa isa : all_isas()) {
          if (!cuda::q4k_panel_isa_available(isa)) continue;
          for (const bool side_by_side : {false, true}) {
            std::vector<float> got(want.size(), std::numeric_limits<float>::quiet_NaN());
            const int split = N / 2;  // two calls: [0, split) and [split, N)
            for (const auto& [r0, r1] : {std::pair<int, int>{0, split}, std::pair<int, int>{split, N}})
              cuda::q4k_rows_cuda_exact(raw.data(), row_bytes, K, A.data(), side_by_side ? T.data() : nullptr, M,
                                        got.data(), size_t(N), r0, r1, isa);
            bool exact = true;
            for (size_t i = 0; i < want.size(); ++i) exact = exact && same_bits(got[i], want[i]);
            if (!exact)
              std::printf("  raw rows %s%s K=%d N=%d M=%d differs from the CUDA-order scalar dot\n",
                          cuda::q4k_panel_isa_name(isa), side_by_side ? " side by side" : "", K, N, M);
            all_exact = all_exact && exact;
          }
        }
      }
    }
  }
  test::check(all_exact,
              "raw rows cuda_exact (one at a time and eight side by side, every ISA, M = 1..17) 0-ULP vs the "
              "CUDA-order scalar dot");
}

}  // namespace

int main() {
  std::setvbuf(stdout, nullptr, _IONBF, 0);
  std::mt19937 rng(0x514B9A11u);
  const cuda::ColdCpu& cpu = cuda::cold_cpu();
  std::printf("q4k_panel_simd: avx2=%d avx_vnni=%d avx512=%d avx512_vnni=%d resolved_auto=%s\n", int(cpu.avx2),
              int(cpu.avx_vnni), int(cpu.avx512), int(cpu.vnni),
              cuda::q4k_panel_isa_name(cuda::q4k_panel_resolve_isa(Q4KPanelIsa::auto_best)));
  test_quantizers(rng);
  test_shapes_and_gate1(rng);
  test_large_30b_and_gate4_report(rng);
  test_raw_rows_cuda_exact(rng);
  test_hybrid_pool_q4k_moe(rng);
  return test::finish("q4k_panel_simd");
}
