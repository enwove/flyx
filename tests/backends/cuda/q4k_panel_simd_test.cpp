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
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "backends/cuda/runtime/offload/cold_pool.h"
#include "backends/cuda/runtime/offload/q4k_panel.h"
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

}  // namespace

int main() {
  std::mt19937 rng(0x514B9A11u);
  const cuda::ColdCpu& cpu = cuda::cold_cpu();
  std::printf("q4k_panel_simd: avx2=%d avx_vnni=%d avx512=%d avx512_vnni=%d resolved_auto=%s\n", int(cpu.avx2),
              int(cpu.avx_vnni), int(cpu.avx512), int(cpu.vnni),
              cuda::q4k_panel_isa_name(cuda::q4k_panel_resolve_isa(Q4KPanelIsa::auto_best)));
  test_quantizers(rng);
  test_shapes_and_gate1(rng);
  test_large_30b_and_gate4_report(rng);
  return test::finish("q4k_panel_simd");
}
