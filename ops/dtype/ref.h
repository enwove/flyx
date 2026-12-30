// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Storage formats as float64: bf16, f16, FP8 E4M3, NVFP4 (E2M1 elements with
// E4M3 scales), GGML block types (ggml.h); how linears round their inputs:
// to bf16 (NVFP4 weights in rounds), to binary16 over a row's scale (GGML
// block weights in rounds), and in passes of more rows as their files say:
// NVFP4 (round_nvfp4) or 8-bit integers (round_q8).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "flyx/backend_abi.h"
#include "ops/dtype/ggml.h"

namespace flyx::ops {

inline double bf16_to_double(uint16_t h) {
  uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// FP8 E4M3 decoding (OCP's E4M3FN: no infinities, 0x7F and 0xFF the NaN; GGML NVFP4's unsigned block scales have
// a decoder of their own, ggml::value).
inline double e4m3_to_double(uint8_t b) {
  const int e = (b >> 3) & 0xF, m = b & 7;
  if (e == 15 && m == 7) return (b & 0x80) ? -NAN : NAN;
  const double v = e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1 + m / 8.0) * std::ldexp(1.0, e - 7);
  return (b & 0x80) ? -v : v;
}

// Packed LoRA element decoding (ABI 146, patch-packed-1): exact double(q) * bf16_to_double(scale) for a [rows, cols]
// FLYX_DT_LORA_Q4_64 (signed 4-bit two's complement, low nibble first) or FLYX_DT_LORA_Q8_64 (int8_t) table.
inline double load_lora_packed(int32_t dtype, const uint8_t* data, int64_t cols, size_t row, size_t col) {
  const int64_t blocks = flyx_lora_packed_scale_blocks(cols);
  const int64_t row_bytes = flyx_lora_packed_row_bytes(dtype, cols);
  if (row_bytes <= 0) return 0.0;
  const uint8_t* rp = data + row * size_t(row_bytes);
  uint16_t sb = 0;
  std::memcpy(&sb, rp + (col / 64) * 2, 2);
  const double scale = bf16_to_double(sb);
  const uint8_t* body = rp + size_t(blocks) * 2;
  if (dtype == FLYX_DT_LORA_Q8_64) return double(static_cast<int8_t>(body[col])) * scale;
  const uint8_t byte = body[col / 2];
  const uint8_t nib = (col & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0xFu);
  const int q = nib > 7 ? int(nib) - 16 : int(nib);
  return double(q) * scale;
}

inline std::vector<double> dequant_lora_packed(const flyx_tensor_view* t) {
  if (!t || t->ndim != 2 || t->shape[0] < 0 || t->shape[1] <= 0 || !flyx_dtype_is_lora_packed(t->dtype)) return {};
  const size_t R = size_t(t->shape[0]), C = size_t(t->shape[1]);
  const auto* p = static_cast<const uint8_t*>(t->data);
  std::vector<double> out(R * C);
  for (size_t r = 0; r < R; ++r)
    for (size_t c = 0; c < C; ++c) out[r * C + c] = load_lora_packed(t->dtype, p, t->shape[1], r, c);
  return out;
}

// Element i of a stored tensor, as double (0 for types that are not numbers on their own).
inline double load(const flyx_tensor_view* t, size_t i) {
  const auto* p = static_cast<const uint8_t*>(t->data);
  switch (t->dtype) {
    case FLYX_DT_BF16: {
      uint16_t h;
      std::memcpy(&h, p + 2 * i, 2);
      return bf16_to_double(h);
    }
    case FLYX_DT_F16: {
      uint16_t h;
      std::memcpy(&h, p + 2 * i, 2);
      return ggml::half(h);
    }
    case FLYX_DT_F32: {
      float f;
      std::memcpy(&f, p + 4 * i, 4);
      return f;
    }
    case FLYX_DT_F64: {
      double d;
      std::memcpy(&d, p + 8 * i, 8);
      return d;
    }
    // A GGUF's F8_E4M3 weights (their ".scale" applies on top) here, not as a case: with FMA, GCC builds a switch of
    // one case more so that a sum of load()s rounds unlike linear()'s (tests/ops/sums_test.cpp).
    default:
      return t->dtype == FLYX_DT_F8E4M3                                          ? e4m3_to_double(p[i])
             : flyx_dtype_is_lora_packed(t->dtype) && t->ndim == 2 && t->shape[1] > 0
                 ? load_lora_packed(t->dtype, p, t->shape[1], i / size_t(t->shape[1]), i % size_t(t->shape[1]))
             : flyx_block_values(t->dtype) ? ggml::value(t->dtype, p, i)
                                           : 0.0;
  }
}

// load() of elements [i, i + n), the type looked at once.
inline void load_run(const flyx_tensor_view* t, size_t i, int n, double* out) {
  const auto* p = static_cast<const uint8_t*>(t->data);
  switch (t->dtype) {
    case FLYX_DT_F64: std::memcpy(out, p + 8 * i, sizeof(double) * size_t(n)); return;
    case FLYX_DT_BF16:
      for (int e = 0; e < n; ++e) {
        uint16_t h;
        std::memcpy(&h, p + 2 * (i + size_t(e)), 2);
        out[e] = bf16_to_double(h);
      }
      return;
    default:
      for (int e = 0; e < n; ++e) out[e] = load(t, i + size_t(e));
  }
}

// E2M1 (NVFP4 element) decoding.
inline double e2m1_to_double(uint8_t code) {
  static const double mag[8] = {0, 0.5, 1, 1.5, 2, 3, 4, 6};
  return (code & 8) ? -mag[code & 7] : mag[code & 7];
}
// An NVFP4 linear [N, K] as doubles: e2m1 * scale * scale2.
inline std::vector<double> dequant_nvfp4(const flyx_tensor_view* q, const flyx_tensor_view* s,
                                         const flyx_tensor_view* s2) {
  const size_t N = size_t(q->shape[0]), K = size_t(q->shape[1]);
  const auto* qb = static_cast<const uint8_t*>(q->data);
  const auto* sb = static_cast<const uint8_t*>(s->data);
  const double g = static_cast<const float*>(s2->data)[0];
  std::vector<double> w(N * K);
  for (size_t n = 0; n < N; ++n)
    for (size_t k = 0; k < K; ++k) {
      const uint8_t byte = qb[n * (K / 2) + k / 2];
      w[n * K + k] = e2m1_to_double((k & 1) ? byte >> 4 : byte & 0xF) * e4m3_to_double(sb[n * (K / 16) + k / 16]) * g;
    }
  return w;
}

inline std::vector<double> to_vec(const flyx_tensor_view* t) {
  size_t n = 1;
  for (int i = 0; i < t->ndim; ++i) n *= static_cast<size_t>(t->shape[i]);
  std::vector<double> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = load(t, i);
  return v;
}

// Round to bfloat16, nearest even (NVFP4 linears' inputs in rounds, and in every pass with exact activations).
inline uint16_t bf16_bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t((u + 0x7FFF + ((u >> 16) & 1)) >> 16);
}
inline double round_bf16(double v) { return bf16_to_double(bf16_bits(float(v))); }

// Round to binary16, nearest even: 11 significant bits down to 2^-14, multiples of 2^-24 below.
inline double round_f16(double v) {
  if (v == 0 || !std::isfinite(v)) return v;
  int e;
  std::frexp(v, &e);  // |v| in [2^(e-1), 2^e)
  const int last = std::max(e - 1, -14) - 10;
  const double r = std::ldexp(std::nearbyint(std::ldexp(v, -last)), last);
  return std::fabs(r) >= 65520.0 ? std::copysign(INFINITY, v) : r;
}

// A block drafter's binary16 K/V cache value: round_f16, but the largest finite value (65504) past it instead of an
// infinity, an infinity included; NaN stays NaN.
inline double round_kv16(double v) {
  const double r = round_f16(v);
  return std::isinf(r) ? std::copysign(65504.0, v) : r;
}

// A row as the kernels of GGML block weights hold it: rounded to bf16, then
// to binary16 over the power of two that puts the row's largest magnitude in
// [2^15, 2^16) (from 2^-126 up: the scale stays a normal float32).  Nothing
// is lost of a value within 2^-32 of the largest; smaller ones round to the
// binary16 subnormals.  A row of zeros, or one with an infinity, keeps the
// scale 1.
template <typename T>
inline void round_a16h(T* row, int K) {
  double m = 0;
  for (int k = 0; k < K; ++k) {
    row[k] = T(round_bf16(row[k]));
    if (std::fabs(row[k]) > m) m = std::fabs(row[k]);
  }
  double scale = 1;
  if (m > 0 && std::isfinite(m)) {
    int e;
    std::frexp(m, &e);  // m in [2^(e-1), 2^e)
    scale = std::ldexp(1.0, std::max(e - 1, -111) - 15);
  }
  for (int k = 0; k < K; ++k) row[k] = T(round_f16(row[k] / scale) * scale);
}

// The nearest e2m1 code of x (ties to the even code): magnitudes 0, .5, 1, 1.5, 2, 3, 4, 6, bit 3 the sign.
inline uint8_t e2m1_nearest(float x) {
  const float a = std::fabs(x);
  const uint8_t m = a <= 0.25f ? 0 : a < 0.75f ? 1 : a <= 1.25f ? 2 : a < 1.75f ? 3 : a <= 2.5f ? 4 : a < 3.5f ? 5
                  : a <= 5.f   ? 6 : 7;
  return (x < 0.f && m) ? uint8_t(m | 8) : m;
}
// The nearest FP8 E4M3 of v >= 0 (ties to even), saturating at 448: what CUDA's conversion with __NV_SATFINITE gives.
inline uint8_t e4m3_nearest(float v) {
  if (!(v > 0.f)) return 0;
  if (v >= 448.f) return 0x7E;
  int e;
  std::frexp(v, &e);
  const int E = std::max(e - 1, -6);                       // v in [2^E, 2^(E+1)), or a subnormal
  const double q = std::nearbyint(std::ldexp(double(v), 3 - E));  // in steps of 2^(E-3): 8..16, or 0..7 below 2^-6
  if (E == -6 && q < 8) return uint8_t(q);
  const int up = q >= 16, m = int(q) - 8 * (1 + up);
  return uint8_t(std::min(((E + up + 7) << 3) | m, 0x7E));
}
// Round a row as NVFP4 weights hold their inputs in passes of more than FLYX_MAX_ROWS rows (FLYX_ACT_NVFP4_BF16,
// the W4A4 kernels): from the float32 values the kernels hold, one rounding (bf16 first before, a
// second rounding, coarser than llama.cpp's); a row scale g = 6 * 448 / m (m the row's largest magnitude: every
// block scale stays within e4m3); per 16 values an e4m3 scale s = nearest((b / 6) g) (b their largest magnitude)
// and each value the nearest e2m1 code c of value * (g / s); the value is then c * s * (1 / g).  Every step in
// float32 as the kernels compute it.
inline void round_nvfp4(double* row, int K) {
  std::vector<float> a(static_cast<size_t>(K));
  float m = 0.f;
  for (int k = 0; k < K; ++k) {
    a[size_t(k)] = static_cast<float>(row[k]);
    m = std::max(m, std::fabs(a[size_t(k)]));
  }
  const float g = m > 0.f ? (6.f * 448.f) / m : 1.f, inv = 1.f / g;
  for (int b = 0; b < K / 16; ++b) {
    float bm = 0.f;
    for (int e = 0; e < 16; ++e) bm = std::max(bm, std::fabs(a[size_t(16 * b + e)]));
    const float s = static_cast<float>(e4m3_to_double(e4m3_nearest((bm / 6.f) * g))), f = s > 0.f ? g / s : 0.f;
    for (int e = 0; e < 16; ++e)
      row[16 * b + e] = e2m1_to_double(e2m1_nearest(a[size_t(16 * b + e)] * f)) * s * double(inv);
  }
}

// Round a row as NVFP4 experts hold their inputs in prompt passes with NVFP4 inputs (moe_quant_a4): round_nvfp4's
// first term, and with terms 2 also what it leaves, x g - c s in float32, rounded under the same row scale (per 16
// values an e4m3 scale s2 = nearest(r / 6), r their largest magnitude, and the nearest e2m1 code of value * (1 / s2)):
// the value is then (c s + c2 s2) * (1 / g).  Every step in float32 as the kernel computes it.
inline void round_nvfp4_terms(double* row, int K, int terms) {
  std::vector<float> a(static_cast<size_t>(K));
  float m = 0.f;
  for (int k = 0; k < K; ++k) {
    a[size_t(k)] = static_cast<float>(row[k]);
    m = std::max(m, std::fabs(a[size_t(k)]));
  }
  const float g = m > 0.f ? (6.f * 448.f) / m : 1.f, inv = 1.f / g;
  for (int b = 0; b < K / 16; ++b) {
    float bm = 0.f;
    for (int e = 0; e < 16; ++e) bm = std::max(bm, std::fabs(a[size_t(16 * b + e)]));
    const float s = static_cast<float>(e4m3_to_double(e4m3_nearest((bm / 6.f) * g))), f = s > 0.f ? g / s : 0.f;
    float t[16], rest[16], rm = 0.f;
    for (int e = 0; e < 16; ++e) {
      const float v = a[size_t(16 * b + e)];
      t[e] = static_cast<float>(e2m1_to_double(e2m1_nearest(v * f))) * s;  // exact: 2 significant bits times 4
      // float32 products and differences, each rounded once (exact in double first: no contraction into an FMA)
      const float vg = static_cast<float>(double(v) * double(g));
      rest[e] = static_cast<float>(double(vg) - double(t[e]));
      rm = std::max(rm, std::fabs(rest[e]));
    }
    const float s2 = terms == 2 ? static_cast<float>(e4m3_to_double(e4m3_nearest((rm / 6.f) * 1.f))) : 0.f;
    const float f2 = s2 > 0.f ? 1.f / s2 : 0.f;
    for (int e = 0; e < 16; ++e) {
      double v = double(t[e]);
      if (terms == 2) v += e2m1_to_double(e2m1_nearest(rest[e] * f2)) * double(s2);
      row[16 * b + e] = v * double(inv);
    }
  }
}

// Round a row as NVFP4 experts hold their inputs in prompt passes on one FP4 term a value (moe_quant_a4_4over6): the
// row scale g = 6 * 256 / m; per 16 values the e4m3 scale of (b / 6) g or of (1.5 b / 6) g (b their largest magnitude),
// whichever leaves the smaller sum of squares of x g - c s (the first where they tie), and the nearest e2m1 codes c
// under it: the value is then c s * (1 / g).  Every step in float32 as the kernel computes it, each operation rounded
// once (in double first: exact, or innocuously rounded twice), the squares added (e0 + e1) + (e2 + e3) over four
// values, then over the fours.
inline void round_nvfp4_4over6(double* row, int K) {
  auto mul = [](float a, float b) { return static_cast<float>(double(a) * double(b)); };
  auto add = [](float a, float b) { return static_cast<float>(double(a) + double(b)); };
  std::vector<float> a(static_cast<size_t>(K));
  float m = 0.f;
  for (int k = 0; k < K; ++k) {
    a[size_t(k)] = static_cast<float>(row[k]);
    m = std::max(m, std::fabs(a[size_t(k)]));
  }
  const float g = m > 0.f ? (6.f * 256.f) / m : 1.f, inv = 1.f / g;
  for (int b = 0; b < K / 16; ++b) {
    const float* x = &a[size_t(16 * b)];
    float bm = 0.f;
    for (int e = 0; e < 16; ++e) bm = std::max(bm, std::fabs(x[e]));
    float best = 0.f, value[16];
    for (int cand = 0; cand < 2; ++cand) {
      const float peak = cand ? mul(bm, 1.5f) : bm;
      const float s = static_cast<float>(e4m3_to_double(e4m3_nearest(mul(peak / 6.f, g)))), f = s > 0.f ? g / s : 0.f;
      float t[16], sum[4];
      for (int q = 0; q < 4; ++q) {
        float d2[4];
        for (int e = 0; e < 4; ++e) {
          t[4 * q + e] = static_cast<float>(e2m1_to_double(e2m1_nearest(mul(x[4 * q + e], f)))) * s;  // exact
          const float d = add(mul(x[4 * q + e], g), -t[4 * q + e]);
          d2[e] = mul(d, d);
        }
        sum[q] = add(add(d2[0], d2[1]), add(d2[2], d2[3]));
      }
      const float err = add(add(sum[0], sum[1]), add(sum[2], sum[3]));
      if (cand == 0 || err < best) {
        best = err;
        std::copy(t, t + 16, value);
      }
    }
    for (int e = 0; e < 16; ++e) row[16 * b + e] = double(value[e]) * double(inv);
  }
}

// Round a row to 8-bit integers with a scale per 32 values: how GGML block linears hold their inputs
// (FLYX_ACT_Q8). From the float32 values the kernels hold (one rounding, as llama.cpp's): per 32
// values d = m / 127 (m their largest magnitude) and p = the nearest integer of value / d (ties to even), both in
// float32 as the kernels compute them; the value is d p.  p: K integers, d: K / 32 scales; a group with nothing finite
// to scale is all zeros.
template <class T>
inline void round_q8_group(const T* x, int count, int8_t* p, float& scale) {
  float maximum = 0;
  for (int i = 0; i < count; ++i) maximum = std::max(maximum, std::fabs(float(x[i])));
  const float d = maximum / 127.f;
  scale = std::isfinite(d) ? d : 0.f;
  for (int i = 0; i < count; ++i) {
    const float value = float(x[i]);
    const float rounded = scale > 0 && std::isfinite(value) ? std::nearbyint(value / scale) : 0.f;
    p[i] = static_cast<int8_t>(std::clamp(rounded, -127.f, 127.f));
  }
}

template <class T>
inline void round_q8(const T* x, int K, int8_t* p, float* d, int group = 32) {
  for (int i = 0; i < K; i += group) round_q8_group(x + i, std::min(group, K - i), p + i, d[i / group]);
}

// Round the 256 weights of a GGML k- or i-quant's block to 8-bit integers with one scale, as the int8 GEMM of a prompt
// pass does (backends/cuda/kernels/gemm_i8_block_tma.cuh), in its float32 and integer steps: d = m / 127 (m their
// largest magnitude), and for a weight f q + m0 the integer p = floor((q S + M) / 256 + 1/2), S = 2 rint(128 f (1 / d))
// and M = 2 rint(128 m0 (1 / d)): within 1/2 + (|q| + 1) / 256 of the weight's quotient by d.
inline void round_i8_block(int32_t dtype, const uint8_t* data, size_t first, int8_t* p, float& d) {
  ggml::Coded w[256];
  float maximum = 0;
  for (int i = 0; i < 256; ++i) {
    w[i] = ggml::coded(dtype, data, first + size_t(i));
    const float product = float(w[i].f) * float(w[i].q);
    maximum = std::max(maximum, std::fabs(product + float(w[i].m)));
  }
  d = maximum / 127.f;
  const float inverse = d > 0 ? 1.f / d : 0.f;
  const auto even = [&](double v) {
    const float steps = float(v) * inverse;
    return 2 * int(std::nearbyint(128.f * steps));
  };
  for (int i = 0; i < 256; ++i)
    p[i] = int8_t(std::floor((double(w[i].q) * even(w[i].f) + even(w[i].m)) / 256 + 0.5));
}

// Round a row to MXFP8 (FLYX_ACT_MXFP8: MXFP4 weights asked for it, the block-scaled tensor cores' inputs): from the
// float32 values the kernels hold, per 32 values a power of two 2^(s - 127), s = the exponent field of m (their
// largest magnitude) less 8 (e4m3's largest binade, 448 = 1.75 2^8, OCP's), within [1, 254]; each value the nearest
// e4m3 of value / 2^(s - 127), saturating at 448 (__NV_SATFINITE); q: K e4m3 bytes, s: K / 32 biased exponents.
inline uint8_t mxfp8_exponent(float m) {
  uint32_t bits;
  std::memcpy(&bits, &m, sizeof bits);
  return uint8_t(std::clamp(int((bits >> 23) & 0xFFu) - 8, 1, 254));
}
inline void round_mxfp8(const double* x, int K, uint8_t* q, uint8_t* s) {
  for (int g = 0; g < K / 32; ++g) {
    float a[32], m = 0.f;
    for (int i = 0; i < 32; ++i) {
      a[i] = static_cast<float>(x[32 * g + i]);
      m = std::max(m, std::fabs(a[i]));
    }
    s[g] = mxfp8_exponent(m);
    for (int i = 0; i < 32; ++i) {
      const uint8_t c = e4m3_nearest(std::ldexp(std::fabs(a[i]), 127 - int(s[g])));
      q[32 * g + i] = uint8_t(c | (a[i] < 0.f ? 0x80u : 0u));
    }
  }
}
// round_mxfp8 in place: each value as its e4m3 code times its group's power of two.
inline void round_mxfp8(double* row, int K) {
  std::vector<uint8_t> q(static_cast<size_t>(K)), s(static_cast<size_t>(K / 32));
  round_mxfp8(row, K, q.data(), s.data());
  for (int k = 0; k < K; ++k) {
    const double v = e4m3_to_double(q[size_t(k)] & 0x7Fu);
    row[k] = std::ldexp(q[size_t(k)] & 0x80u ? -v : v, int(s[size_t(k / 32)]) - 127);
  }
}

// IEEE-754 binary16 bit encoding of a float32 (round to nearest even, matching CUDA __float2half_rn).
inline uint16_t float_to_f16_bits(float v) {
  uint32_t u = 0;
  std::memcpy(&u, &v, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  int exp = int((u >> 23) & 0xFFu) - 127;
  uint32_t mant = u & 0x7FFFFFu;
  if (exp == 128) return uint16_t(sign | 0x7C00u | (mant ? 0x0200u : 0u));
  if (exp > 15) return uint16_t(sign | 0x7C00u);
  if (exp >= -14) {
    uint32_t m = mant + (0x0FFFu + ((mant >> 13) & 1u));
    if (m & 0x800000u) {
      m = 0;
      ++exp;
      if (exp > 15) return uint16_t(sign | 0x7C00u);
    }
    return uint16_t(sign | (uint32_t(exp + 15) << 10) | (m >> 13));
  }
  if (exp >= -25) {
    mant |= 0x800000u;
    const int shift = -14 - exp + 13;
    const uint32_t half_bit = 1u << (shift - 1);
    const uint32_t low = mant & ((1u << shift) - 1u);
    uint32_t q = mant >> shift;
    if (low > half_bit || (low == half_bit && (q & 1u))) ++q;
    return uint16_t(sign | q);
  }
  return uint16_t(sign);
}

// Quantize one weight row of length K (zero-padded to K_pad, multiple of 32) into GGML Q8_0 payload + f16 scales.
// Exact bit-for-bit formula shared by cpu_ref and the CUDA backend's on-the-fly vision quantizer.
inline void quantize_row_q8_0(const float* src, int K, int K_pad, uint8_t* payload, uint16_t* scales) {
  const int blocks = K_pad / 32;
  for (int b = 0; b < blocks; ++b) {
    float v[32], amax = 0.f;
    for (int e = 0; e < 32; ++e) {
      const int idx = 32 * b + e;
      v[e] = idx < K ? src[idx] : 0.f;
      amax = std::max(amax, std::fabs(v[e]));
    }
    const uint16_t dh_bits = float_to_f16_bits(amax / 127.f);
    const float d = static_cast<float>(ggml::half(dh_bits));
    const float inv = d > 0.f ? 1.f / d : 0.f;
    scales[b] = dh_bits;
    for (int e = 0; e < 32; ++e) {
      // A NaN (an F8_E4M3 weight's 0x7F / 0xFF code) has no integer: it becomes 0, the block's scale set by the rest.
      const float x = std::nearbyint(v[e] * inv);
      const int q = std::isnan(x) ? 0 : static_cast<int>(std::clamp(x, -127.f, 127.f));
      payload[32 * b + e] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
  }
}

// Quantize one weight row of length K (zero-padded to K_pad, multiple of 64) into NVFP4 planes (Q, S, RS).
// Matches k_quantize_nvfp4: rs = max|w| / (6 * 448), block e4m3 scale per 16, e2m1 codes two per byte.
inline void quantize_row_nvfp4(const float* src, int K, int K_pad, uint8_t* Q, uint8_t* S, float* RS) {
  float amax = 0.f;
  for (int k = 0; k < K; ++k) amax = std::max(amax, std::fabs(src[k]));
  const float rs = amax > 0.f ? amax / (6.f * 448.f) : 1.f;
  *RS = rs;
  const int blocks = K_pad / 16;
  for (int b = 0; b < blocks; ++b) {
    float v[16], bmax = 0.f;
    for (int e = 0; e < 16; ++e) {
      const int idx = 16 * b + e;
      v[e] = idx < K ? src[idx] : 0.f;
      bmax = std::max(bmax, std::fabs(v[e]));
    }
    const uint8_t sc = e4m3_nearest(bmax / 6.f / rs);
    const float scale = static_cast<float>(e4m3_to_double(sc)) * rs;
    const float inv = scale > 0.f ? 1.f / scale : 0.f;
    S[b] = sc;
    for (int e = 0; e < 16; e += 2) {
      Q[b * 8 + e / 2] = static_cast<uint8_t>(e2m1_nearest(v[e] * inv) | (e2m1_nearest(v[e + 1] * inv) << 4));
    }
  }
}

}  // namespace flyx::ops
