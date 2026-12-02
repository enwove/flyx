// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// SiTU (and SwiGLU) as a fixed sequence of IEEE-754 binary32 operations, each rounded once to nearest even, so a GPU
// and a CPU give the same bits (option moe_situ=exact): the GPU's rounds on 8-bit inputs and the CPU path's experts in
// the GPU's order (expert_cpu_order=gpu) then agree whichever side computes an expert.  The default (moe_situ=fast)
// keeps tanhf and __expf, whose results are the GPU's own.
//
// exp: x = k ln2 + r with k the nearest integer of x log2(e) and r by two fused multiply-adds with a two-part ln2;
// e^r = 1 + (e^r - 1), the latter by its Taylor series to r^9 / 9! in Horner form (|r| <= ln2/2: the next term is under
// 2^-33 of it); then times 2^k in one or two exact power-of-two steps (subnormal results round once, at the last).  expm1 the same series without its first term where |x| < ln2/2, e^x - 1 elsewhere;
// tanh(z) = expm1(2|z|) / (expm1(2|z|) + 2) with z's sign, z itself below 2^-12 and 1 from 9.1 on.  Errors: a few
// units in the last place, as tanhf's and __expf's.
//
// On a GPU every operation is an explicit __f*_rn intrinsic, which nvcc never fuses; a CPU translation unit using it
// must not contract a multiply and an add either, and must not flush subnormals.  The build gives every such unit
// -ffp-contract=off where GCC or Clang compile it (cold_q8.cpp and cpu_gate_up.cpp, in backends/cuda, tests and bench);
// MSVC does not contract under /fp:precise.  No pragma here: GCC ignores #pragma STDC FP_CONTRACT (a warning under
// -Wall), and under Clang it would stay in force for the rest of the including file.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#ifdef __CUDACC__
#define FLYX_SITU_FN __host__ __device__ __forceinline__
#else
#define FLYX_SITU_FN inline
#endif

namespace flyx::cuda::situ_exact {

FLYX_SITU_FN float mul(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fmul_rn(a, b);
#else
  return a * b;
#endif
}
FLYX_SITU_FN float add(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fadd_rn(a, b);
#else
  return a + b;
#endif
}
FLYX_SITU_FN float sub(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fsub_rn(a, b);
#else
  return a - b;
#endif
}
FLYX_SITU_FN float div(float a, float b) {
#ifdef __CUDA_ARCH__
  return __fdiv_rn(a, b);
#else
  return a / b;
#endif
}
FLYX_SITU_FN float fma(float a, float b, float c) {
#ifdef __CUDA_ARCH__
  return __fmaf_rn(a, b, c);
#else
  return std::fma(a, b, c);
#endif
}
// The nearest integer, ties to even, of |x| < 2^22 (as a float: exact).
FLYX_SITU_FN float nearest(float x) {
#ifdef __CUDA_ARCH__
  return rintf(x);
#else
  return std::nearbyint(x);
#endif
}
FLYX_SITU_FN float from_bits(uint32_t u) {
#ifdef __CUDA_ARCH__
  return __uint_as_float(u);
#else
  float f;
  std::memcpy(&f, &u, 4);
  return f;
#endif
}
FLYX_SITU_FN uint32_t to_bits(float f) {
#ifdef __CUDA_ARCH__
  return __float_as_uint(f);
#else
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
#endif
}

constexpr float kLog2e = 1.44269502f;              // log2(e), rounded
constexpr float kLn2Hi = 0.693145752f;             // 0x3f317200: ln2's leading 15 bits
constexpr float kLn2Lo = 1.42860677e-06f;          // ln2 - kLn2Hi, rounded
constexpr float kHalfLn2 = 0.346573591f;           // ln2 / 2, rounded
// e^r - 1 for |r| <= ln2 / 2: r (1 + r (1/2! + r (1/3! + ... + r / 9!))), each 1/n! rounded to binary32.
FLYX_SITU_FN float expm1_small(float r) {
  float p = 2.75573188e-06f;     // 1/9!
  p = fma(p, r, 2.48015876e-05f);  // 1/8!
  p = fma(p, r, 0.000198412701f);  // 1/7!
  p = fma(p, r, 0.00138888892f);   // 1/6!
  p = fma(p, r, 0.00833333377f);   // 1/5!
  p = fma(p, r, 0.0416666679f);    // 1/4!
  p = fma(p, r, 0.166666672f);     // 1/3!
  p = fma(p, r, 0.5f);             // 1/2!
  p = fma(p, r, 1.f);
  return mul(p, r);
}

// e^x, the sequence above; NaN stays NaN.
FLYX_SITU_FN float exp(float x) {
  if (!(x == x)) return x;
  if (x > 88.7228394f) return from_bits(0x7f800000u);  // past FLT_MAX's log
  if (x < -103.972084f) return 0.f;                     // under half the smallest subnormal
  const float kf = nearest(mul(x, kLog2e));
  float r = fma(-kf, kLn2Hi, x);
  r = fma(-kf, kLn2Lo, r);
  const float p = add(1.f, expm1_small(r));
  int k = int(kf);
  if (k > 127) return mul(mul(p, from_bits(uint32_t(127 + 127) << 23)), from_bits(uint32_t(k - 127 + 127) << 23));
  if (k >= -126) return mul(p, from_bits(uint32_t(k + 127) << 23));
  // A subnormal result: 2^(k + 64) first (normal), then 2^-64, which rounds once.
  return mul(mul(p, from_bits(uint32_t(k + 64 + 127) << 23)), from_bits(uint32_t(-64 + 127) << 23));
}

FLYX_SITU_FN float expm1(float x) {
  if (x > -kHalfLn2 && x < kHalfLn2) return expm1_small(x);
  return sub(exp(x), 1.f);
}

FLYX_SITU_FN float tanh(float z) {
  const uint32_t sign = to_bits(z) & 0x80000000u;
  const float a = from_bits(to_bits(z) & 0x7fffffffu);
  if (!(a == a)) return z;
  float t;
  if (a < 2.44140625e-4f) {  // 2^-12: tanh(z) = z within half an ulp
    t = a;
  } else if (a >= 9.1f) {    // tanh rounds to 1 from 9.01 on
    t = 1.f;
  } else {
    const float e = expm1(add(a, a));
    t = div(e, add(e, 2.f));
  }
  return from_bits(to_bits(t) | sign);
}

FLYX_SITU_FN float sigmoid(float v) { return div(1.f, add(1.f, exp(-v))); }

// The experts' activation of gate g and up u, as moe_situ writes it: SiTU (beta > 0) beta tanh(g / beta) sigmoid(g)
// times linear_beta tanh(u / linear_beta) (or u where linear_beta <= 0); SwiGLU (beta <= 0) g sigmoid(g) u.
FLYX_SITU_FN float situ(float g, float u, float beta, float linear_beta) {
  if (beta > 0.f) {
    const float act = mul(mul(beta, tanh(div(g, beta))), sigmoid(g));
    const float lin = linear_beta > 0.f ? mul(linear_beta, tanh(div(u, linear_beta))) : u;
    return mul(act, lin);
  }
  return mul(div(g, add(1.f, exp(-g))), u);
}

}  // namespace flyx::cuda::situ_exact

#undef FLYX_SITU_FN
