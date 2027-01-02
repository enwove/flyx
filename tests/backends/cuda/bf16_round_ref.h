// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The round kernels' arithmetic over expert rows held as bfloat16 (moe_bf16.cu k_moe_bf16_*), written out: what the
// CPU's kernel (cold_bf16.cpp) and the workers that run it (hybrid_pool.h) have to give bit for bit.  Compiled where
// nothing fuses a multiply and an add but std::fma.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace flyx::test {

inline float bf16_to_float(uint16_t half) {
  const uint32_t bits = uint32_t(half) << 16;
  float v;
  std::memcpy(&v, &bits, 4);
  return v;
}
inline uint16_t float_to_bf16_bits(float v) {  // the upper half as it is: a value made to fit
  uint32_t bits;
  std::memcpy(&bits, &v, 4);
  return uint16_t(bits >> 16);
}

// Value k in sum (k / 8) % 32 by a fused multiply-add, the 32 sums added in pairs, pairs of pairs, ..., then the gain.
inline float bf16_round_dot(const uint16_t* w, const float* x, int cols, float gain) {
  std::vector<float> sums(32, 0.f);
  for (int k = 0; k < cols; ++k)
    sums[size_t(k / 8 % 32)] = std::fma(x[k], bf16_to_float(w[k]), sums[size_t(k / 8 % 32)]);
  for (; sums.size() > 1; sums.resize(sums.size() / 2))
    for (size_t i = 0; i < sums.size() / 2; ++i) sums[i] = sums[2 * i] + sums[2 * i + 1];
  return sums[0] * gain;
}

}  // namespace flyx::test
