// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The QSA host K/V store's packed formats (qsa_host_store q4_0, and k8v4's K over a binary16 cache), bit for bit:
// the bytes a backend writes for one KV head's row of n = 32 * E values (n a power of two from 32 to 256), and the
// values it reads back.  A storage format, not arithmetic with a tolerance: every step below is the one float32
// rounding the kernels make, in their order, so the bytes match exactly.
//
// Walsh-Hadamard transform: butterflies (a + c, a - c), a the lower index's value, over the index strides 1, 2, ...,
// n / 2 in that order; then every value times the float32 nearest 1 / sqrt(n).  Orthonormal: its own inverse.
//
// q4_0 (ggml's Q4_0 of the transformed row: 18 bytes a block of 32 values): m the block's value of largest
// magnitude (of a positive and a negative one with the same magnitude, the positive), d = m / -8, id = 1 / d (0 when
// d is 0), code = trunc(fma(x, id, 8.5)) clamped to [0, 15].  Bytes: d as binary16 (nearest even, little-endian),
// then byte j = code j | code (j + 16) << 4.  Read back as (code - 8) * d16, transformed back.
//
// K8 (k8v4's K when the cache is binary16; not transformed: 66 bytes a block of 64 values, 34 for n = 32):
// s = binary16(max |x| / 127), code = rint(x / s) clamped to [-127, 127] (0 when s is 0).  Bytes: s, then the int8
// codes.  Read back as code * s.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#include "ops/dtype/ref.h"

namespace flyx::ops {

// binary16 bits of v (nearest even; past 65504 an infinity), and their value.
inline uint16_t f16_bits(float v) {
  const double r = round_f16(v), a = std::fabs(r);
  const uint16_t sign = std::signbit(r) ? 0x8000 : 0;
  if (std::isinf(a)) return sign | 0x7C00;
  if (a == 0) return sign;
  int e;
  std::frexp(a, &e);  // a in [2^(e-1), 2^e)
  if (e - 1 < -14) return uint16_t(sign | uint16_t(std::ldexp(a, 24)));  // a subnormal: multiples of 2^-24
  return uint16_t(sign | ((e - 1 + 15) << 10) | (int(std::ldexp(a, 11 - e)) - 1024));
}
inline float f16_value(uint16_t bits) {
  const int e = (bits >> 10) & 31, m = bits & 1023;
  const double v = e == 0 ? std::ldexp(double(m), -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(1024.0 + m, e - 25);
  return float((bits & 0x8000) ? -v : v);
}

// In place, n values.
inline void qsa_walsh_hadamard(float* x, int n) {
  for (int s = 1; s < n; s <<= 1)
    for (int i = 0; i < n; ++i)
      if (!(i & s)) {
        const float a = x[i], c = x[i | s];
        x[i] = a + c, x[i | s] = a - c;
      }
  const float scale = float(1.0 / std::sqrt(double(n)));
  for (int i = 0; i < n; ++i) x[i] *= scale;
}

inline int qsa_q4_row_bytes(int n) { return n / 32 * 18; }
inline int qsa_k8_row_bytes(int n) { return n < 64 ? 34 : n / 64 * 66; }

inline void qsa_pack_q4(const float* row, int n, uint8_t* out) {
  std::vector<float> x(row, row + n);
  qsa_walsh_hadamard(x.data(), n);
  for (int b = 0; b < n / 32; ++b) {
    const float* v = x.data() + 32 * b;
    float big = std::fabs(v[0]), value = v[0];
    for (int j = 1; j < 32; ++j)
      if (std::fabs(v[j]) > big || (std::fabs(v[j]) == big && v[j] > value)) big = std::fabs(v[j]), value = v[j];
    const float d = value / -8.f, id = d != 0.f ? 1.f / d : 0.f;
    const uint16_t d16 = f16_bits(d);
    int code[32];
    for (int j = 0; j < 32; ++j) code[j] = std::clamp(int(std::trunc(std::fma(v[j], id, 8.5f))), 0, 15);
    uint8_t* blk = out + 18 * b;
    blk[0] = uint8_t(d16 & 0xFF), blk[1] = uint8_t(d16 >> 8);
    for (int j = 0; j < 16; ++j) blk[2 + j] = uint8_t(code[j] | code[j + 16] << 4);
  }
}

inline void qsa_unpack_q4(const uint8_t* in, int n, float* row) {
  for (int b = 0; b < n / 32; ++b) {
    const uint8_t* blk = in + 18 * b;
    const float d = f16_value(uint16_t(blk[0] | blk[1] << 8));
    for (int j = 0; j < 32; ++j) row[32 * b + j] = float((j < 16 ? blk[2 + j] & 15 : blk[2 + j - 16] >> 4) - 8) * d;
  }
  qsa_walsh_hadamard(row, n);
}

inline void qsa_pack_k8(const float* row, int n, uint8_t* out) {
  const int block = std::min(n, 64);
  for (int b = 0; b < n / block; ++b) {
    const float* v = row + block * b;
    float big = 0.f;
    for (int j = 0; j < block; ++j) big = std::max(big, std::fabs(v[j]));
    const uint16_t s16 = f16_bits(big / 127.f);
    const float s = f16_value(s16);
    uint8_t* blk = out + (block + 2) * b;
    blk[0] = uint8_t(s16 & 0xFF), blk[1] = uint8_t(s16 >> 8);
    for (int j = 0; j < block; ++j)
      blk[2 + j] = uint8_t(int8_t(s > 0.f ? int(std::clamp(std::nearbyint(v[j] / s), -127.f, 127.f)) : 0));
  }
}

inline void qsa_unpack_k8(const uint8_t* in, int n, float* row) {
  const int block = std::min(n, 64);
  for (int b = 0; b < n / block; ++b) {
    const uint8_t* blk = in + (block + 2) * b;
    const float s = f16_value(uint16_t(blk[0] | blk[1] << 8));
    for (int j = 0; j < block; ++j) row[block * b + j] = float(int8_t(blk[2 + j])) * s;
  }
}

}  // namespace flyx::ops
