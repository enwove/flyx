// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// NVFP4 K/V cache reference (three-level per-head quantization: E2M1 codes, E4M3 block scale per 16 values,
// FP32 row factor inv = 1 / (2688 / amax) per (position, KV head)).
// Matches k_attn_prep's NVFP4 writer bit-for-bit on every architecture (portable e2m1_nearest rounding).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "flyx/kv_storage.h"
#include "ops/dtype/ref.h"

namespace flyx::ops {

inline size_t kv_nvfp4_row_bytes(int nkv, int hd) {
  return size_t(kv_storage::row_bytes(nkv, hd, kv_storage::KvFormat::nvfp4));
}

// Pack one position [nkv][hd] of float32 K (or V) values as k_attn_prep writes them:
//   row = [nkv * hd/2 code bytes (even dim in low nibble)][nkv * hd/16 block scale bytes][zero pad to 16 B]
//   inv[h] = 1.0f / (amax > 0 ? 2688.0f / amax : 1.0f)  (stored in ks/vs float planes)
// Every rounding step runs in float32, matching ops::round_nvfp4 and CUDA's portable k_attn_prep bit-for-bit.
inline void kv_nvfp4_pack(const float* x, int nkv, int hd, uint8_t* row, float* inv) {
  const size_t pr = kv_nvfp4_row_bytes(nkv, hd);
  const size_t code_bytes = size_t(nkv) * size_t(hd / 2);
  const size_t scale_bytes = size_t(nkv) * size_t(hd / 16);
  const int blocks = hd / 16;
  for (int h = 0; h < nkv; ++h) {
    const float* xh = x + size_t(h) * size_t(hd);
    float amax = 0.f;
    for (int d = 0; d < hd; ++d) amax = std::max(amax, std::fabs(xh[d]));
    const float g = amax > 0.f ? (6.f * 448.f) / amax : 1.f;
    inv[h] = 1.f / g;
    uint8_t* ch = row + size_t(h) * size_t(hd / 2);
    uint8_t* sh = row + code_bytes + size_t(h) * size_t(hd / 16);
    for (int b = 0; b < blocks; ++b) {
      float bmax = 0.f;
      for (int e = 0; e < 16; ++e) bmax = std::max(bmax, std::fabs(xh[16 * b + e]));
      const uint8_t sc = e4m3_nearest((bmax / 6.f) * g);
      sh[b] = sc;
      const float sv = static_cast<float>(e4m3_to_double(sc));
      const float fac = sv > 0.f ? g / sv : 0.f;
      for (int e = 0; e < 16; e += 2) {
        const uint8_t c0 = e2m1_nearest(xh[16 * b + e] * fac);
        const uint8_t c1 = e2m1_nearest(xh[16 * b + e + 1] * fac);
        ch[8 * b + e / 2] = uint8_t(c0 | (c1 << 4));
      }
    }
  }
  if (pr > code_bytes + scale_bytes) {
    std::memset(row + code_bytes + scale_bytes, 0, pr - (code_bytes + scale_bytes));
  }
}

// Unpack one position [nkv][hd] into float64: e2m1(code) * e4m3(block_scale) * double(inv[h]).
inline void kv_nvfp4_unpack(const uint8_t* row, const float* inv, int nkv, int hd, double* dst) {
  const size_t code_bytes = size_t(nkv) * size_t(hd / 2);
  const int blocks = hd / 16;
  for (int h = 0; h < nkv; ++h) {
    const uint8_t* ch = row + size_t(h) * size_t(hd / 2);
    const uint8_t* sh = row + code_bytes + size_t(h) * size_t(hd / 16);
    const double rinv = double(inv[h]);
    for (int b = 0; b < blocks; ++b) {
      const double sv = e4m3_to_double(sh[b]);
      for (int e = 0; e < 16; ++e) {
        const uint8_t byte = ch[8 * b + e / 2];
        const uint8_t code = (e & 1) ? uint8_t(byte >> 4) : uint8_t(byte & 0xFu);
        dst[size_t(h) * size_t(hd) + size_t(16 * b + e)] = e2m1_to_double(code) * sv * rinv;
      }
    }
  }
}

}  // namespace flyx::ops
