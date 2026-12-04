// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Float weights to GGML 4-bit blocks (Q4_K, IQ4_XS): the rounding a backend may give weights only a drafter reads
// (backend_abi.h: "quantize what only drafting reads"), such as an MTP layer's routed experts held in fewer bits
// than the file's.  The blocks are ggml's layouts, which ops/dtype/ggml.h decodes; the search is ours.  For each
// group of 32 values a few candidate scales, each refit by least squares to the codes it picks, the best kept; then
// the groups' scales rounded to the block's 6-bit steps and every code picked again for its rounded scale.
// Deterministic: a value's block depends only on the block's own 256 inputs.
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "ops/dtype/ggml.h"
#include "ops/dtype/ref.h"

namespace flyx::ops {

// Values one Q4_K or IQ4_XS block holds.
inline constexpr int kQuantBlockValues = 256;

// Whether quantize_block writes blocks of dtype.
inline bool quantize_supported(int dtype) { return dtype == FLYX_DT_GGML_Q4_K || dtype == FLYX_DT_GGML_IQ4_XS; }

namespace quantize_detail {

inline float f16_value(uint16_t bits) { return float(ggml::half(bits)); }

// kvalues_iq4nl's nearest entry to t (ties to the lower): the entries are integers, so every midpoint between two is
// a multiple of one half and floor(2t) names one entry for all t in [k/2, (k+1)/2).
struct NearestNl {
  std::array<uint8_t, 512> at{};  // floor(2t) + 256 -> code
  NearestNl() {
    for (int k = 0; k < 512; ++k) {
      const double t = (k - 256) / 2.0 + 0.25;  // inside [k/2, (k+1)/2): no midpoint
      int best = 0;
      for (int c = 1; c < 16; ++c)
        if (std::fabs(t - ggml::kvalues_iq4nl[c]) < std::fabs(t - ggml::kvalues_iq4nl[best])) best = c;
      at[size_t(k)] = uint8_t(best);
    }
  }
  int operator()(float t) const {
    const float k = std::floor(2.f * t) + 256.f;
    return at[size_t(k < 0.f ? 0.f : k > 511.f ? 511.f : k)];
  }
};

inline const NearestNl& nearest_nl() {
  static const NearestNl table;
  return table;
}

// Codes of x[0..32) for scale s (s != 0) and the squared error of s * kvalues_iq4nl[code], with the scale refit by
// least squares to those codes in *refit when asked.
inline double nl_codes(const float* x, float s, uint8_t* code, float* refit) {
  const NearestNl& near = nearest_nl();
  const float inv = 1.f / s;
  double xt = 0, tt = 0, xx = 0;
  for (int i = 0; i < 32; ++i) {
    const int c = near(x[i] * inv);
    code[i] = uint8_t(c);
    const double t = ggml::kvalues_iq4nl[c];
    xt += double(x[i]) * t;
    tt += t * t;
    xx += double(x[i]) * x[i];
  }
  if (refit) {
    *refit = tt > 0 ? float(xt / tt) : 0.f;
    return xx - (tt > 0 ? xt * xt / tt : 0.0);
  }
  return xx - 2 * s * xt + double(s) * s * tt;
}

// A group's scale for IQ4_XS's table: the largest magnitude at either end of the table (the table is not symmetric:
// -127..113, so a negative scale is another candidate), or slightly inside it (clipping that one value gives the rest
// finer steps); each refit to its codes.
inline float nl_group_scale(const float* x) {
  float amax = 0, xm = 0;
  for (int i = 0; i < 32; ++i)
    if (std::fabs(x[i]) > amax) amax = std::fabs(x[i]), xm = x[i];
  if (amax == 0) return 0.f;
  uint8_t code[32];
  double best = INFINITY;
  float scale = 0;
  for (float end : {113.f, -127.f})
    for (float f : {0.90f, 0.95f, 1.0f}) {
      float s = 0;
      const double e = nl_codes(x, xm / end * f, code, &s);
      if (s != 0 && e < best) best = e, scale = s;
    }
  return scale;
}

// x ~ a * q - m with q in 0..15, a >= 0, m >= 0 (Q4_K's group: d * scale * q - dmin * min): from the group's range,
// refit by least squares to the codes it picks a few times.
inline void k4_group(const float* x, float* a_out, float* m_out) {
  float lo = 0, hi = -INFINITY;
  for (int i = 0; i < 32; ++i) lo = std::min(lo, x[i]), hi = std::max(hi, x[i]);
  if (!(hi > lo)) {  // all equal and at most zero
    *a_out = 0, *m_out = -lo;
    return;
  }
  double a = (hi - lo) / 15.0, m = -lo;
  for (int it = 0; it < 3; ++it) {
    double sq = 0, sqq = 0, sx = 0, sxq = 0;
    for (int i = 0; i < 32; ++i) {
      const double q = std::clamp(std::nearbyint((x[i] + m) / a), 0.0, 15.0);
      sq += q, sqq += q * q, sx += x[i], sxq += x[i] * q;
    }
    const double det = 32 * sqq - sq * sq;
    if (det <= 0) break;
    double na = (32 * sxq - sq * sx) / det, nm = (sq * sxq - sqq * sx) / det;
    if (nm < 0) nm = 0, na = sqq > 0 ? sxq / sqq : 0;
    if (!(na > 0)) break;
    a = na, m = nm;
  }
  *a_out = float(a), *m_out = float(m);
}

}  // namespace quantize_detail

// One IQ4_XS block (136 bytes) of x[0..256).
inline void quantize_iq4_xs(const float* x, uint8_t* out) {
  using namespace quantize_detail;
  float s[8];
  float big = 0, sbig = 0;
  for (int g = 0; g < 8; ++g) {
    s[g] = nl_group_scale(x + 32 * g);
    if (std::fabs(s[g]) > big) big = std::fabs(s[g]), sbig = s[g];
  }
  ggml::block_iq4_xs b{};
  // The group scales are d * (l - 32), l in 0..63: the largest at -32 when negative, else at 31.
  const uint16_t d16 = float_to_f16_bits(big == 0 ? 0.f : big / (sbig < 0 ? 32.f : 31.f));
  const float d = f16_value(d16);
  b.d = d16;
  for (int g = 0; g < 8; ++g) {
    uint8_t code[32] = {};
    int l = 0;
    if (d > 0 && s[g] != 0) {
      // the rounded step and its neighbours: the one whose codes miss x least
      const int l0 = int(std::clamp(std::nearbyint(s[g] / d), -32.f, 31.f));
      double best = INFINITY;
      uint8_t c[32];
      for (int k = std::max(-32, l0 - 1); k <= std::min(31, l0 + 1); ++k) {
        if (k == 0) continue;
        const double e = nl_codes(x + 32 * g, d * float(k), c, nullptr);
        if (e < best) best = e, l = k, std::memcpy(code, c, 32);
      }
    }
    if (l == 0) std::fill(code, code + 32, uint8_t(8));  // a zero scale: every value 0 whatever its code
    const int ls = l + 32;
    b.scales_l[g / 2] |= uint8_t((ls & 15) << (4 * (g % 2)));
    b.scales_h |= uint16_t((ls >> 4) << (2 * g));
    for (int j = 0; j < 16; ++j) b.qs[16 * g + j] = uint8_t(code[j] | code[j + 16] << 4);
  }
  std::memcpy(out, &b, sizeof(b));
}

// One Q4_K block (144 bytes) of x[0..256).
inline void quantize_q4_k(const float* x, uint8_t* out) {
  using namespace quantize_detail;
  float a[8], m[8], amax = 0, mmax = 0;
  for (int g = 0; g < 8; ++g) {
    k4_group(x + 32 * g, &a[g], &m[g]);
    amax = std::max(amax, a[g]), mmax = std::max(mmax, m[g]);
  }
  ggml::block_q4_K b{};
  const uint16_t d16 = float_to_f16_bits(amax / 63.f), dmin16 = float_to_f16_bits(mmax / 63.f);
  const float d = f16_value(d16), dmin = f16_value(dmin16);
  b.data.data.d = d16;
  b.data.data.dmin = dmin16;
  int ls[8], lm[8];
  for (int g = 0; g < 8; ++g) {
    ls[g] = d > 0 ? int(std::clamp(std::nearbyint(a[g] / d), 0.f, 63.f)) : 0;
    lm[g] = dmin > 0 ? int(std::clamp(std::nearbyint(m[g] / dmin), 0.f, 63.f)) : 0;
  }
  for (int g = 0; g < 4; ++g) {  // ggml.h k_scale_min reads them back
    b.scales[g] = uint8_t(ls[g] | (ls[g + 4] >> 4) << 6);
    b.scales[g + 4] = uint8_t(lm[g] | (lm[g + 4] >> 4) << 6);
    b.scales[g + 8] = uint8_t((ls[g + 4] & 15) | (lm[g + 4] & 15) << 4);
  }
  for (int g = 0; g < 8; ++g) {
    const float A = d * float(ls[g]), M = dmin * float(lm[g]);
    for (int l = 0; l < 32; ++l) {
      const int q = A > 0 ? int(std::clamp(std::nearbyint((x[32 * g + l] + M) / A), 0.f, 15.f)) : 0;
      b.qs[g / 2 * 32 + l] |= uint8_t(q << (4 * (g % 2)));
    }
  }
  std::memcpy(out, &b, sizeof(b));
}

// One block of dtype (quantize_supported) of x[0..256) at out (flyx_block_bytes(dtype) bytes).
inline void quantize_block(int dtype, const float* x, uint8_t* out) {
  if (dtype == FLYX_DT_GGML_IQ4_XS) return quantize_iq4_xs(x, out);
  if (dtype == FLYX_DT_GGML_Q4_K) return quantize_q4_k(x, out);
  throw std::runtime_error("quantize_block: dtype " + std::to_string(dtype) + " is not Q4_K or IQ4_XS");
}

}  // namespace flyx::ops
