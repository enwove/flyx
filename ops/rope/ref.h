// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Rotary position embedding.
#pragma once

#include <algorithm>
#include <cmath>

#include "flyx/backend_types.h"

namespace flyx::ops {

inline bool rope_yarn_active(const flyx_rope_yarn& y) { return y.factor > 1.0; }

inline double rope_yarn_mscale(const flyx_rope_yarn& y) {
  if (!rope_yarn_active(y)) return 1.0;
  return y.attn_factor > 0.0 ? y.attn_factor : (0.1 * std::log(y.factor) + 1.0);
}

inline flyx_rope_yarn rope_yarn_params(double factor, int orig_ctx, double beta_fast = 32.0, double beta_slow = 1.0,
                                       double attn_factor = 0.0, double ext_factor = 1.0, int truncate = 1) {
  const double af = attn_factor > 0.0 ? attn_factor : (factor > 1.0 ? 0.1 * std::log(factor) + 1.0 : 1.0);
  return {factor, orig_ctx, truncate, beta_fast, beta_slow, af, ext_factor};
}

// Inverse rotary frequency for pair i in [0, rot_dim / 2), plain or YaRN-scaled.
inline double rope_inv_freq(int i, double theta, int rot_dim, const flyx_rope_yarn& y = {}) {
  const double pos_freq = std::pow(theta, (2.0 * i) / rot_dim);
  const double inv_extrap = 1.0 / pos_freq;
  if (!rope_yarn_active(y)) return inv_extrap;
  constexpr double kTwoPi = 6.283185307179586476925286766559;
  const double bf = y.beta_fast > 0.0 ? y.beta_fast : 32.0;
  const double bs = y.beta_slow > 0.0 ? y.beta_slow : 1.0;
  const double log_base = 2.0 * std::log(theta);
  double low = (rot_dim * std::log(double(y.orig_ctx) / (bf * kTwoPi))) / log_base;
  double high = (rot_dim * std::log(double(y.orig_ctx) / (bs * kTwoPi))) / log_base;
  if (y.truncate) {
    low = std::floor(low);
    high = std::ceil(high);
  }
  low = std::max(low, 0.0);
  high = std::min(high, double(rot_dim - 1));
  if (low == high) high += 0.001;
  const double ramp = std::clamp((double(i) - low) / (high - low), 0.0, 1.0);
  const double extrap = (1.0 - ramp) * y.ext_factor;
  const double inv_interp = 1.0 / (y.factor * pos_freq);
  return inv_interp * (1.0 - extrap) + inv_extrap * extrap;
}

// Proportional rotary's factor for pair i in [0, head_dim / 2) (Gemma 4's global layers, Hugging Face's
// _compute_proportional_rope_parameters): over the whole head, theta^(-2i/head_dim) for i < rot_dim / 2 and 0 past
// it (cos 1, sin 0: not rotated).
inline double rope_proportional_inv_freq(int i, double theta, int head_dim, int rot_dim) {
  return 2 * i < rot_dim ? 1.0 / std::pow(theta, (2.0 * i) / head_dim) : 0.0;
}

// The whole head's proportional factors, as a backend's table of them holds them.  inv: head_dim / 2 factors.
inline void proportional_inv_freq(double theta, int head_dim, int rot_dim, double* inv) {
  for (int i = 0; i < head_dim / 2; ++i) inv[i] = rope_proportional_inv_freq(i, theta, head_dim, rot_dim);
}

// Rotate-half RoPE on a whole head by proportional rotary's factors: pair i is dims i and i + head_dim / 2, of which
// the first rot_dim / 2 turn, at the frequencies the whole head would give them.
inline void rope_proportional(double* x, int pos, double theta, int head_dim, int rot_dim) {
  const int half = head_dim / 2;
  for (int i = 0; i < half; ++i) {
    const double inv = rope_proportional_inv_freq(i, theta, head_dim, rot_dim);
    const double a = pos * inv, c = std::cos(a), s = std::sin(a);
    const double x1 = x[i], x2 = x[i + half];
    x[i] = x1 * c - x2 * s;
    x[i + half] = x2 * c + x1 * s;
  }
}

// Rotate-half RoPE on the first rot_dim dims of one head (optional YaRN scaling on the rotary dims only).
inline void rope(double* x, int pos, double theta, int rot_dim, const flyx_rope_yarn& yarn = {}) {
  const int half = rot_dim / 2;
  const double mscale = rope_yarn_mscale(yarn);
  for (int i = 0; i < half; ++i) {
    const double inv = rope_inv_freq(i, theta, rot_dim, yarn);
    const double a = pos * inv, c = std::cos(a) * mscale, s = std::sin(a) * mscale;
    const double x1 = x[i], x2 = x[i + half];
    x[i] = x1 * c - x2 * s;
    x[i + half] = x2 * c + x1 * s;
  }
}

// Interleaved RoPE (FLYX_ROPE_INTERLEAVED) on the first rot_dim dims of one head: adjacent dims 2i and 2i + 1 turn
// as pair i, at theta^(-2i / rot_dim).  rope() of the same head with its dim 2i at i and 2i + 1 at i + rot_dim / 2
// gives the same values in that order (rope_halves_source).
inline void rope_interleaved(double* x, int pos, double theta, int rot_dim) {
  for (int i = 0; i < rot_dim / 2; ++i) {
    const double inv = rope_inv_freq(i, theta, rot_dim);
    const double a = pos * inv, c = std::cos(a), s = std::sin(a);
    const double x1 = x[2 * i], x2 = x[2 * i + 1];
    x[2 * i] = x1 * c - x2 * s;
    x[2 * i + 1] = x2 * c + x1 * s;
  }
}

// Of a head whose first rot_dim dims are interleaved, the dim that rope()'s halves order holds at d: what a backend
// that rotates halves reads such a head's dims by.
inline int rope_halves_source(int d, int rot_dim) {
  const int half = rot_dim / 2;
  if (d >= rot_dim) return d;
  return d < half ? 2 * d : 2 * (d - half) + 1;
}

// Which axis (0 = T, 1 = H, 2 = W) frequency pair `i` of [0, rot_dim/2) reads in 3D MRoPE.
// When sec is all zeros, always returns 0 (identical to 1D RoPE).
inline int mrope_axis(int i, const int sec[3], bool interleaved) {
  if (sec[0] == 0 && sec[1] == 0 && sec[2] == 0) return 0;
  if (interleaved) {
    if (i % 3 == 1 && i < 3 * sec[1]) return 1;
    if (i % 3 == 2 && i < 3 * sec[2]) return 2;
    return 0;
  }
  if (i < sec[0]) return 0;
  if (i < sec[0] + sec[1]) return 1;
  return 2;
}

// 3D Multimodal RoPE (interleaved or contiguous sections) on the first rot_dim dims of one head.
// When pt == ph == pw == pos, reduces identically to rope(x, pos, theta, rot_dim, yarn).
inline void rope_3d(double* x, int pt, int ph, int pw, double theta, int rot_dim, const int sec[3],
                    bool interleaved, const flyx_rope_yarn& yarn = {}) {
  const int p[3] = {pt, ph, pw};
  const int half = rot_dim / 2;
  const double mscale = rope_yarn_mscale(yarn);
  for (int i = 0; i < half; ++i) {
    const int pos = p[mrope_axis(i, sec, interleaved)];
    const double inv = rope_inv_freq(i, theta, rot_dim, yarn);
    const double a = pos * inv, c = std::cos(a) * mscale, s = std::sin(a) * mscale;
    const double x1 = x[i], x2 = x[i + half];
    x[i] = x1 * c - x2 * s;
    x[i + half] = x2 * c + x1 * s;
  }
}

// 2D Vision RoPE of a head at patch (ph, pw), by mode (flyx_vrope_kind); half = head_dim / 2 pairs, the first
// quarter = head_dim / 4 of them on one axis and the rest on the other.
// AXIAL_2D (Qwen3-VL / Qwen3.5 / Qwen3.8): pair i is dims (i, i + half); the first quarter turn by the row, the
// rest by the column, both at the frequencies theta^(-2j / half).
// PAIRWISE_WH: pair i is dims (2i, 2i + 1); the first quarter turn by the column, the rest by the row, one-based
// (zero for the class row, coordinate -1), at the same frequencies.
// PAIRWISE_HW_INTERLEAVED (Pixtral): pair i is dims (2i, 2i + 1); the first quarter turn by the zero-based row at the
// even frequencies theta^(-2j / half), the rest by the zero-based column at the odd ones theta^(-(2j + 1) / half).
inline void rope_2d_axial(double* x, int ph, int pw, double theta, int head_dim, int mode) {
  const int half = head_dim / 2;
  const int quarter = half / 2;
  const bool pairwise = mode == FLYX_VROPE_PAIRWISE_WH || mode == FLYX_VROPE_PAIRWISE_HW_INTERLEAVED;
  for (int i = 0; i < half; ++i) {
    const bool second_axis = i >= quarter;
    const int j = second_axis ? i - quarter : i;
    int coord = second_axis ? pw : ph;
    double exponent = 2.0 * j;
    if (mode == FLYX_VROPE_PAIRWISE_WH) coord = (second_axis ? ph : pw) + 1;
    if (mode == FLYX_VROPE_PAIRWISE_HW_INTERLEAVED && second_axis) exponent += 1.0;
    const double inv = 1.0 / std::pow(theta, exponent / half);
    const double a = coord * inv, c = std::cos(a), s = std::sin(a);
    const int a0 = pairwise ? 2 * i : i;
    const int a1 = pairwise ? a0 + 1 : i + half;
    const double x1 = x[a0], x2 = x[a1];
    x[a0] = x1 * c - x2 * s;
    x[a1] = x2 * c + x1 * s;
  }
}

}  // namespace flyx::ops
