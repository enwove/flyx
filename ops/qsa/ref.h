// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// An attention block's indexer (backend ABI flyx_attn_block::index_mode): Qwen4Exp's QSA, which scores groups of raw
// rotary keys, and DeepSeek's lightning indexer, DSA (ABI 142, NemoChonk's), which scores a key a token; the
// positions either selects.
#pragma once

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>

#include "ops/dtype/ref.h"
#include "ops/norm/ref.h"

namespace flyx::ops {

inline double qsa_score(const double* queries, const double* pooled_key, int heads, int dim) {
  double total = 0;
  for (int h = 0; h < heads; ++h) {
    double dot = 0;
    for (int i = 0; i < dim; ++i) dot += queries[size_t(h) * dim + i] * pooled_key[i];
    total += std::max(0.0, dot);
  }
  return total / std::sqrt(double(dim));
}

// The budget / ratio best groups by score (a higher score first; equal scores: the earlier group, -0 equal to +0; a
// NaN score below every number), each group's ratio positions, then the trailing positions of no complete group, all
// in ascending order; every position where no more groups than that are visible.  Gather in logical KV order so the
// selected set alone determines the sum.
inline std::vector<int> qsa_positions(const std::vector<double>& scores, int visible, int ratio, int budget) {
  std::vector<int> order(scores.size());
  std::iota(order.begin(), order.end(), 0);
  const size_t keep = std::min(order.size(), size_t(budget / ratio));
  if (keep < order.size()) {
    std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int a, int b) {
      const double x = scores[a], y = scores[b];
      if (std::isnan(x) != std::isnan(y)) return std::isnan(y);
      return !std::isnan(x) && x != y ? x > y : a < b;
    });
    order.resize(keep);
    std::sort(order.begin(), order.end());
  }
  std::vector<int> positions;
  for (int group : order)
    for (int i = 0; i < ratio; ++i) positions.push_back(group * ratio + i);
  for (int t = int(scores.size()) * ratio; t < visible; ++t) positions.push_back(t);
  return positions;
}

// DSA's index key (ABI 142): layernorm(k_proj; w, b, eps), rounded to binary16 (round_kv16, a binary16 K/V cache's
// value) where key_bits is 16, kept where 32.  key may be k_proj.
inline void dsa_key(const double* k_proj, const double* w, const double* b, double eps, int dim, int key_bits,
                    double* key) {
  layernorm(k_proj, w, b, dim, eps, key);
  if (key_bits == 16)
    for (int i = 0; i < dim; ++i) key[i] = round_kv16(key[i]);
}

// DSA's score of one position (ABI 142): sum_h w[h] max(0, q_h . key), h in order (a NaN product counts as 0, as
// fmaxf takes it); q [heads][dim], w [heads] already divided by sqrt(dim heads).  Signed.  Selection: qsa_positions(
// scores, visible, 1, budget) (equal scores: the earlier position; -0 and +0 are equal; a NaN score below every
// number; ascending output; every position where visible <= budget).
inline double dsa_score(const double* q, const double* w, const double* key, int heads, int dim) {
  double total = 0;
  for (int h = 0; h < heads; ++h) {
    double dot = 0;
    for (int i = 0; i < dim; ++i) dot += q[size_t(h) * dim + i] * key[i];
    total += w[h] * std::max(0.0, dot);
  }
  return total;
}

}  // namespace flyx::ops
