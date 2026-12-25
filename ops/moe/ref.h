// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Sparse Mixture-of-Experts routing and expert linear projections (3D stacked weights with optional per-expert scale).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <numeric>
#include <vector>

#include "ops/activation/ref.h"
#include "ops/linear/ref.h"

namespace flyx::ops {

// Route one token's router logits [n_experts] to top_k experts.
// gating_sigmoid: 1 = sigmoid(logits), 0 = softmax(logits).
// Optional bias shifts selection score only; weights come from unbiased probabilities.
// Optional expert_scale [n_experts]: each routed weight times its expert's scale, after the normalization and
// route_scale (Gemma 4's per-expert scale).
// bias_on_logits (flyx_moe_block.router_bias_on_logits, NemoChonk's Flash): the bias shifts the logits for the
// selection, sel[e] = logits[e] + bias[e], in place of the gated scores, sel[e] = probs[e] + bias[e]; the weights come
// from the probabilities either way.  The selection is the top_k largest sel, ties to the lower expert.
inline void moe_route(const double* logits, const double* bias, int n_experts, int top_k, bool gating_sigmoid,
                      bool norm_weights, double norm_eps, double route_scale, int32_t* idx_out, double* w_out,
                      const double* expert_scale = nullptr, bool bias_on_logits = false) {
  std::vector<double> probs(static_cast<size_t>(n_experts));
  if (gating_sigmoid) {
    for (int e = 0; e < n_experts; ++e) probs[size_t(e)] = sigmoid(logits[e]);
  } else {
    double mx = -INFINITY;
    for (int e = 0; e < n_experts; ++e) mx = std::max(mx, logits[e]);
    double z = 0.0;
    for (int e = 0; e < n_experts; ++e) z += (probs[size_t(e)] = std::exp(logits[e] - mx));
    for (int e = 0; e < n_experts; ++e) probs[size_t(e)] /= z;
  }
  std::vector<double> sel(static_cast<size_t>(n_experts));
  for (int e = 0; e < n_experts; ++e)
    sel[size_t(e)] = (bias_on_logits ? logits[e] : probs[size_t(e)]) + (bias ? bias[e] : 0.0);
  std::vector<int32_t> order(static_cast<size_t>(n_experts));
  std::iota(order.begin(), order.end(), 0);
  std::partial_sort(order.begin(), order.begin() + top_k, order.end(), [&](int32_t a, int32_t b) {
    const double sa = sel[size_t(a)], sb = sel[size_t(b)];
    return sa != sb ? sa > sb : a < b;
  });
  double sum = 0.0;
  for (int k = 0; k < top_k; ++k) {
    idx_out[k] = order[size_t(k)];
    w_out[k] = probs[size_t(idx_out[k])];
    sum += w_out[k];
  }
  const double denom = norm_weights ? (sum + norm_eps) : 1.0;
  for (int k = 0; k < top_k; ++k)
    w_out[k] = (w_out[k] / denom) * route_scale * (expert_scale ? expert_scale[idx_out[k]] : 1.0);
}

// Single-row linear against slice `expert` of a 3D weight [E, N, K] stored in float64,
// with the same input rounding contract as ops/linear/ref.h (q8 / nvfp4 / a16h / a16 / exact).
inline void linear_expert_f64(const double* x, int K, const double* W_all, int expert, int N, double* y) {
  const double* W = W_all + size_t(expert) * size_t(N) * size_t(K);
  for (int n = 0; n < N; ++n) {
    const double* wn = W + size_t(n) * size_t(K);
    double acc = 0.0;
    for (int k = 0; k < K; ++k) acc += x[k] * wn[k];
    y[n] = acc;
  }
}

// A sparse MoE's routed experts' adapters (backend_abi.h flyx_moe_block::lora, as Tinker packs them: gate's and up's
// lora_a one the experts share, their lora_b an expert's own; down's lora_a an expert's own, its lora_b shared), on
// one row, before the biases and the activation as the weights' products are.
//
// Gate's or up's second product for expert e: y[n] += sum_j (scale u[j]) b[e][n][j], b [E, N, rank], u = a x the
// row's first product (one for all its experts, linear_lora's first).
inline void moe_lora_gate_up(const double* u, int rank, double scale, const double* b_all, int expert, int N,
                             double* y) {
  const double* b = b_all + size_t(expert) * size_t(N) * size_t(rank);
  for (int n = 0; n < N; ++n) {
    double acc = 0.0;
    for (int j = 0; j < rank; ++j) acc += scale * u[j] * b[size_t(n) * size_t(rank) + size_t(j)];
    y[n] += acc;
  }
}

// Down's first product, an expert's own a on its activations t [K], weighted by the routing as the expert's output
// is: v[j] += w (a[e][j] . t), a [E, rank, K], the row's experts in their order.  After them its second product, b the
// experts share: y[n] += sum_j (scale v[j]) b[n][j], b [H, rank] (moe_lora_down_out).
inline void moe_lora_down(const double* t, int K, const double* a_all, int expert, double w, int rank, double* v) {
  const double* a = a_all + size_t(expert) * size_t(rank) * size_t(K);
  for (int j = 0; j < rank; ++j) {
    double acc = 0.0;
    for (int k = 0; k < K; ++k) acc += a[size_t(j) * size_t(K) + size_t(k)] * t[k];
    v[j] += w * acc;
  }
}
inline void moe_lora_down_out(const double* v, int rank, double scale, const double* b, int H, double* y) {
  for (int n = 0; n < H; ++n) {
    double acc = 0.0;
    for (int j = 0; j < rank; ++j) acc += scale * v[j] * b[size_t(n) * size_t(rank) + size_t(j)];
    y[n] += acc;
  }
}

}  // namespace flyx::ops
