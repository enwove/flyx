// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Token choice in float64: argmax, sampling as ops/sampling/sampling.h
// defines it, and top-k.
#pragma once

#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>
#include <vector>

#include "flyx/backend_abi.h"
#include "ops/sampling/sampling.h"

namespace flyx::ops {

inline int argmax(const double* v, int n, const uint32_t* mask = nullptr) {
  int best = -1;
  for (int i = 0; i < n; ++i)
    if (allowed(mask, i) && (best < 0 || v[i] > v[best])) best = i;
  return best < 0 ? 0 : best;
}

// Token choice for one row of logits (see ops/sampling/sampling.h for the definition).
// `pos` is the absolute position the chosen token will occupy; `mask` the
// tokens allowed there (null: all); `counts[v]` how often token v was chosen
// earlier in the reply (null: a reply without penalties, or its first token).
inline int sample_token(const double* logits, int V, const flyx_gen_params& g, int64_t pos,
                        const uint32_t* mask = nullptr, const int* counts = nullptr) {
  std::vector<double> penalized;
  if (counts && (g.presence_penalty != 0.f || g.frequency_penalty != 0.f)) {
    penalized.assign(logits, logits + V);
    for (int v = 0; v < V; ++v)
      if (counts[v] > 0) penalized[v] -= penalty(double(g.presence_penalty), double(g.frequency_penalty), counts[v]);
    logits = penalized.data();
  }
  if (!(g.temperature > 0)) return argmax(logits, V, mask);
  double m = logits[0];
  for (int v = 1; v < V; ++v) m = std::max(m, logits[v]);
  std::vector<std::pair<double, int>> c;
  for (int v = 0; v < V; ++v) {
    double z = (logits[v] - m) / g.temperature;
    if (z > kSampleZMin) c.push_back({z, v});
  }
  std::sort(c.begin(), c.end(), [](const auto& a, const auto& b) { return a.first > b.first || (a.first == b.first && a.second < b.second); });
  size_t keep = c.size();
  auto keep_at_least = [&](double x) {
    size_t k = 0;
    while (k < keep && c[k].first >= x) ++k;
    keep = k;
  };
  if (g.top_k > 0 && size_t(g.top_k) < keep) keep_at_least(c[g.top_k - 1].first);
  if (g.top_p < 1.f) {
    double total = 0, cum = 0;
    for (size_t i = 0; i < keep; ++i) total += std::exp(c[i].first);
    for (size_t i = 0; i < keep; ++i) {
      cum += std::exp(c[i].first);
      if (cum >= double(g.top_p) * total) {
        keep_at_least(c[i].first);
        break;
      }
    }
  }
  int best = -1;
  double best_s = -INFINITY;
  for (size_t i = 0; i < keep; ++i) {
    if (!allowed(mask, c[i].second)) continue;
    double u = sample_uniform(g.seed, pos, c[i].second);
    double s = c[i].first - std::log(-std::log(u));
    if (best < 0 || s > best_s || (s == best_s && c[i].second < best)) {
      best_s = s;
      best = c[i].second;
    }
  }
  if (best >= 0) return best;
  // No kept token is allowed: the best allowed token of all, by the same noisy score.
  // Center at an allowed maximum so the noise on equally likely allowed tokens survives a very small temperature.
  if (mask) m = logits[argmax(logits, V, mask)];
  for (int v = 0; v < V; ++v) {
    if (!allowed(mask, v)) continue;
    double u = sample_uniform(g.seed, pos, v);
    double s = (logits[v] - m) / g.temperature - std::log(-std::log(u));
    if (best < 0 || s > best_s || (s == best_s && v < best)) {
      best_s = s;
      best = v;
    }
  }
  return best < 0 ? 0 : best;
}

// Top-k indices, highest first; ties go to the lower index.
inline void topk(const double* v, int n, int k, int* idx, double* val) {
  std::vector<int> order(n);
  for (int i = 0; i < n; ++i) order[i] = i;
  std::partial_sort(order.begin(), order.begin() + k, order.end(), [&](int a, int b) {
    return v[a] > v[b] || (v[a] == v[b] && a < b);
  });
  for (int i = 0; i < k; ++i) {
    idx[i] = order[i];
    val[i] = v[order[i]];
  }
}

// Exact float64 log_softmax for target_id (if 0 <= target_id < vocab) and deterministic top-K alternatives
// (sorted descending by logprob, ties broken by lower token ID; NaNs ordered below all non-NaN logits).
inline void logprobs_ref(const double* logits, int vocab, int target_id, int top_k, flyx_token_logprob* out) {
  if (!out) return;
  *out = {};
  if (!logits || vocab <= 0) return;

  int k = top_k < 0 ? 0 : top_k;
  if (k > FLYX_MAX_TOP_LOGPROBS) k = FLYX_MAX_TOP_LOGPROBS;
  if (k > vocab) k = vocab;

  double m = -INFINITY;
  bool any_non_nan = false;
  for (int v = 0; v < vocab; ++v) {
    const double z = logits[v];
    if (!std::isnan(z)) {
      if (!any_non_nan || z > m) m = z;
      any_non_nan = true;
    }
  }
  const bool finite_m = any_non_nan && std::isfinite(m);
  double log_sum_exp = 0.0;
  if (finite_m) {
    double sum_exp = 0.0;
    for (int v = 0; v < vocab; ++v) {
      const double z = logits[v];
      if (!std::isnan(z)) sum_exp += std::exp(z - m);
    }
    log_sum_exp = std::log(sum_exp);
  }

  auto to_lp = [&](double z) -> float {
    if (std::isnan(z)) return std::numeric_limits<float>::quiet_NaN();
    if (finite_m) return static_cast<float>((z - m) - log_sum_exp);
    if (any_non_nan && m == -INFINITY) return -INFINITY;
    return std::numeric_limits<float>::quiet_NaN();
  };

  if (target_id >= 0 && target_id < vocab) out->logprob = to_lp(logits[target_id]);
  out->n_top = k;
  if (k > 0) {
    std::vector<int> order(static_cast<size_t>(vocab));
    for (int v = 0; v < vocab; ++v) order[static_cast<size_t>(v)] = v;
    auto better = [&](int a, int b) {
      const double za = logits[a], zb = logits[b];
      const bool na = std::isnan(za), nb = std::isnan(zb);
      if (na && nb) return a < b;
      if (na != nb) return !na;
      if (za != zb) return za > zb;
      return a < b;
    };
    std::partial_sort(order.begin(), order.begin() + k, order.end(), better);
    for (int j = 0; j < k; ++j) {
      const int id = order[static_cast<size_t>(j)];
      out->top_ids[j] = id;
      out->top_logprobs[j] = to_lp(logits[id]);
    }
  }
}

inline void logprobs_ref(const float* logits, int vocab, int target_id, int top_k, flyx_token_logprob* out) {
  if (!out) return;
  *out = {};
  if (!logits || vocab <= 0) return;
  std::vector<double> buf(static_cast<size_t>(vocab));
  for (int v = 0; v < vocab; ++v) buf[static_cast<size_t>(v)] = static_cast<double>(logits[v]);
  logprobs_ref(buf.data(), vocab, target_id, top_k, out);
}

}  // namespace flyx::ops
