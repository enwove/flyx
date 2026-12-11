// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/expert_heat.h"

#include <algorithm>
#include <cmath>
#include <numeric>

namespace flyx::plan {
namespace {

constexpr double kEps = 1e-12;
// Equivalent decode-hit pseudo-count weight of the model's trained prior so early single-request decode samples
// refine rather than overwrite a strong trained prior, while sustained workloads gradually dominate.
constexpr double kPriorPseudoHits = 16384.0;
// Conservative initial prompt-mixture weight before decode observations fit prompt_mix via MLE.
constexpr double kInitialPromptMixCap = 0.30;
// Empirical-Bayes Dirichlet shrinkage scale (in expert route visits) for the current in-flight reply's live decode
// distribution: reaches 50% weight after 512 route visits (~64 tokens at top-8) and ~67% at 1024 visits (~128 tokens),
// letting long structured/code replies quickly specialize beyond a short English prompt without overfitting tiny bursts.
constexpr double kActiveDecodeShrinkHits = 512.0;
// Minimum L1 probability-mass shift across a layer before bumping version() to trigger a decode layout update.
constexpr double kMinReplanL1Shift = 0.015;

bool is_non_uniform(const std::vector<double>& v) {
  if (v.size() <= 1) return false;
  double lo = v[0], hi = v[0];
  for (double x : v) {
    if (x < lo) lo = x;
    if (x > hi) hi = x;
  }
  return (hi - lo) > 1e-9 * std::max(1.0, hi);
}

void normalize_probs(std::vector<double>& dst, const std::vector<double>& raw, double smooth = 1e-6) {
  const size_t n = raw.size();
  dst.assign(n, 0.0);
  if (n == 0) return;
  double sum = 0.0;
  for (double x : raw) {
    if (x > 0.0 && std::isfinite(x)) sum += x;
  }
  if (!(sum > 0.0)) {
    const double u = 1.0 / double(n);
    std::fill(dst.begin(), dst.end(), u);
    return;
  }
  const double floor_add = smooth / double(n);
  double total = 0.0;
  for (size_t i = 0; i < n; ++i) {
    const double v = (raw[i] > 0.0 && std::isfinite(raw[i])) ? (raw[i] / sum) : 0.0;
    dst[i] = v + floor_add;
    total += dst[i];
  }
  for (double& x : dst) x /= total;
}

double l1_distance(const std::vector<double>& a, const std::vector<double>& b) {
  if (a.size() != b.size()) return 2.0;
  double s = 0.0;
  for (size_t i = 0; i < a.size(); ++i) s += std::fabs(a[i] - b[i]);
  return s;
}

}  // namespace

double ExpertHeatTable::fit_mixture(std::span<const uint64_t> counts, std::span<const double> prompt_p,
                                    std::span<const double> base_p) {
  const size_t n = counts.size();
  if (n == 0 || prompt_p.size() != n || base_p.size() != n) return 0.0;
  uint64_t total = 0;
  for (uint64_t c : counts) total += c;
  if (total == 0) return 0.0;

  auto ll = [&](double alpha) -> double {
    const double a = std::clamp(alpha, 0.0, 1.0);
    const double b = 1.0 - a;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
      if (counts[i] == 0) continue;
      const double p = std::max(a * prompt_p[i] + b * base_p[i], kEps);
      sum += double(counts[i]) * std::log(p);
    }
    return sum;
  };

  // Coarse 21-point grid + golden-section refinement on the strictly concave 1D log-likelihood.
  double best_a = 0.0;
  double best_ll = ll(0.0);
  for (int i = 1; i <= 20; ++i) {
    const double a = double(i) / 20.0;
    const double v = ll(a);
    if (v > best_ll) {
      best_ll = v;
      best_a = a;
    }
  }
  double lo = std::max(0.0, best_a - 0.05);
  double hi = std::min(1.0, best_a + 0.05);
  constexpr double kInvPhi = 0.6180339887498949;
  for (int it = 0; it < 24; ++it) {
    const double m1 = hi - kInvPhi * (hi - lo);
    const double m2 = lo + kInvPhi * (hi - lo);
    if (ll(m1) > ll(m2)) hi = m2;
    else lo = m1;
  }
  const double mid = 0.5 * (lo + hi);
  return ll(mid) >= best_ll ? mid : best_a;
}

ExpertHeatTable::LayerState& ExpertHeatTable::ensure_layer(int phys_layer, int n_experts) {
  auto& ls = layers_[phys_layer];
  if (n_experts > 0 && ls.n_experts != n_experts) {
    ls = LayerState{};
    ls.n_experts = n_experts;
    const double u = 1.0 / double(n_experts);
    ls.prior.assign(size_t(n_experts), u);
    ls.decode_ema.assign(size_t(n_experts), 0.0);
    ls.base_share.assign(size_t(n_experts), u);
    ls.blended_share.assign(size_t(n_experts), u);
  }
  return ls;
}

void ExpertHeatTable::recompute_base(LayerState& ls) {
  if (ls.n_experts <= 0) return;
  const size_t n = size_t(ls.n_experts);
  double dec_sum = 0.0;
  for (double x : ls.decode_ema) {
    if (x > 0.0) dec_sum += x;
  }
  if (dec_sum <= 0.0) {
    ls.base_share = ls.prior;
    return;
  }
  std::vector<double> combined(n, 0.0);
  const double prior_w = ls.has_prior ? kPriorPseudoHits : double(n);
  for (size_t i = 0; i < n; ++i) {
    combined[i] = prior_w * ls.prior[i] + ls.decode_ema[i];
  }
  normalize_probs(ls.base_share, combined);
}

double ExpertHeatTable::recompute_blended(LayerState& ls) {
  if (ls.n_experts <= 0) return 0.0;
  const std::vector<double> prev = ls.blended_share;
  const size_t n = size_t(ls.n_experts);
  if (ls.prompt_hits == 0 || ls.last_prompt_share.size() != n) {
    ls.blended_share = ls.base_share;
  } else {
    // Shrinkage factor for short prompts so noisy 16-token prompts never thrash the cache while 1K+ prompts engage.
    const double n_scale = double(ls.prompt_hits) / (double(ls.prompt_hits) + 2048.0);
    const double alpha_raw = ls.prompt_mix_obs > 0.0 ? ls.prompt_mix : kInitialPromptMixCap;
    const double alpha = std::clamp(alpha_raw * n_scale, 0.0, 0.85);
    const double beta = 1.0 - alpha;
    ls.blended_share.resize(n);
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
      ls.blended_share[i] = alpha * ls.last_prompt_share[i] + beta * ls.base_share[i];
      sum += ls.blended_share[i];
    }
    if (sum > 0.0) {
      for (double& x : ls.blended_share) x /= sum;
    }
  }
  if (ls.active_decode_hits > 0 && ls.active_decode_counts.size() == n) {
    std::vector<double> raw_active(n, 0.0);
    for (size_t i = 0; i < n; ++i) raw_active[i] = double(ls.active_decode_counts[i]);
    std::vector<double> active_p;
    normalize_probs(active_p, raw_active);
    const double w_act =
        std::clamp(double(ls.active_decode_hits) / (double(ls.active_decode_hits) + kActiveDecodeShrinkHits), 0.0, 0.90);
    const double w_prior = 1.0 - w_act;
    double sum = 0.0;
    for (size_t i = 0; i < n; ++i) {
      ls.blended_share[i] = w_act * active_p[i] + w_prior * ls.blended_share[i];
      sum += ls.blended_share[i];
    }
    if (sum > 0.0) {
      for (double& x : ls.blended_share) x /= sum;
    }
  }
  return l1_distance(prev, ls.blended_share);
}

void ExpertHeatTable::walk_tree(const interfaces::ModuleNode& node,
                                std::map<int, std::vector<double>>* priors_by_layer) {
  if (node.kind == interfaces::ModuleKind::expert && node.physical_layer >= 0 && node.expert_index >= 0 &&
      !node.weights.empty()) {
    auto& vec = (*priors_by_layer)[node.physical_layer];
    const size_t idx = size_t(node.expert_index);
    const size_t need = std::max(idx + 1, size_t(std::max(node.weights[0].n_experts, 0)));
    if (vec.size() < need) vec.resize(need, 0.0);
    vec[idx] = std::max(0.0, node.weights[0].prior_heat);
  }
  for (const auto& child : node.children) {
    walk_tree(child, priors_by_layer);
  }
}

void ExpertHeatTable::seed_from_model_tree(const interfaces::ModuleNode& root) {
  std::map<int, std::vector<double>> priors;
  walk_tree(root, &priors);
  bool changed = false;
  for (const auto& [p, vec] : priors) {
    if (vec.empty()) continue;
    auto& ls = ensure_layer(p, int(vec.size()));
    if (is_non_uniform(vec)) {
      std::vector<double> norm;
      normalize_probs(norm, vec);
      if (!ls.has_prior || l1_distance(ls.prior, norm) > 1e-6) {
        ls.prior = std::move(norm);
        ls.has_prior = true;
        any_signal_ = true;
        recompute_base(ls);
        if (recompute_blended(ls) > 1e-6) changed = true;
      }
    }
  }
  if (changed) ++version_;
}

void ExpertHeatTable::seed_from_manifest(const interfaces::ResourceManifest& manifest) {
  std::map<int, std::vector<double>> priors;
  for (const auto& o : manifest.objects) {
    if (o.kind != interfaces::ObjectKind::expert_group || o.owner.kind != interfaces::OwnerKind::layer) continue;
    if (o.expert_count == 0) continue;
    auto& vec = priors[o.owner.index];
    const size_t end = size_t(o.expert_first + o.expert_count);
    if (vec.size() < end) vec.resize(end, 0.0);
    const double per_exp = (o.prior_heat > 0.0 && std::isfinite(o.prior_heat))
                               ? (o.prior_heat / double(o.expert_count))
                               : 0.0;
    for (uint32_t i = 0; i < o.expert_count; ++i) {
      vec[size_t(o.expert_first + i)] = per_exp;
    }
  }
  bool changed = false;
  for (const auto& [p, vec] : priors) {
    if (vec.empty()) continue;
    auto& ls = ensure_layer(p, int(vec.size()));
    if (is_non_uniform(vec)) {
      std::vector<double> norm;
      normalize_probs(norm, vec);
      if (!ls.has_prior || l1_distance(ls.prior, norm) > 1e-6) {
        ls.prior = std::move(norm);
        ls.has_prior = true;
        any_signal_ = true;
        recompute_base(ls);
        if (recompute_blended(ls) > 1e-6) changed = true;
      }
    }
  }
  if (changed) ++version_;
}

void ExpertHeatTable::set_layer_prior(int phys_layer, std::span<const double> prior_weights) {
  if (prior_weights.empty()) return;
  auto& ls = ensure_layer(phys_layer, int(prior_weights.size()));
  std::vector<double> raw(prior_weights.begin(), prior_weights.end());
  ls.has_prior = is_non_uniform(raw);
  normalize_probs(ls.prior, raw);
  if (ls.has_prior) any_signal_ = true;
  recompute_base(ls);
  if (recompute_blended(ls) > 1e-6) ++version_;
}

bool ExpertHeatTable::observe_prompt(int phys_layer, std::span<const uint64_t> counts) {
  if (counts.empty()) return false;
  uint64_t total = 0;
  for (uint64_t c : counts) total += c;
  if (total == 0) return false;

  auto& ls = ensure_layer(phys_layer, int(counts.size()));
  std::vector<double> raw(counts.size());
  for (size_t i = 0; i < counts.size(); ++i) raw[i] = double(counts[i]);
  normalize_probs(ls.last_prompt_share, raw);
  ls.prompt_hits = total;
  ls.active_decode_counts.clear();
  ls.active_decode_hits = 0;
  if (is_non_uniform(raw)) any_signal_ = true;

  const double shift = recompute_blended(ls);
  if (shift >= kMinReplanL1Shift) {
    ++version_;
    return true;
  }
  return false;
}

bool ExpertHeatTable::observe_active_decode(int phys_layer, std::span<const uint64_t> delta_counts) {
  if (delta_counts.empty()) return false;
  uint64_t delta_total = 0;
  for (uint64_t c : delta_counts) delta_total += c;
  if (delta_total == 0) return false;

  auto& ls = ensure_layer(phys_layer, int(delta_counts.size()));
  if (ls.active_decode_counts.size() != delta_counts.size()) {
    ls.active_decode_counts.assign(delta_counts.size(), 0);
    ls.active_decode_hits = 0;
  }
  // Recency-weighted active decode counts: once the in-flight reply exceeds a half-life window (~256 tokens),
  // gently decay older counts so regime transitions (e.g. <think> prose -> structured JSON/code) converge rapidly
  // onto the new active working set instead of keeping stale early-reply experts pinned.
  constexpr uint64_t kActiveDecayFloor = 2048;
  if (ls.active_decode_hits >= kActiveDecayFloor) {
    const double keep = std::exp(-double(delta_total) / 4096.0);
    uint64_t decayed_sum = 0;
    for (size_t i = 0; i < ls.active_decode_counts.size(); ++i) {
      ls.active_decode_counts[i] = uint64_t(std::llround(double(ls.active_decode_counts[i]) * keep));
      decayed_sum += ls.active_decode_counts[i];
    }
    ls.active_decode_hits = decayed_sum;
  }
  for (size_t i = 0; i < delta_counts.size(); ++i) {
    ls.active_decode_counts[i] += delta_counts[i];
  }
  ls.active_decode_hits += delta_total;
  std::vector<double> raw(delta_counts.size());
  for (size_t i = 0; i < delta_counts.size(); ++i) raw[i] = double(ls.active_decode_counts[i]);
  if (is_non_uniform(raw)) any_signal_ = true;

  const double shift = recompute_blended(ls);
  if (shift >= kMinReplanL1Shift) {
    ++version_;
    return true;
  }
  return false;
}

bool ExpertHeatTable::observe_decode(int phys_layer, std::span<const uint64_t> counts) {
  if (counts.empty()) return false;
  auto& ls = ensure_layer(phys_layer, int(counts.size()));
  std::vector<uint64_t> total_counts(counts.begin(), counts.end());
  if (ls.active_decode_hits > 0 && ls.active_decode_counts.size() == total_counts.size()) {
    for (size_t i = 0; i < total_counts.size(); ++i) {
      total_counts[i] += ls.active_decode_counts[i];
    }
  }
  ls.active_decode_counts.clear();
  ls.active_decode_hits = 0;

  uint64_t total = 0;
  for (uint64_t c : total_counts) total += c;
  if (total == 0) {
    const double shift = recompute_blended(ls);
    if (shift >= kMinReplanL1Shift) {
      ++version_;
      return true;
    }
    return false;
  }

  // 1. Update MLE prompt_mix using the prompt distribution that preceded this decode reply.
  if (ls.prompt_hits > 0 && ls.last_prompt_share.size() == total_counts.size() && total >= 32) {
    const double alpha_hat = fit_mixture(total_counts, ls.last_prompt_share, ls.base_share);
    const double w_new = std::min(0.25, double(total) / (double(total) + 256.0));
    if (ls.prompt_mix_obs <= 0.0) {
      ls.prompt_mix = alpha_hat;
    } else {
      ls.prompt_mix = (1.0 - w_new) * ls.prompt_mix + w_new * alpha_hat;
    }
    ls.prompt_mix_obs += 1.0;
  }

  // 2. Exponentially decay historical decode EMA and accumulate the full reply's decode counts once.
  constexpr double kDecay = 0.96;
  for (size_t i = 0; i < total_counts.size(); ++i) {
    ls.decode_ema[i] = ls.decode_ema[i] * kDecay + double(total_counts[i]);
  }
  ls.decode_hits += total;
  if (is_non_uniform(ls.decode_ema)) any_signal_ = true;

  recompute_base(ls);
  const double shift = recompute_blended(ls);
  if (shift >= kMinReplanL1Shift) {
    ++version_;
    return true;
  }
  return false;
}

void ExpertHeatTable::clear_active_decode() {
  bool changed = false;
  for (auto& [p, ls] : layers_) {
    if (ls.active_decode_hits == 0 && ls.active_decode_counts.empty()) continue;
    ls.active_decode_counts.clear();
    ls.active_decode_hits = 0;
    if (recompute_blended(ls) >= kMinReplanL1Shift) changed = true;
  }
  if (changed) ++version_;
}

bool ExpertHeatTable::has_active_decode(int phys_layer) const {
  auto it = layers_.find(phys_layer);
  return it != layers_.end() && it->second.active_decode_hits > 0;
}

void ExpertHeatTable::clear_prompt() {
  bool changed = false;
  for (auto& [p, ls] : layers_) {
    if (ls.prompt_hits == 0 && ls.active_decode_hits == 0) continue;
    ls.prompt_hits = 0;
    ls.last_prompt_share.clear();
    ls.active_decode_counts.clear();
    ls.active_decode_hits = 0;
    if (recompute_blended(ls) >= kMinReplanL1Shift) changed = true;
  }
  if (changed) ++version_;
}

void ExpertHeatTable::clear() {
  layers_.clear();
  any_signal_ = false;
  version_ = 0;
}

double ExpertHeatTable::heat_share(int phys_layer, int expert_first, int expert_count,
                                   int fallback_total_experts) const {
  if (expert_count <= 0) return 0.0;
  auto it = layers_.find(phys_layer);
  if (it == layers_.end() || it->second.n_experts <= 0 || it->second.blended_share.empty()) {
    const int denom = std::max(fallback_total_experts, expert_first + expert_count);
    return denom > 0 ? double(expert_count) / double(denom) : 0.0;
  }
  const auto& share = it->second.blended_share;
  double sum = 0.0;
  const int lo = std::max(0, expert_first);
  const int hi = std::min(int(share.size()), expert_first + expert_count);
  for (int e = lo; e < hi; ++e) sum += share[size_t(e)];
  return sum;
}

double ExpertHeatTable::expert_share(int phys_layer, int expert_id, int fallback_total_experts) const {
  return heat_share(phys_layer, expert_id, 1, fallback_total_experts);
}

bool ExpertHeatTable::has_signal(int phys_layer) const {
  auto it = layers_.find(phys_layer);
  if (it == layers_.end()) return false;
  return it->second.has_prior || it->second.decode_hits > 0 || it->second.prompt_hits > 0;
}

ExpertHeatTable::LayerStats ExpertHeatTable::layer_stats(int phys_layer) const {
  LayerStats s;
  auto it = layers_.find(phys_layer);
  if (it == layers_.end()) return s;
  s.n_experts = it->second.n_experts;
  s.has_prior = it->second.has_prior;
  s.prompt_mix = it->second.prompt_mix;
  s.prompt_hits = it->second.prompt_hits;
  s.decode_hits = it->second.decode_hits;
  return s;
}

}  // namespace flyx::plan
