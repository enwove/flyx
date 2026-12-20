// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/formula/rates.h"

#include <numeric>
namespace flyx::plan {
using namespace interfaces;
namespace {
template <class T>
std::vector<double> normalize(const T& a) {
  std::vector<double> v(a.begin(), a.end());
  for (auto& x : v)
    if (!std::isfinite(x) || x < 0) x = 0;
  double total = std::accumulate(v.begin(), v.end(), 0.);
  for (auto& x : v) x = total ? x / total : 1. / v.size();
  return v;
}
template <class T>
uint64_t count(const T& a) {
  return std::accumulate(a.begin(), a.end(), uint64_t{});
}
}  // namespace
ExpertHeatTable::LayerState& ExpertHeatTable::ensure_layer(int i, int n) {
  auto& s = layers_[i];
  if (s.n_experts != n) {
    s = {};
    s.n_experts = n;
    s.prior.assign(n, 1. / std::max(1, n));
    recompute_base(s);
  }
  return s;
}
void ExpertHeatTable::clear() {
  layers_.clear();
  any_signal_ = false;
  ++version_;
}
void ExpertHeatTable::walk_tree(const ModuleNode& node, std::map<int, std::vector<double>>* out) {
  for (auto& w : node.weights) {
    int id = w.expert_index >= 0 ? w.expert_index : node.expert_index;
    if (w.kind != ObjectKind::expert_group || id < 0) continue;
    auto& prior = (*out)[node.physical_layer];
    prior.resize(std::max(prior.size(), size_t(std::max(w.n_experts, id + 1))));
    prior[id] = w.prior_heat;
  }
  for (auto& c : node.children) walk_tree(c, out);
}
void ExpertHeatTable::seed_priors(const std::map<int, std::vector<double>>& priors) {
  auto next_version = version_ + 1;
  clear();
  for (auto& [layer, counts] : priors) set_layer_prior(layer, counts);
  version_ = next_version;
}
void ExpertHeatTable::seed_from_model_tree(const ModuleNode& node) {
  std::map<int, std::vector<double>> priors;
  walk_tree(node, &priors);
  seed_priors(priors);
}
void ExpertHeatTable::seed_from_manifest(const ResourceManifest& m) {
  std::map<int, std::vector<double>> priors;
  for (auto& o : m.objects)
    if (o.kind == ObjectKind::expert_group) {
      auto& v = priors[o.owner.index];
      auto n = std::max(1u, o.expert_count);
      v.resize(std::max(v.size(), size_t(o.expert_first) + n));
      for (uint32_t j = 0; j < n; j++) v[o.expert_first + j] = o.prior_heat / n;
    }
  seed_priors(priors);
}
void ExpertHeatTable::set_layer_prior(int i, std::span<const double> weights, bool empirical) {
  if (weights.empty()) return;
  auto& s = ensure_layer(i, int(weights.size()));
  auto prior = normalize(weights);
  for (auto& x : prior) x = (x + 1e-6 / prior.size()) / (1. + 1e-6);
  const bool signal = std::any_of(weights.begin(), weights.end(), [](double x) { return x > 0 && std::isfinite(x); });
  if (s.prior == prior && s.has_prior == signal && s.empirical_prior == (empirical && signal)) return;
  s.prior = std::move(prior);
  s.has_prior = signal;
  s.empirical_prior = empirical && s.has_prior;
  any_signal_ |= s.has_prior;
  recompute_base(s);
  ++version_;
}
double ExpertHeatTable::fit_mixture(std::span<const uint64_t> counts, std::span<const double> prompt,
                                    std::span<const double> base) {
  if (counts.size() != base.size() || prompt.size() != base.size() || !count(counts)) return 0;
  double lo = 0, hi = 1;
  for (int k = 0; k < 36; ++k) {
    double t = (lo + hi) * .5, score = 0;
    for (size_t i = 0; i < base.size(); ++i)
      score += counts[i] * (prompt[i] - base[i]) / std::max(1e-15, std::lerp(base[i], prompt[i], t));
    if (score > 0)
      lo = t;
    else
      hi = t;
  }
  return lo;
}
double ExpertHeatTable::active_decode_weight(std::span<const uint64_t> counts, std::span<const double> base) {
  if (counts.size() != base.size() || counts.empty()) return 0;
  double n = double(count(counts));
  if (n < 2) return 0;
  double variance = 0, signal = 0;
  for (size_t i = 0; i < base.size(); ++i) {
    double f = counts[i] / n;
    variance += f * (1 - f) / (n - 1);
    signal += (f - base[i]) * (f - base[i]);
  }
  return signal > 0 ? std::max(0., 1. - variance / signal) : 0.;
}
void ExpertHeatTable::recompute_base(LayerState& s) {
  s.base_share = s.decode_ema.empty() ? s.prior : s.decode_ema;
  if (!s.last_prompt_share.empty())
    for (int i = 0; i < s.n_experts; ++i)
      s.base_share[i] = std::lerp(s.base_share[i], s.last_prompt_share[i], s.prompt_mix);
  recompute_blended(s);
}
double ExpertHeatTable::recompute_blended(LayerState& s) {
  auto old = s.blended_share;
  s.blended_share = s.base_share;
  s.active_weight = active_decode_weight(s.active_decode_counts, s.base_share);
  if (s.active_weight > 0) {
    auto v = normalize(s.active_decode_counts);
    for (int i = 0; i < s.n_experts; ++i) s.blended_share[i] = std::lerp(s.base_share[i], v[i], s.active_weight);
  }
  double d = 0;
  for (size_t i = 0; i < old.size(); i++) d += std::abs(old[i] - s.blended_share[i]);
  return d;
}
bool ExpertHeatTable::observe_prompt(int i, std::span<const uint64_t> a) {
  if (!count(a)) return false;
  auto& s = ensure_layer(i, int(a.size()));
  auto before = s.blended_share;
  s.last_prompt_share = normalize(a);
  s.prompt_hits = count(a);
  if (!s.prompt_mix_obs) s.prompt_mix = s.empirical_prior ? 0. : s.has_prior ? .5 : 1.;
  s.active_decode_counts.clear();
  s.active_decode_hits = 0;
  recompute_base(s);
  any_signal_ = true;
  if (std::equal(before.begin(), before.end(), s.blended_share.begin(),
                 [](double x, double y) { return std::abs(x - y) < 1e-5; }))
    return false;
  ++version_;
  return true;
}
bool ExpertHeatTable::observe_active_decode(int i, std::span<const uint64_t> a) {
  if (!count(a)) return false;
  auto& s = ensure_layer(i, int(a.size()));
  s.active_decode_counts.resize(a.size());
  for (size_t j = 0; j < a.size(); ++j) s.active_decode_counts[j] += a[j];
  s.active_decode_hits += count(a);
  any_signal_ = true;
  if (recompute_blended(s) < 1e-5) return false;
  ++version_;
  return true;
}
void ExpertHeatTable::clear_active_decode() {
  for (auto& [i, s] : layers_)
    if (s.active_decode_hits) {
      s.active_decode_counts.clear();
      s.active_decode_hits = 0;
      recompute_blended(s);
      ++version_;
    }
}
bool ExpertHeatTable::observe_decode(int i, std::span<const uint64_t> a) {
  if (!count(a)) return false;
  auto& s = ensure_layer(i, int(a.size()));
  auto q = normalize(a);
  if (!s.last_prompt_share.empty()) {
    auto fit = fit_mixture(a, s.last_prompt_share, s.decode_ema.empty() ? s.prior : s.decode_ema);
    s.prompt_mix = std::lerp(s.prompt_mix, fit, 1. / (++s.prompt_mix_obs));
  }
  if (s.decode_ema.empty()) s.decode_ema = s.has_prior ? s.prior : q;
  for (size_t j = 0; j < a.size(); j++) s.decode_ema[j] = std::lerp(s.decode_ema[j], q[j], .2);
  s.decode_hits += count(a);
  s.active_decode_hits = 0;
  s.active_decode_counts.clear();
  recompute_base(s);
  ++version_;
  return any_signal_ = true;
}
bool ExpertHeatTable::has_active_decode(int i) const {
  return layers_.contains(i) && layers_.at(i).active_decode_hits > 0;
}
bool ExpertHeatTable::has_signal(int i) const {
  auto x = layer_stats(i);
  return x.has_prior || x.prompt_hits || x.decode_hits || has_active_decode(i);
}
ExpertHeatTable::LayerStats ExpertHeatTable::layer_stats(int i) const {
  if (!layers_.contains(i)) return {};
  auto& s = layers_.at(i);
  return {s.n_experts, s.has_prior, s.empirical_prior, s.prompt_mix, s.active_weight, s.prompt_hits, s.decode_hits};
}
double ExpertHeatTable::heat_share(int i, int first, int n, int total) const {
  if (n <= 0 || first < 0) return 0;
  auto it = layers_.find(i);
  if (it == layers_.end()) return total > 0 ? double(std::clamp(total - first, 0, n)) / total : 0;
  auto& p = it->second.blended_share;
  if (size_t(first) >= p.size()) return 0;
  return std::accumulate(p.begin() + first, p.begin() + std::min(p.size(), size_t(first) + n), 0.);
}
double ExpertHeatTable::expert_share(int i, int e, int total) const { return heat_share(i, e, 1, total); }
}  // namespace flyx::plan
