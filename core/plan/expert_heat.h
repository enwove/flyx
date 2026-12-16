// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Pure-C++ per-expert hotness table for UnifiedPlanner (core/plan/).
//
// Models each physical layer's routing distribution over individual logical experts [0..E-1] by combining:
//   1. Model-declared routing priors carried on ModelTree ModuleKind::expert leaves (ResourceObject::prior_heat);
//   2. Online exponentially-decayed decode routing counts accumulated across completed requests;
//   3. Prompt-specific routing histograms blended via an online maximum-likelihood mixture weight (prompt_mix in [0, 1]);
//   4. The in-flight reply's routes, weighed by a positive-part James-Stein weight: only the part of their departure
//      from the blend above that multinomial sampling noise cannot explain moves the planning distribution.
//
// Pure math in core/plan: knows no model family, no backend internals, and no CUDA headers.
#pragma once

#include <cstdint>
#include <map>
#include <span>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"

namespace flyx::plan {

using RouterHits = std::map<int, std::vector<uint64_t>>;  // physical layer -> logical expert

class ExpertHeatTable {
 public:
  struct LayerStats {
    int n_experts = 0;
    bool has_prior = false;
    bool empirical_prior = false;       // the prior is a measured decode profile (set_layer_prior(..., true))
    double prompt_mix = 0.0;
    double active_decode_weight = 0.0;  // weight the in-flight reply's routes hold in the blend, in [0, 0.90]
    uint64_t prompt_hits = 0;
    uint64_t decode_hits = 0;
  };

  // Seed prior weights from a ModelTree's ModuleKind::expert leaves (idempotent; preserves any online stats).
  void seed_from_model_tree(const interfaces::ModuleNode& root);

  // Seed prior weights from a ResourceManifest's ObjectKind::expert_group objects (idempotent).
  void seed_from_manifest(const interfaces::ResourceManifest& manifest);

  // Explicit per-layer prior setter (unit tests and external profiles).  empirical_decode marks the weights as a
  // measured decode routing profile (this machine's earlier replies) rather than a declared or synthetic prior: until
  // this process has fitted prompt_mix from a finished reply, a prompt then moves at most kEmpiricalInitialPromptMixCap
  // of the layer's mass instead of kInitialPromptMixCap, since prefill routing need not resemble decode routing and the
  // profile already is decode routing.
  void set_layer_prior(int phys_layer, std::span<const double> prior_weights, bool empirical_decode = false);

  // Ingest per-logical-expert routing counts observed during a prompt prefill pass.
  // Returns true if the layer's blended ranking distribution moved enough to bump version().
  bool observe_prompt(int phys_layer, std::span<const uint64_t> counts);

  // Ingest per-logical-expert routing counts observed during an in-flight decode reply (mid-decode checkpoint).
  // Accumulates into the current reply's local active_decode distribution without polluting cross-request decode_ema
  // or prompt_mix MLE (those are updated once at request completion in observe_decode).
  bool observe_active_decode(int phys_layer, std::span<const uint64_t> delta_counts);

  // Ingest per-logical-expert routing counts observed during decode generation at request completion.
  // Automatically folds any active_decode counts accumulated mid-reply into total reply counts, updates prompt_mix
  // via MLE, refreshes base decode EMA, and clears active_decode state.
  bool observe_decode(int phys_layer, std::span<const uint64_t> counts);

  // Clear in-flight active decode counts without touching prompt or cross-request base state (e.g. on abort/cancel).
  void clear_active_decode();

  bool has_active_decode(int phys_layer) const;

  // Clear all state and reset version to 0.
  void clear();

  // Normalized probability mass summed across logical experts [expert_first, expert_first + expert_count).
  // Falls back to exact uniform share (expert_count / n_experts) when no non-uniform signal exists.
  double heat_share(int phys_layer, int expert_first, int expert_count, int fallback_total_experts = 0) const;

  // Individual logical expert share p(phys_layer, expert_id) in [0, 1].
  double expert_share(int phys_layer, int expert_id, int fallback_total_experts = 0) const;

  bool has_signal(int phys_layer) const;
  bool has_any_signal() const { return any_signal_; }
  uint64_t version() const { return version_; }
  LayerStats layer_stats(int phys_layer) const;

  // Weight in [0, 0.90] the in-flight reply's routing counts take against the pre-reply distribution base_p
  // (positive-part James-Stein shrinkage of a multinomial, whitened by the null covariance; see expert_heat.cpp).
  static double active_decode_weight(std::span<const uint64_t> counts, std::span<const double> base_p);

  // Pure-math MLE helper exposed for unit testing:
  //   argmax_{alpha in [0, 1]} sum_e counts[e] * log(alpha * prompt_p[e] + (1 - alpha) * base_p[e]).
  static double fit_mixture(std::span<const uint64_t> counts, std::span<const double> prompt_p,
                            std::span<const double> base_p);

 private:
  struct LayerState {
    int n_experts = 0;
    bool has_prior = false;
    bool empirical_prior = false;           // prior came from a measured decode profile
    std::vector<double> prior;              // normalized base prior (sums to 1.0 when has_prior)
    std::vector<double> decode_ema;         // exponentially-decayed decode routing counts
    std::vector<double> base_share;         // normalized prior + decode_ema (sums to 1.0)
    std::vector<double> last_prompt_share;  // normalized latest prompt share (sums to 1.0 when prompt_hits > 0)
    std::vector<uint64_t> active_decode_counts;  // cumulative routing counts observed mid-reply (cleared at finish)
    std::vector<double> blended_share;      // active normalized distribution for planning (sums to 1.0)
    double prompt_mix = 0.0;                // learned MLE mixture weight in [0, 1]
    double prompt_mix_obs = 0.0;            // number of decode mixture observations accumulated
    double active_weight = 0.0;             // last active_decode_weight applied in recompute_blended
    uint64_t prompt_hits = 0;               // total routed visits in latest prompt
    uint64_t active_decode_hits = 0;        // cumulative routed visits in current in-flight decode reply
    uint64_t decode_hits = 0;               // cumulative decode visits ingested
  };

  LayerState& ensure_layer(int phys_layer, int n_experts);
  void recompute_base(LayerState& ls);
  double recompute_blended(LayerState& ls);
  void seed_priors(const std::map<int, std::vector<double>>& priors);
  void walk_tree(const interfaces::ModuleNode& node, std::map<int, std::vector<double>>* priors_by_layer);

  std::map<int, LayerState> layers_;
  bool any_signal_ = false;
  uint64_t version_ = 0;
};

}  // namespace flyx::plan
