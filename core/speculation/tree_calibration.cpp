// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/tree_calibration.h"

#include <algorithm>
#include <cmath>

namespace flyx {

int tree_chain_rows(const int32_t* parents, int n_drafts, int most) {
  const int n = std::min(n_drafts, most);
  int i = 0;
  while (i < n && parents[i] == i - 1) ++i;
  return i;
}

float tree_edge_logit(float q) {
  if (!(q > 0.f)) return -TreeCalibration::kLogitClamp;
  if (!(q < 1.f)) return TreeCalibration::kLogitClamp;
  return std::clamp(std::log(q) - std::log1p(-q), -TreeCalibration::kLogitClamp, TreeCalibration::kLogitClamp);
}

void TreeCalibration::resize(int drafters) {
  std::lock_guard<std::mutex> lock(mu_);
  fit_.assign(size_t(std::max(drafters, 0)), {});
}

void TreeCalibration::get(int drafter, bool sampled, flyx_tree_calibration* out) const {
  std::lock_guard<std::mutex> lock(mu_);
  const Fit* f = drafter >= 0 && size_t(drafter) < fit_.size() ? &fit_[size_t(drafter)][sampled ? 1 : 0] : nullptr;
  for (int d = 0; d < kDepths; ++d) {
    out->a[d] = f ? f->depth[size_t(d)].slope() : 1.f;
    out->b[d] = f ? f->depth[size_t(d)].bias() : 0.f;
  }
}

void TreeCalibration::observe(int drafter, bool sampled, const int32_t* drafts, const int32_t* parents,
                              const float* edge_prob, int n_drafts, const int32_t* tokens, int n_accepted) {
  const int n = std::clamp(n_drafts, 0, FLYX_MAX_ROWS - 1);  // edge_prob holds FLYX_MAX_ROWS drafts' at most
  if (n == 0) return;
  // Each draft's parent's depth (the anchor's 0) and whether the round accepted it: the accepted path, from the
  // anchor down the child whose token is the round's next.
  int edge_depth[FLYX_MAX_ROWS];
  bool on_path[FLYX_MAX_ROWS] = {};
  for (int i = 0; i < n; ++i) {
    const int p = parents[i];
    if (p < -1 || p >= i) return;  // not a tree as the result gives one: nothing to read
    edge_depth[i] = p < 0 ? 0 : edge_depth[p] + 1;
  }
  for (int j = 0, at = -1; j < std::min(n_accepted, n); ++j) {
    int child = -1;
    for (int i = 0; i < n && child < 0; ++i)
      if (parents[i] == at && drafts[i] == tokens[j]) child = i;
    if (child < 0) break;
    on_path[child] = true;
    at = child;
  }
  std::lock_guard<std::mutex> lock(mu_);
  if (drafter < 0 || size_t(drafter) >= fit_.size()) return;
  Fit& f = fit_[size_t(drafter)][sampled ? 1 : 0];
  for (int i = 0; i < n; ++i) {
    const int p = parents[i];
    if ((p >= 0 && !on_path[p]) || !(edge_prob[i] > 0.f)) continue;  // its parent rejected, or no q known
    const int d = std::min(edge_depth[i], kDepths - 1);
    f.depth[size_t(d)].observe(tree_edge_logit(edge_prob[i]), on_path[i] ? 1.f : 0.f, kLimits);
    ++f.samples;
  }
}

int64_t TreeCalibration::samples(int drafter, bool sampled) const {
  std::lock_guard<std::mutex> lock(mu_);
  return drafter >= 0 && size_t(drafter) < fit_.size() ? fit_[size_t(drafter)][sampled ? 1 : 0].samples : 0;
}

}  // namespace flyx
