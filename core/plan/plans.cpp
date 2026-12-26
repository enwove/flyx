// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/plans.h"

#include <algorithm>

namespace flyx::plan {

int Plans::widest() const { return widths.empty() ? 0 : *std::max_element(widths.begin(), widths.end()); }

int Plans::widest_round_rows() const {
  int rows = 0;
  const auto take = [&rows](const std::vector<int>& w, const std::vector<flyx_plan*>& handles) {
    for (size_t i = 0; i < w.size() && i < handles.size(); ++i)
      if (handles[i]) rows = std::max(rows, w[i] + 1);
  };
  take(widths, rounds);
  take(given_widths, given);
  take(tree_widths, trees);
  for (size_t d = 0; d < adaptive.size() && d < adaptive_checkpoints.size(); ++d)
    if (adaptive[d] && !adaptive_checkpoints[d].empty()) rows = std::max(rows, adaptive_checkpoints[d].back() + 1);
  return rows;
}

void Plans::clear_handles() {
  rounds.clear();
  widths.clear();
  drafters.clear();
  drafter_trees.clear();
  given.clear();
  given_widths.clear();
  trees.clear();
  tree_widths.clear();
  adaptive.clear();
  adaptive_checkpoints.clear();
  oom = false;
  prefill = nullptr;
  bound = nullptr;
  vision = nullptr;
}

int expected_draft_rows(const interfaces::Model& model, int d, bool speculative, int fixed_width, bool adaptive,
                        bool draft_trees) {
  if (!speculative || fixed_width == 0 || d < 0 || d >= model.drafters()) return 0;
  const std::vector<int> widths = model.draft_widths(d);
  if (widths.empty()) return 0;
  if (fixed_width > 0) {
    const int tree = std::min(fixed_width, FLYX_MAX_ROWS - 1);
    return std::max(0, draft_trees && tree >= 2 ? tree : std::min(fixed_width, widths.back()));
  }
  if (adaptive) {
    const std::vector<int> cps = model.adaptive_checkpoints(d);
    if (cps.size() >= 2 && cps.size() <= FLYX_MAX_STOP_BUCKETS) return std::max(0, cps[(cps.size() - 1) / 2]);
    // Parallel block drafters without adaptive checkpoints (e.g. dense models with DFlash2) generate their full
    // block in one pass, so verify rounds run at the full block width rather than the median width.
    if (!model.drafts_sequentially(d) && model.block_drafts(d) > 0)
      return std::max(0, std::min(model.block_drafts(d), widths.back()));
    return std::max(0, widths[(widths.size() - 1) / 2]);
  }
  if (!model.drafts_sequentially(d) && model.block_drafts(d) > 0)
    return std::max(0, std::min(model.block_drafts(d), widths.back()));
  return std::max(0, widths[(widths.size() - 1) / 2]);
}

int expected_round_rows(const interfaces::Model& model, bool speculative, int fixed_width, bool adaptive,
                        bool draft_trees) {
  if (!speculative || fixed_width == 0 || model.drafters() <= 0) return 1;
  int rows = 1;
  for (int d = 0; d < model.drafters(); ++d)
    rows = std::max(rows, expected_draft_rows(model, d, speculative, fixed_width, adaptive, draft_trees) + 1);
  return rows;
}

}  // namespace flyx::plan
