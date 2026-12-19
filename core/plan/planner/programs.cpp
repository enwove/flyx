// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/planner/programs.h"

#include <algorithm>
namespace flyx::plan {
int Plans::widest() const {
  return widths.empty() ? 0 : *std::max_element(widths.begin(), widths.end());
}
int Plans::widest_round_rows() const {
  int n = 0;
  auto scan = [&](auto& sizes, auto& handles) {
    for (size_t i = 0; i < std::min(sizes.size(), handles.size()); ++i)
      if (handles[i]) n = std::max(n, sizes[i] + 1);
  };
  scan(widths, rounds);
  scan(given_widths, given);
  scan(tree_widths, trees);
  for (size_t i = 0; i < std::min(adaptive.size(), adaptive_checkpoints.size()); ++i)
    if (adaptive[i])
      for (int w : adaptive_checkpoints[i]) n = std::max(n, w + 1);
  return n;
}
void Plans::clear_handles() {
  *this = {};
}
const std::vector<int>& given_widths() {
  static const std::vector<int> v{3, 7, FLYX_MAX_ROWS - 1};
  return v;
}
const std::vector<int>& wide_given_widths() {
  static const std::vector<int> v{31, 47, FLYX_MAX_WIDE_ROWS - 1};
  return v;
}
const std::vector<int>& tree_widths() {
  static const std::vector<int> v{3, 7, FLYX_MAX_ROWS - 1};
  return v;
}
const std::vector<int>& draft_tree_widths() {
  // A drafter's tree consists of its chain followed by 2, 4 or 8 branches.
  static const std::vector<int> widths{9, 11, FLYX_MAX_ROWS - 1};
  return widths;
}
int expected_round_rows(const interfaces::Model& m, bool speculative, int width, bool adaptive) {
  if (!speculative || width == 0) return 1;
  int rows = 1;
  for (int i = 0; i < m.drafters(); ++i) {
    for (int w : m.draft_widths(i)) rows = std::max(rows, 1 + (width < 0 ? w : std::min(width, w)));
    if (adaptive && width < 0)
      for (int w : m.adaptive_checkpoints(i)) rows = std::max(rows, w + 1);
  }
  return rows;
}
}  // namespace flyx::plan
