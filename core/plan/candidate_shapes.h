// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The pass shapes a joint search tries for a prompt: pass widths and, inside a pass, kernel widths.
#pragma once

#include <vector>

#include "core/plan/hand_plan.h"

namespace flyx::plan {

// How far a layer_by_layer pass's kernels narrow: kAnySlices (every kernel width of the grid), kPassByPass (none:
// pass-by-pass shapes only), or N > 1: kernels that cut the pass into at most N sub-passes, the aligned boundary width
// (the narrowest that cuts it into N) among them.  N bounds a kernel against its pass, never the pass's rows: where N
// sub-passes would be wider than the kernel cap (max_sub_rows), the pass is cut at the cap into as many as its rows
// need, so a long prompt streams its weights once a pass however narrow its kernels must be.
inline constexpr int kAnySlices = 0;
inline constexpr int kPassByPass = 1;
// The automatic search's (UnifiedPlanner): a pass's kernels cut it into at most 8 sub-passes where the cap allows (a
// narrower kernel trades its GEMMs' width for a smaller workspace; the bound keeps the kernels tried a pass to a few),
// into as many as the cap needs where it does not.
inline constexpr int kSearchSlices = 8;
struct LayerSliceLimits {
  int count = kAnySlices;
  int alignment = 1;
};

// Power-of-two widths plus the request, minimum and aligned slice-count boundary.
// max_sub_rows bounds the kernel width, including pass-by-pass shapes.  The grid has at most
// log2(request_rows / min_rows) + 2 widths, and each pass width at most as many kernel widths below it: O(log^2)
// shapes.
std::vector<HandPlanShape> default_candidate_shapes(int request_rows, int min_rows = 512, int max_sub_rows = 0,
                                                    LayerSliceLimits slices = {});

}  // namespace flyx::plan
