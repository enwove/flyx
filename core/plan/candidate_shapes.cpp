// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/candidate_shapes.h"

#include <algorithm>
#include <bit>
#include <cstdint>

namespace flyx::plan {

using interfaces::ManifestOrder;

std::vector<HandPlanShape> default_candidate_shapes(int request_rows, int min_rows, int max_sub_rows,
                                                    LayerSliceLimits slices) {
  std::vector<HandPlanShape> out;
  if (request_rows <= 0) return out;
  const int lo = std::max(1, std::min(min_rows, request_rows));
  const int sub_cap = (max_sub_rows > 0 && max_sub_rows < request_rows) ? max_sub_rows : request_rows;
  // Power-of-2 widths from request_rows down to lo (always including request_rows itself).
  std::vector<int> widths;
  widths.push_back(request_rows);
  int p = 1;
  while (p < request_rows && p <= (1 << 29)) p <<= 1;
  if (p > request_rows) p >>= 1;
  while (p >= lo) {
    if (p != request_rows) widths.push_back(p);
    p >>= 1;
  }
  if (widths.back() > lo) widths.push_back(lo);

  const int64_t align = std::max(1, slices.alignment);
  for (int pr : widths) {
    const int pass = pr < request_rows ? pr : 0;
    if (pr <= sub_cap) out.push_back({request_rows, ManifestOrder::pass_by_pass, 0, pass});

    // Keep the narrowest aligned kernel that covers this pass within the slice limit, on a grid of a power of two at
    // most an eighth of it: kernels cut their rows into tiles of a power of two, and a few rows past one would cost
    // every sub-pass a tile.  Rounding it up to the next power of two can force a second pass over all weights.
    // The limit bounds how far a kernel narrows below its pass, never how wide the pass is: where `count` sub-passes
    // would be wider than the kernel cap, the pass is cut at the cap into as many as its rows need.
    if (slices.count == kPassByPass) continue;
    const int64_t cap_width = int64_t(sub_cap) / align * align;
    if (slices.count > 0 && cap_width <= 0) continue;  // no aligned kernel within the cap
    int64_t min_width = 0;
    if (slices.count > 0) {
      const int64_t narrowest = (pr - 1) / slices.count + 1;
      const int64_t grid = align * std::bit_floor(uint64_t(std::max<int64_t>(1, narrowest / (8 * align))));
      min_width = std::min((narrowest + grid - 1) / grid * grid, cap_width);
    }
    if (min_width >= pr) continue;
    for (int width : widths) {
      if (width >= pr || width > sub_cap) continue;
      const int sub = std::max(width, int(min_width));
      out.push_back({request_rows, ManifestOrder::layer_by_layer, sub, pass});
      if (sub == min_width) break;
    }
  }
  return out;
}

}  // namespace flyx::plan
