// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// L1 refinement fetch source (2D offload, Scenario B): how many exact KV
// pairs a row's strata refinement fetches from host memory. The physical
// upper bound (selected pairs past the device boundary, at most rows *
// pairs_per_row * heads) tightens with backend refine_fetches counter means:
// Section 6 pattern (expert touches) for a scalar series. Pure C++ with zero
// backend calls and zero clocks.
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

#include "core/interfaces/layer_work.h"
#include "flyx/kv_storage.h"

namespace flyx::plan {

// Whether a RefineFetch is the physical upper bound (sole bound for capacity/
// buffers/fit) or a measured pricing mean (pricing data only, never a capacity
// bound).
enum class RefineFetchKind { unknown = 0, physical_bound = 1, measured_mean = 2 };

// One measured point for a layer: mean fetched pairs per row and mean H2D
// transfers per round at `rows` across `sample_count` units (backend
// refine_fetches counter). A point enters pricing only once sample_count >= 2.
struct RefineFetchPoint {
  int rows = 0;
  double fetched_per_row = 0.0;
  double transfers = 0.0;
  int sample_count = 1;
  bool operator==(const RefineFetchPoint&) const = default;
};

// Pricing fetch for a pass: the per-row fetch count and per-round transfer
// count to stage, plus how they were established and the sample units behind
// a measured mean (0 for the bound).
struct RefineFetch {
  double fetched_per_row = -1.0;  // < 0: unknown layer, the caller refuses
  double transfers = 1.0;
  RefineFetchKind kind = RefineFetchKind::unknown;
  int sample_units = 0;
  bool operator==(const RefineFetch&) const = default;
};

// Selected pairs per row (total across KV heads) for a pass reading up to
// span_end positions: the shared backend selection (kv_storage::
// refine_selected_per_row). Zero where refinement is disabled. The physical
// fetch bound per row equals this selection upper bound; the fetched subset
// (past the device boundary, minus hot-table hits) is only smaller.
inline double refine_selected_per_row(int64_t span_end,
                                       const interfaces::LayerPlacementInput::RefineSelection& sel) {
  return ::flyx::kv_storage::refine_selected_per_row(span_end, sel.denom, sel.least, sel.recent, sel.most,
                                                     sel.kv_heads);
}

// Fetch source seam: one small interface, exactly one implementation today
// (mean pricing from >=2-unit series clipped by the physical bound). Callers,
// other seams and the lookup path do not change when a second implementation
// replaces this one.
class RefineFetchSource {
 public:
  // Which implementation built the numbers (recorded in PlanTable, printed in
  // logs and the plan trace).
  static const char* implementation_name();

  // Accumulates a measured (rows -> fetched pairs/row, transfers) observation
  // into the running mean for `layer`. Backend refine_fetches fill-as-run
  // feeds this in Step 4.
  void record(int layer, const RefineFetchPoint& point);
  // Pricing fetch for `rows` rows at `bound_per_row` selected pairs/row:
  // when `rows` has an eligible measured point (sample_count >= 2), returns
  // its OWN exact measured mean clipped only by bound_per_row (never
  // overwritten by another width). Between healthy measured widths, applies
  // the two-rule interpolation (cap and ray below), clipped by
  // bound_per_row. Unmeasured rows, rows outside every healthy point, no
  // healthy points, or an unknown layer: returns bound_per_row
  // (kind physical_bound). The bound needs no samples, so it never refuses.
  // Zero heap allocations.
  RefineFetch fetch(int layer, int rows, double bound_per_row) const;
  bool has_layer(int layer) const;

 private:
  struct Series {
    int layer = -1;
    std::vector<RefineFetchPoint> points;  // sorted ascending by rows
    // Precomputed healthy point indices (into `points`) and per-interval
    // rule-(b) ray drops, mirroring ExpertTouchSource::finalize_series.
    std::vector<size_t> f_healthy;
    std::vector<size_t> t_healthy;
    std::vector<std::pair<size_t, size_t>> f_b_dropped;
    std::vector<std::pair<size_t, size_t>> t_b_dropped;
  };
  static void finalize_series(Series& s);
  const Series* find(int layer) const;
  std::vector<Series> series_;
};

}  // namespace flyx::plan
