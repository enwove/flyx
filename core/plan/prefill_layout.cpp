// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/prefill_layout.h"

#include <algorithm>
#include <bit>
#include <utility>

#include "core/plan/manifest_objects.h"
#include "core/plan/plan_contents.h"
#include "core/plan/request_walk.h"

namespace flyx::plan {

using interfaces::ManifestOrder;
using interfaces::ManifestRequest;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;

ManifestRequest PrefillTask::manifest_request(int width, ManifestOrder order, int sub_rows, int pass_rows) const {
  return make_manifest_request(req, width, /*is_decode=*/false, order, sub_rows, pass_rows,
                               std::max<int64_t>(req.work.max_ctx, post_ctx));
}

PrefillBudgets PrefillTask::budgets_or_state(const HandPlanShape& shape) const {
  return budgets_of(shape).value_or(req.state.budgets);
}

ShapeWidths::ShapeWidths(const HandPlanShape& shape, int rows)
    : pass(shape.pass_rows > 0 && shape.pass_rows < rows ? shape.pass_rows : rows),
      sub(shape.order == ManifestOrder::layer_by_layer && shape.sub_rows > 0 && shape.sub_rows < pass ? shape.sub_rows
                                                                                                     : 0),
      kernel(sub > 0 ? sub : pass) {}

namespace {

// The widths this request's passes may take.
struct WidthLimits {
  explicit WidthLimits(const PrefillTask& t) {
    const auto& passes = t.req.work.prefill_passes;
    const int most = t.req.state.max_prefill_rows > 0 ? t.req.state.max_prefill_rows : 16384;
    kernel_cap = passes && passes->explicit_chunk > 0 ? std::min(most, passes->explicit_chunk) : most;
    wide_floor = std::max(t.req.state.min_shape_rows, 1);
    narrow = std::min({t.rows, kernel_cap, int(std::bit_floor(unsigned(std::max(1, wide_floor - 1))))});
    min_shape = std::min({t.rows, kernel_cap, wide_floor});
    stay_cap = std::min(t.rows, kernel_cap);
  }

  int kernel_cap;  // the most rows of a kernel
  int wide_floor;  // the first wide kernel's rows: below it the decode layout already offers the full count
  int narrow;      // the widest power of two below that: what is left where a wide shape is refused
  int min_shape;   // the fewest rows of a shape's pass
  int stay_cap;    // the widest pass on the decode layout
};

// The shapes to choose from: the caller's, else every width the backend's kernels come in.
std::vector<HandPlanShape> shapes_to_try(const PrefillTask& t, const WidthLimits& w) {
  if (!t.automatic()) return t.req.candidate_shapes;
  // Layer-major manifests cut a pass into sub-passes from row 0.  From a position off the alignment the backend moves
  // the cuts onto it, maybe adding a sub-pass, so it admits none from there (backends/cuda/regions/plan.cpp).
  // kSearchSlices bounds how far a pass's kernels narrow, never its rows: a pass wider than that many kernels of the
  // cap is cut at the cap (a long prompt streams its weights once a pass, not once every few sub-passes).
  const auto& passes = t.req.work.prefill_passes;
  const int align = passes ? std::max(1, passes->align) : 1;
  const bool layered = t.req.state.allow_layer_by_layer && (!passes || passes->begin % align == 0);
  return default_candidate_shapes(t.rows, w.min_shape, w.kernel_cap,
                                  LayerSliceLimits{layered ? kSearchSlices : kPassByPass, align});
}

// The widest pass whose workspace and rows fit beside the decode layout, as a kernel width: (free - base) / per row.
// The walk of it counts what this leaves out, the packing and the stage ring.
int width_beside_home(const PrefillTask& t, const ShapeGeometry& g, const WidthLimits& w) {
  const double per_row = g.workspace_per_row + g.rows_per_row;
  if (!t.req.state.budgets.device_bytes || !(per_row > 0)) return w.stay_cap;
  const double free = double(t.req.state.budgets.device_bytes) - double(t.home.held_peak_bytes);
  const double fit = (free - g.workspace_base - g.rows_base) / per_row;
  return fit < w.stay_cap ? std::max(w.narrow, int(std::bit_floor(unsigned(std::max(0.0, fit))))) : w.stay_cap;
}

bool moves_no_weight(const PrefillQuote& q) {
  return q.h2d_bytes == 0 && q.host_read_bytes == 0 && q.exposed_transfer_ms == 0;
}

PrefillAnswer refusal(std::string why) {
  PrefillAnswer a;
  a.plan.error = std::move(why);
  return a;
}

// The search's winner as a plan.  Its price was made inside the solve, over every pass, before it was chosen.
PrefillAnswer solved_answer(const PrefillTask& t, const ShapeInputs& in, ResidencySolverResult solved) {
  PrefillAnswer a;
  const WalkOptions options = state_walk_options(t.req.state, 0);
  a.plan = finalize_prefill_plan(solved.hand_plan.shape, in.manifest, in.request, std::move(solved.walk_plan),
                                 std::move(solved.walk_result), t.req.state.active_classes_mask, t.req.expert_heat,
                                 &options);
  a.plan.hand_plan = std::move(solved.hand_plan);
  a.plan.manual_origin = false;  // the hand plan above is the winner written down, no manual plan
  a.quote = *solved.prefill_quote;
  a.private_ram_bytes = solved.private_host_ram_bytes;
  apply_prefill_quote(&a.plan, a.quote);
  return a;
}

}  // namespace

PrefillAnswer solve_prefill(const PrefillTask& t) {
  if (!t.req.speeds || !t.req.speeds->valid())
    return refusal("UnifiedPlanner::plan: HardwareSpeeds not initialized (run probe_hardware first)");
  const WidthLimits w(t);
  HomePool pool(t);
  StayHome stay(t, pool);
  const auto stay_price = [&](const PrefillAnswer& a) {
    const UnifiedPlan& p = a.plan;
    PrefillQuoteKeys keys = a.quote.keys;
    keys.total_ms += pool.repack_ms(*p.manifest, p.walk_plan, p.walk_result, t.budgets_or_state(p.shape));
    return keys;
  };
  if (t.automatic() && t.rows < w.wide_floor && t.rows <= w.kernel_cap && stay.try_width(t.rows, /*may_trim=*/true)) {
    // At a round's width dense weights can be read in place. The smaller arena can leave the decode
    // weights untouched, but each extra pass pays its own reads and launch.
    if (t.rows > FLYX_MAX_ROWS && stay.answer.quote.decode_copy_back_ms > 0.0) {
      StayHome split(t, pool);
      if (split.try_width(FLYX_MAX_ROWS, /*may_trim=*/true) && split.answer.quote.decode_copy_back_ms == 0.0 &&
          better_keys(stay_price(split.answer), stay_price(stay.answer))) {
        return std::move(split.answer);
      }
    }
    return std::move(stay.answer);
  }
  if (t.borrowed_from) return {};  // another width needs the decode layout solved anew

  std::vector<HandPlanShape> shapes = shapes_to_try(t, w);
  PrefillSearch search(t);
  std::optional<ShapeGeometry> geometry;
  if (t.automatic() && t.rows > 1) {
    const int wide = std::min(t.rows, std::max({w.min_shape, 4096, 2}));
    const auto one_row = search.inputs(1, ManifestOrder::pass_by_pass, 0, 1).manifest;
    const auto wide_rows = search.inputs(wide, ManifestOrder::pass_by_pass, 0, wide).manifest;
    if (!one_row->objects.empty() && !wide_rows->objects.empty())
      geometry = read_shape_geometry(t, *one_row, *wide_rows, wide);
  }

  const int stay_width = geometry ? width_beside_home(t, *geometry, w) : w.stay_cap;
  if (t.automatic() && t.rows >= w.wide_floor) {
    if (t.home.host_read_keys.empty() && t.home.off_gpu_keys.empty()) {
      if (stay.try_width(stay_width, /*may_trim=*/false) && stay_width == t.rows &&
          moves_no_weight(stay.answer.quote)) {
        stay.answer.private_ram_bytes = stay.answer.quote.private_ram_bytes;
        return std::move(stay.answer);
      }
    } else if (t.rows <= 2 * int64_t(w.wide_floor)) {
      // Both layouts are charged the same width: cutting a pass that fits would pay every cold read twice and lean the
      // comparison towards moving to another layout.
      if (!stay.try_width(w.stay_cap, /*may_trim=*/true) && w.narrow != w.stay_cap)
        stay.try_width(w.narrow, /*may_trim=*/true);
    }
  }

  if (geometry) shapes = rank_prefill_shapes(t, *geometry, shapes);
  ResidencySolverResult solved = search.solve(shapes, w.min_shape, w.kernel_cap);
  const auto stay_home = [&] {
    search.stamp_stats(&stay.answer.plan, /*exact=*/false);
    return std::move(stay.answer);
  };
  const bool exact = !t.automatic() && solved.exact && !search.truncated();
  if (!solved.ok) {
    if (t.automatic() && !stay.ok() && !stay.try_width(stay_width, /*may_trim=*/true) && stay_width != w.narrow)
      stay.try_width(w.narrow, /*may_trim=*/true);
    if (t.automatic() && stay.ok()) return stay_home();
    PrefillAnswer none = refusal(solved.error);
    search.stamp_stats(&none.plan, exact);
    return none;
  }

  // Each with its repack of the decode pool, there and back.  A winner whose passes alone cost more than the decode
  // layout with its repack loses whatever its own is, and no eviction makes its passes cheaper: neither is asked for.
  const ShapeInputs& won = search.inputs(solved.hand_plan.shape);
  const bool compared = t.automatic() && stay.ok();
  const PrefillQuoteKeys stay_keys = compared ? stay_price(stay.answer) : PrefillQuoteKeys{};
  const bool lost = compared && stay_keys.total_ms + 1e-6 < solved.prefill_quote->keys.total_ms;  // past the tie band
  if (t.automatic() && !lost) pool.spare_repack(won.manifest, won.request, &solved);
  if (compared) {
    PrefillQuoteKeys keys = solved.prefill_quote->keys;
    if (!lost)
      keys.total_ms += pool.repack_ms(*won.manifest, solved.walk_plan, solved.walk_result,
                                      t.budgets_or_state(solved.hand_plan.shape));
    if (lost || !better_keys(keys, stay_keys)) return stay_home();
  }
  PrefillAnswer a = solved_answer(t, won, std::move(solved));
  search.stamp_stats(&a.plan, exact);
  return a;
}

}  // namespace flyx::plan
