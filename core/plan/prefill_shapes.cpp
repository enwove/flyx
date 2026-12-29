// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Which shapes of a prompt are worth a solve, by estimate: its manifests' costs as lines over the width
// (read_shape_geometry), each shape's memory and time from those (ShapeEstimator, on prefill_equations.h), and an
// order.
#include <algorithm>
#include <cmath>
#include <limits>
#include <utility>

#include "core/plan/hardware_speeds.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/prefill_equations.h"
#include "core/plan/prefill_layout.h"
#include "core/plan/request_walk.h"
#include "core/plan/walk_index.h"

namespace flyx::plan {

using interfaces::ObjectKind;
using interfaces::ResourceManifest;
using interfaces::ResourceObject;
using interfaces::ResourceStep;

namespace {

double workspace_peak(const ResourceManifest& m) {
  uint64_t peak = 0;
  for (const ResourceStep& s : m.steps) peak = std::max(peak, s.workspace_bytes());
  return double(peak);
}

double activation_peak(const ResourceManifest& m) {
  uint64_t peak = 0;
  for (const ResourceStep& s : m.steps) {
    uint64_t sum = 0;
    for (const auto& u : s.uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (o.kind == ObjectKind::row_result || o.kind == ObjectKind::feature_tap) sum += o.bytes;
    }
    peak = std::max(peak, sum);
  }
  return double(peak);
}

// The line through (1, lo) and (rows, hi), neither falling nor starting below 0.
void fit_line(double lo, double hi, int rows, double* base, double* per_row) {
  *per_row = std::max(0.0, (hi - lo) / double(rows - 1));
  *base = std::max(0.0, lo - *per_row * 1.0);
}

void read_objects(const PrefillTask& t, const ResourceManifest& m, ShapeGeometry* g) {
  const RuntimeStateSnapshot& st = t.req.state;
  const uint64_t granule = held_granule_of(st);
  const WalkIndex index(m);
  for (const ResourceObject& o : m.objects) {
    const uint64_t key = object_key_of(o);
    if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::recurrent_state) {
      const uint64_t bytes = index.committed_bytes(size_t(o.id), granule);
      g->kv_bytes += bytes;
      if (t.home.resident_keys.count(key) == 0) g->kv_off_device_bytes += bytes;
    } else if (is_weight_object_kind(o.kind)) {
      g->weight_bytes += o.bytes;
      // Where the tiers are not fixed yet, what spills to pageable memory follows from the shape (ShapeEstimator).
      if (t.session_resident(o) || !st.weight_tiers_fixed()) continue;
      (st.pageable_weight(key) ? g->pageable_bytes : g->pinned_bytes) += o.bytes;
    }
  }
}

void read_steps(const PrefillTask& t, const ResourceManifest& m, ShapeGeometry* g) {
  const RuntimeStateSnapshot& st = t.req.state;
  uint64_t before = 0, read_bytes = 0;  // the weights of the step before; of every step
  double gemm_flops = 0.0, attn_flops = 0.0;
  for (size_t s = 0; s < m.steps.size(); ++s) {
    const ResourceStep& step = m.steps[s];
    uint64_t weights = 0, kv = 0, pageable = 0;
    for (const auto& u : step.uses) {
      if (u.object < 0 || size_t(u.object) >= m.objects.size()) continue;
      const ResourceObject& o = m.objects[size_t(u.object)];
      if (is_weight_object_kind(o.kind)) {
        weights += u.bytes;
        if (st.weight_tiers_fixed() && !t.session_resident(o) && st.pageable_weight(object_key_of(o)))
          pageable += u.bytes;
      } else if (o.kind == ObjectKind::kv_exact || o.kind == ObjectKind::kv_draft) {
        kv += u.bytes;
      }
    }
    g->step_pair_bytes = std::max(g->step_pair_bytes, before + weights);
    g->step_kv_bytes = std::max(g->step_kv_bytes, kv);
    g->step_pageable_bytes = std::max(g->step_pageable_bytes, pageable);
    before = weights;
    read_bytes += weights;

    const int rows = step.rows > 0 ? step.rows : g->wide_rows;
    const int64_t position = step_pricing_position(step, t.post_ctx);
    const StepWorkEstimate w = t.req.estimate_step_work ? t.req.estimate_step_work(m, int(s), rows, position)
                                                        : estimate_manifest_step_work(m, int(s), position);
    gemm_flops += std::max(0.0, w.compute_flops - w.attn_flops);
    attn_flops += std::max(0.0, w.attn_flops);
    g->read_weight_bytes += std::max(0.0, w.weight_read_bytes);
    g->read_kv_bytes += std::max(0.0, w.kv_read_bytes);
    g->read_act_bytes_per_row += std::max(0.0, w.act_bytes) / double(g->wide_rows);
    g->launch_ms += std::max(0.0, t.req.speeds->gpu_launch_overhead_ms) * double(std::max(w.launch_count, 1));
  }
  g->visits = g->weight_bytes > 0 ? std::max(1.0, double(read_bytes) / double(g->weight_bytes)) : 1.0;
  g->gemm_flops_per_row = gemm_flops / double(g->wide_rows);
  g->attn_flops_per_row = attn_flops / double(g->wide_rows);
}

// One shape by estimate.
struct ShapeEstimate {
  HandPlanShape shape;
  bool device_fits = true, pinned_fits = true, ram_fits = true;
  double exec_ms = 0.0, total_ms = 0.0;  // its passes; and with the moves in and back home
  bool fits() const { return device_fits && pinned_fits && ram_fits; }
};

class ShapeEstimator {
 public:
  ShapeEstimator(const PrefillTask& t, const ShapeGeometry& g) : t_(t), g_(g), speeds_(*t.req.speeds) {
    const std::optional<VmmCostModel>& vmm = t.req.state.vmm_cost;
    if ((!speeds_.vmm || !speeds_.vmm->valid()) && vmm && vmm->valid()) speeds_.vmm = vmm;
  }

  ShapeEstimate estimate(const HandPlanShape& shape, const PrefillBudgets& budgets) const {
    const ShapeWidths w(shape, t_.rows);
    const Memory m = memory(w, budgets);
    ShapeEstimate e{shape};
    e.device_fits = budgets.device_bytes == 0 || m.arena <= m.device;
    host_fits(m, budgets, &e);
    e.exec_ms = passes_ms(w, m);
    e.total_ms = move_in_ms(m, budgets) + e.exec_ms + return_home_ms(m);
    return e;
  }

 private:
  // Where a shape's bytes are.
  struct Memory {
    double device = 0.0;      // the budget
    double arena = 0.0;       // what the passes need of it: two steps' weights, the workspace, the rows, the K/V
    double kept = 0.0;        // what that leaves for weights that stay
    double streamed_share = 0.0;
    double streamed = 0.0;    // the weights that do not
    double pageable = 0.0;    // of them, in pageable memory
    double stage_ring = 0.0;  // the pinned ring those pass through
  };

  Memory memory(const ShapeWidths& w, const PrefillBudgets& budgets) const {
    Memory m;
    const double weights = double(g_.weight_bytes);
    m.device = double(budgets.device_bytes);
    const double workspace = g_.workspace_base + g_.workspace_per_row * double(w.kernel);
    const double rows = g_.rows_base + g_.rows_per_row * double(w.pass);
    m.arena = double(budgets.carried_prefill_bytes) + double(g_.step_pair_bytes) + workspace + rows +
              double(std::max(g_.step_kv_bytes, g_.kv_bytes - g_.kv_off_device_bytes));
    m.kept = budgets.device_bytes == 0 ? weights : std::max(0.0, m.device - m.arena);
    const double kept_share = g_.weight_bytes > 0 ? std::clamp(m.kept / weights, 0.0, 1.0) : 1.0;
    m.streamed_share = 1.0 - kept_share;
    m.streamed = weights * m.streamed_share;
    spill(budgets, &m);
    return m;
  }

  // Fixed tiers: the pageable weights it streams.  Else what the host copies need past the pinned budget (with single
  // copies only the streamed weights have one), and what the ring itself takes of that budget.
  void spill(const PrefillBudgets& budgets, Memory* m) const {
    const double pair = double(g_.step_pair_bytes);
    if (t_.req.state.weight_tiers_fixed()) {
      m->pageable = std::min(m->streamed, double(g_.pageable_bytes));
      m->stage_ring = m->pageable > 0.0
                          ? std::min(m->pageable, double(std::max(g_.step_pageable_bytes, g_.step_pair_bytes)))
                          : 0.0;
      return;
    }
    const double host_copies = t_.req.state.single_copy_experts ? m->streamed : double(g_.weight_bytes);
    const PinnedCap pinned = budgets.pinned_cap();
    const double past =
        pinned.capped() && host_copies > double(pinned.bytes()) ? host_copies - double(pinned.bytes()) : 0.0;
    m->pageable = past > 0.0 ? std::min(m->streamed, past + std::min(m->streamed, pair)) : 0.0;
    m->stage_ring = m->pageable > 0.0 ? std::min(m->pageable, pair) : 0.0;
  }

  // Whether what the host must hold at least fits, where the tiers are fixed: the pinned weights that find no place on
  // the device (single copies release their backing) and, where pageable ones must stream, a layer of the stage ring.
  void host_fits(const Memory& m, const PrefillBudgets& budgets, ShapeEstimate* e) const {
    if (!t_.req.state.weight_tiers_fixed()) return;
    const bool streams_pageable = g_.pageable_bytes > 0 && m.kept < double(g_.pageable_bytes);
    const double ring = streams_pageable ? double(g_.step_pageable_bytes) : 0.0;
    const double pinned = std::max(0.0, double(g_.pinned_bytes) - m.kept) + ring;
    const double ram = pinned + double(g_.pageable_bytes);
    e->pinned_fits = !(budgets.pinned_cap().capped() && pinned > double(budgets.pinned_cap().bytes()));
    e->ram_fits = !(budgets.ram_bytes > 0 && ram > double(budgets.ram_bytes));
  }

  double passes_ms(const ShapeWidths& w, const Memory& m) const {
    const HardwareSpeeds& sp = *t_.req.speeds;
    const double h2d_rate = std::max(sp.pcie_h2d_bytes_per_ms, 1.0);
    const double hbm_rate = std::max(sp.gpu_hbm_bytes_per_ms, 1.0);
    const double flops_rate = std::max(sp.effective_flops_per_ms(w.kernel), 1.0);
    const double attn_rate = sp.gpu_attn_flops_per_ms > 0.0 ? sp.gpu_attn_flops_per_ms : flops_rate;
    const double io_ms = prefill::transfer_ms(m.streamed * g_.visits, h2d_rate, m.pageable * g_.visits,
                                              sp.stage_bytes_per_ms);
    const double begin = double(std::max<int64_t>(t_.req.work.pos_begin, 0));
    // The K/V a pass reads grows with its middle position; the wide manifest gives it at its own.
    const double read_at = begin + 0.5 * double(g_.wide_rows);
    double ms = 0.0;
    const int passes = (t_.rows + w.pass - 1) / w.pass;
    for (int p = 0; p < passes; ++p) {
      const int rows = std::min(w.pass, t_.rows - p * w.pass);
      const int subs = w.layer_major() ? (rows + w.sub - 1) / w.sub : 1;
      const double middle = begin + double(p * w.pass) + 0.5 * double(rows);
      const double kv_scale = read_at > 1.0 ? middle / read_at : 1.0;
      const double read_bytes = g_.read_weight_bytes * double(subs) + g_.read_kv_bytes * kv_scale +
                                g_.read_act_bytes_per_row * double(rows);
      const double compute = prefill::compute_ms(g_.gemm_flops_per_row * rows, flops_rate, g_.attn_flops_per_row * rows,
                                                 attn_rate, read_bytes, hbm_rate, g_.launch_ms * subs);
      ms += prefill::execution_ms(compute, io_ms, m.streamed_share);
    }
    return ms;
  }

  static uint64_t rounded(double bytes) { return uint64_t(std::llround(bytes)); }

  // The residents the arena displaces, copied back after the last pass.  The phases share one mapped pool, so only its
  // growth back to the decode layout maps granules.
  double return_home_ms(const Memory& m) const {
    const uint64_t back = rounded(prefill::displaced_bytes(double(t_.home.held_peak_bytes), m.arena, m.device));
    TransitionBytes tr{};
    tr.h2d_pageable_bytes = std::min(back, rounded(m.pageable));
    tr.h2d_pinned_bytes = back - tr.h2d_pageable_bytes;
    const uint64_t held = rounded(std::max(0.0, m.arena + std::min(double(g_.weight_bytes), m.kept)));
    const uint64_t grows = t_.home.held_peak_bytes > held ? t_.home.held_peak_bytes - held : 0;
    const uint64_t granule =
        speeds_.vmm && speeds_.vmm->granule_bytes > 0 ? speeds_.vmm->granule_bytes : (2ull << 20);
    tr.vmm_granules = grows > 0 ? (grows + granule - 1) / granule : 0;
    return speeds_.price_transition_ms(tr);
  }

  // The bound residents the arena displaces save their single copies to the host, the pageable share through the CPU;
  // and the stage ring is allocated, even where nothing leaves, unless the one held from earlier passes is kept.
  double move_in_ms(const Memory& m, const PrefillBudgets& budgets) const {
    MoveInCost cost{};
    const uint64_t held_ring = t_.req.state.stage_ring_floor_bytes;
    const uint64_t ring = kept_stage_ring_bytes(rounded(m.stage_ring), held_ring);
    cost.stage_ring_alloc_bytes = ring == held_ring ? 0 : ring;
    const uint64_t bound = t_.moves.bound_retirable_bytes();
    if (budgets.device_bytes > 0 && bound > 0) {
      const uint64_t leaves = rounded(prefill::displaced_bytes(double(bound), m.arena, m.device));
      if (leaves > 0) {
        const double single = std::clamp(double(t_.moves.bound_single_copy_bytes()) / double(bound), 0.0, 1.0);
        const uint64_t saved = rounded(double(leaves) * single);
        cost.d2h_pageable_bytes = std::min(saved, rounded(m.pageable));
        cost.d2h_bytes = saved - cost.d2h_pageable_bytes;
      }
    }
    return price_move_in_ms(cost, speeds_);
  }

  const PrefillTask& t_;
  const ShapeGeometry& g_;
  HardwareSpeeds speeds_;  // the request's, with the state's mapping prices where they have none
};

}  // namespace

ShapeGeometry read_shape_geometry(const PrefillTask& t, const ResourceManifest& one_row, const ResourceManifest& wide,
                                  int wide_rows) {
  ShapeGeometry g;
  g.wide_rows = wide_rows;
  fit_line(workspace_peak(one_row), workspace_peak(wide), wide_rows, &g.workspace_base, &g.workspace_per_row);
  fit_line(activation_peak(one_row), activation_peak(wide), wide_rows, &g.rows_base, &g.rows_per_row);
  read_objects(t, wide, &g);
  read_steps(t, wide, &g);
  return g;
}

std::vector<HandPlanShape> rank_prefill_shapes(const PrefillTask& t, const ShapeGeometry& g,
                                               const std::vector<HandPlanShape>& shapes) {
  const ShapeEstimator estimator(t, g);
  std::vector<ShapeEstimate> ranked;
  ranked.reserve(shapes.size());
  for (const HandPlanShape& shape : shapes)
    if (const std::optional<PrefillBudgets> budgets = t.budgets_of(shape))
      ranked.push_back(estimator.estimate(shape, *budgets));
  // By the larger of its two times over the best shape's: the width where compute and moves balance, without a token
  // threshold or a fitted weight.
  double best_exec = std::numeric_limits<double>::infinity(), best_total = best_exec;
  for (const ShapeEstimate& e : ranked) {
    if (!e.fits()) continue;
    best_exec = std::min(best_exec, e.exec_ms);
    best_total = std::min(best_total, e.total_ms);
  }
  const auto penalty = [&](const ShapeEstimate& e) {
    return std::max(best_exec > 0 ? e.exec_ms / best_exec : 0.0, best_total > 0 ? e.total_ms / best_total : 0.0);
  };
  std::stable_sort(ranked.begin(), ranked.end(), [&](const ShapeEstimate& a, const ShapeEstimate& b) {
    if (a.fits() != b.fits()) return a.fits();
    if (a.pinned_fits != b.pinned_fits) return a.pinned_fits;
    if (a.device_fits != b.device_fits) return a.device_fits;
    if (penalty(a) != penalty(b)) return penalty(a) < penalty(b);
    if (a.exec_ms != b.exec_ms) return a.exec_ms < b.exec_ms;
    return a.total_ms < b.total_ms;
  });
  std::vector<HandPlanShape> order;
  order.reserve(ranked.size());
  for (const ShapeEstimate& e : ranked) order.push_back(e.shape);
  return order;
}

}  // namespace flyx::plan
