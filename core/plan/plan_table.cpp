// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan table (2D offload): K-survivor cell closure + bisection (single) and
// tableless zero-alloc exact pricing (fused_decode). See plan_table.h.
#include "core/plan/plan_table.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <utility>

#include "core/plan/layer_inputs.h"
#include "core/plan/price.h"
#include "core/plan/stage_schedule.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

const char* no_plan_reason_name(NoPlanReason reason) noexcept {
  switch (reason) {
    case NoPlanReason::none:
      return "none";
    case NoPlanReason::no_table:
      return "no_table";
    case NoPlanReason::wrong_batch_kind:
      return "wrong_batch_kind";
    case NoPlanReason::rows_out_of_range:
      return "rows_out_of_range";
    case NoPlanReason::context_out_of_range:
      return "context_out_of_range";
    case NoPlanReason::launch_too_wide:
      return "launch_too_wide";
  }
  return "unknown";
}

const char* PlanTable::implementation_name() { return "cells_plus_bisection"; }

PlanTable::PlanTable(const PlanTable& o)
    : valid(o.valid),
      domain(o.domain),
      baked(o.baked),
      seams(o.seams),
      reason(o.reason),
      k_survivors(o.k_survivors),
      shortest_unit_ms(o.shortest_unit_ms),
      budget_ms(o.budget_ms),
      max_cell_survivors(o.max_cell_survivors),
      leaf_count(o.leaf_count),
      scratch_max_passes(o.scratch_max_passes),
      scratch_max_work_passes(o.scratch_max_work_passes),
      scratch_n_layers(o.scratch_n_layers),
      scratch_max_experts(o.scratch_max_experts),
      scratch_max_stages_per_layer(o.scratch_max_stages_per_layer),
      scratch_max_slots(o.scratch_max_slots),
      scratch_max_cpu_stages(o.scratch_max_cpu_stages),
      required_ram_interval_cap(o.required_ram_interval_cap),
      row_edges(o.row_edges),
      ctx_edges(o.ctx_edges),
      series(o.series),
      value_bases(o.value_bases),
      candidates(o.candidates),
      has_quoted_candidates(o.has_quoted_candidates),
      plan_layer_inputs(o.plan_layer_inputs),
      plan_placement_ids(o.plan_placement_ids),
      plan_moves(o.plan_moves),
      fused_stay_by_rows(o.fused_stay_by_rows),
      fused_move_by_rows(o.fused_move_by_rows),
      nodes(o.nodes),
      lookup_pricer(o.lookup_pricer),
      lookup_moves(o.lookup_moves),
      lookup_chooser(o.lookup_chooser) {
  if (lookup_pricer.has_value()) {
    lookup_pricer->rebind_baked(baked);
    if (lookup_moves.has_value()) lookup_moves->rebind(lookup_pricer->time_source());
  }
}

PlanTable& PlanTable::operator=(const PlanTable& o) {
  if (this == &o) return *this;
  valid = o.valid;
  domain = o.domain;
  baked = o.baked;
  seams = o.seams;
  reason = o.reason;
  k_survivors = o.k_survivors;
  shortest_unit_ms = o.shortest_unit_ms;
  budget_ms = o.budget_ms;
  max_cell_survivors = o.max_cell_survivors;
  leaf_count = o.leaf_count;
  scratch_max_passes = o.scratch_max_passes;
  scratch_max_work_passes = o.scratch_max_work_passes;
  scratch_n_layers = o.scratch_n_layers;
  scratch_max_experts = o.scratch_max_experts;
  scratch_max_stages_per_layer = o.scratch_max_stages_per_layer;
  scratch_max_slots = o.scratch_max_slots;
  scratch_max_cpu_stages = o.scratch_max_cpu_stages;
  required_ram_interval_cap = o.required_ram_interval_cap;
  row_edges = o.row_edges;
  ctx_edges = o.ctx_edges;
  series = o.series;
  value_bases = o.value_bases;
  candidates = o.candidates;
  has_quoted_candidates = o.has_quoted_candidates;
  plan_layer_inputs = o.plan_layer_inputs;
  plan_placement_ids = o.plan_placement_ids;
  plan_moves = o.plan_moves;
  fused_stay_by_rows = o.fused_stay_by_rows;
  fused_move_by_rows = o.fused_move_by_rows;
  nodes = o.nodes;
  lookup_pricer = o.lookup_pricer;
  lookup_moves = o.lookup_moves;
  lookup_chooser = o.lookup_chooser;
  if (lookup_pricer.has_value()) {
    lookup_pricer->rebind_baked(baked);
    if (lookup_moves.has_value()) lookup_moves->rebind(lookup_pricer->time_source());
  }
  return *this;
}

PlanTable::PlanTable(PlanTable&& o) noexcept
    : valid(o.valid),
      domain(o.domain),
      baked(std::move(o.baked)),
      seams(o.seams),
      reason(std::move(o.reason)),
      k_survivors(o.k_survivors),
      shortest_unit_ms(o.shortest_unit_ms),
      budget_ms(o.budget_ms),
      max_cell_survivors(o.max_cell_survivors),
      leaf_count(o.leaf_count),
      scratch_max_passes(o.scratch_max_passes),
      scratch_max_work_passes(o.scratch_max_work_passes),
      scratch_n_layers(o.scratch_n_layers),
      scratch_max_experts(o.scratch_max_experts),
      scratch_max_stages_per_layer(o.scratch_max_stages_per_layer),
      scratch_max_slots(o.scratch_max_slots),
      scratch_max_cpu_stages(o.scratch_max_cpu_stages),
      required_ram_interval_cap(o.required_ram_interval_cap),
      row_edges(std::move(o.row_edges)),
      ctx_edges(std::move(o.ctx_edges)),
      series(std::move(o.series)),
      value_bases(std::move(o.value_bases)),
      candidates(std::move(o.candidates)),
      has_quoted_candidates(o.has_quoted_candidates),
      plan_layer_inputs(std::move(o.plan_layer_inputs)),
      plan_placement_ids(std::move(o.plan_placement_ids)),
      plan_moves(std::move(o.plan_moves)),
      fused_stay_by_rows(std::move(o.fused_stay_by_rows)),
      fused_move_by_rows(std::move(o.fused_move_by_rows)),
      nodes(std::move(o.nodes)),
      lookup_pricer(std::move(o.lookup_pricer)),
      lookup_moves(std::move(o.lookup_moves)),
      lookup_chooser(o.lookup_chooser) {
  if (lookup_pricer.has_value()) {
    lookup_pricer->rebind_baked(baked);
    if (lookup_moves.has_value()) lookup_moves->rebind(lookup_pricer->time_source());
  }
}

PlanTable& PlanTable::operator=(PlanTable&& o) noexcept {
  if (this == &o) return *this;
  valid = o.valid;
  domain = o.domain;
  baked = std::move(o.baked);
  seams = o.seams;
  reason = std::move(o.reason);
  k_survivors = o.k_survivors;
  shortest_unit_ms = o.shortest_unit_ms;
  budget_ms = o.budget_ms;
  max_cell_survivors = o.max_cell_survivors;
  leaf_count = o.leaf_count;
  scratch_max_passes = o.scratch_max_passes;
  scratch_max_work_passes = o.scratch_max_work_passes;
  scratch_n_layers = o.scratch_n_layers;
  scratch_max_experts = o.scratch_max_experts;
  scratch_max_stages_per_layer = o.scratch_max_stages_per_layer;
  scratch_max_slots = o.scratch_max_slots;
  scratch_max_cpu_stages = o.scratch_max_cpu_stages;
  required_ram_interval_cap = o.required_ram_interval_cap;
  row_edges = std::move(o.row_edges);
  ctx_edges = std::move(o.ctx_edges);
  series = std::move(o.series);
  value_bases = std::move(o.value_bases);
  candidates = std::move(o.candidates);
  has_quoted_candidates = o.has_quoted_candidates;
  plan_layer_inputs = std::move(o.plan_layer_inputs);
  plan_placement_ids = std::move(o.plan_placement_ids);
  plan_moves = std::move(o.plan_moves);
  fused_stay_by_rows = std::move(o.fused_stay_by_rows);
  fused_move_by_rows = std::move(o.fused_move_by_rows);
  nodes = std::move(o.nodes);
  lookup_pricer = std::move(o.lookup_pricer);
  lookup_moves = std::move(o.lookup_moves);
  lookup_chooser = o.lookup_chooser;
  if (lookup_pricer.has_value()) {
    lookup_pricer->rebind_baked(baked);
    if (lookup_moves.has_value()) lookup_moves->rebind(lookup_pricer->time_source());
  }
  return *this;
}

namespace {

struct CornerEval {
  std::vector<PricedCandidate> priced;  // parallel to plans
  std::vector<double> move_out;
  std::vector<double> pass_ms;
  std::vector<double> move_back;
  std::vector<std::string> missing;
  std::vector<bool> provenance_ok;
  std::vector<size_t> max_ram_intervals;
  std::vector<size_t> max_ram_stages_per_pass;
  std::vector<size_t> one_time_upload_ram_stages;
  std::vector<bool> ram_needs_retry_bound;
  std::vector<bool> ram_shared;
};

int r0_experts_from_baked(const BakedState& baked) {
  for (size_t l = 0; l < baked.residency.size(); ++l) {
    const int st_exp = l < baked.layer_static.size() ? baked.layer_static[l].experts : 0;
    if (st_exp > 0) return std::max(0, baked.residency[l].resident_experts);
  }
  return 0;
}

int eff_plan_width(const OffloadPlan& plan, const PassRules& rules) {
  int w = plan.rows_per_pass;
  if (rules.max_rows > 0) w = std::min(w, rules.max_rows);
  return w;
}

// Pass-wise monotonicity proof for `split_passes` across [rlo..rhi] x [clo..chi]
// (Section 5): when r or c grows inside the cell, every pass keeps or grows its
// rows and context, and passes are only appended (never removed or shrunk).
bool is_passwise_monotone_cell(int rlo, int rhi, int64_t clo, int64_t chi, const OffloadPlan& plan,
                               const PassRules& rules, const PassList& pass_lo, const PassList& pass_hi) {
  if (rlo == rhi && clo == chi) return true;
  const int w = eff_plan_width(plan, rules);
  if (w <= 0) return false;

  // Alignment > 1: increasing context_pos inside an align block shrinks pass 0's
  // width (end - pos), which breaks pass-wise monotonicity across context_pos.
  if (rules.align > 1 && clo < chi) return false;

  // Long-pass region (fresh_last >= 0): check activation boundary and every
  // non-pass-wise-monotone jump (e.g. w=32: 33=[32,1] -> 34=[17,17], 64=[32,32] -> 65=[31,17,17]).
  if (rules.fresh_last >= 0) {
    const int64_t thresh = int64_t(rules.fresh_last) + FLYX_MAX_ROWS;
    const bool lo_active = (clo + int64_t(rlo) > thresh) && (clo >= int64_t(rules.fresh_cut));
    const bool hi_active = (chi + int64_t(rhi) > thresh) && (chi >= int64_t(rules.fresh_cut));
    if (lo_active != hi_active) return false;
    if (clo < int64_t(rules.fresh_cut) && chi >= int64_t(rules.fresh_cut)) return false;
    if (hi_active && rlo < rhi && w >= FLYX_MAX_ROWS + 1) {
      for (int64_t k = 2; k <= 4096; ++k) {
        const int64_t enter_k = (k - 1) * int64_t(w) + 1;
        const int64_t jump = std::max(enter_k, k * int64_t(FLYX_MAX_ROWS + 1));
        if (enter_k > int64_t(rhi)) break;
        if (jump > int64_t(rlo) && jump <= int64_t(rhi)) return false;
      }
    }
  }

  // Class-K base_chunk short-tail preservation: check if any merge jump occurs
  // inside (rlo, rhi] (where two passes collapse into one).
  if (rules.base_chunk > 0 && w > rules.base_chunk && rlo < rhi) {
    const int base = rules.base_chunk;
    for (int base_sum = base; base_sum < w; base_sum += base) {
      const int k_min = std::max(0, (rlo - base_sum - FLYX_MAX_ROWS - 1) / w);
      const int k_max = (rhi - base_sum - FLYX_MAX_ROWS) / w + 1;
      for (int k = k_min; k <= k_max; ++k) {
        const int edge = k * w + base_sum + FLYX_MAX_ROWS + 1;
        if (edge > rlo && edge <= rhi) return false;
      }
    }
  }

  // Direct pass-wise monotonicity check between corners: every pass in plo
  // keeps or grows both rows and context_pos in phi, and passes are only appended.
  auto check_mono = [](const PassList& plo, const PassList& phi) -> bool {
    if (plo.passes.empty() || phi.passes.size() < plo.passes.size()) return false;
    for (size_t i = 0; i < plo.passes.size(); ++i) {
      if (phi.passes[i].rows < plo.passes[i].rows) return false;
      if (phi.passes[i].context_pos < plo.passes[i].context_pos) return false;
    }
    return true;
  };
  if (rlo < rhi) {
    if (!check_mono(split_passes(int(clo), rlo, plan.rows_per_pass, rules),
                    split_passes(int(clo), rhi, plan.rows_per_pass, rules))) {
      return false;
    }
    if (chi != clo && !check_mono(split_passes(int(chi), rlo, plan.rows_per_pass, rules),
                                  split_passes(int(chi), rhi, plan.rows_per_pass, rules))) {
      return false;
    }
  }
  if (!check_mono(pass_lo, pass_hi)) return false;
  return true;
}

// Proves that every stage of every pass for EVERY (c, r) in [rlo..rhi] x [clo..chi]
// has a constant KernelScope set and continuous monotone measurement coverage in
// TimeSource. Streams 1 pass at a time in O(n_layers) RAM (never materializes
// all passes at once). Returns false when any scope change or interior gap exists.
bool has_cell_coverage_proof(int rlo, int rhi, int64_t clo, int64_t chi, const OffloadPlan& plan,
                             const QuotedCandidate* quote, const PassList& pass_lo, const PassList& pass_hi,
                             const PassPricer& pricer, size_t* max_stages_seen,
                             std::vector<interfaces::LayerWork>& work_lo_buf,
                             std::vector<interfaces::LayerWork>& work_hi_buf,
                             std::vector<interfaces::WorkStage>& stage_pool) {
  if (rlo == rhi && clo == chi) return true;
  if (pass_lo.passes.empty() || pass_hi.passes.empty()) return false;

  auto same_stage_scope = [](const interfaces::WorkStage& a, const interfaces::WorkStage& b) -> bool {
    return a.device == b.device && a.kernel == b.kernel && a.precision == b.precision &&
           a.pinned_host == b.pinned_host && a.dims == b.dims;
  };
  auto scope_subset = [&](const std::vector<interfaces::WorkStage>& sub,
                          const std::vector<interfaces::WorkStage>& sup) -> bool {
    for (const auto& a : sub) {
      bool found = false;
      for (const auto& b : sup) {
        if (same_stage_scope(a, b)) {
          found = true;
          break;
        }
      }
      if (!found) return false;
    }
    return true;
  };

  const TimeSource& ts = pricer.time_source();
  const int cpu_threads = pricer.baked().cpu_threads;
  using Device = interfaces::WorkStage::Device;

  auto check_layers_coverage = [&](const std::vector<interfaces::LayerWork>& layers, int pass_c_lo, int pass_c_hi,
                                   int pass_r_lo, int pass_r_hi) -> bool {
    for (size_t l = 0; l < layers.size(); ++l) {
      if (max_stages_seen) *max_stages_seen = std::max(*max_stages_seen, layers[l].stages.size());
      for (const auto& st : layers[l].stages) {
        const double w = stage_work(st);
        if (st.device == Device::gpu || st.device == Device::cpu) {
          if (!(w > 0)) continue;
          const KernelScope ks{st.kernel, st.dims, st.device, st.precision, cpu_threads};
          if (!ts.has_continuous_stage_coverage(ks, pass_c_lo, pass_c_hi, pass_r_lo, pass_r_hi)) {
            return false;
          }
        } else if (st.bytes > 0) {
          const HostMemoryClass mc = st.pinned_host ? HostMemoryClass::pinned : HostMemoryClass::pageable;
          if (!ts.has_transfer_coverage(st.device, mc)) return false;
        }
      }
    }
    return true;
  };

  const size_t n_passes = pass_hi.passes.size();
  const size_t shared_passes = std::min(pass_lo.passes.size(), n_passes);

  auto check_pass_index = [&](size_t pi, int pass_c_lo, int pass_c_hi, int pass_r_lo, int pass_r_hi) -> bool {
    if (!pricer.build_single_pass_work(plan, pass_hi.passes[pi], quote, work_hi_buf, &stage_pool)) return false;
    if (pi < shared_passes) {
      if (!pricer.build_single_pass_work(plan, pass_lo.passes[pi], quote, work_lo_buf, &stage_pool)) return false;
      if (work_lo_buf.size() != work_hi_buf.size()) return false;
      for (size_t l = 0; l < work_hi_buf.size(); ++l) {
        if (max_stages_seen) {
          *max_stages_seen =
              std::max(*max_stages_seen, std::max(work_lo_buf[l].stages.size(), work_hi_buf[l].stages.size()));
        }
        if (!scope_subset(work_lo_buf[l].stages, work_hi_buf[l].stages) ||
            !scope_subset(work_hi_buf[l].stages, work_lo_buf[l].stages)) {
          return false;
        }
      }
    }
    return check_layers_coverage(work_hi_buf, pass_c_lo, pass_c_hi, pass_r_lo, pass_r_hi);
  };

  if (n_passes <= 64) {
    for (size_t pi = 0; pi < n_passes; ++pi) {
      const PassShape& ps_hi = pass_hi.passes[pi];
      int pass_c_lo = ps_hi.context_pos;
      int pass_c_hi = ps_hi.context_pos;
      int pass_r_lo = 1;
      int pass_r_hi = ps_hi.rows;
      if (pi < pass_lo.passes.size()) {
        pass_c_lo = std::min(pass_lo.passes[pi].context_pos, ps_hi.context_pos);
        pass_c_hi = std::max(pass_lo.passes[pi].context_pos, ps_hi.context_pos);
        pass_r_lo = std::min(pass_lo.passes[pi].rows, ps_hi.rows);
        pass_r_hi = std::max(pass_lo.passes[pi].rows, ps_hi.rows);
      } else {
        const int64_t offset = int64_t(ps_hi.context_pos) - chi;
        pass_c_lo = int(std::max<int64_t>(0, clo + offset));
        pass_c_hi = int(std::max<int64_t>(0, chi + offset));
        pass_r_lo = 1;
        pass_r_hi = ps_hi.rows;
      }
      if (!check_pass_index(pi, pass_c_lo, pass_c_hi, pass_r_lo, pass_r_hi)) return false;
    }
    return true;
  }

  // Many-pass streaming proof (e.g. narrow width=1 across 32K rows): compute
  // the exact union (context, rows) span across all passes, check boundary and
  // distinct-width passes in O(n_layers) RAM, and prove continuous monotone
  // coverage over the full union span.
  int min_c = pass_hi.passes.front().context_pos;
  int max_c = pass_hi.passes.front().context_pos;
  int min_r = 1;
  int max_r = pass_hi.passes.front().rows;
  for (size_t pi = 0; pi < n_passes; ++pi) {
    const PassShape& ps_hi = pass_hi.passes[pi];
    if (pi < pass_lo.passes.size()) {
      min_c = std::min(min_c, std::min(pass_lo.passes[pi].context_pos, ps_hi.context_pos));
      max_c = std::max(max_c, std::max(pass_lo.passes[pi].context_pos, ps_hi.context_pos));
      min_r = std::min(min_r, std::min(pass_lo.passes[pi].rows, ps_hi.rows));
      max_r = std::max(max_r, std::max(pass_lo.passes[pi].rows, ps_hi.rows));
    } else {
      const int64_t offset = int64_t(ps_hi.context_pos) - chi;
      min_c = std::min(min_c, int(std::max<int64_t>(0, clo + offset)));
      max_c = std::max(max_c, int(std::max<int64_t>(0, chi + offset)));
      max_r = std::max(max_r, ps_hi.rows);
    }
  }
  const int first_rows = pass_hi.passes.front().rows;
  std::vector<size_t> probe_indices = {0, shared_passes - 1, n_passes - 1};
  for (size_t pi = 1; pi + 1 < n_passes; ++pi) {
    if (pass_hi.passes[pi].rows != first_rows) {
      probe_indices.push_back(pi);
      break;
    }
  }
  std::sort(probe_indices.begin(), probe_indices.end());
  probe_indices.erase(std::unique(probe_indices.begin(), probe_indices.end()), probe_indices.end());
  for (size_t pi : probe_indices) {
    if (!check_pass_index(pi, min_c, max_c, min_r, max_r)) return false;
  }
  // Verify first and last pass of hi share the exact same stage scope set.
  if (!pricer.build_single_pass_work(plan, pass_hi.passes.front(), quote, work_lo_buf, &stage_pool)) return false;
  if (!pricer.build_single_pass_work(plan, pass_hi.passes.back(), quote, work_hi_buf, &stage_pool)) return false;
  if (work_lo_buf.size() != work_hi_buf.size()) return false;
  for (size_t l = 0; l < work_hi_buf.size(); ++l) {
    if (!scope_subset(work_lo_buf[l].stages, work_hi_buf[l].stages) ||
        !scope_subset(work_hi_buf[l].stages, work_lo_buf[l].stages)) {
      return false;
    }
  }
  return true;
}

std::optional<PlanTable> build_with_source(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
                                           const std::vector<QuotedCandidate>* quoted_in,
                                           const char* candidate_source_name, const PassPricer& pricer,
                                           const MoveCost& moves,
                                           int (*chooser)(std::span<const PricedCandidate>), std::string* missing,
                                           const std::string& reason, const char* chooser_name,
                                           std::span<const LayerResidency> start_residency,
                                           std::span<const LayerResidency> end_residency) {
  auto refuse = [&](const std::string& why) -> std::optional<PlanTable> {
    if (missing) {
      if (!missing->empty()) *missing += "; ";
      *missing += why;
    }
    return std::nullopt;
  };
  if (domain.rows_max < 1) return refuse("plan domain needs rows_max >= 1");
  if (domain.ctx_max < 1) return refuse("plan domain needs ctx_max >= 1");
  if (domain.kind != pricer.batch_kind()) return refuse("batch kind mismatch between PlanDomain and PassPricer");
  if (plans.empty()) return refuse("plan table needs at least one candidate plan");
  if (!chooser) return refuse("plan table needs a chooser");

  const int r_dom_max =
      domain.kind == BatchKind::fused_decode ? std::min(domain.rows_max, FLYX_MAX_ROWS) : domain.rows_max;
  if (r_dom_max < 1) return refuse("plan domain has empty row range");

  PlanTable table;
  table.valid = false;
  table.domain = domain;
  table.domain.rows_max = domain.rows_max;
  table.baked = pricer.baked();
  if (!start_residency.empty()) table.baked.residency.assign(start_residency.begin(), start_residency.end());
  if (!end_residency.empty()) table.baked.end_residency.assign(end_residency.begin(), end_residency.end());
  table.reason = reason;
  table.seams.work_key = work_key_implementation_name();
  table.seams.candidate_source = candidate_source_name ? candidate_source_name : "";
  table.seams.layer_inputs = layer_inputs_implementation_name();
  table.seams.split_passes = split_passes_implementation_name();
  table.seams.pricer = PassPricer::implementation_name();
  table.seams.time_source = TimeSource::implementation_name();
  table.seams.expert_touch = ExpertTouchSource::implementation_name();
  table.seams.move_cost = MoveCost::implementation_name();
  table.seams.choose = (chooser == choose) ? choose_implementation_name() : (chooser_name ? chooser_name : "custom");
  table.seams.table = PlanTable::implementation_name();

  if (quoted_in != nullptr) {
    table.candidates = *quoted_in;
    table.has_quoted_candidates = true;
  } else {
    table.candidates.resize(plans.size());
    for (size_t i = 0; i < plans.size(); ++i) {
      table.candidates[i].plan = plans[i];
      table.candidates[i].fits = true;
    }
    table.has_quoted_candidates = false;
  }

  table.lookup_pricer.emplace(pricer);
  table.lookup_pricer->rebind_baked(table.baked);
  table.lookup_moves.emplace(moves);
  table.lookup_moves->rebind(table.lookup_pricer->time_source());
  table.lookup_chooser = chooser;

  const BakedState& baked = table.baked;
  const PassPricer& bound_pricer = *table.lookup_pricer;
  const MoveCost& bound_moves = *table.lookup_moves;
  const PassRules rules = baked.split_rules;

  auto quote_of = [&](size_t idx) -> const QuotedCandidate* {
    return table.has_quoted_candidates ? &table.candidates[idx] : nullptr;
  };

  // Precompute static per-candidate metadata ONCE: layer placement inputs
  // (with per-candidate L2 overlay applied), placement IDs, and static moves.
  const int n_layers = int(std::max(baked.residency.size(), baked.layer_static.size()));
  table.scratch_n_layers = size_t(std::max(1, n_layers));
  table.scratch_max_slots = size_t(std::max(1, bound_pricer.buffer_count().value_or(1)));
  size_t max_experts = 0;
  for (const auto& st : baked.layer_static) max_experts = std::max(max_experts, size_t(std::max(0, st.experts)));
  table.scratch_max_experts = max_experts;

  table.plan_layer_inputs.resize(plans.size());
  table.plan_placement_ids.resize(plans.size());
  table.plan_moves.resize(plans.size());
  for (size_t i = 0; i < plans.size(); ++i) {
    const QuotedCandidate* qptr = quote_of(i);
    table.plan_layer_inputs[i].reserve(size_t(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      table.plan_layer_inputs[i].push_back(bound_pricer.resolved_layer_input(plans[i], l, qptr));
    }
    table.plan_placement_ids[i] = make_placement_id(plans[i]);
    const PricedTime m_out = bound_moves.ms(baked, plans[i], qptr);
    const PricedTime m_back = bound_moves.ms(plans[i], baked, qptr);
    PrecomputedMove pm;
    pm.ok = m_out.ok && m_back.ok;
    pm.proven = m_out.proven && m_back.proven;
    pm.move_out_ms = m_out.ok ? m_out.ms : 0.0;
    pm.move_back_ms = m_back.ok ? m_back.ms : 0.0;
    table.plan_moves[i] = pm;
  }

  // Fused decode has NO 2D table and NO (R, A) key (Sections 1 & 5):
  // precompute zero-alloc per-launch-width candidate lists ONLY from candidates
  // actually quoted at exact launch width R (never rewriting a wider plan to R),
  // require explicit per-session KV layouts, validate fused measurements, and return.
  if (domain.kind == BatchKind::fused_decode) {
    std::optional<uint64_t> probe_session;
    for (size_t s = 0; s < baked.session_kv_layouts.size(); ++s) {
      if (baked.has_session_kv_layout(uint64_t(s))) {
        probe_session = uint64_t(s);
        break;
      }
    }
    if (!probe_session.has_value()) {
      return refuse("missing session_kv_layouts for fused_decode: per-session KV split required");
    }
    const int r0_exp = r0_experts_from_baked(baked);
    table.scratch_max_passes = 1;
    table.scratch_max_work_passes = 1;
    std::vector<std::string> missing_scopes;
    auto add_missing = [&](const std::string& m) {
      if (!m.empty() && std::find(missing_scopes.begin(), missing_scopes.end(), m) == missing_scopes.end()) {
        missing_scopes.push_back(m);
      }
    };

    size_t max_stages_seen = 8;
    bool any_priceable = false;
    bool any_fused_cpu = false;
    for (const auto& p : plans) {
      if (p.cold_path != interfaces::ColdExpertPath::gpu_reads_ram) any_fused_cpu = true;
    }
    PassPricerScratch probe_scratch;
    probe_scratch.reserve(1, table.scratch_n_layers, table.scratch_max_experts, 16, table.scratch_max_slots,
                          any_fused_cpu ? table.scratch_n_layers : 0);
    std::vector<PassShape> probe_passes;
    probe_passes.reserve(1);

    for (int r = 1; r <= r_dom_max; ++r) {
      auto& stays = table.fused_stay_by_rows[size_t(r)];
      auto& mv_list = table.fused_move_by_rows[size_t(r)];
      for (size_t i = 0; i < plans.size(); ++i) {
        const int w = eff_plan_width(plans[i], rules);
        // Require an exact quoted candidate at launch width R: never rewrite a
        // wider plan (e.g. width-64) to width R and reuse its quote/workspace!
        if (plans[i].rows_per_pass != r || w != r) continue;
        const OffloadPlan& fp = plans[i];
        const QuotedCandidate* qptr = quote_of(i);
        const bool is_stay =
            (fp.experts_per_layer == r0_exp) &&
            (!qptr || (qptr->evict_bytes == 0 && qptr->reload_bytes == 0 &&
                       qptr->return_evict_bytes.value_or(0) == 0 && qptr->return_reload_bytes.value_or(0) == 0));
        auto& bucket = is_stay ? stays : mv_list;
        // Deduplicate by (plan, layer_inputs, quote_id) keeping the first in
        // candidate order (at most 3 stay cold paths per width).
        bool dup = false;
        for (const auto& existing : bucket) {
          if (existing.plan == fp &&
              table.plan_layer_inputs[size_t(existing.source_candidate_index)] == table.plan_layer_inputs[i]) {
            dup = true;
            break;
          }
        }
        if (dup) continue;
        const PrecomputedMove& pm = table.plan_moves[i];
        if (!pm.ok) {
          const PricedTime m_out = bound_moves.ms(baked, fp, qptr);
          const PricedTime m_back = bound_moves.ms(fp, baked, qptr);
          if (!m_out.ok) add_missing(m_out.missing);
          if (!m_back.ok) add_missing(m_back.missing);
        }
        bucket.push_back(FusedCandidateEntry{fp, int(i), table.plan_placement_ids[i], pm});
      }
      table.max_cell_survivors = std::max(table.max_cell_survivors, stays.size() + mv_list.size());
      if (stays.empty() && mv_list.empty()) continue;

      // Validate that fused_decode measurements exist for this launch width.
      const RequestShape probe_req{0, r, *probe_session};
      const WorkKey probe_key = make_work_key(BatchKind::fused_decode, std::span<const RequestShape>(&probe_req, 1));
      auto probe_bucket = [&](const std::vector<FusedCandidateEntry>& bucket) {
        for (const auto& entry : bucket) {
          const size_t cidx = size_t(entry.source_candidate_index);
          const UnitPriceBreakdown bd =
              price_detailed(baked, entry.plan, probe_key, bound_pricer, bound_moves, rules, false, quote_of(cidx),
                             &probe_scratch, &probe_passes, &entry.move, table.plan_layer_inputs[cidx],
                             &entry.placement_id);
          if (bd.total.ok && bd.total.proven) {
            any_priceable = true;
            if (r == 1 && (table.shortest_unit_ms <= 0 || bd.total.ms < table.shortest_unit_ms)) {
              table.shortest_unit_ms = bd.total.ms;
            }
            for (const auto& lw : probe_scratch.per_pass_work[0]) {
              max_stages_seen = std::max(max_stages_seen, lw.stages.size());
            }
          } else if (!bd.total.ok) {
            add_missing(bd.total.missing);
          } else {
            add_missing("unproven price (single-sample or estimate)");
          }
        }
      };
      probe_bucket(stays);
      probe_bucket(mv_list);
    }

    if (!any_priceable) {
      std::string why = "no priceable fused_decode candidate at exact launch width";
      if (!missing_scopes.empty()) {
        why += ": " + missing_scopes.front();
        for (size_t i = 1; i < missing_scopes.size(); ++i) why += "; " + missing_scopes[i];
      }
      return refuse(why);
    }
    if (table.shortest_unit_ms > 0) table.budget_ms = 0.01 * table.shortest_unit_ms;
    table.k_survivors =
        (domain.t_price_ms > 0 && table.budget_ms > 0)
            ? std::max(1, int(std::floor(table.budget_ms / domain.t_price_ms)))
            : 1;
    table.scratch_max_stages_per_layer = std::max<size_t>(max_stages_seen, 16);
    table.scratch_max_cpu_stages = any_fused_cpu ? table.scratch_n_layers : 0;
    if (domain.collect_trace) {
      for (const auto& entry : bound_pricer.series_traces()) {
        SeriesTrace st;
        st.scope = entry.scope;
        st.axis = entry.axis;
        for (const auto& p : entry.points) {
          st.points.push_back(SeriesTrace::Point{p.work, p.min_ms, p.max_ms, p.sample_count});
        }
        table.series.push_back(std::move(st));
      }
    }
    // Explicitly NO table nodes and NO cells on fused_decode.
    table.nodes.clear();
    table.leaf_count = 0;
    table.valid = true;
    return table;
  }

  // Single-request 2D table build: keep build scratch bounded O(n_layers) (never
  // pre-reserve rows_max / width passes upfront!).
  size_t max_stages_seen = 8;
  bool any_plan_cpu = false;
  for (const auto& p : plans) {
    if (p.cold_path != interfaces::ColdExpertPath::gpu_reads_ram) any_plan_cpu = true;
  }

  // Shortest unit's priced time (a 1-row round at context 0 under R0) sets
  // the 1% lookup budget -> K = max(1, floor(budget / t_price)).
  {
    OffloadPlan r0_plan;
    r0_plan.experts_per_layer = r0_experts_from_baked(baked);
    r0_plan.rows_per_pass = 1;
    r0_plan.cold_path = plans.front().cold_path;
    const WorkKey shortest_key = make_single_key(1, 0);
    const UnitPriceBreakdown r0_bd =
        price_detailed(baked, r0_plan, shortest_key, bound_pricer, bound_moves, rules, false);
    double shortest_ms = (r0_bd.total.ok && r0_bd.total.proven) ? r0_bd.total.ms : -1.0;
    if (!(shortest_ms > 0)) {
      for (size_t i = 0; i < plans.size(); ++i) {
        const UnitPriceBreakdown b =
            price_detailed(baked, plans[i], shortest_key, bound_pricer, bound_moves, rules, false, quote_of(i));
        if (b.total.ok && b.total.proven && b.total.ms > 0) {
          if (shortest_ms <= 0 || b.total.ms < shortest_ms) shortest_ms = b.total.ms;
        }
      }
    }
    if (shortest_ms > 0) {
      table.shortest_unit_ms = shortest_ms;
      table.budget_ms = 0.01 * shortest_ms;
    }
    if (domain.t_price_ms > 0 && table.budget_ms > 0) {
      table.k_survivors = std::max(1, int(std::floor(table.budget_ms / domain.t_price_ms)));
    } else {
      table.k_survivors = 1;
    }
  }

  // Initial cell edges (Section 5: edges come from the code that branches +
  // measured breakpoints):
  // 1. split_passes_branch_points (every pass-shape non-monotone / rule edge)
  // 2. model layer_work branch points (rows & contexts where KernelScope
  //    changes, PLUS shifted tail-pass rows and shifted later-pass contexts!)
  // 3. TimeSource measured breakpoints & coverage interval endpoints (direct & shifted)
  // 4. ExpertTouchSource measured row widths (direct & shifted)
  std::vector<int> row_edges = {1, r_dom_max + 1};
  std::vector<int64_t> ctx_edges = {0, int64_t(domain.ctx_max)};

  auto add_row_and_shifted = [&](int r_edge) {
    if (r_edge <= 1 || r_edge > r_dom_max) return;
    row_edges.push_back(r_edge);
    for (const auto& p : plans) {
      const int w = eff_plan_width(p, rules);
      if (w <= 0 || r_edge >= w) continue;
      const int max_k = std::min(64, r_dom_max / w);
      for (int k = 1; k <= max_k; ++k) {
        const int shifted = k * w + r_edge;
        if (shifted >= 1 && shifted <= r_dom_max + 1) row_edges.push_back(shifted);
      }
    }
  };
  auto add_ctx_and_shifted = [&](int64_t c_edge) {
    if (c_edge <= 0 || c_edge >= int64_t(domain.ctx_max)) return;
    ctx_edges.push_back(c_edge);
    for (const auto& p : plans) {
      const int w = eff_plan_width(p, rules);
      if (w <= 0) continue;
      const int max_pass_idx = std::min(64, (r_dom_max + w - 1) / w);
      for (int i = 1; i <= max_pass_idx; ++i) {
        const int64_t shifted = c_edge - int64_t(i) * int64_t(w);
        if (shifted >= 0 && shifted <= int64_t(domain.ctx_max)) ctx_edges.push_back(shifted);
      }
    }
  };

  // (1) split_passes branch points for every candidate width.
  for (const auto& p : plans) {
    const SplitPassBranchPoints sp_bp =
        split_passes_branch_points(r_dom_max, int64_t(domain.ctx_max), p.rows_per_pass, rules);
    for (int r : sp_bp.row_edges) row_edges.push_back(r);
    for (int64_t c : sp_bp.ctx_edges) ctx_edges.push_back(c);
  }
  if (rules.max_snap_lag > 0 && rules.max_snap_lag <= domain.ctx_max) {
    ctx_edges.push_back(int64_t(rules.max_snap_lag));
    ctx_edges.push_back(int64_t(rules.max_snap_lag) + 1);
  }

  // (2) Model layer_work KernelScope branch points (direct + shifted later passes).
  {
    std::vector<int> lw_rows;
    std::vector<int64_t> lw_ctxs;
    for (size_t i = 0; i < plans.size(); ++i) {
      bound_pricer.collect_branch_points(plans[i], quote_of(i), r_dom_max, int64_t(domain.ctx_max), lw_rows, lw_ctxs);
    }
    std::sort(lw_rows.begin(), lw_rows.end());
    lw_rows.erase(std::unique(lw_rows.begin(), lw_rows.end()), lw_rows.end());
    std::sort(lw_ctxs.begin(), lw_ctxs.end());
    lw_ctxs.erase(std::unique(lw_ctxs.begin(), lw_ctxs.end()), lw_ctxs.end());
    for (int r : lw_rows) add_row_and_shifted(r);
    for (int64_t c : lw_ctxs) add_ctx_and_shifted(c);
  }

  // Per-layer KV device boundary & sliding window edges (direct + shifted).
  for (const auto& res : baked.residency) {
    if (res.kv_device_positions > 0 && res.kv_device_positions < domain.ctx_max) {
      add_ctx_and_shifted(int64_t(res.kv_device_positions));
      add_ctx_and_shifted(int64_t(res.kv_device_positions) + 1);
    }
  }
  for (const auto& st : baked.layer_static) {
    if (st.sliding_window > 0 && st.sliding_window < domain.ctx_max) {
      add_ctx_and_shifted(int64_t(st.sliding_window));
      add_ctx_and_shifted(int64_t(st.sliding_window) + 1);
    }
  }

  // (3) TimeSource measured breakpoints & coverage interval endpoints (direct & shifted).
  const auto cov_ctxs = bound_pricer.time_source().coverage_ctx_intervals();
  const auto cov_rows = bound_pricer.time_source().coverage_row_intervals();
  for (const auto& [lo_c, hi_c] : cov_ctxs) {
    add_ctx_and_shifted(int64_t(lo_c));
    add_ctx_and_shifted(int64_t(hi_c) + 1);
  }
  for (const auto& [lo_r, hi_r] : cov_rows) {
    add_row_and_shifted(lo_r);
    add_row_and_shifted(hi_r + 1);
  }

  const std::vector<SeriesBreakpoint> bps = bound_pricer.breakpoints();
  for (const auto& bp : bps) {
    if (bp.is_rows) {
      for (int r : bp.rows) {
        if (r >= 1 && r <= r_dom_max) row_edges.push_back(r);
      }
    } else {
      // Fixed-row monotone intervals are already bounded by `cov_rows` above
      // (mirroring `cov_ctxs` for rows-varying series); only emit the varying
      // context_length breakpoints here.
      for (int cl : bp.context_lengths) {
        if (cl >= 0 && cl < domain.ctx_max) {
          add_ctx_and_shifted(int64_t(cl));
          add_ctx_and_shifted(int64_t(cl) + 1);
        }
      }
    }
  }

  // (4) Measured router row widths (direct + shifted tail-pass).
  for (int rw : bound_pricer.expert_touch_widths()) {
    if (rw >= 1 && rw <= r_dom_max) {
      add_row_and_shifted(rw);
      add_row_and_shifted(rw + 1);
    }
  }

  auto norm_int = [](std::vector<int> v, int lo, int hi) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    std::vector<int> out;
    for (int e : v) {
      if (e >= lo && e <= hi) out.push_back(e);
    }
    return out;
  };
  auto norm_i64 = [](std::vector<int64_t> v, int64_t lo, int64_t hi) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    std::vector<int64_t> out;
    for (int64_t e : v) {
      if (e >= lo && e <= hi) out.push_back(e);
    }
    return out;
  };
  row_edges = norm_int(std::move(row_edges), 1, r_dom_max + 1);
  ctx_edges = norm_i64(std::move(ctx_edges), 0, int64_t(domain.ctx_max));
  if (row_edges.size() < 2 || ctx_edges.size() < 2) return refuse("degenerate domain edges");
  table.row_edges = row_edges;
  table.ctx_edges = ctx_edges;

  if (domain.collect_trace) {
    for (const auto& entry : bound_pricer.series_traces()) {
      SeriesTrace st;
      st.scope = entry.scope;
      st.axis = entry.axis;
      for (const auto& p : entry.points) {
        st.points.push_back(SeriesTrace::Point{p.work, p.min_ms, p.max_ms, p.sample_count});
      }
      table.series.push_back(std::move(st));
    }
  }

  std::vector<std::pair<std::string, std::string>> bases;
  std::vector<std::string> missing_scopes;
  auto add_missing = [&](const std::string& m) {
    if (!m.empty() && std::find(missing_scopes.begin(), missing_scopes.end(), m) == missing_scopes.end()) {
      missing_scopes.push_back(m);
    }
  };

  PassPricerScratch build_scratch;
  build_scratch.reserve(1, table.scratch_n_layers, table.scratch_max_experts, 16, table.scratch_max_slots,
                        any_plan_cpu ? table.scratch_n_layers : 0);
  std::vector<PassShape> build_pass_buf;
  std::vector<interfaces::LayerWork> proof_work_lo;
  std::vector<interfaces::LayerWork> proof_work_hi;
  std::vector<interfaces::WorkStage> proof_stage_pool;

  auto price_corner = [&](int rows, int64_t ctx, CornerEval* corner) {
    corner->priced.assign(plans.size(), PricedCandidate{});
    corner->move_out.assign(plans.size(), 0);
    corner->pass_ms.assign(plans.size(), 0);
    corner->move_back.assign(plans.size(), 0);
    corner->missing.assign(plans.size(), {});
    corner->provenance_ok.assign(plans.size(), false);
    corner->max_ram_intervals.assign(plans.size(), 0);
    corner->max_ram_stages_per_pass.assign(plans.size(), 0);
    corner->one_time_upload_ram_stages.assign(plans.size(), 0);
    corner->ram_needs_retry_bound.assign(plans.size(), false);
    corner->ram_shared.assign(plans.size(), true);
    const WorkKey key = make_single_key(rows, ctx);
    for (size_t i = 0; i < plans.size(); ++i) {
      const UnitPriceBreakdown b = price_detailed(
          baked, plans[i], key, bound_pricer, bound_moves, rules, domain.collect_trace, quote_of(i), &build_scratch,
          &build_pass_buf, nullptr, table.plan_layer_inputs[i], &table.plan_placement_ids[i]);
      if (!b.total.ok) {
        corner->missing[i] = b.total.missing;
        add_missing(b.total.missing);
        continue;
      }
      if (!b.total.proven) {
        corner->missing[i] = "unproven price (single-sample or estimate)";
        add_missing(corner->missing[i]);
        continue;
      }
      corner->priced[i] = PricedCandidate{plans[i], b.total.ms, true};
      corner->move_out[i] = b.move_out_ms;
      corner->pass_ms[i] = b.pass_ms;
      corner->move_back[i] = b.move_back_ms;
      corner->provenance_ok[i] = true;
      corner->max_ram_intervals[i] = build_scratch.schedule.last_max_ram_intervals;
      corner->max_ram_stages_per_pass[i] = build_scratch.schedule.last_max_ram_stages_per_pass;
      corner->one_time_upload_ram_stages[i] = build_scratch.schedule.last_one_time_upload_ram_stages;
      corner->ram_needs_retry_bound[i] =
          build_scratch.schedule.last_watermark_breached || build_scratch.schedule.last_has_unpinned_ram_root;
      corner->ram_shared[i] = build_scratch.schedule.last_ram_shared;
      if (domain.collect_trace) {
        for (const auto& bound : b.bounds) {
          bases.emplace_back(bound.scope.empty() ? bound.kernel : bound.scope, bound.bound_from_samples);
        }
      }
    }
  };

  auto bisect_node = [&](auto& self, int rlo, int rhi, int64_t clo, int64_t chi, bool force_rows_axis = false) -> int {
    const bool split_rows = (rhi > rlo) && (force_rows_axis || (int64_t(rhi - rlo) >= (chi - clo)));
    if (split_rows) {
      const int mid = rlo + (rhi - rlo) / 2;
      const int left = self(rlo, mid, clo, chi);
      if (left < 0) return -1;
      const int right = self(mid + 1, rhi, clo, chi);
      if (right < 0) return -1;
      PlanTable::Node node;
      node.leaf = false;
      node.rows_axis = true;
      node.split = mid;
      node.left = left;
      node.right = right;
      table.nodes.push_back(std::move(node));
      return int(table.nodes.size()) - 1;
    }
    const int64_t mid = clo + (chi - clo) / 2;
    const int left = self(rlo, rhi, clo, mid);
    if (left < 0) return -1;
    const int right = self(rlo, rhi, mid + 1, chi);
    if (right < 0) return -1;
    PlanTable::Node node;
    node.leaf = false;
    node.rows_axis = false;
    node.split = mid;
    node.left = left;
    node.right = right;
    table.nodes.push_back(std::move(node));
    return int(table.nodes.size()) - 1;
  };

  std::function<int(int, int, int64_t, int64_t)> refine = [&](int rlo, int rhi, int64_t clo, int64_t chi) -> int {
    if (int64_t(rlo) + clo > int64_t(domain.ctx_max)) {
      PlanCell empty_cell;
      empty_cell.rows_lo = rlo;
      empty_cell.rows_hi = rhi;
      empty_cell.ctx_lo = clo;
      empty_cell.ctx_hi = chi;
      empty_cell.unreachable = true;
      PlanTable::Node node;
      node.leaf = true;
      node.cell = std::move(empty_cell);
      table.nodes.push_back(std::move(node));
      return int(table.nodes.size()) - 1;
    }

    const int rhi_eff = int(std::min<int64_t>(rhi, int64_t(domain.ctx_max) - clo));
    const int64_t chi_eff = std::min<int64_t>(chi, int64_t(domain.ctx_max) - int64_t(rlo));
    const bool one_point = (rlo == rhi && clo == chi);

    CornerEval lo, hi;
    price_corner(rlo, clo, &lo);
    if (one_point) {
      hi = lo;
    } else {
      price_corner(rhi_eff, chi_eff, &hi);
    }

    bool any_ok_lo = false;
    bool any_mixed_lo_only = false;
    std::vector<size_t> dual_ok;
    for (size_t i = 0; i < plans.size(); ++i) {
      if (lo.priced[i].ok) {
        any_ok_lo = true;
        if (hi.priced[i].ok) {
          dual_ok.push_back(i);
        } else {
          any_mixed_lo_only = true;
        }
      }
    }

    if (!any_ok_lo) return -1;
    if (!one_point && any_mixed_lo_only) {
      return bisect_node(refine, rlo, rhi, clo, chi);
    }
    if (dual_ok.empty()) return -1;

    const WorkKey key_lo = make_single_key(rlo, clo);
    const WorkKey key_hi = make_single_key(rhi_eff, chi_eff);
    std::vector<PassList> pass_lo(plans.size());
    std::vector<PassList> pass_hi(plans.size());
    for (size_t idx : dual_ok) {
      pass_lo[idx] = split_passes(key_lo, plans[idx], rules);
      pass_hi[idx] = split_passes(key_hi, plans[idx], rules);
    }

    // BEFORE eliminating any candidate or closing a non-1x1 cell, verify:
    // 1. Pass-wise monotonicity of split_passes across the entire cell.
    // 2. Constant KernelScope set and continuous measurement coverage across
    //    every pass's full realized (context, rows) span inside the cell.
    if (!one_point) {
      for (size_t idx : dual_ok) {
        if (!is_passwise_monotone_cell(rlo, rhi_eff, clo, chi_eff, plans[idx], rules, pass_lo[idx], pass_hi[idx])) {
          return bisect_node(refine, rlo, rhi, clo, chi, rhi > rlo);
        }
        if (!has_cell_coverage_proof(rlo, rhi_eff, clo, chi_eff, plans[idx], quote_of(idx), pass_lo[idx], pass_hi[idx],
                                     bound_pricer, &max_stages_seen, proof_work_lo, proof_work_hi,
                                     proof_stage_pool)) {
          return bisect_node(refine, rlo, rhi, clo, chi);
        }
      }
    }

    // Deduplicate candidates whose resolved layer inputs (including L2 per-layer
    // overlays and KV write-back!), pass lists, and moves are identical at both corners.
    std::vector<size_t> deduped;
    std::vector<CellDropped> dropped;
    deduped.reserve(dual_ok.size());
    for (size_t idx : dual_ok) {
      bool dup = false;
      for (size_t kept : deduped) {
        const bool same_order =
            (pass_lo[idx].passes.size() <= 1 && pass_hi[idx].passes.size() <= 1) || (plans[idx].order == plans[kept].order);
        if (same_order && plans[idx].own_row_buffers == plans[kept].own_row_buffers &&
            table.plan_layer_inputs[idx] == table.plan_layer_inputs[kept] && pass_lo[idx] == pass_lo[kept] &&
            pass_hi[idx] == pass_hi[kept] &&
            std::fabs(lo.priced[idx].total_ms - lo.priced[kept].total_ms) <= 1e-12 &&
            std::fabs(hi.priced[idx].total_ms - hi.priced[kept].total_ms) <= 1e-12 &&
            std::fabs(lo.move_out[idx] - lo.move_out[kept]) <= 1e-12 &&
            std::fabs(lo.move_back[idx] - lo.move_back[kept]) <= 1e-12) {
          dup = true;
          break;
        }
      }
      if (dup) {
        if (domain.collect_trace) {
          dropped.push_back(CellDropped{plans[idx], lo.priced[idx].total_ms, 0, "deduped_identical_inputs_and_passes"});
        }
        continue;
      }
      deduped.push_back(idx);
    }

    double best_hi = std::numeric_limits<double>::infinity();
    for (size_t idx : deduped) {
      best_hi = std::min(best_hi, hi.priced[idx].total_ms);
    }

    std::vector<CellSurvivor> survivors;
    survivors.reserve(deduped.size());
    const double eps = 1e-12 * std::max(1.0, best_hi);
    for (size_t idx : deduped) {
      const double p_lo = lo.priced[idx].total_ms;
      if (p_lo <= best_hi + eps) {
        CellSurvivor s;
        s.plan = plans[idx];
        s.candidate_index = int(idx);
        s.price_lo = p_lo;
        s.move_out_lo_ms = lo.move_out[idx];
        s.pass_lo_ms = lo.pass_ms[idx];
        s.move_back_lo_ms = lo.move_back[idx];
        s.price_hi = hi.priced[idx].total_ms;
        s.move_out_hi_ms = hi.move_out[idx];
        s.pass_hi_ms = hi.pass_ms[idx];
        s.move_back_hi_ms = hi.move_back[idx];
        survivors.push_back(std::move(s));
      } else if (domain.collect_trace) {
        dropped.push_back(CellDropped{plans[idx], p_lo, best_hi, "price_lo > best_hi"});
      }
    }

    std::sort(survivors.begin(), survivors.end(), [](const CellSurvivor& a, const CellSurvivor& b) {
      if (a.price_lo != b.price_lo) return a.price_lo < b.price_lo;
      return a.candidate_index < b.candidate_index;
    });

    if (one_point) {
      int winner_idx = -1;
      if (chooser == choose) {
        size_t best_s = 0;
        for (size_t i = 1; i < survivors.size(); ++i) {
          if (survivors[i].price_lo < survivors[best_s].price_lo ||
              (survivors[i].price_lo == survivors[best_s].price_lo &&
               survivors[i].candidate_index < survivors[best_s].candidate_index)) {
            best_s = i;
          }
        }
        winner_idx = int(best_s);
      } else {
        const int c_pick = chooser(std::span<const PricedCandidate>(lo.priced));
        for (size_t i = 0; i < survivors.size(); ++i) {
          if (survivors[i].candidate_index == c_pick) {
            winner_idx = int(i);
            break;
          }
        }
        if (winner_idx < 0) winner_idx = 0;
      }
      CellSurvivor win = survivors[size_t(winner_idx)];
      double r_up_lo = -1.0;
      double r_up_hi = -1.0;
      for (size_t i = 0; i < deduped.size(); ++i) {
        const size_t idx = deduped[i];
        if (int(idx) == win.candidate_index) continue;
        if (r_up_lo < 0 || lo.priced[idx].total_ms < r_up_lo) r_up_lo = lo.priced[idx].total_ms;
        if (r_up_hi < 0 || hi.priced[idx].total_ms < r_up_hi) r_up_hi = hi.priced[idx].total_ms;
      }
      if (domain.collect_trace) {
        for (size_t i = 0; i < survivors.size(); ++i) {
          if (int(i) != winner_idx) {
            dropped.push_back(CellDropped{survivors[i].plan, survivors[i].price_lo, best_hi, "1x1_loser"});
          }
        }
      }
      PlanCell cell;
      cell.rows_lo = rlo;
      cell.rows_hi = rhi;
      cell.ctx_lo = clo;
      cell.ctx_hi = chi;
      cell.best_hi = best_hi;
      cell.survivors = {win};
      cell.plan = win.plan;
      cell.price = win.price_hi;
      cell.move_out_ms = win.move_out_hi_ms;
      cell.pass_ms = win.pass_hi_ms;
      cell.move_back_ms = win.move_back_hi_ms;
      cell.runner_up_hi = r_up_hi;
      cell.runner_up_lo = r_up_lo;
      if (domain.collect_trace) cell.dropped = std::move(dropped);
      table.max_cell_survivors = std::max(table.max_cell_survivors, cell.survivors.size());
      ++table.leaf_count;
      PlanTable::Node node;
      node.leaf = true;
      node.cell = std::move(cell);
      table.nodes.push_back(std::move(node));
      return int(table.nodes.size()) - 1;
    }

    if (int(survivors.size()) <= table.k_survivors) {
      // For every multi-survivor cell with active shared-RAM contention, apply
      // the unconditional counting-theorem upper bound across ALL passes: each
      // RAM-using stage committed via ram_commit() introduces at most 2 step-
      // function boundary points (start, end), so across ANY interior key (c, r)
      // in [lo, hi] (regardless of rate variation, GPU/CPU clock lag, or retry),
      // canonical ram_used intervals are strictly <= 2 * total_ram_stages + 32.
      // Never rely on corner obs_peak alone. Over-budget cells (> kMaxLookupRamIntervals)
      // keep bisecting until resolved to a single winner (0 RAM intervals at lookup).
      size_t cell_ram_cap = 32;
      bool ram_over_budget = false;
      if (survivors.size() > 1) {
        for (const auto& s : survivors) {
          const size_t idx = size_t(s.candidate_index);
          if (lo.ram_shared[idx] && hi.ram_shared[idx]) continue;
          const size_t r_per_pass =
              std::max(lo.max_ram_stages_per_pass[idx], hi.max_ram_stages_per_pass[idx]);
          const size_t one_time_uploads =
              std::max(lo.one_time_upload_ram_stages[idx], hi.one_time_upload_ram_stages[idx]);
          const size_t obs_peak = std::max(lo.max_ram_intervals[idx], hi.max_ram_intervals[idx]);
          const size_t max_passes = std::max(pass_lo[idx].passes.size(), pass_hi[idx].passes.size());
          const size_t total_ram_stages = max_passes * r_per_pass + one_time_uploads;
          const size_t provable_cap = std::max<size_t>({
              size_t(32),
              obs_peak + 2 * r_per_pass + 16,
              2 * total_ram_stages + 32,
          });
          if (provable_cap > PlanTable::kMaxLookupRamIntervals) {
            ram_over_budget = true;
            break;
          }
          cell_ram_cap = std::max(cell_ram_cap, provable_cap);
        }
      }
      if (!ram_over_budget) {
        if (survivors.size() > 1) {
          table.required_ram_interval_cap = std::max(table.required_ram_interval_cap, cell_ram_cap);
        }
        double r_up_lo = -1.0;
        double r_up_hi = -1.0;
        const int win_idx = survivors[0].candidate_index;
        for (size_t idx : deduped) {
          if (int(idx) == win_idx) continue;
          if (r_up_lo < 0 || lo.priced[idx].total_ms < r_up_lo) r_up_lo = lo.priced[idx].total_ms;
          if (r_up_hi < 0 || hi.priced[idx].total_ms < r_up_hi) r_up_hi = hi.priced[idx].total_ms;
        }
        PlanCell cell;
        cell.rows_lo = rlo;
        cell.rows_hi = rhi;
        cell.ctx_lo = clo;
        cell.ctx_hi = chi;
        cell.best_hi = best_hi;
        cell.survivors = std::move(survivors);
        cell.plan = cell.survivors[0].plan;
        cell.price = cell.survivors[0].price_hi;
        cell.move_out_ms = cell.survivors[0].move_out_hi_ms;
        cell.pass_ms = cell.survivors[0].pass_hi_ms;
        cell.move_back_ms = cell.survivors[0].move_back_hi_ms;
        cell.runner_up_hi = r_up_hi;
        cell.runner_up_lo = r_up_lo;
        if (domain.collect_trace) cell.dropped = std::move(dropped);
        table.max_cell_survivors = std::max(table.max_cell_survivors, cell.survivors.size());
        ++table.leaf_count;
        PlanTable::Node node;
        node.leaf = true;
        node.cell = std::move(cell);
        table.nodes.push_back(std::move(node));
        return int(table.nodes.size()) - 1;
      }
    }

    return bisect_node(refine, rlo, rhi, clo, chi);
  };

  std::function<int(size_t, size_t, size_t, size_t)> grid = [&](size_t ri, size_t rj, size_t ci, size_t cj) -> int {
    if (rj - ri == 1 && cj - ci == 1) {
      return refine(row_edges[ri], row_edges[ri + 1] - 1, ctx_edges[ci], ctx_edges[ci + 1] - 1);
    }
    if ((rj - ri) >= (cj - ci)) {
      const size_t mid = ri + (rj - ri) / 2;
      const int left = grid(ri, mid, ci, cj);
      if (left < 0) return -1;
      const int right = grid(mid, rj, ci, cj);
      if (right < 0) return -1;
      PlanTable::Node node;
      node.leaf = false;
      node.rows_axis = true;
      node.split = int64_t(row_edges[mid] - 1);
      node.left = left;
      node.right = right;
      table.nodes.push_back(std::move(node));
      return int(table.nodes.size()) - 1;
    }
    const size_t mid = ci + (cj - ci) / 2;
    const int left = grid(ri, rj, ci, mid);
    if (left < 0) return -1;
    const int right = grid(ri, rj, mid, cj);
    if (right < 0) return -1;
    PlanTable::Node node;
    node.leaf = false;
    node.rows_axis = false;
    node.split = ctx_edges[mid] - 1;
    node.left = left;
    node.right = right;
    table.nodes.push_back(std::move(node));
    return int(table.nodes.size()) - 1;
  };

  const int root = grid(0, row_edges.size() - 1, 0, ctx_edges.size() - 1);
  if (root < 0) {
    std::string why = "no priceable candidate in a cell";
    if (!missing_scopes.empty()) {
      why += ": " + missing_scopes.front();
      for (size_t i = 1; i < missing_scopes.size(); ++i) why += "; " + missing_scopes[i];
    }
    return refuse(why);
  }
  (void)root;
  // Size PickScratch strictly from the reachable multi-survivor cells actually
  // present in the built table (never from eliminated width=1 candidates!).
  size_t ms_max_passes = 1;
  size_t ms_max_work_passes = 1;
  bool ms_any_cpu = false;
  bool has_multi_survivor_cell = false;
  for (const auto& node : table.nodes) {
    if (!node.leaf || node.cell.unreachable || node.cell.survivors.size() <= 1) continue;
    has_multi_survivor_cell = true;
    const int r_hi_eff = int(std::min<int64_t>(node.cell.rows_hi, int64_t(domain.ctx_max) - node.cell.ctx_lo));
    for (const auto& s : node.cell.survivors) {
      const int w = eff_plan_width(s.plan, rules);
      if (w > 0) {
        const size_t p_est = size_t((r_hi_eff + w - 1) / w + 2);
        ms_max_passes = std::max(ms_max_passes, p_est);
        if (p_est <= PassPricerScratch::kMaxWindowPasses) {
          ms_max_work_passes = std::max(ms_max_work_passes, p_est);
        }
      }
      if (s.plan.cold_path != interfaces::ColdExpertPath::gpu_reads_ram) ms_any_cpu = true;
    }
  }
  bool any_candidate_has_measured_block = false;
  if (has_multi_survivor_cell && bound_pricer.has_measured_blocks()) {
    for (const auto& pid : table.plan_placement_ids) {
      if (bound_pricer.has_measured_blocks_for(pid)) {
        any_candidate_has_measured_block = true;
        break;
      }
    }
  }
  table.scratch_max_passes = has_multi_survivor_cell ? ms_max_passes : 1;
  // Streaming scheduler reuses 1 pass buffer whenever no whole-block overrides match.
  table.scratch_max_work_passes =
      any_candidate_has_measured_block
          ? std::min(ms_max_work_passes, PassPricerScratch::kMaxWindowPasses)
          : 1;
  table.scratch_max_stages_per_layer = std::max<size_t>(max_stages_seen, 16);
  table.scratch_max_cpu_stages =
      (has_multi_survivor_cell && ms_any_cpu) ? (table.scratch_max_work_passes * table.scratch_n_layers) : 0;
  if (domain.collect_trace) {
    std::sort(bases.begin(), bases.end());
    bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
    for (const auto& [scope, basis] : bases) table.value_bases.push_back(ValueBasis{scope, basis});
  }
  table.valid = true;
  return table;
}

PickedPlan make_picked_plan(const PlanTable& table, const OffloadPlan* plan_ptr, int candidate_index) {
  PickedPlan out{plan_ptr, NoPlanReason::none, nullptr, nullptr, nullptr, nullptr, 0};
  if (table.has_quoted_candidates && candidate_index >= 0 && size_t(candidate_index) < table.candidates.size()) {
    const QuotedCandidate& qc = table.candidates[size_t(candidate_index)];
    out.outward_quote = &qc.outward_quote;
    out.return_quote = &qc.return_quote;
    if (qc.return_quote_request.has_value()) out.return_quote_request = &*qc.return_quote_request;
    if (qc.return_plan.has_value()) out.return_plan = &*qc.return_plan;
    out.return_fence_bytes = qc.return_fence_bytes;
  }
  return out;
}

PickedPlan pick_fused_decode_plan(const PlanTable& table, const WorkKey& key, PickScratch& scratch) {
  if (!table.valid) return PickedPlan{nullptr, NoPlanReason::no_table};
  if (key.kind != BatchKind::fused_decode) return PickedPlan{nullptr, NoPlanReason::wrong_batch_kind};
  if (key.rows > FLYX_MAX_ROWS || key.requests.size() > size_t(FLYX_MAX_ROWS)) {
    return PickedPlan{nullptr, NoPlanReason::launch_too_wide};
  }
  if (key.rows < 1 || key.rows > table.domain.rows_max || key.requests.empty()) {
    return PickedPlan{nullptr, NoPlanReason::rows_out_of_range};
  }
  int sum_r = 0;
  for (const auto& req : key.requests) {
    if (req.rows <= 0) return PickedPlan{nullptr, NoPlanReason::rows_out_of_range};
    if (req.context_length < 0 || req.context_length + int64_t(req.rows) > int64_t(table.domain.ctx_max)) {
      return PickedPlan{nullptr, NoPlanReason::context_out_of_range};
    }
    if (!table.baked.has_session_kv_layout(req.session)) {
      return PickedPlan{nullptr, NoPlanReason::no_table};
    }
    sum_r += req.rows;
  }
  if (sum_r != key.rows) return PickedPlan{nullptr, NoPlanReason::rows_out_of_range};
  if (!table.lookup_pricer.has_value() || !table.lookup_moves.has_value() || !table.lookup_chooser) {
    return PickedPlan{nullptr, NoPlanReason::no_table};
  }

  const auto& stays = table.fused_stay_by_rows[size_t(key.rows)];
  const auto& mv_list = table.fused_move_by_rows[size_t(key.rows)];
  if (stays.empty() && mv_list.empty()) {
    return PickedPlan{nullptr, NoPlanReason::launch_too_wide};
  }

  const BakedState& baked = table.baked;
  const PassPricer& pricer = *table.lookup_pricer;
  const MoveCost& moves = *table.lookup_moves;
  const PassRules& rules = baked.split_rules;

  auto eval_entry = [&](const FusedCandidateEntry& entry) -> PickScratch::EvaluatedSurvivor {
    const size_t cidx = size_t(entry.source_candidate_index);
    const QuotedCandidate* qptr =
        (table.has_quoted_candidates && cidx < table.candidates.size()) ? &table.candidates[cidx] : nullptr;
    const std::span<const interfaces::LayerPlacementInput> pre_in =
        (cidx < table.plan_layer_inputs.size())
            ? std::span<const interfaces::LayerPlacementInput>(table.plan_layer_inputs[cidx])
            : std::span<const interfaces::LayerPlacementInput>{};
    const UnitPriceBreakdown b =
        price_detailed(baked, entry.plan, key, pricer, moves, rules, false, qptr, &scratch.pricing,
                       &scratch.passes.passes, &entry.move, pre_in, &entry.placement_id);
    const bool ok = b.total.ok && b.total.proven;
    return PickScratch::EvaluatedSurvivor{&entry.plan, entry.source_candidate_index, ok ? b.total.ms : 0.0,
                                          b.move_out_ms, b.pass_ms, b.move_back_ms, ok};
  };

  // Step 1: Price all no-move candidates (at most 3 cold paths, width == R).
  double best_stay_ms = std::numeric_limits<double>::infinity();
  for (const auto& entry : stays) {
    const auto ev = eval_entry(entry);
    scratch.evaluated.push_back(ev);
    scratch.priced_candidates.push_back(PricedCandidate{entry.plan, ev.total_ms, ev.ok});
    if (ev.ok && ev.total_ms >= 0 && std::isfinite(ev.total_ms)) {
      best_stay_ms = std::min(best_stay_ms, ev.total_ms);
    }
  }

  // Step 2: Check EVERY move candidate by physical bound: drop ONLY when its
  // round-trip move cost alone is >= best_stay_ms (checked, never assumed!).
  for (const auto& entry : mv_list) {
    const double round_trip_ms = entry.move.move_out_ms + entry.move.move_back_ms;
    if (entry.move.ok && entry.move.proven && std::isfinite(best_stay_ms) && round_trip_ms >= best_stay_ms) {
      ++scratch.fused_moves_pruned_by_bound;
      continue;
    }
    const auto ev = eval_entry(entry);
    scratch.evaluated.push_back(ev);
    scratch.priced_candidates.push_back(PricedCandidate{entry.plan, ev.total_ms, ev.ok});
  }

  int chosen = -1;
  if (table.lookup_chooser == choose) {
    for (size_t i = 0; i < scratch.evaluated.size(); ++i) {
      const auto& ev = scratch.evaluated[i];
      if (!ev.ok || !(ev.total_ms >= 0) || !std::isfinite(ev.total_ms)) continue;
      if (chosen < 0 || ev.total_ms < scratch.evaluated[size_t(chosen)].total_ms) {
        chosen = int(i);
      }
    }
  } else {
    chosen = table.lookup_chooser(std::span<const PricedCandidate>(scratch.priced_candidates));
  }
  if (chosen < 0 || size_t(chosen) >= scratch.evaluated.size() || !scratch.evaluated[size_t(chosen)].ok) {
    return PickedPlan{nullptr, NoPlanReason::no_table};
  }
  scratch.picked_survivor_index = chosen;
  scratch.picked_total_ms = scratch.evaluated[size_t(chosen)].total_ms;
  scratch.picked_move_out_ms = scratch.evaluated[size_t(chosen)].move_out_ms;
  scratch.picked_pass_ms = scratch.evaluated[size_t(chosen)].pass_ms;
  scratch.picked_move_back_ms = scratch.evaluated[size_t(chosen)].move_back_ms;
  return make_picked_plan(table, scratch.evaluated[size_t(chosen)].plan,
                          scratch.evaluated[size_t(chosen)].candidate_index);
}

}  // namespace

std::optional<PlanTable> PlanTable::build(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
                                          const PassPricer& pricer, const MoveCost& moves,
                                          int (*chooser)(std::span<const PricedCandidate>), std::string* missing,
                                          const std::string& reason, const char* chooser_name,
                                          std::span<const LayerResidency> start_residency,
                                          std::span<const LayerResidency> end_residency) {
  return build_with_source(domain, plans, nullptr, "explicit_plan_list", pricer, moves, chooser, missing, reason,
                           chooser_name, start_residency, end_residency);
}

std::optional<PlanTable> PlanTable::build(const PlanDomain& domain, const std::vector<QuotedCandidate>& quoted,
                                          const PassPricer& pricer, const MoveCost& moves,
                                          int (*chooser)(std::span<const PricedCandidate>), std::string* missing,
                                          const std::string& reason, const char* chooser_name,
                                          std::span<const LayerResidency> start_residency,
                                          std::span<const LayerResidency> end_residency) {
  std::vector<QuotedCandidate> fitting;
  std::vector<OffloadPlan> plans;
  fitting.reserve(quoted.size());
  plans.reserve(quoted.size());
  for (const auto& q : quoted) {
    if (!q.fits) continue;
    // Keep single-request tables on the power-of-two width grid + stay while
    // fused_decode preserves every supported exact launch width in [1, FLYX_MAX_ROWS].
    if (domain.kind == BatchKind::single && q.fused_exact_width_only) continue;
    fitting.push_back(q);
    plans.push_back(q.plan);
  }
  return build_with_source(domain, plans, &fitting, CandidateSource::implementation_name(), pricer, moves, chooser,
                           missing, reason, chooser_name, start_residency, end_residency);
}

std::optional<PlanTable> PlanTable::build(const PlanDomain& domain, const MemoryTable& memory_table,
                                          const PassPricer& pricer, const MoveCost& moves,
                                          int (*chooser)(std::span<const PricedCandidate>), std::string* missing,
                                          const std::string& reason, const char* chooser_name,
                                          std::span<const LayerResidency> start_residency,
                                          std::span<const LayerResidency> end_residency) {
  BakedState baked_enum = pricer.baked();
  if (!start_residency.empty()) baked_enum.residency.assign(start_residency.begin(), start_residency.end());
  if (!end_residency.empty()) baked_enum.end_residency.assign(end_residency.begin(), end_residency.end());
  std::string enum_reason;
  const std::vector<QuotedCandidate> quoted =
      CandidateSource::enumerate(baked_enum, memory_table, &enum_reason);
  if (quoted.empty()) {
    if (missing) {
      if (!missing->empty()) *missing += "; ";
      *missing += enum_reason.empty() ? "no unit candidates enumerated" : enum_reason;
    }
    return std::nullopt;
  }
  return build(domain, quoted, pricer, moves, chooser, missing, reason, chooser_name, start_residency, end_residency);
}

const PlanCell* find_cell(const PlanTable& table, const WorkKey& key, int* steps_taken,
                          NoPlanReason* reason_out) noexcept {
  auto fail = [&](NoPlanReason r) -> const PlanCell* {
    if (steps_taken) *steps_taken = 0;
    if (reason_out) *reason_out = r;
    return nullptr;
  };
  if (!table.valid || table.nodes.empty()) return fail(NoPlanReason::no_table);
  if (key.kind != table.domain.kind) return fail(NoPlanReason::wrong_batch_kind);
  if (table.domain.kind != BatchKind::single) return fail(NoPlanReason::no_table);
  if (key.rows < 1 || key.rows > table.domain.rows_max) return fail(NoPlanReason::rows_out_of_range);
  if (key.context_length < 0 || key.context_length + int64_t(key.rows) > int64_t(table.domain.ctx_max)) {
    return fail(NoPlanReason::context_out_of_range);
  }

  int steps = 0;
  int at = int(table.nodes.size()) - 1;  // root is last pushed
  for (;;) {
    if (at < 0 || size_t(at) >= table.nodes.size()) return fail(NoPlanReason::no_table);
    const PlanTable::Node& node = table.nodes[size_t(at)];
    ++steps;
    if (node.leaf) {
      if (steps_taken) *steps_taken = steps;
      if (node.cell.unreachable || node.cell.survivors.empty()) {
        if (reason_out) *reason_out = NoPlanReason::no_table;
        return nullptr;
      }
      if (reason_out) *reason_out = NoPlanReason::none;
      return &node.cell;
    }
    if (node.rows_axis) {
      at = (int64_t(key.rows) <= node.split) ? node.left : node.right;
    } else {
      at = (key.context_length <= node.split) ? node.left : node.right;
    }
  }
}

PickedPlan pick_offload_plan(const PlanTable& table, const WorkKey& key, PickScratch& scratch) {
  scratch.evaluated.clear();
  scratch.priced_candidates.clear();
  scratch.cell = nullptr;
  scratch.steps_taken = 0;
  scratch.picked_survivor_index = -1;
  scratch.fused_moves_pruned_by_bound = 0;
  scratch.picked_total_ms = 0;
  scratch.picked_move_out_ms = 0;
  scratch.picked_pass_ms = 0;
  scratch.picked_move_back_ms = 0;

  if (!table.valid) return PickedPlan{nullptr, NoPlanReason::no_table};
  if (key.kind != table.domain.kind) return PickedPlan{nullptr, NoPlanReason::wrong_batch_kind};

  if (table.domain.kind == BatchKind::fused_decode) {
    return pick_fused_decode_plan(table, key, scratch);
  }

  NoPlanReason reason = NoPlanReason::none;
  const PlanCell* cell = find_cell(table, key, &scratch.steps_taken, &reason);
  if (!cell) return PickedPlan{nullptr, reason};

  scratch.cell = cell;
  if (cell->survivors.size() == 1) {
    scratch.picked_survivor_index = 0;
    scratch.picked_total_ms = cell->survivors[0].price_hi;
    scratch.picked_move_out_ms = cell->survivors[0].move_out_hi_ms;
    scratch.picked_pass_ms = cell->survivors[0].pass_hi_ms;
    scratch.picked_move_back_ms = cell->survivors[0].move_back_hi_ms;
    return make_picked_plan(table, &cell->survivors[0].plan, cell->survivors[0].candidate_index);
  }

  if (!table.lookup_pricer.has_value() || !table.lookup_moves.has_value() || !table.lookup_chooser) {
    return PickedPlan{nullptr, NoPlanReason::no_table};
  }

  const BakedState& baked = table.baked;
  const PassPricer& pricer = *table.lookup_pricer;
  const MoveCost& moves = *table.lookup_moves;
  const PassRules& rules = baked.split_rules;

  for (size_t i = 0; i < cell->survivors.size(); ++i) {
    const CellSurvivor& s = cell->survivors[i];
    const size_t cidx = size_t(s.candidate_index);
    const QuotedCandidate* qptr =
        (table.has_quoted_candidates && cidx < table.candidates.size()) ? &table.candidates[cidx] : nullptr;
    const PrecomputedMove* pm = (cidx < table.plan_moves.size()) ? &table.plan_moves[cidx] : nullptr;
    const std::span<const interfaces::LayerPlacementInput> pre_in =
        (cidx < table.plan_layer_inputs.size())
            ? std::span<const interfaces::LayerPlacementInput>(table.plan_layer_inputs[cidx])
            : std::span<const interfaces::LayerPlacementInput>{};
    const std::string* pre_pkey = (cidx < table.plan_placement_ids.size()) ? &table.plan_placement_ids[cidx] : nullptr;
    const UnitPriceBreakdown b =
        price_detailed(baked, s.plan, key, pricer, moves, rules, false, qptr, &scratch.pricing,
                       &scratch.passes.passes, pm, pre_in, pre_pkey);
    const bool ok = b.total.ok && b.total.proven;
    scratch.evaluated.push_back(PickScratch::EvaluatedSurvivor{
        &s.plan, s.candidate_index, ok ? b.total.ms : 0.0, b.move_out_ms, b.pass_ms, b.move_back_ms, ok});
    scratch.priced_candidates.push_back(PricedCandidate{s.plan, b.total.ms, ok});
  }

  int chosen = -1;
  if (table.lookup_chooser == choose) {
    for (size_t i = 0; i < scratch.evaluated.size(); ++i) {
      const auto& ev = scratch.evaluated[i];
      if (!ev.ok || !(ev.total_ms >= 0) || !std::isfinite(ev.total_ms)) continue;
      if (chosen < 0 || ev.total_ms < scratch.evaluated[size_t(chosen)].total_ms ||
          (ev.total_ms == scratch.evaluated[size_t(chosen)].total_ms &&
           cell->survivors[i].candidate_index < cell->survivors[size_t(chosen)].candidate_index)) {
        chosen = int(i);
      }
    }
  } else {
    chosen = table.lookup_chooser(std::span<const PricedCandidate>(scratch.priced_candidates));
  }

  if (chosen < 0 || size_t(chosen) >= cell->survivors.size()) {
    return PickedPlan{nullptr, NoPlanReason::no_table};
  }
  scratch.picked_survivor_index = chosen;
  scratch.picked_total_ms = scratch.evaluated[size_t(chosen)].total_ms;
  scratch.picked_move_out_ms = scratch.evaluated[size_t(chosen)].move_out_ms;
  scratch.picked_pass_ms = scratch.evaluated[size_t(chosen)].pass_ms;
  scratch.picked_move_back_ms = scratch.evaluated[size_t(chosen)].move_back_ms;
  return make_picked_plan(table, &cell->survivors[size_t(chosen)].plan,
                          cell->survivors[size_t(chosen)].candidate_index);
}

}  // namespace flyx::plan
