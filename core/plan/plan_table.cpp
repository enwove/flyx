// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan table (2D offload): Design Revision 4 Section 5 — single-cell start with
// per-candidate monotone pieces, piece-by-piece priceability, noise-width
// survivor pruning, per-cell K(cell) from startup t_price ladder, and larger-
// span bisection (single); tableless zero-alloc exact pricing (fused_decode).
// See plan_table.h.
#include "core/plan/plan_table.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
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

double PlanDomain::t_price_at(int rows) const {
  if (t_price_ladder.empty()) return t_price_ms;
  std::vector<TPricePoint> pts;
  pts.reserve(t_price_ladder.size());
  for (const auto& p : t_price_ladder) {
    if (p.rows > 0 && std::isfinite(p.ms) && p.ms > 0.0) pts.push_back(p);
  }
  if (pts.empty()) return t_price_ms;
  std::sort(pts.begin(), pts.end(), [](const TPricePoint& a, const TPricePoint& b) {
    if (a.rows != b.rows) return a.rows < b.rows;
    return a.ms < b.ms;
  });
  // Deduplicate equal rows keeping conservative max, and enforce monotone running max.
  std::vector<TPricePoint> mono;
  mono.reserve(pts.size());
  double run_max = 0.0;
  for (const auto& p : pts) {
    if (!mono.empty() && mono.back().rows == p.rows) {
      mono.back().ms = std::max(mono.back().ms, p.ms);
      run_max = std::max(run_max, mono.back().ms);
      mono.back().ms = run_max;
    } else {
      run_max = std::max(run_max, p.ms);
      mono.push_back(TPricePoint{p.rows, run_max});
    }
  }
  const int r = std::max(1, rows);
  if (r <= mono.front().rows) return mono.front().ms;
  if (r >= mono.back().rows) {
    return mono.back().ms * (double(r) / double(mono.back().rows));
  }
  for (size_t i = 0; i + 1 < mono.size(); ++i) {
    if (mono[i].rows == r) return mono[i].ms;
    if (mono[i].rows < r && r <= mono[i + 1].rows) {
      if (mono[i + 1].rows == r) return mono[i + 1].ms;
      const double rule_a = mono[i + 1].ms;
      const double rule_b = mono[i].ms * (double(r) / double(mono[i].rows));
      return std::min(rule_a, rule_b);
    }
  }
  return mono.back().ms;
}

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
      k_histogram(o.k_histogram),
      k_1_slow_pricer_cells(o.k_1_slow_pricer_cells),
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
  k_histogram = o.k_histogram;
  k_1_slow_pricer_cells = o.k_1_slow_pricer_cells;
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
      domain(std::move(o.domain)),
      baked(std::move(o.baked)),
      seams(o.seams),
      reason(std::move(o.reason)),
      k_survivors(o.k_survivors),
      shortest_unit_ms(o.shortest_unit_ms),
      budget_ms(o.budget_ms),
      max_cell_survivors(o.max_cell_survivors),
      leaf_count(o.leaf_count),
      k_histogram(std::move(o.k_histogram)),
      k_1_slow_pricer_cells(o.k_1_slow_pricer_cells),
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
  domain = std::move(o.domain);
  baked = std::move(o.baked);
  seams = o.seams;
  reason = std::move(o.reason);
  k_survivors = o.k_survivors;
  shortest_unit_ms = o.shortest_unit_ms;
  budget_ms = o.budget_ms;
  max_cell_survivors = o.max_cell_survivors;
  leaf_count = o.leaf_count;
  k_histogram = std::move(o.k_histogram);
  k_1_slow_pricer_cells = o.k_1_slow_pricer_cells;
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

int r0_experts_from_baked(const BakedState& baked) {
  int r0 = 0;
  for (const auto& r : baked.residency) {
    if (r.resident_experts > 0) return r.resident_experts;
    r0 = r.resident_experts;
  }
  return r0;
}

int eff_plan_width(const OffloadPlan& plan, const PassRules& rules) {
  int w = plan.rows_per_pass;
  if (rules.max_rows > 0) w = std::min(w, rules.max_rows);
  if (rules.max_snap_lag > 0) w = std::min(w, rules.max_snap_lag);
  return w;
}

bool is_passwise_monotone_piece(int rlo, int rhi, int64_t clo, int64_t chi, const OffloadPlan& plan,
                                const PassRules& rules) {
  if (rlo == rhi && clo == chi) return true;
  const int w = eff_plan_width(plan, rules);
  if (w <= 0) return false;
  if (rules.align > 1 && clo < chi && (clo % rules.align) != (chi % rules.align)) {
    const int step_cap = (rules.base_chunk > 0) ? std::min(w, rules.base_chunk) : w;
    const bool single_pass_always =
        (rhi == 1) || (rules.fresh_last < 0 && int64_t(rules.align - 1) + int64_t(rhi) <= int64_t(step_cap));
    if (w > 1 && !single_pass_always) return false;
  }
  if (rules.fresh_last >= 0 && rlo < rhi) {
    const int step_cap = (rules.base_chunk > 0) ? std::min(w, rules.base_chunk) : w;
    if (rlo <= rules.fresh_last && rhi > rules.fresh_last) return false;
    const int long_start = std::max(rules.fresh_last + 1, std::max(1, step_cap) + 1);
    if (rlo < long_start && rhi >= long_start) return false;
    if (rhi >= long_start) {
      const int min_c = std::max(1, (step_cap + 1) / 2);
      const int max_c = std::max(1, step_cap);
      const int lo_k = (std::max(rlo, long_start) + max_c - 1) / max_c;
      const int hi_k = (rhi + max_c - 1) / max_c;
      if (lo_k < hi_k) {
        const int r_jump = lo_k * max_c + 1;
        if (r_jump > rlo && r_jump <= rhi) {
          const int prev_k = lo_k;
          const int next_k = lo_k + 1;
          const int prev_last = std::max(min_c, r_jump - 1 - (prev_k - 1) * max_c);
          const int next_last = std::max(min_c, (r_jump + next_k - 1) / next_k);
          if (next_last < prev_last || (r_jump - (next_k - 1) * min_c) < max_c) return false;
        }
      }
      if (rlo <= max_c + 1 && rhi >= max_c + 2 && max_c > min_c) return false;
    }
  }
  return true;
}

bool scope_subset(const std::vector<interfaces::WorkStage>& a, const std::vector<interfaces::WorkStage>& b) {
  for (const auto& sa : a) {
    if (sa.device == interfaces::WorkStage::Device::gpu && sa.stage_id == "kv_writeback" && sa.kernel.empty() &&
        !(sa.flops > 0)) {
      continue;
    }
    bool found = false;
    for (const auto& sb : b) {
      if (sa.device == sb.device && sa.precision == sb.precision && sa.kernel == sb.kernel &&
          sa.pinned_host == sb.pinned_host && sa.dims == sb.dims) {
        found = true;
        break;
      }
    }
    if (!found) return false;
  }
  return true;
}

bool piece_has_coverage_proof(int rlo, int rhi, int64_t clo, int64_t chi, int64_t domain_ctx_max,
                              const OffloadPlan& plan, const QuotedCandidate* quote, const PassRules& rules,
                              const PassPricer& pricer, const BakedState& baked,
                              std::vector<interfaces::LayerWork>& work_lo_buf,
                              std::vector<interfaces::LayerWork>& work_hi_buf,
                              std::vector<interfaces::WorkStage>& stage_pool) {
  if (rlo == rhi && clo == chi) return true;
  if (!is_passwise_monotone_piece(rlo, rhi, clo, chi, plan, rules)) return false;

  const PassList pass_lo = split_passes(make_single_key(rlo, clo), plan, rules);
  const PassList pass_hi = split_passes(make_single_key(rhi, chi), plan, rules);
  if (pass_lo.passes.empty() || pass_hi.passes.empty()) return false;
  if (pass_hi.passes.size() < pass_lo.passes.size()) return false;

  const TimeSource& ts = pricer.time_source();
  const int cpu_threads = baked.cpu_threads;

  auto check_stages_covered = [&](const std::vector<interfaces::LayerWork>& work, int c_lo, int c_hi, int p_r_lo,
                                  int p_r_hi) -> bool {
    using Device = interfaces::WorkStage::Device;
    for (const auto& lw : work) {
      for (const auto& st : lw.stages) {
        const double w = stage_work(st);
        if (st.device == Device::gpu || st.device == Device::cpu) {
          if (!(w > 0)) continue;
          if (st.device == Device::gpu && st.stage_id == "kv_writeback" && st.kernel.empty() && !(st.flops > 0)) {
            continue;
          }
          const KernelScope ks{st.kernel, st.dims, st.device, st.precision, cpu_threads};
          if (!ts.has_continuous_stage_coverage(ks, c_lo, c_hi, p_r_lo, p_r_hi)) return false;
        } else if (st.bytes > 0) {
          const HostMemoryClass mc = st.pinned_host ? HostMemoryClass::pinned : HostMemoryClass::pageable;
          if (!ts.has_transfer_coverage(st.device, mc)) return false;
        }
      }
    }
    return true;
  };

  auto check_same_scopes = [&](const std::vector<interfaces::LayerWork>& a,
                               const std::vector<interfaces::LayerWork>& b) -> bool {
    if (a.size() != b.size()) return false;
    for (size_t l = 0; l < a.size(); ++l) {
      if (!scope_subset(a[l].stages, b[l].stages) || !scope_subset(b[l].stages, a[l].stages)) return false;
    }
    return true;
  };

  // Pass 0: present in both lo and hi; rows grow from pass_lo[0].rows to pass_hi[0].rows,
  // context grows from pass_lo[0].context_pos to pass_hi[0].context_pos.
  const PassShape& p0_lo = pass_lo.passes.front();
  const PassShape& p0_hi = pass_hi.passes.front();
  if (p0_hi.rows < p0_lo.rows || p0_hi.context_pos < p0_lo.context_pos) return false;
  if (!pricer.build_single_pass_work(plan, p0_lo, quote, work_lo_buf, &stage_pool)) return false;
  if (!pricer.build_single_pass_work(plan, p0_hi, quote, work_hi_buf, &stage_pool)) return false;
  if (!check_same_scopes(work_lo_buf, work_hi_buf)) return false;
  const int p0_c_hi = int(std::min<int64_t>(p0_hi.context_pos, domain_ctx_max));
  if (!check_stages_covered(work_hi_buf, std::min(p0_lo.context_pos, p0_c_hi), p0_c_hi, p0_lo.rows, p0_hi.rows)) {
    return false;
  }

  // Tail pass (if multi-pass): checked independently from pass 0 (different row widths!).
  if (pass_hi.passes.size() > 1) {
    const PassShape& pt_hi = pass_hi.passes.back();
    const bool same_count = (pass_lo.passes.size() == pass_hi.passes.size());
    const int tail_r_lo = same_count ? std::min(pass_lo.passes.back().rows, pt_hi.rows) : pt_hi.rows;
    const int tail_r_hi = pt_hi.rows;
    const int tail_c_hi = int(std::min<int64_t>(pt_hi.context_pos, domain_ctx_max));
    const int tail_c_lo = std::min(
        tail_c_hi, same_count ? std::min(pass_lo.passes.back().context_pos, pt_hi.context_pos)
                              : std::min(p0_lo.context_pos, pt_hi.context_pos));
    if (!pricer.build_single_pass_work(plan, pt_hi, quote, work_hi_buf, &stage_pool)) return false;
    if (same_count) {
      if (!pricer.build_single_pass_work(plan, pass_lo.passes.back(), quote, work_lo_buf, &stage_pool)) return false;
      if (!check_same_scopes(work_lo_buf, work_hi_buf)) return false;
    }
    if (!check_stages_covered(work_hi_buf, tail_c_lo, tail_c_hi, tail_r_lo, tail_r_hi)) return false;
  }
  return true;
}

struct PointEval {
  bool ok = false;
  bool proven = false;
  double total_ms = 0;
  double move_out_ms = 0;
  double pass_ms = 0;
  double move_back_ms = 0;
  double noise_ms = 0;
  size_t max_ram_intervals = 0;
  size_t max_ram_stages_per_pass = 0;
  size_t one_time_upload_ram_stages = 0;
  bool ram_shared = true;
  std::string missing;
};

struct EvalKey {
  int cand = 0;
  int rows = 0;
  int64_t ctx = 0;
  bool operator==(const EvalKey&) const = default;
};

struct EvalKeyHash {
  size_t operator()(const EvalKey& k) const noexcept {
    uint64_t h = uint64_t(uint32_t(k.cand)) * 0x9e3779b97f4a7c15ull;
    h ^= uint64_t(uint32_t(k.rows)) * 0xbf58476d1ce4e5b9ull;
    h ^= uint64_t(k.ctx) * 0x94d049bb133111ebull;
    return size_t(h ^ (h >> 33));
  }
};

struct CandidatePieces {
  int eff_w = 1;
  bool has_stream_weights = false;
  bool has_measured_blocks = false;
  std::vector<int> nonperiodic_row_edges;  // sorted unique in [1, r_dom_max + 1]
  std::vector<int> periodic_residues;      // sorted unique in (1, eff_w)
  std::vector<int64_t> ctx_edges;          // sorted unique in [0, ctx_dom_max + 1]
};

enum class CandCellStatus { unpriceable, mixed, priceable };

struct CandCellResult {
  CandCellStatus status = CandCellStatus::unpriceable;
  int candidate_index = 0;
  double low_ms = 0;
  double move_out_lo_ms = 0;
  double pass_lo_ms = 0;
  double move_back_lo_ms = 0;
  double noise_lo_ms = 0;
  double high_ms = 0;
  double move_out_hi_ms = 0;
  double pass_hi_ms = 0;
  double move_back_hi_ms = 0;
  double noise_hi_ms = 0;
  size_t ram_cap_est = 0;
  bool ram_shared = true;
  std::string missing;
};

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

  // Precompute static per-candidate metadata ONCE.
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
    pm.move_out_noise_ms = m_out.ok ? m_out.noise_ms : 0.0;
    pm.move_back_noise_ms = m_back.ok ? m_back.noise_ms : 0.0;
    table.plan_moves[i] = pm;
  }

  // Fused decode: NO 2D table and NO (R, A) key (Sections 1 & 5).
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
        if (plans[i].rows_per_pass != r || w != r) continue;
        const OffloadPlan& fp = plans[i];
        const QuotedCandidate* qptr = quote_of(i);
        const bool is_stay =
            (fp.experts_per_layer == r0_exp) &&
            (!qptr || (qptr->evict_bytes == 0 && qptr->reload_bytes == 0 &&
                       qptr->return_evict_bytes.value_or(0) == 0 && qptr->return_reload_bytes.value_or(0) == 0));
        auto& bucket = is_stay ? stays : mv_list;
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
    const double fused_tp = domain.fused_t_price_ms > 0 ? domain.fused_t_price_ms : domain.t_price_at(r_dom_max);
    table.k_survivors =
        (fused_tp > 0 && table.budget_ms > 0) ? std::max(1, int(std::floor(table.budget_ms / fused_tp))) : 1;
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
    table.nodes.clear();
    table.leaf_count = 0;
    table.valid = true;
    return table;
  }

  // =========================================================================
  // Single-request 2D table build (Design Revision 4 Section 5):
  // 1. Start from ONE cell covering the whole domain (NO global edges!).
  // 2. Each candidate keeps its OWN monotone pieces (split_passes + layer_work
  //    + measured breakpoints of the series it reads).
  // 3. Piece-by-piece priceability; mixed priceability splits the cell.
  // 4. Survivors: low_c <= best_high, then drop c != best with
  //    best_high - low_c <= noise(best_high).
  // 5. Per-cell K(cell) = max(1, floor(0.01 * min_possible_price / t_price(hi))).
  // 6. Final when survivors.size() <= K(cell) or 1-point cell; else bisect larger span.
  // =========================================================================

  size_t max_stages_seen = 8;
  bool any_plan_cpu = false;
  for (const auto& p : plans) {
    if (p.cold_path != interfaces::ColdExpertPath::gpu_reads_ram) any_plan_cpu = true;
  }

  const int64_t ctx_dom_max = std::max<int64_t>(0, int64_t(domain.ctx_max) - 1);
  const int r_eff_max = int(std::min<int64_t>(r_dom_max, domain.ctx_max));

  PassPricerScratch build_scratch;
  build_scratch.reserve(1, table.scratch_n_layers, table.scratch_max_experts, 16, table.scratch_max_slots,
                        any_plan_cpu ? table.scratch_n_layers : 0);
  std::vector<PassShape> build_pass_buf;
  build_pass_buf.reserve(64);
  std::vector<interfaces::LayerWork> cov_lo_buf, cov_hi_buf;
  std::vector<interfaces::WorkStage> cov_stage_pool;

  // Compute each candidate's OWN branch points (NEVER unioned into global grid edges!).
  const TimeSource& ts = bound_pricer.time_source();
  const std::vector<int> expert_widths = bound_pricer.expert_touch_widths();
  std::vector<CandidatePieces> cand_pieces(plans.size());
  std::vector<int> diag_row_bps = {1, r_eff_max + 1};
  std::vector<int64_t> diag_ctx_bps = {0, ctx_dom_max + 1};

  {
    std::vector<interfaces::LayerWork> probe_lw;
    std::vector<interfaces::WorkStage> probe_pool;
    for (size_t i = 0; i < plans.size(); ++i) {
      CandidatePieces& cp = cand_pieces[i];
      cp.eff_w = std::max(1, eff_plan_width(plans[i], rules));
      cp.has_measured_blocks = bound_pricer.has_measured_blocks_for(table.plan_placement_ids[i]);
      for (const auto& li : table.plan_layer_inputs[i]) {
        if (li.stream_weights) {
          cp.has_stream_weights = true;
          break;
        }
      }

      cp.nonperiodic_row_edges.push_back(1);
      cp.nonperiodic_row_edges.push_back(r_eff_max + 1);
      cp.ctx_edges.push_back(0);
      cp.ctx_edges.push_back(ctx_dom_max + 1);

      // 1. Candidate's own split_passes non-monotone branch points.
      // Periodic pass-count wraps (k*w + 1) and periodic prefill_align multiples (k*align)
      // are handled analytically via exact first/last-period and alignment-residue dominance
      // inside eval_cand_on_cell rather than exploding the candidate into 2048x2048 pieces!
      if (rules.max_rows > 0 && rules.max_rows <= r_eff_max) {
        if (rules.max_rows > 1) cp.nonperiodic_row_edges.push_back(rules.max_rows);
        if (rules.max_rows + 1 <= r_eff_max) cp.nonperiodic_row_edges.push_back(rules.max_rows + 1);
      }
      if (cp.eff_w > 1) {
        cp.periodic_residues.push_back(1);
      }
      if (rules.fresh_last >= 0 || (rules.base_chunk > 0 && cp.eff_w > rules.base_chunk)) {
        const SplitPassBranchPoints sbp =
            split_passes_branch_points(r_eff_max, ctx_dom_max, plans[i].rows_per_pass, rules);
        for (int r : sbp.row_edges) {
          if (r <= 1 || r > r_eff_max) continue;
          if (diag_row_bps.size() < 256) diag_row_bps.push_back(r);
          // Only keep genuinely non-periodic / non-monotone jump edges (not pure k*w + 1 wraps).
          if (cp.eff_w <= 1 || ((r - 1) % cp.eff_w) != 0) {
            cp.nonperiodic_row_edges.push_back(r);
          }
        }
        if (rules.fresh_last >= 0) {
          for (int64_t c : {int64_t(rules.fresh_cut), int64_t(rules.fresh_cut) + 1, int64_t(rules.fresh_last),
                            int64_t(rules.fresh_last) + 1, int64_t(rules.fresh_last) + FLYX_MAX_ROWS + 1}) {
            if (c > 0 && c <= ctx_dom_max) {
              cp.ctx_edges.push_back(c);
              diag_ctx_bps.push_back(c);
            }
          }
        }
      }

      // 2. Model layer_work branch points for this candidate's placement.
      std::vector<int> model_rows;
      std::vector<int64_t> model_ctxs;
      bound_pricer.collect_branch_points(plans[i], quote_of(i), std::min(cp.eff_w, r_eff_max), ctx_dom_max,
                                         model_rows, model_ctxs);
      for (int r : model_rows) {
        if (r > 1 && r <= r_eff_max) diag_row_bps.push_back(r);
      }
      for (int64_t c : model_ctxs) {
        if (c > 0 && c <= ctx_dom_max) diag_ctx_bps.push_back(c);
      }
      for (int w : expert_widths) {
        if (w > 1 && w <= r_eff_max) model_rows.push_back(w);
      }

      // 3. Measured breakpoints ONLY of the TimeSource series this candidate reads.
      std::vector<int> probe_rows = {1, std::min(cp.eff_w, r_eff_max)};
      for (int r : model_rows) {
        if (r <= cp.eff_w) {
          probe_rows.push_back(r);
          if (r > 1) probe_rows.push_back(r - 1);
        }
      }
      for (int k : {8, 9, 16, 17, 31, 32}) {
        if (k <= std::min(cp.eff_w, r_eff_max)) probe_rows.push_back(k);
      }
      std::sort(probe_rows.begin(), probe_rows.end());
      probe_rows.erase(std::unique(probe_rows.begin(), probe_rows.end()), probe_rows.end());

      std::vector<int64_t> probe_ctxs = {0};
      if (ctx_dom_max > 0) probe_ctxs.push_back(ctx_dom_max);
      for (int64_t c : model_ctxs) {
        probe_ctxs.push_back(c);
        if (c > 0) probe_ctxs.push_back(c - 1);
      }
      std::sort(probe_ctxs.begin(), probe_ctxs.end());
      probe_ctxs.erase(std::unique(probe_ctxs.begin(), probe_ctxs.end()), probe_ctxs.end());

      std::vector<KernelScope> seen_scopes;
      const QuotedCandidate* qptr = quote_of(i);
      for (int pr : probe_rows) {
        for (int64_t pc : probe_ctxs) {
          if (int64_t(pr) + pc > int64_t(domain.ctx_max)) continue;
          const PassShape ps{int(pc), pr, pr <= FLYX_MAX_ROWS ? WorkPhase::decode : WorkPhase::prefill, {}};
          if (!bound_pricer.build_single_pass_work(plans[i], ps, qptr, probe_lw, &probe_pool)) continue;
          for (const auto& lw : probe_lw) {
            max_stages_seen = std::max(max_stages_seen, lw.stages.size());
            for (const auto& st : lw.stages) {
              if (st.device != interfaces::WorkStage::Device::gpu && st.device != interfaces::WorkStage::Device::cpu) {
                continue;
              }
              if (st.kernel.empty()) continue;
              const KernelScope ks{st.kernel, st.dims, st.device, st.precision, baked.cpu_threads};
              if (std::find(seen_scopes.begin(), seen_scopes.end(), ks) == seen_scopes.end()) {
                seen_scopes.push_back(ks);
              }
            }
          }
        }
      }
      std::vector<int> scope_rows;
      std::vector<int64_t> scope_ctxs;
      for (const auto& ks : seen_scopes) {
        ts.append_scope_breakpoints(ks, scope_rows, scope_ctxs);
      }

      auto add_row_bp = [&](int r) {
        if (r <= 1 || r > r_eff_max) return;
        if (r < cp.eff_w) {
          cp.periodic_residues.push_back(r);
        } else {
          cp.nonperiodic_row_edges.push_back(r);
        }
      };
      for (int r : model_rows) add_row_bp(r);
      for (int r : scope_rows) add_row_bp(r);
      for (int64_t c : model_ctxs) {
        if (c > 0 && c <= ctx_dom_max) cp.ctx_edges.push_back(c);
      }
      for (int64_t c : scope_ctxs) {
        if (c > 0 && c <= ctx_dom_max) cp.ctx_edges.push_back(c);
      }

      std::sort(cp.nonperiodic_row_edges.begin(), cp.nonperiodic_row_edges.end());
      cp.nonperiodic_row_edges.erase(std::unique(cp.nonperiodic_row_edges.begin(), cp.nonperiodic_row_edges.end()),
                                     cp.nonperiodic_row_edges.end());
      std::sort(cp.periodic_residues.begin(), cp.periodic_residues.end());
      cp.periodic_residues.erase(std::unique(cp.periodic_residues.begin(), cp.periodic_residues.end()),
                                 cp.periodic_residues.end());
      std::sort(cp.ctx_edges.begin(), cp.ctx_edges.end());
      cp.ctx_edges.erase(std::unique(cp.ctx_edges.begin(), cp.ctx_edges.end()), cp.ctx_edges.end());
    }
  }

  std::sort(diag_row_bps.begin(), diag_row_bps.end());
  diag_row_bps.erase(std::unique(diag_row_bps.begin(), diag_row_bps.end()), diag_row_bps.end());
  std::sort(diag_ctx_bps.begin(), diag_ctx_bps.end());
  diag_ctx_bps.erase(std::unique(diag_ctx_bps.begin(), diag_ctx_bps.end()), diag_ctx_bps.end());
  table.row_edges = std::move(diag_row_bps);
  table.ctx_edges = std::move(diag_ctx_bps);

  // Memoized exact single-point evaluator (shared corners across bisections hit cache).
  std::unordered_map<EvalKey, PointEval, EvalKeyHash> point_cache;
  point_cache.reserve(4096);
  std::vector<ValueBasis> bases_accum;

  auto eval_point = [&](size_t cidx, int r, int64_t c) -> const PointEval& {
    const EvalKey ek{int(cidx), r, c};
    auto it = point_cache.find(ek);
    if (it != point_cache.end()) return it->second;

    if (point_cache.size() >= 250000) point_cache.clear();
    PointEval ev;
    const QuotedCandidate* qptr = quote_of(cidx);
    const PrecomputedMove& pm = table.plan_moves[cidx];
    const WorkKey wk = make_single_key(r, c);
    const bool want_trace_bounds = domain.collect_trace && bases_accum.size() < 256;
    const UnitPriceBreakdown b =
        price_detailed(baked, plans[cidx], wk, bound_pricer, bound_moves, rules, want_trace_bounds, qptr,
                       &build_scratch, &build_pass_buf, &pm, table.plan_layer_inputs[cidx],
                       &table.plan_placement_ids[cidx]);
    if (b.total.ok && b.total.proven) {
      ev.ok = true;
      ev.proven = true;
      ev.total_ms = b.total.ms;
      ev.move_out_ms = b.move_out_ms;
      ev.pass_ms = b.pass_ms;
      ev.move_back_ms = b.move_back_ms;
      ev.noise_ms = b.total.noise_ms;
      ev.max_ram_intervals = build_scratch.schedule.last_max_ram_intervals;
      ev.max_ram_stages_per_pass = build_scratch.schedule.last_max_ram_stages_per_pass;
      ev.one_time_upload_ram_stages = build_scratch.schedule.last_one_time_upload_ram_stages;
      ev.ram_shared = build_scratch.schedule.last_ram_shared;
      if (domain.collect_trace && bases_accum.size() < 2048) {
        for (const auto& sb : b.bounds) {
          ValueBasis vb{sb.scope, sb.bound_from_samples};
          if (std::find(bases_accum.begin(), bases_accum.end(), vb) == bases_accum.end()) {
            bases_accum.push_back(std::move(vb));
          }
        }
      }
    } else {
      ev.ok = false;
      ev.proven = false;
      ev.missing = !b.total.ok ? b.total.missing : "unproven price (single-sample or estimate)";
    }
    return point_cache.emplace(ek, std::move(ev)).first->second;
  };

  // Deduplicate candidates whose layer inputs, move cost, and pass lists are
  // mathematically identical everywhere inside [r_lo, r_hi] x [c_lo, c_hi].
  auto same_cand_on_cell = [&](size_t a, size_t b, int r_hi) -> bool {
    if (table.plan_moves[a] != table.plan_moves[b]) return false;
    if (cand_pieces[a].has_measured_blocks || cand_pieces[b].has_measured_blocks) return false;
    if (table.plan_layer_inputs[a] != table.plan_layer_inputs[b]) return false;
    const int wa = cand_pieces[a].eff_w;
    const int wb = cand_pieces[b].eff_w;
    const bool both_single_pass =
        (r_hi == 1) ||
        (wa >= r_hi && wb >= r_hi &&
         (rules.align <= 1 || int64_t(rules.align - 1) + int64_t(r_hi) <= int64_t(std::min(wa, wb))) &&
         (rules.fresh_last < 0 || r_hi <= rules.fresh_last));
    if (wa != wb && !both_single_pass) return false;
    if (plans[a].order != plans[b].order && !both_single_pass &&
        (cand_pieces[a].has_stream_weights || cand_pieces[b].has_stream_weights)) {
      return false;
    }
    return true;
  };

  // Evaluate ONE candidate on a cell using its OWN monotone pieces (Section 5 steps 2-3).
  auto eval_cand_on_cell = [&](size_t cidx, int r_lo, int r_hi, int64_t c_lo, int64_t c_hi) -> CandCellResult {
    CandCellResult res;
    res.candidate_index = int(cidx);
    const CandidatePieces& cp = cand_pieces[cidx];

    if (r_lo == r_hi && c_lo == c_hi) {
      const PointEval& ev = eval_point(cidx, r_lo, c_lo);
      if (!ev.ok || !ev.proven) {
        res.status = CandCellStatus::unpriceable;
        res.missing = ev.missing;
        return res;
      }
      res.status = CandCellStatus::priceable;
      res.low_ms = res.high_ms = ev.total_ms;
      res.move_out_lo_ms = res.move_out_hi_ms = ev.move_out_ms;
      res.pass_lo_ms = res.pass_hi_ms = ev.pass_ms;
      res.move_back_lo_ms = res.move_back_hi_ms = ev.move_back_ms;
      res.noise_lo_ms = res.noise_hi_ms = ev.noise_ms;
      res.ram_shared = ev.ram_shared;
      res.ram_cap_est = ev.max_ram_intervals;
      return res;
    }

    // Build candidate's row piece cuts meeting [r_lo, r_hi].
    std::vector<int> r_cuts;
    r_cuts.reserve(32);
    r_cuts.push_back(r_lo);
    r_cuts.push_back(r_hi + 1);
    for (int e : cp.nonperiodic_row_edges) {
      if (e > r_lo && e <= r_hi) r_cuts.push_back(e);
    }
    for (int s : cp.periodic_residues) {
      if (s < 1 || s >= cp.eff_w) continue;
      const int k_first = (r_lo < s) ? 0 : ((r_lo - s) / cp.eff_w + 1);
      const int k_last = (r_hi < s) ? -1 : ((r_hi - s) / cp.eff_w);
      if (k_first > k_last) continue;
      if (k_last - k_first <= 2) {
        for (int k = k_first; k <= k_last; ++k) r_cuts.push_back(k * cp.eff_w + s);
      } else {
        // Exact residue dominance: first occurrence bounds min, last occurrence bounds max.
        r_cuts.push_back(k_first * cp.eff_w + s);
        r_cuts.push_back(k_last * cp.eff_w + s);
      }
    }
    std::sort(r_cuts.begin(), r_cuts.end());
    r_cuts.erase(std::unique(r_cuts.begin(), r_cuts.end()), r_cuts.end());

    // Build candidate's context piece cuts meeting [c_lo, c_hi].
    std::vector<int64_t> c_cuts;
    c_cuts.reserve(16);
    c_cuts.push_back(c_lo);
    c_cuts.push_back(c_hi + 1);
    for (int64_t ce : cp.ctx_edges) {
      if (ce > c_lo && ce <= c_hi) c_cuts.push_back(ce);
    }
    std::sort(c_cuts.begin(), c_cuts.end());
    c_cuts.erase(std::unique(c_cuts.begin(), c_cuts.end()), c_cuts.end());

    bool any_piece_ok = false;
    bool any_piece_bad = false;
    bool needs_split = false;
    double low_ms = std::numeric_limits<double>::infinity();
    double high_ms = -1.0;

    auto eval_residue_subpiece = [&](int pr_lo, int tr_hi, int64_t rc_lo, int64_t rc_hi) {
      const PointEval& ev_lo = eval_point(cidx, pr_lo, rc_lo);
      const PointEval& ev_hi = (pr_lo == tr_hi && rc_lo == rc_hi) ? ev_lo : eval_point(cidx, tr_hi, rc_hi);
      const bool piece_ok = ev_lo.ok && ev_lo.proven && ev_hi.ok && ev_hi.proven;
      if (piece_ok && (pr_lo < tr_hi || rc_lo < rc_hi)) {
        // Verify monotonicity and continuous stage/transfer coverage on this residue subpiece.
        if (ev_hi.total_ms + 1e-9 < ev_lo.total_ms) {
          needs_split = true;
        } else if (!piece_has_coverage_proof(pr_lo, tr_hi, rc_lo, rc_hi, domain.ctx_max, plans[cidx], quote_of(cidx),
                                             rules, bound_pricer, baked, cov_lo_buf, cov_hi_buf, cov_stage_pool)) {
          needs_split = true;
        }
      }
      if (piece_ok) {
        any_piece_ok = true;
        if (ev_lo.total_ms < low_ms) {
          low_ms = ev_lo.total_ms;
          res.move_out_lo_ms = ev_lo.move_out_ms;
          res.pass_lo_ms = ev_lo.pass_ms;
          res.move_back_lo_ms = ev_lo.move_back_ms;
          res.noise_lo_ms = ev_lo.noise_ms;
        }
        if (ev_hi.total_ms > high_ms) {
          high_ms = ev_hi.total_ms;
          res.move_out_hi_ms = ev_hi.move_out_ms;
          res.pass_hi_ms = ev_hi.pass_ms;
          res.move_back_hi_ms = ev_hi.move_back_ms;
          res.noise_hi_ms = ev_hi.noise_ms;
        }
        res.ram_shared = res.ram_shared && ev_lo.ram_shared && ev_hi.ram_shared;
        if (!ev_lo.ram_shared || !ev_hi.ram_shared) {
          const size_t obs = std::max(ev_lo.max_ram_intervals, ev_hi.max_ram_intervals);
          const size_t per_pass = std::max(ev_lo.max_ram_stages_per_pass, ev_hi.max_ram_stages_per_pass);
          const size_t upload = std::max(ev_lo.one_time_upload_ram_stages, ev_hi.one_time_upload_ram_stages);
          const size_t max_passes = size_t((int64_t(tr_hi) + cp.eff_w - 1) / cp.eff_w) + 2;
          const size_t total_ram_stages = upload + max_passes * per_pass;
          const size_t provable_cap = std::max({
              size_t(32),
              obs + 2 * per_pass + 16,
              2 * total_ram_stages + 32,
          });
          res.ram_cap_est = std::max(res.ram_cap_est, provable_cap);
        }
      } else {
        any_piece_bad = true;
        if (res.missing.empty()) {
          res.missing = (!ev_lo.ok || !ev_lo.proven) ? ev_lo.missing : ev_hi.missing;
        }
      }
    };

    const int align = std::max(1, rules.align);
    std::vector<int> align_residues;
    if (align > 1 && cp.eff_w > 1) {
      align_residues.reserve(10);
      auto add_res = [&](int m) {
        if (m >= 0 && m < align &&
            std::find(align_residues.begin(), align_residues.end(), m) == align_residues.end()) {
          align_residues.push_back(m);
        }
      };
      add_res(0);
      add_res(1);
      add_res(align - 1);
      for (int bp : {8, 9, 16, 17, 31, 32}) {
        if (bp < align) add_res(bp);
        const int m_sw = cp.eff_w - bp;
        if (m_sw > 0 && m_sw < align) add_res(m_sw);
      }
    }

    for (size_t ri = 0; ri + 1 < r_cuts.size(); ++ri) {
      const int pr_lo = r_cuts[ri];
      const int pr_hi = r_cuts[ri + 1] - 1;
      for (size_t ci = 0; ci + 1 < c_cuts.size(); ++ci) {
        const int64_t pc_lo = c_cuts[ci];
        const int64_t pc_hi = c_cuts[ci + 1] - 1;
        if (int64_t(pr_lo) + pc_lo > int64_t(domain.ctx_max)) continue;
        const int tr_hi = int(std::min<int64_t>(pr_hi, int64_t(domain.ctx_max) - pc_lo));
        const int64_t tc_hi = std::min<int64_t>(pc_hi, int64_t(domain.ctx_max) - int64_t(pr_lo));

        if (align <= 1 || cp.eff_w <= 1 || pc_lo == tc_hi) {
          eval_residue_subpiece(pr_lo, tr_hi, pc_lo, tc_hi);
        } else {
          // Group by alignment residue m = c % align: inside each residue class,
          // pass widths are identical and split_passes is strictly pass-wise monotone in c!
          int local_res[16];
          int n_res = 0;
          auto push_res = [&](int m) {
            if (m < 0 || m >= align) return;
            for (int j = 0; j < n_res; ++j) {
              if (local_res[j] == m) return;
            }
            if (n_res < 16) local_res[n_res++] = m;
          };
          push_res(int(pc_lo % align));
          push_res(int(tc_hi % align));
          for (int m : align_residues) push_res(m);
          for (int j = 0; j < n_res; ++j) {
            const int m = local_res[j];
            const int64_t rem_lo = pc_lo % align;
            const int64_t c_lo_m = pc_lo + ((m - rem_lo + align) % align);
            if (c_lo_m > tc_hi) continue;
            const int64_t rem_hi = tc_hi % align;
            const int64_t c_hi_m = tc_hi - ((rem_hi - m + align) % align);
            if (c_hi_m < c_lo_m) continue;
            eval_residue_subpiece(pr_lo, tr_hi, c_lo_m, c_hi_m);
          }
        }
      }
    }

    if (!any_piece_ok) {
      res.status = CandCellStatus::unpriceable;
    } else if (any_piece_bad || needs_split) {
      res.status = CandCellStatus::mixed;
      res.low_ms = low_ms;
      res.high_ms = high_ms;
    } else {
      res.status = CandCellStatus::priceable;
      res.low_ms = low_ms;
      res.high_ms = high_ms;
    }
    return res;
  };

  // Compute shortest unit price at (r=1, c=0) for summary telemetry.
  {
    double best_1 = std::numeric_limits<double>::infinity();
    for (size_t i = 0; i < plans.size(); ++i) {
      const PointEval& ev = eval_point(i, 1, 0);
      if (ev.ok && ev.proven && ev.total_ms < best_1) best_1 = ev.total_ms;
    }
    if (std::isfinite(best_1)) {
      table.shortest_unit_ms = best_1;
      table.budget_ms = 0.01 * best_1;
    }
  }

  std::string fatal_refusal;
  std::map<int, size_t> k_hist_map;

  auto push_leaf = [&](PlanCell cell) -> int {
    if (!cell.unreachable) {
      ++table.leaf_count;
      table.max_cell_survivors = std::max(table.max_cell_survivors, cell.survivors.size());
      ++k_hist_map[cell.k_budget];
      if (cell.k_budget == 1 && cell.t_price_ms > 0.0 && cell.budget_ms > 0.0 && cell.t_price_ms > cell.budget_ms) {
        ++table.k_1_slow_pricer_cells;
      }
      table.k_survivors = std::max(table.k_survivors, cell.k_budget);
      if (cell.survivors.size() > 1) {
        for (const auto& s : cell.survivors) {
          const int w = std::max(1, eff_plan_width(s.plan, rules));
          const size_t p_cnt = size_t((int64_t(cell.rows_hi) + w - 1) / w) + 2;
          table.scratch_max_passes = std::max(table.scratch_max_passes, p_cnt);
        }
      }
    }
    PlanTable::Node nd;
    nd.leaf = true;
    nd.cell = std::move(cell);
    const int idx = int(table.nodes.size());
    table.nodes.push_back(std::move(nd));
    return idx;
  };

  // Recursive Section 5 cell builder starting from ONE cell covering the whole domain.
  std::function<int(int, int, int64_t, int64_t, const std::vector<size_t>&)> build_cell =
      [&](int r_lo, int r_hi, int64_t c_lo, int64_t c_hi, const std::vector<size_t>& pool) -> int {
    if (!fatal_refusal.empty()) return -1;
    if (int64_t(r_lo) + c_lo > int64_t(domain.ctx_max)) {
      PlanCell cell;
      cell.rows_lo = r_lo;
      cell.rows_hi = r_hi;
      cell.ctx_lo = c_lo;
      cell.ctx_hi = c_hi;
      cell.unreachable = true;
      return push_leaf(std::move(cell));
    }

    // Tighten to the feasible rectangle enclosing the in-domain portion of this cell.
    const int eff_r_hi = int(std::min<int64_t>(r_hi, int64_t(domain.ctx_max) - c_lo));
    const int64_t eff_c_hi = std::min<int64_t>(c_hi, int64_t(domain.ctx_max) - int64_t(r_lo));
    const bool is_one_point = (r_lo == eff_r_hi && c_lo == eff_c_hi);

    // Deduplicate candidates whose layer inputs, move cost, and pass lists are identical on this cell.
    std::vector<size_t> active;
    active.reserve(pool.size());
    std::vector<CellDropped> dropped;
    for (size_t idx : pool) {
      bool dup = false;
      for (size_t kept : active) {
        if (same_cand_on_cell(kept, idx, eff_r_hi)) {
          dup = true;
          if (domain.collect_trace) {
            dropped.push_back(CellDropped{plans[idx], 0.0, 0.0, "identical_on_cell"});
          }
          break;
        }
      }
      if (!dup) active.push_back(idx);
    }

    std::vector<CandCellResult> priceable;
    priceable.reserve(active.size());
    std::vector<size_t> next_pool;
    next_pool.reserve(active.size());
    bool any_mixed = false;
    std::string first_missing;

    for (size_t idx : active) {
      CandCellResult cr = eval_cand_on_cell(idx, r_lo, eff_r_hi, c_lo, eff_c_hi);
      if (cr.status == CandCellStatus::priceable) {
        priceable.push_back(std::move(cr));
        next_pool.push_back(idx);
      } else if (cr.status == CandCellStatus::mixed) {
        any_mixed = true;
        next_pool.push_back(idx);
        if (first_missing.empty() && !cr.missing.empty()) first_missing = cr.missing;
      } else {
        if (first_missing.empty() && !cr.missing.empty()) first_missing = cr.missing;
        if (domain.collect_trace) {
          dropped.push_back(CellDropped{plans[idx], 0.0, 0.0, cr.missing.empty() ? "unpriceable" : cr.missing});
        }
      }
    }

    if (priceable.empty() && !any_mixed) {
      fatal_refusal = first_missing.empty() ? "no priceable candidate in a cell" : first_missing;
      return -1;
    }

    auto bisect_cell = [&](const std::vector<size_t>& child_pool) -> int {
      const int64_t r_span = int64_t(eff_r_hi) - int64_t(r_lo);
      const int64_t c_span = eff_c_hi - c_lo;
      if (r_span >= c_span && r_span > 0) {
        const int mid_r = r_lo + int(r_span / 2);
        const int left = build_cell(r_lo, mid_r, c_lo, eff_c_hi, child_pool);
        if (!fatal_refusal.empty()) return -1;
        const int right = build_cell(mid_r + 1, eff_r_hi, c_lo, eff_c_hi, child_pool);
        if (!fatal_refusal.empty()) return -1;
        PlanTable::Node nd;
        nd.leaf = false;
        nd.rows_axis = true;
        nd.split = mid_r;
        nd.left = left;
        nd.right = right;
        const int id = int(table.nodes.size());
        table.nodes.push_back(std::move(nd));
        return id;
      }
      const int64_t mid_c = c_lo + c_span / 2;
      const int left = build_cell(r_lo, eff_r_hi, c_lo, mid_c, child_pool);
      if (!fatal_refusal.empty()) return -1;
      const int right = build_cell(r_lo, eff_r_hi, mid_c + 1, eff_c_hi, child_pool);
      if (!fatal_refusal.empty()) return -1;
      PlanTable::Node nd;
      nd.leaf = false;
      nd.rows_axis = false;
      nd.split = mid_c;
      nd.left = left;
      nd.right = right;
      const int id = int(table.nodes.size());
      table.nodes.push_back(std::move(nd));
      return id;
    };

    // Section 5 step 2: A candidate priceable on some pieces and not others splits the cell.
    if (any_mixed && !is_one_point) {
      return bisect_cell(next_pool);
    }
    if (priceable.empty()) {
      fatal_refusal = first_missing.empty() ? "no priceable candidate in a cell" : first_missing;
      return -1;
    }

    // 1-point cell: exact prices, ties go to candidate order (or custom chooser).
    if (is_one_point) {
      std::vector<PricedCandidate> pcs;
      pcs.reserve(priceable.size());
      for (const auto& cr : priceable) {
        pcs.push_back(PricedCandidate{plans[size_t(cr.candidate_index)], cr.high_ms, true});
      }
      int best_pos = -1;
      if (chooser == choose) {
        for (size_t k = 0; k < priceable.size(); ++k) {
          if (best_pos < 0 || priceable[k].high_ms < priceable[size_t(best_pos)].high_ms ||
              (priceable[k].high_ms == priceable[size_t(best_pos)].high_ms &&
               priceable[k].candidate_index < priceable[size_t(best_pos)].candidate_index)) {
            best_pos = int(k);
          }
        }
      } else {
        best_pos = chooser(std::span<const PricedCandidate>(pcs));
      }
      if (best_pos < 0 || size_t(best_pos) >= priceable.size()) {
        fatal_refusal = "chooser returned no winner on 1-point cell";
        return -1;
      }
      const auto& win = priceable[size_t(best_pos)];
      const double min_p = win.low_ms;
      const double b_cell = 0.01 * min_p;
      const double tp_cell = domain.t_price_at(eff_r_hi);
      const int k_cell = (tp_cell > 0.0 && b_cell > 0.0) ? std::max(1, int(std::floor(b_cell / tp_cell))) : 1;

      PlanCell cell;
      cell.rows_lo = r_lo;
      cell.rows_hi = eff_r_hi;
      cell.ctx_lo = c_lo;
      cell.ctx_hi = eff_c_hi;
      cell.best_hi = win.high_ms;
      cell.best_hi_noise_ms = win.noise_hi_ms;
      cell.k_budget = k_cell;
      cell.budget_ms = b_cell;
      cell.t_price_ms = tp_cell;
      cell.plan = plans[size_t(win.candidate_index)];
      cell.price = win.high_ms;
      cell.move_out_ms = win.move_out_hi_ms;
      cell.pass_ms = win.pass_hi_ms;
      cell.move_back_ms = win.move_back_hi_ms;
      cell.noise_ms = win.noise_hi_ms;
      cell.survivors.push_back(CellSurvivor{
          plans[size_t(win.candidate_index)], win.candidate_index, win.low_ms, win.move_out_lo_ms, win.pass_lo_ms,
          win.move_back_lo_ms, win.noise_lo_ms, win.high_ms, win.move_out_hi_ms, win.pass_hi_ms, win.move_back_hi_ms,
          win.noise_hi_ms});

      double ru_hi = -1.0, ru_lo = -1.0;
      for (size_t k = 0; k < priceable.size(); ++k) {
        if (int(k) == best_pos) continue;
        if (ru_hi < 0.0 || priceable[k].high_ms < ru_hi) {
          ru_hi = priceable[k].high_ms;
          ru_lo = priceable[k].low_ms;
        }
        if (domain.collect_trace) {
          dropped.push_back(CellDropped{plans[size_t(priceable[k].candidate_index)], priceable[k].low_ms, win.high_ms,
                                        "exact_1pt_higher_price"});
        }
      }
      cell.runner_up_hi = ru_hi;
      cell.runner_up_lo = ru_lo;
      if (domain.collect_trace) cell.dropped = std::move(dropped);
      return push_leaf(std::move(cell));
    }

    // Section 5 step 3: best = lowest high_c (ties by candidate order).
    size_t best_pos = 0;
    double min_possible_price = priceable[0].low_ms;
    for (size_t k = 1; k < priceable.size(); ++k) {
      min_possible_price = std::min(min_possible_price, priceable[k].low_ms);
      if (priceable[k].high_ms < priceable[best_pos].high_ms ||
          (priceable[k].high_ms == priceable[best_pos].high_ms &&
           priceable[k].candidate_index < priceable[best_pos].candidate_index)) {
        best_pos = k;
      }
    }
    const double best_high = priceable[best_pos].high_ms;
    const double best_high_noise = std::max(0.0, priceable[best_pos].noise_hi_ms);
    const int best_cidx = priceable[best_pos].candidate_index;

    // Step 3 & Step 4: keep low_c <= best_high, then drop c != best with
    // best_high - low_c <= noise(best_high).
    std::vector<const CandCellResult*> kept;
    kept.reserve(priceable.size());
    double ru_hi = -1.0, ru_lo = -1.0;
    for (size_t k = 0; k < priceable.size(); ++k) {
      const auto& cr = priceable[k];
      if (cr.candidate_index == best_cidx) {
        kept.push_back(&cr);
        continue;
      }
      if (ru_hi < 0.0 || cr.high_ms < ru_hi) {
        ru_hi = cr.high_ms;
        ru_lo = cr.low_ms;
      }
      if (cr.low_ms > best_high + 1e-12) {
        if (domain.collect_trace) {
          dropped.push_back(CellDropped{plans[size_t(cr.candidate_index)], cr.low_ms, best_high, "low_exceeds_best_hi"});
        }
        continue;
      }
      const double max_beat = best_high - cr.low_ms;
      const bool drop_by_noise =
          (best_high_noise > 0.0)
              ? (max_beat <= best_high_noise + 1e-12)
              : (max_beat < -1e-12 || (max_beat <= 1e-12 && cr.candidate_index > best_cidx));
      if (drop_by_noise) {
        if (domain.collect_trace) {
          dropped.push_back(CellDropped{plans[size_t(cr.candidate_index)], cr.low_ms, best_high, "within_noise_width"});
        }
        continue;
      }
      kept.push_back(&cr);
    }

    // Order survivors by (low_c, candidate_index).
    std::sort(kept.begin(), kept.end(), [](const CandCellResult* a, const CandCellResult* b) {
      if (a->low_ms != b->low_ms) return a->low_ms < b->low_ms;
      return a->candidate_index < b->candidate_index;
    });

    // Section 5 step 5: per-cell K(cell) = max(1, floor(0.01 * min_possible_price / t_price(hi))).
    const double budget_cell = 0.01 * min_possible_price;
    const double t_price_cell = domain.t_price_at(eff_r_hi);
    const int k_cell =
        (t_price_cell > 0.0 && budget_cell > 0.0) ? std::max(1, int(std::floor(budget_cell / t_price_cell))) : 1;

    // Check lookup RAM-interval cap for multi-survivor cells (zero-alloc guarantee).
    size_t cell_ram_cap = 32;
    bool ram_over_cap = false;
    if (kept.size() > 1) {
      for (const auto* cr : kept) {
        if (!cr->ram_shared) {
          cell_ram_cap = std::max(cell_ram_cap, cr->ram_cap_est);
          if (cr->ram_cap_est > PlanTable::kMaxLookupRamIntervals) ram_over_cap = true;
        }
      }
    }

    if (kept.size() <= size_t(k_cell) && !ram_over_cap) {
      if (kept.size() > 1) {
        table.required_ram_interval_cap =
            std::min(PlanTable::kMaxLookupRamIntervals, std::max(table.required_ram_interval_cap, cell_ram_cap));
      }
      PlanCell cell;
      cell.rows_lo = r_lo;
      cell.rows_hi = eff_r_hi;
      cell.ctx_lo = c_lo;
      cell.ctx_hi = eff_c_hi;
      cell.best_hi = best_high;
      cell.best_hi_noise_ms = best_high_noise;
      cell.k_budget = k_cell;
      cell.budget_ms = budget_cell;
      cell.t_price_ms = t_price_cell;
      cell.survivors.reserve(kept.size());
      for (const auto* cr : kept) {
        cell.survivors.push_back(CellSurvivor{
            plans[size_t(cr->candidate_index)], cr->candidate_index, cr->low_ms, cr->move_out_lo_ms, cr->pass_lo_ms,
            cr->move_back_lo_ms, cr->noise_lo_ms, cr->high_ms, cr->move_out_hi_ms, cr->pass_hi_ms, cr->move_back_hi_ms,
            cr->noise_hi_ms});
      }
      cell.plan = cell.survivors[0].plan;
      cell.price = cell.survivors[0].price_hi;
      cell.move_out_ms = cell.survivors[0].move_out_hi_ms;
      cell.pass_ms = cell.survivors[0].pass_hi_ms;
      cell.move_back_ms = cell.survivors[0].move_back_hi_ms;
      cell.noise_ms = cell.survivors[0].noise_hi_ms;
      cell.runner_up_hi = ru_hi;
      cell.runner_up_lo = ru_lo;
      if (domain.collect_trace) cell.dropped = std::move(dropped);
      return push_leaf(std::move(cell));
    }

    // Section 5 step 6: bisect on the axis with larger span, passing ONLY surviving candidates.
    std::vector<size_t> surv_pool;
    surv_pool.reserve(kept.size());
    for (const auto* cr : kept) surv_pool.push_back(size_t(cr->candidate_index));
    std::sort(surv_pool.begin(), surv_pool.end());
    return bisect_cell(surv_pool);
  };

  std::vector<size_t> root_pool(plans.size());
  for (size_t i = 0; i < plans.size(); ++i) root_pool[i] = i;

  const int root = build_cell(1, r_eff_max, 0, ctx_dom_max, root_pool);
  if (!fatal_refusal.empty() || root < 0) {
    return refuse(fatal_refusal.empty() ? "plan table build failed" : fatal_refusal);
  }

  table.k_histogram.reserve(k_hist_map.size());
  for (const auto& [kv, cnt] : k_hist_map) {
    table.k_histogram.emplace_back(kv, cnt);
  }
  table.scratch_max_stages_per_layer = std::max<size_t>(max_stages_seen, 16);
  table.scratch_max_work_passes = 1;
  table.scratch_max_cpu_stages = any_plan_cpu ? table.scratch_n_layers : 0;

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
    table.value_bases = std::move(bases_accum);
  }

  table.valid = true;
  return table;
}

PickedPlan make_picked_plan(const PlanTable& table, const OffloadPlan* plan_ptr, int candidate_index) {
  PickedPlan out;
  out.plan = plan_ptr;
  out.no_plan = NoPlanReason::none;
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
    return PickScratch::EvaluatedSurvivor{&entry.plan,  entry.source_candidate_index, ok ? b.total.ms : 0.0,
                                          b.move_out_ms, b.pass_ms,                    b.move_back_ms,
                                          ok ? b.total.noise_ms : 0.0,                 ok};
  };

  double best_stay_ms = std::numeric_limits<double>::infinity();
  for (const auto& entry : stays) {
    const auto ev = eval_entry(entry);
    scratch.evaluated.push_back(ev);
    scratch.priced_candidates.push_back(PricedCandidate{entry.plan, ev.total_ms, ev.ok});
    if (ev.ok && ev.total_ms >= 0 && std::isfinite(ev.total_ms)) {
      best_stay_ms = std::min(best_stay_ms, ev.total_ms);
    }
  }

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
  scratch.picked_noise_ms = scratch.evaluated[size_t(chosen)].noise_ms;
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
  scratch.picked_noise_ms = 0;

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
    scratch.picked_noise_ms = cell->survivors[0].noise_hi_ms;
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
        &s.plan, s.candidate_index, ok ? b.total.ms : 0.0, b.move_out_ms, b.pass_ms, b.move_back_ms,
        ok ? b.total.noise_ms : 0.0, ok});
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
  scratch.picked_noise_ms = scratch.evaluated[size_t(chosen)].noise_ms;
  return make_picked_plan(table, &cell->survivors[size_t(chosen)].plan,
                          cell->survivors[size_t(chosen)].candidate_index);
}

}  // namespace flyx::plan
