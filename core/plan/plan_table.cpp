// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan table (2D offload): K-survivor cell closure + bisection. See plan_table.h.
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
    case NoPlanReason::attention_work_out_of_range:
      return "attention_work_out_of_range";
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
      row_edges(o.row_edges),
      ctx_edges(o.ctx_edges),
      series(o.series),
      value_bases(o.value_bases),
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
  row_edges = o.row_edges;
  ctx_edges = o.ctx_edges;
  series = o.series;
  value_bases = o.value_bases;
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
      row_edges(std::move(o.row_edges)),
      ctx_edges(std::move(o.ctx_edges)),
      series(std::move(o.series)),
      value_bases(std::move(o.value_bases)),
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
  row_edges = std::move(o.row_edges);
  ctx_edges = std::move(o.ctx_edges);
  series = std::move(o.series);
  value_bases = std::move(o.value_bases);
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
};

WorkKey corner_key(BatchKind kind, int rows, int64_t second_axis) {
  WorkKey k;
  k.kind = kind;
  k.rows = rows;
  if (kind == BatchKind::single) {
    k.context_length = second_axis;
    k.attention_work = double(rows) * double(second_axis) + double(rows) * double(rows + 1) / 2.0;
  } else {
    k.context_length = 0;
    k.attention_work = double(second_axis);
  }
  return k;
}

int r0_experts_from_baked(const BakedState& baked) {
  for (size_t l = 0; l < baked.residency.size(); ++l) {
    const int st_exp = l < baked.layer_static.size() ? baked.layer_static[l].experts : 0;
    if (st_exp > 0) return std::max(0, baked.residency[l].resident_experts);
  }
  return 0;
}

std::optional<PlanTable> build_with_source(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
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

  const int r_dom_max = domain.kind == BatchKind::fused_decode ? std::min(domain.rows_max, FLYX_MAX_ROWS) : domain.rows_max;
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

  table.lookup_pricer.emplace(pricer);
  table.lookup_pricer->rebind_baked(table.baked);
  table.lookup_moves.emplace(moves);
  table.lookup_moves->rebind(table.lookup_pricer->time_source());
  table.lookup_chooser = chooser;

  const BakedState& baked = table.baked;
  const PassPricer& bound_pricer = *table.lookup_pricer;
  const MoveCost& bound_moves = *table.lookup_moves;
  const PassRules rules = baked.split_rules;

  // Precompute layer placement inputs per candidate for corner deduplication.
  const int n_layers = int(std::max(baked.residency.size(), baked.layer_static.size()));
  std::vector<std::vector<interfaces::LayerPlacementInput>> plan_layer_inputs(plans.size());
  for (size_t i = 0; i < plans.size(); ++i) {
    plan_layer_inputs[i].reserve(size_t(n_layers));
    for (int l = 0; l < n_layers; ++l) {
      plan_layer_inputs[i].push_back(layer_inputs_for(plans[i], baked, l));
    }
  }

  // Shortest unit's priced time (a 1-row round at context 0 under R0) sets
  // the 1% lookup budget -> K = max(1, floor(budget / t_price)).
  {
    OffloadPlan r0_plan;
    r0_plan.experts_per_layer = r0_experts_from_baked(baked);
    r0_plan.rows_per_pass = 1;
    r0_plan.cold_path = plans.front().cold_path;
    const WorkKey shortest_key =
        domain.kind == BatchKind::single ? corner_key(BatchKind::single, 1, 0) : corner_key(BatchKind::fused_decode, 1, 1);
    const UnitPriceBreakdown r0_bd =
        price_detailed(baked, r0_plan, shortest_key, bound_pricer, bound_moves, rules, false);
    double shortest_ms = (r0_bd.total.ok && r0_bd.total.proven) ? r0_bd.total.ms : -1.0;
    if (!(shortest_ms > 0)) {
      for (const auto& p : plans) {
        const UnitPriceBreakdown b =
            price_detailed(baked, p, shortest_key, bound_pricer, bound_moves, rules, false);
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

  // Initial cell edges (Section 5): measured breakpoints + split_passes rule edges.
  std::vector<int> row_edges = {1, r_dom_max + 1};
  std::vector<int64_t> ctx_edges;
  const std::vector<SeriesBreakpoint> bps = bound_pricer.breakpoints();
  if (domain.kind == BatchKind::fused_decode) {
    // One row edge per integer 1..min(rows_max, FLYX_MAX_ROWS) keeps R constant inside every cell.
    for (int r = 1; r <= r_dom_max + 1; ++r) row_edges.push_back(r);
    const int64_t a_max = int64_t(r_dom_max) * int64_t(domain.ctx_max);
    ctx_edges.push_back(1);
    ctx_edges.push_back(a_max + 1);
    for (int r = 1; r <= r_dom_max; ++r) {
      ctx_edges.push_back(int64_t(r));
      ctx_edges.push_back(int64_t(r) * int64_t(domain.ctx_max) + 1);
    }
    for (const auto& bp : bps) {
      if (bp.is_rows) {
        if (bp.fixed_context_pos >= 0 && bp.fixed_context_pos <= domain.ctx_max) {
          for (int r = 1; r <= r_dom_max; ++r) {
            const int64_t a = int64_t(r) * int64_t(bp.fixed_context_pos) + int64_t(r) * (r + 1) / 2;
            ctx_edges.push_back(a);
            ctx_edges.push_back(a + 1);
          }
        }
      } else {
        for (int cl : bp.context_lengths) {
          if (cl >= 0 && cl <= domain.ctx_max) {
            for (int r = 1; r <= r_dom_max; ++r) {
              const int64_t a = int64_t(r) * int64_t(cl) + int64_t(r) * (r + 1) / 2;
              ctx_edges.push_back(a);
              ctx_edges.push_back(a + 1);
            }
          }
        }
      }
    }
  } else {
    ctx_edges = {0, int64_t(domain.ctx_max)};
    for (const auto& bp : bps) {
      if (bp.is_rows) {
        if (bp.fixed_context_pos >= 0 && bp.fixed_context_pos < domain.ctx_max) {
          ctx_edges.push_back(int64_t(bp.fixed_context_pos));
          ctx_edges.push_back(int64_t(bp.fixed_context_pos) + 1);
        }
        for (int r : bp.rows) {
          if (r >= 1 && r <= r_dom_max) row_edges.push_back(r);
        }
      } else {
        if (bp.fixed_rows >= 1 && bp.fixed_rows <= r_dom_max) {
          row_edges.push_back(bp.fixed_rows);
          if (bp.fixed_rows + 1 <= r_dom_max + 1) row_edges.push_back(bp.fixed_rows + 1);
        }
        for (int cl : bp.context_lengths) {
          if (cl >= 0 && cl < domain.ctx_max) {
            ctx_edges.push_back(int64_t(cl));
            ctx_edges.push_back(int64_t(cl) + 1);
          }
        }
      }
    }
    // split_passes non-tail rule boundaries.
    if (rules.max_rows > 0 && rules.max_rows <= r_dom_max) {
      row_edges.push_back(rules.max_rows);
      row_edges.push_back(rules.max_rows + 1);
    }
    if (rules.base_chunk > FLYX_MAX_ROWS) {
      for (const auto& p : plans) {
        const int w_eff = rules.max_rows > 0 ? std::min(p.rows_per_pass, rules.max_rows) : p.rows_per_pass;
        if (w_eff <= rules.base_chunk || w_eff <= 0) continue;
        // Class-K merges tail into non-tail passes when remainder crosses FLYX_MAX_ROWS.
        for (int base_sum = rules.base_chunk; base_sum < w_eff && base_sum <= r_dom_max; base_sum += rules.base_chunk) {
          for (int k = 0; k * w_eff + base_sum + FLYX_MAX_ROWS + 1 <= r_dom_max + 1; ++k) {
            const int r_edge = k * w_eff + base_sum + FLYX_MAX_ROWS + 1;
            if (r_edge >= 1 && r_edge <= r_dom_max + 1) row_edges.push_back(r_edge);
            if (k > 1024) break;
          }
        }
      }
    }
    if (rules.align > 1 && domain.ctx_max / rules.align <= 2048) {
      for (int c = 0; c <= domain.ctx_max; c += rules.align) ctx_edges.push_back(int64_t(c));
    }
    if (rules.fresh_cut > 0 && rules.fresh_cut <= domain.ctx_max) {
      ctx_edges.push_back(int64_t(rules.fresh_cut));
      ctx_edges.push_back(int64_t(rules.fresh_cut) + 1);
    }
    if (rules.fresh_last >= 0) {
      ctx_edges.push_back(int64_t(rules.fresh_last));
      ctx_edges.push_back(int64_t(rules.fresh_last) + FLYX_MAX_ROWS + 1);
    }
    if (rules.max_snap_lag > 0 && rules.max_snap_lag <= domain.ctx_max) {
      ctx_edges.push_back(int64_t(rules.max_snap_lag));
      ctx_edges.push_back(int64_t(rules.max_snap_lag) + 1);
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
  if (domain.kind == BatchKind::single) {
    ctx_edges = norm_i64(std::move(ctx_edges), 0, int64_t(domain.ctx_max));
  } else {
    const int64_t a_max = int64_t(r_dom_max) * int64_t(domain.ctx_max);
    ctx_edges = norm_i64(std::move(ctx_edges), 1, a_max + 1);
  }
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

  auto price_corner = [&](int rows, int64_t second_axis, CornerEval* corner) {
    corner->priced.assign(plans.size(), PricedCandidate{});
    corner->move_out.assign(plans.size(), 0);
    corner->pass_ms.assign(plans.size(), 0);
    corner->move_back.assign(plans.size(), 0);
    corner->missing.assign(plans.size(), {});
    corner->provenance_ok.assign(plans.size(), false);
    const WorkKey key = corner_key(domain.kind, rows, second_axis);
    for (size_t i = 0; i < plans.size(); ++i) {
      const UnitPriceBreakdown b =
          price_detailed(baked, plans[i], key, bound_pricer, bound_moves, rules, domain.collect_trace);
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
      if (domain.collect_trace) {
        for (const auto& bound : b.bounds) {
          bases.emplace_back(bound.scope.empty() ? bound.kernel : bound.scope, bound.bound_from_samples);
        }
      }
    }
  };

  std::function<int(int, int, int64_t, int64_t)> refine = [&](int rlo, int rhi, int64_t clo, int64_t chi) -> int {
    // Completely unreachable cells (outside c + r <= ctx_max or [R, R * ctx_max])
    // never receive valid keys; prune without failing the build.
    if (domain.kind == BatchKind::single && int64_t(rlo) + clo > int64_t(domain.ctx_max)) {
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
    if (domain.kind == BatchKind::fused_decode &&
        (chi < int64_t(rlo) || clo > int64_t(rhi) * int64_t(domain.ctx_max))) {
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

    const int rhi_eff =
        domain.kind == BatchKind::single ? int(std::min<int64_t>(rhi, int64_t(domain.ctx_max) - clo)) : rhi;
    const int64_t chi_eff =
        domain.kind == BatchKind::single ? std::min<int64_t>(chi, int64_t(domain.ctx_max) - int64_t(rlo)) : chi;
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
      // Priceable at lo, unpriceable at hi -> split on larger span.
      if (int64_t(rhi - rlo) >= (chi - clo)) {
        const int mid = rlo + (rhi - rlo) / 2;
        const int left = refine(rlo, mid, clo, chi);
        if (left < 0) return -1;
        const int right = refine(mid + 1, rhi, clo, chi);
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
      const int left = refine(rlo, rhi, clo, mid);
      if (left < 0) return -1;
      const int right = refine(rlo, rhi, mid + 1, chi);
      if (right < 0) return -1;
      PlanTable::Node node;
      node.leaf = false;
      node.rows_axis = false;
      node.split = mid;
      node.left = left;
      node.right = right;
      table.nodes.push_back(std::move(node));
      return int(table.nodes.size()) - 1;
    }
    if (dual_ok.empty()) return -1;

    // Deduplicate candidates whose layer inputs and pass lists are identical at both corners.
    const WorkKey key_lo = corner_key(domain.kind, rlo, clo);
    const WorkKey key_hi = corner_key(domain.kind, rhi_eff, chi_eff);
    std::vector<PassList> pass_lo(plans.size());
    std::vector<PassList> pass_hi(plans.size());
    for (size_t idx : dual_ok) {
      pass_lo[idx] = split_passes(key_lo, plans[idx], rules);
      pass_hi[idx] = split_passes(key_hi, plans[idx], rules);
    }

    std::vector<size_t> deduped;
    std::vector<CellDropped> dropped;
    deduped.reserve(dual_ok.size());
    for (size_t idx : dual_ok) {
      bool dup = false;
      for (size_t kept : deduped) {
        const bool same_order =
            (pass_lo[idx].passes.size() <= 1 && pass_hi[idx].passes.size() <= 1) || (plans[idx].order == plans[kept].order);
        if (same_order && plans[idx].own_row_buffers == plans[kept].own_row_buffers &&
            plan_layer_inputs[idx] == plan_layer_inputs[kept] && pass_lo[idx] == pass_lo[kept] &&
            pass_hi[idx] == pass_hi[kept] &&
            std::fabs(lo.priced[idx].total_ms - lo.priced[kept].total_ms) <= 1e-12 &&
            std::fabs(hi.priced[idx].total_ms - hi.priced[kept].total_ms) <= 1e-12) {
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
      // Exact point: resolve via chooser / deterministic candidate order into 1 winner.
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

    // > K survivors: bisect on the larger span (ties -> rows axis).
    if (int64_t(rhi - rlo) >= (chi - clo)) {
      const int mid = rlo + (rhi - rlo) / 2;
      const int left = refine(rlo, mid, clo, chi);
      if (left < 0) return -1;
      const int right = refine(mid + 1, rhi, clo, chi);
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
    const int left = refine(rlo, rhi, clo, mid);
    if (left < 0) return -1;
    const int right = refine(rlo, rhi, mid + 1, chi);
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
  if (domain.collect_trace) {
    std::sort(bases.begin(), bases.end());
    bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
    for (const auto& [scope, basis] : bases) table.value_bases.push_back(ValueBasis{scope, basis});
  }
  table.valid = true;
  return table;
}

}  // namespace

std::optional<PlanTable> PlanTable::build(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
                                          const PassPricer& pricer, const MoveCost& moves,
                                          int (*chooser)(std::span<const PricedCandidate>), std::string* missing,
                                          const std::string& reason, const char* chooser_name,
                                          std::span<const LayerResidency> start_residency,
                                          std::span<const LayerResidency> end_residency) {
  return build_with_source(domain, plans, "explicit_plan_list", pricer, moves, chooser, missing, reason,
                           chooser_name, start_residency, end_residency);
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
  std::vector<OffloadPlan> plans;
  plans.reserve(quoted.size());
  for (const auto& q : quoted) {
    if (q.fits) plans.push_back(q.plan);
  }
  return build_with_source(domain, plans, CandidateSource::implementation_name(), pricer, moves, chooser, missing,
                           reason, chooser_name, start_residency, end_residency);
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
  const int eff_r_max =
      table.domain.kind == BatchKind::fused_decode ? std::min(table.domain.rows_max, FLYX_MAX_ROWS) : table.domain.rows_max;
  if (key.rows < 1 || key.rows > eff_r_max) return fail(NoPlanReason::rows_out_of_range);
  if (table.domain.kind == BatchKind::single) {
    if (key.context_length < 0 || key.context_length + int64_t(key.rows) > int64_t(table.domain.ctx_max)) {
      return fail(NoPlanReason::context_out_of_range);
    }
  } else {
    const double a_min = double(key.rows);
    const double a_max = double(int64_t(key.rows) * int64_t(table.domain.ctx_max));
    if (!std::isfinite(key.attention_work) || key.attention_work < a_min || key.attention_work > a_max) {
      return fail(NoPlanReason::attention_work_out_of_range);
    }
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
    } else if (table.domain.kind == BatchKind::single) {
      at = (key.context_length <= node.split) ? node.left : node.right;
    } else {
      at = (key.attention_work <= double(node.split)) ? node.left : node.right;
    }
  }
}

PickedPlan pick_offload_plan(const PlanTable& table, const WorkKey& key, PickScratch& scratch) {
  scratch.evaluated.clear();
  scratch.priced_candidates.clear();
  scratch.cell = nullptr;
  scratch.steps_taken = 0;
  scratch.picked_survivor_index = -1;
  scratch.picked_total_ms = 0;
  scratch.picked_move_out_ms = 0;
  scratch.picked_pass_ms = 0;
  scratch.picked_move_back_ms = 0;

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
    return PickedPlan{&cell->survivors[0].plan, NoPlanReason::none};
  }

  if (!table.lookup_pricer.has_value() || !table.lookup_moves.has_value() || !table.lookup_chooser) {
    return PickedPlan{nullptr, NoPlanReason::no_table};
  }

  WorkKey exact_key = key;
  if (exact_key.kind == BatchKind::single) {
    exact_key.attention_work =
        double(exact_key.rows) * double(exact_key.context_length) +
        double(exact_key.rows) * double(exact_key.rows + 1) / 2.0;
  }

  const BakedState& baked = table.baked;
  const PassPricer& pricer = *table.lookup_pricer;
  const MoveCost& moves = *table.lookup_moves;
  const PassRules& rules = baked.split_rules;

  for (size_t i = 0; i < cell->survivors.size(); ++i) {
    const CellSurvivor& s = cell->survivors[i];
    const UnitPriceBreakdown b = price_detailed(baked, s.plan, exact_key, pricer, moves, rules, false);
    const bool ok = b.total.ok && b.total.proven;
    scratch.evaluated.push_back(
        PickScratch::EvaluatedSurvivor{&s.plan, ok ? b.total.ms : 0.0, b.move_out_ms, b.pass_ms, b.move_back_ms, ok});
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
  return PickedPlan{&cell->survivors[size_t(chosen)].plan, NoPlanReason::none};
}

}  // namespace flyx::plan
