// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Plan table (2D offload): definitions. See plan_table.h.
#include "core/plan/plan_table.h"

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <utility>

#include "core/plan/layer_inputs.h"
#include "core/plan/stage_schedule.h"

namespace flyx::plan {

const char* PlanTable::implementation_name() { return "cells_plus_bisection"; }

namespace {

// One corner pricing: totals per candidate plus the price parts and the stage
// bounds behind them (for the trace).
struct CornerPrice {
  std::vector<PricedCandidate> priced;  // parallel to plans
  std::vector<double> move_out;         // parallel to plans (0 where unpriceable)
  std::vector<double> pass_ms;
  std::vector<double> move_back;
  std::vector<std::vector<StageTimeBound>> bounds;  // parallel to plans
  std::vector<std::string> missing;                  // parallel to plans
};

int context_for(const WorkKey& key) {
  if (key.rows <= 0) return 0;
  return int(std::llround(key.attention_work / double(key.rows) - double(key.rows + 1) / 2.0));
}

}  // namespace

std::optional<PlanTable> PlanTable::build(const PlanDomain& domain, const std::vector<OffloadPlan>& plans,
                                         const PassPricer& pricer, const MoveCost& moves,
                                         int (*chooser)(std::span<const PricedCandidate>),
                                         std::string* missing, const std::string& reason) {
  auto refuse = [&](const std::string& why) -> std::optional<PlanTable> {
    if (missing) {
      if (!missing->empty()) *missing += "; ";
      *missing += why;
    }
    return std::nullopt;
  };
  if (domain.rows_max < 1 || domain.ctx_max < 0) return refuse("plan domain needs rows_max >= 1");
  if (plans.empty()) return refuse("plan table needs at least one candidate plan");
  if (!chooser) return refuse("plan table needs a chooser");
  PlanTable table;
  table.valid = false;
  table.domain = domain;
  table.baked = pricer.baked();
  table.reason = reason;
  table.seams.work_key = work_key_implementation_name();
  table.seams.candidate_source = "explicit_plan_list";
  table.seams.layer_inputs = layer_inputs_implementation_name();
  table.seams.split_passes = split_passes_implementation_name();
  table.seams.pricer = PassPricer::implementation_name();
  table.seams.time_source = TimeSource::implementation_name();
  table.seams.expert_touch = ExpertTouchSource::implementation_name();
  table.seams.move_cost = MoveCost::implementation_name();
  table.seams.choose = choose_implementation_name();
  table.seams.table = PlanTable::implementation_name();

  const BakedState& baked = table.baked;
  const PassRules rules = baked.split_rules;

  // Measured breakpoints on rows and on context (spec section 5): row counts
  // from rows-varying series, context positions from rows series' fixed
  // points and context series' measured lengths.
  std::vector<int> row_edges = {1, domain.rows_max + 1};
  std::vector<int> ctx_edges = {0, domain.ctx_max + 1};
  for (const auto& ls : pricer.time_source().index()) {
    if (ls.varies == MeasurementSeries::Varies::bytes) continue;
    if (ls.varies == MeasurementSeries::Varies::rows) {
      if (ls.fixed_context_pos >= 0 && ls.fixed_context_pos <= domain.ctx_max) {
        ctx_edges.push_back(ls.fixed_context_pos);
        ctx_edges.push_back(ls.fixed_context_pos + 1);
      }
      for (const auto& p : ls.points) {
        if (p.rows >= 1 && p.rows <= domain.rows_max) row_edges.push_back(p.rows);
      }
    } else {
      if (ls.fixed_rows >= 1 && ls.fixed_rows <= domain.rows_max) row_edges.push_back(ls.fixed_rows);
      for (const auto& p : ls.points) {
        if (p.context_length >= 0 && p.context_length <= domain.ctx_max) {
          ctx_edges.push_back(p.context_length);
          ctx_edges.push_back(p.context_length + 1);
        }
      }
    }
  }
  auto edges = [](std::vector<int> v, int lo, int hi) {
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    std::vector<int> out;
    for (int e : v) {
      if (e >= lo && e <= hi) out.push_back(e);
    }
    return out;
  };
  row_edges = edges(std::move(row_edges), 1, domain.rows_max + 1);
  ctx_edges = edges(std::move(ctx_edges), 0, domain.ctx_max + 1);
  table.row_edges = row_edges;
  table.ctx_edges = ctx_edges;

  // Series dump for the trace (kind-filtered universe the build priced from).
  for (const auto& ls : pricer.time_source().index()) {
    SeriesTrace st;
    const KernelScope ks{ls.kernel, ls.dims, ls.device, ls.precision, ls.cpu_threads};
    st.scope = (ls.kernel.empty() ? std::string("<transfer>") : ls.kernel) + "/" + device_name(ls.device) +
               "/t" + std::to_string(ls.cpu_threads);
    (void)ks;
    st.axis = ls.varies == MeasurementSeries::Varies::rows
                  ? "rows"
                  : (ls.varies == MeasurementSeries::Varies::context_length ? "context_length" : "bytes");
    for (const auto& p : ls.points) {
      const double work = ls.varies == MeasurementSeries::Varies::bytes ? (p.bytes > 0 ? p.bytes : p.work) : p.work;
      st.points.push_back(SeriesTrace::Point{work, p.min_ms, p.max_ms, p.sample_count});
    }
    table.series.push_back(std::move(st));
  }

  // Price one corner for every candidate plan.
  auto price_corner = [&](int rows, int ctx, CornerPrice* corner,
                          std::vector<std::pair<std::string, std::string>>* bases) -> bool {
    corner->priced.assign(plans.size(), PricedCandidate{});
    corner->move_out.assign(plans.size(), 0);
    corner->pass_ms.assign(plans.size(), 0);
    corner->move_back.assign(plans.size(), 0);
    corner->bounds.assign(plans.size(), {});
    corner->missing.assign(plans.size(), {});
    bool any = false;
    for (size_t i = 0; i < plans.size(); ++i) {
      const OffloadPlan& plan = plans[i];
      const PricedTime out_move = moves.ms(baked, plan);
      if (!out_move.ok) {
        corner->missing[i] = out_move.missing;
        continue;
      }
      const PassList passes = split_passes(ctx, rows, plan.rows_per_pass, rules);
      if (passes.passes.empty()) {
        corner->missing[i] = "unmeasured scope: split_passes refuses corner";
        continue;
      }
      double pass_ms = 0;
      bool pass_ok = true;
      std::vector<StageTimeBound> bounds;
      for (const auto& pass : passes.passes) {
        std::vector<StageTimeBound> pb;
        const PricedTime priced = pricer.pass_time(plan, pass, &pb);
        if (!priced.ok) {
          corner->missing[i] = priced.missing;
          pass_ok = false;
          break;
        }
        pass_ms += priced.ms;
        bounds.insert(bounds.end(), pb.begin(), pb.end());
      }
      if (!pass_ok) continue;
      const PricedTime back = moves.ms(plan, baked);
      if (!back.ok) {
        corner->missing[i] = back.missing;
        continue;
      }
      corner->priced[i] = PricedCandidate{plan, out_move.ms + pass_ms + back.ms, true};
      corner->move_out[i] = out_move.ms;
      corner->pass_ms[i] = pass_ms;
      corner->move_back[i] = back.ms;
      corner->bounds[i] = bounds;
      if (bases) {
        for (const auto& b : bounds) bases->emplace_back(b.scope.empty() ? b.kernel : b.scope, b.bound_from_samples);
      }
      any = true;
    }
    return any;
  };

  std::vector<std::pair<std::string, std::string>> bases;
  std::vector<std::string> missing_scopes;

  // Recursive bisection over the edge grid: cells whose corners share a
  // winner are final; otherwise split the longer axis at its midpoint, down
  // to 1x1 (where the cheaper corner wins the single unit).
  std::function<int(int, int, int, int)> refine = [&](int rlo, int rhi, int clo, int chi) -> int {
    CornerPrice lo, hi;
    const bool lo_ok = price_corner(rlo, clo, &lo, &bases);
    const bool hi_ok = price_corner(rhi, chi, &hi, &bases);
    if (!lo_ok || !hi_ok) {
      for (const auto& m : lo.missing)
        if (!m.empty() &&
            std::find(missing_scopes.begin(), missing_scopes.end(), m) == missing_scopes.end())
          missing_scopes.push_back(m);
      for (const auto& m : hi.missing)
        if (!m.empty() &&
            std::find(missing_scopes.begin(), missing_scopes.end(), m) == missing_scopes.end())
          missing_scopes.push_back(m);
      return -1;
    }
    const int w_lo = chooser(std::span<const PricedCandidate>(lo.priced));
    const int w_hi = chooser(std::span<const PricedCandidate>(hi.priced));
    if (w_lo < 0 || w_hi < 0) {
      missing_scopes.push_back("no priceable candidate at a cell corner");
      return -1;
    }
    auto runner_up = [](const std::vector<PricedCandidate>& priced, int winner) {
      double best = std::numeric_limits<double>::infinity();
      for (size_t i = 0; i < priced.size(); ++i) {
        if (int(i) == winner || !priced[i].ok) continue;
        best = std::min(best, priced[i].total_ms);
      }
      return best == std::numeric_limits<double>::infinity() ? -1.0 : best;
    };
    if (w_lo == w_hi || (rlo == rhi && clo == chi)) {
      // Final cell. 1x1 with differing winners: the cheaper corner wins.
      int w = w_lo;
      double price = lo.priced[size_t(w_lo)].total_ms;
      double move_out = lo.move_out[size_t(w_lo)];
      double pass_ms = lo.pass_ms[size_t(w_lo)];
      double move_back = lo.move_back[size_t(w_lo)];
      if (w_lo != w_hi) {
        if (hi.priced[size_t(w_hi)].total_ms < lo.priced[size_t(w_lo)].total_ms) {
          w = w_hi;
          price = hi.priced[size_t(w_hi)].total_ms;
          move_out = hi.move_out[size_t(w_hi)];
          pass_ms = hi.pass_ms[size_t(w_hi)];
          move_back = hi.move_back[size_t(w_hi)];
        }
      } else {
        price = hi.priced[size_t(w_hi)].total_ms;
        move_out = hi.move_out[size_t(w_hi)];
        pass_ms = hi.pass_ms[size_t(w_hi)];
        move_back = hi.move_back[size_t(w_hi)];
      }
      PlanCell cell;
      cell.rows_lo = rlo;
      cell.rows_hi = rhi;
      cell.ctx_lo = clo;
      cell.ctx_hi = chi;
      cell.plan = plans[size_t(w)];
      cell.price = price;
      cell.move_out_ms = move_out;
      cell.pass_ms = pass_ms;
      cell.move_back_ms = move_back;
      cell.runner_up_hi = runner_up(hi.priced, w_hi);
      cell.runner_up_lo = runner_up(lo.priced, w_lo);
      PlanTable::Node node;
      node.leaf = true;
      node.cell = cell;
      table.nodes.push_back(std::move(node));
      return int(table.nodes.size()) - 1;
    }
    // Bisect the longer axis at its midpoint (rows on ties).
    if ((rhi - rlo) >= (chi - clo)) {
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
    const int mid = clo + (chi - clo) / 2;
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

  // Root over the initial breakpoint grid: partition rows by edges, then
  // context within each band (binary decisions on row edges first, then on
  // context edges within the band).
  std::function<int(size_t, size_t, size_t, size_t)> grid = [&](size_t ri, size_t rj, size_t ci,
                                                                size_t cj) -> int {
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
      node.split = row_edges[mid] - 1;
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
  // Deduped (scope, basis) behind every priced value, for the trace.
  std::sort(bases.begin(), bases.end());
  bases.erase(std::unique(bases.begin(), bases.end()), bases.end());
  for (const auto& [scope, basis] : bases) table.value_bases.push_back(ValueBasis{scope, basis});
  table.valid = true;
  return table;
}

const PlanCell* find_cell(const PlanTable& table, const WorkKey& key, int* steps_taken) noexcept {
  int steps = 0;
  if (table.nodes.empty() || !table.valid || key.rows <= 0) {
    if (steps_taken) *steps_taken = steps;
    return nullptr;
  }
  int rows = key.rows;
  if (rows < 1) rows = 1;
  if (rows > table.domain.rows_max) rows = table.domain.rows_max;
  int ctx = context_for(key);
  if (ctx < 0) ctx = 0;
  if (ctx > table.domain.ctx_max) ctx = table.domain.ctx_max;
  int at = int(table.nodes.size()) - 1;  // root is last pushed
  for (;;) {
    if (at < 0 || size_t(at) >= table.nodes.size()) {
      if (steps_taken) *steps_taken = steps;
      return nullptr;
    }
    const PlanTable::Node& node = table.nodes[size_t(at)];
    ++steps;
    if (node.leaf) {
      if (steps_taken) *steps_taken = steps;
      return &node.cell;
    }
    if (node.rows_axis) {
      at = (rows <= node.split) ? node.left : node.right;
    } else {
      at = (ctx <= node.split) ? node.left : node.right;
    }
  }
}

const OffloadPlan& pick_offload_plan(const PlanTable& table, const WorkKey& key) {
  // Domain-clamped: every domain point hits a cell (never rank-on-miss).
  WorkKey clamped = key;
  if (clamped.rows < 1) clamped.rows = 1;
  if (clamped.rows > table.domain.rows_max) clamped.rows = table.domain.rows_max;
  const PlanCell* cell = find_cell(table, clamped);
  if (cell) return cell->plan;
  // Unreachable on a valid table (clamping keeps the key in-domain).
  for (const auto& n : table.nodes) {
    if (n.leaf) return n.cell.plan;
  }
  static const OffloadPlan none{};
  return none;
}

}  // namespace flyx::plan
