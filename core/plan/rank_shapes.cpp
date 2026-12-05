// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/rank_shapes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>

namespace flyx::plan {
namespace {

double link_rate_of(const LinkModel& link) {
  return link.bytes_per_ms > 0 ? link.bytes_per_ms : kDefaultLinkBytesPerMs;
}

uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

uint64_t workspace_at(const ShapeInputs& in, int rows) {
  for (const auto& w : in.workspace)
    if (w.rows == rows) return w.bytes;
  return 0;
}

int qsa_start_of(const JointShape& shape, const PlanPoint& p) {
  const int sink = shape.qsa_sink();
  return sink > 0 ? sink : p.device_positions;
}

PlanPoint plan_of(const ShapeInputs& in, const ResidencyLevel& r, int rows, double qsa_prior) {
  PlanPoint p;
  p.experts = r.experts;
  p.device_positions = r.device_positions;
  p.hosted = r.hosted_copies;
  p.strata_from = r.strata_from;
  p.rows = rows;
  p.qsa_round = qsa_prior;
  p.qsa_prompt = qsa_prior;
  p.max_ctx = in.wl.ctx;
  return p;
}

bool decode_bound_holds(const JointShape& shape, const PlanPoint& p, const ShapeInputs& in, double rate) {
  const double target = in.wl.target_tok_s;
  if (!(target > 0)) return true;
  const double tpr = in.wl.tokens_per_round > 0 ? in.wl.tokens_per_round : 1.0;
  const double budget = tpr * rate / target;
  const int begin = in.wl.prompt_start + in.wl.prompt_rows;
  const int end = begin + in.wl.decode_tokens;
  if (end <= begin) return true;
  const int rows = std::max(1, in.wl.decode_rows);
  std::vector<int> at = {begin, end};
  for (const int b : {p.strata_from, p.device_positions, qsa_start_of(shape, p)})
    for (const int d : {-1, 0, 1}) {
      const int v = b + d;
      if (v > begin && v < end) at.push_back(v);
    }
  std::sort(at.begin(), at.end());
  at.erase(std::unique(at.begin(), at.end()), at.end());
  for (const int v : at) {
    const double bytes = round_link_bytes(shape, rows, p, v, in.link.cold_cost, in.link.other_cost);
    if (bytes > budget + 1e-6) return false;
  }
  return true;
}

}  // namespace

std::string shape_point_name(const ShapePoint& p) {
  char buf[128];
  std::snprintf(buf, sizeof(buf), "L%dxE%dxR%d", p.layers, p.experts, p.rows);
  return buf;
}

std::vector<int> shape_row_grid(const ShapeInputs& in) {
  const int align = std::max(1, in.align);
  if (in.max_rows <= 0 || in.wl.ctx <= 0) return {};
  const int max_aligned = (in.max_rows / align) * align;
  if (max_aligned <= 0) return {};
  const int prompt = std::max(0, in.wl.prompt_rows);
  if (prompt == 0) {
    const int base = in.base_rows > 0 ? in.base_rows : align;
    const int quantum = std::max(align, (base + 3) / 4);
    const int step = ((quantum + align - 1) / align) * align;
    const int r = std::min(step, max_aligned);
    return {(r / align) * align > 0 ? (r / align) * align : max_aligned};
  }
  const int base = in.base_rows > 0 ? in.base_rows : align;
  const int quantum = std::max(align, (base + 3) / 4);
  const int step = std::max(align, ((quantum + align - 1) / align) * align);
  const int prompt_up = ((prompt + step - 1) / step) * step;
  const int cap = std::min(max_aligned, prompt_up);
  std::vector<int> grid;
  if (cap >= step) {
    for (int r = step; r <= cap; r += step) grid.push_back(r);
  } else if (cap > 0) {
    grid.push_back((cap / align) * align > 0 ? (cap / align) * align : cap);
  }
  for (const auto& pt : in.compute.points) {
    if (pt.rows <= 0 || pt.rows > max_aligned || pt.rows % align != 0) continue;
    if (pt.rows > cap) continue;
    if (std::find(grid.begin(), grid.end(), pt.rows) == grid.end()) grid.push_back(pt.rows);
  }
  std::sort(grid.begin(), grid.end());
  grid.erase(std::unique(grid.begin(), grid.end()), grid.end());
  return grid;
}

std::vector<ShapePoint> rank_shapes(const ShapeInputs& in) {
  if (in.residency.empty() || in.max_rows <= 0 || in.wl.ctx <= 0 || in.wl.prompt_rows < 0 ||
      in.wl.decode_tokens < 0)
    return {};
  const int align = std::max(1, in.align);
  (void)align;
  const double rate = link_rate_of(in.link);
  const double tie = in.tie >= 0 ? in.tie : kJointTie;
  const std::vector<int> grid = shape_row_grid(in);
  if (grid.empty()) return {};

  const int ctx = in.wl.ctx;
  const int reused = std::max(0, in.wl.prompt_start);
  const int begin = reused + in.wl.prompt_rows;
  const int end = begin + std::max(0, in.wl.decode_tokens);
  RequestSpan span;
  span.reused = reused;
  span.begin = begin;
  span.end = std::max(begin, end);
  span.tokens_per_round = in.wl.tokens_per_round > 0 ? in.wl.tokens_per_round : 1.0;
  span.rows = std::max(1, in.wl.decode_rows);

  std::vector<ShapePoint> feasible;
  for (const ResidencyLevel& r : in.residency) {
    if (r.experts < 0 || r.layers < 0) continue;
    const double qsa_prior = qsa_prior_row_bytes(in.shape, r.device_positions, ctx);
    // Host feasibility is rows-independent: check once per residency.
    const uint64_t host_need = sat_add(r.host_bytes, in.session.host_bytes);
    if (in.host_budget != UINT64_MAX && host_need > in.host_budget) continue;
    for (const int rows : grid) {
      const uint64_t need = sat_add(sat_add(r.device_bytes, in.session.device_bytes), workspace_at(in, rows));
      if (need > in.free_vram) continue;
      const PlanPoint p = plan_of(in, r, rows, qsa_prior);
      if (!decode_bound_holds(in.shape, p, in, rate)) continue;

      ShapePoint out;
      out.layers = r.layers;
      out.experts = r.experts;
      out.rows = rows;
      // Prefill: per-pass max(compute, link) so covered moves ride free.
      double prefill_ms = 0, link_bytes = 0;
      bool covered = true;
      const bool has_compute = !in.compute.empty();
      for (int at = reused; at < begin;) {
        const int pass_rows = std::min(rows, begin - at);
        const double pass_link = prefill_link_bytes(in.shape, rows, p, at, at + pass_rows);
        const double pass_compute = has_compute ? in.compute.at(pass_rows) : 0.0;
        const double pass_link_ms = pass_link / rate;
        prefill_ms += std::max(pass_compute, pass_link_ms);
        link_bytes += pass_link;
        if (has_compute && pass_link > pass_compute * rate + 1e-6) covered = false;
        at += pass_rows;
      }
      span.chunk = rows;
      const double decode_ms =
          in.wl.decode_tokens > 0 ? request_cost(in.shape, p, span, in.link).decode_ms : 0.0;
      double switch_ms = 0;
      if (in.has_incumbent) {
        const uint64_t a = r.device_bytes, b = in.incumbent_device_bytes;
        const uint64_t moved = a >= b ? a - b : b - a;
        if (moved > 0) {
          const PageWay way =
              r.experts > in.incumbent_experts ? PageWay::grow : PageWay::shrink;
          switch_ms = pages_ms(moved, in.link, way);
        }
      }
      out.prefill_ms = prefill_ms;
      out.decode_ms = decode_ms;
      out.switch_ms = switch_ms;
      out.whole_ms = prefill_ms + switch_ms + decode_ms;
      out.link_bytes = link_bytes;
      out.covered = covered;
      if (!(out.whole_ms >= 0) || !std::isfinite(out.whole_ms)) continue;
      feasible.push_back(out);
    }
  }
  if (feasible.empty()) return {};

  double least = feasible.front().whole_ms;
  for (const auto& c : feasible) least = std::min(least, c.whole_ms);
  const double cap = least * (1.0 + tie);
  bool have_winner = false;
  ShapePoint win{};
  for (const auto& c : feasible) {
    if (c.whole_ms > cap + 1e-9) continue;
    if (!have_winner || c.experts > win.experts ||
        (c.experts == win.experts && c.layers > win.layers) ||
        (c.experts == win.experts && c.layers == win.layers && c.rows < win.rows) ||
        (c.experts == win.experts && c.layers == win.layers && c.rows == win.rows &&
         c.whole_ms < win.whole_ms)) {
      // Layers break before rows so a fuller matrix wins a tie at equal experts;
      // narrower rows win next (less workspace for the same tie band).
      win = c;
      have_winner = true;
    }
  }
  // Deterministic total order for the fallbacks: whole, then fuller, then narrower.
  std::sort(feasible.begin(), feasible.end(), [](const ShapePoint& a, const ShapePoint& b) {
    if (a.whole_ms != b.whole_ms) return a.whole_ms < b.whole_ms;
    if (a.experts != b.experts) return a.experts > b.experts;
    if (a.layers != b.layers) return a.layers > b.layers;
    if (a.rows != b.rows) return a.rows < b.rows;
    if (a.prefill_ms != b.prefill_ms) return a.prefill_ms < b.prefill_ms;
    return a.decode_ms < b.decode_ms;
  });
  std::vector<ShapePoint> ranked;
  ranked.reserve(feasible.size());
  if (have_winner) ranked.push_back(win);
  for (const auto& c : feasible) {
    // Skip the winner's copy (exact match on all priced fields); equal-cost
    // twins with different rows stay as distinct fallbacks.
    if (have_winner && c == win && ranked.size() == 1) continue;
    if (have_winner && c.layers == win.layers && c.experts == win.experts && c.rows == win.rows &&
        c.whole_ms == win.whole_ms && c.prefill_ms == win.prefill_ms &&
        c.decode_ms == win.decode_ms && c.switch_ms == win.switch_ms)
      continue;
    ranked.push_back(c);
  }
  return ranked;
}

}  // namespace flyx::plan
