// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/rank_shapes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>

namespace flyx::plan {
namespace {

uint64_t sat_add(uint64_t a, uint64_t b) {
  return a > UINT64_MAX - b ? UINT64_MAX : a + b;
}

// Explicit workspace quote for pass_rows; missing is unknown (never 0).
bool workspace_at(const ShapeInputs& in, int pass_rows, uint64_t* bytes) {
  for (const auto& w : in.ledger.workspace)
    if (w.pass_rows == pass_rows) {
      *bytes = w.bytes;
      return true;
    }
  return false;
}

// The measured compute interval; empty where the caller measured nothing.
bool compute_interval(const PassCompute& compute, int* lo, int* hi) {
  if (compute.points.empty()) return false;
  *lo = compute.points.front().rows;
  *hi = compute.points.back().rows;
  return true;
}

// Explicit compute-only evidence for a width: a compute-only sample or an
// approved compute lower bound. Anything else is end-to-end or unverified.
bool compute_only_at(const Measurements& measured, int rows) {
  for (const int r : measured.compute_only_rows)
    if (r == rows) return true;
  return false;
}

int qsa_start_of(const JointShape& shape, const PlanPoint& p) {
  const int sink = shape.qsa_sink();
  return sink > 0 ? sink : p.device_positions;
}

PlanPoint plan_of(const ShapeInputs& in, const LedgerQuote::Level& level, int pass_rows, double qsa_prior) {
  PlanPoint p;
  p.experts = level.resident_experts_per_layer;
  p.device_positions = level.device_positions;
  p.hosted = level.hosted_copies;
  p.strata_from = level.strata_from;
  p.rows = pass_rows;
  p.qsa_round = qsa_prior;
  p.qsa_prompt = qsa_prior;
  p.max_ctx = in.workload.ctx;
  return p;
}

std::string placement_id_of(const LedgerQuote::Level& level, int pass_rows) {
  char buf[160];
  std::snprintf(buf, sizeof(buf), "L%d/E%d/D%d/H%d/S%d/R%d", level.resident_layers,
                level.resident_experts_per_layer, level.device_positions, level.hosted_copies,
                level.strata_from, pass_rows);
  return buf;
}

bool decode_bound_holds(const JointShape& shape, const PlanPoint& p, const ShapeInputs& in, double rate) {
  const double target_tok_s = in.workload.target_tok_s;
  if (!(target_tok_s > 0)) return true;
  // Units: rate is bytes/ms, target is tokens/s, so the round budget is
  // 1000 * rate * tokens_per_round / target_tok_s bytes a round. The caller
  // refuses unknown decode geometry before this runs, so these are measured.
  const double tpr = in.workload.tokens_per_round;
  const double budget = 1000.0 * tpr * rate / target_tok_s;
  const int begin = in.workload.prompt_start + in.workload.prompt_rows;
  const int end = begin + in.workload.decode_tokens;
  if (end <= begin) return true;
  const int rows = in.workload.decode_rows;
  std::vector<int> at = {begin, end};
  for (const int b : {p.strata_from, p.device_positions, qsa_start_of(shape, p)})
    for (const int d : {-1, 0, 1}) {
      const int v = b + d;
      if (v > begin && v < end) at.push_back(v);
    }
  std::sort(at.begin(), at.end());
  at.erase(std::unique(at.begin(), at.end()), at.end());
  for (const int v : at) {
    const double bytes = round_link_bytes(shape, rows, p, v, in.measured.link.cold_cost, in.measured.link.other_cost);
    if (bytes > budget + 1e-6) return false;
  }
  return true;
}

// A level that differs from the current placement moves pages and needs both
// directions quoted; staying on the current placement moves nothing and needs
// no quote.
bool stays_on(const LedgerQuote::Level& level, const CurrentPlacement& current) {
  return level.resident_layers == current.resident_layers &&
         level.resident_experts_per_layer == current.resident_experts_per_layer &&
         level.device_bytes == current.device_bytes;
}

// The grid step: lcm(align, base_rows), the smallest width that joins whole
// base passes on an aligned grid (0 base: align alone). 0 where no legal
// width exists.
int64_t grid_step(int align, int base_rows) {
  const int64_t a = std::max(1, align);
  if (base_rows <= 0) return a;
  const int64_t b = base_rows;
  const int64_t g = std::gcd(a, b);
  const int64_t step = a / g * b;
  if (step <= 0 || step > INT32_MAX) return 0;
  return step;
}

// Suspect timing pairs within the input's scope: a wider width slower per row
// than a narrower one. Less amortization must not cost more a row, so either
// endpoint (or the interval between them) is unphysical.
std::vector<TimingAnomaly> find_timing_anomalies(const PassCompute& compute, const std::string& scope) {
  std::vector<TimingAnomaly> out;
  for (size_t i = 1; i < compute.points.size(); ++i) {
    const auto& narrow = compute.points[i - 1];
    const auto& wide = compute.points[i];
    if (narrow.rows <= 0 || wide.rows <= narrow.rows) continue;
    const double narrow_per_row = narrow.ms / double(narrow.rows);
    const double wide_per_row = wide.ms / double(wide.rows);
    if (wide_per_row > narrow_per_row)
      out.push_back({scope, narrow.rows, wide.rows, narrow_per_row, wide_per_row});
  }
  return out;
}

// Whether a priced pass of `tail` rows draws its compute from a suspect
// interval: the interpolated (or endpoint) time inside it is unphysical, so
// the candidate is marked. Marking never changes the order.
bool uses_suspect_timing(int tail, const std::vector<TimingAnomaly>& anomalies) {
  for (const auto& a : anomalies)
    if (tail >= a.narrower_rows && tail <= a.wider_rows) return true;
  return false;
}

}  // namespace

std::string ranked_shape_name(const RankedShape& p) { return p.placement_id; }

std::vector<int> shape_row_grid(const ShapeInputs& in) {
  const int align = std::max(1, in.grid.align);
  if (in.grid.max_rows <= 0 || in.workload.ctx <= 0) return {};
  const int64_t step = grid_step(align, in.grid.base_rows);
  if (step <= 0 || step > in.grid.max_rows) return {};
  const int prompt = std::max(0, in.workload.prompt_rows);
  // Multiples of the step within max_rows, starting at the base: P0 never
  // narrows below it. The cap is the smallest member covering the prompt
  // (wider is strictly worse); without a prompt the base width ranks once.
  std::vector<int> grid;
  if (prompt == 0) {
    grid.push_back(int(step));
    return grid;
  }
  const int64_t top = std::min<int64_t>(in.grid.max_rows, ((int64_t(prompt) + step - 1) / step) * step);
  for (int64_t r = step; r <= top; r += step) grid.push_back(int(r));
  return grid;
}

std::vector<RankedShape> rank_shapes(const ShapeInputs& in, std::vector<ShapeRefusal>* refused,
                                    std::vector<TimingAnomaly>* anomalies) {
  auto refuse = [&](const std::string& id, const std::string& reason) {
    if (refused) refused->push_back({id, reason});
  };
  if (in.ledger.levels.empty()) {
    refuse("", "no ledger levels to rank");
    return {};
  }
  if (in.workload.ctx <= 0) {
    refuse("", "no session context: ctx is missing or not positive");
    return {};
  }
  if (in.grid.max_rows <= 0) {
    refuse("", "no pass cap: grid max_rows is missing or not positive");
    return {};
  }
  if (in.workload.prompt_rows < 0 || in.workload.decode_tokens < 0) {
    refuse("", "negative prompt_rows or decode_tokens");
    return {};
  }
  // Scope precondition (P0 ranks one scope only): one path, one order, one
  // loan target (all fixed inputs here), one canonical placement per expert
  // count, and a fixed layer placement with a fixed K/V layout. A wider scope
  // (several layer groups, per-count placement variants) needs per-placement
  // traffic, which the shared byte model does not supply.
  for (size_t i = 1; i < in.ledger.levels.size(); ++i) {
    const auto& a = in.ledger.levels.front(), &b = in.ledger.levels[i];
    if (a.resident_layers != b.resident_layers || a.device_positions != b.device_positions ||
        a.hosted_copies != b.hosted_copies || a.strata_from != b.strata_from) {
      refuse("", "mixed layer/KV scope: P0 ranks one layer placement and K/V layout only");
      return {};
    }
  }

  // No guessed rates or rooms: the link rate is measured (0/negative is
  // unknown, never the old 16 GB/s fallback) and the host budget is measured
  // (0 is unknown, never unbounded).
  if (!(in.measured.link.bytes_per_ms > 0)) {
    refuse("", "no measured link rate: link bytes_per_ms is missing or not positive");
    return {};
  }
  if (in.ledger.host_budget == 0) {
    refuse("", "no host budget quote: host room is unknown, never unbounded");
    return {};
  }
  // The decode geometry is an explicit input where decode runs: plain
  // decode's 1 token in 1 row a round is exact, anything else is measured
  // yield, never a silent default.
  if (in.workload.decode_tokens > 0 &&
      (in.workload.decode_rows < 1 || !(in.workload.tokens_per_round > 0))) {
    refuse("", "no decode geometry quote: decode_rows and tokens_per_round must be positive where decode runs");
    return {};
  }

  // Suspect measurements are reported even where nothing ranks; they never
  // change the order.
  const std::vector<TimingAnomaly> suspect = find_timing_anomalies(in.measured.compute, in.measured.scope);
  if (anomalies) *anomalies = suspect;

  const double rate = in.measured.link.bytes_per_ms;
  const std::vector<int> grid = shape_row_grid(in);
  if (grid.empty()) return {};
  int compute_lo = 0, compute_hi = 0;
  const bool have_compute = compute_interval(in.measured.compute, &compute_lo, &compute_hi);

  const int ctx = in.workload.ctx;
  const int reused = std::max(0, in.workload.prompt_start);
  const int begin = reused + in.workload.prompt_rows;
  const int end = begin + std::max(0, in.workload.decode_tokens);
  RequestSpan span;
  span.reused = reused;
  span.begin = begin;
  span.end = std::max(begin, end);
  span.tokens_per_round = in.workload.tokens_per_round;
  span.rows = in.workload.decode_rows;

  std::vector<RankedShape> priced, partial;
  for (const LedgerQuote::Level& level : in.ledger.levels) {
    if (level.resident_experts_per_layer < 0 || level.resident_layers < 0) continue;
    const double qsa_prior = qsa_prior_row_bytes(in.shape, level.device_positions, ctx);
    // Host feasibility is rows-independent: check once per level.
    const uint64_t host_need = sat_add(level.host_bytes, in.ledger.session.host_bytes);
    if (host_need > in.ledger.host_budget) continue;
    for (const int pass_rows : grid) {
      const std::string id = placement_id_of(level, pass_rows);
      uint64_t ws = 0;
      if (!workspace_at(in, pass_rows, &ws)) {
        refuse(id, "no workspace quote for " + std::to_string(pass_rows) + " rows");
        continue;
      }
      const uint64_t need = sat_add(sat_add(level.device_bytes, in.ledger.session.device_bytes), ws);
      if (need > in.ledger.free_vram) continue;
      const PlanPoint p = plan_of(in, level, pass_rows, qsa_prior);
      if (!decode_bound_holds(in.shape, p, in, rate)) continue;
      // Full passes outside the measured compute interval are refused: no
      // extrapolation for a deliberate width choice.
      if (have_compute && (pass_rows < compute_lo || pass_rows > compute_hi)) {
        refuse(id, "no compute quote for " + std::to_string(pass_rows) + " rows");
        continue;
      }

      RankedShape out;
      out.placement_id = id;
      out.resident_layers = level.resident_layers;
      out.resident_experts_per_layer = level.resident_experts_per_layer;
      out.pass_rows = pass_rows;
      out.workspace_quoted = true;
      double priced_prefill_ms = 0, link_bytes = 0, partial_link_ms = 0;
      bool covered = true, compute_quoted = true, suspect_timing = false;
      for (int at = reused; at < begin;) {
        const int tail = std::min(pass_rows, begin - at);
        const double pass_link = prefill_link_bytes(in.shape, pass_rows, p, at, at + tail);
        const double pass_link_ms = pass_link / rate;
        partial_link_ms += pass_link_ms;
        link_bytes += pass_link;
        if (have_compute && tail >= compute_lo && tail <= compute_hi) {
          const double pass_compute = in.measured.compute.at(tail);
          if (compute_only_at(in.measured, tail)) {
            // Evidenced overlap: the transfer hid inside compute.
            priced_prefill_ms += std::max(pass_compute, pass_link_ms);
            if (pass_link > pass_compute * rate + 1e-6) covered = false;
          } else {
            // End-to-end timing bounds compute from above but never proves
            // the transfer hid inside it: price serial, coverage unknown.
            priced_prefill_ms += pass_compute + pass_link_ms;
            covered = false;
          }
          if (uses_suspect_timing(tail, suspect)) suspect_timing = true;
        } else {
          // Unmeasured tail (or no curve at all): the link subtotal stays
          // known, but no compute term enters the total: coverage unknown.
          compute_quoted = false;
          covered = false;
        }
        at += tail;
      }
      span.chunk = pass_rows;
      const double decode_ms =
          in.workload.decode_tokens > 0 ? request_cost(in.shape, p, span, in.measured.link).decode_ms : 0.0;
      double switch_ms = 0;
      if (in.current.present && !stays_on(level, in.current)) {
        // Each direction at its own measured rate, from the quote: a
        // same-size page exchange moves both ways on a zero net change, so
        // the net device-byte change alone never prices a move.
        if (!level.download_bytes || !level.upload_bytes) {
          refuse(id, "no transition quote: the move's download/upload bytes are unknown, never netted");
          continue;
        }
        const PageRate& down = in.measured.link.pages(PageWay::shrink);
        const PageRate& up = in.measured.link.pages(PageWay::grow);
        if ((*level.download_bytes > 0 && !(down.bytes_per_ms > 0)) ||
            (*level.upload_bytes > 0 && !(up.bytes_per_ms > 0))) {
          refuse(id, "no measured page rate for the move's direction: quoted bytes need their direction's rate");
          continue;
        }
        if (*level.download_bytes > 0) switch_ms += pages_ms(*level.download_bytes, in.measured.link, PageWay::shrink);
        if (*level.upload_bytes > 0) switch_ms += pages_ms(*level.upload_bytes, in.measured.link, PageWay::grow);
      }
      out.decode_ms = decode_ms;
      out.switch_ms = switch_ms;
      out.link_bytes = link_bytes;
      out.partial_link_ms = partial_link_ms;
      out.covered = covered;
      out.compute_quoted = compute_quoted;
      out.suspect_timing = suspect_timing;
      if (compute_quoted) {
        // Fully priced: the total is commensurate and can order the fallback.
        out.prefill_ms = priced_prefill_ms;
        out.whole_ms = priced_prefill_ms + switch_ms + decode_ms;
        if (!(*out.whole_ms >= 0) || !std::isfinite(*out.whole_ms)) continue;
        priced.push_back(out);
      } else {
        // Partial: whole_ms and prefill_ms stay disengaged (absent, not 0);
        // only the link subtotal is known.
        partial.push_back(out);
      }
    }
  }

  // Collapse duplicate placements by id (same execution, several quotes):
  // priced keeps the cheapest engaged whole_ms; partial keeps one diagnostic.
  auto collapse_priced = [](std::vector<RankedShape>& v) {
    std::sort(v.begin(), v.end(), [](const RankedShape& a, const RankedShape& b) {
      if (a.placement_id != b.placement_id) return a.placement_id < b.placement_id;
      return *a.whole_ms < *b.whole_ms;
    });
    v.erase(std::unique(v.begin(), v.end(),
                        [](const RankedShape& a, const RankedShape& b) { return a.placement_id == b.placement_id; }),
            v.end());
  };
  auto collapse_partial = [](std::vector<RankedShape>& v) {
    std::sort(v.begin(), v.end(),
              [](const RankedShape& a, const RankedShape& b) { return a.placement_id < b.placement_id; });
    v.erase(std::unique(v.begin(), v.end(),
                        [](const RankedShape& a, const RankedShape& b) { return a.placement_id == b.placement_id; }),
            v.end());
  };
  collapse_priced(priced);
  collapse_partial(partial);
  if (priced.empty() && partial.empty()) return {};

  // Deterministic total orders. Strictly cheaper wins, however small the
  // margin; exact ties sort by stable placement_id. Partial shapes trail by
  // their known subtotal (decode + switch + link-only prefill): diagnostics,
  // not commensurate fallbacks.
  auto by_cost = [](const RankedShape& a, const RankedShape& b) {
    if (*a.whole_ms != *b.whole_ms) return *a.whole_ms < *b.whole_ms;
    return a.placement_id < b.placement_id;
  };
  auto by_known = [](const RankedShape& a, const RankedShape& b) {
    const double ka = a.decode_ms + a.switch_ms + a.partial_link_ms;
    const double kb = b.decode_ms + b.switch_ms + b.partial_link_ms;
    if (ka != kb) return ka < kb;
    return a.placement_id < b.placement_id;
  };
  std::sort(priced.begin(), priced.end(), by_cost);
  std::sort(partial.begin(), partial.end(), by_known);
  std::vector<RankedShape> ranked;
  ranked.reserve(priced.size() + partial.size());
  for (const auto& c : priced) ranked.push_back(c);
  for (const auto& c : partial) ranked.push_back(c);
  return ranked;
}

}  // namespace flyx::plan
