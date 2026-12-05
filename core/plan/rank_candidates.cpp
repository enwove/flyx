// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/rank_candidates.h"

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

// Explicit workspace quote for rows_per_pass; missing is unknown (never 0).
bool workspace_at(const CandidateInputs& in, int rows_per_pass, uint64_t* bytes) {
  for (const auto& w : in.ledger.workspace)
    if (w.rows_per_pass == rows_per_pass) {
      *bytes = w.bytes;
      return true;
    }
  return false;
}

// Quotes of one kind whose scope matches the call, sorted by rows ascending.
// Other-scope entries are invisible here: a wall sample prices a candidate
// only on a scope match, and anomaly checks never compare across scopes.
std::vector<const StartupMeasurements::Quote*> matching_quotes(const StartupMeasurements& in, StartupMeasurements::Kind kind) {
  std::vector<const StartupMeasurements::Quote*> out;
  for (const auto& q : in.quotes)
    if (q.kind == kind && q.scope == in.scope && q.rows > 0 && q.ms >= 0) out.push_back(&q);
  std::sort(out.begin(), out.end(),
            [](const StartupMeasurements::Quote* a, const StartupMeasurements::Quote* b) { return a->rows < b->rows; });
  return out;
}

// Whether width rows lies inside the run's quoted [min, max] rows.
bool run_covers(const std::vector<const StartupMeasurements::Quote*>& run, int rows) {
  return !run.empty() && rows >= run.front()->rows && rows <= run.back()->rows;
}

// The run's quoted time at rows: the exact point, else linear interpolation
// between the bracketing points (same kind and scope throughout, mirroring
// PassCompute::at within the quoted interval).
double run_at(const std::vector<const StartupMeasurements::Quote*>& run, int rows) {
  // Caller guarantees run_covers(run, rows) and a non-empty run.
  if (run.size() == 1) return std::max(0.0, run.front()->ms);
  size_t lo = 0;
  while (lo + 1 < run.size() - 1 && run[lo + 1]->rows < rows) ++lo;
  const auto& a = *run[lo];
  const auto& b = *run[lo + 1];
  if (rows <= a.rows) return std::max(0.0, a.ms);
  if (rows >= b.rows) return std::max(0.0, b.ms);
  const double slope = (b.ms - a.ms) / double(b.rows - a.rows);
  return std::max(0.0, a.ms + slope * double(rows - a.rows));
}

// Overlap evidence at an exact width within one kind run: any entry there
// carries the flag. The flag is per entry, never inferred across widths.
bool run_overlap(const std::vector<const StartupMeasurements::Quote*>& run, int rows) {
  for (const auto* q : run)
    if (q->rows == rows && q->overlap_evidenced) return true;
  return false;
}

int qsa_start_of(const JointShape& shape, const PlanPoint& p) {
  const int sink = shape.qsa_sink();
  return sink > 0 ? sink : p.device_positions;
}

PlanPoint plan_of(const CandidateInputs& in, const LedgerQuote::Level& level, int rows_per_pass, double qsa_prior) {
  PlanPoint p;
  p.experts = level.gpu_experts_per_layer;
  p.device_positions = level.device_positions;
  p.hosted = level.hosted_copies;
  p.strata_from = level.strata_from;
  p.rows = rows_per_pass;
  p.qsa_round = qsa_prior;
  p.qsa_prompt = qsa_prior;
  p.max_ctx = in.workload.ctx;
  return p;
}

std::string candidate_id_of(const LedgerQuote::Level& level, int rows_per_pass) {
  char buf[160];
  std::snprintf(buf, sizeof(buf), "L%d/E%d/D%d/H%d/S%d/R%d", level.gpu_layers,
                level.gpu_experts_per_layer, level.device_positions, level.hosted_copies,
                level.strata_from, rows_per_pass);
  return buf;
}

bool decode_bound_holds(const JointShape& shape, const PlanPoint& p, const CandidateInputs& in, double rate,
                        double tokens_per_round, int decode_rows) {
  const double target_tok_s = in.workload.target_tok_s;
  if (!(target_tok_s > 0)) return true;
  // Units: rate is bytes/ms, target is tokens/s, so the round budget is
  // 1000 * rate * tokens_per_round / target_tok_s bytes a round. The caller
  // resolves the geometry (explicit plain decode or speculative yield) and
  // refuses unknown geometry before this runs, so these are measured.
  const double tpr = tokens_per_round;
  const double budget = 1000.0 * tpr * rate / target_tok_s;
  const int begin = in.workload.prompt_start + in.workload.prompt_rows;
  const int end = begin + in.workload.decode_tokens;
  if (end <= begin) return true;
  const int rows = decode_rows;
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

// Suspect timing pairs within one kind run of one scope: a wider width
// slower per row than a narrower one. Less amortization must not cost more a
// row, so either endpoint (or the interval between them) is unphysical.
// Kinds and scopes never compare across.
std::vector<WiderIsSlower> find_timing_anomalies(const std::vector<const StartupMeasurements::Quote*>& run,
                                                 StartupMeasurements::Kind kind, const std::string& scope) {
  std::vector<WiderIsSlower> out;
  for (size_t i = 1; i < run.size(); ++i) {
    const auto& narrow = *run[i - 1];
    const auto& wide = *run[i];
    if (narrow.rows <= 0 || wide.rows <= narrow.rows) continue;
    const double narrow_per_row = narrow.ms / double(narrow.rows);
    const double wide_per_row = wide.ms / double(wide.rows);
    if (wide_per_row > narrow_per_row)
      out.push_back({kind, scope, narrow.rows, wide.rows, narrow_per_row, wide_per_row});
  }
  return out;
}

// Whether a priced pass of `tail` rows draws its cost from a suspect
// interval of the same timing kind: the quoted (or interpolated) time there
// is unphysical, so the candidate is marked. Marking never changes the order.
bool uses_timing_looks_wrong(int tail, const std::vector<WiderIsSlower>& anomalies, StartupMeasurements::Kind kind) {
  for (const auto& a : anomalies)
    if (a.kind == kind && tail >= a.narrower_rows && tail <= a.wider_rows) return true;
  return false;
}

}  // namespace

std::string offload_candidate_name(const OffloadCandidate& p) { return p.candidate_id; }

std::vector<int> candidate_row_grid(const CandidateInputs& in) {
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

std::vector<OffloadCandidate> rank_candidates(const CandidateInputs& in, std::vector<RejectedCandidate>* refused,
                                    std::vector<WiderIsSlower>* anomalies) {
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
    if (a.gpu_layers != b.gpu_layers || a.device_positions != b.device_positions ||
        a.hosted_copies != b.hosted_copies || a.strata_from != b.strata_from) {
      refuse("", "mixed layer/KV scope: P0 ranks one layer placement and K/V layout only");
      return {};
    }
  }

  // No guessed rates or rooms: the link rate is measured (0/negative is
  // unknown, never the old 16 GB/s fallback) and the host budget comes only
  // from an explicit quote (nullopt is unknown, never unbounded; a measured
  // 0 is real room, and candidates with no host need still fit).
  if (!(in.measured.link.bytes_per_ms > 0)) {
    refuse("", "no measured link rate: link bytes_per_ms is missing or not positive");
    return {};
  }
  if (!in.ledger.host_budget) {
    refuse("", "no host budget quote: host room is unknown, never unbounded");
    return {};
  }
  // Decode geometry where decode runs: explicit plain decode (exact 1
  // token in 1 row a round) or explicit speculative geometry (positive
  // decode_rows and tokens_per_round). Unset means unset: omitted geometry
  // refuses where decode runs, and plain decode beside explicit rows or
  // yield is contradictory.
  double tokens_per_round = 1.0;
  int decode_rows = 1;
  if (in.workload.decode_tokens > 0) {
    if (in.workload.plain_decode) {
      if (in.workload.decode_rows || in.workload.tokens_per_round) {
        refuse("", "contradictory decode geometry: plain decode takes no rows or yield");
        return {};
      }
    } else {
      if (!in.workload.decode_rows || *in.workload.decode_rows < 1 ||
          !in.workload.tokens_per_round || !(*in.workload.tokens_per_round > 0)) {
        refuse("", "no decode geometry quote: decode_rows and tokens_per_round must be positive where decode runs");
        return {};
      }
      decode_rows = *in.workload.decode_rows;
      tokens_per_round = *in.workload.tokens_per_round;
    }
  }

  // Suspect measurements are reported even where nothing ranks; they never
  // change the order. Each kind run in the call's scope is checked within
  // itself: kinds and scopes never compare across.
  using Kind = StartupMeasurements::Kind;
  const std::vector<const StartupMeasurements::Quote*> wall_run = matching_quotes(in.measured, Kind::wall_end_to_end);
  const std::vector<const StartupMeasurements::Quote*> compute_run = matching_quotes(in.measured, Kind::compute_only);
  const std::vector<const StartupMeasurements::Quote*> bound_run = matching_quotes(in.measured, Kind::compute_lower_bound);
  std::vector<WiderIsSlower> suspect =
      find_timing_anomalies(wall_run, Kind::wall_end_to_end, in.measured.scope);
  for (const auto& a : find_timing_anomalies(compute_run, Kind::compute_only, in.measured.scope))
    suspect.push_back(a);
  for (const auto& a : find_timing_anomalies(bound_run, Kind::compute_lower_bound, in.measured.scope))
    suspect.push_back(a);
  if (anomalies) *anomalies = suspect;

  const double rate = in.measured.link.bytes_per_ms;
  const std::vector<int> grid = candidate_row_grid(in);
  if (grid.empty()) return {};

  const int ctx = in.workload.ctx;
  const int reused = std::max(0, in.workload.prompt_start);
  const int begin = reused + in.workload.prompt_rows;
  const int end = begin + std::max(0, in.workload.decode_tokens);
  RequestSpan span;
  span.reused = reused;
  span.begin = begin;
  span.end = std::max(begin, end);
  span.tokens_per_round = tokens_per_round;
  span.rows = decode_rows;

  std::vector<OffloadCandidate> priced, partial;
  for (const LedgerQuote::Level& level : in.ledger.levels) {
    if (level.gpu_experts_per_layer < 0 || level.gpu_layers < 0) continue;
    const double qsa_prior = qsa_prior_row_bytes(in.shape, level.device_positions, ctx);
    // Host feasibility is rows-independent: check once per level. A missing
    // budget refused above; a measured 0 fits only zero host need.
    const uint64_t host_need = sat_add(level.host_bytes, in.ledger.session.host_bytes);
    if (host_need > *in.ledger.host_budget) continue;
    for (const int rows_per_pass : grid) {
      const std::string id = candidate_id_of(level, rows_per_pass);
      uint64_t ws = 0;
      if (!workspace_at(in, rows_per_pass, &ws)) {
        refuse(id, "no workspace quote for " + std::to_string(rows_per_pass) + " rows");
        continue;
      }
      const uint64_t need = sat_add(sat_add(level.device_bytes, in.ledger.session.device_bytes), ws);
      if (need > in.ledger.free_vram) continue;
      const PlanPoint p = plan_of(in, level, rows_per_pass, qsa_prior);
      if (!decode_bound_holds(in.shape, p, in, rate, tokens_per_round, decode_rows)) continue;
      // Full passes outside every matching-scope quoted interval are
      // refused: no extrapolation for a deliberate width choice. With no
      // matching quotes at all the width is unquoted, not refused: it
      // trails as a link-only partial (see below).
      const bool in_wall = run_covers(wall_run, rows_per_pass);
      const bool in_compute = run_covers(compute_run, rows_per_pass);
      const bool in_bound = run_covers(bound_run, rows_per_pass);
      const bool any_quotes = !wall_run.empty() || !compute_run.empty() || !bound_run.empty();
      if (any_quotes && !in_wall && !in_compute && !in_bound) {
        refuse(id, "no wall, compute, or bound quote for " + std::to_string(rows_per_pass) + " rows");
        continue;
      }

      OffloadCandidate out;
      out.candidate_id = id;
      out.gpu_layers = level.gpu_layers;
      out.gpu_experts_per_layer = level.gpu_experts_per_layer;
      out.rows_per_pass = rows_per_pass;
      out.workspace_quoted = true;
      double priced_prefill_ms = 0, link_bytes = 0, partial_link_ms = 0;
      bool covered = true, compute_quoted = true, timing_looks_wrong = false;
      for (int at = reused; at < begin;) {
        const int tail = std::min(rows_per_pass, begin - at);
        const double pass_link = prefill_link_bytes(in.shape, rows_per_pass, p, at, at + tail);
        const double pass_link_ms = pass_link / rate;
        partial_link_ms += pass_link_ms;
        link_bytes += pass_link;
        const bool tail_in_wall = run_covers(wall_run, tail);
        const bool tail_in_compute = run_covers(compute_run, tail);
        const bool tail_in_bound = run_covers(bound_run, tail);
        if (tail_in_wall) {
          // A matching scoped wall quote is the pass's whole cost, priced
          // once: the wall sample already holds whatever the transfer cost.
          // It proves nothing about coverage, so coverage stays unknown.
          priced_prefill_ms += run_at(wall_run, tail);
          covered = false;
          if (uses_timing_looks_wrong(tail, suspect, Kind::wall_end_to_end)) timing_looks_wrong = true;
        } else if (tail_in_compute) {
          const double pass_compute = run_at(compute_run, tail);
          if (run_overlap(compute_run, tail)) {
            // Evidenced overlap: the transfer can run alongside compute.
            priced_prefill_ms += std::max(pass_compute, pass_link_ms);
            if (pass_link > pass_compute * rate + 1e-6) covered = false;
          } else {
            // Unproven overlap: compute plus the candidate's transfer, serial.
            priced_prefill_ms += pass_compute + pass_link_ms;
            covered = false;
          }
          if (uses_timing_looks_wrong(tail, suspect, Kind::compute_only)) timing_looks_wrong = true;
        } else if (tail_in_bound) {
          // A lower bound proves no exact total: the pass prices nothing,
          // but coverage is known where overlap is evidenced and the bound
          // covers the link. The candidate still trails as a partial.
          if (!(run_overlap(bound_run, tail) && pass_link <= run_at(bound_run, tail) * rate + 1e-6))
            covered = false;
          compute_quoted = false;
          if (uses_timing_looks_wrong(tail, suspect, Kind::compute_lower_bound)) timing_looks_wrong = true;
        } else {
          // Unmeasured tail (or no curve at all): the link subtotal stays
          // known, but no compute term enters the total: coverage unknown.
          compute_quoted = false;
          covered = false;
        }
        at += tail;
      }
      span.chunk = rows_per_pass;
      const double decode_ms =
          in.workload.decode_tokens > 0 ? request_cost(in.shape, p, span, in.measured.link).decode_ms : 0.0;
      double switch_ms = 0;
      if (in.current.present) {
        // Each direction at its own measured rate, from the quote: a
        // same-size page exchange moves both ways on a zero net change, so
        // the net device-byte change alone never prices a move. Switch
        // pricing is skipped only for an explicit zero move (both directions
        // quoted 0), or for a verified identity match (the current
        // candidate_id equals the candidate's) with no contradictory nonzero
        // directional bytes quoted. Equal counts and equal device bytes alone
        // never prove nothing moved.
        const bool verified =
            !in.current.candidate_id.empty() && in.current.candidate_id == id;
        const bool has_both = level.download_bytes && level.upload_bytes;
        const bool explicit_zero =
            has_both && *level.download_bytes == 0 && *level.upload_bytes == 0;
        const bool contradicts =
            (level.download_bytes && *level.download_bytes > 0) ||
            (level.upload_bytes && *level.upload_bytes > 0);
        if (!explicit_zero && !(verified && !contradicts)) {
          if (!has_both) {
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
      }
      out.decode_ms = decode_ms;
      out.switch_ms = switch_ms;
      out.link_bytes = link_bytes;
      out.partial_link_ms = partial_link_ms;
      out.covered = covered;
      out.compute_quoted = compute_quoted;
      out.timing_looks_wrong = timing_looks_wrong;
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
  auto collapse_priced = [](std::vector<OffloadCandidate>& v) {
    std::sort(v.begin(), v.end(), [](const OffloadCandidate& a, const OffloadCandidate& b) {
      if (a.candidate_id != b.candidate_id) return a.candidate_id < b.candidate_id;
      return *a.whole_ms < *b.whole_ms;
    });
    v.erase(std::unique(v.begin(), v.end(),
                        [](const OffloadCandidate& a, const OffloadCandidate& b) { return a.candidate_id == b.candidate_id; }),
            v.end());
  };
  auto collapse_partial = [](std::vector<OffloadCandidate>& v) {
    std::sort(v.begin(), v.end(),
              [](const OffloadCandidate& a, const OffloadCandidate& b) { return a.candidate_id < b.candidate_id; });
    v.erase(std::unique(v.begin(), v.end(),
                        [](const OffloadCandidate& a, const OffloadCandidate& b) { return a.candidate_id == b.candidate_id; }),
            v.end());
  };
  collapse_priced(priced);
  collapse_partial(partial);
  if (priced.empty() && partial.empty()) return {};

  // Deterministic total orders. Strictly cheaper wins, however small the
  // margin; exact ties sort by stable candidate_id. Partial candidates trail by
  // their known subtotal (decode + switch + link-only prefill): diagnostics,
  // not commensurate fallbacks.
  auto by_cost = [](const OffloadCandidate& a, const OffloadCandidate& b) {
    if (*a.whole_ms != *b.whole_ms) return *a.whole_ms < *b.whole_ms;
    return a.candidate_id < b.candidate_id;
  };
  auto by_known = [](const OffloadCandidate& a, const OffloadCandidate& b) {
    const double ka = a.decode_ms + a.switch_ms + a.partial_link_ms;
    const double kb = b.decode_ms + b.switch_ms + b.partial_link_ms;
    if (ka != kb) return ka < kb;
    return a.candidate_id < b.candidate_id;
  };
  std::sort(priced.begin(), priced.end(), by_cost);
  std::sort(partial.begin(), partial.end(), by_known);
  std::vector<OffloadCandidate> ranked;
  ranked.reserve(priced.size() + partial.size());
  for (const auto& c : priced) ranked.push_back(c);
  for (const auto& c : partial) ranked.push_back(c);
  return ranked;
}

}  // namespace flyx::plan
