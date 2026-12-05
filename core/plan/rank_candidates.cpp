// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/rank_candidates.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <map>
#include <numeric>

#include "core/plan/residency_fitter.h"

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

// Placement prefix (L/E/D/H/S, without /R): used ONLY to group full-width
// passes across nominal widths in WiderIsSlower; wall and overlap quotes bind
// strictly to the full candidate_id including /R<rows_per_pass>.
std::string level_id_of(const LedgerQuote::Level& level) {
  char buf[160];
  std::snprintf(buf, sizeof(buf), "L%d/E%d/D%d/H%d/S%d", level.gpu_layers, level.gpu_experts_per_layer,
                level.device_positions, level.hosted_copies, level.strata_from);
  return buf;
}

// Parses a full candidate_id (".../R<nominal>") into its placement prefix and
// positive nominal rows_per_pass. Returns false if /R is absent or malformed.
bool parse_nominal_rows(const std::string& candidate_id, std::string* level_prefix, int* nominal_rows) {
  const size_t pos = candidate_id.rfind("/R");
  if (pos == std::string::npos || pos == 0 || pos + 2 >= candidate_id.size()) return false;
  int64_t val = 0;
  for (size_t i = pos + 2; i < candidate_id.size(); ++i) {
    const char c = candidate_id[i];
    if (c < '0' || c > '9') return false;
    val = val * 10 + (c - '0');
    if (val > INT32_MAX) return false;
  }
  if (val <= 0) return false;
  if (level_prefix) *level_prefix = candidate_id.substr(0, pos);
  if (nominal_rows) *nominal_rows = int(val);
  return true;
}

// Quote sanity: matching scope, positive rows, and finite non-negative timing.
// Non-finite (NaN / +-Inf) or negative timings are rejected everywhere.
bool valid_quote(const StartupMeasurements::Quote& q, const std::string& scope) {
  return q.scope == scope && q.rows > 0 && std::isfinite(q.ms) && q.ms >= 0.0;
}

// One selected sample: the entry's ms plus whether THAT entry grants
// overlap. Overlap is never borrowed from a second entry and never inferred
// across widths or candidates: it holds only where the single selected entry
// carries overlap_evidenced with exact full candidate_id and pass position.
struct Sample {
  double ms = 0;
  bool overlap = false;
  bool found = false;
};

// Whether an entry may price serial compute for this full candidate and pass:
// an entry set for another candidate or position never prices here (unknown
// identity on the entry is the legacy fallback and may price serially, but
// never wall time and never overlap credit).
bool serial_compatible(const StartupMeasurements::Quote& q, const std::string& scope, const std::string& id,
                       int at) {
  if (!valid_quote(q, scope)) return false;
  if (!q.candidate_id.empty() && q.candidate_id != id) return false;
  if (q.pass_pos && *q.pass_pos != at) return false;
  return true;
}

// Exact wall price for this full candidate_id, pass position, and actual pass
// rows: non-empty exact full candidate_id match, explicit exact pass position,
// exact measured rows. No interpolation, no wildcard: an untargeted or
// stripped-prefix wall entry is a miss.
Sample select_wall(const std::vector<StartupMeasurements::Quote>& quotes, const std::string& scope,
                   const std::string& id, int at, int pass_rows) {
  for (const auto& q : quotes) {
    if (q.kind != StartupMeasurements::Kind::wall_end_to_end || !valid_quote(q, scope)) continue;
    if (q.candidate_id.empty() || q.candidate_id != id) continue;
    if (!q.pass_pos || *q.pass_pos != at) continue;
    if (q.rows != pass_rows) continue;
    return {q.ms, false, true};
  }
  return {};
}

// Compute (or bound) price for this full candidate_id, pass position, and
// actual pass rows: the exact entry where one carries this full candidate_id
// and position, else linear interpolation between bracketing entries of one
// compatible identity group (most identified first). Overlap comes only from a
// strict exact-identity match unanimously carrying it; interpolated widths
// never claim overlap.
Sample select_compute(const std::vector<StartupMeasurements::Quote>& quotes, StartupMeasurements::Kind kind,
                      const std::string& scope, const std::string& id, int at, int pass_rows) {
  std::vector<const StartupMeasurements::Quote*> exact;
  for (const auto& q : quotes) {
    if (q.kind != kind) continue;
    if (!serial_compatible(q, scope, id, at)) continue;
    if (q.rows == pass_rows) exact.push_back(&q);
  }
  if (!exact.empty()) {
    // Prefer exact full candidate_id + pass_pos over less-identified entries;
    // overlap holds only where strict matches unanimously carry overlap_evidenced.
    const StartupMeasurements::Quote* strict = nullptr;
    bool overlap = true;
    for (const auto* q : exact) {
      if (!q->candidate_id.empty() && q->candidate_id == id && q->pass_pos && *q->pass_pos == at) {
        if (!strict) strict = q;
        if (!q->overlap_evidenced) overlap = false;
      }
    }
    if (strict) return {strict->ms, overlap, true};
    for (const auto* q : exact)
      if (q->candidate_id == id) return {q->ms, false, true};
    for (const auto* q : exact)
      if (q->pass_pos && *q->pass_pos == at) return {q->ms, false, true};
    return {exact.front()->ms, false, true};
  }
  // Interpolation groups, most identified first; endpoints must share one
  // compatible identity group, and interpolated widths earn no overlap.
  struct Key {
    std::string id;
    std::optional<int> pos;
  };
  const Key keys[] = {{id, at}, {id, std::nullopt}, {"", at}, {"", std::nullopt}};
  for (const auto& key : keys) {
    const StartupMeasurements::Quote* lo = nullptr;
    const StartupMeasurements::Quote* hi = nullptr;
    for (const auto& q : quotes) {
      if (q.kind != kind) continue;
      if (!serial_compatible(q, scope, id, at)) continue;
      if (q.candidate_id != key.id) continue;
      if (q.pass_pos != key.pos) continue;
      if (q.rows < pass_rows && (!lo || q.rows > lo->rows)) lo = &q;
      if (q.rows > pass_rows && (!hi || q.rows < hi->rows)) hi = &q;
    }
    if (lo && hi) {
      const double slope = (hi->ms - lo->ms) / double(hi->rows - lo->rows);
      const double ms = lo->ms + slope * double(pass_rows - lo->rows);
      if (std::isfinite(ms) && ms >= 0.0) return {ms, false, true};
    }
  }
  return {};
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
  if (!std::isfinite(budget) || budget < 0.0) return false;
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
    if (!std::isfinite(bytes) || bytes < 0.0 || bytes > budget + 1e-6) return false;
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

// Wider-is-slower pairs within one kind, scope, comparable identity, and pass
// position: a wider width slower per row than a narrower one. Quotes compare
// within the same exact candidate_id (e.g. tail vs full pass on one candidate,
// or unidentified compute curves), and full-width passes (q.rows == nominal
// rows of .../R<nominal>) also compare across nominal widths of the same
// placement prefix and pass position. Kinds, scopes, placements, and positions
// never compare across. Lower bounds are coverage evidence only and are never
// checked here.
std::vector<WiderIsSlower> find_timing_anomalies(const std::vector<StartupMeasurements::Quote>& quotes,
                                                 StartupMeasurements::Kind kind, const std::string& scope) {
  struct Key {
    std::string id;
    std::optional<int> pos;
    bool operator<(const Key& o) const {
      if (id != o.id) return id < o.id;
      return pos < o.pos;
    }
  };
  std::map<Key, std::vector<const StartupMeasurements::Quote*>> groups;
  std::map<Key, std::vector<const StartupMeasurements::Quote*>> full_width_groups;
  for (const auto& q : quotes) {
    if (q.kind != kind || !valid_quote(q, scope)) continue;
    std::string level_prefix;
    int nominal_rows = 0;
    const bool has_full_id = parse_nominal_rows(q.candidate_id, &level_prefix, &nominal_rows);
    if (kind == StartupMeasurements::Kind::wall_end_to_end) {
      if (!has_full_id || !q.pass_pos) continue;
    } else {
      if (!q.candidate_id.empty() && !has_full_id) continue;
    }
    groups[{q.candidate_id, q.pass_pos}].push_back(&q);
    if (has_full_id && q.rows == nominal_rows) {
      full_width_groups[{level_prefix, q.pass_pos}].push_back(&q);
    }
  }
  std::vector<WiderIsSlower> out;
  auto check_groups = [&](std::map<Key, std::vector<const StartupMeasurements::Quote*>>& map) {
    for (auto& [key, run] : map) {
      std::stable_sort(run.begin(), run.end(), [](const StartupMeasurements::Quote* a, const StartupMeasurements::Quote* b) {
        return a->rows < b->rows;
      });
      run.erase(std::unique(run.begin(), run.end(),
                            [](const StartupMeasurements::Quote* a, const StartupMeasurements::Quote* b) {
                              return a->rows == b->rows;
                            }),
                run.end());
      for (size_t i = 1; i < run.size(); ++i) {
        const auto& narrow = *run[i - 1];
        const auto& wide = *run[i];
        if (narrow.rows <= 0 || wide.rows <= narrow.rows) continue;
        const double narrow_per_row = narrow.ms / double(narrow.rows);
        const double wide_per_row = wide.ms / double(wide.rows);
        if (std::isfinite(narrow_per_row) && std::isfinite(wide_per_row) && wide_per_row > narrow_per_row)
          out.push_back({kind, scope, key.id, key.pos, narrow.rows, wide.rows, narrow_per_row, wide_per_row});
      }
    }
  };
  check_groups(groups);
  check_groups(full_width_groups);
  return out;
}

// Whether a priced pass of `tail` rows draws its cost from a suspect
// interval of the same timing kind, candidate/placement, and pass position:
// the quoted (or interpolated) time there is unphysical, so the candidate is
// marked. Marking never changes the order.
bool uses_timing_looks_wrong(int tail, int rows_per_pass, const std::vector<WiderIsSlower>& anomalies,
                             StartupMeasurements::Kind kind, const std::string& id, const std::string& level_id,
                             int at) {
  for (const auto& a : anomalies) {
    if (a.kind != kind) continue;
    if (a.pass_pos && *a.pass_pos != at) continue;
    if (a.candidate_id.empty() || a.candidate_id == id) {
      if (tail >= a.narrower_rows && tail <= a.wider_rows) return true;
    } else if (a.candidate_id == level_id) {
      if (tail == rows_per_pass && (tail == a.narrower_rows || tail == a.wider_rows)) return true;
    }
  }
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
    if (refused) refused->push_back({id, 0, reason});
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
  if (!std::isfinite(in.measured.link.bytes_per_ms) || !(in.measured.link.bytes_per_ms > 0)) {
    refuse("", "no measured link rate: link bytes_per_ms is missing or not positive");
    return {};
  }
  if (!std::isfinite(in.measured.link.cold_cost) || in.measured.link.cold_cost < 0 ||
      !std::isfinite(in.measured.link.other_cost) || in.measured.link.other_cost < 0) {
    refuse("", "invalid link cost multiplier: cold_cost and other_cost must be finite and non-negative");
    return {};
  }
  if (!std::isfinite(in.workload.target_tok_s) || in.workload.target_tok_s < 0) {
    refuse("", "invalid decode bound: target_tok_s must be finite and non-negative");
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
          !in.workload.tokens_per_round || !std::isfinite(*in.workload.tokens_per_round) ||
          !(*in.workload.tokens_per_round > 0)) {
        refuse("", "no decode geometry quote: decode_rows and tokens_per_round must be positive where decode runs");
        return {};
      }
      decode_rows = *in.workload.decode_rows;
      tokens_per_round = *in.workload.tokens_per_round;
    }
  }

  // Wider-is-slower pairs are reported even where nothing ranks; they never
  // change the order. Wall and compute quotes are checked within their own
  // kind, scope, comparable identity, and pass position; lower bounds are
  // coverage evidence only and never flag.
  using Kind = StartupMeasurements::Kind;
  std::vector<WiderIsSlower> suspect =
      find_timing_anomalies(in.measured.quotes, Kind::wall_end_to_end, in.measured.scope);
  for (const auto& a : find_timing_anomalies(in.measured.quotes, Kind::compute_only, in.measured.scope))
    suspect.push_back(a);
  if (anomalies) *anomalies = suspect;
  auto any_scoped_quotes = [&] {
    for (const auto& q : in.measured.quotes)
      if (valid_quote(q, in.measured.scope)) return true;
    return false;
  };
  const bool any_quotes = any_scoped_quotes();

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

  std::vector<OffloadCandidate> priced;
  for (const LedgerQuote::Level& level : in.ledger.levels) {
    if (level.gpu_experts_per_layer < 0 || level.gpu_layers < 0) continue;
    const std::string level_id = level_id_of(level);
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
      OffloadCandidate out;
      out.candidate_id = id;
      out.gpu_layers = level.gpu_layers;
      out.gpu_experts_per_layer = level.gpu_experts_per_layer;
      out.rows_per_pass = rows_per_pass;
      out.workspace_quoted = true;
      double priced_prefill_ms = 0, link_bytes = 0, partial_link_ms = 0;
      bool covered = true, compute_quoted = true, timing_looks_wrong = false;
      bool link_valid = true;
      int first_missing_pos = -1, first_missing_rows = 0;
      int first_bound_pos = -1, first_bound_rows = 0;
      // Validate and price every pass that actually executes (at, tail).
      // Only candidates with matching wall_end_to_end or compute_only timing
      // for every executed pass enter ranked output; missing passes (including
      // prompt-forced tails and empty scopes) and lower-bound-only passes
      // refuse into *refused with exact position, row count, and diagnostics.
      for (int at = reused; at < begin;) {
        const int tail = std::min(rows_per_pass, begin - at);
        const double pass_link = prefill_link_bytes(in.shape, rows_per_pass, p, at, at + tail);
        const double pass_link_ms = pass_link / rate;
        if (!std::isfinite(pass_link) || pass_link < 0 || !std::isfinite(pass_link_ms) || pass_link_ms < 0) {
          link_valid = false;
          break;
        }
        partial_link_ms += pass_link_ms;
        link_bytes += pass_link;
        const Sample wall =
            select_wall(in.measured.quotes, in.measured.scope, id, at, tail);
        if (wall.found) {
          // An exact wall match (full candidate_id, position, actual rows) is
          // the pass's whole cost, priced once: the wall sample already holds
          // whatever the transfer cost. It proves nothing about coverage, so
          // coverage stays unknown.
          priced_prefill_ms += wall.ms;
          covered = false;
          if (uses_timing_looks_wrong(tail, rows_per_pass, suspect, Kind::wall_end_to_end, id, level_id, at))
            timing_looks_wrong = true;
        } else {
          const Sample compute = select_compute(in.measured.quotes, Kind::compute_only, in.measured.scope, id,
                                                at, tail);
          if (compute.found) {
            if (compute.overlap) {
              // Evidenced overlap on this exact sample: the transfer can run
              // alongside compute.
              priced_prefill_ms += std::max(compute.ms, pass_link_ms);
              if (pass_link > compute.ms * rate + 1e-6) covered = false;
            } else {
              // Unproven overlap: compute plus the candidate's transfer, serial.
              priced_prefill_ms += compute.ms + pass_link_ms;
              covered = false;
            }
            if (uses_timing_looks_wrong(tail, rows_per_pass, suspect, Kind::compute_only, id, level_id, at))
              timing_looks_wrong = true;
          } else {
            const Sample bound = select_compute(in.measured.quotes, Kind::compute_lower_bound, in.measured.scope,
                                                id, at, tail);
            if (bound.found) {
              // A lower bound proves no exact total: coverage is tracked for
              // diagnostic reporting, and the candidate is refused below.
              if (!(bound.overlap && pass_link <= bound.ms * rate + 1e-6)) covered = false;
              if (first_bound_pos < 0) {
                first_bound_pos = at;
                first_bound_rows = tail;
              }
              compute_quoted = false;
            } else {
              // Unmeasured pass (missing quote or empty scope): refused below.
              if (first_missing_pos < 0) {
                first_missing_pos = at;
                first_missing_rows = tail;
              }
              compute_quoted = false;
              covered = false;
            }
          }
        }
        at += tail;
      }
      if (!link_valid) continue;
      if (first_missing_pos >= 0) {
        char reason[256];
        if (!any_quotes) {
          std::snprintf(reason, sizeof(reason),
                        "no timing evidence (empty scope) at position %d (%d rows); link subtotal %.3f ms",
                        first_missing_pos, first_missing_rows, partial_link_ms);
        } else {
          std::snprintf(reason, sizeof(reason),
                        "no timing evidence at position %d (%d rows); link subtotal %.3f ms",
                        first_missing_pos, first_missing_rows, partial_link_ms);
        }
        refuse(id, reason);
        continue;
      }
      if (first_bound_pos >= 0) {
        char reason[256];
        std::snprintf(
            reason, sizeof(reason),
            "compute lower bound only at position %d (%d rows): coverage %s (no exact total for ranking), link subtotal %.3f ms",
            first_bound_pos, first_bound_rows, covered ? "proven" : "unknown", partial_link_ms);
        refuse(id, reason);
        continue;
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
          if ((*level.download_bytes > 0 &&
               (!std::isfinite(down.bytes_per_ms) || !(down.bytes_per_ms > 0) ||
                !std::isfinite(down.fixed_ms) || down.fixed_ms < 0)) ||
              (*level.upload_bytes > 0 &&
               (!std::isfinite(up.bytes_per_ms) || !(up.bytes_per_ms > 0) ||
                !std::isfinite(up.fixed_ms) || up.fixed_ms < 0))) {
            refuse(id, "no measured page rate for the move's direction: quoted bytes need their direction's rate");
            continue;
          }
          if (*level.download_bytes > 0) switch_ms += pages_ms(*level.download_bytes, in.measured.link, PageWay::shrink);
          if (*level.upload_bytes > 0) switch_ms += pages_ms(*level.upload_bytes, in.measured.link, PageWay::grow);
        }
      }
      if (!std::isfinite(decode_ms) || decode_ms < 0 || !std::isfinite(switch_ms) || switch_ms < 0 ||
          !std::isfinite(link_bytes) || link_bytes < 0 || !std::isfinite(partial_link_ms) || partial_link_ms < 0) {
        continue;
      }
      out.decode_ms = decode_ms;
      out.switch_ms = switch_ms;
      out.link_bytes = link_bytes;
      out.partial_link_ms = partial_link_ms;
      out.covered = covered;
      out.compute_quoted = compute_quoted;
      out.timing_looks_wrong = timing_looks_wrong;
      if (!compute_quoted || !std::isfinite(priced_prefill_ms) || priced_prefill_ms < 0) continue;
      out.prefill_ms = priced_prefill_ms;
      out.whole_ms = priced_prefill_ms + switch_ms + decode_ms;
      if (!(*out.whole_ms >= 0) || !std::isfinite(*out.whole_ms)) continue;
      priced.push_back(out);
    }
  }

  // Collapse duplicate placements by id (same execution, several quotes):
  // keeps the cheapest engaged whole_ms.
  std::sort(priced.begin(), priced.end(), [](const OffloadCandidate& a, const OffloadCandidate& b) {
    if (a.candidate_id != b.candidate_id) return a.candidate_id < b.candidate_id;
    return *a.whole_ms < *b.whole_ms;
  });
  priced.erase(std::unique(priced.begin(), priced.end(),
                           [](const OffloadCandidate& a, const OffloadCandidate& b) {
                             return a.candidate_id == b.candidate_id;
                           }),
               priced.end());
  if (priced.empty()) return {};

  // Deterministic total order: strictly cheaper whole_ms first, exact ties by
  // stable candidate_id. Zero partial candidates ever appear in ranked.
  std::sort(priced.begin(), priced.end(), [](const OffloadCandidate& a, const OffloadCandidate& b) {
    if (*a.whole_ms != *b.whole_ms) return *a.whole_ms < *b.whole_ms;
    return a.candidate_id < b.candidate_id;
  });
  return priced;
}

// Frozen L2-fed entry point: ranks only L2-enumerated MemoryNeeded candidates.
// Never synthesizes candidate_ids and never expands widths via GridSpec: each
// candidate's rows_per_pass, workspace, capacity, traffic, and directional
// moves come from its CandidateQuote, and its candidate_id and epoch pass
// through unchanged. Capacity uses split rooms (pinned vs pageable with
// HostRoom::fits where both exist); pricing reuses the same first-principles
// timing/move rules as the PR1 overload above.
std::vector<OffloadCandidate> rank_candidates(const MemoryNeeded& needed, const StartupMeasurements& measured,
                                              const CandidateWorkload& workload, const ChosenCandidate& current,
                                              std::vector<RejectedCandidate>* refused,
                                              std::vector<WiderIsSlower>* anomalies) {
  auto reject = [&](const std::string& id, uint64_t epoch, const std::string& reason) {
    if (refused) refused->push_back({id, epoch, reason});
  };
  if (needed.candidates.empty()) {
    reject("", needed.epoch, "no L2-enumerated candidates to rank");
    return {};
  }
  if (workload.ctx <= 0) {
    for (const auto& q : needed.candidates) reject(q.candidate_id, q.epoch, "no session context");
    return {};
  }
  if (workload.prompt_rows < 0 || workload.decode_tokens < 0) {
    for (const auto& q : needed.candidates) reject(q.candidate_id, q.epoch, "negative prompt_rows or decode_tokens");
    return {};
  }
  if (!std::isfinite(measured.link.bytes_per_ms) || !(measured.link.bytes_per_ms > 0)) {
    for (const auto& q : needed.candidates)
      reject(q.candidate_id, q.epoch, "no measured link rate: link bytes_per_ms is missing or not positive");
    return {};
  }
  if (!std::isfinite(measured.link.cold_cost) || measured.link.cold_cost < 0 ||
      !std::isfinite(measured.link.other_cost) || measured.link.other_cost < 0) {
    for (const auto& q : needed.candidates) reject(q.candidate_id, q.epoch, "invalid link cost multiplier");
    return {};
  }
  if (!std::isfinite(workload.target_tok_s) || workload.target_tok_s < 0) {
    for (const auto& q : needed.candidates) reject(q.candidate_id, q.epoch, "invalid decode bound");
    return {};
  }
  double tokens_per_round = 1.0;
  int decode_rows = 1;
  if (workload.decode_tokens > 0) {
    if (workload.plain_decode) {
      if (workload.decode_rows || workload.tokens_per_round) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "contradictory decode geometry: plain decode takes no rows or yield");
        return {};
      }
    } else {
      if (!workload.decode_rows || *workload.decode_rows < 1 || !workload.tokens_per_round ||
          !std::isfinite(*workload.tokens_per_round) || !(*workload.tokens_per_round > 0)) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "no decode geometry quote: decode_rows and tokens_per_round must be positive");
        return {};
      }
      decode_rows = *workload.decode_rows;
      tokens_per_round = *workload.tokens_per_round;
    }
  }
  using Kind = StartupMeasurements::Kind;
  std::vector<WiderIsSlower> suspect =
      find_timing_anomalies(measured.quotes, Kind::wall_end_to_end, measured.scope);
  for (const auto& a : find_timing_anomalies(measured.quotes, Kind::compute_only, measured.scope)) suspect.push_back(a);
  if (anomalies) *anomalies = suspect;
  auto any_scoped_quotes = [&] {
    for (const auto& q : measured.quotes)
      if (valid_quote(q, measured.scope)) return true;
    return false;
  };
  const bool any_quotes = any_scoped_quotes();
  const double rate = measured.link.bytes_per_ms;
  const int ctx = workload.ctx;
  const int reused = std::max(0, workload.prompt_start);
  const int begin = reused + workload.prompt_rows;
  const int end = begin + std::max(0, workload.decode_tokens);
  RequestSpan span;
  span.reused = reused;
  span.begin = begin;
  span.end = std::max(begin, end);
  span.tokens_per_round = tokens_per_round;
  span.rows = decode_rows;
  // Split session line item from the ledger (pinned vs pageable). Unsplittable
  // legacy sessions are rejected explicitly, never stuffed into one room.
  uint64_t sess_device = 0, sess_pinned = 0, sess_pageable = 0;
  {
    const SessionMemoryUse& s = needed.ledger.session;
    if (s.host_bytes > 0 && s.host_pinned_bytes == 0 && s.host_pageable_bytes == 0) {
      for (const auto& qc : needed.candidates)
        reject(qc.candidate_id, qc.epoch,
               "unsplit session host_bytes: split pinned and pageable bytes required");
      return {};
    }
    sess_device = s.device_bytes;
    sess_pinned = s.host_pinned_bytes;
    sess_pageable = s.host_pageable_bytes;
  }
  const uint64_t free_vram = needed.ledger.free_vram;
  std::vector<OffloadCandidate> priced;
  for (const MemoryNeeded::CandidateQuote& q : needed.candidates) {
    const std::string& id = q.candidate_id;
    const uint64_t epoch = q.epoch;
    if (id.empty()) {
      reject("", epoch, "empty candidate_id: L2 must issue full identity");
      continue;
    }
    if (q.rows_per_pass <= 0) {
      reject(id, epoch, "no legal rows_per_pass enumerated for candidate");
      continue;
    }
    // Derive the placement prefix from the L2-issued id itself, never by
    // rebuilding L/E/D/H/S via snprintf, so order, path, and borrow axes in
    // the id stay authoritative for anomaly grouping.
    std::string level_id;
    int parsed_rows = 0;
    if (parse_nominal_rows(id, &level_id, &parsed_rows)) {
      // Full id carries its rows; prefix is everything before /R.
    } else {
      level_id = id;
    }
    // Capacity against its own room: device + session + workspace vs VRAM,
    // pinned vs pinned budget, pageable vs pageable budget, plus the
    // combined HostRoom::fits ceiling where both exist. Every infeasibility
    // is an explicit refusal carrying id and epoch for shadow.
    const uint64_t need_device = sat_add(sat_add(q.device_bytes, sess_device), q.workspace_bytes);
    if (need_device > free_vram) {
      char reason[256];
      std::snprintf(reason, sizeof(reason), "over device budget: need %llu > free %llu",
                    static_cast<unsigned long long>(need_device),
                    static_cast<unsigned long long>(free_vram));
      reject(id, epoch, reason);
      continue;
    }
    auto budget_has = [](const std::optional<uint64_t>& b) { return b.has_value(); };
    const bool pinned_uncapped =
        needed.pinned_host_budget && *needed.pinned_host_budget == UINT64_MAX;
    const bool pageable_uncapped =
        needed.pageable_host_budget && *needed.pageable_host_budget == UINT64_MAX;
    const uint64_t total_pinned = sat_add(q.host_pinned_bytes, sess_pinned);
    const uint64_t total_pageable = sat_add(q.host_pageable_bytes, sess_pageable);
    if (total_pinned > 0 && !budget_has(needed.pinned_host_budget) && !pinned_uncapped) {
      reject(id, epoch, "no pinned host budget quote: pinned room unknown, never unbounded");
      continue;
    }
    if (total_pageable > 0 && !budget_has(needed.pageable_host_budget) && !pageable_uncapped) {
      reject(id, epoch, "no pageable host budget quote: pageable room unknown, never unbounded");
      continue;
    }
    if (budget_has(needed.pinned_host_budget) && !pinned_uncapped) {
      if (total_pinned > *needed.pinned_host_budget) {
        char reason[256];
        std::snprintf(reason, sizeof(reason), "over pinned host budget: need %llu > room %llu",
                      static_cast<unsigned long long>(total_pinned),
                      static_cast<unsigned long long>(*needed.pinned_host_budget));
        reject(id, epoch, reason);
        continue;
      }
    }
    if (budget_has(needed.pageable_host_budget) && !pageable_uncapped) {
      if (total_pageable > *needed.pageable_host_budget) {
        char reason[256];
        std::snprintf(reason, sizeof(reason), "over pageable host budget: need %llu > room %llu",
                      static_cast<unsigned long long>(total_pageable),
                      static_cast<unsigned long long>(*needed.pageable_host_budget));
        reject(id, epoch, reason);
        continue;
      }
    }
    // Combined OS ceiling only where the OS reports one. HostRoom.pinned is
    // total OS RAM, not the CUDA pinned cap, so the CUDA cap never stands in
    // for it here.
    if (needed.total_host_budget) {
      const uint64_t pageable_room = (needed.pageable_host_budget &&
                                      *needed.pageable_host_budget != UINT64_MAX)
                                         ? *needed.pageable_host_budget
                                         : UINT64_MAX;
      const ResidencyFitter::HostRoom os_room{*needed.total_host_budget, pageable_room};
      if (!os_room.fits(total_pinned, total_pageable)) {
        reject(id, epoch, "over OS combined host budget");
        continue;
      }
    }
    const double qsa_prior = qsa_prior_row_bytes(needed.shape, q.device_positions, ctx);
    PlanPoint p;
    p.experts = q.gpu_experts_per_layer;
    p.device_positions = q.device_positions;
    p.hosted = q.hosted_copies;
    p.strata_from = q.kv_full_precision_rows;
    p.rows = q.rows_per_pass;
    // Per-candidate QSA traffic where quoted, else the shape prior where the
    // shape hosts QSA. Never substitutes capacity for traffic.
    if (q.qsa_round_bytes != 0 || q.qsa_prompt_bytes != 0) {
      p.qsa_round = double(q.qsa_round_bytes);
      p.qsa_prompt = double(q.qsa_prompt_bytes);
    } else if (needed.shape.qsa_sink() > 0) {
      p.qsa_round = qsa_prior;
      p.qsa_prompt = qsa_prior;
    } else {
      p.qsa_round = 0;
      p.qsa_prompt = 0;
    }
    p.max_ctx = workload.ctx;
    CandidateInputs bound_in;
    bound_in.shape = needed.shape;
    bound_in.measured = measured;
    bound_in.workload = workload;
    bound_in.current = current;
    if (!decode_bound_holds(needed.shape, p, bound_in, rate, tokens_per_round, decode_rows)) {
      reject(id, epoch, "decode bound fails: round link bytes exceed the target rate");
      continue;
    }
    OffloadCandidate out;
    out.candidate_id = id;
    out.quote_epoch = epoch;
    out.gpu_layers = q.gpu_layers;
    out.gpu_experts_per_layer = q.gpu_experts_per_layer;
    out.rows_per_pass = q.rows_per_pass;
    out.workspace_quoted = true;
    double priced_prefill_ms = 0, link_bytes = 0, partial_link_ms = 0;
    bool covered = true, compute_quoted = true, timing_looks_wrong = false;
    bool link_valid = true;
    int first_missing_pos = -1, first_missing_rows = 0;
    int first_bound_pos = -1, first_bound_rows = 0;
    const int rows_per_pass = q.rows_per_pass;
    for (int at = reused; at < begin;) {
      const int tail = std::min(rows_per_pass, begin - at);
      const double pass_link = prefill_link_bytes(needed.shape, rows_per_pass, p, at, at + tail);
      const double pass_link_ms = pass_link / rate;
      if (!std::isfinite(pass_link) || pass_link < 0 || !std::isfinite(pass_link_ms) || pass_link_ms < 0) {
        link_valid = false;
        break;
      }
      partial_link_ms += pass_link_ms;
      link_bytes += pass_link;
      const Sample wall = select_wall(measured.quotes, measured.scope, id, at, tail);
      if (wall.found) {
        priced_prefill_ms += wall.ms;
        covered = false;
        if (uses_timing_looks_wrong(tail, rows_per_pass, suspect, Kind::wall_end_to_end, id, level_id, at))
          timing_looks_wrong = true;
      } else {
        const Sample compute = select_compute(measured.quotes, Kind::compute_only, measured.scope, id, at, tail);
        if (compute.found) {
          if (compute.overlap) {
            priced_prefill_ms += std::max(compute.ms, pass_link_ms);
            if (pass_link > compute.ms * rate + 1e-6) covered = false;
          } else {
            priced_prefill_ms += compute.ms + pass_link_ms;
            covered = false;
          }
          if (uses_timing_looks_wrong(tail, rows_per_pass, suspect, Kind::compute_only, id, level_id, at))
            timing_looks_wrong = true;
        } else {
          const Sample bound =
              select_compute(measured.quotes, Kind::compute_lower_bound, measured.scope, id, at, tail);
          if (bound.found) {
            if (!(bound.overlap && pass_link <= bound.ms * rate + 1e-6)) covered = false;
            if (first_bound_pos < 0) {
              first_bound_pos = at;
              first_bound_rows = tail;
            }
            compute_quoted = false;
          } else {
            if (first_missing_pos < 0) {
              first_missing_pos = at;
              first_missing_rows = tail;
            }
            compute_quoted = false;
            covered = false;
          }
        }
      }
      at += tail;
    }
    if (!link_valid) {
      reject(id, epoch, "invalid link bytes: non-finite or negative prefill link");
      continue;
    }
    if (first_missing_pos >= 0) {
      char reason[256];
      if (!any_quotes) {
        std::snprintf(reason, sizeof(reason),
                      "no timing evidence (empty scope) at position %d (%d rows); link subtotal %.3f ms",
                      first_missing_pos, first_missing_rows, partial_link_ms);
      } else {
        std::snprintf(reason, sizeof(reason), "no timing evidence at position %d (%d rows); link subtotal %.3f ms",
                      first_missing_pos, first_missing_rows, partial_link_ms);
      }
      reject(id, epoch, reason);
      continue;
    }
    if (first_bound_pos >= 0) {
      char reason[256];
      std::snprintf(
          reason, sizeof(reason),
          "compute lower bound only at position %d (%d rows): coverage %s (no exact total for ranking), link subtotal %.3f ms",
          first_bound_pos, first_bound_rows, covered ? "proven" : "unknown", partial_link_ms);
      reject(id, epoch, reason);
      continue;
    }
    span.chunk = rows_per_pass;
    const double decode_ms =
        workload.decode_tokens > 0 ? request_cost(needed.shape, p, span, measured.link).decode_ms : 0.0;
    double switch_ms = 0;
    if (current.present) {
      const bool verified = !current.candidate_id.empty() && current.candidate_id == id;
      const bool has_both = q.download_bytes && q.upload_bytes;
      const bool explicit_zero = has_both && *q.download_bytes == 0 && *q.upload_bytes == 0;
      const bool contradicts =
          (q.download_bytes && *q.download_bytes > 0) || (q.upload_bytes && *q.upload_bytes > 0);
      if (!explicit_zero && !(verified && !contradicts)) {
        if (!has_both) {
          reject(id, epoch, "no transition quote: the move's download/upload bytes are unknown, never netted");
          continue;
        }
        const PageRate& down = measured.link.pages(PageWay::shrink);
        const PageRate& up = measured.link.pages(PageWay::grow);
        if ((*q.download_bytes > 0 &&
             (!std::isfinite(down.bytes_per_ms) || !(down.bytes_per_ms > 0) || !std::isfinite(down.fixed_ms) ||
              down.fixed_ms < 0)) ||
            (*q.upload_bytes > 0 &&
             (!std::isfinite(up.bytes_per_ms) || !(up.bytes_per_ms > 0) || !std::isfinite(up.fixed_ms) ||
              up.fixed_ms < 0))) {
          reject(id, epoch, "no measured page rate for the move's direction: quoted bytes need their direction's rate");
          continue;
        }
        if (*q.download_bytes > 0) switch_ms += pages_ms(*q.download_bytes, measured.link, PageWay::shrink);
        if (*q.upload_bytes > 0) switch_ms += pages_ms(*q.upload_bytes, measured.link, PageWay::grow);
      }
    }
    if (!std::isfinite(decode_ms) || decode_ms < 0 || !std::isfinite(switch_ms) || switch_ms < 0 ||
        !std::isfinite(link_bytes) || link_bytes < 0 || !std::isfinite(partial_link_ms) || partial_link_ms < 0) {
      reject(id, epoch, "non-finite or negative cost term: decode, switch, or link");
      continue;
    }
    out.decode_ms = decode_ms;
    out.switch_ms = switch_ms;
    out.link_bytes = link_bytes;
    out.partial_link_ms = partial_link_ms;
    out.covered = covered;
    out.compute_quoted = compute_quoted;
    out.timing_looks_wrong = timing_looks_wrong;
    if (!compute_quoted || !std::isfinite(priced_prefill_ms) || priced_prefill_ms < 0) {
      reject(id, epoch, "unpriced prefill: missing compute evidence with no exact total");
      continue;
    }
    out.prefill_ms = priced_prefill_ms;
    out.whole_ms = priced_prefill_ms + switch_ms + decode_ms;
    if (!(*out.whole_ms >= 0) || !std::isfinite(*out.whole_ms)) {
      reject(id, epoch, "non-finite whole_ms: decode, switch, or prefill");
      continue;
    }
    priced.push_back(out);
  }
  // Collapse duplicate placements by id, keeping the cheapest engaged whole_ms.
  std::sort(priced.begin(), priced.end(), [](const OffloadCandidate& a, const OffloadCandidate& b) {
    if (a.candidate_id != b.candidate_id) return a.candidate_id < b.candidate_id;
    return *a.whole_ms < *b.whole_ms;
  });
  priced.erase(std::unique(priced.begin(), priced.end(),
                           [](const OffloadCandidate& a, const OffloadCandidate& b) {
                             return a.candidate_id == b.candidate_id;
                           }),
               priced.end());
  if (priced.empty()) return {};
  // Deterministic total order: strictly cheaper whole_ms first, exact ties by
  // stable candidate_id. Zero partial candidates ever appear in ranked.
  std::sort(priced.begin(), priced.end(), [](const OffloadCandidate& a, const OffloadCandidate& b) {
    if (*a.whole_ms != *b.whole_ms) return *a.whole_ms < *b.whole_ms;
    return a.candidate_id < b.candidate_id;
  });
  return priced;
}

}  // namespace flyx::plan
