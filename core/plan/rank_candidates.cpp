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

bool valid_quote(const StartupMeasurements::Quote& q, const std::string& scope) {
  return q.scope == scope && q.rows > 0 && std::isfinite(q.ms) && q.ms >= 0.0;
}

struct Sample {
  double ms = 0;
  bool overlap = false;
  bool found = false;
};

bool serial_compatible(const StartupMeasurements::Quote& q, const std::string& scope, const std::string& id,
                       int at) {
  if (!valid_quote(q, scope)) return false;
  if (!q.candidate_id.empty() && q.candidate_id != id) return false;
  if (q.pass_pos && *q.pass_pos != at) return false;
  return true;
}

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

Sample select_compute(const std::vector<StartupMeasurements::Quote>& quotes, StartupMeasurements::Kind kind,
                      const std::string& scope, const std::string& id, int at, int pass_rows) {
  std::vector<const StartupMeasurements::Quote*> exact;
  for (const auto& q : quotes) {
    if (q.kind != kind) continue;
    if (!serial_compatible(q, scope, id, at)) continue;
    if (q.rows == pass_rows) exact.push_back(&q);
  }
  if (!exact.empty()) {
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

bool decode_bound_holds(const JointShape& shape, const PlanPoint& p, const CandidateWorkload& workload,
                        const LinkModel& link, double rate, double tokens_per_round, int decode_rows) {
  const double target_tok_s = workload.target_tok_s;
  if (!(target_tok_s > 0)) return true;
  const double tpr = tokens_per_round;
  const double budget = 1000.0 * tpr * rate / target_tok_s;
  if (!std::isfinite(budget) || budget < 0.0) return false;
  const int begin = workload.prompt_start + workload.prompt_rows;
  const int end = begin + workload.decode_tokens;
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
    const double bytes = round_link_bytes(shape, rows, p, v, link.cold_cost, link.other_cost);
    if (!std::isfinite(bytes) || bytes < 0.0 || bytes > budget + 1e-6) return false;
  }
  return true;
}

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
  if (workload.prompt_start < 0) {
    for (const auto& q : needed.candidates) reject(q.candidate_id, q.epoch, "negative prompt_start");
    return {};
  }
  if (workload.prompt_rows < 0 || workload.decode_tokens < 0) {
    for (const auto& q : needed.candidates) reject(q.candidate_id, q.epoch, "negative prompt_rows or decode_tokens");
    return {};
  }
  const int64_t span_end64 =
      int64_t(workload.prompt_start) + int64_t(workload.prompt_rows) + int64_t(workload.decode_tokens);
  if (span_end64 > int64_t(workload.ctx)) {
    for (const auto& q : needed.candidates) reject(q.candidate_id, q.epoch, "workload token span exceeds workload.ctx");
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
  // P4: prior validation. Unknown stays unknown: any missing or non-finite
  // prior input refuses every candidate, never defaulted.
  if (workload.prior.enabled) {
    if (workload.prior.scenarios.empty()) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "prior enabled but no scenarios quoted: unknown, never defaulted");
      return {};
    }
    double total_weight = 0;
    for (size_t si = 0; si < workload.prior.scenarios.size(); ++si) {
      const auto& s = workload.prior.scenarios[si];
      if (s.prompt_start < 0 || s.prompt_rows < 0 || s.decode_tokens < 0) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "prior scenario has negative prompt_start, prompt_rows, or decode_tokens");
        return {};
      }
      const int64_t s_end = int64_t(s.prompt_start) + int64_t(s.prompt_rows) + int64_t(s.decode_tokens);
      if (s_end > int64_t(workload.ctx)) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "prior scenario token span exceeds workload.ctx");
        return {};
      }
      if (!std::isfinite(s.weight) || !(s.weight > 0)) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "prior scenario weight is missing, non-finite, or not positive");
        return {};
      }
      if (!std::isfinite(s.target_tok_s) || s.target_tok_s < 0) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "prior scenario has invalid decode bound");
        return {};
      }
      if (s.decode_tokens > 0) {
        if (s.plain_decode) {
          if (s.decode_rows || s.tokens_per_round) {
            for (const auto& q : needed.candidates)
              reject(q.candidate_id, q.epoch,
                     "prior scenario contradictory decode geometry: plain decode takes no rows or yield");
            return {};
          }
        } else {
          if (!s.decode_rows || *s.decode_rows < 1 || !s.tokens_per_round ||
              !std::isfinite(*s.tokens_per_round) || !(*s.tokens_per_round > 0)) {
            for (const auto& q : needed.candidates)
              reject(q.candidate_id, q.epoch,
                     "prior scenario has no decode geometry quote: decode_rows and tokens_per_round must be positive");
            return {};
          }
        }
      }
      total_weight += s.weight;
      if (!std::isfinite(total_weight) || total_weight <= 0) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "prior scenario weights are non-finite or not positive");
        return {};
      }
    }
    if (!std::isfinite(total_weight) || !(total_weight > 0)) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "prior scenario weights are non-finite or not positive");
      return {};
    }
  }
  // P4: SLO baseline validation. Unknown stays unknown.
  if (workload.slo_baseline.has_value()) {
    const auto& b = *workload.slo_baseline;
    if (b.baseline_candidate_id.empty()) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "SLO baseline is missing its baseline candidate_id");
      return {};
    }
    if (b.baseline_decode_ms.has_value() &&
        (!std::isfinite(*b.baseline_decode_ms) || *b.baseline_decode_ms < 0)) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "SLO baseline decode time is non-finite or negative");
      return {};
    }
    if (b.baseline_ttft_ms.has_value() &&
        (!std::isfinite(*b.baseline_ttft_ms) || *b.baseline_ttft_ms < 0)) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "SLO baseline TTFT time is non-finite or negative");
      return {};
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
  const int reused = workload.prompt_start;
  const int begin = reused + workload.prompt_rows;
  const int end = int(span_end64);
  RequestSpan span;
  span.reused = reused;
  span.begin = begin;
  span.end = end;
  span.tokens_per_round = tokens_per_round;
  span.rows = decode_rows;
  const uint64_t free_vram = needed.free_vram;
  auto workspace_bytes_for = [&](int rows, uint64_t* out_bytes) -> bool {
    for (const auto& w : needed.workspace)
      if (w.rows_per_pass == rows) {
        if (out_bytes) *out_bytes = w.bytes;
        return true;
      }
    return false;
  };
  // P4: prices one prompt interval [scenario_reused, scenario_begin) at the
  // candidate's rows_per_pass with measured timing evidence only. Mirrors the
  // main prefill loop exactly so prior scenarios and the main workload share
  // one first-principles rule. Zero passes (empty interval) prices zero with
  // no timing needed. Missing or bound-only passes report their position,
  // row count, and link subtotal for refusal, never a partial total.
  // P5: order and path aware (layer-major cold once, CPU and hybrid rates).
  struct PrefillPrice {
    double prefill_ms = 0;
    double link_bytes = 0;
    double partial_link_ms = 0;
    bool covered = true;
    bool compute_quoted = true;
    bool timing_looks_wrong = false;
    bool ok = false;
    std::string refuse_reason;
  };
  auto price_prefill_range = [&](int scenario_reused, int scenario_begin, int rows_per_pass,
                                 const std::string& id, const std::string& level_id, const PlanPoint& p,
                                 PrefillOrder order, ColdExpertPath path,
                                 std::optional<double> cpu_rate,
                                 std::optional<double> hybrid_share) -> PrefillPrice {
    PrefillPrice out;
    double priced = 0, link_bytes = 0, partial = 0;
    bool covered = true, compute_quoted = true, wrong = false;
    bool link_valid = true;
    int first_missing_pos = -1, first_missing_rows = 0;
    int first_bound_pos = -1, first_bound_rows = 0;
    const int total_rows = scenario_begin - scenario_reused;
    const double cold_once =
        (order == PrefillOrder::layer_by_layer && total_rows > 0)
            ? round_cold_bytes(needed.shape, total_rows, p.experts)
            : 0.0;
    if (order == PrefillOrder::layer_by_layer && total_rows > 0 &&
        (!std::isfinite(cold_once) || cold_once < 0)) {
      out.refuse_reason = "invalid link bytes: non-finite or negative prefill link";
      return out;
    }
    for (int at = scenario_reused; at < scenario_begin;) {
      const int tail = std::min(rows_per_pass, scenario_begin - at);
      const double pass_total = prefill_link_bytes(needed.shape, rows_per_pass, p, at, at + tail);
      const double cold_per_pass = round_cold_bytes(needed.shape, tail, p.experts);
      double other_per_pass = pass_total - cold_per_pass;
      if (!std::isfinite(other_per_pass) || other_per_pass < 0) {
        if (other_per_pass < 0 && other_per_pass > -1e-6)
          other_per_pass = 0;
        else {
          link_valid = false;
          break;
        }
      }
      double pass_cold_bytes = (order == PrefillOrder::layer_by_layer)
                                   ? ((at == scenario_reused) ? cold_once : 0.0)
                                   : cold_per_pass;
      double pass_link = 0;
      double pass_link_ms = 0;
      if (path == ColdExpertPath::gpu_reads_ram) {
        pass_link = pass_cold_bytes + other_per_pass;
        if (!std::isfinite(pass_link) || pass_link < 0) {
          link_valid = false;
          break;
        }
        pass_link_ms = pass_link / rate;
      } else if (path == ColdExpertPath::cpu) {
        if (!cpu_rate.has_value()) {
          out.refuse_reason =
              "no measured CPU cold-expert rate: cpu path needs explicit cpu_cold_bytes_per_ms (or "
              "cpu_cold_dot_rate) positive and finite, never guessed";
          out.partial_link_ms = partial;
          out.link_bytes = link_bytes;
          return out;
        }
        pass_link = other_per_pass;
        pass_link_ms = pass_cold_bytes / *cpu_rate + other_per_pass / rate;
      } else {
        if (!cpu_rate.has_value() || !hybrid_share.has_value()) {
          out.refuse_reason = "no measured hybrid share/rate: gpu_and_cpu needs explicit hybrid_cpu_share and CPU rate";
          out.partial_link_ms = partial;
          out.link_bytes = link_bytes;
          return out;
        }
        const double share = *hybrid_share;
        const double gpu_cold_ms = (1.0 - share) * pass_cold_bytes / rate;
        const double cpu_cold_ms = share * pass_cold_bytes / *cpu_rate;
        pass_link_ms = std::max(gpu_cold_ms, cpu_cold_ms) + other_per_pass / rate;
        pass_link = (1.0 - share) * pass_cold_bytes + other_per_pass;
      }
      if (!std::isfinite(pass_link) || pass_link < 0 || !std::isfinite(pass_link_ms) || pass_link_ms < 0) {
        link_valid = false;
        break;
      }
      partial += pass_link_ms;
      link_bytes += pass_link;
      const Sample wall = select_wall(measured.quotes, measured.scope, id, at, tail);
      if (wall.found) {
        priced += wall.ms;
        covered = false;
        if (uses_timing_looks_wrong(tail, rows_per_pass, suspect, Kind::wall_end_to_end, id, level_id, at))
          wrong = true;
      } else {
        const Sample compute = select_compute(measured.quotes, Kind::compute_only, measured.scope, id, at, tail);
        if (compute.found) {
          if (compute.overlap) {
            priced += std::max(compute.ms, pass_link_ms);
            if (path == ColdExpertPath::gpu_reads_ram) {
              if (pass_link > compute.ms * rate + 1e-6) covered = false;
            } else {
              if (pass_link_ms > compute.ms + 1e-9) covered = false;
            }
          } else {
            priced += compute.ms + pass_link_ms;
            covered = false;
          }
          if (uses_timing_looks_wrong(tail, rows_per_pass, suspect, Kind::compute_only, id, level_id, at))
            wrong = true;
        } else {
          const Sample bound =
              select_compute(measured.quotes, Kind::compute_lower_bound, measured.scope, id, at, tail);
          if (bound.found) {
            if (path == ColdExpertPath::gpu_reads_ram) {
              if (!(bound.overlap && pass_link <= bound.ms * rate + 1e-6)) covered = false;
            } else {
              if (!(bound.overlap && pass_link_ms <= bound.ms + 1e-9)) covered = false;
            }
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
      out.refuse_reason = "invalid link bytes: non-finite or negative prefill link";
      out.partial_link_ms = partial;
      out.link_bytes = link_bytes;
      return out;
    }
    if (first_missing_pos >= 0) {
      char reason[256];
      if (!any_quotes) {
        std::snprintf(reason, sizeof(reason),
                      "no timing evidence (empty scope) at position %d (%d rows); link subtotal %.3f ms",
                      first_missing_pos, first_missing_rows, partial);
      } else {
        std::snprintf(reason, sizeof(reason), "no timing evidence at position %d (%d rows); link subtotal %.3f ms",
                      first_missing_pos, first_missing_rows, partial);
      }
      out.refuse_reason = reason;
      out.partial_link_ms = partial;
      out.link_bytes = link_bytes;
      return out;
    }
    if (first_bound_pos >= 0) {
      char reason[256];
      std::snprintf(reason, sizeof(reason),
                    "compute lower bound only at position %d (%d rows): coverage %s (no exact total for ranking), "
                    "link subtotal %.3f ms",
                    first_bound_pos, first_bound_rows, covered ? "proven" : "unknown", partial);
      out.refuse_reason = reason;
      out.partial_link_ms = partial;
      out.link_bytes = link_bytes;
      return out;
    }
    if (!compute_quoted || !std::isfinite(priced) || priced < 0) {
      out.refuse_reason = "unpriced prefill: missing compute evidence with no exact total";
      out.partial_link_ms = partial;
      out.link_bytes = link_bytes;
      return out;
    }
    out.prefill_ms = priced;
    out.link_bytes = link_bytes;
    out.partial_link_ms = partial;
    out.covered = covered;
    out.compute_quoted = compute_quoted;
    out.timing_looks_wrong = wrong;
    out.ok = true;
    return out;
  };
  // One scope per call unless P4 multi-scope is opted in: L2 enumerates one
  // layer placement and K/V layout; differing layers, device positions,
  // hosted copies, or switches are not commensurate (experts, rows, order,
  // path, and borrow may differ). allow_multi_scope lets load-time and shadow
  // 2D ranking compare across gpu_layers and KV layouts on the same objective.
  // The decode floor stays per slice per candidate either way.
  if (!workload.allow_multi_scope) {
    for (size_t i = 1; i < needed.candidates.size(); ++i) {
      const auto& a = needed.candidates.front();
      const auto& b = needed.candidates[i];
      if (a.gpu_layers != b.gpu_layers || a.device_positions != b.device_positions ||
          a.hosted_copies != b.hosted_copies || a.kv_full_precision_rows != b.kv_full_precision_rows) {
        for (const auto& q : needed.candidates) reject(q.candidate_id, q.epoch, "mixed layer/KV scope");
        return {};
      }
    }
  }
  std::vector<OffloadCandidate> priced;
  for (const MemoryNeeded::CandidateQuote& q : needed.candidates) {
    const std::string& id = q.candidate_id;
    const uint64_t epoch = q.epoch;
    if (id.empty()) {
      reject("", epoch, "empty candidate_id: L2 must issue full identity");
      continue;
    }
    if (q.epoch != needed.epoch) {
      reject(id, epoch, "candidate epoch != MemoryNeeded snapshot epoch");
      continue;
    }
    if (q.max_ctx <= 0) {
      reject(id, epoch, "missing quote max_ctx: session capacity unknown, never unbounded");
      continue;
    }
    if (q.max_ctx < workload.ctx || q.max_ctx < end) {
      reject(id, epoch, "quote max_ctx < workload context: session quote does not cover workload");
      continue;
    }
    if (q.device_positions < 0 || q.device_positions > q.max_ctx || q.hosted_copies < 0 ||
        q.kv_full_precision_rows < 0) {
      reject(id, epoch, "invalid candidate KV layout dimensions");
      continue;
    }
    if (workload.decode_tokens > 0 && decode_rows > q.max_ctx) {
      reject(id, epoch, "decode_rows exceeds quote max_ctx");
      continue;
    }
    if (q.rows_per_pass <= 0) {
      reject(id, epoch, "no legal rows_per_pass enumerated for candidate");
      continue;
    }
    std::string level_id;
    int parsed_rows = 0;
    if (parse_nominal_rows(id, &level_id, &parsed_rows)) {
      // Full id carries its rows; prefix is everything before /R.
    } else {
      level_id = id;
    }
    uint64_t table_workspace = 0;
    if (!workspace_bytes_for(q.rows_per_pass, &table_workspace)) {
      reject(id, epoch,
             "no workspace quote for " + std::to_string(q.rows_per_pass) + " rows: unknown, never 0");
      continue;
    }
    if (q.workspace_bytes != table_workspace) {
      reject(id, epoch, "inconsistent workspace quote: candidate workspace_bytes != table workspace");
      continue;
    }
    std::string admission_reason;
    const auto admission = q.required_admission(&admission_reason);
    if (!admission) {
      reject(id, epoch, admission_reason);
      continue;
    }
    const uint64_t need_device = admission->device_total;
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
    const uint64_t total_pinned = admission->pinned;
    const uint64_t total_pageable = admission->pageable;
    if (total_pinned > 0 && !budget_has(needed.pinned_host_budget) && !pinned_uncapped) {
      reject(id, epoch, "no host budget quote (pinned room unknown, never unbounded)");
      continue;
    }
    if (total_pageable > 0 && !budget_has(needed.pageable_host_budget) && !pageable_uncapped) {
      reject(id, epoch, "no host budget quote (pageable room unknown, never unbounded)");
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
    // QSA traffic: unknown stays unknown, never a shape prior.
    if (needed.shape.qsa_sink() > 0 && (!q.qsa_round_bytes || !q.qsa_prompt_bytes)) {
      reject(id, epoch, "no QSA traffic quote: QSA round/prompt bytes unknown, never substituted with a prior");
      continue;
    }
    // P5: layer-major full refusal (section 9 item 14). Any layer_by_layer
    // candidate refuses whole when any model-capability flag is true, naming
    // the disallowed feature. Never guessed.
    if (q.order == PrefillOrder::layer_by_layer) {
      std::string why;
      if (workload.has_gdn) why += "GDN; ";
      if (workload.has_special_drafter) why += "special drafter; ";
      if (workload.has_hc_ple_or_indexer) why += "HC/PLE/indexer; ";
      if (workload.has_adapters) why += "adapters; ";
      if (!why.empty()) {
        reject(id, epoch, "layer_major full refusal (section 9 item 14): " + why + "refuses layer_by_layer");
        continue;
      }
    }
    PlanPoint p;
    p.experts = q.gpu_experts_per_layer;
    p.device_positions = q.device_positions;
    p.hosted = q.hosted_copies;
    p.strata_from = q.kv_full_precision_rows;
    p.rows = q.rows_per_pass;
    if (needed.shape.qsa_sink() > 0) {
      p.qsa_round = double(*q.qsa_round_bytes);
      p.qsa_prompt = double(*q.qsa_prompt_bytes);
    } else {
      p.qsa_round = double(q.qsa_round_bytes.value_or(0));
      p.qsa_prompt = double(q.qsa_prompt_bytes.value_or(0));
    }
    p.max_ctx = workload.ctx;
    if (!decode_bound_holds(needed.shape, p, workload, measured.link, rate, tokens_per_round, decode_rows)) {
      reject(id, epoch, "decode bound fails: round link bytes exceed the target rate");
      continue;
    }
    OffloadCandidate out;
    out.candidate_id = id;
    out.quote_epoch = epoch;
    out.gpu_layers = q.gpu_layers;
    out.gpu_experts_per_layer = q.gpu_experts_per_layer;
    out.rows_per_pass = q.rows_per_pass;
    // P5: execution axes from the L2 quote (lossless ids keep them distinct).
    out.order = q.order;
    out.cold_path = q.cold_path;
    out.workspace_quoted = true;
    // P5: path rate validation. Unknown stays unknown: cpu needs an explicit
    // measured CPU cold rate; hybrid needs a share plus both GPU-link and CPU
    // rates. Missing, non-positive, non-finite, or out-of-range refuses the
    // candidates that need it, never guessed.
    std::optional<double> cpu_rate;
    if (workload.cpu_cold_bytes_per_ms.has_value() &&
        std::isfinite(*workload.cpu_cold_bytes_per_ms) && *workload.cpu_cold_bytes_per_ms > 0)
      cpu_rate = *workload.cpu_cold_bytes_per_ms;
    else if (workload.cpu_cold_dot_rate.has_value() && std::isfinite(*workload.cpu_cold_dot_rate) &&
             *workload.cpu_cold_dot_rate > 0)
      cpu_rate = *workload.cpu_cold_dot_rate;
    if (q.cold_path == ColdExpertPath::cpu && !cpu_rate.has_value()) {
      reject(id, epoch,
             "no measured CPU cold-expert rate: cpu path needs explicit cpu_cold_bytes_per_ms (or cpu_cold_dot_rate) "
             "positive and finite, never guessed");
      continue;
    }
    std::optional<double> hybrid_share;
    if (q.cold_path == ColdExpertPath::gpu_and_cpu) {
      if (!cpu_rate.has_value()) {
        reject(id, epoch,
               "no measured CPU cold-expert rate: hybrid path needs explicit cpu_cold_bytes_per_ms (or "
               "cpu_cold_dot_rate) positive and finite, never guessed");
        continue;
      }
      if (!workload.hybrid_cpu_share.has_value() || !std::isfinite(*workload.hybrid_cpu_share) ||
          *workload.hybrid_cpu_share <= 0 || *workload.hybrid_cpu_share >= 1) {
        reject(id, epoch,
               "no measured hybrid share: gpu_and_cpu needs explicit hybrid_cpu_share in (0, 1), finite, never guessed");
        continue;
      }
      hybrid_share = *workload.hybrid_cpu_share;
    }
    // P5: layer-major cold once over the whole prompt (JointShape bytes).
    // Pass-by-pass reads cold per pass; layer-major reads each layer's MoE
    // cold banks once. Other (exact and QSA) stays per pass.
    const int total_prompt_rows = begin - reused;
    const double cold_once_bytes =
        total_prompt_rows > 0 ? round_cold_bytes(needed.shape, total_prompt_rows, p.experts) : 0.0;
    double priced_prefill_ms = 0, link_bytes = 0, partial_link_ms = 0;
    bool covered = true, compute_quoted = true, timing_looks_wrong = false;
    bool link_valid = true;
    int first_missing_pos = -1, first_missing_rows = 0;
    int first_bound_pos = -1, first_bound_rows = 0;
    const int rows_per_pass = q.rows_per_pass;
    for (int at = reused; at < begin;) {
      const int tail = std::min(rows_per_pass, begin - at);
      // First-principles link for this pass at this candidate's order and path.
      const double pass_total = prefill_link_bytes(needed.shape, rows_per_pass, p, at, at + tail);
      const double cold_per_pass = round_cold_bytes(needed.shape, tail, p.experts);
      double other_per_pass = pass_total - cold_per_pass;
      if (!std::isfinite(other_per_pass) || other_per_pass < 0) {
        if (other_per_pass < 0 && other_per_pass > -1e-6)
          other_per_pass = 0;
        else {
          link_valid = false;
          break;
        }
      }
      double pass_cold_bytes = 0;
      if (q.order == PrefillOrder::layer_by_layer) {
        pass_cold_bytes = (at == reused) ? cold_once_bytes : 0.0;
      } else {
        pass_cold_bytes = cold_per_pass;
      }
      double pass_link = 0;
      double pass_link_ms = 0;
      double pass_link_bytes_for_bill = 0;
      if (q.cold_path == ColdExpertPath::gpu_reads_ram) {
        pass_link = pass_cold_bytes + other_per_pass;
        if (!std::isfinite(pass_link) || pass_link < 0) {
          link_valid = false;
          break;
        }
        pass_link_ms = pass_link / rate;
        pass_link_bytes_for_bill = pass_link;
      } else if (q.cold_path == ColdExpertPath::cpu) {
        const double cpu_r = *cpu_rate;
        pass_link = other_per_pass;  // cold on host, not over the link
        pass_link_ms = pass_cold_bytes / cpu_r + other_per_pass / rate;
        pass_link_bytes_for_bill = other_per_pass;
      } else {
        const double cpu_r = *cpu_rate;
        const double share = *hybrid_share;
        const double gpu_cold_ms = (1.0 - share) * pass_cold_bytes / rate;
        const double cpu_cold_ms = share * pass_cold_bytes / cpu_r;
        pass_link_ms = std::max(gpu_cold_ms, cpu_cold_ms) + other_per_pass / rate;
        pass_link = (1.0 - share) * pass_cold_bytes + other_per_pass;
        pass_link_bytes_for_bill = pass_link;
      }
      if (!std::isfinite(pass_link) || pass_link < 0 || !std::isfinite(pass_link_ms) || pass_link_ms < 0) {
        link_valid = false;
        break;
      }
      partial_link_ms += pass_link_ms;
      link_bytes += pass_link_bytes_for_bill;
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
            // P5: coverage needs the transfer to fit the compute budget at
            // this candidate's path rates. GPU compares bytes at the link
            // rate; CPU and hybrid compare adjusted link time.
            if (q.cold_path == ColdExpertPath::gpu_reads_ram) {
              if (pass_link > compute.ms * rate + 1e-6) covered = false;
            } else {
              if (pass_link_ms > compute.ms + 1e-9) covered = false;
            }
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
            if (q.cold_path == ColdExpertPath::gpu_reads_ram) {
              if (!(bound.overlap && pass_link <= bound.ms * rate + 1e-6)) covered = false;
            } else {
              if (!(bound.overlap && pass_link_ms <= bound.ms + 1e-9)) covered = false;
            }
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
    double decode_ms =
        workload.decode_tokens > 0 ? request_cost(needed.shape, p, span, measured.link).decode_ms : 0.0;
    // P5: cold-path aware decode. GPU reads cold over the link as priced;
    // CPU computes cold on the host at the explicit CPU rate; hybrid shares
    // the cold visit (max of GPU and CPU shares) plus other reads over the
    // link. Requires explicit rates, never guessed.
    if (workload.decode_tokens > 0 && q.cold_path != ColdExpertPath::gpu_reads_ram) {
      const double cold_per_round = round_cold_bytes(needed.shape, decode_rows, p.experts);
      const double rounds =
          double(std::max(1, end - begin)) / std::max(1.0, tokens_per_round);
      const double cold_total = rounds * cold_per_round;
      if (!std::isfinite(cold_per_round) || cold_per_round < 0 || !std::isfinite(cold_total) ||
          cold_total < 0 || !std::isfinite(rounds) || !(rounds > 0)) {
        reject(id, epoch, "non-finite or negative decode cold bytes");
        continue;
      }
      const double cold_link_time = measured.link.cold_cost * cold_total / rate;
      double other_time = decode_ms - cold_link_time;
      if (other_time < 0 && other_time > -1e-6) other_time = 0;
      if (!std::isfinite(other_time) || other_time < 0) {
        reject(id, epoch, "non-finite or negative decode other time");
        continue;
      }
      if (q.cold_path == ColdExpertPath::cpu) {
        decode_ms = cold_total / *cpu_rate + other_time;
      } else {
        const double share = *hybrid_share;
        const double gpu_cold = (1.0 - share) * cold_total * measured.link.cold_cost / rate;
        const double cpu_cold = share * cold_total / *cpu_rate;
        decode_ms = std::max(gpu_cold, cpu_cold) + other_time;
      }
      if (!std::isfinite(decode_ms) || decode_ms < 0) {
        reject(id, epoch, "non-finite or negative decode cost term");
        continue;
      }
    }
    double switch_ms = 0;
    {
      const bool verified_same = current.present && !current.candidate_id.empty() && current.candidate_id == id;
      const bool has_both = q.download_bytes.has_value() && q.upload_bytes.has_value();
      const bool explicit_zero = has_both && *q.download_bytes == 0 && *q.upload_bytes == 0;
      const bool contradicts =
          (q.download_bytes && *q.download_bytes > 0) || (q.upload_bytes && *q.upload_bytes > 0);
      if (!explicit_zero && !(verified_same && !contradicts)) {
        if (!has_both) {
          reject(id, epoch,
                 "no transition quote: current placement unknown or move download/upload bytes unquoted");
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
    // P4: owner SLO bars against the explicit baseline. Chat decode at most
    // 1 percent worse, TTFT at most 5 percent worse. Violations refuse with a
    // reason naming the bar. Strictly cheapest still wins when bars hold.
    if (workload.slo_baseline.has_value()) {
      const auto& b = *workload.slo_baseline;
      if (b.baseline_decode_ms.has_value() && workload.decode_tokens > 0) {
        const double baseline = *b.baseline_decode_ms;
        if (decode_ms > baseline * 1.01 + 1e-9) {
          char reason[320];
          std::snprintf(reason, sizeof(reason),
                        "decode bar (1%%): decode %.3f ms exceeds baseline %.3f ms by more than 1%% (candidate %s vs "
                        "baseline %s)",
                        decode_ms, baseline, id.c_str(), b.baseline_candidate_id.c_str());
          reject(id, epoch, reason);
          continue;
        }
      }
      if (b.baseline_ttft_ms.has_value() && workload.prompt_rows > 0) {
        const double baseline = *b.baseline_ttft_ms;
        if (priced_prefill_ms > baseline * 1.05 + 1e-9) {
          char reason[320];
          std::snprintf(reason, sizeof(reason),
                        "TTFT bar (5%%): prefill %.3f ms exceeds baseline %.3f ms by more than 5%% (candidate %s vs "
                        "baseline %s)",
                        priced_prefill_ms, baseline, id.c_str(), b.baseline_candidate_id.c_str());
          reject(id, epoch, reason);
          continue;
        }
      }
    }
    // P4: prior-weighted pricing. When disabled, the main workload alone
    // decides. When enabled, every scenario prices with measured evidence for
    // its own executed passes (missing timing refuses), its own decode floor
    // per slice, and its own decode cost; the weighted whole wins.
    double final_prefill_ms = priced_prefill_ms;
    double final_decode_ms = decode_ms;
    double final_link_bytes = link_bytes;
    double final_partial_link_ms = partial_link_ms;
    bool final_covered = covered;
    bool final_timing_wrong = timing_looks_wrong;
    if (workload.prior.enabled) {
      double total_weight = 0;
      for (const auto& s : workload.prior.scenarios) total_weight += s.weight;
      double w_prefill = 0, w_decode = 0, w_link = 0, w_partial = 0;
      bool w_covered = true, w_wrong = false;
      bool scenario_failed = false;
      for (size_t si = 0; si < workload.prior.scenarios.size(); ++si) {
        const auto& s = workload.prior.scenarios[si];
        double s_tpr = 1.0;
        int s_rows = 1;
        if (s.decode_tokens > 0 && !s.plain_decode) {
          s_rows = *s.decode_rows;
          s_tpr = *s.tokens_per_round;
        }
        CandidateWorkload tmp;
        tmp.ctx = workload.ctx;
        tmp.prompt_start = s.prompt_start;
        tmp.prompt_rows = s.prompt_rows;
        tmp.decode_tokens = s.decode_tokens;
        tmp.plain_decode = s.plain_decode;
        tmp.decode_rows = s.decode_rows;
        tmp.tokens_per_round = s.tokens_per_round;
        tmp.target_tok_s = s.target_tok_s;
        if (!decode_bound_holds(needed.shape, p, tmp, measured.link, rate, s_tpr, s_rows)) {
          char reason[256];
          std::snprintf(reason, sizeof(reason),
                        "prior scenario %llu decode bound fails: round link bytes exceed its target rate",
                        static_cast<unsigned long long>(si));
          reject(id, epoch, reason);
          scenario_failed = true;
          break;
        }
        const PrefillPrice sp = price_prefill_range(s.prompt_start, s.prompt_start + s.prompt_rows,
                                                    rows_per_pass, id, level_id, p, q.order, q.cold_path, cpu_rate,
                                                    hybrid_share);
        if (!sp.ok) {
          reject(id, epoch, "prior scenario " + std::to_string(si) + ": " + sp.refuse_reason);
          scenario_failed = true;
          break;
        }
        RequestSpan s_span;
        s_span.reused = s.prompt_start;
        s_span.begin = s.prompt_start + s.prompt_rows;
        s_span.end = s.prompt_start + s.prompt_rows + s.decode_tokens;
        s_span.tokens_per_round = s_tpr;
        s_span.rows = s_rows;
        s_span.chunk = rows_per_pass;
        double s_decode =
            s.decode_tokens > 0 ? request_cost(needed.shape, p, s_span, measured.link).decode_ms : 0.0;
        if (!std::isfinite(s_decode) || s_decode < 0) {
          reject(id, epoch, "prior scenario has non-finite or negative decode cost");
          scenario_failed = true;
          break;
        }
        if (s.decode_tokens > 0 && q.cold_path != ColdExpertPath::gpu_reads_ram) {
          const double s_cold_per_round = round_cold_bytes(needed.shape, s_rows, p.experts);
          const double s_rounds =
              double(std::max(1, s_span.end - s_span.begin)) / std::max(1.0, s_tpr);
          const double s_cold_total = s_rounds * s_cold_per_round;
          if (!std::isfinite(s_cold_total) || s_cold_total < 0) {
            reject(id, epoch, "prior scenario has non-finite or negative decode cold bytes");
            scenario_failed = true;
            break;
          }
          const double s_cold_link = measured.link.cold_cost * s_cold_total / rate;
          double s_other = s_decode - s_cold_link;
          if (s_other < 0 && s_other > -1e-6) s_other = 0;
          if (!std::isfinite(s_other) || s_other < 0) {
            reject(id, epoch, "prior scenario has non-finite or negative decode other time");
            scenario_failed = true;
            break;
          }
          if (q.cold_path == ColdExpertPath::cpu) {
            s_decode = s_cold_total / *cpu_rate + s_other;
          } else {
            const double share = *hybrid_share;
            const double s_gpu = (1.0 - share) * s_cold_total * measured.link.cold_cost / rate;
            const double s_cpu = share * s_cold_total / *cpu_rate;
            s_decode = std::max(s_gpu, s_cpu) + s_other;
          }
          if (!std::isfinite(s_decode) || s_decode < 0) {
            reject(id, epoch, "prior scenario has non-finite or negative decode cost");
            scenario_failed = true;
            break;
          }
        }
        w_prefill += s.weight * sp.prefill_ms;
        w_decode += s.weight * s_decode;
        w_link += s.weight * sp.link_bytes;
        w_partial += s.weight * sp.partial_link_ms;
        if (!sp.covered) w_covered = false;
        if (sp.timing_looks_wrong) w_wrong = true;
      }
      if (scenario_failed) continue;
      final_prefill_ms = w_prefill / total_weight;
      final_decode_ms = w_decode / total_weight;
      final_link_bytes = w_link / total_weight;
      final_partial_link_ms = w_partial / total_weight;
      final_covered = covered && w_covered;
      final_timing_wrong = timing_looks_wrong || w_wrong;
      if (!std::isfinite(final_prefill_ms) || !std::isfinite(final_decode_ms) ||
          !std::isfinite(final_link_bytes) || !std::isfinite(final_partial_link_ms)) {
        reject(id, epoch, "non-finite weighted prior cost");
        continue;
      }
    }
    out.decode_ms = workload.prior.enabled ? final_decode_ms : decode_ms;
    out.switch_ms = switch_ms;
    out.link_bytes = workload.prior.enabled ? final_link_bytes : link_bytes;
    out.partial_link_ms = workload.prior.enabled ? final_partial_link_ms : partial_link_ms;
    out.covered = workload.prior.enabled ? final_covered : covered;
    out.compute_quoted = compute_quoted;
    out.timing_looks_wrong = workload.prior.enabled ? final_timing_wrong : timing_looks_wrong;
    // P6: shadow-only temporary prefill borrow lifecycle. Lend move is
    // switch_ms above; return move plus explicit workspace alloc and free cost
    // price here in shadow only when the borrow cost table is provided
    // (P6 shadow opt-in). Any missing lend or return directional bytes,
    // directional PageRate, or workspace alloc or free time refuses cleanly,
    // never guessed. Never executes and never reaches apply_candidate.
    // Stage 1 compatibility: with an empty borrow cost table (default, as in
    // frozen Stage 1e tests) borrow candidates price as before (lend switch
    // only, return fenced but not timed), preserving zero-dedup encoding
    // coverage. P6 shadow provides costs to price the full lifecycle.
    double borrow_extra_ms = 0;
    if (q.borrow_target.has_value() && !workload.borrow_workspace_costs.empty()) {
      if (!q.download_bytes.has_value() || !q.upload_bytes.has_value()) {
        reject(id, epoch, "no borrow lend quote: borrow_target needs download and upload bytes, never guessed");
        continue;
      }
      if (!q.return_bytes.has_value()) {
        reject(id, epoch, "no borrow return quote: borrow_target needs return_bytes, never guessed");
        continue;
      }
      double return_ms = 0;
      if (*q.return_bytes > 0) {
        const PageRate& grow = measured.link.pages(PageWay::grow);
        if (!std::isfinite(grow.bytes_per_ms) || !(grow.bytes_per_ms > 0) ||
            !std::isfinite(grow.fixed_ms) || grow.fixed_ms < 0) {
          reject(id, epoch, "no measured page rate for borrow return: return_bytes needs its grow rate");
          continue;
        }
        return_ms = pages_ms(*q.return_bytes, measured.link, PageWay::grow);
        if (!std::isfinite(return_ms) || return_ms < 0) {
          reject(id, epoch, "non-finite or negative borrow return cost");
          continue;
        }
      }
      const auto bit = workload.borrow_workspace_costs.find(id);
      if (bit == workload.borrow_workspace_costs.end()) {
        reject(id, epoch,
               "no borrow workspace cost quote for candidate: alloc and free ms unknown, never defaulted");
        continue;
      }
      const double alloc_ms = bit->second.alloc_ms;
      const double free_ms = bit->second.free_ms;
      if (!std::isfinite(alloc_ms) || alloc_ms < 0 || !std::isfinite(free_ms) || free_ms < 0) {
        reject(id, epoch, "non-finite or negative borrow workspace alloc or free ms");
        continue;
      }
      borrow_extra_ms = return_ms + alloc_ms + free_ms;
      if (!std::isfinite(borrow_extra_ms) || borrow_extra_ms < 0) {
        reject(id, epoch, "non-finite or negative borrow lifecycle cost");
        continue;
      }
    }
    if (!compute_quoted || !std::isfinite(priced_prefill_ms) || priced_prefill_ms < 0) {
      reject(id, epoch, "unpriced prefill: missing compute evidence with no exact total");
      continue;
    }
    if (workload.prior.enabled && (!std::isfinite(final_prefill_ms) || final_prefill_ms < 0)) {
      reject(id, epoch, "non-finite weighted prior prefill");
      continue;
    }
    out.prefill_ms = workload.prior.enabled ? final_prefill_ms : priced_prefill_ms;
    out.whole_ms =
        (workload.prior.enabled ? final_prefill_ms : priced_prefill_ms) + switch_ms + borrow_extra_ms + out.decode_ms;
    if (!(*out.whole_ms >= 0) || !std::isfinite(*out.whole_ms)) {
      reject(id, epoch, "non-finite whole_ms: decode, switch, borrow, or prefill");
      continue;
    }
    priced.push_back(out);
  }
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
  std::sort(priced.begin(), priced.end(), [](const OffloadCandidate& a, const OffloadCandidate& b) {
    if (*a.whole_ms != *b.whole_ms) return *a.whole_ms < *b.whole_ms;
    return a.candidate_id < b.candidate_id;
  });
  return priced;
}

}  // namespace flyx::plan
