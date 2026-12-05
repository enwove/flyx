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

// Local first-principles traffic: measured cold-expert routing only, never a
// uniform-routing fallback and never an extrapolated width. Unknown,
// out-of-range, or ill-formed routing evidence stays unknown.
// ONLY zero-expert models (shape.experts <= 0) or all-resident splits
// (experts >= shape.experts) return 0.0; offloaded MoE with missing or zero
// parameters (moe_visits, topk, expert_bytes, cold_rows/cold_touched) returns
// nullopt so missing traffic never passes as zero.
std::optional<double> measured_cold_bytes(const JointShape& shape, int rows, int experts) {
  if (shape.experts <= 0 || experts >= shape.experts) return 0.0;
  if (experts < 0 || rows <= 0 || shape.moe_visits <= 0 || shape.topk <= 0 || !std::isfinite(shape.expert_bytes) ||
      !(shape.expert_bytes > 0.0))
    return std::nullopt;
  if (shape.cold_rows.size() != shape.cold_touched.size() || shape.cold_rows.empty()) return std::nullopt;
  for (size_t i = 0; i < shape.cold_rows.size(); ++i) {
    if (shape.cold_rows[i] <= 0) return std::nullopt;
    if (i > 0 && shape.cold_rows[i] <= shape.cold_rows[i - 1]) return std::nullopt;
  }
  if (rows < shape.cold_rows.front() || rows > shape.cold_rows.back()) return std::nullopt;
  auto touched_at = [&](size_t i) -> std::optional<double> {
    const auto& t = shape.cold_touched[i];
    if (t.size() <= size_t(experts)) return std::nullopt;
    const double v = t[size_t(experts)];
    if (!std::isfinite(v) || v < 0) return std::nullopt;
    return v;
  };
  size_t hi = 0;
  while (hi + 1 < shape.cold_rows.size() && shape.cold_rows[hi] < rows) ++hi;
  double touched = 0;
  if (shape.cold_rows[hi] == rows) {
    const auto v = touched_at(hi);
    if (!v) return std::nullopt;
    touched = *v;
  } else {
    if (hi == 0) return std::nullopt;
    const auto lo_v = touched_at(hi - 1);
    const auto hi_v = touched_at(hi);
    if (!lo_v || !hi_v) return std::nullopt;
    const double la = std::log(double(shape.cold_rows[hi - 1]));
    const double lb = std::log(double(shape.cold_rows[hi]));
    if (!std::isfinite(la) || !std::isfinite(lb) || lb <= la) return std::nullopt;
    const double f = (std::log(double(rows)) - la) / (lb - la);
    if (!std::isfinite(f) || f < 0 || f > 1) return std::nullopt;
    touched = *lo_v + f * (*hi_v - *lo_v);
  }
  if (!std::isfinite(touched) || touched < 0) return std::nullopt;
  const double bytes = touched * shape.expert_bytes;
  if (!std::isfinite(bytes) || bytes < 0) return std::nullopt;
  return bytes;
}

// The exact positions before `at` past the device's part that a read of [0, at)
// takes over the link (AUTO with hosted copies: those below the switch alone,
// past it the copy stands in; without hosted copies, exact host KV reads
// through `at`). Candidate's own KV bill only, never a shape prior.
double exact_host_bytes_at(const JointShape& shape, const PlanPoint& p, int at, bool through_copy) {
  const int end = (through_copy && p.hosted > 0) ? std::min(at, p.strata_from) : at;
  const uint64_t exact = shape.kv_bytes - std::min(shape.kv_bytes, shape.qsa_bytes);
  return end > p.device_positions ? double(end - p.device_positions) * double(exact) : 0.0;
}

// A low-bit copy scan at decode position `at`: the hosted copies read whole
// past the switch, nothing below it.
double hosted_copy_scan_bytes_at(const JointShape& shape, const PlanPoint& p, int at) {
  return at >= p.strata_from ? double(p.hosted) * double(shape.copy_bytes) * double(at) : 0.0;
}

// Other (non-cold) link bytes of prefilling [from, to), chunked like the
// pass grid: exact host rows plus the prompt's QSA fetch per sub-pass.
double prefill_other_link_bytes_pass(const JointShape& shape, const PlanPoint& p, int from, int to, int chunk) {
  if (to <= from) return 0.0;
  const int c = std::max(1, chunk);
  const int sink = qsa_start_of(shape, p);
  const bool stage = shape.qsa_stage && shape.hosts_qsa(p.device_positions, p.max_ctx);
  double bytes = 0.0;
  for (int at = from; at < to;) {
    const int end = std::min(to, at + c);
    bytes += exact_host_bytes_at(shape, p, end, false);
    if (stage && end - at > FLYX_MAX_ROWS && at > sink)
      bytes += double(at - sink) * shape.qsa_states * double(shape.qsa_kv_bytes);
    else
      bytes += double(std::max(0, end - std::max(at, sink))) * p.qsa_prompt;
    at = end;
  }
  return bytes;
}

// Other (non-cold) decode link bytes at one position: hosted-copy scan plus
// exact host rows plus the QSA round fetch past the sink.
double decode_other_link_bytes_at(const JointShape& shape, const PlanPoint& p, int at) {
  return hosted_copy_scan_bytes_at(shape, p, at) + exact_host_bytes_at(shape, p, at, true) +
         (at > qsa_start_of(shape, p) ? p.qsa_round : 0.0);
}

// Stage A2 hook (borrowed branches never execute in PR 2): per-pass and
// per-round additional traffic in link bytes and its own milliseconds.
// Track B wires real MTP, drafter, PLE link, and disk terms here.
struct AdditionalTraffic {
  double bytes = 0.0;
  double time_ms = 0.0;
  bool ok = true;
  std::string refuse_reason;
};
AdditionalTraffic candidate_pass_additional_traffic(const MemoryNeeded::CandidateQuote& q, int at, int pass_rows,
                                                   double link_bytes_per_ms) {
  (void)q;
  (void)at;
  (void)pass_rows;
  (void)link_bytes_per_ms;
  return {};
}
AdditionalTraffic candidate_decode_round_additional_traffic(const MemoryNeeded::CandidateQuote& q, int at,
                                                            int decode_rows, double link_bytes_per_ms) {
  (void)q;
  (void)at;
  (void)decode_rows;
  (void)link_bytes_per_ms;
  return {};
}

enum class TrafficPhase { prefill_pass, decode_span };

struct ActiveTrafficCheck {
  bool ok = true;
  std::optional<double> cold_bytes;
  std::string refuse_reason;
};

// Centralized active-traffic check (Stage 3 swaps the evidence source onto
// Track B's typed TrafficTerm/DiskReadTerm without duplicating control flow).
// Every active off-GPU source on a non-wall prefill pass or decode span must
// carry positive measured/quoted traffic; explicit zero is accepted only when
// the quote proves that source is inactive or explicitly quoted as 0 (QSA).
ActiveTrafficCheck validate_active_traffic(const JointShape& shape, const MemoryNeeded::CandidateQuote& q,
                                           TrafficPhase phase, int span_begin, int span_end, int rows) {
  ActiveTrafficCheck res;
  auto fail = [&](std::string msg) {
    res.ok = false;
    res.refuse_reason = std::move(msg);
    return res;
  };
  const bool is_prefill = (phase == TrafficPhase::prefill_pass);
  const int sink = shape.qsa_sink() > 0 ? shape.qsa_sink() : q.device_positions;
  const bool stage = is_prefill && shape.qsa_stage && shape.hosts_qsa(q.device_positions, q.max_ctx);
  const int pass_rows = span_end - span_begin;
  const bool uses_qsa_staging = is_prefill && stage && pass_rows > FLYX_MAX_ROWS && span_begin > sink;
  const bool qsa_active = shape.qsa_sink() > 0 || shape.qsa_bytes > 0 || shape.hosts_qsa(q.device_positions, q.max_ctx);

  // (d) QSA reads.
  bool qsa_quoted_for_phase = false;
  if (is_prefill) {
    if (uses_qsa_staging) {
      if (shape.qsa_states <= 0 || shape.qsa_kv_bytes == 0) {
        return fail("no QSA traffic quote: staged QSA prefill needs positive qsa_states and qsa_kv_bytes");
      }
      qsa_quoted_for_phase = true;
    } else if (qsa_active) {
      if (!q.qsa_prompt_bytes.has_value()) {
        return fail("no QSA traffic quote: QSA prompt bytes unknown, never substituted with a prior");
      }
      qsa_quoted_for_phase = true;
    } else {
      qsa_quoted_for_phase = q.qsa_prompt_bytes.has_value();
    }
  } else if (span_end > span_begin) {
    if (qsa_active && !q.qsa_round_bytes.has_value()) {
      return fail("no QSA traffic quote: QSA round bytes unknown, never substituted with a prior");
    }
    qsa_quoted_for_phase = q.qsa_round_bytes.has_value();
  }

  // (a) Host exact KV rows.
  const bool host_kv_placed = q.session.host_pinned_bytes > 0 || q.session.host_pageable_bytes > 0;
  const uint64_t exact_kv_per_pos = shape.kv_bytes - std::min(shape.kv_bytes, shape.qsa_bytes);
  const bool all_qsa = shape.kv_bytes > 0 && shape.qsa_bytes >= shape.kv_bytes && shape.qsa_sink() > 0 &&
                       qsa_quoted_for_phase;
  bool reads_exact_host_kv = false;
  if (host_kv_placed && !all_qsa) {
    if (is_prefill) {
      reads_exact_host_kv = span_end > q.device_positions;
    } else if (span_end > span_begin) {
      if (q.hosted_copies == 0) {
        reads_exact_host_kv = span_end > q.device_positions;
      } else {
        reads_exact_host_kv = std::min(span_end, q.kv_full_precision_rows) > q.device_positions;
      }
    }
  }
  if (reads_exact_host_kv && exact_kv_per_pos == 0) {
    return fail("missing host exact KV traffic: host-backed KV positions need positive exact kv_bytes");
  }

  // (b) Hosted low-bit KV copies (decode / decode-bound only).
  if (!is_prefill && span_end > span_begin && q.hosted_copies > 0) {
    const bool reaches_copy = span_end > q.kv_full_precision_rows || span_begin >= q.kv_full_precision_rows;
    if (reaches_copy && shape.copy_bytes == 0) {
      return fail("missing hosted-copy traffic: hosted copies need positive copy_bytes in shape");
    }
  }

  // (c) Host experts and general / non-expert host-offloaded weights.
  const bool has_offloaded_experts = shape.experts > 0 && q.gpu_experts_per_layer < shape.experts;
  res.cold_bytes = (rows > 0) ? measured_cold_bytes(shape, rows, q.gpu_experts_per_layer) : std::optional<double>(0.0);
  if (has_offloaded_experts && !res.cold_bytes) {
    return fail(is_prefill ? "no measured cold-expert routing traffic for pass rows: link bytes unknown, never guessed"
                           : "no measured cold-expert routing traffic for decode rows: link bytes unknown, never guessed");
  }
  const bool has_host_weights = q.host_pinned_bytes > 0 || q.host_pageable_bytes > 0;
  if (has_host_weights && (!has_offloaded_experts || !res.cold_bytes)) {
    return fail("missing host-weight traffic: host-offloaded weights have no measured transfer traffic");
  }

  return res;
}

bool decode_bound_holds(const JointShape& shape, const PlanPoint& p, const CandidateWorkload& workload,
                        const LinkModel& link, double rate, double tokens_per_round, int decode_rows,
                        ColdExpertPath path, std::optional<double> cpu_rate,
                        const MemoryNeeded::CandidateQuote& quote, std::string* err = nullptr) {
  auto fail = [&](const std::string& m) {
    if (err) *err = m;
    return false;
  };
  const double target_tok_s = workload.target_tok_s;
  if (!(target_tok_s > 0)) return true;
  const double tpr = tokens_per_round;
  if (!std::isfinite(tpr) || !(tpr > 0)) return false;
  const int begin = workload.prompt_start + workload.prompt_rows;
  const int end = begin + workload.decode_tokens;
  if (end <= begin) return true;
  const int rows = decode_rows;
  // Active traffic & measured cold routing: unknown traffic refuses with its exact reason.
  const ActiveTrafficCheck traffic =
      validate_active_traffic(shape, quote, TrafficPhase::decode_span, begin, end, rows);
  if (!traffic.ok) return fail(traffic.refuse_reason);
  const auto measured_cold = traffic.cold_bytes;
  if (!measured_cold) return false;
  const double cold = *measured_cold;
  if (!std::isfinite(cold) || cold < 0.0) return false;
  const bool offloaded = shape.experts > 0 && shape.moe_visits > 0 && shape.topk > 0 && shape.expert_bytes > 0 &&
                         p.experts < shape.experts;
  if (path == ColdExpertPath::gpu_and_cpu && offloaded) return false;
  // Cpu floor needs its explicit rate whenever decode runs under a bound,
  // even with zero measured cold: no rate is ever guessed.
  if (path == ColdExpertPath::cpu) {
    if (!cpu_rate.has_value() || !std::isfinite(*cpu_rate) || !(*cpu_rate > 0)) return false;
  } else if (path == ColdExpertPath::gpu_and_cpu && cold > 0) {
    if (!cpu_rate.has_value() || !std::isfinite(*cpu_rate) || !(*cpu_rate > 0)) return false;
  }
  std::vector<int> at = {begin, end};
  for (const int b : {p.strata_from, p.device_positions, qsa_start_of(shape, p)})
    for (const int d : {-1, 0, 1}) {
      const int v = b + d;
      if (v > begin && v < end) at.push_back(v);
    }
  std::sort(at.begin(), at.end());
  at.erase(std::unique(at.begin(), at.end()), at.end());
  const bool have_link_rate = std::isfinite(rate) && rate > 0.0;
  for (const int v : at) {
    const double other_raw = decode_other_link_bytes_at(shape, p, v);
    if (!std::isfinite(other_raw) || other_raw < 0.0) return false;
    const double other_bytes = link.other_cost * other_raw;
    if (!std::isfinite(other_bytes) || other_bytes < 0.0) return false;
    double round_ms = 0;
    if (path == ColdExpertPath::gpu_reads_ram ||
        (path == ColdExpertPath::gpu_and_cpu && cold == 0.0)) {
      const double link_bytes = link.cold_cost * cold + other_bytes;
      if (!std::isfinite(link_bytes) || link_bytes < 0.0) return false;
      if (link_bytes > 0) {
        if (!have_link_rate) return false;
        round_ms = link_bytes / rate;
      }
    } else if (path == ColdExpertPath::cpu ||
               (path == ColdExpertPath::gpu_and_cpu && cold > 0.0)) {
      // Hybrid with cold reaches here only when not offloaded (refused
      // above); with no offload the CPU leg is the only cold leg, priced
      // without assuming overlap.
      double cold_part_ms = 0;
      if (cold > 0) {
        cold_part_ms = cold / *cpu_rate;
      }
      double other_part_ms = 0;
      if (other_bytes > 0) {
        if (!have_link_rate) return false;
        other_part_ms = other_bytes / rate;
      }
      if (!std::isfinite(cold_part_ms) || cold_part_ms < 0.0 || !std::isfinite(other_part_ms) ||
          other_part_ms < 0.0)
        return false;
      round_ms = cold_part_ms + other_part_ms;
    } else {
      const double link_bytes = link.cold_cost * cold + other_bytes;
      if (!std::isfinite(link_bytes) || link_bytes < 0.0) return false;
      if (link_bytes > 0) {
        if (!have_link_rate) return false;
        round_ms = link_bytes / rate;
      }
    }
    // Stage 3 traffic hook shares one pricing path with the decode pricers:
    // per-round additional traffic adds its own time on top of the floor.
    const AdditionalTraffic add = candidate_decode_round_additional_traffic(quote, v, rows, rate);
    if (!add.ok) return false;
    if (add.bytes > 0 && !have_link_rate) return false;
    if (!std::isfinite(add.bytes) || add.bytes < 0 || !std::isfinite(add.time_ms) || add.time_ms < 0) return false;
    round_ms += add.time_ms;
    if (!std::isfinite(round_ms) || round_ms < 0.0 || round_ms > 1000.0 * tpr / target_tok_s + 1e-9) return false;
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
  if (!std::isfinite(measured.link.bytes_per_ms) || measured.link.bytes_per_ms < 0) {
    for (const auto& q : needed.candidates)
      reject(q.candidate_id, q.epoch, "invalid measured link rate: link bytes_per_ms is non-finite or negative");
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
  // Request-mix validation. Unknown stays unknown: any missing or non-finite
  // mix input refuses every candidate, never defaulted. At most one share
  // may carry is_chat; the speed baseline compares against that share alone.
  if (workload.request_mix.has_value()) {
    if (workload.request_mix->shares.empty()) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "request_mix present but empty: unknown, never defaulted");
      return {};
    }
    int chat_count = 0;
    double total_weight = 0;
    for (size_t si = 0; si < workload.request_mix->shares.size(); ++si) {
      const auto& s = workload.request_mix->shares[si];
      if (s.is_chat) ++chat_count;
      if (s.prompt_start < 0 || s.prompt_rows < 0 || s.decode_tokens < 0) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "request_mix share has negative prompt_start, prompt_rows, or decode_tokens");
        return {};
      }
      const int64_t s_end = int64_t(s.prompt_start) + int64_t(s.prompt_rows) + int64_t(s.decode_tokens);
      if (s_end > int64_t(workload.ctx)) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "request_mix share token span exceeds workload.ctx");
        return {};
      }
      if (!std::isfinite(s.weight) || !(s.weight > 0)) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "request_mix share weight is missing, non-finite, or not positive");
        return {};
      }
      if (!std::isfinite(s.min_tokens_per_second) || s.min_tokens_per_second < 0) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "request_mix share has invalid decode bound");
        return {};
      }
      if (s.decode_tokens > 0) {
        if (s.plain_decode) {
          if (s.decode_rows || s.tokens_per_round) {
            for (const auto& q : needed.candidates)
              reject(q.candidate_id, q.epoch,
                     "request_mix share contradictory decode geometry: plain decode takes no rows or yield");
            return {};
          }
        } else {
          if (!s.decode_rows || *s.decode_rows < 1 || !s.tokens_per_round ||
              !std::isfinite(*s.tokens_per_round) || !(*s.tokens_per_round > 0)) {
            for (const auto& q : needed.candidates)
              reject(q.candidate_id, q.epoch,
                     "request_mix share has no decode geometry quote: decode_rows and tokens_per_round must be positive");
            return {};
          }
        }
      }
      total_weight += s.weight;
      if (!std::isfinite(total_weight) || total_weight <= 0) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch, "request_mix share weights are non-finite or not positive");
        return {};
      }
    }
    if (chat_count > 1) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "request_mix has more than one is_chat share: chat workload ambiguous");
      return {};
    }
    if (!std::isfinite(total_weight) || !(total_weight > 0)) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "request_mix share weights are non-finite or not positive");
      return {};
    }
  }
  // Owner speed-baseline validation. Unknown stays unknown. When the mix is
  // enabled the baseline compares against the single is_chat share; that
  // share must exist, otherwise the chat workload is undefined.
  if (workload.speed_baseline.has_value()) {
    const auto& b = *workload.speed_baseline;
    if (b.baseline_candidate_id.empty()) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "speed baseline is missing its baseline candidate_id");
      return {};
    }
    if (b.baseline_decode_ms.has_value() &&
        (!std::isfinite(*b.baseline_decode_ms) || *b.baseline_decode_ms < 0)) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "speed baseline decode time is non-finite or negative");
      return {};
    }
    if (b.baseline_first_token_ms.has_value() &&
        (!std::isfinite(*b.baseline_first_token_ms) || *b.baseline_first_token_ms < 0)) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "speed baseline first-token time is non-finite or negative");
      return {};
    }
    if (!b.baseline_decode_ms.has_value() && !b.baseline_first_token_ms.has_value()) {
      for (const auto& q : needed.candidates)
        reject(q.candidate_id, q.epoch, "speed baseline has neither decode nor first-token bound");
      return {};
    }
    if (workload.request_mix.has_value()) {
      int chat_count = 0;
      for (const auto& s : workload.request_mix->shares)
        if (s.is_chat) ++chat_count;
      if (chat_count != 1) {
        for (const auto& q : needed.candidates)
          reject(q.candidate_id, q.epoch,
                 "speed baseline with request_mix needs exactly one is_chat share: chat workload unknown");
        return {};
      }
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
  const bool have_link_rate = std::isfinite(rate) && rate > 0.0;
  const int reused = workload.prompt_start;
  const int begin = reused + workload.prompt_rows;
  const int end = int(span_end64);
  const uint64_t free_vram = needed.free_vram;
  auto workspace_bytes_for = [&](int rows, uint64_t* out_bytes) -> bool {
    for (const auto& w : needed.workspace)
      if (w.rows_per_pass == rows) {
        if (out_bytes) *out_bytes = w.bytes;
        return true;
      }
    return false;
  };
  // Prices one prompt interval [scenario_reused, scenario_begin) at the
  // candidate's rows_per_pass with measured timing evidence only. Mirrors the
  // main prefill loop exactly so mix shares and the main workload share
  // one first-principles rule. Zero passes (empty interval) prices zero with
  // no timing needed. Missing or bound-only passes report their position,
  // row count, and link subtotal for refusal, never a partial total.
  // Order and path aware (layer-major cold once, CPU rate, hybrid wall-only).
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
                                 const MemoryNeeded::CandidateQuote& quote) -> PrefillPrice {
    PrefillPrice out;
    double priced = 0, link_bytes = 0, partial = 0;
    bool covered = true, compute_quoted = true, wrong = false;
    bool link_valid = true;
    int first_missing_pos = -1, first_missing_rows = 0;
    int first_bound_pos = -1, first_bound_rows = 0;
    const int total_rows = scenario_begin - scenario_reused;
    // Whole-prompt cold is lazy: a layer_by_layer candidate whose executed
    // passes are all matched by wall_end_to_end never demands cold_rows.
    std::optional<double> cold_once;
    for (int at = scenario_reused; at < scenario_begin;) {
      const int tail = std::min(rows_per_pass, scenario_begin - at);
      // Matched wall timing prices the pass once and proves no transfer on
      // top: a wall sample already holds whatever the transfer cost, so a
      // wall pass reads no shared shape traffic and adds no transfer time.
      const Sample wall_ahead = select_wall(measured.quotes, measured.scope, id, at, tail);
      if (wall_ahead.found) {
        priced += wall_ahead.ms;
        covered = false;
        if (uses_timing_looks_wrong(tail, rows_per_pass, suspect, Kind::wall_end_to_end, id, level_id, at))
          wrong = true;
        at += tail;
        continue;
      }
      // Hybrid cold path never assumes overlap: only a matched wall_end_to_end
      // sample can price the pass.
      if (path == ColdExpertPath::gpu_and_cpu) {
        out.refuse_reason =
            "no measured wall_end_to_end sample for gpu_and_cpu cold path in this scope: overlap is never assumed";
        out.partial_link_ms = partial;
        out.link_bytes = link_bytes;
        return out;
      }
      const ActiveTrafficCheck traffic =
          validate_active_traffic(needed.shape, quote, TrafficPhase::prefill_pass, at, at + tail, tail);
      if (!traffic.ok) {
        out.refuse_reason = traffic.refuse_reason;
        out.partial_link_ms = partial;
        out.link_bytes = link_bytes;
        return out;
      }
      const auto measured_cold = traffic.cold_bytes;
      if (!measured_cold) {
        out.refuse_reason = "no measured cold-expert routing traffic for pass rows: link bytes unknown, never guessed";
        out.partial_link_ms = partial;
        out.link_bytes = link_bytes;
        return out;
      }
      const double other_per_pass = prefill_other_link_bytes_pass(needed.shape, p, at, at + tail, rows_per_pass);
      if (!std::isfinite(other_per_pass) || other_per_pass < 0) {
        link_valid = false;
        break;
      }
      double pass_cold_bytes = 0;
      if (order == PrefillOrder::layer_by_layer) {
        if (total_rows > 0) {
          if (!cold_once.has_value()) {
            const auto measured_once = measured_cold_bytes(needed.shape, total_rows, p.experts);
            if (!measured_once) {
              out.refuse_reason =
                  "no measured cold-expert routing traffic for whole-prompt rows: link bytes unknown, never guessed";
              out.partial_link_ms = partial;
              out.link_bytes = link_bytes;
              return out;
            }
            cold_once = *measured_once;
          }
          pass_cold_bytes = *cold_once * (double(tail) / double(total_rows));
        }
      } else {
        pass_cold_bytes = *measured_cold;
      }
      const AdditionalTraffic add = candidate_pass_additional_traffic(quote, at, tail, rate);
      if (!add.ok) {
        out.refuse_reason = add.refuse_reason;
        out.partial_link_ms = partial;
        out.link_bytes = link_bytes;
        return out;
      }
      double pass_link = 0;
      double pass_link_ms = 0;
      if (path == ColdExpertPath::gpu_reads_ram) {
        const double link_bytes_needed = pass_cold_bytes + other_per_pass + add.bytes;
        if (!std::isfinite(link_bytes_needed) || link_bytes_needed < 0 ||
            !std::isfinite(add.bytes) || add.bytes < 0 || !std::isfinite(add.time_ms) || add.time_ms < 0) {
          link_valid = false;
          break;
        }
        if (link_bytes_needed > 0 && !have_link_rate) {
          out.refuse_reason = "no measured link rate: link bytes_per_ms is missing or not positive";
          out.partial_link_ms = partial;
          out.link_bytes = link_bytes;
          return out;
        }
        pass_link = link_bytes_needed;
        double link_part_ms = 0;
        const double base_link_bytes = pass_cold_bytes + other_per_pass;
        if (base_link_bytes > 0) {
          link_part_ms = base_link_bytes / rate;
        }
        if (!std::isfinite(pass_link) || pass_link < 0 || !std::isfinite(link_part_ms) || link_part_ms < 0) {
          link_valid = false;
          break;
        }
        pass_link_ms = link_part_ms + add.time_ms;
      } else {
        if (!cpu_rate.has_value() || !std::isfinite(*cpu_rate) || !(*cpu_rate > 0)) {
          out.refuse_reason =
              "no measured CPU cold-expert rate: cpu path needs explicit cpu_cold_expert_bytes_per_ms positive and "
              "finite, never guessed";
          out.partial_link_ms = partial;
          out.link_bytes = link_bytes;
          return out;
        }
        const double link_bytes_needed = other_per_pass + add.bytes;
        if (!std::isfinite(link_bytes_needed) || link_bytes_needed < 0 ||
            !std::isfinite(add.bytes) || add.bytes < 0 || !std::isfinite(add.time_ms) || add.time_ms < 0) {
          link_valid = false;
          break;
        }
        if (link_bytes_needed > 0 && !have_link_rate) {
          out.refuse_reason = "no measured link rate: link bytes_per_ms is missing or not positive";
          out.partial_link_ms = partial;
          out.link_bytes = link_bytes;
          return out;
        }
        pass_link = link_bytes_needed;
        double cold_part_ms = 0;
        if (pass_cold_bytes > 0) {
          cold_part_ms = pass_cold_bytes / *cpu_rate;
        }
        double other_part_ms = 0;
        if (other_per_pass > 0) {
          other_part_ms = other_per_pass / rate;
        }
        if (!std::isfinite(pass_link) || pass_link < 0 || !std::isfinite(cold_part_ms) || cold_part_ms < 0 ||
            !std::isfinite(other_part_ms) || other_part_ms < 0) {
          link_valid = false;
          break;
        }
        pass_link_ms = cold_part_ms + other_part_ms + add.time_ms;
      }
      if (!std::isfinite(pass_link) || pass_link < 0 || !std::isfinite(pass_link_ms) || pass_link_ms < 0) {
        link_valid = false;
        break;
      }
      partial += pass_link_ms;
      link_bytes += pass_link;
      {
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
  // Shared decode pricer for the main workload and mix shares.
  // Cold bytes come only from measured routing (never a uniform fallback);
  // other-read time is the exact 8-stretch trapezoid over the candidate's
  // own other link bytes at the measured other cost. Hybrid decode with
  // offloaded cold experts is refused: overlap is never assumed.
  auto price_decode_ms = [&](const PlanPoint& dp, int s_begin, int s_end, int s_rows, double s_tpr,
                             int pass_rows, ColdExpertPath dpath, std::optional<double> dcpu,
                             const MemoryNeeded::CandidateQuote& quote, std::string* err) -> std::optional<double> {
    auto fail = [&](const std::string& m) -> std::optional<double> {
      if (err) *err = m;
      return std::nullopt;
    };
    if (s_end <= s_begin) return 0.0;
    if (s_rows < 1 || !std::isfinite(s_tpr) || !(s_tpr > 0))
      return fail("no decode geometry quote: decode_rows and tokens_per_round must be positive");
    const ActiveTrafficCheck traffic =
        validate_active_traffic(needed.shape, quote, TrafficPhase::decode_span, s_begin, s_end, s_rows);
    if (!traffic.ok) return fail(traffic.refuse_reason);
    const auto measured_cold = traffic.cold_bytes;
    if (!measured_cold)
      return fail("no measured cold-expert routing traffic for decode rows: link bytes unknown, never guessed");
    if (dpath == ColdExpertPath::gpu_and_cpu) {
      const bool offloaded = needed.shape.experts > 0 && needed.shape.moe_visits > 0 && needed.shape.topk > 0 &&
                             needed.shape.expert_bytes > 0 && dp.experts < needed.shape.experts;
      if (offloaded) return fail("no measured decode timing for gpu_and_cpu cold path: overlap is never assumed");
    }
    // Other-read time without request_cost: exact 8-stretch trapezoid over
    // the candidate's own other link bytes (copy + exact host + QSA round)
    // at the measured other cost. No uniform cold fallback, no prefill link.
    const double rounds = double(std::max(1, s_end - s_begin)) / std::max(1.0, s_tpr);
    if (!std::isfinite(rounds) || !(rounds > 0)) return fail("non-finite or negative decode cost term");
    double other_mean = 0.0;
    {
      constexpr int kStretches = 8;
      for (int i = 0; i <= kStretches; ++i) {
        const int at = s_begin + int((int64_t(s_end - s_begin) * i) / kStretches);
        const double raw = decode_other_link_bytes_at(needed.shape, dp, at);
        if (!std::isfinite(raw) || raw < 0) return fail("non-finite or negative decode cost term");
        const double bytes = measured.link.other_cost * raw;
        if (!std::isfinite(bytes) || bytes < 0) return fail("non-finite or negative decode cost term");
        other_mean += bytes * (i == 0 || i == kStretches ? 0.5 : 1.0);
      }
      other_mean /= 8.0;
      if (!std::isfinite(other_mean) || other_mean < 0) return fail("non-finite or negative decode cost term");
    }
    // Link rate only where transfer actually prices: zero link bytes cost
    // zero ms without a rate; nonzero bytes refuse without have_link_rate.
    double other_time = 0.0;
    if (other_mean > 0) {
      if (!have_link_rate) return fail("no measured link rate: link bytes_per_ms is missing or not positive");
      other_time = rounds * other_mean / rate;
    }
    const double cold_total = rounds * *measured_cold;
    if (!std::isfinite(other_time) || other_time < 0 || !std::isfinite(cold_total) || cold_total < 0)
      return fail("non-finite or negative decode cost term");
    double cold_time = 0.0;
    if (dpath == ColdExpertPath::gpu_reads_ram) {
      const double cold_bytes = measured.link.cold_cost * cold_total;
      if (!std::isfinite(cold_bytes) || cold_bytes < 0) return fail("non-finite or negative decode cost term");
      if (cold_bytes > 0) {
        if (!have_link_rate) return fail("no measured link rate: link bytes_per_ms is missing or not positive");
        cold_time = cold_bytes / rate;
      }
    } else if (dpath == ColdExpertPath::cpu) {
      // Cpu decode needs its explicit rate whenever decode runs, even with
      // zero measured cold: wall-timed prefill without decode is the only
      // cpu case that ranks without a rate.
      if (!dcpu.has_value() || !std::isfinite(*dcpu) || !(*dcpu > 0))
        return fail(
            "no measured CPU cold-expert rate: cpu path needs explicit cpu_cold_expert_bytes_per_ms positive and "
            "finite, never guessed");
      cold_time = cold_total / *dcpu;
    } else if (cold_total > 0) {
      if (!dcpu.has_value() || !std::isfinite(*dcpu) || !(*dcpu > 0))
        return fail(
            "no measured CPU cold-expert rate: cpu path needs explicit cpu_cold_expert_bytes_per_ms positive and "
            "finite, never guessed");
      cold_time = cold_total / *dcpu;
    }
    double total = cold_time + other_time;
    const int round_step = std::max(1, int(std::max(1.0, s_tpr)));
    for (int at = s_begin; at < s_end; at += round_step) {
      const AdditionalTraffic add = candidate_decode_round_additional_traffic(quote, at, s_rows, rate);
      if (!add.ok) return fail(add.refuse_reason);
      if (add.bytes > 0 && !have_link_rate)
        return fail("no measured link rate: link bytes_per_ms is missing or not positive");
      if (!std::isfinite(add.bytes) || add.bytes < 0 || !std::isfinite(add.time_ms) || add.time_ms < 0)
        return fail("non-finite or negative decode cost term");
      total += add.time_ms;
      if (!std::isfinite(total) || total < 0) return fail("non-finite or negative decode cost term");
    }
    if (!std::isfinite(total) || total < 0) return fail("non-finite or negative decode cost term");
    return total;
  };
  // Mixed placements rank together: differing gpu_layers, KV layouts, expert
  // counts, orders, and paths compare on the same objective with distinct
  // lossless candidate_ids and separate anomaly groups. The decode floor
  // stays per slice per candidate.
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
    // Borrowing is not supported in PR 2 (deferred to PR 3): any quote
    // carrying borrow_target refuses whole, never priced and never executed.
    if (q.borrow_target.has_value()) {
      reject(id, epoch, "borrowing is not supported in PR 2 (deferred to PR 3): borrow_target refuses whole");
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
    // Layer-major full refusal (section 9 item 14). Any layer_by_layer
    // candidate refuses whole when any model-capability flag is true, naming
    // the disallowed feature. Never guessed.
    if (q.order == PrefillOrder::layer_by_layer) {
      std::string why;
      if (workload.has_gated_delta_net) why += "gated delta net; ";
      if (workload.has_special_drafter) why += "special drafter; ";
      if (workload.has_per_layer_embeddings) why += "per-layer embeddings; ";
      if (workload.has_hyper_connections) why += "hyper-connections; ";
      if (workload.has_attention_indexer) why += "attention indexer; ";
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
    p.qsa_round = double(q.qsa_round_bytes.value_or(0));
    p.qsa_prompt = double(q.qsa_prompt_bytes.value_or(0));
    p.max_ctx = workload.ctx;
    // Explicitly invalid CPU rates refuse up front; missing rates are
    // demanded lazily where CPU work actually prices (non-wall prefill,
    // cpu decode, cpu floor) so a wall-timed cpu pass with no decode ranks
    // without a separate CPU rate. Hybrid needs no CPU rate: only a matched
    // wall sample can price it, never assumed overlap.
    const bool rate_bad = workload.cpu_cold_expert_bytes_per_ms.has_value() &&
                          (!std::isfinite(*workload.cpu_cold_expert_bytes_per_ms) ||
                           *workload.cpu_cold_expert_bytes_per_ms <= 0);
    std::optional<double> cpu_rate;
    if (q.cold_path == ColdExpertPath::cpu || q.cold_path == ColdExpertPath::gpu_and_cpu) {
      if (rate_bad) {
        reject(id, epoch,
               "invalid measured CPU cold-expert rate: explicitly quoted rate is non-finite or not positive, never "
               "guessed");
        continue;
      }
      if (workload.cpu_cold_expert_bytes_per_ms.has_value())
        cpu_rate = *workload.cpu_cold_expert_bytes_per_ms;
    } else {
      if (workload.cpu_cold_expert_bytes_per_ms.has_value() &&
          std::isfinite(*workload.cpu_cold_expert_bytes_per_ms) && *workload.cpu_cold_expert_bytes_per_ms > 0)
        cpu_rate = *workload.cpu_cold_expert_bytes_per_ms;
    }
    // Cold-path aware decode floor, per slice with order and path fixed.
    std::string bound_err;
    if (!decode_bound_holds(needed.shape, p, workload, measured.link, rate, tokens_per_round, decode_rows,
                            q.cold_path, cpu_rate, q, &bound_err)) {
      reject(id, epoch, bound_err.empty() ? "decode bound fails: round link bytes exceed the target rate" : bound_err);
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
    // When a zero-work probe (prompt_rows == 0 && decode_tokens == 0) has no active phase,
    // still require explicit QSA quotes whenever QSA sink hosting is present.
    if (begin <= reused && workload.decode_tokens <= 0 && !workload.request_mix.has_value() &&
        (needed.shape.qsa_sink() > 0 || needed.shape.hosts_qsa(q.device_positions, q.max_ctx)) &&
        (!q.qsa_round_bytes.has_value() || !q.qsa_prompt_bytes.has_value())) {
      reject(id, epoch,
             "no QSA traffic quote: host-stored QSA requires explicit per-candidate qsa_round_bytes and qsa_prompt_bytes");
      continue;
    }
    // Main prefill shares the single price_prefill_range helper with prior
    // scenarios: one first-principles rule, zero duplication.
    const int rows_per_pass = q.rows_per_pass;
    const PrefillPrice main_prefill = price_prefill_range(reused, begin, rows_per_pass, id, level_id, p,
                                                          q.order, q.cold_path, cpu_rate, q);
    if (!main_prefill.ok) {
      reject(id, epoch, main_prefill.refuse_reason);
      continue;
    }
    double priced_prefill_ms = main_prefill.prefill_ms;
    double link_bytes = main_prefill.link_bytes;
    double partial_link_ms = main_prefill.partial_link_ms;
    bool covered = main_prefill.covered;
    bool compute_quoted = main_prefill.compute_quoted;
    bool timing_looks_wrong = main_prefill.timing_looks_wrong;
    double decode_ms = 0.0;
    if (workload.decode_tokens > 0) {
      std::string decode_err;
      const auto priced_decode = price_decode_ms(p, begin, end, decode_rows, tokens_per_round, rows_per_pass,
                                                 q.cold_path, cpu_rate, q, &decode_err);
      if (!priced_decode.has_value()) {
        reject(id, epoch, decode_err);
        continue;
      }
      decode_ms = *priced_decode;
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
    // Request-mix weighted pricing. When disabled, the main workload alone
    // decides. When enabled, every share prices with measured evidence for
    // its own executed passes (missing timing refuses), its own decode floor
    // per slice, and its own decode cost; the weighted whole wins.
    double final_prefill_ms = priced_prefill_ms;
    double final_decode_ms = decode_ms;
    double final_link_bytes = link_bytes;
    double final_partial_link_ms = partial_link_ms;
    bool final_covered = covered;
    bool final_timing_wrong = timing_looks_wrong;
    // Chat workload for the speed baseline: the single is_chat share alone,
    // never the weighted mix.
    double chat_prefill_ms = 0;
    double chat_decode_ms = 0;
    int chat_decode_tokens = 0;
    bool have_chat = false;
    if (workload.request_mix.has_value()) {
      double total_weight = 0;
      for (const auto& s : workload.request_mix->shares) total_weight += s.weight;
      double w_prefill = 0, w_decode = 0, w_link = 0, w_partial = 0;
      bool w_covered = true, w_wrong = false;
      bool scenario_failed = false;
      for (size_t si = 0; si < workload.request_mix->shares.size(); ++si) {
        const auto& s = workload.request_mix->shares[si];
        double s_tpr = 1.0;
        int s_rows = 1;
        if (s.decode_tokens > 0 && !s.plain_decode) {
          s_rows = *s.decode_rows;
          s_tpr = *s.tokens_per_round;
        }
        if (s.decode_tokens > 0 && s_rows > q.max_ctx) {
          reject(id, epoch, "request_mix share decode_rows exceeds quote max_ctx");
          scenario_failed = true;
          break;
        }
        CandidateWorkload tmp;
        tmp.ctx = workload.ctx;
        tmp.prompt_start = s.prompt_start;
        tmp.prompt_rows = s.prompt_rows;
        tmp.decode_tokens = s.decode_tokens;
        tmp.plain_decode = s.plain_decode;
        tmp.decode_rows = s.decode_rows;
        tmp.tokens_per_round = s.tokens_per_round;
        tmp.target_tok_s = s.min_tokens_per_second;
        std::string s_bound_err;
        if (!decode_bound_holds(needed.shape, p, tmp, measured.link, rate, s_tpr, s_rows, q.cold_path,
                                cpu_rate, q, &s_bound_err)) {
          if (!s_bound_err.empty()) {
            reject(id, epoch, "request_mix share " + std::to_string(si) + ": " + s_bound_err);
          } else {
            char reason[256];
            std::snprintf(reason, sizeof(reason),
                          "request_mix share %llu decode bound fails: round link bytes exceed its target rate",
                          static_cast<unsigned long long>(si));
            reject(id, epoch, reason);
          }
          scenario_failed = true;
          break;
        }
        const PrefillPrice sp = price_prefill_range(s.prompt_start, s.prompt_start + s.prompt_rows,
                                                    rows_per_pass, id, level_id, p, q.order, q.cold_path, cpu_rate,
                                                    q);
        if (!sp.ok) {
          reject(id, epoch, "request_mix share " + std::to_string(si) + ": " + sp.refuse_reason);
          scenario_failed = true;
          break;
        }
        const int s_begin = s.prompt_start + s.prompt_rows;
        const int s_end = s_begin + s.decode_tokens;
        double s_decode = 0.0;
        if (s.decode_tokens > 0) {
          std::string s_decode_err;
          const auto priced_s_decode =
              price_decode_ms(p, s_begin, s_end, s_rows, s_tpr, rows_per_pass, q.cold_path, cpu_rate,
                              q, &s_decode_err);
          if (!priced_s_decode.has_value()) {
            reject(id, epoch, "request_mix share has " + s_decode_err);
            scenario_failed = true;
            break;
          }
          s_decode = *priced_s_decode;
        }
        w_prefill += s.weight * sp.prefill_ms;
        w_decode += s.weight * s_decode;
        w_link += s.weight * sp.link_bytes;
        w_partial += s.weight * sp.partial_link_ms;
        if (!sp.covered) w_covered = false;
        if (sp.timing_looks_wrong) w_wrong = true;
        if (s.is_chat) {
          chat_prefill_ms = sp.prefill_ms;
          chat_decode_ms = s_decode;
          chat_decode_tokens = s.decode_tokens;
          have_chat = true;
        }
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
        reject(id, epoch, "non-finite weighted request_mix cost");
        continue;
      }
    }
    out.decode_ms = workload.request_mix.has_value() ? final_decode_ms : decode_ms;
    out.switch_ms = switch_ms;
    out.link_bytes = workload.request_mix.has_value() ? final_link_bytes : link_bytes;
    out.partial_link_ms = workload.request_mix.has_value() ? final_partial_link_ms : partial_link_ms;
    out.covered = workload.request_mix.has_value() ? final_covered : covered;
    out.compute_quoted = compute_quoted;
    out.timing_looks_wrong = workload.request_mix.has_value() ? final_timing_wrong : timing_looks_wrong;
    // Borrow candidates never reach here: refused whole above, never priced
    // and never executed.
    // Owner speed bars against the explicit baseline, enforced on the SAME
    // chat workload: the main workload in direct mode, the single is_chat
    // share alone in mix mode (never the weighted mix). Chat decode at most
    // 1 percent worse, first-token (chat prefill plus switch) at most 5
    // percent worse. Violations refuse with a reason naming the bar; strictly
    // cheapest still wins when bars hold. Missing chat decode with a decode
    // baseline refuses, never silently passes; first-token always compares,
    // even with zero prompt rows (a cached prompt's switch still counts).
    if (workload.speed_baseline.has_value()) {
      const auto& b = *workload.speed_baseline;
      if (b.baseline_decode_ms.has_value()) {
        double chat_decode_to_check = 0;
        bool have_chat_decode = false;
        if (!workload.request_mix.has_value()) {
          if (workload.decode_tokens <= 0) {
            reject(id, epoch, "speed baseline has baseline_decode_ms but workload has no chat decode tokens");
            continue;
          }
          chat_decode_to_check = decode_ms;
          have_chat_decode = true;
        } else {
          if (!have_chat || chat_decode_tokens <= 0) {
            reject(id, epoch, "speed baseline has baseline_decode_ms but workload has no chat decode tokens");
            continue;
          }
          chat_decode_to_check = chat_decode_ms;
          have_chat_decode = true;
        }
        if (have_chat_decode) {
          const double baseline = *b.baseline_decode_ms;
          if (chat_decode_to_check > baseline * 1.01 + 1e-9) {
            char reason[320];
            std::snprintf(reason, sizeof(reason),
                          "decode bar (1%%): decode %.3f ms exceeds baseline %.3f ms by more than 1%% (candidate %s vs "
                          "baseline %s)",
                          chat_decode_to_check, baseline, id.c_str(), b.baseline_candidate_id.c_str());
            reject(id, epoch, reason);
            continue;
          }
        }
      }
      if (b.baseline_first_token_ms.has_value()) {
        double chat_first_token_to_check = 0;
        if (!workload.request_mix.has_value()) {
          chat_first_token_to_check = priced_prefill_ms + switch_ms;
        } else {
          chat_first_token_to_check = chat_prefill_ms + switch_ms;
        }
        const double baseline = *b.baseline_first_token_ms;
        if (chat_first_token_to_check > baseline * 1.05 + 1e-9) {
          char reason[320];
          std::snprintf(reason, sizeof(reason),
                        "first-token bar (5%%): prefill+switch %.3f ms exceeds baseline %.3f ms by more than 5%% "
                        "(candidate %s vs baseline %s)",
                        chat_first_token_to_check, baseline, id.c_str(), b.baseline_candidate_id.c_str());
          reject(id, epoch, reason);
          continue;
        }
      }
    }
    if (!compute_quoted || !std::isfinite(priced_prefill_ms) || priced_prefill_ms < 0) {
      reject(id, epoch, "unpriced prefill: missing compute evidence with no exact total");
      continue;
    }
    if (workload.request_mix.has_value() && (!std::isfinite(final_prefill_ms) || final_prefill_ms < 0)) {
      reject(id, epoch, "non-finite weighted request_mix prefill");
      continue;
    }
    out.prefill_ms = workload.request_mix.has_value() ? final_prefill_ms : priced_prefill_ms;
    out.whole_ms =
        (workload.request_mix.has_value() ? final_prefill_ms : priced_prefill_ms) + switch_ms + out.decode_ms;
    if (!(*out.whole_ms >= 0) || !std::isfinite(*out.whole_ms)) {
      reject(id, epoch, "non-finite whole_ms: decode, switch, or prefill");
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
