// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/request_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx::plan {

namespace {

// The distinct cold experts `rows` rows touch in one visit, uniform routing (RFC 3.4's P = 1 - (1 - s)^R), by their
// bytes over every visit.
double uniform_cold_bytes(const MemorySizeCalculator& shape, int rows, int experts) {
  if (shape.experts <= 0) return 0;
  const double touch = 1.0 - std::pow(1.0 - double(shape.topk) / shape.experts, double(std::max(1, rows)));
  return double(shape.moe_visits) * double(std::max(0, shape.experts - experts)) * touch * shape.expert_bytes;
}

// The same by the backend's routing profile where it reports one (shape.cold_touched, at the counts of rows it was
// read at, between them on a line in log rows), else uniform routing's, and never more than uniform routing's every
// cold expert.  The placement keeps the experts the routes favour on the device: the coldest few of 128 take a
// fraction of a percent of a token's routes, which uniform routing counts at their number's share (Q2_K_XL on an RTX
// 5070 Ti, 115 against 105 experts: +0.4 ms a token measured, +4.3 priced uniformly at the link's rate), and a prompt
// pass of 256 rows reads only some of the coldest.
double cold_bytes(const MemorySizeCalculator& shape, int rows, int experts) {
  const double uniform = uniform_cold_bytes(shape, rows, experts);
  const size_t m = std::min(shape.cold_rows.size(), shape.cold_touched.size());
  if (!m) return uniform;
  rows = std::max(1, rows);
  size_t hi = 0;
  while (hi + 1 < m && shape.cold_rows[hi] < rows) ++hi;
  auto at = [&](size_t i) {
    const auto& t = shape.cold_touched[i];
    return t.empty() ? 0.0 : t[size_t(std::clamp(experts, 0, int(t.size()) - 1))];
  };
  double touched = at(hi);
  if (hi > 0 && shape.cold_rows[hi] > rows) {  // between two counts read: on the line in log rows
    const double a = std::log(double(shape.cold_rows[hi - 1])), b = std::log(double(shape.cold_rows[hi]));
    const double f = (std::log(double(rows)) - a) / (b - a);
    touched = at(hi - 1) + f * (touched - at(hi - 1));
  }
  return std::min(uniform, touched * shape.expert_bytes);
}

// The exact positions before `at` past the device's part that a read of [0, at) takes over the link (AUTO: those
// below the switch alone, past it the copy stands in).
double exact_host_bytes(const MemorySizeCalculator& shape, const PlanPoint& p, int at, bool through_copy) {
  const int end = through_copy ? std::min(at, p.strata_from) : at;
  const uint64_t exact = shape.kv_bytes - std::min(shape.kv_bytes, shape.qsa_bytes);
  return end > p.device_positions ? double(end - p.device_positions) * double(exact) : 0.0;
}

// Backend-reported QSA reads start beyond the sink, independently of the ordinary K/V boundary.
int qsa_start(const MemorySizeCalculator& shape, const PlanPoint& p) {
  const int sink = shape.qsa_sink();
  return sink > 0 ? sink : p.device_positions;
}

}  // namespace

double round_cold_bytes(const MemorySizeCalculator& shape, int rows, int experts) { return cold_bytes(shape, rows, experts); }

double round_link_bytes(const MemorySizeCalculator& shape, int rows, const PlanPoint& p, int at, double cold_cost,
                        double other_cost) {
  const double scan = at >= p.strata_from ? double(p.hosted) * double(shape.copy_bytes) * double(at) : 0.0;
  return cold_cost * cold_bytes(shape, rows, p.experts) +
         other_cost * (scan + exact_host_bytes(shape, p, at, true) + (at > qsa_start(shape, p) ? p.qsa_round : 0.0));
}

double prefill_link_bytes(const MemorySizeCalculator& shape, int chunk, const PlanPoint& p, int from, int to) {
  if (to <= from) return 0;
  const int c = std::max(1, chunk);
  const int sink = qsa_start(shape, p);
  const bool stage = shape.qsa_stage && shape.hosts_qsa(p.device_positions, p.max_ctx);
  double bytes = 0;
  // Each pass reads its cold experts and every exact position before its end that is in host memory: prompt passes
  // read the cache, never the copy.
  for (int at = from; at < to;) {
    const int end = std::min(to, at + c);
    bytes += cold_bytes(shape, end - at, p.experts) + exact_host_bytes(shape, p, end, false);
    if (stage && end - at > FLYX_MAX_ROWS && at > sink)
      bytes += double(at - sink) * shape.qsa_states * double(shape.qsa_kv_bytes);
    else
      bytes += double(std::max(0, end - std::max(at, sink))) * p.qsa_prompt;
    at = end;
  }
  return bytes;
}

RequestCost request_cost(const MemorySizeCalculator& shape, const PlanPoint& p, const RequestSpan& span, const LinkModel& link) {
  const double rate = link.bytes_per_ms > 0 ? link.bytes_per_ms : kDefaultLinkBytesPerMs;
  RequestCost c;
  const int rows = std::max(1, p.rows > 0 ? p.rows : span.chunk);
  c.prefill_ms = prefill_link_bytes(shape, rows, p, span.reused, span.begin) / rate;
  if (span.begin > span.reused) c.prefill_ms += double((span.begin - span.reused + rows - 1) / rows) * link.pass_ms;
  // Decode: the rounds' bytes averaged over eight stretches of [begin, end] (their ends, each half weighed: the
  // trapezoid rule on bytes that grow in pieces linear in the position).
  const int begin = std::max(0, span.begin), end = std::max(begin, span.end);
  const double rounds = double(std::max(1, end - begin)) / std::max(1.0, span.tokens_per_round);
  constexpr int kStretches = 8;
  double mean = 0;
  for (int i = 0; i <= kStretches; ++i) {
    const int at = begin + int((int64_t(end - begin) * i) / kStretches);
    mean += round_link_bytes(shape, span.rows, p, at, link.cold_cost, link.other_cost) *
            (i == 0 || i == kStretches ? 0.5 : 1.0);
  }
  mean /= kStretches;
  c.decode_ms = rounds * mean / rate;
  return c;
}

}  // namespace flyx::plan
