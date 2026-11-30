// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/request_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace flyx::plan {

namespace {

// The distinct cold experts `rows` rows touch in one visit, uniform routing (RFC 3.4's P = 1 - (1 - s)^R), by their
// bytes over every visit.
double cold_bytes(const JointShape& shape, int rows, int experts) {
  if (shape.experts <= 0) return 0;
  const double touch = 1.0 - std::pow(1.0 - double(shape.topk) / shape.experts, double(std::max(1, rows)));
  return double(shape.moe_visits) * double(std::max(0, shape.experts - experts)) * touch * shape.expert_bytes;
}

// The exact positions before `at` past the device's part that a read of [0, at) takes over the link (AUTO: those
// below the switch alone, past it the copy stands in).
double exact_host_bytes(const JointShape& shape, const PlanPoint& p, int at, bool through_copy) {
  const int end = through_copy ? std::min(at, p.strata_from) : at;
  return end > p.device_positions ? double(end - p.device_positions) * double(shape.kv_bytes) : 0.0;
}

}  // namespace

double round_cold_bytes(const JointShape& shape, int rows, int experts) { return cold_bytes(shape, rows, experts); }

double round_link_bytes(const JointShape& shape, int rows, const PlanPoint& p, int at, double cold_share) {
  const double scan = at >= p.strata_from ? double(p.hosted) * double(shape.copy_bytes) * double(at) : 0.0;
  return cold_share * cold_bytes(shape, rows, p.experts) + scan + exact_host_bytes(shape, p, at, true);
}

double prefill_link_bytes(const JointShape& shape, int chunk, const PlanPoint& p, int from, int to) {
  if (to <= from) return 0;
  const int c = std::max(1, chunk);
  double bytes = 0;
  // Each pass reads its cold experts and every exact position before its end that is in host memory: prompt passes
  // read the cache, never the copy.
  for (int at = from; at < to;) {
    const int end = std::min(to, at + c);
    bytes += cold_bytes(shape, end - at, p.experts) + exact_host_bytes(shape, p, end, false);
    at = end;
  }
  return bytes;
}

RequestCost request_cost(const JointShape& shape, const PlanPoint& p, const RequestSpan& span, const LinkModel& link) {
  const double rate = link.bytes_per_ms > 0 ? link.bytes_per_ms : kDefaultLinkBytesPerMs;
  RequestCost c;
  c.prefill_ms = prefill_link_bytes(shape, span.chunk, p, span.reused, span.begin) / rate;
  // Decode: the rounds' bytes averaged over eight stretches of [begin, end] (their ends, each half weighed: the
  // trapezoid rule on bytes that grow in pieces linear in the position).
  const int begin = std::max(0, span.begin), end = std::max(begin, span.end);
  const double rounds = double(std::max(1, end - begin)) / std::max(1.0, span.tokens_per_round);
  constexpr int kStretches = 8;
  double mean = 0;
  for (int i = 0; i <= kStretches; ++i) {
    const int at = begin + int((int64_t(end - begin) * i) / kStretches);
    mean += round_link_bytes(shape, span.rows, p, at, link.cold_share) * (i == 0 || i == kStretches ? 0.5 : 1.0);
  }
  mean /= kStretches;
  c.decode_ms = rounds * mean / rate;
  return c;
}

double switch_ms(uint64_t bytes, const LinkModel& link) {
  const double rate = link.switch_bytes_per_ms > 0 ? link.switch_bytes_per_ms
                      : link.bytes_per_ms > 0      ? link.bytes_per_ms
                                                   : kDefaultLinkBytesPerMs;
  return link.switch_fixed_ms + double(bytes) / rate;
}

double expected_gain(const JointShape& shape, const PlanPoint& now, const PlanPoint& next, const RequestSpan* recent,
                     int n, const LinkModel& link, double ewma, double back_ms) {
  double sum = 0, weights = 0, w = 1;
  for (int i = 0; i < n; ++i, w *= 1.0 - std::clamp(ewma, 0.0, 1.0)) {
    const double gain =
        request_cost(shape, now, recent[i], link).total() - request_cost(shape, next, recent[i], link).total();
    sum += w * std::max(gain, -std::max(0.0, back_ms));
    weights += w;
  }
  return weights > 0 ? sum / weights : 0.0;
}

SwitchVerdict judge_switch(const JointShape& shape, const PlanPoint& now, const PlanPoint& next,
                           const RequestSpan& span, uint64_t switch_bytes, double later_ms, const LinkModel& link,
                           const SwitchPolicy& policy, bool reverses) {
  SwitchVerdict v;
  const RequestCost a = request_cost(shape, now, span, link), b = request_cost(shape, next, span, link);
  v.request_ms = a.total();
  v.gain_ms = a.total() - b.total();
  v.later_ms = later_ms;
  v.cost_ms = switch_ms(switch_bytes, link);
  const double margin = (reverses ? 2.0 : 1.0) * policy.cost_factor;
  const int later = std::max(1, policy.horizon) - 1;
  const double over_horizon = v.gain_ms + double(later) * later_ms;
  char why[320];
  if (v.gain_ms <= 0 || v.gain_ms < policy.min_gain * v.request_ms) {
    std::snprintf(why, sizeof why, "gain %.0f ms of %.0f ms, under %.0f%%", v.gain_ms, v.request_ms,
                  policy.min_gain * 100);
  } else if (over_horizon < margin * v.cost_ms) {
    std::snprintf(why, sizeof why,
                  "gain %.0f ms and %.0f ms each for %d requests like the recent ones, under %.1fx the switch's %.0f ms",
                  v.gain_ms, later_ms, later, margin, v.cost_ms);
  } else if (policy.ttft_guard > 0 && v.cost_ms > policy.ttft_guard * a.prefill_ms) {
    std::snprintf(why, sizeof why, "the switch's %.0f ms over %.0f%% of the prefill's %.0f ms", v.cost_ms,
                  policy.ttft_guard * 100, a.prefill_ms);
  } else {
    v.go = true;
    std::snprintf(why, sizeof why,
                  "gain %.0f ms of %.0f ms (prefill %+.0f, decode %+.0f) and %.0f ms each for %d requests like the "
                  "recent ones, for a %.0f ms switch",
                  v.gain_ms, v.request_ms, a.prefill_ms - b.prefill_ms, a.decode_ms - b.decode_ms, later_ms, later,
                  v.cost_ms);
  }
  v.why = why;
  return v;
}

}  // namespace flyx::plan
