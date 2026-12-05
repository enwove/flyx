// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/request_plan.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <vector>

#include "core/plan/pass_width.h"
#include "flyx/backend_abi.h"

namespace flyx::plan {

namespace {

// The distinct cold experts `rows` rows touch in one visit, uniform routing (RFC 3.4's P = 1 - (1 - s)^R), by their
// bytes over every visit.
double uniform_cold_bytes(const JointShape& shape, int rows, int experts) {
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
double cold_bytes(const JointShape& shape, int rows, int experts) {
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
double exact_host_bytes(const JointShape& shape, const PlanPoint& p, int at, bool through_copy) {
  const int end = through_copy ? std::min(at, p.strata_from) : at;
  const uint64_t exact = shape.kv_bytes - std::min(shape.kv_bytes, shape.qsa_bytes);
  return end > p.device_positions ? double(end - p.device_positions) * double(exact) : 0.0;
}

// Backend-reported QSA reads start beyond the sink, independently of the ordinary K/V boundary.
int qsa_start(const JointShape& shape, const PlanPoint& p) {
  const int sink = shape.qsa_sink();
  return sink > 0 ? sink : p.device_positions;
}

}  // namespace

double round_cold_bytes(const JointShape& shape, int rows, int experts) { return cold_bytes(shape, rows, experts); }

bool decode_no_slower(const JointShape& shape, int rows, const PlanPoint& now, const PlanPoint& p, int begin, int end,
                      double cold_cost, double other_cost) {
  end = std::max(begin, end);
  std::vector<int> at = {begin, end};
  for (const PlanPoint* q : {&now, &p})
    for (const int b : {q->strata_from, q->device_positions, qsa_start(shape, *q)})
      for (const int d : {-1, 0, 1})
        if (b + d > begin && b + d < end) at.push_back(b + d);
  for (const int a : at)
    if (round_link_bytes(shape, rows, p, a, cold_cost, other_cost) >
        round_link_bytes(shape, rows, now, a, cold_cost, other_cost))
      return false;
  return true;
}

double round_link_bytes(const JointShape& shape, int rows, const PlanPoint& p, int at, double cold_cost,
                        double other_cost) {
  const double scan = at >= p.strata_from ? double(p.hosted) * double(shape.copy_bytes) * double(at) : 0.0;
  return cold_cost * cold_bytes(shape, rows, p.experts) +
         other_cost * (scan + exact_host_bytes(shape, p, at, true) + (at > qsa_start(shape, p) ? p.qsa_round : 0.0));
}

namespace {

// Solves the n x n system a x = b (n <= 3) by elimination with partial pivoting; false where it is singular.
bool solve(int n, double a[3][3], double b[3], double x[3]) {
  for (int i = 0; i < n; ++i) {
    int pivot = i;
    for (int r = i + 1; r < n; ++r)
      if (std::fabs(a[r][i]) > std::fabs(a[pivot][i])) pivot = r;
    if (std::fabs(a[pivot][i]) < 1e-12) return false;
    std::swap(a[i], a[pivot]);
    std::swap(b[i], b[pivot]);
    for (int r = i + 1; r < n; ++r) {
      const double f = a[r][i] / a[i][i];
      for (int c = i; c < n; ++c) a[r][c] -= f * a[i][c];
      b[r] -= f * b[i];
    }
  }
  for (int i = n - 1; i >= 0; --i) {
    double v = b[i];
    for (int c = i + 1; c < n; ++c) v -= a[i][c] * x[c];
    x[i] = v / a[i][i];
  }
  return true;
}

}  // namespace

RoundFit fit_rounds(const RoundSample* s, int n) {
  RoundFit fit;
  std::vector<RoundSample> rows;
  double cold2 = 0, other2 = 0;
  for (int i = 0; i < n; ++i)
    if (s[i].round_ms > 0 && (s[i].cold_ms > 0 || s[i].other_ms > 0)) {
      rows.push_back(s[i]);
      cold2 += s[i].cold_ms * s[i].cold_ms, other2 += s[i].other_ms * s[i].other_ms;
    }
  if (rows.empty()) return fit;
  // Rounds that all read the same priced bytes (one split, one row count, the same reads past the switch) cannot tell
  // slower reads from more compute: which part takes their remainder would be the ridges' choice alone.  The reads keep
  // their price, the measured link rate's, and the remainder is compute, until rounds whose reads differ say otherwise.
  // On Inkling-2-Mini NVFP4 at 4K (RTX 5070 Ti) the ridges put half of one request's 9.0 ms rounds beside 1.2 ms of
  // priced cold reads into the reads, pricing each cold read 3.2x, where the backend times reads in place at 44.9 GB/s
  // against 48.6 GB/s copies; the next request then chose 102 experts and 1,024-row passes over 95 and 2,048, every
  // request after it 0.1 s slower.  A remainder below 0 is fitted as before (reads cheaper than priced).
  bool same_reads = true;
  double remainder = 0;
  for (const RoundSample& r : rows) {
    same_reads = same_reads && r.cold_ms == rows.front().cold_ms && r.other_ms == rows.front().other_ms;
    remainder += r.round_ms - r.cold_ms - r.other_ms;
  }
  if (same_reads && remainder >= 0) {
    fit.compute_ms = remainder / double(rows.size());
    return fit;
  }
  // A ridge towards the prices (cold 1, other 1) of one weight for both, 0.3 of a sample at the larger part's size: a
  // residual goes mostly to the part that dominates the rounds, a part they barely hold stays near its price.  A
  // compute towards 0 at 0.3 of a sample.
  const double ridge = 0.3 * std::max(cold2, other2) / double(rows.size()), ridge_compute = 0.3;
  auto fit_with = [&](bool compute, RoundFit* out) {
    const int k = compute ? 3 : 2;  // unknowns: cold, other[, compute]
    double a[3][3] = {}, b[3] = {}, x[3] = {};
    for (const RoundSample& r : rows) {
      const double v[3] = {r.cold_ms, r.other_ms, 1.0};
      for (int i = 0; i < k; ++i) {
        for (int j = 0; j < k; ++j) a[i][j] += v[i] * v[j];
        b[i] += v[i] * r.round_ms;
      }
    }
    a[0][0] += ridge, b[0] += ridge;
    a[1][1] += ridge, b[1] += ridge;
    if (compute) a[2][2] += ridge_compute;
    if (!solve(k, a, b, x)) return false;
    out->cold = x[0], out->other = x[1], out->compute_ms = compute ? x[2] : 0;
    return true;
  };
  RoundFit got;
  if (!fit_with(true, &got) || got.compute_ms < 0) {
    got = {};
    if (!fit_with(false, &got)) return fit;
  }
  got.cold = std::clamp(got.cold, kColdLeast, kColdMost);
  got.other = std::clamp(got.other, kOtherLeast, kOtherMost);
  got.compute_ms = std::max(0.0, got.compute_ms);
  return got;
}

double prefill_link_bytes(const JointShape& shape, int chunk, const PlanPoint& p, int from, int to) {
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

RequestCost request_cost(const JointShape& shape, const PlanPoint& p, const RequestSpan& span, const LinkModel& link) {
  const double rate = link.bytes_per_ms > 0 ? link.bytes_per_ms : kDefaultLinkBytesPerMs;
  RequestCost c;
  const int rows = std::max(1, p.rows > 0 ? p.rows : span.chunk);
  c.prefill_ms = prefill_link_bytes(shape, rows, p, span.reused, span.begin) / rate;
  // Each pass costs its rows' own compute from the load's measured curve: a point is a whole pass of those rows less
  // its cold reads, so it already holds that width's fixed work (launches, boundaries); adding pass_ms on top would
  // charge it twice.  Without a curve, the link's reads and pass_ms (the load's calibration pass less its cold reads)
  // price every pass alike, as they always have.
  const bool measured = link.compute && !link.compute->empty();
  for (int at = span.reused; at < span.begin;) {
    const int end = std::min(span.begin, at + rows);
    if (measured)
      c.prefill_ms += link.compute->at(end - at);
    else
      c.prefill_ms += link.pass_ms;
    at = end;
  }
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

namespace {
double page_rate(const LinkModel& link, PageWay way) {
  const PageRate& r = link.pages(way);
  return r.bytes_per_ms > 0 ? r.bytes_per_ms : link.bytes_per_ms > 0 ? link.bytes_per_ms : kDefaultLinkBytesPerMs;
}
}  // namespace

double pages_ms(uint64_t bytes, const LinkModel& link, PageWay way) {
  return std::max(0.0, link.pages(way).fixed_ms) + double(bytes) / page_rate(link, way);
}

double switch_ms(uint64_t bytes, const LinkModel& link, PageWay way, uint64_t state_bytes) {
  const double scale = std::max(1.0, link.switch_scale);
  const double pages = pages_ms(bytes, link, way) * scale + std::max(0.0, link.relayout_ms);
  if (!state_bytes) return pages;
  const double rate = page_rate(link, way);
  return pages + (link.state_bytes_per_ms > 0 ? 2.0 * double(state_bytes) / link.state_bytes_per_ms
                                              : 2.0 * double(state_bytes) / rate * scale);
}

double expected_gain(const JointShape& shape, const PlanPoint& now, const PlanPoint& next, const RequestSpan* recent,
                     int n, const LinkModel& link, double ewma, double back_ms) {
  return expected_gain(recent, n, ewma, back_ms, [&](const RequestSpan& s) {
    return request_cost(shape, now, s, link).total() - request_cost(shape, next, s, link).total();
  });
}

double expected_gain(const RequestSpan* recent, int n, double ewma, double back_ms,
                     const std::function<double(const RequestSpan&)>& gain) {
  double sum = 0, weights = 0, w = 1;
  for (int i = 0; i < n; ++i, w *= 1.0 - std::clamp(ewma, 0.0, 1.0)) {
    sum += w * std::max(gain(recent[i]), -std::max(0.0, back_ms));
    weights += w;
  }
  return weights > 0 ? sum / weights : 0.0;
}

SwitchVerdict judge_switch(const JointShape& shape, const PlanPoint& now, const PlanPoint& next,
                           const RequestSpan& span, uint64_t switch_bytes, double later_ms, const LinkModel& link,
                           const SwitchPolicy& policy, bool reverses, uint64_t state_bytes) {
  return judge_switch(request_cost(shape, now, span, link), request_cost(shape, next, span, link), switch_bytes,
                      page_way(now.experts, next.experts), later_ms, link, policy, reverses, state_bytes);
}

SwitchVerdict judge_switch(RequestCost a, RequestCost b, uint64_t switch_bytes, PageWay way, double later_ms,
                           const LinkModel& link, const SwitchPolicy& policy, bool reverses, uint64_t state_bytes) {
  SwitchVerdict v;
  v.request_ms = a.total();
  v.gain_ms = a.total() - b.total();
  v.later_ms = later_ms;
  v.cost_ms = switch_ms(switch_bytes, link, way, state_bytes);
  const double margin = (reverses ? 2.0 : 1.0) * policy.cost_factor;
  const int later = std::max(1, policy.horizon) - 1;
  const double over_horizon = v.gain_ms + double(later) * later_ms;
  char why[320];
  if (v.gain_ms <= 0 || v.gain_ms < policy.min_gain * v.request_ms) {
    std::snprintf(why, sizeof why, "gain %.0f ms of %.0f ms, under %.0f%%", v.gain_ms, v.request_ms,
                  policy.min_gain * 100);
  } else if (v.gain_ms < v.cost_ms) {
    // The move must repay itself here before the later requests' gains are counted: paying more for the pages than
    // this request saves is a loss the requests after it merely may win back.
    std::snprintf(why, sizeof why, "gain %.0f ms, under the switch's %.0f ms", v.gain_ms, v.cost_ms);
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
