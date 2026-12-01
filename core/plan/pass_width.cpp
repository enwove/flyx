// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/pass_width.h"

#include <algorithm>

namespace flyx::plan {

void reference_spans(int ctx, int chunk, RequestSpan out[3]) {
  int lengths[3];
  joint_lengths(std::max(2, ctx), lengths);
  const int fresh = std::max(1, std::max(2, lengths[0]) - kReplyGuess);
  for (int i = 0; i < 3; ++i) {
    RequestSpan& s = out[i];
    s = RequestSpan{};
    s.end = std::max(2, lengths[i]);
    s.begin = std::max(1, s.end - kReplyGuess);
    s.reused = std::max(0, s.begin - fresh);
    s.chunk = std::max(1, chunk);
  }
}

double reference_cost(const JointShape& shape, const PlanPoint& p, int ctx, int chunk, double pass_bytes,
                      const LinkModel& link) {
  RequestSpan spans[3];
  reference_spans(ctx, chunk, spans);
  const double rate = link.bytes_per_ms > 0 ? link.bytes_per_ms : kDefaultLinkBytesPerMs;
  double sum = 0;
  for (const RequestSpan& s : spans) {
    const double passes = double((s.begin - s.reused + s.chunk - 1) / s.chunk);
    sum += request_cost(shape, p, s, link).total() + passes * pass_bytes / rate;
  }
  return sum / 3;
}

double pass_width_cost(const JointShape& shape, const PassWidth& w, int ctx, const LinkModel& link) {
  const int all = std::max(2, ctx);
  return reference_cost(shape, PlanPoint{w.experts, all, 0, all}, ctx, w.rows, 0, link);
}

int cheapest_width(const JointShape& shape, const std::vector<PassWidth>& candidates, int ctx,
                   std::vector<double>* costs, const LinkModel& link) {
  std::vector<double> c;
  for (const PassWidth& w : candidates) c.push_back(pass_width_cost(shape, w, ctx, link));
  if (costs) *costs = c;
  if (c.empty()) return -1;
  const double least = *std::min_element(c.begin(), c.end());
  for (size_t i = 0; i < c.size(); ++i)
    if (c[i] <= least * (1.0 + kJointTie)) return int(i);
  return -1;
}

}  // namespace flyx::plan
