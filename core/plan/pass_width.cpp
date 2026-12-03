// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/pass_width.h"

#include <algorithm>

#include "flyx/backend_abi.h"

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

void PassCompute::set(int rows, double ms) {
  if (rows <= 0) return;
  const double v = std::max(0.0, ms);
  for (Point& p : points) {
    if (p.rows == rows) {
      p.ms = v;
      return;
    }
  }
  points.push_back({rows, v});
  std::sort(points.begin(), points.end(), [](const Point& a, const Point& b) { return a.rows < b.rows; });
}

bool PassCompute::has(int rows) const {
  for (const Point& p : points)
    if (p.rows == rows) return true;
  return false;
}

double PassCompute::at(int rows) const {
  if (points.empty() || rows <= 0) return 0.0;
  if (points.size() == 1) return std::max(0.0, points[0].ms * (double(rows) / double(points[0].rows)));
  size_t lo = 0;
  if (rows <= points.front().rows) {
    if (rows == points.front().rows) return points.front().ms;
    lo = 0;
  } else if (rows >= points.back().rows) {
    if (rows == points.back().rows) return points.back().ms;
    lo = points.size() - 2;
  } else {
    while (lo + 1 < points.size() - 1 && points[lo + 1].rows < rows) ++lo;
  }
  const Point& a = points[lo];
  const Point& b = points[lo + 1];
  const double slope = (b.ms - a.ms) / double(b.rows - a.rows);
  if (rows < a.rows) return std::max(0.0, a.ms + std::max(0.0, slope) * double(rows - a.rows));
  if (rows > b.rows) return std::max(0.0, b.ms + std::max(0.0, slope) * double(rows - b.rows));
  return std::max(0.0, a.ms + slope * double(rows - a.rows));
}

double reference_cost(const JointShape& shape, const PlanPoint& p, int ctx, int chunk, double pass_bytes,
                      const LinkModel& link, const PassCompute* compute) {
  RequestSpan spans[3];
  reference_spans(ctx, chunk, spans);
  const double rate = link.bytes_per_ms > 0 ? link.bytes_per_ms : kDefaultLinkBytesPerMs;
  double sum = 0;
  for (const RequestSpan& s : spans) {
    const double passes = double((s.begin - s.reused + s.chunk - 1) / s.chunk);
    double compute_ms = 0;
    if (compute && !compute->empty()) {
      for (int at = s.reused; at < s.begin;) {
        const int end = std::min(s.begin, at + s.chunk);
        compute_ms += compute->at(end - at);
        at = end;
      }
    }
    sum += request_cost(shape, p, s, link).total() + passes * pass_bytes / rate + compute_ms;
  }
  return sum / 3;
}

double pass_width_cost(const JointShape& shape, const PassWidth& w, int ctx, const LinkModel& link,
                       const PassCompute* compute) {
  const int all = std::max(2, ctx);
  const double qsa_round = !w.qsa && w.qsa_hosted ? qsa_prior_row_bytes(shape, w.qsa_device_positions, all) : 0.0;
  double total = reference_cost(shape, PlanPoint{w.experts, all, 0, all, 0, qsa_round}, ctx, w.rows, 0, link, compute);
  if (w.qsa) {
    const double rate = link.bytes_per_ms > 0 ? link.bytes_per_ms : kDefaultLinkBytesPerMs;
    const double fetch_rate = link.qsa_fetch_bytes_per_ms > 0 ? link.qsa_fetch_bytes_per_ms : rate;
    RequestSpan spans[3];
    reference_spans(ctx, w.rows, spans);
    double qsa_ms = 0;
    for (const RequestSpan& s : spans) {
      for (int at = s.reused; at < s.begin; at += s.chunk) {
        const auto bytes = qsa_prefill_bytes(w.qsa, at, std::min(s.begin, at + s.chunk));
        qsa_ms += bytes.staged / rate + bytes.fetched / fetch_rate;
      }
      qsa_ms += (qsa_round_bytes(w.qsa, s.begin) + qsa_round_bytes(w.qsa, s.end)) *
                (s.end - s.begin) / (2.0 * rate);
    }
    return total + qsa_ms / 3.0;
  }
  if (w.qsa_hosted && shape.qsa_states > 0 && shape.qsa_keep > 0 && shape.qsa_group > 0 && shape.qsa_kv_bytes > 0) {
    // Unstaged, a wide pass fetches each scoring tile's selected groups from host memory (the backend's tile:
    // shape.qsa_tile_rows rows) at the rate the backend measured for that fetch (link.qsa_fetch_bytes_per_ms: its
    // scattered narrow reads; not measured: the link's); staged, it copies [sink, at) of each QSA layer contiguously at
    // the link's rate.
    const double rate = link.bytes_per_ms > 0 ? link.bytes_per_ms : kDefaultLinkBytesPerMs;
    const double fetch_rate = link.qsa_fetch_bytes_per_ms > 0 ? link.qsa_fetch_bytes_per_ms : rate;
    const int tile_rows = std::max(1, shape.qsa_tile_rows);
    const int sink = shape.qsa_sink();
    RequestSpan spans[3];
    reference_spans(ctx, w.rows, spans);
    double qsa_ms = 0;
    for (const RequestSpan& s : spans) {
      for (int at = s.reused; at < s.begin; at += s.chunk) {
        if (at <= sink) continue;
        const int r = std::min(s.chunk, s.begin - at);
        const int host_pos = at - sink;
        if (w.qsa_stage && r > FLYX_MAX_ROWS) {
          qsa_ms += double(shape.qsa_states) * double(host_pos) * double(shape.qsa_kv_bytes) / rate;
        } else {
          const int tiles = (r + tile_rows - 1) / tile_rows;
          const int per_tile = std::min(host_pos, shape.qsa_keep * shape.qsa_group);
          qsa_ms += double(shape.qsa_states) * double(tiles) * double(per_tile) * double(shape.qsa_kv_bytes) /
                    fetch_rate;
        }
      }
    }
    total += qsa_ms / 3.0;
  }
  return total;
}

int cheapest_width(const JointShape& shape, const std::vector<PassWidth>& candidates, int ctx,
                   std::vector<double>* costs, const LinkModel& link, const PassCompute* compute) {
  std::vector<double> c;
  for (const PassWidth& w : candidates) c.push_back(pass_width_cost(shape, w, ctx, link, compute));
  if (costs) *costs = c;
  if (c.empty()) return -1;
  const double least = *std::min_element(c.begin(), c.end());
  for (size_t i = 0; i < c.size(); ++i)
    if (c[i] <= least * (1.0 + kJointTie)) return int(i);
  return -1;
}

}  // namespace flyx::plan
