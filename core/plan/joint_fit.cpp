// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/joint_fit.h"

#include <algorithm>
#include <cmath>

#include "core/plan/request_plan.h"

namespace flyx::plan {

void joint_lengths(int ctx, int lengths[3]) {
  const int c = std::max(1, ctx);
  lengths[0] = std::min(c, kJointMinContext);
  lengths[1] = std::max(lengths[0], c / 2);
  lengths[2] = c;
}

JointCandidate joint_candidate(const JointShape& shape, const JointRequest& req, int experts, const JointWeights& w) {
  JointCandidate c;
  c.experts = experts;
  const uint64_t held = w.weights + w.runtime;
  if (held > req.room) return c;
  c.room_left = req.room - held;
  const int ctx = std::max(1, req.ctx);
  const int cap = req.max_positions < 0 ? ctx : std::min(ctx, req.max_positions);
  const int floor = std::clamp(req.min_positions, 0, cap);
  const uint64_t copy_state = shape.copy_bytes * uint64_t(ctx);  // one state's copy at the context
  const int states = shape.copy_bytes ? shape.states : 0;
  const uint64_t kv = std::max<uint64_t>(1, shape.kv_bytes);
  const uint64_t least = uint64_t(floor) * kv;
  // account(): every copy on the GPU and the most exact positions beside them; where not even the least positions fit
  // beside every copy, the fewest copies in host memory that leave them room.
  int hosted = req.max_device_copies < 0 ? 0 : std::max(0, states - req.max_device_copies);
  if (req.max_device_copies < 0)
    while (hosted < states && uint64_t(states - hosted) * copy_state + least > c.room_left) ++hosted;
  if (uint64_t(states - hosted) * copy_state + least > c.room_left) return c;
  const uint64_t beside = c.room_left - uint64_t(states - hosted) * copy_state;
  const uint64_t positions = beside / kv;
  c.device_positions = positions >= uint64_t(cap) ? cap : std::max(floor, int(positions / 1024 * 1024));
  c.copies_gpu = states - hosted;
  c.copies_host = hosted;
  c.fits = true;
  // AUTO's switch: the device's part, at least the floor (#104's host bound; the open's switch can only be earlier).
  const int strata_from = states ? std::min(ctx, std::max(c.device_positions, req.exact_floor)) : ctx;
  c.mean_bytes = joint_bytes(shape, req, experts, c.device_positions, hosted, strata_from, c.bytes);
  return c;
}

double qsa_prior_row_bytes(const JointShape& shape, int device_positions, int ctx) {
  if (shape.qsa_layers <= 0 || !shape.hosts_qsa(device_positions, ctx)) return 0;
  const int groups = std::max(1, ctx / shape.qsa_group);
  // Even the minimum cache, including forced hosting with full ordinary K/V, keeps one row's selection.
  const int budgeted = device_positions >= ctx ? 0 : device_positions / shape.qsa_group - (shape.qsa_keep + 1);
  const int cached = std::max(shape.qsa_keep, budgeted);
  return shape.qsa_layers * shape.qsa_keep * std::max(0.0, 1.0 - double(cached) / groups) * shape.qsa_group_bytes;
}

double joint_bytes(const JointShape& shape, const JointRequest& req, int experts, int device_positions, int hosted,
                   int strata_from, double bytes[3]) {
  int lengths[3];
  joint_lengths(std::max(1, req.ctx), lengths);
  const double qsa = qsa_prior_row_bytes(shape, device_positions, std::max(1, req.ctx));
  const PlanPoint p{experts, device_positions, hosted, strata_from, 0, qsa, qsa};
  double sum = 0;
  for (int i = 0; i < 3; ++i) sum += bytes[i] = round_link_bytes(shape, req.rows, p, lengths[i]);
  return sum / 3;
}

std::optional<JointCandidate> joint_fit(int low, int high,
                                       const std::function<std::optional<JointCandidate>(int)>& candidate_at,
                                       std::vector<JointCandidate>* all) {
  std::vector<JointCandidate> fit;  // the candidates that fit, the most experts first
  for (int n = high; n >= std::max(0, low); --n) {
    const auto c = candidate_at(n);
    if (!c) continue;
    if (all) all->push_back(*c);
    if (c->fits) fit.push_back(*c);
  }
  if (fit.empty()) return std::nullopt;
  double least = fit.front().mean_bytes;
  for (const JointCandidate& c : fit) least = std::min(least, c.mean_bytes);
  if (least > fit.front().mean_bytes * (1.0 - kJointGain)) return fit.front();
  for (const JointCandidate& c : fit)  // the most experts within the tie of the least
    if (c.mean_bytes <= least * (1.0 + kJointTie)) return c;
  return fit.front();
}

std::optional<JointCandidate> joint_fit(const JointShape& shape, const JointRequest& req, int low, int high,
                                        const std::function<std::optional<JointWeights>(int)>& weights_at,
                                        std::vector<JointCandidate>* all) {
  return joint_fit(low, high, [&](int n) -> std::optional<JointCandidate> {
    const auto w = weights_at(n);
    if (!w) return std::nullopt;
    return joint_candidate(shape, req, n, *w);
  }, all);
}

}  // namespace flyx::plan
