// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/joint_fit.h"

#include <algorithm>
#include <cmath>

namespace flyx::plan {

void joint_lengths(int ctx, int lengths[3]) {
  const int c = std::max(1, ctx);
  lengths[0] = std::min(c, 4096);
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
  const uint64_t copy_state = shape.copy_bytes * uint64_t(ctx);  // one state's copy at the context
  const int states = shape.copy_bytes ? shape.states : 0;
  const uint64_t kv = std::max<uint64_t>(1, shape.kv_bytes);
  const uint64_t least = uint64_t(std::max(0, std::min(req.min_positions, ctx))) * kv;
  // account(): every copy on the GPU and the most exact positions beside them; where not even the least positions fit
  // beside every copy, the fewest copies in host memory that leave them room.
  int hosted = 0;
  while (hosted < states && uint64_t(states - hosted) * copy_state + least > c.room_left) ++hosted;
  if (uint64_t(states - hosted) * copy_state + least > c.room_left) return c;
  const uint64_t beside = c.room_left - uint64_t(states - hosted) * copy_state;
  c.device_positions = int(std::min<uint64_t>(uint64_t(ctx), beside / kv / 1024 * 1024));
  c.device_positions = std::max(c.device_positions, std::min(req.min_positions, ctx));
  c.copies_gpu = states - hosted;
  c.copies_host = hosted;
  c.fits = true;
  // AUTO's switch: the device's part, at least the floor (#104's host bound; the open's switch can only be earlier).
  const int strata_from = states ? std::min(ctx, std::max(c.device_positions, req.exact_floor)) : ctx;
  c.mean_bytes = joint_bytes(shape, req, experts, c.device_positions, hosted, strata_from, c.bytes);
  return c;
}

double joint_bytes(const JointShape& shape, const JointRequest& req, int experts, int device_positions, int hosted,
                   int strata_from, double bytes[3]) {
  const int ctx = std::max(1, req.ctx);
  const double touch = shape.experts > 0 ? 1.0 - std::pow(1.0 - double(shape.topk) / shape.experts,
                                                          double(std::max(1, req.rows)))
                                         : 0.0;
  const double cold = double(shape.moe_visits) * double(std::max(0, shape.experts - experts)) * touch *
                      shape.expert_bytes;
  int lengths[3];
  joint_lengths(ctx, lengths);
  double sum = 0;
  for (int i = 0; i < 3; ++i) {
    const int l = lengths[i];
    const double scan = l >= strata_from ? double(hosted) * double(shape.copy_bytes) * double(l) : 0.0;
    const int exact_end = std::min(l, strata_from);
    const double exact = exact_end > device_positions ? double(exact_end - device_positions) * double(shape.kv_bytes)
                                                      : 0.0;
    bytes[i] = cold + scan + exact;
    sum += bytes[i];
  }
  return sum / 3;
}

std::optional<JointCandidate> joint_fit(const JointShape& shape, const JointRequest& req, int low, int high,
                                        const std::function<std::optional<JointWeights>(int)>& weights_at,
                                        std::vector<JointCandidate>* all) {
  std::vector<JointCandidate> fit;  // the candidates that fit, the most experts first
  for (int n = high; n >= std::max(0, low); --n) {
    const auto w = weights_at(n);
    if (!w) continue;
    const JointCandidate c = joint_candidate(shape, req, n, *w);
    if (all) all->push_back(c);
    if (c.fits) fit.push_back(c);
  }
  if (fit.empty()) return std::nullopt;
  double least = fit.front().mean_bytes;
  for (const JointCandidate& c : fit) least = std::min(least, c.mean_bytes);
  if (least > fit.front().mean_bytes * (1.0 - kJointGain)) return fit.front();
  for (const JointCandidate& c : fit)  // the most experts within the tie of the least
    if (c.mean_bytes <= least * (1.0 + kJointTie)) return c;
  return fit.front();
}

}  // namespace flyx::plan
