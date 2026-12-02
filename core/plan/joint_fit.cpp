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

double qsa_prior_row_bytes(const JointShape& shape, int device_positions, int ctx) {
  if (shape.qsa_layers <= 0 || shape.qsa_group <= 0 || device_positions >= ctx) return 0;
  const double groups = std::max(1.0, double(ctx) / shape.qsa_group);
  const double cached = std::max(0.0, double(device_positions) / shape.qsa_group - (shape.qsa_keep + 1));
  return shape.qsa_layers * shape.qsa_keep * std::max(0.0, 1.0 - cached / groups) * shape.qsa_group_bytes;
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

std::optional<double> prior_cold_reclaim_fraction(const flyx_model_desc& desc,
                                                  const std::vector<flyx_node>& round_program, int resident_experts,
                                                  int cand_experts) {
  if (!desc.blocks || desc.n_blocks <= 0) return std::nullopt;
  if (cand_experts <= resident_experts || resident_experts < 0) return 0.0;
  std::vector<int> visits(size_t(desc.n_blocks), 0);
  for (const flyx_node& n : round_program) {
    if (n.kind == FLYX_NODE_RUN && n.block >= 0 && n.block < desc.n_blocks &&
        desc.blocks[n.block].kind == FLYX_BLOCK_MOE)
      ++visits[size_t(n.block)];
  }
  struct Bank {
    int primary_w = -1;
    int down_w = -1;
    int n_experts = 0;
    double stride = 1.0;
    std::vector<double> routes;
  };
  std::vector<Bank> banks;
  auto find_or_add_bank = [&](int primary_w, int down_w, int fallback_key) -> Bank& {
    const int k0 = (primary_w >= 0 || down_w >= 0) ? primary_w : fallback_key;
    const int k1 = (primary_w >= 0 || down_w >= 0) ? down_w : -1;
    for (Bank& bank : banks)
      if (bank.primary_w == k0 && bank.down_w == k1) return bank;
    banks.push_back(Bank{k0, k1, 0, 1.0, {}});
    return banks.back();
  };
  auto weight_bytes = [&](int w) -> double {
    if (w < 0 || w >= desc.n_weights || !desc.weights) return 0.0;
    double b = 0.0;
    if (desc.weights[w].t) b += double(desc.weights[w].t->nbytes);
    if (desc.weights[w].scale) b += double(desc.weights[w].scale->nbytes);
    return b;
  };
  bool has_any_prior = false;
  for (int b = 0; b < desc.n_blocks; ++b) {
    if (visits[size_t(b)] <= 0) continue;
    const flyx_moe_block& f = desc.blocks[b].moe;
    if (f.n_experts <= 0) continue;
    const int primary_w = f.separate_gate_up ? f.gate : f.gate_up;
    const int up_w = f.separate_gate_up ? f.up : -1;
    Bank& bank = find_or_add_bank(primary_w, f.down, -1 - b);
    if (bank.n_experts == 0) {
      bank.n_experts = f.n_experts;
      bank.routes.assign(size_t(f.n_experts), 0.0);
      const double total_bytes = weight_bytes(primary_w) + weight_bytes(up_w) + weight_bytes(f.down);
      bank.stride = total_bytes > 0.0 ? total_bytes / double(f.n_experts) : 1.0;
    } else if (f.n_experts > bank.n_experts) {
      bank.n_experts = f.n_experts;
      bank.routes.resize(size_t(f.n_experts), 0.0);
    }
    double prior_sum = 0.0;
    if (f.expert_prior) {
      for (int e = 0; e < f.n_experts; ++e) prior_sum += double(f.expert_prior[e]);
    }
    const bool block_has_prior = prior_sum > 0.0;
    has_any_prior = has_any_prior || block_has_prior;
    const double routes = double(visits[size_t(b)]) * double(std::max(1, f.top_k));
    for (int e = 0; e < f.n_experts; ++e) {
      const double p = block_has_prior ? double(f.expert_prior[e]) / prior_sum : 1.0 / double(f.n_experts);
      bank.routes[size_t(e)] += routes * p;
    }
  }
  if (!has_any_prior || banks.empty()) return std::nullopt;
  struct Slot {
    double density;  // routed demand per expert byte (global placement priority, matching rank_experts)
    double bytes;    // physical per-expert byte stride
    double traffic;  // expected routed bytes per decode token
  };
  std::vector<Slot> slots;
  double res_budget = 0.0, cand_budget = 0.0;
  for (const Bank& bank : banks) {
    res_budget += double(std::min(resident_experts, bank.n_experts)) * bank.stride;
    cand_budget += double(std::min(cand_experts, bank.n_experts)) * bank.stride;
    for (int e = 0; e < bank.n_experts; ++e) {
      const double r = bank.routes[size_t(e)];
      slots.push_back({r / bank.stride, bank.stride, r * bank.stride});
    }
  }
  if (cand_budget <= res_budget) return 0.0;
  std::stable_sort(slots.begin(), slots.end(), [](const Slot& a, const Slot& b) { return a.density > b.density; });
  double rem_res = res_budget, rem_cand = cand_budget;
  double cold_before = 0.0, cold_after = 0.0;
  for (const Slot& s : slots) {
    const double tol = 1e-9 * s.bytes;
    bool in_res = false, in_cand = false;
    if (s.bytes <= rem_res + tol) {
      rem_res = std::max(0.0, rem_res - s.bytes);
      in_res = true;
    }
    if (s.bytes <= rem_cand + tol) {
      rem_cand = std::max(0.0, rem_cand - s.bytes);
      in_cand = true;
    }
    if (!in_res) cold_before += s.traffic;
    if (!in_cand) cold_after += s.traffic;
  }
  if (cold_before <= 0.0) return std::nullopt;
  return std::clamp((cold_before - cold_after) / cold_before, 0.0, 1.0);
}

}  // namespace flyx::plan
