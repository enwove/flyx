// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The load's joint fit of expert residency and the session's K/V (core/plan/joint_fit.h), on Inkling-2-Mini NVFP4's
// shape: 128 experts a layer, eight a token, 48 MoE visits a round, an expert's 4.9 MB a visit, a 2-bit copy of
// 576 B a position in each of 8 full-attention states, 16,896 B of exact K/V a position; the weights grow by 118 MB an
// expert a layer from 15.19 GB at 105 experts, 0.18 GB of runtime, 15.82 GB of room (an RTX 5070 Ti's budget).
#include <cmath>
#include <optional>
#include <string>
#include <vector>

#include "core/plan/joint_fit.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

constexpr uint64_t kMB = 1000000ull;

plan::JointShape nvfp4() {
  plan::JointShape s;
  s.moe_visits = 48;
  s.topk = 8;
  s.experts = 128;
  s.expert_bytes = 4.9e6;
  s.copy_bytes = 576;
  s.states = 8;
  s.kv_bytes = 16896;
  return s;
}

// Weights at n experts a layer: 15.19 GB at 105, 118 MB an expert; the runtime 0.18 GB; the device's room 15.82 GB.
constexpr uint64_t kRoom = 15820 * kMB, kRuntime = 180 * kMB;
std::optional<plan::JointWeights> weights_at(int n) {
  if (n < 0 || n > 128) return std::nullopt;
  const int64_t w = 15190 * int64_t(kMB) + (int64_t(n) - 105) * 118 * int64_t(kMB);
  return plan::JointWeights{uint64_t(w), kRuntime};
}

plan::JointRequest request(int ctx, int rows) {
  plan::JointRequest r;
  r.ctx = ctx;
  r.rows = rows;
  r.room = kRoom;
  return r;
}

// The most experts whose weights fit beside the runtime (the elastic fit's split).
int most_fit() {
  int n = 128;
  while (n > 0 && weights_at(n)->weights + kRuntime > kRoom) --n;
  return n;
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  const plan::JointShape shape = nvfp4();
  const int fit = most_fit();  // the elastic fit's split: 108 here

  // Short contexts: every copy fits beside the most experts (4K), or hosting a few saves less than a tenth (32K): the
  // joint fit keeps the most experts (no regression).
  for (int ctx : {4096, 32768}) {
    for (int rows : {1, 4}) {
      std::vector<plan::JointCandidate> all;
      const auto best = plan::joint_fit(shape, request(ctx, rows), 0, 128, weights_at, &all);
      check(best && best->experts == fit && (ctx > 4096 || best->copies_host == 0),
            "at " + std::to_string(ctx) + " tokens (" + std::to_string(rows) + " rows) the joint fit keeps the " +
                "elastic fit's " + std::to_string(fit) + " experts: " + (best ? std::to_string(best->experts) : "none"));
    }
  }

  // By its own count the joint fit's rounds never move more bytes than the elastic fit's split, at any context.
  for (int ctx : {4096, 32768, 262144, 524288, 1048576})
    for (int rows : {1, 4}) {
      const auto best = plan::joint_fit(shape, request(ctx, rows), 0, 128, weights_at);
      const plan::JointCandidate at_fit = plan::joint_candidate(shape, request(ctx, rows), fit, *weights_at(fit));
      check(best && best->experts <= fit && best->mean_bytes <= at_fit.mean_bytes,
            "at " + std::to_string(ctx) + " (" + std::to_string(rows) + " rows): " +
                (best ? std::to_string(best->experts) : std::string("none")) + " experts, no more bytes than " +
                std::to_string(fit) + "'s");
    }

  // Long contexts: at the elastic fit's split every copy is hosted and every round past the switch scans them; the
  // joint fit keeps fewer experts, the copies on the GPU, and its rounds move fewer bytes at every length past 4K.
  for (int ctx : {524288, 1048576}) {
    for (int rows : {1}) {
      std::vector<plan::JointCandidate> all;
      const auto best = plan::joint_fit(shape, request(ctx, rows), 0, 128, weights_at, &all);
      const plan::JointCandidate at_fit = plan::joint_candidate(shape, request(ctx, rows), fit, *weights_at(fit));
      check(at_fit.fits && at_fit.copies_host == 8, "at the elastic fit's split every copy is hosted at " +
                                                        std::to_string(ctx) + " (" +
                                                        std::to_string(at_fit.copies_host) + ")");
      check(best && best->experts < fit && best->copies_host < at_fit.copies_host &&
                best->mean_bytes < at_fit.mean_bytes && best->bytes[2] < at_fit.bytes[2],
            "at " + std::to_string(ctx) + " tokens (" + std::to_string(rows) + " rows) the joint fit trades experts " +
                "for copies: " + (best ? std::to_string(best->experts) + " experts, " +
                                             std::to_string(best->copies_host) + " hosted, " +
                                             std::to_string(best->mean_bytes / 1e6) + " MB a round against " +
                                             std::to_string(at_fit.mean_bytes / 1e6)
                                       : "none"));
      // Priced at four independent rows a round, the cold experts weigh 3.6 times as much and the trade saves less than a
      // tenth: why the engine prices a drafter's rounds at one row (consecutive tokens route much alike, RFC 1.5).
      const auto four = plan::joint_fit(shape, request(ctx, 4), 0, 128, weights_at);
      check(four && four->experts == fit, "four independent rows a round keep every expert at " + std::to_string(ctx));
    }
  }

  // The cost: cold bytes grow by one expert's touched share for each expert a layer left in host memory; a hosted copy
  // past the switch adds 576 B a position a round; the candidate's placement is account()'s (copies first).
  {
    const auto req = request(1048576, 1);
    const plan::JointCandidate a = plan::joint_candidate(shape, req, 80, *weights_at(80));
    const plan::JointCandidate b = plan::joint_candidate(shape, req, 79, *weights_at(79));
    const double touch = 8.0 / 128;
    const double one = 48 * touch * 4.9e6;
    check(a.fits && b.fits && b.copies_host <= a.copies_host, "one expert less never hosts more copies");
    if (a.copies_host == b.copies_host)
      check(std::abs((b.bytes[0] - a.bytes[0]) - one) < 1, "an expert a layer in host memory costs its touched share");
    int lengths[3];
    plan::joint_lengths(req.ctx, lengths);
    check(lengths[0] == 4096 && lengths[1] == 524288 && lengths[2] == 1048576, "the lengths: 4K, half, the context");
    const plan::JointCandidate none = plan::joint_candidate(shape, req, 129, plan::JointWeights{kRoom, kRuntime});
    check(!none.fits, "weights past the room do not fit");
  }

  // Exact K/V (no copy): the fit weighs exact positions read from host memory every round instead.
  {
    plan::JointShape exact = shape;
    exact.copy_bytes = 0;
    const auto best = plan::joint_fit(exact, request(65536, 1), 0, 128, weights_at);
    check(best && best->copies_gpu == 0 && best->copies_host == 0 && best->experts <= fit,
          "exact K/V: no copies, the exact positions weighed against the experts");
  }

  // Fewer experts only for a tenth fewer bytes: at 32K one expert less keeps every copy on the GPU and saves a few
  // percent, which the fit leaves to the split with the most experts.
  {
    const auto req = request(32768, 1);
    const plan::JointCandidate most = plan::joint_candidate(shape, req, fit, *weights_at(fit));
    const plan::JointCandidate less = plan::joint_candidate(shape, req, fit - 1, *weights_at(fit - 1));
    check(less.mean_bytes < most.mean_bytes && less.mean_bytes > most.mean_bytes * (1 - plan::kJointGain),
          "at 32K one expert less saves less than a tenth (" + std::to_string(less.mean_bytes / most.mean_bytes) + ")");
    const auto best = plan::joint_fit(shape, req, 0, 128, weights_at);
    check(best && best->experts == fit, "so the joint fit keeps the most experts at 32K");
  }

  // Ties keep experts, and equal inputs give the same split.
  {
    plan::JointShape no_cold = shape;
    no_cold.topk = 0;  // a round touching no cold expert: every split moves the same bytes at a short context
    const auto best = plan::joint_fit(no_cold, request(4096, 1), 0, 128, weights_at);
    check(best && best->experts == fit, "equal bytes keep the most experts");
    const auto x = plan::joint_fit(shape, request(1048576, 4), 0, 128, weights_at);
    const auto y = plan::joint_fit(shape, request(1048576, 4), 0, 128, weights_at);
    check(x && y && x->experts == y->experts, "the same inputs give the same split");
  }

  // Prior-weighted cold-tail reclaim fraction: falls back to nullopt without priors, equals uniform ratio on flat
  // priors, weights the promoted slice higher on skewed priors, deduplicates looped block visits, and hits 1.0 at full.
  {
    flyx_block blk{};
    blk.kind = FLYX_BLOCK_MOE;
    blk.moe.n_experts = 8;
    blk.moe.top_k = 2;
    blk.moe.gate_up = -1;
    blk.moe.down = -1;
    blk.moe.gate = -1;
    blk.moe.up = -1;
    flyx_model_desc desc{};
    desc.n_blocks = 1;
    desc.blocks = &blk;
    const std::vector<flyx_node> prog = {{0, 0}};

    check(!plan::prior_cold_reclaim_fraction(desc, prog, 4, 6).has_value(),
          "prior_cold_reclaim_fraction returns nullopt when expert_prior is null");

    const uint16_t flat[8] = {10, 10, 10, 10, 10, 10, 10, 10};
    blk.moe.expert_prior = flat;
    const auto f_flat = plan::prior_cold_reclaim_fraction(desc, prog, 4, 6);
    check(f_flat && std::abs(*f_flat - 0.5) < 1e-9, "flat expert_prior matches uniform cold-tail ratio 2/4 = 0.5");

    // Cold tail after top 4 (scores 100, 90, 80, 70) is {40, 30, 10, 0}; promoting 2 removes (40+30)/(40+30+10+0)=7/8.
    const uint16_t skewed[8] = {0, 100, 10, 90, 30, 80, 40, 70};
    blk.moe.expert_prior = skewed;
    const auto f_skew = plan::prior_cold_reclaim_fraction(desc, prog, 4, 6);
    check(f_skew && std::abs(*f_skew - 0.875) < 1e-9,
          "skewed expert_prior weights promoted cold-tail slice accurately (7/8 = 0.875)");

    // Looped visits to the same physical MoE block preserve 1 slot per physical expert and exact ratio.
    const std::vector<flyx_node> looped = {{0, 0}, {0, 1}, {0, 2}};
    const auto f_loop = plan::prior_cold_reclaim_fraction(desc, looped, 4, 6);
    check(f_loop && std::abs(*f_loop - 0.875) < 1e-9,
          "looped visits to one physical MoE block keep exact 0.875 reclaim fraction");

    // Full promotion hits 1.0 even when remaining cold tail includes zeros.
    const auto f_full = plan::prior_cold_reclaim_fraction(desc, prog, 4, 8);
    check(f_full && std::abs(*f_full - 1.0) < 1e-9, "promoting to all experts reclaims 100% of cold tail");
  }

  return flyx::test::finish("joint_fit_test");
}
