// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ConfidenceStopper (core/speculation/confidence.h): the costs a stopper prices its checkpoints by follow the engine's
// learned round costs (update_costs) without losing what it learned (acceptance by position, the head's calibration,
// the throughput lambda); costs are sanitized as configure() sanitizes them; a round's real time is what moves lambda.
// No model.
#include <cmath>
#include <cstring>
#include <string>
#include <vector>

#include "core/speculation/confidence.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

// A stopper over checkpoints 1, 3, 7 that has read a few rounds with confidences.
ConfidenceStopper trained() {
  ConfidenceStopper s;
  s.configure({1, 3, 7}, {2.0, 2.5, 3.5}, 1.8);
  const float prob[7] = {0.9f, 0.8f, 0.7f, 0.4f, 0.3f, 0.2f, 0.1f};
  const float margin[7] = {5.f, 4.f, 3.f, 1.f, 0.5f, 0.2f, 0.1f};
  for (int k = 0; k < 12; ++k) s.observe(7, k % 4, prob, margin, 3.0 + 0.1 * k);
  return s;
}

bool same_learning(const flyx_stop_policy& a, const flyx_stop_policy& b) {
  return std::memcmp(a.p_pos, b.p_pos, sizeof a.p_pos) == 0 && a.w_bias == b.w_bias && a.w_margin == b.w_margin &&
         a.w_logit_p == b.w_logit_p && a.lambda == b.lambda && a.n_buckets == b.n_buckets &&
         std::memcmp(a.widths, b.widths, sizeof a.widths) == 0 && a.enabled == b.enabled;
}

void update_keeps_learning() {
  ConfidenceStopper s = trained();
  const flyx_stop_policy before = s.policy();
  s.update_costs({4.0, 5.0, 9.0}, 3.5);
  const flyx_stop_policy& after = s.policy();
  check(same_learning(before, after), "update_costs: acceptance by position, head weights and lambda kept");
  check(after.costs[0] == 4.f && after.costs[1] == 5.f && after.costs[2] == 9.f,
        "update_costs: the checkpoints priced at the live costs (" + std::to_string(after.costs[0]) + ", " +
            std::to_string(after.costs[1]) + ", " + std::to_string(after.costs[2]) + ")");
  check(s.bucket_cost(3) == 5.0, "bucket_cost reads the live cost");
}

void update_sanitizes() {
  ConfidenceStopper s = trained();
  s.update_costs({4.0, 0.0, std::nan("")}, 3.0);
  const flyx_stop_policy& p = s.policy();
  check(p.costs[0] == 4.f && p.costs[1] > p.costs[0] && p.costs[2] > p.costs[1] && std::isfinite(p.costs[2]),
        "update_costs: none at or below 0 or not finite, each above the one before (" + std::to_string(p.costs[1]) +
            ", " + std::to_string(p.costs[2]) + ")");
  ConfidenceStopper d = trained();
  d.update_costs({4.0, 3.0, 5.0}, 3.0);
  check(d.policy().costs[1] > d.policy().costs[0], "update_costs: a cost below the narrower one's is lifted above it");
}

void update_refuses_other_lengths() {
  ConfidenceStopper s = trained();
  const flyx_stop_policy before = s.policy();
  s.update_costs({4.0, 5.0}, 3.0);
  s.update_costs({4.0, 5.0, 6.0, 7.0}, 3.0);
  check(std::memcmp(&before, &s.policy(), sizeof before) == 0, "update_costs: another length changes nothing");
  ConfidenceStopper one;
  one.configure({3}, {2.0}, 1.0);
  one.update_costs({5.0}, 1.0);
  check(!one.ready() && one.policy().costs[0] == 0.f, "update_costs: a stopper not configured changes nothing");
}

void observe_takes_the_real_time() {
  ConfidenceStopper measured = trained(), priced = trained();
  const float lambda = measured.policy().lambda;
  measured.observe(3, 2, nullptr, nullptr, 12.0);
  priced.observe(3, 2, nullptr, nullptr, 0.0);
  const float want = 0.9f * lambda + 0.1f * float(3.0 / 12.0);
  check(std::fabs(measured.policy().lambda - want) < 1e-6f,
        "observe: lambda moves toward tokens over the round's real time (" +
            std::to_string(measured.policy().lambda) + " against " + std::to_string(want) + ")");
  const float want_bucket = 0.9f * lambda + 0.1f * float(3.0 / 2.5);
  check(std::fabs(priced.policy().lambda - want_bucket) < 1e-6f,
        "observe: without a time, its bucket's cost (" + std::to_string(priced.policy().lambda) + ")");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  update_keeps_learning();
  update_sanitizes();
  update_refuses_other_lengths();
  observe_takes_the_real_time();
  return flyx::test::finish("confidence_test");
}
