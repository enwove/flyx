// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// ConfidenceStopper (core/speculation/confidence.h): the costs a stopper prices its checkpoints by follow the engine's
// learned round costs (update_costs) without losing what it learned (acceptance by position, the head's calibration,
// the throughput lambda); costs are sanitized as configure() sanitizes them; a round's real time is what moves lambda,
// which starts at the most expected tokens a millisecond of plain decoding and the checkpoints.
// What no round tries is not kept as first guessed: an unread checkpoint's price follows the clock's readings of the
// others, an untested position's acceptance fades toward the reply's.
// A block drafter's checkpoint 0 (FLYX_STOP_BLOCK: a stop that verifies none of the block it drafted) is priced with
// that block, its rounds move lambda alone, and the device's decision (ops::stop_decide_block_ref) verifies none where
// the drafts' confidence is low.  No model.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iterator>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "core/speculation/confidence.h"
#include "ops/speculation/ref.h"
#include "tests/common/check.h"

using namespace flyx;
using flyx::test::check;

namespace {

// A stopper over checkpoints 1, 3, 7 that has read a few rounds with confidences.
ConfidenceStopper trained() {
  ConfidenceStopper s;
  s.configure({1, 3, 7}, {2.0, 2.5, 3.5}, 1.8);
  const float prob[7] = {0.9f, 0.8f, 0.7f, 0.4f, 0.3f, 0.2f, 0.1f};
  for (int k = 0; k < 12; ++k) s.observe(7, k % 4, prob, 3.0 + 0.1 * k);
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

// Qwen4-35B at 32K with DFlash2: plain decoding 7.24 ms, 1, 2, 3 drafts 9.15, 10.53, 11.46 ms; the block about 0.95 ms.
const std::vector<int> kBlockWidths = {0, 1, 2, 3, 5, 7, 15};
const std::vector<double> kBlockCosts = {7.24, 9.15, 10.53, 11.46, 13.1, 14.9, 21.0};
constexpr double kPlain = 7.24;

void observe_takes_the_real_time() {
  ConfidenceStopper measured = trained(), priced = trained();
  const float before = measured.policy().lambda;
  measured.observe(3, 2, nullptr, 12.0);
  priced.observe(3, 2, nullptr, 0.0);
  // Real time (12 ms, 3/12 = 0.25 tok/ms < before) pulls lambda down; bucket price (2.5 ms, 3/2.5 = 1.2 tok/ms >
  // before) pulls lambda up.
  check(measured.policy().lambda < before && priced.policy().lambda > before,
        "observe: lambda moves toward tokens over the round's real time (" +
            std::to_string(measured.policy().lambda) + " vs bucket " + std::to_string(priced.policy().lambda) +
            " from " + std::to_string(before) + ")");
  // Renewal-reward E[N]/E[T] avoids Jensen bias when long rounds have higher token/ms than short rounds:
  // half rounds (1 tok, 8 ms -> 0.125 tok/ms) and half rounds (8 tok, 16 ms -> 0.500 tok/ms) have
  // arithmetic mean rate 0.3125 but true throughput (1 + 8) / (8 + 16) = 0.375 tok/ms.
  ConfidenceStopper rr;
  rr.configure(kBlockWidths, kBlockCosts, kPlain);
  for (int i = 0; i < 80; ++i) {
    rr.observe(0, 0, nullptr, 8.0);
    rr.observe(7, 7, nullptr, 16.0);
  }
  check(std::fabs(rr.policy().lambda - 0.375f) < 0.01f,
        "renewal-reward lambda converges to E[N]/E[T] = 0.375, not E[N/T] = 0.3125 (" +
            std::to_string(rr.policy().lambda) + ")");
  // Scale invariance persists after observations (10x faster model -> 10x lambda).
  ConfidenceStopper slow, fast;
  slow.configure({1, 3, 7}, {20.0, 25.0, 35.0}, 18.0);
  fast.configure({1, 3, 7}, {2.0, 2.5, 3.5}, 1.8);
  for (int i = 0; i < 10; ++i) {
    slow.observe(3, i % 4, nullptr, 24.0 + i);
    fast.observe(3, i % 4, nullptr, 2.4 + 0.1 * i);
  }
  check(std::fabs(fast.policy().lambda - 10.f * slow.policy().lambda) < 1e-4f,
        "renewal-reward lambda preserves exact scale invariance across observations");
}

void block_none_priced_with_its_block() {
  ConfidenceStopper s;
  s.configure(kBlockWidths, kBlockCosts, kPlain);
  const flyx_stop_policy& p = s.policy();
  const double want = 9.15 - (11.46 - 9.15) / 2;  // the first checkpoint less a verify row, by the slope to the third
  check(s.ready() && p.widths[0] == 0 && std::fabs(p.costs[0] - want) < 1e-3 && p.costs[0] > kPlain &&
            p.costs[0] < p.costs[1],
        "checkpoint 0: plain decoding's cost plus the block drafted before the stop (" + std::to_string(p.costs[0]) +
            ", want " + std::to_string(want) + ")");
  check(std::fabs(s.bucket_cost(0) - want) < 1e-3, "bucket_cost(0) reads the block's price");
  for (int i = 1; i < 7; ++i)
    check(p.costs[i] == float(kBlockCosts[size_t(i)]), "the positive checkpoints keep their costs");

  ConfidenceStopper two;  // 0, 1, 2: the slope from the first to the second
  two.configure({0, 1, 2}, {7.24, 9.15, 10.53}, kPlain);
  check(std::fabs(two.policy().costs[0] - (9.15 - 1.38)) < 1e-3,
        "three checkpoints: the slope from the first positive to the second (" +
            std::to_string(two.policy().costs[0]) + ")");
  ConfidenceStopper one;  // 0 and one positive: half the way to plain decoding
  one.configure({0, 3}, {7.24, 11.46}, kPlain);
  check(std::fabs(one.policy().costs[0] - (11.46 - 0.5 * (11.46 - 7.24))) < 1e-3,
        "one positive checkpoint: half the way from it to plain decoding (" + std::to_string(one.policy().costs[0]) +
            ")");
  ConfidenceStopper steep;  // a slope that would go below plain decoding: plain decoding's
  steep.configure({0, 2, 3}, {7.24, 9.0, 12.0}, kPlain);
  check(std::fabs(steep.policy().costs[0] - kPlain) < 1e-3, "never below plain decoding's cost");

  // The live costs are priced the same way.
  s.update_costs({8.0, 10.0, 11.5, 12.5, 14.0, 16.0, 22.0}, 8.0);
  const double live = 10.0 - (12.5 - 10.0) / 2;
  check(std::fabs(s.policy().costs[0] - live) < 1e-3 && s.policy().costs[0] > 8.f,
        "update_costs: checkpoint 0 priced with the block at the live costs (" + std::to_string(s.policy().costs[0]) +
            ")");
}

void step_retry_prices_only_one_launch() {
  ConfidenceStopper s;
  s.configure({1, 3, 5}, {8., 32., 48.}, 7.);
  // The first position is now reliable, but position two last failed repeatedly. Its stale
  // acceptance must not veto a paid trial forever. A cheap full block alone earns no such trial.
  for (int i = 0; i < 10; ++i) s.observe(3, 1, nullptr, 32., true);
  int trial_width = 0, other_width = 0;
  s.observe(5, 5, nullptr, 10., true, {.05, 0});
  check(s.launch_policy(trial_width).costs[2] == s.bucket_cost(5), "a full block cannot fund a step retry");
  for (int i = 0; i < 100; ++i) s.observe(1, 1, nullptr, 8., true, {.05, 0});
  const double price = s.bucket_cost(3);
  const auto& trial = s.launch_policy(trial_width);
  const double hi[] = {.999}, lo[] = {.001}, margin[] = {0.};
  double survival = 0;
  check(ops::stop_decide_step_ref(hi, margin, trial, 0, 1, false, &survival) &&
            !ops::stop_decide_step_ref(lo, margin, trial, 0, 1, false, &survival),
        "a paid trial still depends on the prefix");
  check(trial.costs[1] < price && trial.costs[2] == s.bucket_cost(5) && s.bucket_cost(3) == price &&
            s.launch_policy(other_width).costs[1] == price && trial_width == 3 && other_width == 0,
        "only one launch sees the trial and only at the neighbouring checkpoint");
  ConfidenceStopper missed = s;
  missed.observe(3, 3, nullptr, 10., true, {.05, other_width});
  check(missed.launch_policy(other_width).costs[1] == missed.bucket_cost(3),
        "a different round at the same width cannot renew the trial");
  s.observe(3, 3, nullptr, 10., true, {.05, trial_width});
  ConfidenceStopper paid = s;
  check(paid.launch_policy(other_width).costs[1] < paid.bucket_cost(3), "a profitable trial can check again");
  s.begin();
  check(s.launch_policy(other_width).costs[1] == 32., "no retry carries into another reply");
}

void none_verified_moves_lambda_only() {
  ConfidenceStopper s;
  s.configure(kBlockWidths, kBlockCosts, kPlain);
  const float prob[15] = {0.9f, 0.8f, 0.7f, 0.4f, 0.3f, 0.2f, 0.1f};
  for (int k = 0; k < 8; ++k) s.observe(7, k % 4, prob, 15.0);
  const flyx_stop_policy before = s.policy();
  s.observe(0, 0, prob, 8.5);
  const flyx_stop_policy& after = s.policy();
  check(after.lambda < before.lambda && after.lambda > float(1.0 / 8.5),
        "a round of no drafts: lambda moves toward one token over its real time (" + std::to_string(after.lambda) +
            " from " + std::to_string(before.lambda) + ")");
  check(std::memcmp(before.p_pos, after.p_pos, sizeof before.p_pos) == 0 && before.w_bias == after.w_bias &&
            before.w_margin == after.w_margin && before.w_logit_p == after.w_logit_p,
        "a round of no drafts: acceptance by position and the head's calibration unchanged (no draft tested)");
  ConfidenceStopper priced, timed;
  priced.configure(kBlockWidths, kBlockCosts, kPlain);
  timed.configure(kBlockWidths, kBlockCosts, kPlain);
  priced.observe(0, 0, nullptr, 0.0);
  timed.observe(0, 0, nullptr, priced.bucket_cost(0));
  check(std::fabs(priced.policy().lambda - timed.policy().lambda) < 1e-6f,
        "a round of no drafts without a time: checkpoint 0's price (" + std::to_string(priced.policy().lambda) + ")");

  ConfidenceStopper steps = trained();  // no checkpoint 0: a round of no drafts is none of its rounds
  const flyx_stop_policy steps_before = steps.policy();
  steps.observe(0, 0, nullptr, 5.0);
  check(std::memcmp(&steps_before, &steps.policy(), sizeof steps_before) == 0,
        "a stopper without checkpoint 0 ignores a round of no drafts");
}

void block_stops_at_none_when_unsure() {
  ConfidenceStopper s;
  s.configure(kBlockWidths, kBlockCosts, kPlain);
  flyx_stop_policy p = s.policy();
  check(p.w_bias == 0.f && p.w_margin == 0.f && p.w_logit_p == 1.f,
        "Platt calibrator starts at exact identity (sigmoid(logit(p)) == p on round 0)");
  p.lambda = 0.25f;  // tokens a millisecond, fixed so the decisions below do not hang on the prior's value
  double prob[FLYX_MAX_ROWS], margin[FLYX_MAX_ROWS];
  auto all = [&](double pr, double mg) {
    for (int k = 0; k < FLYX_MAX_ROWS; ++k) prob[k] = pr, margin[k] = mg;
  };
  all(0.01, 0.0);
  check(ops::stop_decide_block_ref(prob, margin, p) == 0, "drafts the head doubts: verify none of the block");
  all(0.99, 10.0);
  check(p.widths[ops::stop_decide_block_ref(prob, margin, p)] >= 3, "drafts the head is sure of: verify many");
  // Where one draft just pays against the block's price (break-even 0.25 * (9.15 - 8.00) = 0.288), plain decoding's
  // price (break-even 0.25 * (9.15 - 7.24) = 0.478) would have stopped at none: the sunk draft counted as saved.
  all(0.35, 0.0);
  check(ops::stop_decide_block_ref(prob, margin, p) == 1, "a draft that pays beside the drafted block: verify it");
  flyx_stop_policy raw = p;
  raw.costs[0] = float(kPlain);
  check(ops::stop_decide_block_ref(prob, margin, raw) == 0,
        "priced at plain decoding's cost the same draft would be dropped (the sunk block counted as saved)");
}

void adaptive_bucket_ewma_eliminates_cost_cliff() {
  // Block drafter whose early stops never teach RoundCosts: stale prior shows a +4.89 ms cliff between w=3 (10.52)
  // and w=5 (15.41), whereas real adaptive buckets run at 9.2, 10.4, 11.5, 13.5 ms.
  ConfidenceStopper s;
  const std::vector<int> ws = {0, 1, 2, 3, 5, 7};
  const std::vector<double> cliff = {6.80, 8.55, 9.55, 10.52, 15.41, 16.21};
  s.configure(ws, cliff, 6.80);
  for (int i = 0; i < 8; ++i) {
    s.observe(1, 0, nullptr, 9.2, true);
    s.observe(2, 1, nullptr, 10.4, true);
    s.observe(3, 2, nullptr, 11.5, true);
    s.observe(5, 4, nullptr, 13.5, true);
  }
  // Even when update_costs re-supplies the stale fixed-plan cliff, observed adaptive times dominate.
  s.update_costs(cliff, 6.80);
  const float gap_3_to_5 = float(s.bucket_cost(5) - s.bucket_cost(3));
  check(std::fabs(s.bucket_cost(3) - 11.5) < 0.3 && std::fabs(s.bucket_cost(5) - 13.5) < 0.4 && gap_3_to_5 < 2.6f,
        "adaptive per-bucket EWMA tracks real timings and removes stale cliff (w3=" +
            std::to_string(s.bucket_cost(3)) + ", w5=" + std::to_string(s.bucket_cost(5)) + ")");
  // Mid-decode rebalance drops stale bucket timings so the new layout starts cleanly from updated priors.
  s.clear_cost_observations();
  s.update_costs({7.0, 9.0, 10.0, 11.0, 13.0, 15.0}, 7.0);
  check(std::fabs(s.bucket_cost(3) - 11.0) < 1e-3 && std::fabs(s.bucket_cost(5) - 13.0) < 1e-3,
        "clear_cost_observations resets per-bucket EWMA cleanly after rebalance");

  // Outlier resilience: two cold-expert spikes on w=3 must not drag well-observed w=5 upward (weighted PAVA)
  // and must decay back toward prior when w=3 goes unobserved on subsequent rounds (idle decay).
  ConfidenceStopper sp;
  const std::vector<double> smooth = {6.8, 8.1, 9.1, 9.9, 11.2, 12.5};
  sp.configure(ws, smooth, 6.8);
  for (int i = 0; i < 20; ++i) {
    sp.observe(1, 0, nullptr, 8.1, true);
    sp.observe(2, 1, nullptr, 9.1, true);
    sp.observe(5, 4, nullptr, 11.2, true);
    sp.observe(7, 6, nullptr, 12.5, true);
  }
  sp.observe(3, 2, nullptr, 18.0, true);
  sp.observe(3, 2, nullptr, 18.0, true);
  const double c3_after_spike = sp.bucket_cost(3);
  const double c5_after_spike = sp.bucket_cost(5);
  check(c5_after_spike < 11.8 && c3_after_spike <= c5_after_spike,
        "weighted PAVA prevents noisy w=3 spike from dragging well-observed w=5 upward (w3=" +
            std::to_string(c3_after_spike) + ", w5=" + std::to_string(c5_after_spike) + ")");
  for (int i = 0; i < 60; ++i) sp.observe(2, 1, nullptr, 9.1, true);
  check(sp.bucket_cost(3) < c3_after_spike - 0.3 && sp.bucket_cost(3) < sp.bucket_cost(5),
        "idle decay recovers spiked w=3 toward prior instead of permanently starving it (" +
            std::to_string(c3_after_spike) + " -> " + std::to_string(sp.bucket_cost(3)) + ")");
}

void unread_checkpoint_follows_the_clock() {
  // A load that priced every round half as dear again as it is (experts expected in host memory that the GPU holds):
  // Inkling-2 Mini NVFP4 + DSpark, 5 drafts priced 26.6 ms and taking 17, 7 priced 32.3 and never read.
  ConfidenceStopper s;
  s.configure({1, 3, 5, 7}, {13.4, 20.4, 26.6, 32.3}, 8.8);
  for (int i = 0; i < 60; ++i) s.observe(5, 5, nullptr, 17.0, true);
  const double want = 32.3 * 17.0 / 26.6;
  check(std::fabs(s.bucket_cost(5) - 17.0) < 0.1 && std::fabs(s.bucket_cost(7) - want) < 0.3,
        "a checkpoint no round stopped at: its price times what the others' rounds took over theirs (" +
            std::to_string(s.bucket_cost(7)) + ", want " + std::to_string(want) + ")");
  flyx_stop_policy p = s.policy();
  double prob[FLYX_MAX_ROWS], margin[FLYX_MAX_ROWS] = {};
  std::fill(prob, prob + FLYX_MAX_ROWS, 0.999);
  check(p.widths[ops::stop_decide_block_ref(prob, margin, p)] == 7, "drafts the head is sure of run to the last one");
}

void untested_positions_are_tried_again() {
  // Drafts 6 and 7 refused while the text was hard, then rounds of 5 that accept them all: what the hard text showed of
  // the sixth fades, and it is drafted again.  Rounds that refuse a draft before it say nothing of it.
  const auto hard = [] {
    ConfidenceStopper s;
    s.configure({1, 3, 5, 7}, {10.0, 13.5, 17.0, 20.5}, 8.8);
    for (int i = 0; i < 20; ++i) s.observe(7, 5, nullptr, 20.5, true);
    return s;
  };
  const auto sure_to = [](const ConfidenceStopper& s) {
    double prob[FLYX_MAX_ROWS], margin[FLYX_MAX_ROWS] = {}, survival = 0;
    std::fill(prob, prob + FLYX_MAX_ROWS, 0.999);
    return ops::stop_decide_step_ref(prob, margin, s.policy(), 2, 5, true, &survival) != 0;
  };
  ConfidenceStopper easy = hard(), refused = hard();
  const float before = easy.policy().p_pos[5];
  check(before < 0.3f && !sure_to(easy),
        "the sixth draft refused 20 times: rounds stop at 5 (" + std::to_string(before) + ")");
  int rounds = 0;
  for (; rounds < 400 && !sure_to(easy); ++rounds) easy.observe(5, 5, nullptr, 17.0, true);
  check(rounds > 10 && rounds < 200,
        "5 of 5 accepted: the sixth is tried again after " + std::to_string(rounds) + " rounds");
  // The pooled rate falls with the refusals, and the sixth's prior with it: no more than that moves it.
  for (int i = 0; i < 200; ++i) refused.observe(5, 2, nullptr, 17.0, true);
  check(refused.policy().p_pos[5] <= before, "a draft before it refused: the sixth stays as it was (" +
                                                 std::to_string(refused.policy().p_pos[5]) + ")");
}

void platt_calibrator_converges_and_falls_back() {
  // Overconfident head (raw 0.90 accepted 50% of the time): Platt scaling shifts bias down and slope < 1.
  ConfidenceStopper over;
  over.configure(kBlockWidths, kBlockCosts, kPlain);
  const float p_hi[FLYX_MAX_ROWS] = {0.90f, 0.90f, 0.90f};
  const float p_lo[FLYX_MAX_ROWS] = {0.30f, 0.30f, 0.30f};
  for (int i = 0; i < 40; ++i) {
    over.observe(1, i % 2, p_hi, 9.15);
    over.observe(1, i % 5 == 0 ? 1 : 0, p_lo, 9.15);
  }
  const double cal_hi = ops::stop_draft_prob_ref(0.90, 0.0, 0, over.policy());
  const double cal_lo = ops::stop_draft_prob_ref(0.30, 0.0, 0, over.policy());
  check(cal_hi > 0.35 && cal_hi < 0.65 && cal_lo > 0.10 && cal_lo < 0.35,
        "2x2 Newton Platt calibrates overconfident head (0.90->" + std::to_string(cal_hi) + ", 0.30->" +
            std::to_string(cal_lo) + ")");
  // Inverted/uncalibrated head: projected Newton clamps w_logit_p to 0 and settles w_bias near empirical base rate.
  ConfidenceStopper inv;
  inv.configure(kBlockWidths, kBlockCosts, kPlain);
  for (int i = 0; i < 60; ++i) {
    inv.observe(3, 0, p_hi, 11.46);
    inv.observe(3, 3, p_lo, 11.46);
  }
  const double inv_hi = ops::stop_draft_prob_ref(0.90, 0.0, 0, inv.policy());
  const double inv_lo = ops::stop_draft_prob_ref(0.30, 0.0, 0, inv.policy());
  check(inv.policy().w_logit_p == 0.f && std::fabs(inv_hi - inv_lo) < 1e-6 && inv_hi > 0.65 && inv_hi < 0.85,
        "projected Newton clamps inverted head slope to 0 and tracks 0.75 base rate (" + std::to_string(inv_hi) + ")");
}

// lambda starts at the most expected tokens a millisecond of plain decoding and of each checkpoint that has a price, to
// the bit, over random checkpoints and prices (none, negative, infinite and NaN among them), when configured and at a
// reply's start with prices learned since.
void initial_lambda_is_the_fastest() {
  constexpr int kCases = 20000;
  std::mt19937_64 rng(20261228);
  const auto ms = [&rng] {
    static const double kSpecial[] = {0.0, -1.0, 2e-6, 5e-4, 1e-3, 0.5, 1.0, 7.24, 1e30,
                                      std::numeric_limits<double>::infinity(),
                                      std::numeric_limits<double>::quiet_NaN()};
    return rng() % 2 ? kSpecial[rng() % std::size(kSpecial)] : 1e-3 + std::ldexp(double(rng() >> 11), -46);
  };
  const auto as_written = [](const flyx_stop_policy& p, double plain_ms) {
    double best = 1.0 / plain_ms;
    for (int b = 0; b < p.n_buckets; ++b) {
      const int wb = std::min(p.widths[b], FLYX_MAX_ROWS - 1);
      double etok = 1.0, prod = 1.0;
      for (int k = 0; k < wb; ++k) {
        prod *= double(p.p_pos[k]);
        etok += prod;
      }
      const double c = double(p.costs[b]);
      if (c > 1e-6) best = std::max(best, etok / c);
    }
    return std::bit_cast<uint32_t>(p.lambda) == std::bit_cast<uint32_t>(static_cast<float>(best));
  };
  int configured_wrong = 0, configured_first = -1, begun_wrong = 0, begun_first = -1;
  for (int at = 0; at < kCases; ++at) {
    const size_t n = 2 + rng() % 7;
    std::vector<int> widths;
    if (rng() % 4 == 0) widths.push_back(0);
    while (widths.size() < n) {  // strictly ascending, within 0..20
      const int least = widths.empty() ? 0 : widths.back() + 1, most = 20 - int(n - widths.size() - 1);
      widths.push_back(least + int(rng() % uint64_t(most - least + 1)));
    }
    std::vector<double> costs, learned;
    for (size_t b = 0; b < n; ++b) costs.push_back(ms()), learned.push_back(ms());
    const double plain = ms(), learned_plain = ms();
    ConfidenceStopper s;
    s.configure(widths, costs, plain);
    double plain_ms = plain > 1e-6 ? plain : 1.0;
    if (!as_written(s.policy(), plain_ms) && ++configured_wrong == 1) configured_first = at;
    s.update_costs(learned, learned_plain);
    if (learned_plain > 1e-6 && std::isfinite(learned_plain)) plain_ms = learned_plain;
    s.begin();
    if (!as_written(s.policy(), plain_ms) && ++begun_wrong == 1) begun_first = at;
  }
  check(configured_wrong == 0, "the first lambda, by the rule written out: " + std::to_string(configured_wrong) +
                                   " of " + std::to_string(kCases) + " stoppers unlike it (the first " +
                                   std::to_string(configured_first) + ")");
  check(begun_wrong == 0, "a reply's first lambda at the prices learned: " + std::to_string(begun_wrong) + " of " +
                              std::to_string(kCases) + " unlike it (the first " + std::to_string(begun_first) + ")");
}

}  // namespace

int main() {
  flyx::test::print_passes = true;
  update_keeps_learning();
  update_sanitizes();
  update_refuses_other_lengths();
  observe_takes_the_real_time();
  initial_lambda_is_the_fastest();
  block_none_priced_with_its_block();
  none_verified_moves_lambda_only();
  step_retry_prices_only_one_launch();
  block_stops_at_none_when_unsure();
  adaptive_bucket_ewma_eliminates_cost_cliff();
  unread_checkpoint_follows_the_clock();
  untested_positions_are_tried_again();
  platt_calibrator_converges_and_falls_back();
  return flyx::test::finish("confidence_test");
}
