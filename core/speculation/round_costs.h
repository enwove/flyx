// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a round of each kind costs at a context, learned from the rounds the sessions read.
#pragma once

#include <cstddef>
#include <mutex>
#include <vector>

#include "core/speculation/controller.h"

namespace flyx {

// The costs the speculation controller chooses by, one engine's, its sessions' rounds teaching them (any thread).
// The load's timings start them (spec::time_rounds at a short context; some drafters' rounds again at a longer one),
// but a round's cost moves with the context: its attention reads more K/V, past the GPU's part over the bus, past
// auto's switch through a 2-bit copy, and more of it the more rows a round verifies. For each kind of round fit
// a + b*x to the times a session reads alone (Generation::round), x = max(0, context - at) / 1000. The load's
// cost at `at` counts as kPriorRounds readings there, the prior slope as kSlopeRounds readings of the slope.
// A reading is clipped to within kClip times the current price so a stall moves it little.
//
// Apply the fit only through the longest recent context of this round. Beyond that, keep the price there
// and add the prior's growth: the slope carried across a layout change up to its own reach, then the load's
// original slope (zero if untimed). Each new reading discounts both reaches and the older readings by kKeep,
// so a long prompt forgotten by the fit cannot extend a slope learned from short replies.
//
// A wider round of a drafter's chain is priced at no less than the next narrower one (reset's `narrower`;
// an adaptive round that stops early teaches the narrower one only), and a tree at no
// less than its drafter's widest chain no wider than its trunk: more rows, and its tree drafted beside them (the
// chain's rounds, read far more often, say first how the context grows its cost).
// Where the narrower round's price fell below its load's line (the start overestimated this machine: a prior seeded
// from equations, a load timed beside another program), a wider round's own line starts from its load's line scaled
// by the same factor, and so does the load's difference between the two: an overestimated start otherwise kept every
// round no session had read at its load's cost (a chain read at 1 draft only, its wider rounds priced 4.8 ms a draft
// dearer each by a prior where they cost 1, and never chosen to be read).  Where the narrower round grew dearer than
// its load's line (past the GPU's part of the K/V), the wider one costs at least that much more again: never cheaper
// than the narrower at a long context. A round no session has read is priced by its (scaled) prior.
// A layout change restores the load's short-context cost but keeps measured growth within the range it came
// from. A tree read at 60 ms at 12K tokens should not fall back to the 33 ms the load timed at 64 and be
// chosen and paid for again until read.
// A round the load did not time (no cost, or none finite) is priced at the cheapest the load timed until it is read,
// and takes its first reading for the load's.
// The adaptive stoppers (ConfidenceStopper) take these costs at the context their rounds run at
// (RoundChooser::stop_policy_at), and the clock's time of each round they stop for their throughput.
class RoundCosts final : public RoundCostModel {
 public:
  static constexpr double kKeep = 0.98, kPriorRounds = 8.0, kSlopeRounds = 2.0, kClip = 2.0, kFloor = 0.5;

  // The load's timings: base_ms[i] at a context of `at` tokens, per_token[i] ms more for each token past it (null:
  // none); narrower[i] the round of the same drafter's chain one width narrower, for a tree the drafter's widest chain
  // no wider than its trunk (-1, or null: none).  What was learned is forgotten.
  void reset(const std::vector<double>& base_ms, const std::vector<double>* per_token, int at,
             const std::vector<int>* narrower = nullptr);
  size_t size() const;
  double cost(size_t round, int context) const override;
  // Whether a round has been read (its observations weigh at least one round's).
  bool learned(size_t round) const override;
  // Round `round`, launched at a context of `context` tokens, took `ms` (the clock between two reads).
  void observe(size_t round, int context, double ms);
  // A mid-decode layout change (an expert rebalance, a decode bucket's publish) moved what every round costs: the
  // observations are forgotten (learned() false: the controller reads the rounds again, a stale sample locks out no
  // width). Keep the slope with the longer remaining reach as the next prior, the cost at `at` still the load's.
  void layout_changed();

 private:
  struct Line {
    double a0 = 0, b0 = 0;                          // prior: ms at `at`, ms per 1000 tokens past it
    double load_slope = 0;                          // ms per 1000 tokens beyond the previous layout's readings
    double prior_reach = 0, reach = 0;              // farthest recent x in the previous and current layouts
    int narrower = -1;                              // reset()'s
    double s1 = 0, sx = 0, sxx = 0, sy = 0, sxy = 0;  // the observations' sums, each kept kKeep a later one
  };
  double x_of(int context) const;
  // The line through the observations held to the load's line scaled by `scale` (1: the load's own): its cost at `at`
  // and its slope (ms per 1000 tokens), {0, 0} untimed and unread.
  struct Fitted {
    double a = 0, b = 0;
  };
  static Fitted fit_line(const Line& l, double scale = 1.0);
  static double prior_growth(const Line& l, double x) {
    if (x <= l.prior_reach) return l.b0 * x;
    return l.b0 * l.prior_reach + l.load_slope * (x - l.prior_reach);
  }
  static double prior(const Line& l, double x) { return l.a0 + prior_growth(l, x); }
  static double fit(const Line& l, double x, double scale = 1.0);
  double priced(size_t round, double x) const;  // fit(), no lower than the narrower round's (mu_ held)

  mutable std::mutex mu_;
  std::vector<Line> lines_;
  double untimed_ = 1.0;  // an untimed round's price until it is read (reset())
  int at_ = 0;
};

}  // namespace flyx
