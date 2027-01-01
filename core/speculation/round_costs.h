// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What a round of each kind costs at a context, learned from the rounds the sessions read.
#pragma once

#include <algorithm>
#include <cstddef>
#include <mutex>
#include <vector>

#include "core/speculation/controller.h"
#include "core/speculation/monotone_costs.h"

namespace flyx {

// The costs the speculation controller chooses by, one engine's, its sessions' rounds teaching them (any thread).
// The load estimates them at a short context. As the context grows, attention reads more K/V, past the GPU's
// part over the bus, past auto's switch through a 2-bit copy, and more of it the more rows a round verifies.
// For each kind of round fit a + b*x to the times a session reads alone (Generation::round), with
// x = max(0, context - at) / 1000. The load's cost at `at` counts as kPriorRounds readings there,
// the prior slope as kSlopeRounds readings of the slope.
// A reading is clipped to within kClip times the current price so a stall moves it little.
//
// Apply the fit only through the longest recent context of this round. Beyond it, carry forward any growth
// measured by the previous layout up to its own reach. The price stays flat beyond both ranges. Each reading
// discounts the current fit's reach and older readings by kKeep. Lookup priors can borrow a chain's
// verification time until the first lookup reading on this layout fixes the scale for all widths.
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
// Conflicting measurements along a chain are pooled in order, weighted by how often each width ran recently.
// This changes the quote, never the fit. A narrower round nobody ran keeps the load's guess without
// lifting a wider one read hundreds of times to that guess. A round not read at a context
// costs no more there than the next wider one that was, and lies between it and the narrower one where the load's
// prices place it. (The load guessed 2 ms a draft where one costs 0.7: chains of 7 and 15 drafts, read at 9.7 and
// 14.4 ms, both stood at the 18.8 guessed for the chain of 6, and 15 drafts were chosen as if they cost no more
// than 7.)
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

  // Start from base_ms[i] at a context of `at` tokens. narrower[i] is the same drafter's next narrower
  // chain, or for a tree its widest chain no wider than the trunk (-1, or null: none).
  // With learns disabled, observations never change the load prices.
  void reset(const std::vector<double>& base_ms, int at, const std::vector<int>* narrower = nullptr, bool learns = true);
  size_t size() const;
  double load_ms(size_t round) const override;
  double cost(size_t round, int context) const override;
  // Whether a round has been read (its observations weigh at least one round's).  Costs that learn nothing have
  // nothing to probe (RoundCostModel::learned): true.
  bool learned(size_t round) const override;
  bool learns() const;
  // True if the reading for this round at its launch context entered the fit.
  bool observe(size_t round, int context, double ms);
  // A chain with as many drafts as the first lookup verified the same rows and paid for drafting too.
  // Calibrate the lookup priors on this layout, without counting a model round as a lookup measurement.
  void observe_verifier(double chain_load_ms, double ms);
  // A mid-decode layout change (an expert rebalance, a decode bucket's publish) moved what every round costs: the
  // observations are forgotten (learned() false: the controller reads the rounds again, a stale sample locks out no
  // width). Keep the measured growth unless a shorter fit still owes most of its slope to the prior.
  void layout_changed();

 private:
  struct Line {
    double load = 0;                                // uncalibrated intercept, restored on a layout change
    double a0 = 0, b0 = 0;                          // prior: ms at `at`, ms per 1000 tokens past it
    double prior_reach = 0, reach = 0;              // farthest recent x in the previous and current layouts
    int narrower = -1, wider = -1;                  // reset()'s, and the cheapest round it is the narrower one of
    double s1 = 0, sx = 0, sxx = 0, sy = 0, sxy = 0;  // the observations' sums, each kept kKeep a later one
    double recent = 0;  // weight across widths: every reading ages it, including other widths'
  };
  double x_of(int context) const;
  // The line through the observations held to the load's line scaled by `scale` (1: the load's own): its cost at `at`
  // and its slope (ms per 1000 tokens), {0, 0} untimed and unread.
  struct Fitted {
    double a = 0, b = 0;
  };
  static Fitted fit_line(const Line& l, double scale = 1.0);
  static double prior_growth(const Line& l, double x) { return l.b0 * std::min(x, l.prior_reach); }
  static double prior(const Line& l, double x) { return l.a0 + prior_growth(l, x); }
  static double fit(const Line& l, double x, double scale = 1.0);
  static bool read_at(const Line& l, double x);  // its readings say more of its cost at x than the load does
  double measured(size_t round, double x) const;
  double interpolate(size_t round, double x) const;
  double priced(size_t round, double x) const;  // shares scratch across this quote's dependencies (mu_ held)

  mutable std::mutex mu_;
  std::vector<Line> lines_;
  mutable std::vector<CostPool> pools_;
  mutable std::vector<double> quotes_;
  double untimed_ = 1.0;  // an untimed round's price until it is read (reset())
  double verifier_ms_ = 0, verifier_weight_ = 0;
  int at_ = 0;
  bool learns_ = true;
};

}  // namespace flyx
