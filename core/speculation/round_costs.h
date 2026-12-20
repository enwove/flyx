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
// but a round's cost moves with the context: the K/V its attention reads, past the GPU's part over the bus, past
// auto's switch through a 2-bit copy, and more of it the more rows a round verifies.  So round i costs, at a context
// of c tokens,
//   cost(i, c) = a_i + b_i * x,  x = max(0, c - at) / 1000,
// the line that fits the rounds of it the sessions read (observe(): a session reading alone, Generation::round says
// when its clock tells a round's cost), each observation weighing kKeep times less for every later one of the same
// round, held to the load's line by two priors: its cost at `at` counting as kPriorRounds rounds there, its cost per
// token (the load's, 0 where none was timed) as kSlopeRounds rounds' worth of slope; its slope no less than 0 and its
// cost at `at` no less than kFloor times the load's.  An observation is first clipped to within kClip times what the
// round is priced at, so a stall now and then (another program, a busy host) moves it little while a real change
// still moves it all the way in a few rounds.  A wider round of a drafter's chain is priced at no less than the next
// narrower one (reset's `narrower`; an adaptive round that stops early teaches the narrower one only), and a tree at no
// less than its drafter's widest chain no wider than it: as many rows or more, and its tree drafted beside them (the
// load priced the two alike; the chain's rounds, read far more often, say first how the context grows its cost).
// Where the narrower round's price fell below its load's line (the start overestimated this machine: a prior seeded
// from equations, a load timed beside another program), a wider round's own line starts from its load's line scaled
// by the same factor, and so does the load's difference between the two: an overestimated start otherwise kept every
// round no session had read at its load's cost (a chain read at 1 draft only, its wider rounds priced 4.8 ms a draft
// dearer each by a prior where they cost 1, and never chosen to be read).  Where the narrower round grew dearer than
// its load's line (past the GPU's part of the K/V), the wider one costs at least that much more again: never cheaper
// than the narrower at a long context.  A round no session has read at a long context is priced by its (scaled) load's
// line: low, so the controller chooses it there, and its cost is then seen (learned() false until it is).
// A layout change (layout_changed(): the weights moved, a mid-decode publish) forgets what the rounds read, each
// round's cost per token they measured kept as its line's slope in the load's: the rounds' cost at a short context is
// read again from the load's, while at a long one a round stays as dear as the clock last found it (a tree read at
// 60 ms at 12K tokens does not fall back to the 33 ms the load timed at 64, chosen and paid for again until read).
// A round the load did not time (no cost, or none finite) is priced at the cheapest the load timed until it is read,
// and takes its first reading for the load's.
// The adaptive stoppers (ConfidenceStopper) take these costs at the context their rounds run at
// (RoundChooser::stop_policy_at), and the clock's time of each round they stop for their throughput.
class RoundCosts final : public RoundCostModel {
 public:
  static constexpr double kKeep = 0.98, kPriorRounds = 8.0, kSlopeRounds = 2.0, kClip = 2.0, kFloor = 0.5;

  // The load's timings: base_ms[i] at a context of `at` tokens, per_token[i] ms more for each token past it (null:
  // none); narrower[i] the round of the same drafter's chain one width narrower, for a tree the drafter's widest chain
  // no wider than it (-1, or null: none).  What was learned is forgotten.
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
  // width), each round keeping the cost per token they measured (the fit's slope, ms per 1000 tokens) as its load's,
  // a prior one reading at a long context outweighs.  Its cost at `at`, its narrower round and `at` stay the load's.
  void layout_changed();

 private:
  struct Line {
    double a0 = 0, b0 = 0;                          // the load's: ms at `at`, ms per 1000 tokens past it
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
  static double fit(const Line& l, double x, double scale = 1.0) {
    const Fitted f = fit_line(l, scale);
    return f.a + f.b * x;
  }
  static double prior(const Line& l, double x) { return l.a0 + l.b0 * x; }  // the load's line at x
  double priced(size_t round, double x) const;  // fit(), no lower than the narrower round's (mu_ held)

  mutable std::mutex mu_;
  std::vector<Line> lines_;
  double untimed_ = 1.0;  // an untimed round's price until it is read (reset())
  int at_ = 0;
};

}  // namespace flyx
