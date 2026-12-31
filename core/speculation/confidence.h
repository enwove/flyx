// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Drafter- and model-family-agnostic online confidence calibrator for intra-round optimal stopping.
// Uses exact 2x2 projected online Newton Platt scaling on (1, logit(p)) initialized at identity,
// renewal-reward throughput lambda = E[tokens] / E[ms], per-bucket EWMA adaptive round costs,
// smooth per-position Bayesian Beta-Binomial acceptance rates, and monotonic cost sanitization.
#pragma once

#include <array>
#include <vector>

#include "flyx/backend_abi.h"

namespace flyx {

// Online Platt scaling p(y = 1 | x) = sigmoid(bias + slope * x): exact 2x2 projected online Newton steps on (1, x)
// from the identity (bias 0, slope 1), the Fisher curvature decayed a sample, a gentle pull toward the identity, the
// slope and bias kept within `Limits` (the slope projected first, the bias then fitted given it).  ConfidenceStopper
// fits the head's top probability by it (x = logit(p_max)); TreeCalibration a drafted tree's edges, depth by depth.
class PlattScaler {
 public:
  struct Limits {
    float slope_lo, slope_hi, bias_lo, bias_hi;
  };
  float bias() const { return bias_; }
  float slope() const { return slope_; }
  float p(float x) const;
  // One sample: feature x, outcome y (1 or 0).
  void observe(float x, float y, const Limits& limits);

 private:
  float bias_ = 0.f, slope_ = 1.f;
  float h00_ = 2.f, h01_ = 0.f, h11_ = 2.f;  // exact 2x2 Fisher curvature for (bias, slope)
};

// What rounds took over what they were priced at: a moving average that starts at 1, counted as `prior` rounds.  Each
// reading keeps `keep` of all before it, the start too, so the average ends at what the clock says however far off the
// price was (a start that never fades holds it back for good: rounds that took 0.65 of their price read as 0.72).
class TimeRatio {
 public:
  TimeRatio(double prior, double keep) : prior_(prior), keep_(keep), sum_(prior), n_(prior) {}
  void reset() { sum_ = n_ = prior_; }
  void observe(double ratio) {
    sum_ = keep_ * sum_ + ratio;
    n_ = keep_ * n_ + 1;
  }
  double value() const { return sum_ / n_; }

 private:
  double prior_, keep_, sum_, n_;
};

class ConfidenceStopper {
 public:
  ConfidenceStopper();

  // Configure sorted verify checkpoints `widths` and their measured solo costs `costs_ms` (ms),
  // plus `plain_ms` (plain decoding round cost in ms) for scale-invariant initial lambda.  A first checkpoint of 0 (a
  // block drafter's, FLYX_STOP_BLOCK: a stop that verifies none of the block it drafted) takes plain decoding's cost
  // and is priced with the block drafted before the stop (block_none_cost).
  void configure(const std::vector<int>& widths, const std::vector<double>& costs_ms, double plain_ms);

  // The checkpoints' costs (ms, in configure()'s order) and plain decoding's at the context the next round runs at:
  // the engine's learned costs (RoundCosts) in place of what they were.  Sanitized as configure() sanitizes them; what
  // was learned (acceptance by position, the head's calibration, the throughput lambda) is kept.  A vector of
  // another length than the checkpoints' changes nothing.
  void update_costs(const std::vector<double>& costs_ms, double plain_ms);

  // Start a new reply: resets per-reply throughput, position acceptance counts, and per-bucket
  // adaptive timing observations while retaining learned head calibration.
  void begin();

  // Forget per-bucket adaptive timing observations (e.g. after a mid-decode layout rebalance) while
  // keeping learned head calibration and position acceptance counts.
  void clear_cost_observations();

  bool ready() const { return policy_.n_buckets > 1; }
  const flyx_stop_policy& policy() const { return policy_; }
  int max_width() const { return policy_.n_buckets > 0 ? policy_.widths[policy_.n_buckets - 1] : 0; }
  double bucket_cost(int width) const;

  // The device may recheck a stale price on one launch. Neither policy() nor bucket_cost() sees a trial price.
  const flyx_stop_policy& launch_policy(int& retry_width);
  struct StepRetry {
    double share;  // fraction of a fully accepted step's time available to retry the next checkpoint
    int width;     // the checkpoint offered on this particular launch, or 0
  };

  // Update online calibrator from one completed round of `width` drafts (`accepted` accepted)
  // with optional draft probabilities (may be null or zero when unavailable).  `cost_ms`: what the round cost
  // (the clock's time where it tells one, else its plan's price); 0 takes its bucket's cost.  `measured_clock`: true
  // when `cost_ms` is a solo wall-clock measurement of an adaptive round at this bucket, updating that bucket's
  // adaptive EWMA cost (needed for block drafters whose early stops never teach RoundCosts).  A round of 0 drafts (a
  // stop at checkpoint 0) moves the throughput lambda (and checkpoint 0's bucket cost when timed) only. A
  // sequential stop can put retry.share of its time toward rechecking the next checkpoint.
  void observe(int width, int accepted, const float* draft_prob, double cost_ms = 0, bool measured_clock = false,
               StepRetry retry = {});

 private:
  void init_rates();
  void refresh_pos_probs();
  void forget_costs();
  void refresh_costs();
  // costs_ms[0, n) as base_costs_, blended with any per-bucket adaptive observations into policy_.costs.
  void set_costs(const std::vector<double>& costs_ms, int n);
  // A checkpoint of 0's cost (policy_.costs[0] given as plain decoding's, n >= 2): with the block drafted before the
  // stop, below the first positive checkpoint's.
  double block_none_cost(int n) const;

  flyx_stop_policy policy_{};
  double plain_ms_ = 1.0;
  // Platt scaling of the head's top probability: (w_bias, w_logit_p) of policy_.
  PlattScaler platt_;
  // Renewal-reward throughput accumulators (lambda = lam_tok_ / lam_ms_).
  double lam_tok_ = 0.0, lam_ms_ = 0.0;
  // Prior bucket costs (from configure / update_costs), what the timed rounds took over them (a checkpoint no round has
  // stopped at is priced by it), and per-bucket adaptive EWMA observations.
  std::array<double, FLYX_MAX_STOP_BUCKETS> base_costs_{};
  TimeRatio cost_ratio_;
  std::array<double, FLYX_MAX_STOP_BUCKETS> cost_sum_{};
  std::array<double, FLYX_MAX_STOP_BUCKETS> cost_n_{};
  std::array<double, FLYX_MAX_STOP_BUCKETS> retry_ms_{};
  flyx_stop_policy trial_{};
  // Per-position decayed Beta-Binomial sufficient statistics + pooled empirical base rate.
  std::array<float, FLYX_MAX_ROWS> pos_hits_{};
  std::array<float, FLYX_MAX_ROWS> pos_trials_{};
  float tot_hits_ = 0.f, tot_trials_ = 0.f;
};

}  // namespace flyx
