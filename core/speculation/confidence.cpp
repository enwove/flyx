// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/speculation/confidence.h"

#include <algorithm>
#include <cmath>

#include "core/plan/unified_planner.h"

namespace flyx {

namespace {
// Platt scaling starts at the identity, sigmoid(0 + 1 * logit(p)) == p, before any draft is observed (PlattScaler's
// bias 0, slope 1 and curvature 2 I).
constexpr float kReg = 2.0f;
constexpr float kCurvDecay = 0.985f;
constexpr float kPriorPull = 0.01f;  // gentle pull toward identity (0, 1); likelihood overrides on miscalibrated heads
constexpr float kPosPriorBase = 0.78f;
constexpr float kPosPriorStep = 0.99f;
constexpr float kPosPriorN = 2.0f;
constexpr float kPosCountDecay = 0.93f;
constexpr float kTotCountDecay = 0.96f;
constexpr double kLamDecay = 0.95;
constexpr double kLamPriorRounds = 4.0;
constexpr double kCostDecay = 0.94;
constexpr double kIdleDecay = 0.975;
constexpr double kCostPriorN = 1.0;
constexpr double kCostRatioPriorN = 4.0;
constexpr double kCostClip = 1.35;
constexpr PlattScaler::Limits kHeadLimits{0.f, 4.f, -4.f, 4.f};

float sigmoidf(float z) {
  z = std::clamp(z, -20.f, 20.f);
  return 1.f / (1.f + std::exp(-z));
}
}  // namespace

float PlattScaler::p(float x) const { return sigmoidf(bias_ + slope_ * x); }

void PlattScaler::observe(float x, float y, const Limits& limits) {
  const float pk = p(x);
  const float err = y - pk;
  const float var = std::max(pk * (1.f - pk), 0.05f);
  h00_ = kCurvDecay * h00_ + var;
  h01_ = kCurvDecay * h01_ + var * x;
  h11_ = kCurvDecay * h11_ + var * x * x;
  const float a00 = h00_ + kReg;
  const float a01 = h01_;
  const float a11 = h11_ + kReg;
  const float g0 = err - kPriorPull * bias_;
  const float g1 = err * x - kPriorPull * (slope_ - 1.f);
  const float det = a00 * a11 - a01 * a01;
  if (det > 1e-6f) {
    float db = (a11 * g0 - a01 * g1) / det;
    const float dl = (-a01 * g0 + a00 * g1) / det;
    const float next_l = slope_ + dl;
    if (next_l < limits.slope_lo || next_l > limits.slope_hi) {
      // Active-set projection: adjust bias conditioned on the clamped slope so uncalibrated heads settle cleanly
      // to their empirical base rate without cross-term overshoot.
      const float clamped_l = std::clamp(next_l, limits.slope_lo, limits.slope_hi);
      db = (g0 - a01 * (clamped_l - slope_)) / a00;
      slope_ = clamped_l;
    } else {
      slope_ = next_l;
    }
    bias_ = std::clamp(bias_ + db, limits.bias_lo, limits.bias_hi);
  }
}

ConfidenceStopper::ConfidenceStopper() : cost_ratio_(kCostRatioPriorN, kCostDecay) {}

void ConfidenceStopper::configure(const std::vector<int>& widths, const std::vector<double>& costs_ms,
                                  double plain_ms) {
  policy_ = {};
  base_costs_.fill(0.0);
  forget_costs();
  plain_ms_ = plain_ms > 1e-6 ? plain_ms : 1.0;
  platt_ = PlattScaler{};
  const int n = static_cast<int>(std::min<size_t>({widths.size(), costs_ms.size(), FLYX_MAX_STOP_BUCKETS}));
  if (n < 2) return;
  policy_.enabled = 1;
  policy_.n_buckets = n;
  for (int i = 0; i < n; ++i) policy_.widths[i] = widths[size_t(i)];
  set_costs(costs_ms, n);
  policy_.w_bias = platt_.bias();
  policy_.w_logit_p = platt_.slope();
  init_rates();
}

void ConfidenceStopper::set_costs(const std::vector<double>& costs_ms, int n) {
  for (int i = 0; i < n; ++i) {
    const double ms = costs_ms[size_t(i)];
    base_costs_[size_t(i)] = ms > 1e-6 && std::isfinite(ms) ? ms : plain_ms_;
  }
  refresh_costs();
}

void ConfidenceStopper::forget_costs() {
  cost_ratio_.reset();
  cost_sum_.fill(0.0);
  cost_n_.fill(0.0);
  retry_ms_.fill(0.0);
}

void ConfidenceStopper::refresh_costs() {
  const int n = policy_.n_buckets;
  if (n < 2) return;
  const int start = policy_.widths[0] == 0 ? 1 : 0;
  if (std::none_of(cost_n_.begin() + start, cost_n_.begin() + n, [](double seen) { return seen > 0.0; })) {
    for (int i = start; i < n; ++i) {
      const double raw = base_costs_[size_t(i)];
      float c = static_cast<float>(raw > 1e-6 && std::isfinite(raw) ? raw : plain_ms_);
      // Monotonic sanitization: clock jitter on fast small models must never make incremental cost <= 0.
      if (i > start && c <= policy_.costs[i - 1]) c = policy_.costs[i - 1] + 1e-3f;
      policy_.costs[i] = c;
    }
  } else {
    // Weighted Pool-Adjacent-Violators (PAVA): keeps costs monotonically increasing without letting a noisy low-count
    // bucket spike drag high-count wider buckets upward or starve itself.
    struct Block {
      double sum, w;
      int lo, hi;
    };
    Block stk[FLYX_MAX_STOP_BUCKETS];
    int top = 0;
    for (int i = start; i < n; ++i) {
      const double prior = cost_ratio_.value() * base_costs_[size_t(i)];
      const double cn = cost_n_[size_t(i)];
      const double raw = cn > 0.0 ? (kCostPriorN * prior + cost_sum_[size_t(i)]) / (kCostPriorN + cn) : prior;
      const double val = (raw > 1e-6 && std::isfinite(raw)) ? raw : plain_ms_;
      const double wt = kCostPriorN + cn;
      stk[top++] = {val * wt, wt, i, i};
      while (top >= 2 && stk[top - 2].sum * stk[top - 1].w >= stk[top - 1].sum * stk[top - 2].w) {
        stk[top - 2].sum += stk[top - 1].sum;
        stk[top - 2].w += stk[top - 1].w;
        stk[top - 2].hi = stk[top - 1].hi;
        --top;
      }
    }
    for (int b = 0; b < top; ++b) {
      const double mean = stk[b].sum / stk[b].w;
      for (int i = stk[b].lo; i <= stk[b].hi; ++i) {
        float c = static_cast<float>(mean);
        if (i > start && c <= policy_.costs[i - 1]) c = policy_.costs[i - 1] + 1e-3f;
        policy_.costs[i] = c;
      }
    }
  }
  if (start == 1) {
    policy_.costs[0] = static_cast<float>(base_costs_[0]);
    const double prior0 = block_none_cost(n);
    const double cn0 = cost_n_[0];
    const double raw0 = cn0 > 0.0 ? (kCostPriorN * prior0 + cost_sum_[0]) / (kCostPriorN + cn0) : prior0;
    const double hi = double(policy_.costs[1]) - 1e-3;
    policy_.costs[0] = static_cast<float>(std::clamp(raw0, std::min(base_costs_[0], hi), hi));
  }
}

double ConfidenceStopper::block_none_cost(int n) const {
  // A stop that verifies none of a block (FLYX_STOP_BLOCK's checkpoint 0) has drafted that block already: its round
  // costs plain decoding's (costs[0] as given: a fixed round of no drafts) plus the draft, and the stop weighs it
  // against the other checkpoints, which paid the same draft.  Priced as the first positive checkpoint's round less
  // the verify rows it adds, by the slope of the verify cost over the positive checkpoints (the first and the third
  // where there is one, smoothing a step's noise): on Qwen4-35B at 32K (plain 7.24 ms, 1/2/3 drafts 9.15/10.53/11.46
  // ms) 8.00 ms, where the block costs about 0.95 ms (8.19 ms).  Plain decoding's price would count that sunk draft
  // as saved by stopping at 0 and stop there far too often.
  const double plain = double(policy_.costs[0]);
  const double w1 = double(policy_.widths[1]), c1 = double(policy_.costs[1]);
  double c0 = -1.0;
  if (n >= 3) {
    const int j = std::min(3, n - 1);
    const double slope = (double(policy_.costs[j]) - c1) / (double(policy_.widths[j]) - w1);
    if (slope > 0 && std::isfinite(slope)) c0 = c1 - slope * w1;
  }
  if (c0 < 0) c0 = c1 - 0.5 * std::max(0.0, c1 - plain);  // one positive checkpoint: half the way to plain decoding
  const double hi = c1 - 1e-3;
  return std::clamp(c0, std::min(plain, hi), hi);
}

void ConfidenceStopper::update_costs(const std::vector<double>& costs_ms, double plain_ms) {
  if (!ready() || costs_ms.size() != size_t(policy_.n_buckets)) return;
  if (plain_ms > 1e-6 && std::isfinite(plain_ms)) plain_ms_ = plain_ms;
  set_costs(costs_ms, policy_.n_buckets);
}

void ConfidenceStopper::refresh_pos_probs() {
  // Hierarchical Empirical Bayes: unobserved deeper positions inherit this model & prompt's live acceptance rate
  // (shrunk gently toward kPosPriorBase when cold), avoiding cold-start traps past shorter checkpoints.
  const float p_base = (kPosPriorN * kPosPriorBase + tot_hits_) / (kPosPriorN + tot_trials_);
  for (int k = 0; k < FLYX_MAX_ROWS; ++k) {
    const float prior_k = std::clamp(p_base * std::pow(kPosPriorStep, float(k)), 0.05f, 0.99f);
    policy_.p_pos[k] = (kPosPriorN * prior_k + pos_hits_[size_t(k)]) / (kPosPriorN + pos_trials_[size_t(k)]);
  }
}

void ConfidenceStopper::init_rates() {
  pos_hits_.fill(0.f);
  pos_trials_.fill(0.f);
  tot_hits_ = tot_trials_ = 0.f;
  refresh_pos_probs();
  // Scale-invariant initial lambda: the most expected tokens a millisecond of plain decoding and of each checkpoint
  // under the prior and this GPU's measured costs (plan::FastestRound).
  plan::FastestRound fastest;
  fastest.offer(0, {.ms = plain_ms_, .tokens = 1.0});
  for (int b = 0; b < policy_.n_buckets; ++b) {
    const int wb = std::min(policy_.widths[b], FLYX_MAX_ROWS - 1);
    double etok = 1.0, prod = 1.0;
    for (int k = 0; k < wb; ++k) {
      prod *= double(policy_.p_pos[k]);
      etok += prod;
    }
    const double c = double(policy_.costs[b]);
    if (c > 1e-6) fastest.offer(b + 1, {.ms = c, .tokens = etok});
  }
  const double best = fastest.rate();
  lam_ms_ = kLamPriorRounds * plain_ms_;
  lam_tok_ = best * lam_ms_;
  policy_.lambda = static_cast<float>(best);
}

void ConfidenceStopper::begin() {
  if (!ready()) return;
  forget_costs();
  refresh_costs();
  init_rates();
}

void ConfidenceStopper::clear_cost_observations() {
  if (!ready()) return;
  forget_costs();
  refresh_costs();
  // Reduce throughput inertia so post-rebalance latency changes move lambda quickly while preserving scale.
  const double cap = kLamPriorRounds * plain_ms_;
  if (lam_ms_ > cap && cap > 1e-9) {
    lam_ms_ = cap;
    lam_tok_ = double(policy_.lambda) * lam_ms_;
  }
}

const flyx_stop_policy& ConfidenceStopper::launch_policy(int& retry_width) {
  retry_width = 0;
  if (!(policy_.lambda > 0)) return policy_;
  for (int b = 1; b < policy_.n_buckets; ++b) {
    const float prev = policy_.costs[b - 1], extra = policy_.costs[b] - prev;
    if (retry_ms_[size_t(b)] < std::max(prev, extra)) continue;
    // Charge at launch so two in-flight rounds cannot spend the same time. Even the first unseen
    // position alone should pay if the prefix is likely to survive. The device can still stop early.
    retry_ms_[size_t(b)] = 0;
    const int next = std::clamp(policy_.widths[b - 1], 0, FLYX_MAX_ROWS - 1);
    const float probe = prev + 0.5f * policy_.p_pos[next] / policy_.lambda;
    if (probe >= policy_.costs[b]) continue;
    retry_width = policy_.widths[b];
    trial_ = policy_;
    trial_.costs[b] = probe;
    return trial_;
  }
  return policy_;
}

double ConfidenceStopper::bucket_cost(int width) const {
  if (policy_.n_buckets <= 0) return plain_ms_;
  for (int i = 0; i < policy_.n_buckets; ++i)
    if (policy_.widths[i] == width) return double(policy_.costs[i]);
  return double(policy_.costs[policy_.n_buckets - 1]);
}

void ConfidenceStopper::observe(int width, int accepted, const float* draft_prob, double cost_ms, bool measured_clock,
                                StepRetry retry) {
  // A round of no drafts counts only where a stop may verify none (FLYX_STOP_BLOCK's checkpoint 0): its throughput
  // moves lambda (and checkpoint 0's adaptive bucket cost when timed), and it puts no draft to the test, so neither
  // the acceptance by position nor the head's calibration learns from it (obs is 0).
  if (!ready() || width < 0 || (width == 0 && policy_.widths[0] != 0)) return;
  const bool valid_ms = cost_ms > 0.0 && std::isfinite(cost_ms);
  if (measured_clock && valid_ms) {
    for (int b = 0; b < policy_.n_buckets; ++b) {
      if (policy_.widths[b] == width) {
        const double ref = double(policy_.costs[b]);
        // Only a timed early stop that did exactly the work of its fixed plan can fund a wider try.
        // A block or earlier-prefix stop teaches that plan only at full width, where no wider try exists.
        if (retry.share > 0 && width > 0 && accepted == width && b + 1 < policy_.n_buckets)
          retry_ms_[size_t(b + 1)] += retry.share * std::min(cost_ms, ref);
        // One fast reading may be clipped far above its time. Keep checking while it beats the
        // live throughput and the price still clips it. A failed check must earn another attempt.
        const bool again = retry.share > 0 && retry.width == width && width > 0 && cost_ms * kCostClip < ref &&
                           cost_ms * policy_.lambda < accepted + 1;
        retry_ms_[size_t(b)] = again ? ref : 0.0;
        const double y = ref > 1e-6 ? std::clamp(cost_ms, ref / kCostClip, ref * kCostClip) : cost_ms;
        // Gently decay unobserved buckets so a stale cold-expert spike cannot permanently starve an unselected width.
        for (int j = 0; j < policy_.n_buckets; ++j) {
          if (j != b && cost_n_[size_t(j)] > 0.0) {
            cost_sum_[size_t(j)] *= kIdleDecay;
            cost_n_[size_t(j)] *= kIdleDecay;
          }
        }
        cost_sum_[size_t(b)] = kCostDecay * cost_sum_[size_t(b)] + y;
        cost_n_[size_t(b)] = kCostDecay * cost_n_[size_t(b)] + 1.0;
        if (width > 0) cost_ratio_.observe(y / base_costs_[size_t(b)]);
        refresh_costs();
        break;
      }
    }
  }
  // Renewal-reward throughput E[N] / E[T]: unbiased under positive covariance between round length and token rate.
  const double c = valid_ms ? cost_ms : bucket_cost(width);
  lam_tok_ = kLamDecay * lam_tok_ + double(accepted + 1);
  lam_ms_ = kLamDecay * lam_ms_ + c;
  if (lam_ms_ > 1e-9) policy_.lambda = static_cast<float>(lam_tok_ / lam_ms_);

  const int obs = std::min({accepted + 1, width, FLYX_MAX_ROWS});
  for (int k = 0; k < obs; ++k) {
    const float y = k < accepted ? 1.f : 0.f;
    pos_hits_[size_t(k)] = kPosCountDecay * pos_hits_[size_t(k)] + y;
    pos_trials_[size_t(k)] = kPosCountDecay * pos_trials_[size_t(k)] + 1.f;
    tot_hits_ = kTotCountDecay * tot_hits_ + y;
    tot_trials_ = kTotCountDecay * tot_trials_ + 1.f;
    if (!draft_prob || draft_prob[k] <= 0.f) continue;
    const float p = std::clamp(draft_prob[k], 1e-5f, 1.f - 1e-5f);
    const float lp = std::clamp(std::log(p / (1.f - p)), -6.f, 10.f);
    platt_.observe(lp, y, kHeadLimits);
    policy_.w_bias = platt_.bias();
    policy_.w_logit_p = platt_.slope();
  }
  // Every draft accepted: the next would have been put to the test had the round gone on.  What the positions past the
  // last one showed fades, toward the reply's own rate (refresh_pos_probs), or a few early misses there would keep every
  // later round from trying them again (Inkling-2 Mini + DSpark on structured text: the first 5 drafts accepted for
  // 1,200 rounds on end, the sixth held at the 0.51 of the one stretch that had tested it).
  if (width > 0 && accepted >= width)
    for (size_t k = size_t(width); k < FLYX_MAX_ROWS; ++k) pos_hits_[k] *= kIdleDecay, pos_trials_[k] *= kIdleDecay;
  refresh_pos_probs();
}

}  // namespace flyx
