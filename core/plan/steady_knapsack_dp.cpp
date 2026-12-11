// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#include "core/plan/steady_knapsack_dp.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace flyx::plan {
namespace {

uint64_t align256(uint64_t b) { return (b + 255ull) & ~255ull; }

}  // namespace

double SteadyKnapsackResult::gain_at_bytes(uint64_t vram_bytes) const {
  if (!ok || dp_curve_ms.empty() || step_bytes == 0) return 0.0;
  if (vram_bytes >= capacity_bytes) return dp_curve_ms.back();
  const double pos = double(vram_bytes) / double(step_bytes);
  const int lo = std::clamp(int(std::floor(pos)), 0, buckets);
  const int hi = std::min(lo + 1, buckets);
  const double frac = std::clamp(pos - double(lo), 0.0, 1.0);
  return dp_curve_ms[size_t(lo)] * (1.0 - frac) + dp_curve_ms[size_t(hi)] * frac;
}

double SteadyKnapsackResult::shadow_price_ms_per_byte(uint64_t delta_bytes) const {
  if (!ok || delta_bytes == 0 || capacity_bytes == 0) return 0.0;
  const uint64_t eff_delta = std::min(delta_bytes, capacity_bytes);
  const double g_full = gain_at_bytes(capacity_bytes);
  const double g_less = gain_at_bytes(capacity_bytes - eff_delta);
  return std::max(0.0, g_full - g_less) / double(eff_delta);
}

std::vector<double> compute_moe_expected_latency_curve(const MoeLayerCurveInput& layer, int decode_rows,
                                                       const HardwareSpeeds& speeds) {
  const size_t n = layer.object_ids.size();
  std::vector<double> f(n + 1, 0.0);
  if (n == 0) return f;

  const int R = std::max(decode_rows, 1);
  const int K = std::max(layer.top_k, 1);
  const double visits = double(std::max(layer.visits, 1));
  const double hbm_rate = std::max(speeds.gpu_hbm_bytes_per_ms, 1e-6);
  const double gemm_rate = std::max(speeds.effective_flops_per_ms(R), 1e-6);
  const double total_routes = double(R * K);

  // Normalize probabilities cleanly in case prior weights had minor rounding slack.
  double p_sum = 0.0;
  for (double p : layer.object_prob) p_sum += std::max(0.0, p);
  const double inv_p = (p_sum > 1e-12) ? (1.0 / p_sum) : (1.0 / double(n));

  // Precompute per-object single-token hit probability q_j = min(1, K * p_j) (for multi-expert groups of count g_j,
  // per-expert prob is p_j / g_j), expected distinct experts touched E[d_j] = g_j * (1 - (1 - q_e)^R),
  // expected distinct bytes touched, and log(1 - q_e)^R for exact P(D_cold == 0).
  std::vector<double> exp_distinct_experts(n, 0.0);
  std::vector<double> exp_distinct_bytes(n, 0.0);
  std::vector<double> norm_prob(n, 0.0);
  std::vector<double> log_miss_zero(n, 0.0);  // log P(object j is NOT touched by any of the R rows)

  for (size_t j = 0; j < n; ++j) {
    const double pj = (p_sum > 1e-12) ? (std::max(0.0, layer.object_prob[j]) * inv_p) : inv_p;
    norm_prob[j] = pj;
    const int g = std::max(j < layer.object_expert_count.size() ? layer.object_expert_count[j] : 1, 1);
    const double p_single_exp = std::clamp(pj / double(g), 0.0, 0.999999);
    // Exact independent-draw miss probability across R rows x top_k routes: strictly monotone in p_single_exp
    // (equals p_single_exp when R*K == 1; never saturates into a flat clamp plateau when K * p_single_exp > 1).
    const double prob_not_touched_1exp = std::pow(1.0 - p_single_exp, double(R * K));
    const double touch_frac = 1.0 - prob_not_touched_1exp;
    exp_distinct_experts[j] = double(g) * touch_frac;
    exp_distinct_bytes[j] = double(layer.object_bytes[j]) * touch_frac;
    log_miss_zero[j] = double(g) * std::log(std::max(prob_not_touched_1exp, 1e-300));
  }

  // Prefix sums for hot [0..m-1] and suffix sums for cold [m..n-1] so the full curve evaluates in O(N).
  std::vector<double> pref_prob(n + 1, 0.0);
  std::vector<double> pref_bytes(n + 1, 0.0);
  for (size_t j = 0; j < n; ++j) {
    pref_prob[j + 1] = pref_prob[j] + norm_prob[j];
    pref_bytes[j + 1] = pref_bytes[j] + exp_distinct_bytes[j];
  }
  std::vector<double> suff_prob(n + 1, 0.0);
  std::vector<double> suff_exp(n + 1, 0.0);
  std::vector<double> suff_bytes(n + 1, 0.0);
  std::vector<double> suff_log_p0(n + 1, 0.0);
  for (size_t j = n; j-- > 0;) {
    suff_prob[j] = suff_prob[j + 1] + norm_prob[j];
    suff_exp[j] = suff_exp[j + 1] + exp_distinct_experts[j];
    suff_bytes[j] = suff_bytes[j + 1] + exp_distinct_bytes[j];
    suff_log_p0[j] = suff_log_p0[j + 1] + log_miss_zero[j];
  }

  // Evaluate exact 2-regime expectation f_l(m) for every prefix m in [0..n]:
  //   - All-hit regime (prob P0): zero cold misses -> pure GPU hot HBM/compute, ZERO gather/PCIe cliff.
  //   - Cold-miss regime (prob 1 - P0): conditional expected cold count E[D_cold | D_cold > 0] = E[D_cold] / (1 - P0)
  //     priced through HardwareSpeeds::price_cold_moe_ms() (automatically capturing Gather fixed-overhead cliff!).
  for (size_t m = 0; m <= n; ++m) {
    const double p_hot = std::clamp(pref_prob[m], 0.0, 1.0);
    const double p_cold = std::clamp(suff_prob[m], 0.0, 1.0);
    const double hot_routes = total_routes * p_hot;
    const double hot_flops = hot_routes * layer.flops_per_route;
    const double hot_bytes = pref_bytes[m];
    const double hot_gpu_ms = std::max(hot_bytes / hbm_rate, hot_flops / gemm_rate);

    if (m == n || suff_bytes[m] <= 0.0) {
      f[m] = visits * hot_gpu_ms;
      continue;
    }

    const double p0 = std::clamp(std::exp(std::max(suff_log_p0[m], -700.0)), 0.0, 1.0);
    const double p_miss = std::max(0.0, 1.0 - p0);
    if (p_miss <= 1e-12) {
      f[m] = visits * hot_gpu_ms;
      continue;
    }

    // Conditional expectations given at least 1 cold miss occurred in this visit.
    const double cond_cold_bytes = suff_bytes[m] / p_miss;
    const double cond_cold_experts = suff_exp[m] / p_miss;
    const double cond_cold_routes = (total_routes * p_cold) / p_miss;
    const double cond_cold_flops = cond_cold_routes * layer.flops_per_route;
    const uint64_t handoff_bytes =
        (layer.hidden > 0) ? uint64_t(std::llround(2.0 * std::min(double(R), cond_cold_routes) * double(layer.hidden) * 2.0))
                           : 4096ull;

    const ColdMoeCost cold_cost = speeds.price_cold_moe_ms(
        R, hot_gpu_ms, cond_cold_bytes, cond_cold_flops, cond_cold_experts, handoff_bytes, layer.allow_cpu_compute,
        layer.force_cpu_compute);
    // When m == n (all-resident), no cold-path kernel launches at all; when a cold miss occurs (prob p_miss),
    // the cold-expert path pays its real per-visit kernel/routing overhead on top of hot MoE.
    const double visit_ms = p0 * hot_gpu_ms + p_miss * cold_cost.best_ms;
    f[m] = visits * visit_ms;
  }
  return f;
}

KnapsackGroup build_moe_knapsack_group(const MoeLayerCurveInput& layer, int decode_rows, const HardwareSpeeds& speeds,
                                       int max_choices) {
  KnapsackGroup grp;
  grp.tag = layer.physical_layer;
  grp.is_moe = true;
  grp.object_ids = layer.object_ids;
  grp.object_bytes = layer.object_bytes;
  const size_t n = layer.object_ids.size();
  if (n == 0) return grp;

  const std::vector<double> f = compute_moe_expected_latency_curve(layer, decode_rows, speeds);
  const double f0 = f[0];
  grp.full_gain_curve.resize(n + 1, 0.0);
  std::vector<uint64_t> prefix_bytes(n + 1, 0);
  for (size_t m = 0; m <= n; ++m) {
    grp.full_gain_curve[m] = std::max(0.0, f0 - f[m]);
    if (m > 0) prefix_bytes[m] = align256(prefix_bytes[m - 1]) + layer.object_bytes[m - 1];
  }

  // Select up to `max_choices` prefix counts (always including 0 and n so the all-resident cliff is always exact).
  const size_t cap_choices = size_t(std::max(max_choices, 2));
  if (n + 1 <= cap_choices) {
    grp.choices.reserve(n + 1);
    for (size_t m = 0; m <= n; ++m) {
      grp.choices.push_back({int(m), prefix_bytes[m], grp.full_gain_curve[m]});
    }
  } else {
    std::vector<size_t> picks;
    picks.reserve(cap_choices + 2);
    picks.push_back(0);
    for (size_t k = 1; k + 1 < cap_choices; ++k) {
      const size_t m = (k * n) / (cap_choices - 1);
      if (m > picks.back() && m < n) picks.push_back(m);
    }
    picks.push_back(n);
    grp.choices.reserve(picks.size());
    for (size_t m : picks) {
      grp.choices.push_back({int(m), prefix_bytes[m], grp.full_gain_curve[m]});
    }
  }
  return grp;
}

KnapsackGroup build_binary_knapsack_group(int tag, std::vector<int> object_ids, std::vector<uint64_t> object_bytes,
                                          double gain_ms) {
  KnapsackGroup grp;
  grp.tag = tag;
  grp.is_moe = false;
  grp.object_ids = std::move(object_ids);
  grp.object_bytes = std::move(object_bytes);
  uint64_t total_b = 0;
  for (uint64_t b : grp.object_bytes) total_b = align256(total_b) + b;
  const double g = std::max(0.0, gain_ms);
  grp.choices.push_back({0, 0, 0.0});
  if (!grp.object_ids.empty() && total_b > 0) {
    grp.choices.push_back({int(grp.object_ids.size()), total_b, g});
  }
  return grp;
}

SteadyKnapsackResult solve_steady_knapsack_dp(const std::vector<KnapsackGroup>& groups, uint64_t capacity_bytes,
                                              int max_buckets) {
  SteadyKnapsackResult res;
  res.ok = true;
  res.capacity_bytes = capacity_bytes;
  res.chosen_prefix.assign(groups.size(), 0);
  if (groups.empty() || capacity_bytes == 0) {
    res.buckets = 0;
    res.step_bytes = 1;
    res.dp_curve_ms = {0.0};
    return res;
  }

  // Fast path: if every group's full choice fits simultaneously, promote everything directly with zero discretization.
  uint64_t all_bytes = 0;
  double all_gain = 0.0;
  for (const auto& g : groups) {
    if (!g.choices.empty()) {
      all_bytes = align256(all_bytes) + g.choices.back().bytes;
      all_gain += g.choices.back().gain_ms;
    }
  }

  const int B = std::clamp(max_buckets, 16, 1024);
  const uint64_t step = std::max<uint64_t>(256ull, (capacity_bytes + uint64_t(B) - 1) / uint64_t(B));
  const int n_buckets = int(capacity_bytes / step);
  res.step_bytes = step;
  res.buckets = n_buckets;

  if (all_bytes <= capacity_bytes) {
    for (size_t i = 0; i < groups.size(); ++i) {
      if (!groups[i].choices.empty()) res.chosen_prefix[i] = groups[i].choices.back().prefix_count;
    }
    res.total_gain_ms = all_gain;
    // Still compute the DP curve only if needed for shadow prices; actually running the tiny DP (<0.3ms) gives exact
    // dp_curve_ms at every capacity point [0..B] even when all weights fit (e.g., to price KV vs experts)!
  }

  const size_t G = groups.size();
  const size_t W = size_t(n_buckets + 1);
  constexpr double kNegInf = -1e30;
  std::vector<double> dp(W, 0.0);
  std::vector<double> next_dp(W, kNegInf);
  // Store chosen choice index per (group, bucket) for O(G) backtracking.
  std::vector<int16_t> pick(G * W, int16_t(0));

  for (size_t gi = 0; gi < G; ++gi) {
    const auto& grp = groups[gi];
    std::fill(next_dp.begin(), next_dp.end(), kNegInf);
    for (size_t ci = 0; ci < grp.choices.size(); ++ci) {
      const auto& ch = grp.choices[ci];
      // Round choice bytes UP to whole DP buckets so DP solutions never exceed `capacity_bytes`.
      const uint64_t cost_b_u64 = (ch.bytes == 0) ? 0ull : ((ch.bytes + step - 1) / step);
      if (cost_b_u64 > uint64_t(n_buckets)) continue;
      const int cb = int(cost_b_u64);
      const double gain = ch.gain_ms;
      for (int b = cb; b <= n_buckets; ++b) {
        const double cand = dp[size_t(b - cb)] + gain;
        if (cand > next_dp[size_t(b)] + 1e-12) {
          next_dp[size_t(b)] = cand;
          pick[gi * W + size_t(b)] = int16_t(ci);
        }
      }
    }
    // Monotone prefix max so dp[b] is always the best gain achievable using <= b buckets.
    for (int b = 1; b <= n_buckets; ++b) {
      if (next_dp[size_t(b - 1)] > next_dp[size_t(b)]) {
        next_dp[size_t(b)] = next_dp[size_t(b - 1)];
        pick[gi * W + size_t(b)] = int16_t(-1);  // sentinel: follow b-1
      }
    }
    dp.swap(next_dp);
  }

  res.dp_curve_ms = dp;

  if (all_bytes <= capacity_bytes) {
    return res;
  }

  // Backtrack optimal choice at b = n_buckets.
  int cur_b = n_buckets;
  uint64_t used_bytes = 0;
  for (size_t gi = G; gi-- > 0;) {
    while (cur_b > 0 && pick[gi * W + size_t(cur_b)] < 0) --cur_b;
    const int ci = std::clamp<int>(pick[gi * W + size_t(cur_b)], 0, int(groups[gi].choices.size()) - 1);
    const auto& ch = groups[gi].choices[size_t(ci)];
    res.chosen_prefix[gi] = ch.prefix_count;
    used_bytes = align256(used_bytes) + ch.bytes;
    const int cb = (ch.bytes == 0) ? 0 : int((ch.bytes + step - 1) / step);
    cur_b = std::max(0, cur_b - cb);
  }

  // Exact sub-bucket residual polish: greedily pack any remaining VRAM (< step_bytes per group) by marginal
  // delta_gain / delta_bytes so zero usable VRAM is left behind due to DP discretization!
  for (;;) {
    int best_gi = -1;
    int best_next_m = -1;
    uint64_t best_add_bytes = 0;
    double best_density = -1.0;

    for (size_t gi = 0; gi < G; ++gi) {
      const auto& grp = groups[gi];
      const int cur_m = res.chosen_prefix[gi];
      const int max_m = int(grp.object_ids.size());
      if (cur_m >= max_m) continue;

      if (grp.is_moe && grp.full_gain_curve.size() == size_t(max_m + 1)) {
        const uint64_t add_b = grp.object_bytes[size_t(cur_m)];
        const uint64_t next_used = align256(used_bytes) + add_b;
        if (next_used > capacity_bytes) continue;
        const double dg = std::max(0.0, grp.full_gain_curve[size_t(cur_m + 1)] - grp.full_gain_curve[size_t(cur_m)]);
        const double dens = (add_b > 0) ? (dg / double(add_b)) : 0.0;
        if (dens > best_density) {
          best_density = dens;
          best_gi = int(gi);
          best_next_m = cur_m + 1;
          best_add_bytes = add_b;
        }
      } else if (!grp.is_moe && cur_m == 0 && grp.choices.size() >= 2) {
        const uint64_t add_b = grp.choices[1].bytes;
        const uint64_t next_used = align256(used_bytes) + add_b;
        if (next_used > capacity_bytes) continue;
        const double dg = grp.choices[1].gain_ms;
        const double dens = (add_b > 0) ? (dg / double(add_b)) : 0.0;
        if (dens > best_density) {
          best_density = dens;
          best_gi = int(gi);
          best_next_m = grp.choices[1].prefix_count;
          best_add_bytes = add_b;
        }
      }
    }
    if (best_gi < 0) break;
    res.chosen_prefix[size_t(best_gi)] = best_next_m;
    used_bytes = align256(used_bytes) + best_add_bytes;
  }

  // Recompute exact total gain after residual polish.
  double polished_gain = 0.0;
  for (size_t gi = 0; gi < G; ++gi) {
    const auto& grp = groups[gi];
    const int m = res.chosen_prefix[gi];
    if (grp.is_moe && size_t(m) < grp.full_gain_curve.size()) {
      polished_gain += grp.full_gain_curve[size_t(m)];
    } else if (!grp.is_moe && m > 0 && grp.choices.size() >= 2) {
      polished_gain += grp.choices[1].gain_ms;
    }
  }
  res.total_gain_ms = polished_gain;
  return res;
}

}  // namespace flyx::plan
