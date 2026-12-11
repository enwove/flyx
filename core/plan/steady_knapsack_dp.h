// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unified Multiple-Choice Knapsack DP for steady-state 2D decode residency (P11/P12, M1/M6).
//
// Pure C++ in core/plan: evaluates exact per-layer probabilistic expected decode latency
//   f_l(m) = visits_l * [ P0(m,R) * T_all_hit(m) + (1 - P0(m,R)) * T_cold_moe(E[D_cold|D_cold>0], ...) ]
// over non-uniform expert routing probabilities (prior + online heat), then solves a 1D Multiple-Choice Knapsack
// unifying ALL movable objects (dense, head, drafter, embed, MoE expert prefixes, and optional global KV) in < 1 ms.
// Exposes the exact DP dual shadow price lambda(V) = (DP(V) - DP(V - dV)) / dV to drive Exact <-> Strata KV switching.
#pragma once

#include <cstdint>
#include <vector>

#include "core/plan/hardware_speeds.h"

namespace flyx::plan {

// Exact probabilistic MoE layer curve input (experts MUST be pre-sorted hottest-first).
struct MoeLayerCurveInput {
  int physical_layer = -1;
  int visits = 1;
  int top_k = 1;
  int hidden = 0;
  double flops_per_route = 0.0;          // 6 * hidden * moe_inter (0 if unknown)
  bool allow_cpu_compute = false;
  bool force_cpu_compute = false;
  // Sorted hottest-first: one entry per movable expert_group object in this physical layer.
  std::vector<int> object_ids;
  std::vector<uint64_t> object_bytes;
  std::vector<double> object_prob;       // normalized routing probability share summing to ~1.0 across layer
  std::vector<int> object_expert_count;  // experts per object (1 in leaf mode, G in grouped mode)
};

// One discrete choice within a Multiple-Choice Knapsack group.
struct KnapsackChoice {
  int prefix_count = 0;      // number of leading objects in group.object_ids promoted to Keep::resident
  uint64_t bytes = 0;        // cumulative VRAM bytes for this prefix (256B-aligned packed pool)
  double gain_ms = 0.0;      // round-time latency saved (ms) relative to prefix_count == 0
};

// Unified item group competing in the Multiple-Choice Knapsack DP:
// - 0/1 objects (dense_weights, head_weights, drafter_weights, embed_weights, optional global kv_exact) have 2 choices
//   (prefix_count = 0 or object_ids.size()).
// - MoE layers have |M| <= 40 prefix choices (always including 0 and full all-resident prefix to capture Gather cliffs).
struct KnapsackGroup {
  int tag = -1;                         // caller-defined id (e.g., physical_layer for MoE or object id for 0/1)
  bool is_moe = false;
  std::vector<int> object_ids;          // ordered hottest-first (for MoE) or singleton/visit batch (for 0/1)
  std::vector<uint64_t> object_bytes;   // per-object bytes (parallel to object_ids)
  std::vector<double> full_gain_curve;  // optional per-prefix gain_ms[0..N] for fine-grain sub-bucket polish
  std::vector<KnapsackChoice> choices;
};

struct SteadyKnapsackResult {
  bool ok = false;
  uint64_t capacity_bytes = 0;
  uint64_t step_bytes = 1;
  int buckets = 0;
  double total_gain_ms = 0.0;
  std::vector<int> chosen_prefix;   // chosen prefix_count per input group (after DP + residual polish)
  std::vector<double> dp_curve_ms;  // DP[N][b] for b in [0..buckets] (enables O(1) dual shadow price queries)

  // Query optimal DP gain (ms/round) at an arbitrary VRAM capacity `vram_bytes` via linear interpolation on dp_curve_ms.
  double gain_at_bytes(uint64_t vram_bytes) const;

  // Dual shadow price lambda(V) = (DP(V) - DP(V - delta_bytes)) / delta_bytes (ms saved per byte of VRAM).
  double shadow_price_ms_per_byte(uint64_t delta_bytes) const;
};

// Compute exact expected per-round latency f_l(m) (ms) for m in [0..N] hottest objects resident on GPU,
// using exact per-expert miss probabilities (Poisson/coupon-collector expectation + all-hit cliff probability P0)
// priced through HardwareSpeeds::price_cold_moe_ms().
std::vector<double> compute_moe_expected_latency_curve(const MoeLayerCurveInput& layer, int decode_rows,
                                                       const HardwareSpeeds& speeds);

// Build a KnapsackGroup for an MoE layer from its exact probabilistic curve, preserving prefix 0, full residency N
// (all-resident Gather cliff), and up to `max_choices` curve points.
KnapsackGroup build_moe_knapsack_group(const MoeLayerCurveInput& layer, int decode_rows, const HardwareSpeeds& speeds,
                                       int max_choices = 36);

// Build a 0/1 KnapsackGroup for a non-MoE object (or visit batch) with exact per-round latency saving.
KnapsackGroup build_binary_knapsack_group(int tag, std::vector<int> object_ids, std::vector<uint64_t> object_bytes,
                                          double gain_ms);

// Solve the 1D Multiple-Choice Knapsack DP over `groups` under `capacity_bytes`, followed by exact sub-bucket
// residual polish so leftover VRAM (< step_bytes) is never wasted.
SteadyKnapsackResult solve_steady_knapsack_dp(const std::vector<KnapsackGroup>& groups, uint64_t capacity_bytes,
                                              int max_buckets = 512);

}  // namespace flyx::plan
