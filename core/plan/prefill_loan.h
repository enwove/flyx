// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Temporary expert residency loans during prefill: when cold MoE experts are mapped in host memory, every prefill
// pass reads nearly every cold expert over the link once.  Temporarily lending the coldest resident expert pages back
// to host memory frees GPU memory for a wider temporary prefill workspace, cutting pass count; once prefill finishes
// (or before another session is admitted), the workspace is freed and the lent expert pages are returned to the GPU.
//
// Cost model (all terms in ms):
//   base_ms       = prefill_link_bytes(base_chunk, base_point) / link_rate + streamed_ms(base_chunk) + C(base_chunk)
//   loan_ms       = prefill_link_bytes(W, loan_point) / link_rate + streamed_ms(W) + C(W)
//                 + lend_ms(lend_bytes) + return_ms(lend_bytes) + alloc_free_ms(ws_bytes)
// Lend (shrink, GPU -> host) and return (grow, host -> GPU) are priced with separate measured rates and fixed
// overheads rather than assuming symmetry.  The temporary workspace's allocation and free overheads are included.
// Per-pass compute time C(rows) uses the load-time measured PassCompute curve (core/plan/pass_width.h) rather than
// estimating compute separately.
// A loan is taken only when total loan_ms beats base_ms by at least kJointTie; within kJointTie of the cheapest
// candidate, the planner prefers keeping more resident experts (lending less) and allocating less workspace.
// Expert residency and pass width (> FLYX_MAX_ROWS) change no token on the mapped path (numerics.md: K, Gate 4).
#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/plan/joint_fit.h"
#include "core/plan/pass_width.h"
#include "core/plan/request_plan.h"

namespace flyx::plan {

// Measured rates and fixed overheads for a temporary prefill loan (0: fall back to link_bytes_per_ms or
// kDefaultLinkBytesPerMs for transfer rates, 0 ms for unmeasured fixed overheads).
struct LoanRates {
  double link_bytes_per_ms = 0;    // host-to-device prefill read rate (flyx_backend_api::link_rate)
  double lend_bytes_per_ms = 0;    // measured GPU -> host expert shrink rate (bytes/ms)
  double lend_fixed_ms = 0;        // measured fixed overhead per shrink call (ms)
  double return_bytes_per_ms = 0;  // measured host -> GPU expert grow rate (bytes/ms)
  double return_fixed_ms = 0;      // measured fixed overhead per grow call (ms)
  double alloc_bytes_per_ms = 0;   // measured temporary wide workspace alloc+zero rate (bytes/ms)
  double alloc_fixed_ms = 0;       // measured fixed overhead of lowering a temporary wide plan (ms)
  double free_ms = 0;              // measured wall time of freeing a temporary wide plan (ms)
};

// One evaluated candidate width for a prefill loan.
struct LoanCandidate {
  int rows = 0;             // temporary wide prefill pass width (rows)
  int experts = 0;          // resident experts per layer kept during prefill (<= base_point.experts)
  uint64_t lend_bytes = 0;  // device weight bytes temporarily lent to host memory
  uint64_t host_bytes = 0;  // additional pinned host RAM bytes needed for lent experts
  uint64_t ws_bytes = 0;    // temporary wide workspace device bytes allocated alongside the base workspace
  double prefill_ms = 0;    // predicted prefill link (+ measured PassCompute) time at (rows, experts)
  double lend_ms = 0;       // predicted time to shrink experts to `experts`
  double return_ms = 0;     // predicted time to restore experts to base_point.experts
  double alloc_free_ms = 0; // predicted time to lower and free the temporary wide plan
  double total_ms = 0;      // prefill_ms + lend_ms + return_ms + alloc_free_ms
};

// Inputs describing a single prefill [from, to) considering a temporary expert loan.
struct LoanRequest {
  JointShape shape;
  PlanPoint base_point;     // current resident experts and session K/V placement
  int from = 0;             // reused prefix length
  int to = 0;               // prompt length
  int base_chunk = 0;       // current prefill pass width (multiple of align)
  int align = 1;            // backend prefill alignment
  int max_rows = 0;         // backend-reported maximum prefill pass width (e.g. max_prefill_rows)
  uint64_t free_vram = 0;   // free device memory available before lending experts
  uint64_t host_free = 0;   // free host memory headroom for temporarily offloaded experts
  LoanRates rates;
  // Estimated {device_weight_bytes, host_weight_bytes} at `experts` resident experts per layer.
  std::function<std::optional<std::pair<uint64_t, uint64_t>>(int experts)> weights_at;
  // Estimated temporary wide workspace device bytes for a loan plan of `rows` rows.
  std::function<uint64_t(int rows)> workspace_at;
  // Load-time measured per-pass compute curve C(rows) (core/plan/pass_width.h; nullptr or empty: link-only pricing).
  const PassCompute* pass_compute = nullptr;
  // Optional per-pass streamed dense-layer bytes (when dense layers are offloaded to host memory).
  double streamed_bytes = 0;
};

// Decision returned by plan_prefill_loan().
struct LoanChoice {
  bool go = false;
  int rows = 0;             // chosen temporary pass width
  int experts = 0;          // chosen resident experts per layer during prefill
  uint64_t lend_bytes = 0;
  uint64_t ws_bytes = 0;
  double base_ms = 0;       // predicted prefill time on base_chunk without a loan
  double loan_ms = 0;       // predicted total time (prefill + lend + return + alloc/free) for chosen candidate
  double gain_ms = 0;       // base_ms - loan_ms
  std::string why;
  // Beneficial feasible candidates ordered with the chosen winner first, followed by narrower/higher-expert fallbacks
  // for OOM backoff when lowering the temporary wide plan.
  std::vector<LoanCandidate> candidates;
};

// Individual cost terms (exposed for unit tests and telemetry).
double loan_lend_ms(uint64_t bytes, const LoanRates& rates);
double loan_return_ms(uint64_t bytes, const LoanRates& rates);
double loan_alloc_free_ms(uint64_t ws_bytes, const LoanRates& rates);

// Choose whether to take a temporary expert loan for prefilling [from, to), and if so at what pass width and expert
// residency.
LoanChoice plan_prefill_loan(const LoanRequest& req);

}  // namespace flyx::plan
