// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Temporary expert residency loans during prefill: when cold MoE experts are mapped in host memory, every prefill
// pass reads nearly every cold expert over the link once.  Temporarily lending the coldest resident expert pages back
// to host memory frees GPU memory for a wider temporary prefill workspace, cutting pass count; once prefill finishes
// (or before another session is admitted), the workspace is freed and the lent expert pages are returned to the GPU.
//
// Cost model (all terms in ms; every rate measured on the load, none assumed):
//   base_ms  = sum over base passes of [link bytes / link rate + streamed bytes / link rate + C(rows)]
//   loan_ms  = the same over the wide passes, at the lent split
//            + pages_ms(lend bytes, shrink) x switch_scale + pages_ms(lend bytes, grow) x switch_scale
//            + workspace alloc(ws bytes) + workspace free(ws bytes)
// The link rate is flyx_backend_api::link_rate's.  A residency change's pages are priced as the request plans' moves
// are (core/plan/request_plan.h: LinkModel), each way apart (the load's seed times shrink and grow separately) and
// scaled by what residency changes took against that price (switch_scale, the recent moves' and loans' lower median).
// The temporary workspace's allocation (lower) and free (plan_free) are each a line in its bytes fitted to timed
// temporary plans (two at load, then each loan's own): WorkspaceCost; without it no loan is priced.  C(rows) is the
// load's measured PassCompute curve (core/plan/pass_width.h).
// Candidate widths are every multiple of the pass grid's step (lcm of the load's pass and the backend's alignment: a
// loan's passes join whole base passes, numerics.md: K) above the base, up to the smaller of the backend's and the
// session's cap (seq_limits) and the prompt.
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

// fixed + bytes x per_byte, in ms.
struct CostLine {
  double fixed_ms = 0, ms_per_byte = 0;
  double at(double bytes) const { return fixed_ms + bytes * ms_per_byte; }
};
// Least squares through (bytes, ms) points with neither term below zero: a negative slope gives the points' mean, a
// negative intercept the line through the origin; one point, the line through the origin and it.
CostLine fit_cost_line(const std::vector<std::pair<double, double>>& points);

// A temporary plan's own prefill workspace: allocated and zeroed by lower (flyx_program::temporary), freed by
// plan_free.  measured false: never timed (no loan is priced).
struct WorkspaceCost {
  bool measured = false;
  CostLine alloc, free;
  double ms(uint64_t bytes) const { return measured ? alloc.at(double(bytes)) + free.at(double(bytes)) : 0.0; }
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
  int max_rows = 0;         // the widest pass: the backend's max_prefill_rows and the session's seq_limits
  uint64_t free_vram = 0;   // free device memory available before lending experts
  uint64_t host_free = 0;   // free host memory headroom for temporarily offloaded experts
  LinkModel link;           // the link's rate and residency changes' prices (the request plans')
  WorkspaceCost workspace;  // the temporary workspace's allocation and free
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

// A loan's residency changes priced as the request plans' moves: `bytes` lent (shrink) and returned (grow), each at
// its way's measured rate and fixed time, scaled by link.switch_scale.
double loan_lend_ms(uint64_t bytes, const LinkModel& link);
double loan_return_ms(uint64_t bytes, const LinkModel& link);
// The widths a loan considers: every multiple of lcm(base_chunk, align) above base_chunk, up to the smaller of
// max_rows and the prompt's `rem` rows rounded up to the step.
std::vector<int> loan_widths(int rem, int base_chunk, int align, int max_rows);

// Choose whether to take a temporary expert loan for prefilling [from, to), and if so at what pass width and expert
// residency.
LoanChoice plan_prefill_loan(const LoanRequest& req);

}  // namespace flyx::plan
