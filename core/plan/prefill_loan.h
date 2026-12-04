// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Temporary expert residency loans during prefill: when cold MoE experts are mapped in host memory, every prefill
// pass reads nearly every cold expert over the link once.  Temporarily lending the coldest resident expert pages back
// to host memory frees GPU memory for a wider temporary prefill workspace, cutting pass count; once prefill finishes
// (or before another session is admitted), the workspace is freed and the lent expert pages are returned to the GPU.
//
// Cost model (all terms in ms; every time measured on the load or on the requests since, none assumed):
//   a pass's time  from measured prompt passes (PassTimes): each pass timed from position 0 at some width and split
//                  (the load's probe, time_loan_passes, and the fresh prompts' first passes since), against the link
//                  time of the cold experts its rows read at that split and the streamed layers (round_cold_bytes at
//                  the link's rate).  A pass's copies overlap its compute (the mapped path stages a projection's cold
//                  experts while the one before computes), so more link time adds at most itself to a measured pass
//                  and less takes off at most itself, and a pass of more rows takes no less (PassPrice).
//   base_ms  = sum over base passes of the least time the measured passes allow at the base split (lower bound)
//   loan_ms  = sum over the wide passes of the most time they allow at the lent split (upper bound from the next
//              measured width at or above the pass's width, none past the widest measured)
//            + pages_ms(lend bytes, shrink) x switch_scale + pages_ms(lend bytes, grow) x switch_scale
//            + workspace alloc(ws bytes) + workspace free(ws bytes)
// A loan is taken only where it wins under every pass time the measurements leave possible, with no margin beyond
// kJointTie.  Each width's samples price it by their lower median, as switch_scale follows the moves' (a request's
// first pass from position 0 joins the load's, the last kRecentPasses kept).  A pass's K/V reads past position 0
// (host memory) add to its link time; its attention over the positions before it is left out: it costs every width
// about alike (each prompt position attends to those before it once), the wider a little less (a pass's own rows,
// already in a timed pass), so leaving it out errs against a loan.
// The link rate is flyx_backend_api::link_rate's.  A residency change's pages are priced as the request plans' moves
// are (core/plan/request_plan.h: LinkModel), each way apart (the load's seed times shrink and grow separately) and
// scaled by what residency changes took against that price (switch_scale, the recent moves' and loans' lower median).
// The temporary workspace's allocation (lower) and free (plan_free) are each a line in its bytes fitted to timed
// temporary plans (the load's probe lowers them as a loan does, then each loan's own): WorkspaceCost; without it no
// loan is priced.
// Candidate widths are every multiple of the pass grid's step (lcm of the load's pass and the backend's alignment: a
// loan's passes join whole base passes, numerics.md: K) above the base, up to the smaller of the backend's and the
// session's cap (seq_limits) and the prompt; a width past the widest measured pass is not priced.
// A loan is taken only when total loan_ms beats base_ms by at least kJointTie; within kJointTie of the cheapest
// candidate, the planner prefers keeping more resident experts (lending less) and allocating less workspace.
// Expert residency and pass width (> FLYX_MAX_ROWS) change no token on the mapped path (numerics.md: K, Gate 4).
#pragma once

#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "core/plan/joint_fit.h"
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

// A prompt pass timed from position 0: `rows` rows at `experts` resident experts a layer, `ms` from its submission
// until the device finished it.
struct PassSample {
  int rows = 0, experts = 0;
  double ms = 0;
};

// The recent requests' passes a width keeps beside the load's (their lower median prices it, as switch_scale's).
constexpr size_t kRecentPasses = 8;

// The measured prompt passes a loan is priced by, by width: the load's (time_loan_passes) and the recent requests'.
struct PassTimes {
  std::map<int, std::vector<PassSample>> load;
  std::map<int, std::deque<PassSample>> recent;  // newest last, at most kRecentPasses a width
  void add(const PassSample& s, bool at_load);
  bool empty() const { return load.empty() && recent.empty(); }
  std::vector<int> widths() const;             // ascending
  std::vector<PassSample> at(int rows) const;  // the load's, then the recent ones
};

// Bounds on a prompt pass's time from the measured passes (PassTimes), at `experts` resident experts a layer with
// `extra_ms` more link time than a pass from position 0 reads (its K/V in host memory).  link_ms(rows, experts): the
// link time of a pass from position 0 (the cold experts its rows read, the streamed layers).
class PassPrice {
 public:
  PassPrice(const PassTimes& times, std::function<double(int rows, int experts)> link_ms)
      : times_(times), link_(std::move(link_ms)), widths_(times.widths()) {}
  // The least time the samples at a measured width allow (their lower median): no less than the link's, and no less
  // than a sample's time less the link time more resident experts spare it (copies overlap compute: taking a copy off
  // saves at most itself).
  double lower_at(int width, int experts, double extra_ms) const;
  // The most: a sample's time plus the link time it did not read (adding a copy costs at most itself).
  double upper_at(int width, int experts, double extra_ms) const;
  // Any rows: the lower bound at the widest measured width at or below them (more rows take no less), the link's
  // alone below the narrowest.
  double lower(int rows, int experts, double extra_ms) const;
  // Any rows up to the widest measured: the upper bound at the smallest measured width at or above them
  // (more rows take no less), at least the link's own.  nullopt past the widest measured.
  std::optional<double> upper(int rows, int experts, double extra_ms) const;
  int widest() const { return widths_.empty() ? 0 : widths_.back(); }

 private:
  const PassTimes& times_;
  std::function<double(int, int)> link_;
  std::vector<int> widths_;
};

// One evaluated candidate width for a prefill loan.
struct LoanCandidate {
  int rows = 0;             // temporary wide prefill pass width (rows)
  int experts = 0;          // resident experts per layer kept during prefill (<= base_point.experts)
  uint64_t lend_bytes = 0;  // device weight bytes temporarily lent to host memory
  uint64_t host_bytes = 0;  // additional pinned host RAM bytes needed for lent experts
  uint64_t ws_bytes = 0;    // temporary wide workspace device bytes allocated alongside the base workspace
  double prefill_ms = 0;    // the most time its passes take at (rows, experts) (PassPrice::upper)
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
  // The measured prompt passes (nullptr or empty: no loan is priced).
  const PassTimes* pass_times = nullptr;
  // Per-pass streamed dense-layer bytes (when dense layers are offloaded to host memory).
  double streamed_bytes = 0;
};

// Decision returned by plan_prefill_loan().
struct LoanChoice {
  bool go = false;
  int rows = 0;             // chosen temporary pass width
  int experts = 0;          // chosen resident experts per layer during prefill
  uint64_t lend_bytes = 0;
  uint64_t ws_bytes = 0;
  double base_ms = 0;       // the least time the base passes take without a loan (PassPrice::lower)
  double loan_ms = 0;       // predicted total time (prefill + lend + return + alloc/free) for chosen candidate
  double gain_ms = 0;       // base_ms - loan_ms
  std::string why;
  // Beneficial feasible candidates ordered with the chosen winner first, followed by narrower/higher-expert fallbacks
  // for OOM backoff when lowering the temporary wide plan.
  std::vector<LoanCandidate> candidates;
};

// The fewest resident experts a layer, at most `base`, that weights_at estimates ({device, host} weight bytes at a
// count): a lend goes no deeper.  The estimates stop below some count where the backend could not keep the cold
// experts where the load keeps them (Windows' pinned host budget holds the host pages of only so many: Qwen4-35B-A3B
// UD-IQ4_XS on 16 GB + 31 GB maps 89 cold experts a layer, not 256), and are taken to hold at every count above it.
// nullopt where `base` itself has none.
std::optional<int> lend_floor(int base,
                              const std::function<std::optional<std::pair<uint64_t, uint64_t>>(int)>& weights_at);

// The most resident experts a layer below `base`, and no fewer than lend_floor, whose lend frees `need` device bytes by
// the estimate (weights_at): the count, the device bytes it frees and the host bytes it takes.  nullopt where even the
// floor does not free them.
struct LendFit {
  int experts = 0;
  uint64_t lend_bytes = 0, host_bytes = 0;
};
std::optional<LendFit> lend_to_fit(int base, uint64_t need,
                                   const std::function<std::optional<std::pair<uint64_t, uint64_t>>(int)>& weights_at);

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
