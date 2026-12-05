// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The cost table the speculation controller chooses from: what one round of
// each kind costs on this device, measured at load.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "core/plan/plans.h"
#include "flyx/backend_abi.h"

namespace flyx::spec {

struct TimedGroup {
  const std::vector<flyx_plan*>* rounds;
  const std::vector<std::string>* labels;
  const char* what;
  std::vector<double>* out;
  // Each round timed this many times, the fastest kept: where a cost per token of context is the difference of two
  // timings, on a GPU other programs share, their work lands in one of them now and then.
  int repeats = 1;
  // Where given: which rounds were timed (a round whose timing failed, or that the group's failure skipped, keeps
  // out's 1.0, a stand-in no device measured).
  std::vector<bool>* timed = nullptr;
  // Where given: sample standard error of the mean (ms) across repetitions.  When non-null, `out` receives the
  // arithmetic sample mean across repetitions instead of the minimum, matching the sample-mean SE used by the
  // one-sided 95% Student-t guard (offload_t_crit).
  std::vector<double>* se = nullptr;
  // Timed rounds per repetition (default 3).
  int timed_rounds = 3;
  // Optional round widths and diverse draft tokens for FLYX_NODE_GIVEN plans (prompt lookup):
  // when non-null, launches each round with in_flight == 0 (per ABI contract) and g.drafts pointing to
  // real prompt tokens instead of repeated token 0, so sparse-MoE lookup rounds route distinct tokens.
  const std::vector<int>* widths = nullptr;
  const std::vector<int32_t>* draft_tokens = nullptr;
  // Where given and positive for a round: its repetitions instead of `repeats`, the fastest kept and no SE (a round
  // no Student-t guard reads: a kept MTP's, timed as without the offload evaluation).
  const std::vector<int>* round_repeats = nullptr;
};

// Milliseconds per round for each group of rounds (named by `labels`, e.g. "mtp 3") on one shared scratch sequence
// at the end of `prompt` (prefilled once in passes of `chunk` tokens, checkpointed, and restored between rounds):
// three rounds of each timed after an untimed one (graphs captured, modules loaded), the group's `repeats` times, with
// two rounds in flight as in real use.  Before the first timed round, runs a brief untimed burst so GPUs ramping from
// idle P-states reach steady-state clocks before width 0 is measured.  A round whose timing fails keeps 1.0.
// Verbose: printed as "<what> cost".  Returns 0, or the backend's status where the scratch sequence, the prompt's
// prefill or the first group's round `plain` (plain decoding's: a device that cannot run it cannot serve) failed (-1
// where the failing call gave no status); another round's failure leaves it 0, as one that never ran.  keep_free: the
// device memory the scratch sequence must leave free (the memory plan's reserve; 0: unchecked), else FLYX_ERR_OOM
// before any kernel runs, *short_by (where given) the bytes it lacks.
// prefill_ms (where given): the prompt's prefill once more at the end, its modules loaded and clocks up, timed (0: not
// timed); a prompt pass's cost beside the rows' (the request plans' price of a prefill pass, Engine::plan_seed_link).
// layout (where given): the scratch sequence's placement and read method (seq_new_in; its max_ctx set to the prompt's
// and the rounds' room): the rounds timed reading their keys as it says (the cost fit times plain decoding's round
// exactly and through the low-bit copy).
// times (where given): what the scratch sequence times at the end for the request plans (ScratchTimes).
struct ScratchTimes;
int time_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<int32_t>& prompt, const std::vector<TimedGroup>& groups, int verbose,
                size_t plain = SIZE_MAX, uint64_t keep_free = 0, uint64_t* short_by = nullptr,
                double* prefill_ms = nullptr, const flyx_seq_layout* layout = nullptr,
                ScratchTimes* times = nullptr);

// Whether costs of the same rounds timed at two contexts (`at_short`, `at_long`: ms a round, one each) are what a
// device takes, not what another program's work on the machine made them: plain decoding's round (`plain`: one row,
// nothing else) the cheapest at each context, and no round cheaper after the longer one (a round's attention reads
// every key), each within `tolerance` of the other round's cost for the timings' own spread.
bool costs_plausible(const std::vector<double>& at_short, const std::vector<double>& at_long, size_t plain,
                     double tolerance = 0.02);

// Restarting-drafter follow-up timing at `context` (longer than `prompt`): retries both contexts up to twice when
// costs_plausible() rejects the initial pair.  When `round_ms_se` is non-null, retries run `reps` repetitions with
// sample-mean + SE estimation and update `round_ms[i]` and `round_ms_se[i]` together whenever a retry replaces a
// round's cost so cost and uncertainty always come from the same timing group.  Returns whether the final pair passed
// costs_plausible().
bool time_rounds_at_long_context(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                                 const std::vector<flyx_plan*>& rounds, const std::vector<std::string>& labels,
                                 const std::vector<int32_t>& prompt, const std::vector<int32_t>& context, size_t plain,
                                 int reps, int verbose, uint64_t keep_free, std::vector<double>* round_ms,
                                 std::vector<double>* round_ms_se, std::vector<bool>* round_timed,
                                 std::vector<double>* round_ms_per_token);

// Each of `rounds` once on a scratch sequence that first prefills `prompt` (in passes of `chunk` tokens, the prefill
// plan's rows), untimed: a kernel's first launch loads its module (CUDA loads them as first used), which would
// otherwise wait in a request's first rounds.  Returns 0, or the backend's status where the scratch sequence, the
// prompt's prefill or round `plain` (plain decoding's) failed (-1 where the failing call gave no status); another
// round's failure, 0.  keep_free and short_by as time_rounds'.
int warm_rounds(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                const std::vector<flyx_plan*>& rounds, const std::vector<int32_t>& prompt, size_t plain = SIZE_MAX,
                uint64_t keep_free = 0, uint64_t* short_by = nullptr, double* prefill_ms = nullptr,
                ScratchTimes* times = nullptr);

// What the scratch sequence times at the end for the request plans (Engine::setup_request_plans); 0: not timed.
struct ScratchTimes {
  uint64_t state_bytes = 0;  // the prompt's state, a checkpoint's snapshot ...
  double state_ms = 0;       // ... to host memory and back (pieces allocated, saved, loaded): a relayout's state
};

// Maximum root-to-leaf draft depth of a tree encoded by `parents[0..n_drafts-1]` (-1 = anchor).
int tree_depth(const int32_t* parents, int n_drafts);

// Acceptance statistics gathered across multiple calibration prompts for offload drafter speed evaluation.
struct OffloadAcceptStats {
  // Per-drafter geometric chain counts (indexed by drafter d): right-censored at the probed chain width.
  std::vector<int64_t> chain_accepted;
  std::vector<int64_t> chain_trials;
  // Per-round empirical tokens produced per round (indexed by round index i, populated for tree plans).
  std::vector<double> round_tok_sum;
  std::vector<double> round_tok_sq_sum;
  std::vector<int> round_samples;
  // Observed max root-to-leaf depth per round plan (from flyx_round_result::parents).
  std::vector<int> tree_depth;
};

// Runs greedy calibration rounds across `prompts` on one scratch sequence (checking `keep_free`) to measure
// per-drafter chain acceptance and per-tree-plan empirical tokens/round.  Returns false if the scratch sequence
// cannot be created or no prompt could be prefilled.
bool measure_drafter_acceptance(const flyx_backend_api* api, flyx_bmodel* bm, flyx_plan* prefill, int chunk,
                                const std::vector<std::vector<int32_t>>& prompts, const plan::Plans& plans,
                                int n_drafters, uint64_t keep_free, OffloadAcceptStats* out,
                                int chain_rounds_per_prompt = 5, int tree_rounds_per_prompt = 4);

// Result of evaluating offloaded drafter rounds against plain decoding with propagated timing & acceptance SE.
struct OffloadDrafterEval {
  // True for plain decoding and every round not proven slower than plain decoding at the current split.
  std::vector<bool> keep_round;
  // True for drafted rounds not proven slower than plain decoding after reclaiming drafter VRAM (plain_ms_est).
  std::vector<bool> beats_reclaimed;
  // Widest kept width per drafter (0 when a drafter has no beneficial round left).
  std::vector<int> widest_kept_per_drafter;
  // Lowest measured ms/token and combined 1-sigma SE per drafter (for diagnostic logging).
  std::vector<double> best_ms_per_tok_per_drafter;
  std::vector<double> best_se_per_drafter;
  int drafters_beating_reclaimed = 0;  // distinct drafters with >= 1 round beating plain_ms_est
  int drafters_kept = 0;               // distinct drafters with >= 1 round kept at current split
  bool dropped_any = false;            // true if any drafted round was pruned by keep_round
};

// Number of independent calibration repetitions used for offload drafter/lookup timing (df = reps - 1 = 4).
inline constexpr int kOffloadTimingReps = 5;

// One-sided 95% Student-t critical multiplier for df = max(1, timing_reps - 1), used to guard offload decisions
// against load-to-load flips at ties even with small sample counts.
double offload_t_crit(int timing_reps);

// Evaluates each drafter independently against plain decoding:
// - Chain rounds use geometric expected tokens sum_{k=0..w} p^k with delta-method SE from per-drafter (A, N).
// - Tree rounds use directly measured empirical tokens/round and SE when sampled, else geometric sum over the
//   tree's trunk length (`round_trunks[i]`) or observed `tree_depth[i]` (never linear sum over node count `w`).
// - A round is marked slower only when ms_per_tok exceeds the reference plain ms/tok by more than
//   offload_t_crit(timing_reps) times the combined standard error propagated from round timing SE, plain timing SE,
//   and acceptance SE.
OffloadDrafterEval evaluate_offload_drafter(const std::vector<int>& widths, const std::vector<int>& drafters,
                                            const std::vector<bool>& drafter_trees,
                                            const std::vector<int>& round_trunks, const std::vector<double>& round_ms,
                                            const std::vector<double>& round_se, const std::vector<bool>& round_timed,
                                            size_t plain_idx, double plain_ms_est, int n_drafters,
                                            const OffloadAcceptStats& stats, int timing_reps = kOffloadTimingReps);

// Result of evaluating prompt lookup rounds against plain decoding while offloading weights.
struct OffloadLookupEval {
  // True for each lookup width kept under the selected narrow cap.
  std::vector<bool> keep_width;
  // Widest kept narrow lookup width (<= FLYX_MAX_ROWS - 1), or 0 when prompt lookup should be disabled.
  int max_narrow_width = 0;
  // Lowest blended ms/token across timed narrow lookup widths (0 if none timed).
  double best_blended_ms_per_tok = 0.0;
  // Lowest per-hit ms/token across timed narrow lookup widths (0 if none timed).
  double best_hit_ms_per_tok = 0.0;
  bool keep_any = false;
  bool dropped_any = false;
};

// Evaluates prompt lookup widths against plain decoding while offloading weights:
// - Narrow widths (<= FLYX_MAX_ROWS - 1) use RoundChooser's narrow acceptance model (1 + 0.75 * w, matching
//   RoundChooser::lookup_accept_); wide widths (> FLYX_MAX_ROWS - 1) use RoundChooser::lookup_rate()'s geometric
//   continuation prior (p = 63/64) and survive only if FLYX_MAX_ROWS - 1 survives (RoundChooser enters wide mode only
//   after full runs of FLYX_MAX_ROWS - 1).
// - plain_ms_no_lookup is the estimated plain latency when lookup is disabled and its gather buffers are reclaimed;
//   plain_ms_at_cap[k] is the estimated plain latency when lookup is capped to given_widths[k].
// - Blended ms/tok prices the permanent gather-buffer displacement penalty on non-lookup tokens (1 - hit_rate)
//   against the gain on lookup-hit tokens (hit_rate), with propagated SE scaled by offload_t_crit(timing_reps).  When
//   plain_ms_at_cap[k] == plain_ms_no_lookup (no displaced weights), hit_rate cancels identically and the decision
//   reduces to per-hit ms/tok vs plain_ms with the same Student-t margin.
OffloadLookupEval evaluate_offload_lookup(const std::vector<int>& given_widths, const std::vector<double>& lookup_ms,
                                          const std::vector<double>& lookup_se, const std::vector<bool>& lookup_timed,
                                          double plain_ms, double plain_se, bool plain_timed,
                                          double plain_ms_no_lookup, const std::vector<double>& plain_ms_at_cap,
                                          double hit_rate = 0.10, int timing_reps = kOffloadTimingReps);

}  // namespace flyx::spec
