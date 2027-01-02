// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Unified 2D offload planner (height = layers, width = expert groups, plus batch shape & KV/state placement).
//
// Design invariants:
//   - One planner for every step (prefill, continuation prefill, chunked prefill, decode, speculative verify).
//   - No output-length horizon heuristics: every step prices transition from current layout -> P -> decode_layout(post_ctx),
//     where decode_layout(post_ctx) is the canonical steady-state 2D decode layout for the context after this step.
//   - Steady decode steps where current layout == decode layout hit the fast-path cache in microseconds (0 moves, 0 walk).
//   - Pure C++ in core/plan: knows no model family, no backend internals, and no wall clock.
#pragma once

#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <type_traits>
#include <unordered_map>
#include <vector>

#include "core/interfaces/model_tree.h"
#include "core/interfaces/resource_manifest.h"
#include "core/plan/batch_schedule.h"
#include "core/plan/bound_pass.h"
#include "core/plan/heat_check.h"
#include "core/plan/idle_states.h"
#include "core/plan/in_flight.h"
#include "core/plan/key_set.h"
#include "core/plan/kv_geometry_key.h"
#include "core/plan/layout_choice.h"
#include "core/plan/plan_request.h"
#include "core/plan/quote_workers.h"
#include "core/plan/reply_objective.h"
#include "core/plan/round_choice.h"
#include "core/plan/snapshot_worth.h"

namespace flyx::plan {

// What generations and the scheduler measured: the sessions decoding together, what was decoded since the last weighing
// and, of it, the rounds timed in the entered layout; and what the load's replies were, from which reply_estimates makes
// them out.
struct DecodeMeasurements {
  DecodeConcurrency concurrency;
  MixByKind decoded;
  RoundsTimed timed;
  int cold = kColdRounds;                                   // the rounds still to be read whose times are left out
  double generation_tokens = 0.0, generation_rounds = 0.0;  // of the generations that gave a token
  int generations = 0;                                      // how many
  double shown_tokens = 0.0;                                // the tokens given when first outputs were shown
  int shown = 0;                                            // how many were
  double begun_weight = 0.0;                                // the first output weights of the replies begun
  int begun = 0;                                            // how many
  double queued = 0.0;                                      // ReplyEstimates::queued
  ConversationReturns returns;                              // which conversations the requests admitted came for
  QueueBehind behind;                                       // and what waited behind them
  double prior_weight = 0.0;  // the first output's weight the load started from (workload_prior)
};
ReplyEstimates reply_estimates(const DecodeMeasurements& m);

struct DecodeRecovery {
  double saved_ms = 0.0;            // what the remaining rounds save before the next poll
  double move_ms = 0.0;             // both solves and publishes if the room goes away again
  double saved_per_token_ms = 0.0;  // what staying costs for each token actually decoded
  uint64_t arena_bytes = 0;         // the destination's compact pool, including its ring
  bool prepare = false;            // growing or releasing the pool takes longer than one round
  bool pays() const { return saved_ms > move_ms; }
};

// The loss from leaving the same extra room unused. Only admission may spend it:
// a move during a reply must still pay for itself on that reply's remaining work.
class RecoveryWindow {
 public:
  void observe(uint64_t extra_bytes);
  void quote(const DecodeRecovery& price);
  void note_tokens(int tokens, double weight = 1.0) {
    if (tokens > 0) lost_ms_ += tokens * per_token_ms_ * weight;
  }
  bool priced() const { return per_token_ms_ > 0.0; }
  // A previous quote for this same rise can rule out an early check. The next
  // scheduled poll still prices the layouts afresh, even if the workload changed.
  bool could_pay(int remaining, double until_poll_ms) const {
    return !priced() || (remaining * per_token_ms_ > move_ms_ && until_poll_ms > move_ms_);
  }
  bool earned(const ReplyObjective& objective) const {
    return move_ms_ > 0.0 && lost_ms_ >= objective.cost_ms(move_ms_, 0.0);
  }

 private:
  uint64_t extra_bytes_ = 0;
  double per_token_ms_ = 0.0, move_ms_ = 0.0, lost_ms_ = 0.0;
};

// Decode layout `from` walked again for another session's manifest `target` (its request `target_req`): each object
// takes the decision `from` made for the object of its kind, owner and part (the session's objects named as the
// target session's, every decision then following its stable key: project_pass_walk_plan), and the walk, its pageable
// stage, key sets and layout hash are the target's; its layers and round prices stay `from`'s, every weight being
// where `from` put it, or where the rounds since took it: an expert that changed places with another of its layer has
// that one's decision (state.prev_decode_resident_keys: the residents as they are).  Refused (ok false, error) where a
// weight is in one manifest and not the other, `from` names a weight in its session's scope, or carries a decode dense
// ring.  Pure: the caller checks the walk against its budgets.
UnifiedPlan decode_layout_for_session(const UnifiedPlan& from,
                                      std::shared_ptr<const interfaces::ResourceManifest> target,
                                      const interfaces::ManifestRequest& target_req, const RuntimeStateSnapshot& state);

struct PrefillAnswer;  // prefill_layout.h

// Where --auto reads K/V in host memory through its low-bit copy (UnifiedPlanner::exact_kv_positions): the positions
// the GPU keeps at least, read exactly; how near the most that pay is found; and how much longer than the least split's
// a round may take to be no slower.
inline constexpr int kLeastExactKv = 4096;
inline constexpr int kExactKvStep = kLeastExactKv / 4;
inline constexpr double kNoSlowerRound = 1.001;
// A context with so many positions kept exact: whether the load holds it, and where it does, its last round's time.
struct ContextQuote {
  bool fits = false;
  double end_ms = 0.0;
};

// The one decider of a load.  Its solves (solve_decode_layout, plan: cached, searching) say which ways of running exist
// on this machine for this workload and what each costs; a launch reads and keeps what they solved (active_decode,
// count_kept_round, bound_decode, bound_decode_pass, join_bound_decode, keep_decode_layout).  Its choices pick among
// what the solves prepared and what the callers quote, by those prices.  Those of every launch or round end
// (in_flight_limit, weighing_due, heat_check_due, plan_batches, the host's steps) solve nothing and take no lock;
// plan_batches enumerates a bounded set, the rounds the sessions offer.  Those of a load, a heat check or a decode home
// solve again where an option is not solved yet or a measurement departs from what the solves assumed.  The choices:
// the layouts a load decodes in and when decoding moves between them (start_workload, prepare_load_layouts,
// price_published_layouts, weighing_due, weigh_decode_layouts); the experts moved within a reply (heat_check_due,
// check_heat_rebalance); the prompt pass every session keeps room for (bound_pass_room); the K/V positions --auto keeps
// exact (exact_kv_positions); the rounds a reply keeps in flight (in_flight_limit); the batches several sessions'
// rounds go out in (plan_batches); the host's steps beside the rounds in flight (host_steps_beside_rounds,
// host_step_ended); the conversations at rest that leave the device for a request (idle_states_to_park).
//
// Four of them are priced by the objective (ReplyObjective): when decoding moves to another layout, which
// conversations at rest leave the device, the room for a prompt pass, and the rounds in flight; so is the round before
// a first output, which the speculation asks of the pure function (first_output_round).  What comes before a first
// output weighs there what that output's wait does.  What they assume of the load's replies is a prior
// (ReplyEstimates' defaults, at the load's own weight) until the replies are measured (reply_estimates).  Of the
// workload the decode layouts are prepared for (Workload) only the sessions decoding together are measured.
//
// Threads.  Every member function runs at load or close with no generation running, or under the engine's resource plan
// lock, one call at a time, except:
//  * decode_round(): any thread; one lock-free atomic, written at a load's start, at close and where decoding enters a
//    layout;
//  * weighing_due(): any thread; two lock-free atomics, the rounds read and the count of them a trial's next weighing
//    is due at;
//  * round_read(), reply_begun(), generation_decoded(), note_first_shown(), request_admitted(), sessions_decoding(),
//    requests_queued(), reply_estimates(): any thread; they read and write only the measurements (round_read() the count
//    of rounds read too), under measured_mu_, a leaf: nothing is taken and no caller's function runs while it is held;
//  * idle_states_to_park(): any thread; it reads the measurements, under measured_mu_;
//  * in_flight_limit(), in_flight_times(), note_host_turn(), note_read_late(): any thread; decode_round() and the times
//    of rounds in flight, each one lock-free atomic;
//  * plan_batches(), host_steps_beside_rounds(): any thread; they read none of the planner's state;
//  * heat_check_due(), host_step_ended(): any thread; they read none of the planner's state and write only the
//    caller's ledger and steps.
// No member function takes a caller's lock.  What a caller hands in (DecodeHome's builders, HeatCheckSource's,
// BoundPassBuilders', idle_states_to_park's callables, exact_kv_positions' quote) runs on the calling thread with
// measured_mu_ released, and may call the planner as this contract allows: exact_kv_positions' quote solves on it.
// plan() may price a quote's passes on its helpers (PlanRequest::quote_threads). All tasks finish before it returns and
// read what that call built for its quote (its pass manifests, budgets and the plan quoted) and none of the planner's
// state.
class UnifiedPlanner {
 public:
  // Solve (or hit cache for) the canonical steady-state 2D decode layout at `post_ctx`.
  // Pure walk-based 2D optimization: keeps height (dense + KV + recurrent + drafter) resident first,
  // then fills remaining VRAM width-wise across expert_group leaves, assigning cold groups to
  // ObjectLocation::host_compute (CPU) or ObjectLocation::host_read (GPU direct PCIe).
  // Set `use_cache = false` for read-only speculative/preview solves so decode_layout_cache_ is never polluted.
  UnifiedPlan solve_decode_layout(const PlanRequest& req, int64_t post_ctx, bool use_cache = true);
  // Before asking for an early recovery quote, can the work after first output cover even its fixed cost?
  bool recovery_can_pay(const DecodeHomeChoice& choice, double until_poll_ms) const;
  bool recovery_can_pay(double until_poll_ms) const { return until_poll_ms > recovery_floor_ms(); }
  // Can this reply alone pay to use the room seen now, even if it goes away again?
  DecodeRecovery price_decode_recovery(PlanRequest here, PrefillBudgets room, const DecodeHome& reply,
                                       double until_poll_ms, const LayoutRounds& rounds,
                                       const std::vector<int>& cache_layers, const KeySet& fixed_weights,
                                       uint64_t prepared_bytes = 0);
  // The decode layouts to prepare for `workload`: for each class of replies the load decodes (drafted where `req`
  // drafts, WorkBatch::speculation; plain where it runs plain rounds, LayoutRounds::plans; lookups where the workload
  // states their drafts) the one its rounds are fastest in, in ReplyClass's order.  `decode` is the caller's solve of
  // `req` at `post_ctx`, `req` stamped with class_round(workload, reply_class(req.work)); each other class's is solved
  // here, `req` stamped with class_round of it.  One whose replies another serves as well or better (holds_all_of) is
  // left out, the later of two that serve each other's, never the first.  Each is priced (price_prepared_layout at
  // `context` on `cache_layers`, the layers the published expert cache serves; null before a layout is published: each
  // on the layers its own solve gives the cache) with its moves to the others (layout_move_ms at *rounds.speeds and
  // rounds.dense_cpu's fits).  A failed `decode` is returned alone and unpriced; a class whose solve fails has no
  // layout.
  std::vector<PreparedLayout> prepare_decode_layouts(const PlanRequest& req, int64_t post_ctx, UnifiedPlan decode,
                                                     const Workload& workload, const LayoutRounds& rounds, int context,
                                                     const std::vector<int>* cache_layers);

  // Main unified entry point:
  //   min [ move(state.current -> P) + exec(P, work) + move(P -> decode_layout(post_ctx)) ]
  // Returns cached decode layout in microseconds on steady decode rounds when state already matches decode layout.
  UnifiedPlan plan(const PlanRequest& req);

  // The allocator must still check the complete binding (position, tier inputs, epoch and live budget).
  std::shared_ptr<const UnifiedPlan> active_decode(const PlanRequest& req, uint64_t previous_hash);
  // The layout last solved, where it is the one published as `layout_hash`; null: another is.
  const UnifiedPlan* published_layout(uint64_t layout_hash) const {
    return last_decode_ && last_decode_->layout_hash == layout_hash ? last_decode_.get() : nullptr;
  }
  // A decode round launched on `launched` (active_decode's, its binding taken): where that is the kept layout, the
  // round pays its rent (KeptDecodeRent::rounds).
  void count_kept_round(const UnifiedPlan& launched);

  // The decode layout last solved, where it is bound and serves `req` as it is: active (phase 1, its hash and K/V
  // mode), solved for the decode request of this work's position (a round's rows, the K/V bucket, the session's
  // geometry, the same session or canonical ones), its walk inside the live budgets.  A prompt's work also needs what
  // the layout needs as a prompt's home (plan() borrows it) or to run its pass: no hand plan or chosen shapes, weights
  // in memory, and fewer rows than the first wide kernel width (min_shape_rows, below which plan() keeps the decode
  // layout) or than the session's passes on the layout take; the heat is asked through the layout's rent
  // (KeptDecodeRent): a layout kept until its rent reached one move takes no prompt.  Null where it does not serve
  // `req`.
  std::shared_ptr<const UnifiedPlan> bound_decode(const PlanRequest& req) const;
  // bound_decode's layout where a prompt pass of `req` runs on it as it is, nothing solved and nothing moved: every
  // weight where a pass reads it as the rounds do (on the device or pinned in host memory, none streamed or computed on
  // the CPU, which the prompt's own layout streams through its arena instead).  Expert groups in pageable memory the
  // pass stages as the rounds do, the ones its rows route to, where that is priced below the prompt's own layout
  // (price_bound_pass_stage) and the layout's pageable expert stage holds them.  Null where it does not.
  std::shared_ptr<const UnifiedPlan> bound_decode_pass(const PlanRequest& req) const;
  // A prompt of a session the bound decode layout was not walked for (a new session, or one whose own walk another
  // session's replaced) on that layout too: the layout walked again for the session's own objects with every weight
  // where it is (decode_layout_for_session), published for it where the session's bound walk is not that one already
  // (one publish, no weight moved; its objects are its own holds, made with its sequence and counted in its bytes).
  // Served as bound_decode_pass serves a prompt, with the publish priced on the bound side (price_bound_pass_stage) and
  // the walk inside the live budgets, else null.  The walk is the decode layout from then on, the rounds' rent carried.
  std::shared_ptr<const UnifiedPlan> join_bound_decode(const PlanRequest& req);
  // `bound` (bound_decode's) kept as the decode layout of `req`'s inputs as they now are (the heat, the prices, the
  // residents `previous_hash` names): active_decode finds it for the rounds after a prompt that ran on it, until those
  // inputs move again.  Nothing is solved: its rent for the heat as it is (KeptDecodeRent) is priced, a move costing
  // `publish_overhead_ms` besides its copies and graphs.
  void keep_decode_layout(const PlanRequest& req, uint64_t previous_hash, std::shared_ptr<const UnifiedPlan> bound,
                          double publish_overhead_ms);
  const KeptDecodeRent& kept_decode_rent() const { return kept_; }
  // The price of the last pass bound_decode_pass took on a layout with pageable expert groups (price_bound_pass_stage),
  // for the log; none (0 layers) where its layout had none.
  const BoundPassStagePrice& last_bound_pass_stage() const { return bound_stage_; }

  // A load starts: the workload it starts from (workload_prior), no layout, its expected class's round stamped
  // (class_round).  The measurements and the time a solve takes stay.
  void start_workload(bool drafts, int expected_width, const std::vector<int>& lookup_widths,
                      double first_output_weight);
  // Nothing is loaded: no workload, no layout, no measurement, decode_round() a DecodeLayoutRound{}.  clear_cache()
  // leaves them.
  void clear_choices();
  // The layouts a load decodes in: `decode`, the caller's solve of `req` at `post_ctx` (it took `solve_ms`, what a
  // move's solve is taken to cost), and the others prepare_decode_layouts prepares for the workload, priced at
  // kLayoutPriceContext.  Decoding enters the one start_layout names, its plan moved to *entered; one not entered keeps
  // its plan until price_published_layouts.
  LayoutsTaken prepare_load_layouts(const PlanRequest& req, int64_t post_ctx, UnifiedPlan decode, double solve_ms,
                                    const LayoutRounds& rounds, UnifiedPlan* entered);
  // Decoding moves between `layouts` (one or more) from now on, no round timed in them yet, and enters the one
  // start_layout names; a move's solve is taken to cost `solve_ms`.  Forget all rentals and the times of rounds
  // in flight, which belonged to the previous layouts.
  LayoutsTaken take_decode_layouts(std::vector<PreparedLayout> layouts, const LayoutRounds& rounds, double solve_ms);
  // The entered layout's round prices as published (`published`, `manifest`) at a context of `context` tokens on
  // `cache_layers`, the layers the published expert cache serves: what the chooser's costs start from.  Every prepared
  // layout is priced again on those layers, so that what is weighed between them is what they hold, not two sets of
  // cache layers; the others give up their plans.
  LayoutRoundPrices price_published_layouts(const LayoutRounds& rounds, const UnifiedPlan& published,
                                            const interfaces::ResourceManifest& manifest, int context,
                                            const std::vector<int>& cache_layers);
  // The decode layouts weighed on what was decoded since the last weighing (none: nothing weighed) and the tokens ahead
  // (tokens_ahead within home.budget), at any session's decode home, whatever decodes beside it: a move republishes the
  // layout every generation decodes in, and each follows at its next launch or home.  A move that waited for a reply
  // that has ended is left to the next reply.  Each choice is a rental (LayoutRental): decoding moves once what it lost
  // against the other layout, with what the tokens ahead would lose, reaches what the move costs, weighed by who the
  // move holds up (move_timing).  Where a move pays more once the reply's first output is shown
  // (DecodeHomeChoice::once_shown), nothing changes and what was measured is kept: the caller asks again then
  // (weighing_due).
  //  - The sessions every layout is solved and priced for: where those that decoded together (SessionsTime::sessions)
  //    differ from the workload's, the layout decoding is in against the one solved for the count measured, both priced
  //    for the sessions measured (weigh_session_layouts).  A move makes them the workload's and prepares the layouts
  //    again for them, priced in the terms of the prices installed (in_terms_of), each knowing what was known of its
  //    class's (LayoutTimes::Known), decoding in the fastest by that.  Where they do not differ, that rental forgets
  //    its loss; while a trial holds moves they are not weighed.
  //  - Then, with two layouts or more, the entered one against each other (weigh_prepared_layouts): the
  //    drafters' weights held on the device, or in host memory, read by the rounds that draft; the layers the CPU runs,
  //    cheap for a row and dear for many.  A layout whose trial is paid is entered before any other move, whatever it
  //    is rated at, to time rounds there (LayoutTimes).
  // The caller executes the choice: it installs the prices named and publishes the layout decode_round() then stamps.
  DecodeHomeChoice weigh_decode_layouts(const DecodeHome& home);
  // A reply that had given `given` tokens read `round`.  `timed`: round.ms is the device's own time for it
  // (exec::DeviceClock).  Every round counts for what decoding does; the timed ones tell what it costs, at the sessions
  // now decoding, but for the kColdRounds first read after decoding entered a layout.
  void round_read(const DecodedMix& round, int given, bool timed) const;
  // Whether a reply that decodes on asks after a round for a decode home of its own to weigh the layouts at: its move
  // waited for the first output, which is shown, or the rounds read, whoever decoded them, are those a trial's weighing
  // needs (LayoutTimes::rounds_to_tell), so that neither a long reply nor a long prompt beside it holds a trial open.
  // Where a trial is told and the move out of it waits, that is each kFirstTimesRounds rounds: the wait is a rental,
  // which what they lose ends.
  bool weighing_due(const WeighingAt& at) const;
  // A generation ended having decoded `tokens` in `rounds`.  One that gave no token was no reply.
  void generation_decoded(int tokens, int rounds) const;
  // A reply's first output is shown, `given` tokens into it.
  void note_first_shown(int given) const;
  // A reply begins, its objective this.  One that shows no output is no reply.
  void reply_begun(const ReplyObjective& objective) const;
  // A request was admitted with its session, having come for the conversation of rank `came_for` (0: a new one) among
  // the `ranked` the load follows (ConversationReturns), while the other queued requests weighed `queued`.  `goes_on`:
  // it goes on with the prompt that the one before it only prepared.  The two are one arrival, which the first of them
  // was: a later arrival is priced as a reply (parking_gain), and the two give one.
  void request_admitted(int came_for, int ranked, double queued, bool goes_on) const;
  // From `now_ms` on, `decoding` sessions are in their rounds (DecodeConcurrency::note).
  void sessions_decoding(double now_ms, int decoding) const;
  // The requests queued now, those admitted no longer among them, weigh `weight` (queued_weight each).
  void requests_queued(double weight) const;
  // What the run-time choices read of the load's replies now.
  ReplyEstimates reply_estimates() const;
  // What decoding's layout is solved for, which every work batch and runtime snapshot is stamped with; before a load
  // prepares its layouts, its expected class's round.
  DecodeLayoutRound decode_round() const { return decode_round_.load(); }
  const Workload& workload() const { return choices_.workload; }
  const std::vector<PreparedLayout>& prepared_layouts() const { return choices_.prepared; }
  int entered_layout() const { return choices_.entered; }

  // Whether a reply's round end runs the heat check: it decodes alone, no replan is due, its next check's tokens are
  // reached (the one after them is then set) and enough of its limit is left (rebalance_may_pay).
  bool heat_check_due(HeatCheckLedger* ledger, const HeatCheckAt& at) const;
  // The check: the routes are sampled into the ledger, none where no expert is to be brought in; with routes before
  // and after, a move is quoted over the rounds left (quote_mid_decode_rebalance).  One that pays leaves its transfer
  // in the ledger, and the caller replans; else the routes keep what the quote validated.
  HeatCheckChoice check_heat_rebalance(HeatCheckLedger* ledger, const HeatCheckAt& at, const HeatCheckSource& source);
  // The move from the bound layout to the one solved for the heat after `prefix`'s routes, priced on the routes since
  // (evaluate_mid_decode_rebalance) over at most `rounds_left` rounds (0: no limit).  {}: none, the layers short of
  // experts all bringing them in themselves, the heat unmoved or the same layout solved.  The candidate's solve leaves
  // the caches as they are.
  RebalanceEval quote_mid_decode_rebalance(const DecodeRoutes& prefix, const DecodeRoutes& current,
                                           double rounds_left, const HeatCheckSource& source);

  // The widest prompt pass every session keeps room for on its bound decode layout, from `decode` (solved at `post_ctx`
  // without the room): each width from two rounds' rows, doubling, its sessions' bytes, the decode layout solved with
  // that much less device memory, never with less than the full-context sessions the load holds without it need
  // (BoundPassSessionPromise), what a decoded token costs there (layout_token_price) and what a prompt of that width
  // saves on it (bound_pass_saving_ms, OwnLayoutExtras); the widest whose prompt pays for its room by the objective, at
  // the workload's first output weight over the tokens decoded for each such prompt, a token at the dearer of a
  // session's start and the end of the served context, a width whose room narrows the passes of a prompt that fills the
  // context not kept (settle_bound_pass_rows).  A prompt's own layout is timed, and one that fills the context solved,
  // on planners of their own, so that the caches keep only what the load's rounds solve.
  BoundPassRoom bound_pass_room(const UnifiedPlan& decode, int64_t post_ctx, const LayoutRounds& rounds,
                                const BoundPassFacts& facts, const BoundPassBuilders& build);
  // The positions of a context of `ctx` tokens the GPU keeps exact where --auto reads the others through the low-bit
  // copy: from kLeastExactKv up to the context, the most whose last round is no slower than the least split's
  // (kNoSlowerRound), to within kExactKvStep.  `quote(positions)`: that split's context; nullopt: it failed, and so
  // does this.  A least split that does not fit stays.
  std::optional<int> exact_kv_positions(
      int ctx, const std::function<std::optional<ContextQuote>(int positions)>& quote) const;

  // The rounds a reply with one in flight may keep in flight: in_flight_choice at the times measured in the layout
  // decoding is in.  Asked once a launch and a read.
  InFlightChoice in_flight_limit(const LaunchState& at) const {
    return in_flight_choice(at, in_flight_times(at.decode_ring, at.drafter_runs));
  }
  // What launching behind a round was measured to do in the layout decoding is in, `decode_ring` in the layout,
  // `drafter_runs` in the round launched; before any, a turn of 0 (nothing to gain) and the prior late share.
  InFlightTimes in_flight_times(bool decode_ring, bool drafter_runs) const;
  // A reply alone on the device launched its next round `ms` after it read the last.
  void note_host_turn(double ms) const;
  // A launch behind a round held back that one's read, past its end, by `share` of the launched round's price.
  void note_read_late(bool decode_ring, bool drafter_runs, double share) const;
  // How many conversations at rest leave the device for a request admitted beside them: none where its decode layout
  // holds every layer (the weights lack no room); else conversations_to_park over `at_rest()`, the StateRoundTrip of
  // those that may leave, the least recently used first (asked once, only here; nullopt: some are at rest and the
  // first of them has no price, so none leaves), and what the request's `quote(gone)`, its std::optional<IdleStateQuote>
  // with the first `gone` parked (nullopt: not known), saves (parking_gain).  A state's way out holds up the request's
  // first output and the queue; its way back those of the request it comes back for, by the chance that one comes.
  // Those to come are taken to weigh what the replies begun did in the mean, and the queues behind them what those
  // behind this request and the ones before it did.
  template <typename AtRest, typename Quote>
  IdleChoice idle_states_to_park(const IdleStates& idle, AtRest&& at_rest, Quote&& quote) const {
    IdleChoice c;
    if (idle.holds_layers) return c;
    ReplyEstimates replies;
    std::vector<double> comes_for;
    QueueBehind behind;
    {
      std::lock_guard<std::mutex> lock(measured_mu_);
      replies = plan::reply_estimates(measured_);
      comes_for = measured_.returns.comes_for(idle.sessions);
      behind = measured_.behind;
    }
    behind.admitted(idle.queued);
    c.rounds = reply_rounds(replies, idle.reply_tokens);
    c.weights = {.now = 1.0 + idle.objective.first_output_weight + idle.queued,
                 .later = 1.0 + replies.first_output_weight + behind.mean()};
    const std::optional<std::vector<StateRoundTrip>> trips = at_rest();
    if (!trips || trips->empty()) return c;
    c.at_rest = trips->size();
    c.return_chance = return_chance(comes_for, trips->front().rank);
    c.parking = conversations_to_park(*trips, comes_for, c.weights, [&](size_t gone) -> std::optional<ParkingGain> {
      const std::optional<IdleStateQuote> without = quote(gone);
      if (!without) return std::nullopt;
      return parking_gain(idle, *without, replies);
    });
    return c;
  }

  // The batches the sessions' next rounds go out in, in launch order: each session of `sessions` that offers any
  // option is assigned one, and they are grouped into batches of at most FLYX_MAX_ROWS total rows, priced by `cost`
  // and the host's turn `turn_ms` (ms: what the device waits from a round's end to the next launch where that goes
  // out only once the round is read; a batch holding a lookup round pays it; 0 where not above 0).  Non-batchable
  // sessions (tree rounds, relaxed acceptance) are isolated into solo batches so they never prevent other sessions
  // from sharing a batch.  Preferred rounds that already share one batch are never trimmed: the plan may only give a
  // session more rows than its preferred round.  A lookup round goes out in the rows the other sessions' rounds leave
  // in the one batch, or not at all (the session then takes another of its options).  Every round carries its room
  // (ScheduledRound::room).
  std::vector<ScheduledBatch> plan_batches(const BatchCostModel& cost, double turn_ms,
                                           const std::vector<std::vector<BatchOption>>& sessions) const;
  // A turn of host steps beside the rounds in flight: its first step runs once every reply has begun (what waits for
  // its first output, or for its next round to be launched, waits for nothing else).
  HostSteps host_steps_beside_rounds(const HostStepsAt& at) const;
  // A step of `steps` ended at `now_ms`: another runs while no device is ready for the host and one as long as this
  // one ends before the next round is due.
  void host_step_ended(HostSteps* steps, bool device_ready, double now_ms) const;

  // Drop cached decode layout and solved wide plans (e.g., after model reload or option change).
  void clear_cache();

  uint64_t decode_layout_cache_hits() const { return decode_layout_cache_hits_; }
  uint64_t decode_layout_cache_misses() const { return decode_layout_cache_misses_; }
  // Decode layouts answered from the settled one (SettledLayout) rather than solved.
  uint64_t decode_layout_reuses() const { return decode_layout_reuses_; }
  uint64_t wide_cache_hits() const { return wide_cache_hits_; }
  uint64_t wide_cache_misses() const { return wide_cache_misses_; }
  // Geometry pointers resolved by content (one per new pointer, never one a round).
  uint64_t kv_geometry_resolutions() const { return kv_geometries_.resolutions(); }

 private:
  struct ManifestAnchor {
    const interfaces::ModuleNode* tree = nullptr;
    interfaces::ManifestRequest request;
    std::shared_ptr<const interfaces::ResourceManifest> manifest;
    bool canonical_sessions = false;
    uint64_t revision = 0;  // PlanRequest::manifest_revision it was built at (a prompt manifest's)
  };
  std::array<ManifestAnchor, 5> anchors_;  // exact/indexed decode, one row, width estimate, short pass
  std::shared_ptr<const UnifiedPlan> last_decode_;
  KeptDecodeRent kept_;
  mutable BoundPassStagePrice bound_stage_;
  // The load's choices.
  struct DecodeChoices {
    Workload workload;                     // what the layouts are prepared for
    std::vector<PreparedLayout> prepared;  // what decoding moves between
    int entered = 0;                       // the one decoding is in
    LayoutTimes times;                     // what rounds took in each
    LayoutPrompts prompts;                 // what transfers a prompt exposed in each
    MixByKind recent;                      // DecodeWeighing::recent, as last weighed
    SessionsTime recent_time;              // and the sessions' time (kSessionsRounds)
    // What was known of each class's layout when the layouts were last prepared again: a class can have none for one
    // count of sessions and one for the next.
    std::array<LayoutTimes::Known, kReplyClasses> known;
    std::vector<LayoutRental> rentals;     // the entered one against each of them (against itself: nothing lost)
    SessionRentals session_rentals;       // the entered layout against each count of sessions measured
  };
  DecodeChoices choices_;
  double recovery_floor_ms() const { return 2 * (kLayoutGraphRecaptureMs + decode_solve_ms_); }
  double decode_solve_ms_ = 0.0;  // what the load's decode solve took: a move solves a layout
  // choices_.prepared[choices_.entered].round; before a load prepares its layouts, its expected class's.
  std::atomic<DecodeLayoutRound> decode_round_{};
  static_assert(std::atomic<DecodeLayoutRound>::is_always_lock_free);
  mutable std::atomic<int64_t> rounds_read_{0};  // the load's
  // The rounds_read_ from which on a reply has the layouts weighed during a trial (weighing_due); 0: none is under way.
  std::atomic<int64_t> trial_weighing_at_{0};
  mutable std::mutex measured_mu_;
  mutable DecodeMeasurements measured_;
  // A moving mean any thread feeds and reads without a lock: kInFlightKeep of what it held and the rest of each
  // sample, the first sample whole.  One atomic (NaN: no sample yet), so a reader sees no sample or a mean, never a
  // mix; two feeds at once may drop one's sample.
  class LiveMean {
   public:
    void note(double x);
    double value_or(double prior) const;
    void forget() { mean_.store(std::numeric_limits<double>::quiet_NaN(), std::memory_order_relaxed); }

   private:
    std::atomic<double> mean_{std::numeric_limits<double>::quiet_NaN()};
    static_assert(std::atomic<double>::is_always_lock_free);
  };
  struct InFlightCells {
    LiveMean turn;
    LiveMean late[2][2];  // [decode_ring][drafter_runs]
  };
  mutable std::array<InFlightCells, kReplyClasses> in_flight_;  // by the class of decode_round()
  void forget_in_flight();
  void enter_layout(int i);  // decoding enters choices_.prepared[i]
  void set_times(LayoutTimes times);
  void weigh_trial_after(int rounds);  // rounds from now on; 0: no trial is under way
  // take_decode_layouts, each layout at what `choices_.known` has of its class.  `decoded`: what was decoded lately,
  // which decoding enters the fastest layout for by what its rounds took (rates_by_times), not by the prices alone.
  LayoutsTaken take_known_layouts(std::vector<PreparedLayout> layouts, const LayoutRounds& rounds, double solve_ms,
                                  std::optional<ReplyClass> previous = {}, const MixByKind* decoded = nullptr);
  // weigh_decode_layouts' weighing of the sessions measured (choice->weighing.together) on their rental; now: moved,
  // what `times` has of each class's layout known of the new one. A refused solve leaves the rentals as they are.
  MoveTiming weigh_sessions(const DecodeHome& home, PlanRequest here, const std::function<const LayoutRounds&()>& rounds,
                            const LayoutTimes& times, SessionRentals* rentals, DecodeHomeChoice* choice);
  std::shared_ptr<const interfaces::ResourceManifest> manifest_for(
      const PlanRequest& req, const interfaces::ManifestRequest& mr, size_t slot);
  // manifest_for's manifest without keeping it as the slot's anchor: *kept, already an anchor's; *canonical, whether
  // its sessions name only their own objects.
  std::shared_ptr<const interfaces::ResourceManifest> session_manifest(const PlanRequest& req,
                                                                       const interfaces::ManifestRequest& mr,
                                                                       size_t slot, bool* kept, bool* canonical) const;
  // bound_decode_pass's checks of a prompt pass on decode layout `d` (the weights it reads, its pageable experts' price
  // with `publishes` paid first); the price is kept for the log.
  bool prompt_reads_layout(const UnifiedPlan& d, const PlanRequest& req, int publishes) const;
  UnifiedPlan plan_request(const PlanRequest& req, const UnifiedPlan* home);
  // A shape's budgets (PlanRequest::budget_for_shape): the callback's answer when there is one, nullopt meaning the
  // shape is unavailable and never replaced by the global budgets; the static state.budgets without one.  Inside
  // plan(), each distinct shape is read from the callback once (budget_reads_) and that answer, nullopt too, serves
  // the rest of the call: one solve prices every shape against one reading of the live budgets (the OS and driver
  // queries behind the callback are not repeated), and the reading never outlives the call.
  std::optional<PrefillBudgets> budgets_of(const PlanRequest& req, const HandPlanShape& shape);
  // The callback handed to the pricing and the residency solver: budgets_of as a function, empty without one.
  BudgetForShapeQueryFn budget_callback(const PlanRequest& req);
  const BudgetForShapeQueryFn* budget_live_ = nullptr;  // the callback plan() is reading (null outside plan())
  std::vector<std::pair<HandPlanShape, std::optional<PrefillBudgets>>> budget_reads_;
  QuoteWorkers quote_workers_;

  struct DecodeLayoutCacheKey {
    int64_t ctx_bucket = 0;
    int64_t max_ctx = 0;
    uint64_t device_budget = 0;
    uint64_t pinned_budget = 0;
    uint64_t ram_budget = 0;
    // The hardware prices the solve reads.  speeds_version (HardwareSpeeds::version) moves at every probe seed and at
    // >= 15% drift of a rate online calibration moves; price_revision is not read, so calibration inside that band
    // never re-solves decode layout.  rates: one log-scale bucket per rate (filled in solve_decode_layout), each its own
    // slot, the calibrated ones read at their value at the last version bump.  Tables (GEMM anchors, DDR contention
    // curve, cold layer caps, dense CPU widths) are not hashed per round: they change only with a version bump.
    static constexpr size_t kRateCount = 17;
    bool has_speeds = false;
    bool speeds_valid = false;
    bool cpu_backend = false;
    bool cpu_cold_bit_exact = false;
    bool cache_split_measured = false;
    int cold_worker_threads = 0;
    uint64_t speeds_version = 0;
    std::array<int32_t, kRateCount> rates{};
    uint64_t speeds_vmm_granule = 0;
    uint64_t held_granule = 0;
    DecodeLayoutAmortization amortization;
    uint32_t active_classes_mask = 0;
    uint64_t session_id = 0;
    // The bound session's K/V geometry (canonical, held): decode layout's manifests are sized on it, its layout_hash is not.
    KvGeometryKey kv_geometry;
    // The request geometry's own price (not the canonical geometry's, which may hold an older quote): decode layout's step
    // time bills the hosted caches' fetches by it.
    KvGeometryPrice kv_price;
    kv_storage::KvFormat kv_format = kv_storage::KvFormat::fp8;
    bool kv_draft = false;
    uint8_t force_kv_indexed_mode = 0;  // 0 = auto, 1 = exact, 2 = indexed
    bool prev_kv_indexed = false;
    bool speculation = false;
    double draft_share = 1.0;    // WorkBatch::draft_share
    int draft_steps = 1;         // WorkBatch::draft_steps
    int context_read_rows = 0;   // WorkBatch::context_read_rows
    bool allow_host_compute = false;
    bool force_host_compute = false;
    bool host_tiers_fixed = false;
    bool pageable_weights_only = false;
    bool single_copy_experts = false;
    bool decode_streamed_weights = false;
    bool decode_stream_all = false;
    bool expert_cache = false;
    uint64_t expert_cache_layers_hash = 0;  // RuntimeStateSnapshot::expert_cache_layers
    int decode_experts = -1;
    int decode_sessions = 1;
    uint64_t graph_own = 0, graph_batch = 0, graph_own_taken = 0, graph_batch_taken = 0;  // RuntimeStateSnapshot::graph_room
    uint64_t dense_cpu_fits_hash = 0;  // PlanRequest::dense_cpu_fits, every field
    int round_width = 0;
    int widest_round_rows = 0;  // the rounds a pageable expert stage is priced for (WorkBatch::widest_round_rows)
    int bound_pass_rows = 0;    // and the passes on the bound layout (WorkBatch::bound_pass_rows)
    int expert_group_size = 8;
    uint64_t expert_heat_version = 0;
    uint64_t prev_decode_resident_hash = 0;
    bool operator==(const DecodeLayoutCacheKey&) const = default;
  };
  DecodeLayoutCacheKey decode_key(const PlanRequest& req, int64_t post_ctx, uint64_t previous_hash);
  struct DecodeLayoutCacheKeyHash {
    size_t operator()(const DecodeLayoutCacheKey& k) const noexcept;
  };

  // A decode layout that holds every weight on the device and would whatever the experts' heat.  Heat and the previous
  // layout only order what competes for room, a larger budget only leaves more of it free, a session only names its
  // own objects, and a position in its context bucket only moves what a round costs, so for the same request otherwise
  // this layout is the solve's answer whatever those are, but for two fields: its layers list their experts by the
  // heat it was solved with, and its price (exec_ms, total_cost_ms) is the round's at the position that solved it.  A
  // decode layout's price only predicts its rounds' time (Generation reconciles sampled rounds against it), and one
  // session's rounds already take the price of the first position of their bucket throughout it (the decode layout
  // cache).
  struct SettledLayout {
    const interfaces::ModuleNode* tree = nullptr;
    DecodeLayoutCacheKey key;  // settled_key of its request
    uint64_t device_budget = 0;
    KeySet host_pageable;      // RuntimeStateSnapshot::fixed_host_pageable_keys it was solved under
    std::shared_ptr<const UnifiedPlan> plan;
    std::vector<int> session_objects;  // the objects of its manifest a session names
    std::vector<int> native_kv;        // of those, the exact K/V its visits read through a native indexer
  };
  // One a request, the last used first: sessions of several lengths, each in its own context bucket, take turns.
  static constexpr size_t kSettledLayoutCap = 8;
  std::vector<SettledLayout> settled_;
  static DecodeLayoutCacheKey settled_key(DecodeLayoutCacheKey key);  // less budget, session, heat and previous layout
  // The settled layout of this request as `req`'s session names it, or null when none answers it.
  std::shared_ptr<const UnifiedPlan> settled_layout(const PlanRequest& req, const DecodeLayoutCacheKey& ckey,
                                                    const interfaces::ManifestRequest& dec_req);
  void store_settled_layout(SettledLayout settled);
  void store_decode_layout(const DecodeLayoutCacheKey& ckey, std::shared_ptr<const UnifiedPlan> plan);

  // Where a wide request's passes end (WorkBatch::prefill_passes), compared whole: the cuts it holds (cut_count of
  // them; slots past it are not part of the key), the chunk, base and alignment rules, and seq_limits only when the
  // inputs froze them.  present = false: the work carries no split.
  struct PassSplitKey {
    bool present = false;
    int64_t begin = 0;
    int64_t end = 0;
    int align = 1;
    int explicit_chunk = 0;
    int base_chunk = 0;
    bool prefill_snapshot = false;
    bool keeps_any = false;
    FreshPasses fresh;
    int cut_count = 0;
    std::array<int64_t, PrefillPassInputs::kMaxCuts> cuts{};
    bool limits_frozen = false;
    int max_rows = 0;
    int max_snap_lag = 0;
    bool operator==(const PassSplitKey&) const = default;
  };

  // A wide plan is reused only for the same work at the same place: its manifests stamp absolute positions
  // (ResourceStep::pos_begin), so the exact start and session are part of the key; steady decode keeps decode_layout_cache_.
  struct WideCacheKey {
    int rows = 0;
    uint64_t stage_ring_floor_bytes = 0;  // RuntimeStateSnapshot's: every pass walk sizes its ring with it
    int64_t pos_begin = 0;
    uint64_t session_id = 0;
    KvGeometryKey kv_geometry;  // the bound session's K/V geometry (canonical, held), as DecodeLayoutCacheKey's
    KvGeometryPrice kv_price;   // its price (the request's own), as DecodeLayoutCacheKey's: the passes bill hosted fetches
    int64_t max_ctx = 0;
    uint64_t home_hash = 0;
    uint64_t speeds_version = 0;   // HardwareSpeeds::version: the replanning signal (>= 15% drift)
    uint64_t price_revision = 0;   // HardwareSpeeds::price_revision: any priced rate the solve read changed
    uint32_t active_classes_mask = 0;
    kv_storage::KvFormat kv_format = kv_storage::KvFormat::fp8;
    bool kv_draft = false;
    bool speculation = false;
    int expert_group_size = 8;
    uint64_t constraints_hash = 0;  // every other request input the solve reads (wide_constraints_hash)
    PassSplitKey passes;
    bool operator==(const WideCacheKey&) const = default;
  };
  struct WideCacheKeyHash {
    size_t operator()(const WideCacheKey& k) const noexcept;
  };
  // One pass shape of a cached plan's split (prefill_pass_shape): the largest peaks its passes' quote found, each
  // budget alone, and that shape's budgets when stored.  A hit checks every one against the shape's live budgets.
  struct WidePassFit {
    HandPlanShape shape;
    PrefillBudgets solved;
    uint64_t held_vram_bytes = 0;
    uint64_t pinned_peak_bytes = 0;
    uint64_t private_ram_bytes = 0;
  };
  struct WideCacheEntry {
    UnifiedPlan plan;
    PrefillBudgets solved_budgets;  // the winner's shape's budgets when stored (a hit compares the live ones to them)
    uint64_t private_ram_bytes = 0;
    std::vector<WidePassFit> passes;  // every distinct pass shape of the plan's split
    // The bound layout the plan's winner and move-in were priced from. Held, so its address cannot be reused by a
    // newer layout while the entry lives (no ABA); a hit needs this layout (the same pointer, or equal content).
    std::shared_ptr<const ActiveWeightLayout> source;
    // The bound decode pool its moves were priced against (RuntimeStateSnapshot::decode_pool), held the same way.
    std::shared_ptr<const BoundPool> pool;
  };
  static constexpr size_t kWideCacheCap = 64;  // exact positions make entries per request: bound the memory they hold
  WideCacheKey wide_key(const PlanRequest& req, int rows, int64_t post_ctx, uint64_t home_hash);
  // The stored plan that answers `req` (counted as a hit or a miss), and the keeping of a new one.
  std::optional<UnifiedPlan> serve_wide(const WideCacheKey& key, const PlanRequest& req);
  void store_wide(const WideCacheKey& key, const PlanRequest& req, const PrefillAnswer& answer);

  struct DecodeLayoutCacheEntry {
    std::shared_ptr<const UnifiedPlan> plan;
    uint64_t last_use = 0;  // decode_layout_clock_
  };
  // Every session and every version of the experts' heat makes entries: past the cap the least recently used leaves.
  static constexpr size_t kDecodeLayoutCacheCap = 64;
  std::unordered_map<DecodeLayoutCacheKey, DecodeLayoutCacheEntry, DecodeLayoutCacheKeyHash> decode_layout_cache_;
  uint64_t decode_layout_clock_ = 0;
  std::unordered_map<WideCacheKey, WideCacheEntry, WideCacheKeyHash> wide_cache_;
  uint64_t decode_layout_cache_hits_ = 0;
  uint64_t decode_layout_cache_misses_ = 0;
  uint64_t decode_layout_reuses_ = 0;
  uint64_t wide_cache_hits_ = 0;
  uint64_t wide_cache_misses_ = 0;
  KvGeometryInterner kv_geometries_;  // the cache keys' geometry identities (cleared with the caches)
  // Each model's indexed manifests, built once per structure and movable set (kept across clear_cache(): an index holds
  // no budget or placement, and every solve checks the heat and prices it kept of the last one against its own).
  PlacementIndexCache placement_index_;
};

}  // namespace flyx::plan
