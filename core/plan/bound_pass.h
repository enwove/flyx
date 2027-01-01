// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "core/plan/layout_prices.h"
#include "core/plan/plan_request.h"
#include "core/plan/reply_objective.h"

namespace flyx::plan {

// A prompt pass on the bound decode layout where that layout keeps expert groups in pageable host RAM: the pass
// stages, layer by layer, only the groups its rows route to (the backend's pageable expert stage, as the decode rounds
// do), each layer waiting for its router's ids before its copies.  The prompt's own layout streams every pageable group
// through its arena instead, and publishes twice (its layout, then the decode layout back); a session the bound layout
// was not walked for publishes once first, its own K/V and state objects onto it.  The choice is priced by
// price_bound_pass_stage: the copies at one rate on both sides (a pageable group goes through pinned bounce memory
// either way), the routed side with a wait a layer, the other with its two publishes.  The compute is the same on both
// (the bound layout's GEMMs read the bytes the solved layout's would); what it leaves out is the overlap the streamed
// copies get beside the compute, which a short prompt's pass, the only one a bound layout takes, has little of.

// What one publish of a prompt's own layout costs past its copies, from the times solving that layout and the decode
// layout it returns to took, each from nothing (what the two publishes solve): half their median, so that one solve
// slowed or sped by what else runs does not decide it.  0 without a time.
inline double publish_from_solves_ms(std::vector<double> solves_ms) {
  if (solves_ms.empty()) return 0.0;
  const auto mid = solves_ms.begin() + std::ptrdiff_t(solves_ms.size() / 2);
  std::nth_element(solves_ms.begin(), mid, solves_ms.end());
  return std::max(0.0, *mid) / 2.0;
}

// One expert group the bound layout keeps in pageable host RAM: its layer, its bytes, its experts and the share of the
// layer's routed pairs they take (the expert heat's), and the layer's routed experts a row (<= 0: unknown, priced as
// routed).
struct PageableGroupRoute {
  int layer = -1;
  uint64_t bytes = 0;
  int experts = 1;
  double share = 0.0;
  int top_k = 0;
};

struct BoundPassStagePrice {
  uint64_t all_bytes = 0;      // every pageable group: what the prompt's own layout streams
  double routed_bytes = 0.0;   // the bytes of the groups a pass of `rows` rows is expected to route to
  int layers = 0;              // the layers holding a pageable group: a wait for the router each
  double routed_ms = 0.0;      // the bound pass: its waits, the routed groups' copies and a joining publish
  double own_layout_ms = 0.0;  // the prompt's own layout: every group's copies and its two publishes
  bool pays() const { return layers > 0 && routed_ms < own_layout_ms; }
};

// `copy_bytes_per_ms`: pageable host memory to the device; `wait_ms`: a layer's wait for its router (the ids back to
// the host and the launches after it); `publish_ms`: what a publish costs past its copies (exec::PublishOverhead);
// `bound_publishes`: the publishes the bound side pays first (one where the session's objects join the layout).
inline BoundPassStagePrice price_bound_pass_stage(std::span<const PageableGroupRoute> groups, int rows,
                                                  double copy_bytes_per_ms, double wait_ms, double publish_ms,
                                                  int bound_publishes = 0) {
  BoundPassStagePrice p;
  if (groups.empty() || rows <= 0 || !(copy_bytes_per_ms > 0.0)) return p;
  std::set<int> layers;
  for (const PageableGroupRoute& g : groups) {
    p.all_bytes += g.bytes;
    p.routed_bytes += group_touch_probability(g.share, g.experts, g.top_k, rows) * double(g.bytes);
    layers.insert(g.layer);
  }
  p.layers = int(layers.size());
  p.routed_ms = double(p.layers) * std::max(wait_ms, 0.0) + p.routed_bytes / copy_bytes_per_ms +
                double(std::max(bound_publishes, 0)) * std::max(publish_ms, 0.0);
  p.own_layout_ms = double(p.all_bytes) / copy_bytes_per_ms + 2.0 * std::max(publish_ms, 0.0);
  return p;
}

// The mapping a prompt's own layout does that a pass on the bound layout does not: the granules its walk needs past
// the decode layout's (`own_device_need` and `decode_device_need`, walk_device_need), mapped and made accessible for
// the pass and unmapped by the publish back, at `cycle_ms_per_granule` the three.  What the decode layout's arena
// already maps the pass reuses; the bound pass's room stays mapped in its session.
inline double own_layout_vmm_ms(uint64_t own_device_need, uint64_t decode_device_need, uint64_t granule_bytes,
                                double cycle_ms_per_granule) {
  if (granule_bytes == 0 || own_device_need <= decode_device_need) return 0.0;
  const uint64_t past = own_device_need - decode_device_need;
  return double(past / granule_bytes + (past % granule_bytes != 0)) * std::max(0.0, cycle_ms_per_granule);
}

// What a prompt's own layout costs past its publishes and the copies its pass streams (bound_pass_saving_ms), neither
// of which a pass on the bound layout pays: the granules it maps past the decode layout's (own_layout_vmm_ms), and the
// weights its publish back moves into the decode layout, as the planner prices that layout's move to decode
// (UnifiedPlan::move_to_decode_ms).  Its move in is priced from the weights bound at the time (move_in_ms), which a
// load pricing its room has not bound yet: left out.
struct OwnLayoutExtras {
  double maps_ms = 0.0;
  double move_back_ms = 0.0;
  double unmaps_ms = 0.0;  // of maps_ms, the unmapping, which the publish back does
  double ms() const { return std::max(0.0, maps_ms) + std::max(0.0, move_back_ms); }
};
// Of what a prompt's own layout costs, what comes once its reply's first token is out: the publish back (`publish_ms`),
// the round graphs that drops, its move and its unmapping.
inline double after_first_token_ms(double publish_ms, const OwnLayoutExtras& e) {
  return std::max(publish_ms, 0.0) + kLayoutGraphRecaptureMs + std::max(0.0, e.move_back_ms) +
         std::max(0.0, e.unmaps_ms);
}

// How wide a prompt pass every session keeps room for on its bound decode layout (flyx_seq_layout::bound_pass_rows):
// a width, what keeping it costs decoding and what a prompt of that many rows saves running on that layout.
struct BoundPassWidthQuote {
  int rows = 0;
  uint64_t device_bytes = 0;  // the sessions' bytes past those of sessions that keep none
  double token_ms = 0.0;      // a decoded token on the layout solved with that much less device memory
  // A prompt of `rows` rows on that layout against its own: the pageable groups its own layout streams and its two
  // publishes against the routed groups staged (BoundPassStagePrice), and what else its own layout costs
  // (OwnLayoutExtras: its maps past the decode layout's and its move back).  nullopt: that layout does not serve such
  // a pass (or no layout was solved without the bytes).
  std::optional<double> saved_ms;
  double publish_ms = 0.0;      // a publish past its copies (0: not timed)
  OwnLayoutExtras extras = {};  // what else its prompt's own layout costs
  // Its room narrows the passes of a prompt that fills the served context: not kept, whatever it saves.
  bool narrows_prompt = false;
  // Of saved_ms, how much sooner the prompting reply's first token comes; below 0, how much later.
  double before_first_token_ms() const {
    return saved_ms ? *saved_ms - after_first_token_ms(publish_ms, extras) : 0.0;
  }
};

// The widest width whose prompt saves more, by the objective, than the room it keeps costs: a millisecond saved before
// the prompting reply's first token weighs 1 + first_output_weight, one after it 1, and the room costs `tokens` decoded
// tokens (kPriorPassTokens) of what the bytes add to a token on the layout that keeps none (`base_token_ms`).
// Bytes the layout leaves unused cost nothing (BoundPassSessionPromise keeps a width from those its full-context
// sessions hold); 0: no width pays.
inline int choose_bound_pass_rows(std::span<const BoundPassWidthQuote> quotes, double base_token_ms, int tokens,
                                  double first_output_weight) {
  int best = 0;
  for (const BoundPassWidthQuote& q : quotes) {
    if (!q.saved_ms || q.narrows_prompt || q.rows <= best) continue;
    const double cost = double(std::max(tokens, 0)) * std::max(0.0, q.token_ms - base_token_ms);
    if (*q.saved_ms + first_output_weight * q.before_first_token_ms() > cost) best = q.rows;
  }
  return best;
}

// Whether a prompt of `rows` rows runs narrower passes (or, layer by layer, narrower sub-batches) in `with` than in
// `without`.  Compared as widths: the planner's prices of two widths lie within its error of each other.
inline bool narrower_prompt_passes(const HandPlanShape& with, const HandPlanShape& without, int rows) {
  const auto width = [](int part, int whole) { return part > 0 && part < whole ? part : whole; };
  const int with_pass = width(with.pass_rows, rows), without_pass = width(without.pass_rows, rows);
  if (with_pass != without_pass) return with_pass < without_pass;
  constexpr auto by_layer = interfaces::ManifestOrder::layer_by_layer;
  return with.order == by_layer && without.order == by_layer &&
         width(with.sub_rows, with_pass) < width(without.sub_rows, without_pass);
}

// The width kept: choose_bound_pass_rows' choice, checked at the end of the served context too, where the K/V has taken
// the bytes the layout leaves unused at the start.  Quote i's decoded token costs the dearer of the two positions
// (`token_extra_ms(i)`: what its room adds to one at the end), and one whose room narrows the passes of a prompt that
// fills the context (`narrows_prompt(i)`) is dropped.  Only the widths chosen on the way are priced there.
template <class TokenExtraMs, class NarrowsPrompt>
int settle_bound_pass_rows(std::vector<BoundPassWidthQuote>& quotes, double base_token_ms, int tokens,
                           double first_output_weight, TokenExtraMs token_extra_ms, NarrowsPrompt narrows_prompt) {
  const auto choose = [&] { return choose_bound_pass_rows(quotes, base_token_ms, tokens, first_output_weight); };
  int rows = choose();
  while (rows > 0) {
    const auto q = std::find_if(quotes.begin(), quotes.end(), [&](const auto& w) { return w.rows == rows; });
    const size_t i = size_t(q - quotes.begin());
    q->token_ms = std::max(q->token_ms, base_token_ms + token_extra_ms(i));
    if (choose() == rows) {
      q->narrows_prompt = narrows_prompt(i);
      if (!q->narrows_prompt) break;
    }
    rows = choose();
  }
  return rows;
}

// What the load promises its sessions, against which the room is priced: the full-context sessions it holds without
// the room (Scheduler::load's count) keep their K/V and arenas, the room or not.  The decode layout's budget lacks the
// committed sessions' bills; where the layout holds every weight on the device, what it leaves past them holds more
// sessions at full context, up to `ceiling` (the load's session limit, kDefaultSessions without one).  Where the layout
// keeps weights off the device, that budget is the weights' (more experts would take it): the committed sessions are
// the promise, their K/V paged in beside the weights, and their room displaces weights, which the rounds price.
struct BoundPassSessionPromise {
  uint64_t decode_budget = 0;  // the decode layout's device budget without the room (0: unbounded)
  uint64_t held_bytes = 0;     // what the decode layout solved in that budget holds
  bool holds_every_weight = false;
  uint64_t session_bytes = 0;  // a session's device bytes at full context, its K/V included, without the room
  uint64_t bill_bytes = 0;     // of those, what the decode budget already lacks for each committed session
  int committed_sessions = 1;  // the sessions the load commits
  int decode_sessions = 1;     // the sessions that may decode together, each keeping its room
  int ceiling = 1;             // the most sessions the load serves

  // The device bytes past the weights that sessions may take: the budget the layout leaves unused and the committed
  // sessions' bills (0 where the layout keeps weights off the device).
  uint64_t beside_weights() const {
    if (!holds_every_weight || decode_budget == 0) return 0;
    const uint64_t committed = uint64_t(std::max(committed_sessions, 1));
    const uint64_t bills = bill_bytes > UINT64_MAX / committed ? UINT64_MAX : bill_bytes * committed;
    const uint64_t room = decode_budget > UINT64_MAX - bills ? UINT64_MAX : decode_budget + bills;
    return room > held_bytes ? room - held_bytes : 0;
  }
  // The full-context sessions the load holds without the room: as many as fit beside every weight, at least the
  // committed ones, at most `ceiling`.
  int full_sessions() const {
    const int committed = std::max(committed_sessions, 1);
    if (session_bytes == 0) return committed;
    return int(std::clamp<uint64_t>(beside_weights() / session_bytes, uint64_t(committed),
                                    uint64_t(std::max(ceiling, committed))));
  }
  // The decode layout's budget where every session keeps `room` bytes: the decode sessions' rooms off it.  nullopt:
  // nothing would be left, or the full-context sessions that fit beside every weight would no longer fit there with
  // their rooms; unbounded where the budget is.
  std::optional<uint64_t> budget_with_room(uint64_t room) const {
    if (decode_budget == 0) return 0;
    const double full = double(full_sessions());
    if (full * double(session_bytes) <= double(beside_weights()) &&
        full * (double(session_bytes) + double(room)) > double(beside_weights()))
      return std::nullopt;
    const double left = double(decode_budget) - double(std::max(decode_sessions, 1)) * double(room);
    if (!(left >= 1.0)) return std::nullopt;
    return uint64_t(left);
  }
};

// Whether a prompt pass of `rows` rows reads every weight of decode layout `d` where its own layout would put it
// (stay_home_weight_keep, cold experts read in place) and where the decode rounds read it: on the device, or in place
// from pinned host memory on the GPU.  Then the pass costs what that layout would, short of the publishes; the variant
// that streams cold experts is the planner's alone (a pass on the decode layout reads them in place).  Expert groups in
// pageable host memory where `stage_pageable_experts` (the pass stages the ones its rows route to, as the rounds do:
// price_bound_pass_stage); not any other weight there, one the CPU computes (the pass would run every row's cold
// experts there), one streamed (the decode dense ring serves rounds alone), or a dense layer in host memory under a
// pass wider than a round.
bool pass_reads_decode_weights(const UnifiedPlan& d, const RuntimeStateSnapshot& st, int rows,
                               bool stage_pageable_experts);

// A prompt the bound decode layout may take, as its home or to run on: no hand plan or chosen shapes, its weights in
// memory, within the session's prefill rows, and narrower than the shapes the planner solves unless its session keeps
// room for it on the layout (WorkBatch::bound_pass_rows).
bool prompt_may_take_layout(const PlanRequest& req);

// A prompt pass of `rows` rows on decode layout `d` over the expert groups `d` keeps in pageable host memory
// (price_bound_pass_stage): its routed groups' expected bytes from the heat's shares (the prior's or an even share
// without one), each layer's top_k from the work estimate, the copies at the measured pageable rate, a layer's wait for
// its router as two launches, the publishes of the prompt's own layout at what a publish has cost past its copies.
// `stage_holds`: whether the stage the layout was priced with (WalkResult::pageable_stage_bytes) holds such a pass's
// routed groups in every layer, so that the backend never grows it past the plan.  `publishes`: those the pass pays
// first (one where the session's objects join the layout).  No groups: a price of 0 layers.
BoundPassStagePrice bound_pass_pageable_price(const UnifiedPlan& d, const PlanRequest& req, int rows,
                                              bool* stage_holds, int publishes);

// What a prompt pass of `rows` rows saves running on decode layout `d` rather than on a layout of its own, at `req`'s
// rates, heat and publish overhead (BoundPassStagePrice: every pageable group its own layout streams and its two
// publishes, against the routed groups staged), and the round graphs its own layout's publish back drops
// (kLayoutGraphRecaptureMs): nullopt where `d` does not serve such a pass (a weight where the pass would not read it
// as the rounds do, or a stage too small for its routed groups).
std::optional<double> bound_pass_saving_ms(const UnifiedPlan& d, const PlanRequest& req, int rows);

// What prices the room for prompt passes (UnifiedPlanner::bound_pass_room).
//
// Where no publish has been measured, solving a prompt's own layout from nothing is timed kPublishSolves times and the
// median taken (publish_from_solves_ms), so that the same load keeps the same width.
inline constexpr int kPublishSolves = 3;
// The prompt that fills the served context is solved for its last kFullPromptRows rows, in so many walks and so many
// passes on the decode layout at most (PrefillSearchPolicy).
inline constexpr int kFullPromptRows = 262144;
inline constexpr size_t kFullPromptWalks = 1024, kFullPromptStayPasses = 256;
// The sessions that decode together, each keeping the room, where the load's session limit is automatic.
inline constexpr int kAutomaticDecodeSessions = 2;
// A session's device bytes at full context, those it is billed of them (session_device_bill), and those it maps outside
// the manifest as it grows, which no bill holds (flyx_seq_size::demand_device: the MTP layer's K/V).
struct SessionBytes {
  uint64_t device = 0, bill = 0, demand = 0;
};
// What the caller knows of the load.
struct BoundPassFacts {
  PrefillBudgets decode_budgets;  // the decode layouts' without the room
  int committed_sessions = 0;     // the sessions the load commits
  int session_limit = 0;          // the sessions the load is asked to serve at most (0: automatic)
  int default_sessions = 0;       // the most it serves where that is automatic
  int widest_rows = 0;            // no pass is wider (the options', the backend's, the context's, a hosted ring's)
  int max_ctx = 0;                // the served context
  int prefill_chunk = 0;          // an explicit prefill_chunk (0: none): no pass and no sub-batch is wider
  std::optional<VmmCostModel> vmm;  // what mapping costs, as measured
  bool publish_observed = false;  // a publish has been measured: none is timed here, the request's cost stands
};
// What the caller builds, reads or times when asked, on the calling thread; none weighs.
struct BoundPassBuilders {
  // A session that keeps room for passes of `rows` rows (0: none); nullopt: the backend refused.
  std::function<std::optional<SessionBytes>(int rows)> session_bytes;
  std::function<WorkBatch(int rows, int64_t pos, bool decode)> work;  // a batch of `rows` rows from position `pos`
  std::function<PlanRequest(const WorkBatch& work)> request;        // its request, the runtime state in it
  std::function<double(const std::function<void()>& run)> time_ms;  // runs `run`: how long it took, in ms
};
// The room chosen, with what its log line prints.
struct BoundPassRoom {
  bool priced = false;    // a session's bytes were read
  int rows = 0;           // the widest pass every session keeps room for (0: none)
  int full_sessions = 0;  // the full-context sessions the load holds without it (BoundPassSessionPromise)
  uint64_t sessions = 0;  // the sessions its bytes are counted for: those, or the decode layouts', the more
  int tokens = 0;         // the decoded tokens it was weighed over (kPriorPassTokens)
  double first_output_weight = 0.0;         // the load's prior's, at which its saving was weighed
  DecodedTokenPrice base;                   // a decoded token without it
  std::vector<double> round_tokens;         // layout_round_tokens
  std::vector<BoundPassWidthQuote> quotes;  // each width priced, the narrowest first
};

}  // namespace flyx::plan
