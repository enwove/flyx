// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A prompt pass on the bound decode layout where that layout keeps expert groups in pageable host RAM: the pass
// stages, layer by layer, only the groups its rows route to (the backend's pageable expert stage, as the decode rounds
// do), each layer waiting for its router's ids before its copies.  The prompt's own layout streams every pageable group
// through its arena instead, and publishes twice (its layout, then the decode layout back); a session the bound layout
// was not walked for publishes once first, its own K/V and state objects onto it.  The choice is priced here,
// pure: the copies at one rate on both sides (a pageable group goes through pinned bounce memory either way), the
// routed side with a wait a layer, the other with its two publishes.  The compute is the same on both (the bound
// layout's GEMMs read the bytes the solved layout's would); what it leaves out is the overlap the streamed copies get
// beside the compute, which a short prompt's pass, the only one a bound layout takes, has little of.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <optional>
#include <set>
#include <span>
#include <vector>

#include "core/plan/hand_plan.h"
#include "core/plan/pageable_stage.h"

namespace flyx::plan {

// What one publish of a prompt's own layout costs past its copies, from the times solving that layout and the decode
// layout it returns to took, each from nothing (what the two publishes solve): half their median, so that one solve
// slowed or sped by what else runs does not decide it.  0 without a time.
inline double publish_from_solves_ms(std::vector<double> solves_ms) {
  if (solves_ms.empty()) return 0.0;
  const auto mid = solves_ms.begin() + std::ptrdiff_t(solves_ms.size() / 2);
  std::nth_element(solves_ms.begin(), mid, solves_ms.end());
  return std::max(0.0, *mid) / 2.0;
}

// One expert group the bound layout keeps in pageable host RAM: its layer, its bytes, the share of the layer's routed
// pairs its experts take (the expert heat's), and the layer's routed experts a row (<= 0: unknown, priced as routed).
struct PageableGroupRoute {
  int layer = -1;
  uint64_t bytes = 0;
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
    p.routed_bytes += group_touch_probability(g.share, g.top_k, rows) * double(g.bytes);
    layers.insert(g.layer);
  }
  p.layers = int(layers.size());
  p.routed_ms = double(p.layers) * std::max(wait_ms, 0.0) + p.routed_bytes / copy_bytes_per_ms +
                double(std::max(bound_publishes, 0)) * std::max(publish_ms, 0.0);
  p.own_layout_ms = double(p.all_bytes) / copy_bytes_per_ms + 2.0 * std::max(publish_ms, 0.0);
  return p;
}

// What a decoded token costs on a decode layout whose round plans cost `round_ms` each and give `round_tokens` tokens
// each (plain decoding's round one; a drafter's chain the tokens its acceptance expects; 0: a round not rated): the
// speculation chooser runs the round that gives the most tokens a millisecond, `round` (-1, and 0 ms: none rated).
struct DecodedTokenPrice {
  double ms = 0.0;
  int round = -1;
};
inline DecodedTokenPrice decoded_token_price(std::span<const double> round_ms, std::span<const double> round_tokens) {
  DecodedTokenPrice p;
  double best = 0.0;
  for (size_t i = 0; i < round_ms.size() && i < round_tokens.size(); ++i) {
    if (!(round_ms[i] > 0.0) || !(round_tokens[i] > 0.0) || round_tokens[i] / round_ms[i] <= best) continue;
    best = round_tokens[i] / round_ms[i];
    p = {round_ms[i] / round_tokens[i], int(i)};
  }
  return p;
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
  // Its room narrows the passes of a prompt that fills the served context: not kept, whatever it saves.
  bool narrows_prompt = false;
};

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
  double ms() const { return std::max(0.0, maps_ms) + std::max(0.0, move_back_ms); }
};

// The widest width whose prompt saves more than the room it keeps costs: `tokens` decoded tokens (those of the
// conversation such a prompt starts, DecodeLayoutAmortization::bound_pass_tokens) of what the bytes add to a token on
// the layout that keeps none (`base_token_ms`).  Bytes the layout leaves unused cost nothing (BoundPassSessionPromise
// keeps a width from those its full-context sessions hold); 0: no width pays.
inline int choose_bound_pass_rows(std::span<const BoundPassWidthQuote> quotes, double base_token_ms, int tokens) {
  int best = 0;
  for (const BoundPassWidthQuote& q : quotes) {
    if (!q.saved_ms || q.narrows_prompt || q.rows <= best) continue;
    const double cost = double(std::max(tokens, 0)) * std::max(0.0, q.token_ms - base_token_ms);
    if (*q.saved_ms > cost) best = q.rows;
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
                           TokenExtraMs token_extra_ms, NarrowsPrompt narrows_prompt) {
  int rows = choose_bound_pass_rows(quotes, base_token_ms, tokens);
  while (rows > 0) {
    const auto q = std::find_if(quotes.begin(), quotes.end(), [&](const auto& w) { return w.rows == rows; });
    const size_t i = size_t(q - quotes.begin());
    q->token_ms = std::max(q->token_ms, base_token_ms + token_extra_ms(i));
    if (choose_bound_pass_rows(quotes, base_token_ms, tokens) == rows) {
      q->narrows_prompt = narrows_prompt(i);
      if (!q->narrows_prompt) break;
    }
    rows = choose_bound_pass_rows(quotes, base_token_ms, tokens);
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
  int decode_sessions = 1;     // the sessions the decode layouts are solved for, each keeping its room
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

}  // namespace flyx::plan
