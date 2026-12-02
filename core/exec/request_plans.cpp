// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The engine's per-request plans (core/plan/request_plan.h): at a request's boundary, the expert residency and the
// session placement its expected length runs fastest on, moved to where the move pays.
//
// A move, while the request is the only generation and before its request boundary opens (the backend changes
// residency at quiescence alone):
//   1. the session's state to host memory and its sequence released (Session::detach), its room the engine's again;
//   2. the residency (set_expert_residency), the weights' lease and the K/V's host budget following the pages;
//   3. the session placed in the room now left (plan::place_in_room, the session's context and AUTO switch kept) where
//      that prices as the plan did, and its state loaded there (Session::attach).  Else every step undone: the split
//      it left (the weights' bytes no more than before), the layout it left and its state there, the request served
//      on the plan it had.  A session is never left without a sequence while its old layout fits.
// Other sessions are never moved: growing experts takes free device memory alone, so a short request in another
// session never takes a long conversation's copies (a short device is a keep).  Every plan gives the same tokens:
// expert pages and K/V positions read the same bits wherever they are on the mapped path.
#include <algorithm>
#include <limits>
#include <cmath>
#include <cstdio>

#include "core/exec/engine.h"
#include "core/exec/generation.h"
#include "core/os/log.h"
#include "core/plan/residency_fitter.h"
#include "core/session/session.h"

namespace flyx {

namespace {

// Hand-picked (docs/design/weight-offload.md, "Per-request plans"): no measurement gives them.
constexpr size_t kRecentRequests = 8;   // the requests a boundary expects the next ones from
constexpr size_t kPlanChanges = 32;     // the changes kept for the telemetry
constexpr double kObserved = 0.3;       // a request's weight in the EWMAs of its figures
constexpr size_t kRefusedMoves = 8;     // the undone or refused moves remembered (plan_refused)
constexpr size_t kRecentMoves = 8;      // the moves' measurements a move's price follows (their lower median)

// The lower median of `samples` (none: 0): one measurement far off, a move another program slowed, does not set it;
// as many as half of the recent ones do.
double lower_median(const std::deque<double>& samples) {
  if (samples.empty()) return 0;
  std::vector<double> v(samples.begin(), samples.end());
  const size_t at = (v.size() - 1) / 2;
  std::nth_element(v.begin(), v.begin() + std::ptrdiff_t(at), v.end());
  return v[at];
}

// The link a move is priced with: a width change's own time beside its pages' where it changes the passes' width
// (plan::switch_ms scales the fixed part by switch_scale, so the width's goes in unscaled), and no sequence relayout
// cost where the move stays in place.
plan::LinkModel priced_move(plan::LinkModel link, bool width, bool in_place = false) {
  if (width) link.switch_fixed_ms += link.width_ms / std::max(1.0, link.switch_scale);
  if (in_place) link.relayout_ms = 0;
  return link;
}
constexpr int kLeastLearnRounds = 16;   // decode rounds a request needs to teach the cold cost
constexpr size_t kRoundSamples = 16;    // the requests' rounds the cold cost is fitted over

std::string layout_text(int experts, const plan::PlanPoint& p) {
  char s[200];
  std::snprintf(s, sizeof s, "%d experts a layer, %d-row prefill passes, %d exact positions on the GPU, %d copies in "
                "host memory", experts, p.rows, p.device_positions, p.hosted);
  return s;
}

}  // namespace

std::optional<std::pair<uint64_t, uint64_t>> Engine::plan_weights_at(int experts) const {
  std::lock_guard<std::mutex> lock(plan_mu_);
  if (const auto it = plan_weights_.find(experts); it != plan_weights_.end()) return it->second;
  flyx_open_options o = dyn_.open;
  o.options = dyn_.open_text.c_str();
  o.gpu_experts_plus_one = flyx_encode_cap(experts);
  flyx_load_estimate e{};
  if (!api_->estimate_load ||
      api_->estimate_load(&model_->desc(), &o, dyn_.estimate_free, dyn_.estimate_total, &e) != 0)
    return std::nullopt;
  const std::pair<uint64_t, uint64_t> w{e.weights_bytes + e.min_runtime_bytes,
                                        e.offload_pinned_bytes + e.offload_pageable_bytes};
  plan_weights_.emplace(experts, w);
  return w;
}

plan::PlanPoint Engine::plan_point(const plan::SessionPlan& session, int experts) const {
  const flyx_seq_layout& l = session.layout;
  return {experts, std::min(l.device_positions, l.max_ctx), std::min(l.copy_host, session.size.copies),
          session.size.strata_from, prefill_chunk_, double(session.size.qsa_round_bytes),
          double(session.size.qsa_prompt_bytes)};
}

std::vector<int> Engine::plan_widths() const {
  std::vector<int> w;
  if (dyn_.widths && dyn_.base_rows > FLYX_MAX_ROWS)
    for (int r = dyn_.base_rows; r <= std::min(opt_.max_ctx, 4096); r *= 2) w.push_back(r);
  if (std::find(w.begin(), w.end(), prefill_chunk_) == w.end()) w.push_back(prefill_chunk_);
  std::sort(w.begin(), w.end());
  return w;
}

uint64_t Engine::workspace_at(int rows) const {
  if (const auto it = workspace_at_.find(rows); it != workspace_at_.end()) return it->second;
  if (workspace_at_.empty()) return budget_.workspace.bytes();
  if (workspace_at_.size() == 1) {
    const auto& [r, b] = *workspace_at_.begin();
    return uint64_t(double(b) * rows / std::max(1, r));
  }
  // The two measured widths nearest `rows`: below and above it where it lies between, else the two nearest on its side.
  auto hi = workspace_at_.lower_bound(rows);
  if (hi == workspace_at_.begin()) ++hi;
  if (hi == workspace_at_.end()) --hi;
  const auto lo = std::prev(hi);
  const double slope = (double(hi->second) - double(lo->second)) / double(hi->first - lo->first);
  return uint64_t(std::max(0.0, double(lo->second) + slope * double(rows - lo->first)));
}

bool Engine::set_pass_rows(int rows, std::string* err) {
  if (rows == prefill_chunk_) return true;
  const int had = prefill_chunk_, base = dyn_.base_rows > 0 ? dyn_.base_rows : prefill_base();
  auto take = [&](flyx_plan* plan, int plan_rows) {
    api_->plan_free(plans_.prefill);
    plans_.prefill = plan;
    prefill_chunk_ = plan_rows;
    unmerged_chunk_ = plan_rows > base ? base : 0;
  };
  bool changed = false;
  if (flyx_plan* next = nullptr; plan::lower_prefill(api_, bm_, *model_, rows, &next) == 0) {
    take(next, rows);
    changed = true;
    // Narrower: lowered again now that the wider plan is gone, so the shared buffers follow it down.
    if (rows < had)
      if (flyx_plan* again = nullptr; plan::lower_prefill(api_, bm_, *model_, rows, &again) == 0) take(again, rows);
  } else {
    const char* detail = api_->last_error();
    *err = "prefill passes of " + std::to_string(rows) + " rows: " + (detail && *detail ? detail : "refused");
  }
  // The buffers there for the passes the engine runs.  A lowering refused part way can leave the backend without
  // them: the old ones go before the new ones are made, and the device may hold less room than before (a slab a
  // session still maps keeps its pages; pages a move just gave back): a request then copied its tokens to a null
  // buffer, and a session made meanwhile held passes of the backend's floor.  The passes as they are now lowered
  // again, else as they were, else the load's own.
  // Gone: the workspace under the load's own at its passes (the narrowest any plan takes; the workspace counts the
  // multimodal staging too, so it is not 0 without the buffers).
  flyx_memory_info mi{};
  const auto at_load = workspace_at_.find(base);
  const uint64_t least = at_load != workspace_at_.end() ? at_load->second : 1;
  if (api_->memory && api_->memory(bm_, &mi) == 0 && mi.workspace < least) {
    bool made = false;
    for (const int again_rows : {prefill_chunk_, had, base}) {
      flyx_plan* again = nullptr;
      if (plan::lower_prefill(api_, bm_, *model_, again_rows, &again) != 0) continue;
      take(again, again_rows);
      if (err) *err += "; the buffers made again for " + std::to_string(again_rows) + " rows";
      made = true;
      break;
    }
    if (!made) log::error("flyx: prefill passes of %d rows left no prefill buffers, and none could be made again", rows);
    changed = changed && made && prefill_chunk_ == rows;
  }
  // The workspace's lease and the sessions' room follow the buffers.
  if (api_->memory && api_->memory(bm_, &mi) == 0) {
    const uint64_t before = budget_.workspace.bytes();
    std::string why;
    if (mi.workspace != before && !ledger_.resize(&budget_.workspace, mi.workspace, &why))
      log::warn("flyx: the workspace's lease after prefill passes of %d rows: %s", prefill_chunk_, why.c_str());
    if (mi.workspace > before) budget_.sessions_room -= std::min(budget_.sessions_room, mi.workspace - before);
    else budget_.sessions_room += before - mi.workspace;
    if (mi.workspace >= least) workspace_at_[prefill_chunk_] = mi.workspace;
  }
  return changed;
}

std::string Engine::plan_text(const plan::PlanPoint& p) const { return layout_text(p.experts, p); }

uint64_t Engine::plan_epoch() const {
  std::lock_guard<std::mutex> lock(plan_mu_);
  return dyn_.epoch;
}

std::vector<Engine::PlanChange> Engine::plan_changes() const {
  std::lock_guard<std::mutex> lock(plan_mu_);
  return {dyn_.changes.begin(), dyn_.changes.end()};
}

Engine::PlanFacts Engine::plan_facts(const plan::SessionPlan& session) const {
  std::lock_guard<std::mutex> lock(plan_mu_);
  PlanFacts f;
  f.epoch = dyn_.epoch;
  f.experts = dyn_.experts;
  f.layout = session.layout;
  f.copies = session.size.copies;
  f.qsa_round = double(session.size.qsa_round_bytes);
  f.qsa_prompt = double(session.size.qsa_prompt_bytes);
  f.strata_from = session.size.strata_from;
  f.rows = prefill_chunk_;
  return f;
}

bool Engine::plan_follow_weights(uint64_t weights, std::string* why) {
  // What the device holds more (or less) than at load: the lease that much more, the sessions' room that much less,
  // and the experts' pinned pages on the host that much fewer (more), the K/V's host budget up to the load's (down).
  const int64_t more = int64_t(weights) - int64_t(dyn_.weights_at_load);
  const uint64_t lease = uint64_t(std::max<int64_t>(0, int64_t(dyn_.lease_at_load) + more));
  budget_.sessions_room = uint64_t(std::max<int64_t>(0, int64_t(dyn_.room_at_load) - more));
  const uint64_t new_host =
      uint64_t(std::clamp<int64_t>(int64_t(dyn_.host_at_load) + more, 0, int64_t(dyn_.host_at_load)));
  host_ledger_.set_budget(new_host);
  host_pageable_budget_ = std::min(dyn_.host_pageable_at_load, new_host);
  return ledger_.resize(&budget_.weights, lease, why, /*past_budget=*/true);
}

bool Engine::plan_candidate(const plan::SessionPlan& session, bool own_held, int experts, int rows,
                            plan::PlanPoint* point, plan::SessionPlan* placed, uint64_t* room_left, bool keep) const {
  const auto now = plan_weights_at(dyn_.experts), w = plan_weights_at(experts);
  if (!now || !w) return false;
  // What a ledger does not hold for others: its budget less their leases, the session's own counted free where it
  // holds it (a ledger past its budget, a lease recording what the device holds, has none; one of no budget grants
  // every lease, and the session keeps its own).
  auto room_of = [](const ResourceLedger& l, uint64_t own) {
    const uint64_t used = l.used(), others = used - std::min(used, own);
    return l.budget() > others ? l.budget() - others : l.budget() ? 0 : own;
  };
  // The room the session would have: that, and what the split and the prefill passes' shared buffers give back or take.
  uint64_t room = ledger_.budget() ? room_of(ledger_, own_held ? session.size.device : 0) : UINT64_MAX / 2;
  // Narrower passes give back the workspace past what they take and what a session's own use keeps (ws_kept_).
  const uint64_t ws_now = budget_.workspace.bytes(),
                 ws = rows == prefill_chunk_ ? ws_now : std::max(workspace_at(rows), std::min(ws_now, ws_kept_));
  const int64_t grows = int64_t(w->first) - int64_t(now->first) + (int64_t(ws) - int64_t(ws_now)) +
                        (w->first > now->first ? int64_t(dyn_.overshoot) : 0);
  if (grows > 0) {
    if (uint64_t(grows) >= room) return false;
    room -= uint64_t(grows);
  } else {
    room += uint64_t(-grows);
  }
  // The session itself takes no more than its share either: with more than one full-context session planned, the
  // others keep theirs of the sessions' room at the split (a long turn's session placed at twice the load's positions
  // at the same split left the second conversation waiting for its whole generation, or evicting it).
  if (ledger_.budget() && dyn_.planned > 1) {
    const int64_t share = int64_t(budget_.sessions_room) - grows -
                          int64_t(dyn_.planned - 1) * int64_t(full_session_.size.device);
    if (share <= 0) return false;
    room = std::min(room, uint64_t(share));
  }
  // The host memory: the K/V's budget not held for others, less what the split's offloaded weights take more.
  uint64_t host = room_of(host_ledger_, own_held ? session.size.host : 0);
  if (w->second > now->second) {
    const uint64_t more = w->second - now->second;
    if (more >= host) return false;
    host -= more;
  }
  const uint64_t own_unmapped =
      own_held && session.size.host > session.size.host_mapped ? session.size.host - session.size.host_mapped : 0;
  const uint64_t used_unmapped = host_unmapped_.load();
  const uint64_t other_unmapped = used_unmapped - std::min(used_unmapped, own_unmapped);
  const uint64_t host_pg = std::min(host, host_pageable_budget_ > other_unmapped
                                              ? host_pageable_budget_ - other_unmapped
                                              : 0);
  flyx_seq_layout l{};
  flyx_seq_size sz{};
  if (keep) {
    // Where it is, its bill as it is: its sequence kept, so no wider passes than it holds; narrower ones give back
    // what a session's strata pool does not keep of the buffers (ws above).
    if (room < session.size.device || host < session.size.host) return false;
    l = session.layout;
    sz = session.size;
  } else if (!plan::place_in_room(api_, bm_, dyn_.tiers, budget_, room, host, &l, &sz, session.layout.max_ctx,
                                  session.layout.strata_from, host_pg)) {
    return false;
  }
  // A plan that takes room (more experts, wider passes) leaves the full-context sessions the load planned
  // (dyn_.planned) their room at the load's placement, as the load's widening does (widen_prefill): a request admitted
  // later sizes a new or grown session by that placement (full_session, plan_for_capacity), so a split that took the
  // room left a conversation growing past its capacity waiting for memory nothing frees (a 128K-token one at 113
  // experts a layer where the load had 112 queued until its 600 s limit).  The room further sessions have, not the
  // planned ones', goes to the experts and the passes.  At the split and passes it is at it also holds a move whose
  // pages took more than their estimate (plan_move then undoes it).
  if (grows >= 0 && ledger_.budget() && int64_t(budget_.sessions_room) - grows < int64_t(dyn_.planned_room))
    return false;
  placed->layout = l;
  placed->size = sz;
  *point = plan_point(*placed, experts);
  point->rows = rows;
  *room_left = room > sz.device ? room - sz.device : 0;
  return true;
}

bool Engine::plan_refused(const plan::SessionPlan& session, const plan::PlanPoint& to) const {
  const plan::PlanPoint now = plan_point(session, dyn_.experts);
  const int to_rows = to.rows > 0 ? to.rows : prefill_chunk_;
  const uint64_t available = ledger_.available();
  // The device's free memory within what one expert a layer takes at the split: a room no other split fits in is the
  // same room (a session's lease grown by a few positions, the pages' bytes a little past their estimate).
  const int e = dyn_.experts;
  const auto a = plan_weights_at(e > 0 ? e - 1 : e), b = plan_weights_at(e > 0 ? e : e + 1);
  const uint64_t same = a && b ? (a->first > b->first ? a->first - b->first : b->first - a->first) : 0;
  std::lock_guard<std::mutex> lock(plan_mu_);
  for (const DynamicPlans::Refused& r : dyn_.refused) {
    const uint64_t apart = r.available > available ? r.available - available : available - r.available;
    // A split the device ran short of part way: none as large either (the device had less room than its ledger, by
    // an amount a refusal does not tell), so a later request tries a smaller one instead of the next large one.
    const bool target = r.short_of_room
                            ? to.experts >= r.experts && to.experts > dyn_.experts
                            : r.experts == to.experts && r.rows == to_rows && r.to_positions == to.device_positions &&
                                  r.to_hosted == to.hosted;
    if (target && r.from_experts == dyn_.experts && r.from_rows == prefill_chunk_ &&
        r.positions == now.device_positions && r.hosted == now.hosted && apart <= same)
      return true;
  }
  return false;
}

bool Engine::plan_fits(const plan::SessionPlan& session, int experts, int rows) const {
  if (!dyn_.on) return false;
  plan::PlanPoint p;
  plan::SessionPlan placed;
  uint64_t room_left = 0;
  return plan_candidate(session, true, experts, rows, &p, &placed, &room_left);
}

Engine::PlanEstimate Engine::plan_estimate(const PlanQuery& q, const plan::SessionPlan& session) const {
  PlanEstimate e;
  if (!dyn_.on) return e.why = dyn_.off_why, e;
  if (flyx_memory_info mi{}; api_->memory && api_->memory(bm_, &mi) == 0) ws_kept_ = mi.workspace_kept;
  if (q.cpu_path) return e.why = "cold experts on the CPU: the split changes the tokens", e;
  if (q.drafter == PlanQuery::Drafter::kReleased)
    return e.why = "a released drafter's weights are not priced (the engine keeps its drafter)", e;
  plan::RequestSpan span;
  plan::LinkModel link;
  std::deque<plan::RequestSpan> recent;
  int experts = 0;
  plan::JointShape shape;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    link = dyn_.link;
    recent = dyn_.recent;
    experts = dyn_.experts;
    shape = dyn_.shape;
    const double output = dyn_.output_ewma > 0 ? dyn_.output_ewma : double(plan::kReplyGuess);
    span.reused = std::clamp(q.reused, 0, q.prompt);
    span.begin = q.prompt;
    span.end = q.expected_length > 0 ? q.expected_length : q.prompt + int(output);
    span.end = std::min(std::max(span.end, span.begin), session.layout.max_ctx);
    span.chunk = prefill_chunk_;
    span.rows = q.drafter == PlanQuery::Drafter::kOff ? 1 : std::max(1, int(std::lround(dyn_.rows)));
    span.tokens_per_round = q.drafter == PlanQuery::Drafter::kOff ? 1 : dyn_.tokens_per_round;
  }
  const plan::PlanPoint now = plan_point(session, experts);
  // The splits from the most down, on a grid of about sixteen steps and then around the best of them, each with its
  // prefill passes at the widths the room it leaves holds (plan_widths: whole passes of the load's joined, so every
  // width gives the load's bits): the cheapest by the request's link time, the most experts within a tie, then the
  // passes as they are.  Each is a real placement (seq_size), so the grid keeps a boundary's cost to a few hundred.
  // Fewer experts past one whose session hosts no copy, reads every position below the switch on the GPU and has the
  // widest passes only read more cold experts.
  double best_ms = plan::request_cost(shape, now, span, link).total();
  int best = experts, best_rows = prefill_chunk_;
  plan::PlanPoint best_point = now;
  plan::SessionPlan best_session = session;
  uint64_t best_room = 0;
  const std::vector<int> widths = plan_widths();
  std::vector<char> priced(size_t(std::max(0, dyn_.high)) + 1, 0);
  // The session's sequence: the rows its passes hold, and whether this request continues its state.  A sequence made
  // for other rows takes no snapshot of that state (the backend sizes a sliding window's ring by them), so a continued
  // state moves to another placement only at its own sequence's rows; at any width it can stay where it is.  And a
  // session placed anew changes its placement or its rows, never both: a state made after either comes back across it
  // alone (a document's plan that took 2,048-row passes and 8,192 positions on the GPU left its conversation's turns
  // at 94 experts a layer where the load had 114, their decode 20-25% slower).
  const int seq_rows = q.session_rows > 0 ? q.session_rows : prefill_chunk_;
  const bool continues = span.reused > 0;
  auto consider = [&](int n) {  // false: fewer experts than n cannot do better
    if (n < 0 || n > dyn_.high || priced[size_t(n)]) return true;
    priced[size_t(n)] = 1;
    bool ideal = false;
    for (const int rows : widths) {
      plan::PlanPoint p;
      plan::SessionPlan placed;
      uint64_t room_left = 0;
      // In place first (its sequence and state kept: within a tie it stays the choice), then placed anew.
      for (const bool keep : {true, false}) {
        if (keep ? rows > seq_rows : continues && rows != seq_rows) continue;
        const bool same_place = keep || rows != seq_rows;  // placed anew at other rows: where it is
        if (!plan_candidate(session, true, n, rows, &p, &placed, &room_left, same_place)) {
          if (opt_.verbose)
            log::info("flyx: request plan candidate %d experts, %d-row passes%s: does not fit", n, rows,
                      keep ? ", in place" : "");
          continue;
        }
        // A move undone from here before (its split, passes and placement: at the split it is at too, a placement
        // whose new sequence took no snapshot of the state, say) is not chosen again.
        const bool moves = n != experts || rows != prefill_chunk_ || p.device_positions != now.device_positions ||
                           p.hosted != now.hosted;
        if (moves && plan_refused(session, p)) {
          if (opt_.verbose) log::info("flyx: request plan candidate %s: undone from here before", plan_text(p).c_str());
          continue;
        }
        const double ms = plan::request_cost(shape, p, span, link).total();
        if (opt_.verbose)
          log::info("flyx: request plan candidate %s%s: %.1f ms (best %.1f ms)", plan_text(p).c_str(),
                    keep ? ", in place" : "", ms, best_ms);
        if (n == experts && rows == prefill_chunk_) best_room = room_left;
        const bool tie = ms <= best_ms * (1.0 + plan::kJointTie);
        if (ms < best_ms * (1.0 - plan::kJointTie) ||
            (tie && (n > best || (n == best && rows == prefill_chunk_ && best_rows != prefill_chunk_)))) {
          best_ms = std::min(best_ms, ms);
          best = n;
          best_rows = rows;
          best_point = p;
          best_session = placed;
          best_room = room_left;
        }
        ideal = ideal || (rows == widths.back() && p.hosted == 0 &&
                          p.device_positions >= std::min(span.end, p.strata_from));
      }
    }
    return !ideal;
  };
  const int step = std::max(1, dyn_.high / 16);
  for (int n = dyn_.high; n >= 0; n -= step)
    if (!consider(n)) break;
  consider(experts);
  for (int n = std::min(dyn_.high, best + step - 1); n > best - step && n >= 0; --n)
    if (!consider(n)) break;
  e.ok = true;
  e.experts = best;
  e.rows = best_rows;
  e.copies_host = best_point.hosted;
  e.copies_gpu = std::max(0, best_session.size.copies - best_point.hosted);
  e.device_positions = best_point.device_positions;
  e.strata_from = best_point.strata_from;
  e.qsa_round = best_point.qsa_round;
  e.qsa_prompt = best_point.qsa_prompt;
  e.room_left = best_room;
  e.gate4 = true;  // mapped experts: every split and placement gives the same tokens
  e.session = best_session;
  e.span = span;
  e.request_ms = best_ms;
  const auto from = plan_weights_at(experts), to = plan_weights_at(best);
  const uint64_t pages = from && to ? (from->first > to->first ? from->first - to->first : to->first - from->first) : 0;
  const bool moves = best != experts || best_rows != prefill_chunk_ ||
                     best_point.device_positions != now.device_positions || best_point.hosted != now.hosted;
  // In place where the session's placement stays and its sequence holds the passes' rows, and narrower passes free
  // their buffers (a session with copies in host memory keeps the slab it overlays: plan_move would find no room).
  e.in_place = moves && best_point.device_positions == now.device_positions && best_point.hosted == now.hosted &&
               best_rows <= seq_rows;
  const uint64_t state = moves && !e.in_place ? uint64_t(span.reused) * shape.kv_bytes : 0;
  e.state_bytes = state;
  e.link_bytes = pages + 2 * state;
  e.graph_rebuilds = moves && !e.in_place ? 1 : 0;
  const plan::LinkModel move_link = priced_move(link, best_rows != prefill_chunk_, e.in_place);
  // Its pages at the move's measured price, the state out and back at the state's own rate.
  e.switch_ms = moves ? plan::switch_ms(pages, move_link, state) : 0;
  e.back_ms = e.switch_ms;
  if (moves) {
    std::vector<plan::RequestSpan> past{span};  // requests like this one and the recent ones
    past.insert(past.end(), recent.begin(), recent.end());
    // A later request loses at most a move back where it can come back from the plan: one continuing this request's
    // state only in place where the plan widens the passes (its sequence holds the wider rows), the narrower passes
    // giving back the room the experts take again, less what a session's pool keeps of them (what it keeps now where
    // its copies take less than the buffers, else as much of the wider ones as they take: all of them, priced so).
    // Where it cannot, its loss counts whole: a document's plan that took the experts away for good cost each of its
    // conversation's turns 15-25% of their decode.
    double back_ms = e.switch_ms;
    if (best_rows > prefill_chunk_) {
      const uint64_t ws_now = budget_.workspace.bytes(), ws_best = workspace_at(best_rows);
      const uint64_t kept_after = ws_kept_ < ws_now ? ws_kept_ : ws_best;
      const uint64_t returned = ws_best - std::min(ws_best, std::max(ws_now, kept_after));
      const auto w_now = plan_weights_at(experts), w_best = plan_weights_at(best);
      const uint64_t need = w_now && w_best && w_now->first > w_best->first
                                ? w_now->first - w_best->first + dyn_.overshoot
                                : 0;
      if (need > returned + best_room) back_ms = std::numeric_limits<double>::infinity();
    }
    e.back_ms = back_ms;
    const double later = plan::expected_gain(shape, now, best_point, past.data(), int(past.size()), link,
                                             dyn_.policy.ewma, back_ms);
    e.switch_pays = plan::judge_switch(shape, now, best_point, span, pages, later, move_link, dyn_.policy, false,
                                       state)
                        .go;
  }
  return e;
}

uint64_t Engine::plan_record(PlanChange change) {
  std::lock_guard<std::mutex> lock(plan_mu_);
  if (dyn_.epoch_boundary != dyn_.boundary || dyn_.epoch == 0) {
    ++dyn_.epoch;
    dyn_.epoch_boundary = dyn_.boundary;
  }
  change.epoch = dyn_.epoch;
  dyn_.changes.push_back(std::move(change));
  while (dyn_.changes.size() > kPlanChanges) dyn_.changes.pop_front();
  return dyn_.epoch;
}

void Engine::plan_refresh_routes() {
  if (!api_->expert_cold_routes || dyn_.shape.experts <= 0) return;
  // A decode round's rows (1, a drafter's few) to a prompt pass's (the widest a plan takes).
  std::vector<int> rows;
  std::vector<std::vector<double>> touched;
  for (int r = 1; r <= 4096; r *= 2) {
    std::vector<double> t(size_t(dyn_.shape.experts) + 1);
    const int n = api_->expert_cold_routes(bm_, r, t.data(), int(t.size()));
    if (n <= 0) return;  // no mapped experts: uniform routing's
    t.resize(size_t(n));
    rows.push_back(r);
    touched.push_back(std::move(t));
  }
  if (opt_.verbose) {
    for (const size_t i : {size_t(0), size_t(8)}) {  // a decoded token's, and a 256-row pass's
      std::string text;
      const auto& t = touched[i];
      for (size_t k = 0; k < t.size(); ++k)
        if (k % 8 == 0 || int(k) == dyn_.experts || k + 1 == t.size())
          text += " " + std::to_string(k) + ":" + std::to_string(t[k]).substr(0, 7);
      log::info("flyx: request plan: cold experts %d rows route to at n experts a layer (the placement's profile):%s",
                rows[i], text.c_str());
    }
  }
  std::lock_guard<std::mutex> lock(plan_mu_);
  dyn_.shape.cold_rows = std::move(rows);
  dyn_.shape.cold_touched = std::move(touched);
}

bool Engine::plan_seed_link(std::string* err) {
  const double t0 = os::now_ms();
  double rate = 0;
  if (api_->host_copy_rate && api_->host_copy_rate(bm_, &rate) == 0 && rate > 0) {
    dyn_.link.bytes_per_ms = rate;
  } else {
    measure_link_rate();
    if (link_bytes_per_ms_ > 0) dyn_.link.bytes_per_ms = link_bytes_per_ms_;
  }
  const double t1 = os::now_ms();
  // A session's state through host memory and back: the calibration's scratch state, timed as a move takes it.
  if (calib_times_.state_bytes && calib_times_.state_ms > 0) {
    dyn_.link.state_bytes_per_ms = 2.0 * double(calib_times_.state_bytes) / calib_times_.state_ms;
    dyn_.state_rate_samples.push_back(dyn_.link.state_bytes_per_ms);
  }
  // A prompt pass's own time: the calibration's warm pass of its prompt (its rows in one pass, at the load's split),
  // less the cold experts those rows read at the copy rate (the placement's profile; none where every expert is on the
  // device).  Its rows' own compute stays in it: few (64), and the same for every width a request's rows take.
  if (calib_pass_ms_ > 0 && calib_pass_rows_ > 0) {
    const double rate_now = dyn_.link.bytes_per_ms > 0 ? dyn_.link.bytes_per_ms : plan::kDefaultLinkBytesPerMs;
    const double cold = plan::round_cold_bytes(dyn_.shape, calib_pass_rows_, dyn_.experts) / rate_now;
    dyn_.link.pass_ms = std::max(0.0, calib_pass_ms_ - cold);
  }
  // A move's own rate and fixed time: one expert a layer down (up at none) and back now, before any session (a change
  // and its way back return every plane's pages, a warm start's placement across layers among them; no token
  // changes).  A page's relocation is driver work beside its copy, and a split's pages move beyond the estimates'
  // difference: at the copy rate alone a first request's move from 104 experts a layer to 105 was priced 7 ms and
  // took 1.90 s (766 pages).
  if (const int e = dyn_.experts, other = e > 0 ? e - 1 : e + 1; e >= 0 && other <= dyn_.high) {
    flyx_residency_cost down{}, up{};
    const double m0 = os::now_ms();
    const int rd = api_->set_expert_residency(bm_, other, &down);
    flyx_memory_info at_down{}, at_up{};
    if (rd == 0) api_->memory(bm_, &at_down);
    // Back at the load's split, as a plan's way back is (plan_move): after a change out that landed, or one that
    // stopped with pages moved; a refusal for a moment (a remap, WDDM) tries the same count again, three times.
    int rb = 0;
    if (rd == 0 || down.pages)
      for (int tries = 0; tries < 3 && (rb = api_->set_expert_residency(bm_, e, &up)) < 0; ++tries) {
      }
    const double wall = os::now_ms() - m0;
    if (rb != 0) {
      // The pages at no split a count names: the weights' lease, the sessions' room and the host budget follow what
      // the device holds (a lease short of it counted device pages as free), and plans stop.
      flyx_memory_info now{};
      api_->memory(bm_, &now);
      plan_follow_weights(now.weights, nullptr);
      log::warn("flyx: the request plans' residency seed did not come back to %d experts a layer: %s", e,
                api_->last_error() ? api_->last_error() : "refused");
      if (err) *err = "the residency seed did not come back to the load's split";
      return false;
    }
    if (rd == 0 && e > other) {
      api_->memory(bm_, &at_up);
      const auto lo = plan_weights_at(other), hi = plan_weights_at(e);
      if (lo && hi && at_up.weights > at_down.weights && hi->first > lo->first)
        dyn_.overshoot = std::max<uint64_t>(dyn_.overshoot, (at_up.weights - at_down.weights) -
                                                                std::min(at_up.weights - at_down.weights,
                                                                         hi->first - lo->first));
    }
    const uint64_t bytes = down.bytes + up.bytes;
    const double copy_ms = down.ms + up.ms;
    if (rd == 0 && bytes > 0 && copy_ms > 0) {
      dyn_.link.switch_bytes_per_ms = double(bytes) / copy_ms;
      dyn_.link.switch_fixed_ms = std::max(0.0, wall - copy_ms) / 2;
    }
  }
  // A width change's own time: a prefill plan of the load's rows lowered twice (a narrower width lowers it again so the
  // buffers follow it down), the buffers as they are; moves then raise it to what theirs take.
  if (dyn_.widths) {
    const double w0 = os::now_ms();
    for (int k = 0; k < 2; ++k)
      if (flyx_plan* p = nullptr; plan::lower_prefill(api_, bm_, *model_, prefill_chunk_, &p) == 0) api_->plan_free(p);
    dyn_.link.width_ms = os::now_ms() - w0;
  }
  if (opt_.verbose)
    log::info("flyx: request plans' link: copies %.1f GB/s (measured in %.0f ms), a move's pages %.1f GB/s and %.0f ms "
              "beside them (one expert a layer down and back in %.0f ms, up %.0f MB past its estimate), a prompt pass "
              "%.1f ms beside its rows and reads (%d rows timed in %.1f ms at load), a width change %.0f ms",
              dyn_.link.bytes_per_ms / 1e6, t1 - t0, dyn_.link.switch_bytes_per_ms / 1e6, dyn_.link.switch_fixed_ms,
              os::now_ms() - t1, dyn_.overshoot / 1e6, dyn_.link.pass_ms, calib_pass_rows_, calib_pass_ms_,
              dyn_.link.width_ms);
  return true;
}

bool Engine::plan_boundary(Session& s, const GenerateRequest& req, int reused, std::string* note) {
  note->clear();
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    ++dyn_.boundary;
  }
  if (!dyn_.on || !s.seq()) return false;
  plan_refresh_routes();  // the profile the placement ranks by now: the decode rounds' cold routes at every split
  if (generations() != 1) return *note = "kept: other generations run", false;
  const plan::SessionPlan current = s.plan();
  PlanQuery q;
  q.prompt = static_cast<int>(req.prompt.size());
  q.reused = reused;
  q.session_rows = s.seq_rows();
  if (req.max_new_tokens > 0) q.expected_length = q.prompt + req.max_new_tokens;
  const double decided = os::now_ms();
  const PlanEstimate est = plan_estimate(q, current);
  const plan::PlanPoint now = plan_point(current, dyn_.experts);
  const double estimate_ms = os::now_ms() - decided;
  if (opt_.verbose) log::info("flyx: request plan estimated in %.1f ms", estimate_ms);
  if (!est.ok) return *note = "kept: " + est.why, false;
  if (est.experts == dyn_.experts && est.rows == prefill_chunk_ && est.device_positions == now.device_positions &&
      est.copies_host == now.hosted)
    return *note = "kept: " + plan_text(now) + " is the fastest", false;
  // The session's state goes through host memory as a snapshot (HostBuffer: cudaHostAlloc / new[], never
  // cuMemCreate(HOST)): bound it by both pinned and pageable room so an idle driver pool is never miscounted for it.
  const auto ram = os::host_memory();
  const auto rooms =
      plan::ResidencyFitter::host_rooms(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
  const uint64_t host_room = std::min(rooms.pinned, rooms.pageable);
  if (est.state_bytes > host_room)
    return *note = "kept: the session's state (" + gb(est.state_bytes) + ") does not fit in the host memory free (" +
                   gb(host_room) + ")",
           false;
  // The rule again with this request's own figures (plan_estimate's), the recent requests and the dwell.
  plan::RequestSpan span;
  plan::LinkModel link;
  std::vector<plan::RequestSpan> past;
  bool reverses = false;
  const int direction = est.experts > dyn_.experts ? 1 : est.experts < dyn_.experts ? -1 : 0;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    link = dyn_.link;
    past.assign(dyn_.recent.begin(), dyn_.recent.end());
    const double output = dyn_.output_ewma > 0 ? dyn_.output_ewma : double(plan::kReplyGuess);
    span.reused = reused;
    span.begin = q.prompt;
    span.end = std::min(q.expected_length > 0 ? q.expected_length : q.prompt + int(output), current.layout.max_ctx);
    span.chunk = prefill_chunk_;
    span.rows = std::max(1, int(std::lround(dyn_.rows)));
    span.tokens_per_round = dyn_.tokens_per_round;
    reverses = direction != 0 && direction == -dyn_.last_direction && dyn_.since_switch < dyn_.policy.dwell;
  }
  const plan::PlanPoint next{est.experts, est.device_positions, est.copies_host, est.strata_from, est.rows,
                             est.qsa_round, est.qsa_prompt};
  // Requests like this one and the recent ones, this one the newest; a later request the new plan would slow moves back
  // at its own boundary: it loses a switch's time at most.
  past.insert(past.begin(), span);
  const uint64_t pages = est.link_bytes - std::min(est.link_bytes, 2 * est.state_bytes);
  // ... where it can come back (est.back_ms: none from wider passes a continued state cannot leave).
  const plan::LinkModel priced = priced_move(link, est.rows > 0 && est.rows != prefill_chunk_, est.in_place);
  const double later = plan::expected_gain(
      dyn_.shape, now, next, past.data(), int(past.size()), link, dyn_.policy.ewma,
      est.back_ms > 0 ? est.back_ms : plan::switch_ms(pages, priced, est.state_bytes));
  const plan::SwitchVerdict v = plan::judge_switch(dyn_.shape, now, next, span, pages, later, priced, dyn_.policy,
                                                   reverses, est.state_bytes);
  if (!v.go) return *note = "kept " + plan_text(now) + " over " + plan_text(next) + ": " + v.why, false;
  if (opt_.verbose) log::info("flyx: request plan decided in %.1f ms", os::now_ms() - decided);

  PlanChange c;
  if (!plan_move(s, est, req.prompt, v.why, &c)) return *note = "kept: " + c.why, false;
  // Undone (no change recorded): the plan kept, the state back from host memory to prepare again.
  *note = c.epoch ? "moved: " + c.from + " -> " + c.to : "kept: undone: " + c.why;
  return true;
}

bool Engine::plan_move(Session& s, const PlanEstimate& target, const std::vector<int32_t>& next,
                       const std::string& why, PlanChange* out) {
  *out = {};
  if (!dyn_.on || !s.seq()) return out->why = dyn_.on ? "the session has no sequence" : dyn_.off_why, false;
  if (generations() > 1) return out->why = "other generations run", false;
  const plan::PlanPoint now = plan_point(s.plan(), dyn_.experts);
  const int before_experts = dyn_.experts;
  const int rows_before = prefill_chunk_;
  // A residency change asked first (-1: nothing moves): one the backend refuses now is refused before the session's
  // state goes to host memory and back for nothing.
  if (target.experts != before_experts) {
    flyx_residency_cost probe{};
    if (const int rc = api_->set_expert_residency(bm_, -1, &probe); rc != 0) {
      if (rc == 2) plans_off("the backend's residency stopped moving");
      if (rc < 0) plan_remember_refused(target, before_experts, rows_before, s.plan());  // not asked again from here
      return out->why = rc == 1   ? "the backend refused the residency (a request open)"
                        : rc == 2 ? "the backend's residency stopped moving: per-request plans off"
                                  : std::string("residency: ") + (api_->last_error() ? api_->last_error() : "failed"),
             false;
    }
  }
  // The move.  The session's state goes first: its memory is the engine's to place again.  Where its placement stays
  // and its sequence holds the passes' rows, it stays where it is (in place): residency and passes alone move, the
  // round graphs valid at the pages' addresses, the state not copied.  A state that cannot go (no host memory for it,
  // its latest exact position inside an image) is the move's refusal too: each try overwrote a checkpoint and took the
  // state's host memory and gave it back.
  const double t0 = os::now_ms();
  std::string err;
  const int seq_rows_before = s.seq_rows();
  const bool in_place = target.in_place && target.device_positions == now.device_positions &&
                        target.copies_host == now.hosted && (target.rows <= 0 || target.rows <= seq_rows_before);
  Session::Parked parked;
  double state_ms = 0;  // the state's legs: out here, back at the attach that holds
  if (!in_place) {
    const bool detached = s.detach(&parked, &err);
    state_ms = os::now_ms() - t0;
    if (!detached) {
      plan_remember_refused(target, before_experts, rows_before, s.plan());
      return out->why = err, false;
    }
  }
  flyx_memory_info held{};
  api_->memory(bm_, &held);
  const uint64_t weights_before = held.weights;
  double stay_ms = 0;  // the request's price where it is: a move landing short of its plan stays where this is more
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    stay_ms = plan::request_cost(dyn_.shape, now, target.span, dyn_.link).total();
  }
  if (opt_.verbose) {
    const auto from = plan_weights_at(before_experts), to = plan_weights_at(target.experts);
    const int rows_to = target.rows > 0 ? target.rows : prefill_chunk_;
    log::info("flyx: request plan move from %d experts and %d-row passes to %d and %d: the weights %.3f GB on the device, "
              "%+.3f GB estimated; prefill buffers %.3f GB, %.3f GB estimated; %.3f GB free, the sessions' room %.3f GB",
              before_experts, prefill_chunk_, target.experts, rows_to, held.weights / 1e9,
              from && to ? (double(to->first) - double(from->first)) / 1e9 : 0.0, held.workspace / 1e9,
              workspace_at(rows_to) / 1e9, ledger_.available() / 1e9, budget_.sessions_room / 1e9);
  }
  flyx_residency_cost cost{};
  int moved_to = before_experts;
  bool lease_short = false;  // the weights' lease found no room for what the pages took (a move then undoes)
  bool short_of_room = false;  // the device or the lease ran short of the residency part way
  auto set_residency = [&](int experts, flyx_residency_cost* c) {
    flyx_memory_info before{}, after{};
    api_->memory(bm_, &before);
    const int rc = api_->set_expert_residency(bm_, experts, c);
    api_->memory(bm_, &after);
    // The weights' lease, the sessions' room and the K/V's host budget follow the pages (from the load's:
    // plan_follow_weights).  A lease past the budget records the pages anyway: the move undoes.
    if (after.weights != before.weights) {
      std::string why;
      if (!plan_follow_weights(after.weights, &why)) {
        log::warn("flyx: the weights' lease after a residency change: %s", why.c_str());
        lease_short = true;
      }
    }
    return rc;
  };
  auto set_experts = [&](int experts) {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_.experts = experts;
  };
  std::string residency_note;
  bool residency_ok = true;
  int forward_rc = 0;  // the change towards the target: one stopped part way leaves the pages at no split
  // The prefill passes' width (set_pass_rows): narrower before the residency (their room for the experts coming back),
  // wider after it (in the room the experts leaving gave).
  double width_spent = 0;  // the move's time changing the passes' width
  auto set_rows = [&](int rows) {
    if (rows <= 0 || rows == prefill_chunk_) return true;
    std::string why;
    const double w0 = os::now_ms();
    const bool done = set_pass_rows(rows, &why);
    width_spent += os::now_ms() - w0;
    if (done) return true;
    residency_note += "; " + why;
    return false;
  };
  const bool narrower = target.rows > 0 && target.rows < prefill_chunk_;
  bool rows_ok = !narrower || set_rows(target.rows);
  if (rows_ok && target.experts != before_experts) {
    const int rc = forward_rc = set_residency(target.experts, &cost);
    residency_ok = rc == 0 && !lease_short;
    short_of_room = rc == FLYX_ERR_OOM || lease_short;
    if (rc == 0 && lease_short) {
      moved_to = target.experts;  // moved, so undone from there
      residency_note = "; the weights' lease found no room for the pages";
    }
    if (rc == 0) {
      flyx_memory_info m{};
      api_->memory(bm_, &m);
      const auto from = plan_weights_at(before_experts), to = plan_weights_at(target.experts);
      if (from && to && m.weights > weights_before && to->first > from->first) {
        const uint64_t took = m.weights - weights_before, est = to->first - from->first;
        std::lock_guard<std::mutex> lock(plan_mu_);
        dyn_.overshoot = std::max<uint64_t>(dyn_.overshoot, took - std::min(took, est));
      }
      if (opt_.verbose)
        log::info("flyx: request plan move: the weights %.3f GB on the device at %d experts (%+.3f GB)",
                  m.weights / 1e9, target.experts, (double(m.weights) - double(weights_before)) / 1e9);
    }
    if (residency_ok) {
      moved_to = target.experts;
      set_experts(moved_to);
    } else if (rc != 0) {
      if (rc == 2) plans_off("the backend's residency stopped moving");
      residency_note = rc == 1              ? "; the backend refused the residency (a request open)"
                       : rc == 2            ? "; the backend's residency stopped moving: per-request plans off"
                       : rc == FLYX_ERR_OOM ? "; the device was short part way"
                                            : std::string("; residency: ") +
                                                  (api_->last_error() ? api_->last_error() : "failed");
    }
  }
  // The session in the room left now, its context and switch kept, where that prices as the plan did (within the
  // planner's tie): a residency that took more room than its estimate undoes the move, never leaves the session on
  // less than was chosen.
  if (rows_ok && residency_ok && !narrower) rows_ok = set_rows(target.rows);
  Session::Relayout r;
  bool ok = in_place && residency_ok && rows_ok;
  if (!in_place && residency_ok && rows_ok) {
    plan::PlanPoint p;
    plan::SessionPlan placed;
    uint64_t room_left = 0;
    plan::LinkModel link;
    {
      std::lock_guard<std::mutex> lock(plan_mu_);
      link = dyn_.link;
    }
    // Where the plan kept the session's placement (other rows, a new sequence), there again; else anew in the room.
    const bool same_place = target.device_positions == now.device_positions && target.copies_host == now.hosted &&
                            target.rows > seq_rows_before;
    if (!plan_candidate(parked.plan, false, moved_to, prefill_chunk_, &p, &placed, &room_left, same_place)) {
      flyx_memory_info m{};
      api_->memory(bm_, &m);
      const auto est_now = plan_weights_at(moved_to), est_before = plan_weights_at(before_experts);
      char text[320];
      std::snprintf(text, sizeof text,
                    " (%.3f GB free for it, the sessions' room %.3f GB; the weights %.3f GB on the device, %.3f GB more "
                    "than at %d experts where %.3f GB was estimated; prefill buffers %.3f GB, %.3f GB estimated)",
                    ledger_.available() / 1e9, budget_.sessions_room / 1e9, m.weights / 1e9,
                    (double(m.weights) - double(weights_before)) / 1e9, before_experts,
                    est_now && est_before ? (double(est_now->first) - double(est_before->first)) / 1e9 : 0.0,
                    m.workspace / 1e9, workspace_at(prefill_chunk_) / 1e9);
      err = std::string("relayout: the session fits nowhere beside the new split") + text;
    } else if (const double ms = plan::request_cost(dyn_.shape, p, target.span, link).total();
               ms > target.request_ms * (1.0 + plan::kJointTie) && ms >= stay_ms) {
      char text[128];
      std::snprintf(text, sizeof text, " prices %.0f ms against the plan's %.0f and %.0f where it was", ms,
                    target.request_ms, stay_ms);
      err = "relayout: the split left the session less room than planned (" + plan_text(p) + text + ")";
    } else {
      // Short of the plan but better than where it was: kept (undone it would pay the move back as well).
      if (ms > target.request_ms * (1.0 + plan::kJointTie)) {
        char text[160];
        std::snprintf(text, sizeof text, "; landed short of the plan: %.0f ms against its %.0f, %.0f where it was", ms,
                      target.request_ms, stay_ms);
        residency_note += text;
      }
      const double a0 = os::now_ms();
      ok = s.attach(placed, parked, next, &r, &err);
      if (ok) state_ms += os::now_ms() - a0;
    }
  }
  bool undone = false;
  if (in_place ? !ok : !s.seq()) {
    // Back where it was: the split it left, the weights' bytes no more than before it, then the layout it left and
    // its state loaded there, the request served on the plan it had.
    undone = true;
    const std::string refused = err.empty() ? residency_note : err;
    if (prefill_chunk_ > rows_before) set_rows(rows_before);  // narrower first: their room for the experts back
    if (moved_to != before_experts || cost.pages) {
      // The split it left, until a change lands whole with the weights within their bytes (a backend whose way back
      // is not exact leaves more: then fewer experts).  Short of room part way (FLYX_ERR_OOM, a way back up), the
      // pages stand where it stopped: none moved, the split stays the last that landed; some, at no split a count
      // names, and the next count down lands one (it gives back what the call took).  Another failure (a remap the
      // driver refused for a moment, WDDM) tries the same count again, a few times, then plans stop.  The split
      // recorded is the last one that landed; none known, plans stop.
      constexpr int kSameCountTries = 3;
      int landed = moved_to;
      bool known = !(forward_rc < 0 && cost.pages > 0);  // a change stopped part way: at no split a count names
      for (int e = before_experts, tries = 0; e >= 0;) {
        flyx_residency_cost back{};
        const int rc = set_residency(e, &back);
        if (rc > 0) {  // refused, nothing moved
          if (rc == 2) plans_off("the backend's residency stopped moving");
          break;
        }
        if (rc == 0) {
          landed = e;
          known = true;
          flyx_memory_info m{};
          api_->memory(bm_, &m);
          if (m.weights <= weights_before) break;
          --e;
          tries = 0;
          continue;
        }
        if (back.pages) known = false;
        log::warn("flyx: a request plan's way back to %d experts a layer stopped (%u pages moved): %s", e, back.pages,
                  api_->last_error() ? api_->last_error() : "failed");
        if (rc == FLYX_ERR_OOM) {
          if (known) break;
          --e;
          tries = 0;
        } else if (++tries >= kSameCountTries) {
          known = false;
          break;
        }
      }
      moved_to = landed;
      set_experts(moved_to);
      if (!known) plans_off("a residency change's way back landed on no split: the pages' split is unknown");
      residency_note += !known                       ? "; the way back landed on no split: per-request plans off"
                        : moved_to == before_experts ? "; the split undone"
                                                     : "; the split undone to " + std::to_string(moved_to);
    }
    // The passes back only where the move widened them: narrower ones serve any session (Session::pass_rows), and
    // widening again could find the room the move's pages took still short.
    if (prefill_chunk_ > rows_before) set_rows(rows_before);
    std::string back_err;
    if (!in_place) ok = s.attach(parked.plan, parked, next, &r, &back_err);
    if (!in_place && !s.seq()) {
      // The layout it left refused too (room another thread took meanwhile): the most of it the room holds now.
      plan::PlanPoint p;
      plan::SessionPlan placed;
      uint64_t room_left = 0;
      if (plan_candidate(parked.plan, false, moved_to, prefill_chunk_, &p, &placed, &room_left))
        ok = s.attach(placed, parked, next, &r, &back_err);
    }
    if (!in_place && !s.seq()) {
      s.abandon(parked);
      log::error("flyx: a request plan's move left the session no sequence: %s; %s", refused.c_str(),
                 back_err.c_str());
    }
    err = refused + (back_err.empty() ? "" : "; " + back_err);
  }
  const double seconds = (os::now_ms() - t0) / 1000;
  // Where it is now, the move it went for: not chosen again from here (plan_refused).
  if (undone && s.seq()) plan_remember_refused(target, moved_to, prefill_chunk_, s.plan(), short_of_room);
  PlanChange& c = *out;
  c.type = "layout";
  c.from = plan_text(now);
  const plan::PlanPoint landed = s.seq() ? plan_point(s.plan(), moved_to) : now;
  c.to = s.seq() ? plan_text(landed) : "no sequence (" + err + ")";
  c.seconds = seconds;
  c.pages = cost.pages;
  c.bytes = cost.bytes + 2 * r.bytes;
  c.why = why + residency_note + (ok && !undone ? "" : "; " + err);
  if (undone && s.seq() && c.to == c.from) {
    // Back on the plan it had: no change recorded (epoch 0), the request served there, its state prepared again.
    log::warn("flyx: request plan move undone in %.2f s (%u expert pages): %s", seconds, c.pages, c.why.c_str());
    return true;
  }
  c.epoch = plan_record(c);
  // The pages it planned (the estimates' difference; plan_weights_at takes plan_mu_ itself).
  const auto from = plan_weights_at(before_experts), to = plan_weights_at(moved_to);
  const uint64_t planned =
      from && to ? (from->first > to->first ? from->first - to->first : to->first - from->first) : cost.bytes;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_.since_switch = 0;
    dyn_.last_direction = moved_to > before_experts ? 1 : moved_to < before_experts ? -1 : dyn_.last_direction;
    // What the move took against its price, each part apart: the state's legs as a transfer rate (bytes each way per
    // ms); the residency change, where it planned pages, by the backend's own time for it against those pages at the
    // seed's rate and fixed time; the rest of the move (sequences made again, graphs captured) as relayout_ms; and the
    // most a width change took as width_ms.  All three move medians follow the recent moves (their lower medians), not
    // the worst one took: a move another program slowed (or the WDDM's paging) priced every later one at it for the
    // rest of the load, and plans stopped moving.
    if (width_spent > 0) dyn_.link.width_ms = std::max(dyn_.link.width_ms, width_spent);
    if (ok && !undone && r.bytes && state_ms > 0) {
      dyn_.state_rate_samples.push_back(2.0 * double(r.bytes) / state_ms);
      while (dyn_.state_rate_samples.size() > kRecentMoves) dyn_.state_rate_samples.pop_front();
      dyn_.link.state_bytes_per_ms = lower_median(dyn_.state_rate_samples);
    }
    if (ok && !undone) {
      if (const double priced = plan::pages_ms(planned, dyn_.link); planned > 0 && cost.ms > 0 && priced > 0) {
        dyn_.scale_samples.push_back(cost.ms / priced);
        while (dyn_.scale_samples.size() > kRecentMoves) dyn_.scale_samples.pop_front();
        dyn_.link.switch_scale = std::max(1.0, lower_median(dyn_.scale_samples));
      }
      if (!in_place) {
        const double rest = std::max(0.0, seconds * 1000 - cost.ms - width_spent - (r.bytes ? state_ms : 0.0));
        if (dyn_.first_relayout_ms < 0) {
          dyn_.first_relayout_ms = rest;
        } else {
          dyn_.relayout_samples.push_back(rest);
          while (dyn_.relayout_samples.size() > kRecentMoves) dyn_.relayout_samples.pop_front();
        }
        dyn_.link.relayout_ms =
            dyn_.relayout_samples.empty() ? dyn_.first_relayout_ms : lower_median(dyn_.relayout_samples);
      }
    }
  }
  log::info("flyx: request plan %llu: %s -> %s in %.2f s (%u expert pages, %.2f GB; %s)",
            static_cast<unsigned long long>(c.epoch), c.from.c_str(), c.to.c_str(), seconds, c.pages, c.bytes / 1e9,
            c.why.c_str());
  return true;
}

void Engine::plan_remember_refused(const PlanEstimate& target, int from_experts, int from_rows,
                                   const plan::SessionPlan& session, bool short_of_room) {
  const plan::PlanPoint at = plan_point(session, from_experts);
  DynamicPlans::Refused f;
  f.experts = target.experts;
  f.rows = target.rows > 0 ? target.rows : from_rows;
  f.to_positions = target.device_positions;
  f.to_hosted = target.copies_host;
  f.from_experts = from_experts;
  f.from_rows = from_rows;
  f.positions = at.device_positions;
  f.hosted = at.hosted;
  f.available = ledger_.available();
  f.short_of_room = short_of_room;
  std::lock_guard<std::mutex> lock(plan_mu_);
  dyn_.refused.push_front(f);
  if (dyn_.refused.size() > kRefusedMoves) dyn_.refused.pop_back();
}

void Engine::plans_off(const char* why) {
  std::lock_guard<std::mutex> lock(plan_mu_);
  dyn_.on = false;
  dyn_.off_why = why;
  log::warn("flyx: per-request plans off: %s", why);
}

void Engine::plan_observe(const PlanFacts& ran, int reused, int prompt, int output, const flyx_usage& usage) {
  if (!dyn_.on) return;
  std::lock_guard<std::mutex> lock(plan_mu_);
  plan::RequestSpan span;
  span.reused = std::clamp(reused, 0, prompt);
  span.begin = prompt;
  span.end = prompt + std::max(0, output);
  span.chunk = prefill_chunk_;
  span.rows = std::max(1, int(std::lround(dyn_.rows)));
  span.tokens_per_round = dyn_.tokens_per_round;
  dyn_.recent.push_front(span);
  while (dyn_.recent.size() > kRecentRequests) dyn_.recent.pop_back();
  dyn_.output_ewma = dyn_.output_ewma > 0 ? (1 - kObserved) * dyn_.output_ewma + kObserved * output : output;
  ++dyn_.since_switch;
  if (usage.rounds <= 0) return;
  const double per_round = double(std::max(1, usage.new_tokens)) / usage.rounds;
  const double rows = 1.0 + double(usage.drafted) / usage.rounds;
  dyn_.tokens_per_round = (1 - kObserved) * dyn_.tokens_per_round + kObserved * per_round;
  dyn_.rows = (1 - kObserved) * dyn_.rows + kObserved * rows;
  // The rounds' costs (plan::fit_rounds): the request's mean round against its uniform cold reads and its other reads at
  // the link's rate, fitted over the recent requests' rounds.
  if (usage.rounds < kLeastLearnRounds || usage.decode_ms <= 0 || ran.experts < 0) return;
  const double rate = dyn_.link.bytes_per_ms > 0 ? dyn_.link.bytes_per_ms : plan::kDefaultLinkBytesPerMs;
  const plan::PlanPoint point{ran.experts, std::min(ran.layout.device_positions, ran.layout.max_ctx),
                              std::min(ran.layout.copy_host, ran.copies), ran.strata_from, ran.rows, ran.qsa_round,
                              ran.qsa_prompt};
  const int at = prompt + std::max(0, output) / 2;
  const int r = std::max(1, int(std::lround(rows)));
  const plan::RoundSample sample{usage.decode_ms / usage.rounds,
                                 plan::round_cold_bytes(dyn_.shape, r, ran.experts) / rate,
                                 plan::round_link_bytes(dyn_.shape, r, point, at, 0.0) / rate};
  if (sample.cold_ms <= 0 && sample.other_ms <= 0) return;  // nothing read over the link: nothing to learn
  dyn_.rounds.push_front(sample);
  while (dyn_.rounds.size() > kRoundSamples) dyn_.rounds.pop_back();
  const std::vector<plan::RoundSample> samples(dyn_.rounds.begin(), dyn_.rounds.end());
  const plan::RoundFit fit = plan::fit_rounds(samples.data(), int(samples.size()));
  dyn_.link.cold_cost = fit.cold;
  dyn_.link.other_cost = fit.other;
}

}  // namespace flyx
