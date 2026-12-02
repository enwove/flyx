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
constexpr int kLeastLearnRounds = 16;   // decode rounds a request needs to teach the cold cost
constexpr size_t kRoundSamples = 16;    // the requests' rounds the cold cost is fitted over

std::string layout_text(int experts, const plan::PlanPoint& p) {
  char s[160];
  std::snprintf(s, sizeof s, "%d experts a layer, %d exact positions on the GPU, %d copies in host memory", experts,
                p.device_positions, p.hosted);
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
          session.size.strata_from};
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
  f.strata_from = session.size.strata_from;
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

bool Engine::plan_candidate(const plan::SessionPlan& session, bool own_held, int experts, plan::PlanPoint* point,
                            plan::SessionPlan* placed, uint64_t* room_left) const {
  const auto now = plan_weights_at(dyn_.experts), w = plan_weights_at(experts);
  if (!now || !w) return false;
  // What a ledger does not hold for others: its budget less their leases, the session's own counted free where it
  // holds it (a ledger past its budget, a lease recording what the device holds, has none; one of no budget grants
  // every lease, and the session keeps its own).
  auto room_of = [](const ResourceLedger& l, uint64_t own) {
    const uint64_t used = l.used(), others = used - std::min(used, own);
    return l.budget() > others ? l.budget() - others : l.budget() ? 0 : own;
  };
  // The room the session would have: that, and what the split gives back or takes.
  uint64_t room = ledger_.budget() ? room_of(ledger_, own_held ? session.size.device : 0) : UINT64_MAX / 2;
  // A plan that takes room, or keeps the split it is at, leaves the full-context sessions the load planned
  // (dyn_.planned) their room at the load's placement: admission sizes a new or grown session by that placement
  // (full_session, plan_for_capacity), so a split that took the room left a conversation growing past its capacity
  // waiting for memory nothing frees (a 128K-token one at 113 experts a layer where the load had 112 queued until its
  // 600 s limit).  The room further sessions have, not the planned ones', goes to the experts.  At the split it is at
  // it also holds a move whose pages took more than their estimate (plan_move then undoes it).
  const int64_t grows = int64_t(w->first) - int64_t(now->first);
  if (grows >= 0 && ledger_.budget() && int64_t(budget_.sessions_room) - grows < int64_t(dyn_.planned_room))
    return false;
  if (w->first > now->first) {
    const uint64_t more = w->first - now->first;
    if (more >= room) return false;
    room -= more;
  } else {
    room += now->first - w->first;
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
  if (!plan::place_in_room(api_, bm_, dyn_.tiers, budget_, room, host, &l, &sz, session.layout.max_ctx,
                           session.layout.strata_from, host_pg))
    return false;
  placed->layout = l;
  placed->size = sz;
  *point = plan_point(*placed, experts);
  *room_left = room > sz.device ? room - sz.device : 0;
  return true;
}

bool Engine::plan_refused(const plan::SessionPlan& session, const plan::PlanPoint& to) const {
  const plan::PlanPoint now = plan_point(session, dyn_.experts);
  const uint64_t available = ledger_.available();
  // The device's free memory within what one expert a layer takes at the split: a room no other split fits in is the
  // same room (a session's lease grown by a few positions, the pages' bytes a little past their estimate).
  const int e = dyn_.experts;
  const auto a = plan_weights_at(e > 0 ? e - 1 : e), b = plan_weights_at(e > 0 ? e : e + 1);
  const uint64_t same = a && b ? (a->first > b->first ? a->first - b->first : b->first - a->first) : 0;
  std::lock_guard<std::mutex> lock(plan_mu_);
  for (const DynamicPlans::Refused& r : dyn_.refused) {
    const uint64_t apart = r.available > available ? r.available - available : available - r.available;
    if (r.experts == to.experts && r.to_positions == to.device_positions && r.to_hosted == to.hosted &&
        r.from_experts == dyn_.experts && r.positions == now.device_positions && r.hosted == now.hosted &&
        apart <= same)
      return true;
  }
  return false;
}

bool Engine::plan_fits(const plan::SessionPlan& session, int experts) const {
  if (!dyn_.on) return false;
  plan::PlanPoint p;
  plan::SessionPlan placed;
  uint64_t room_left = 0;
  return plan_candidate(session, true, experts, &p, &placed, &room_left);
}

Engine::PlanEstimate Engine::plan_estimate(const PlanQuery& q, const plan::SessionPlan& session) const {
  PlanEstimate e;
  if (!dyn_.on) return e.why = dyn_.off_why, e;
  if (q.cpu_path) return e.why = "cold experts on the CPU: the split changes the tokens", e;
  if (q.drafter == PlanQuery::Drafter::kReleased)
    return e.why = "a released drafter's weights are not priced (the engine keeps its drafter)", e;
  plan::RequestSpan span;
  plan::LinkModel link;
  std::deque<plan::RequestSpan> recent;
  int experts = 0;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    link = dyn_.link;
    recent = dyn_.recent;
    experts = dyn_.experts;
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
  // The splits from the most down, on a grid of about sixteen steps and then around the best of them: the cheapest by
  // the request's link time, the most experts within a tie.  Each is a real placement (seq_size), so the grid keeps a
  // boundary's cost to a few dozen.  Fewer experts past one whose session hosts no copy and reads every position below
  // the switch on the GPU only read more cold experts.
  double best_ms = plan::request_cost(dyn_.shape, now, span, link).total();
  int best = experts;
  plan::PlanPoint best_point = now;
  plan::SessionPlan best_session = session;
  uint64_t best_room = 0;
  std::vector<char> priced(size_t(std::max(0, dyn_.high)) + 1, 0);
  auto consider = [&](int n) {  // false: fewer experts than n cannot do better
    if (n < 0 || n > dyn_.high || priced[size_t(n)]) return true;
    priced[size_t(n)] = 1;
    plan::PlanPoint p;
    plan::SessionPlan placed;
    uint64_t room_left = 0;
    if (!plan_candidate(session, true, n, &p, &placed, &room_left)) {
      if (opt_.verbose) log::info("flyx: request plan candidate %d experts: does not fit", n);
      return true;
    }
    // A move undone from here before (its split and placement: at the split it is at too, a placement whose new
    // sequence took no snapshot of the state, say) is not chosen again.
    const bool moves = n != experts || p.device_positions != now.device_positions || p.hosted != now.hosted;
    if (moves && plan_refused(session, p)) {
      if (opt_.verbose) log::info("flyx: request plan candidate %s: undone from here before", plan_text(p).c_str());
      return true;
    }
    const double ms = plan::request_cost(dyn_.shape, p, span, link).total();
    if (opt_.verbose)
      log::info("flyx: request plan candidate %s: %.1f ms (best %.1f ms)", plan_text(p).c_str(), ms, best_ms);
    if (n == experts) best_room = room_left;
    if (ms < best_ms * (1.0 - plan::kJointTie) || (n > best && ms <= best_ms * (1.0 + plan::kJointTie))) {
      best_ms = std::min(best_ms, ms);
      best = n;
      best_point = p;
      best_session = placed;
      best_room = room_left;
    }
    return !(p.hosted == 0 && p.device_positions >= std::min(span.end, p.strata_from));
  };
  const int step = std::max(1, dyn_.high / 16);
  for (int n = dyn_.high; n >= 0; n -= step)
    if (!consider(n)) break;
  consider(experts);
  for (int n = std::min(dyn_.high, best + step - 1); n > best - step && n >= 0; --n)
    if (!consider(n)) break;
  e.ok = true;
  e.experts = best;
  e.copies_host = best_point.hosted;
  e.copies_gpu = std::max(0, best_session.size.copies - best_point.hosted);
  e.device_positions = best_point.device_positions;
  e.strata_from = best_point.strata_from;
  e.room_left = best_room;
  e.gate4 = true;  // mapped experts: every split and placement gives the same tokens
  e.session = best_session;
  e.span = span;
  e.request_ms = best_ms;
  const auto from = plan_weights_at(experts), to = plan_weights_at(best);
  const uint64_t pages = from && to ? (from->first > to->first ? from->first - to->first : to->first - from->first) : 0;
  const bool moves = best != experts || best_point.device_positions != now.device_positions ||
                     best_point.hosted != now.hosted;
  const uint64_t state = moves ? uint64_t(span.reused) * dyn_.shape.kv_bytes : 0;
  e.state_bytes = state;
  e.link_bytes = pages + 2 * state;
  e.graph_rebuilds = moves ? 1 : 0;
  // Its pages at the move's measured price, the state out and back at the state's own rate.
  e.switch_ms = moves ? plan::switch_ms(pages, link, plan::page_way(experts, best), state) : 0;
  if (moves) {
    std::vector<plan::RequestSpan> past{span};  // requests like this one and the recent ones
    past.insert(past.end(), recent.begin(), recent.end());
    const double later = plan::expected_gain(dyn_.shape, now, best_point, past.data(), int(past.size()), link,
                                             dyn_.policy.ewma, e.switch_ms);
    e.switch_pays = plan::judge_switch(dyn_.shape, now, best_point, span, pages, later, link, dyn_.policy, false,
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

bool Engine::plan_boundary(Session& s, const GenerateRequest& req, int reused, std::string* note) {
  note->clear();
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    ++dyn_.boundary;
  }
  if (!dyn_.on || !s.seq()) return false;
  if (generations() != 1) return *note = "kept: other generations run", false;
  const plan::SessionPlan current = s.plan();
  PlanQuery q;
  q.prompt = static_cast<int>(req.prompt.size());
  q.reused = reused;
  if (req.max_new_tokens > 0) q.expected_length = q.prompt + req.max_new_tokens;
  const double decided = os::now_ms();
  const PlanEstimate est = plan_estimate(q, current);
  const plan::PlanPoint now = plan_point(current, dyn_.experts);
  const double estimate_ms = os::now_ms() - decided;
  if (opt_.verbose) log::info("flyx: request plan estimated in %.1f ms", estimate_ms);
  if (!est.ok) return *note = "kept: " + est.why, false;
  if (est.experts == dyn_.experts && est.device_positions == now.device_positions && est.copies_host == now.hosted)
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
  const plan::PlanPoint next{est.experts, est.device_positions, est.copies_host, est.strata_from};
  // Requests like this one and the recent ones, this one the newest; a later request the new plan would slow moves back
  // at its own boundary: it loses a switch's time at most.
  past.insert(past.begin(), span);
  const uint64_t pages = est.link_bytes - std::min(est.link_bytes, 2 * est.state_bytes);
  const double later = plan::expected_gain(dyn_.shape, now, next, past.data(), int(past.size()), link,
                                           dyn_.policy.ewma,
                                           plan::switch_ms(pages, link, plan::page_way(next.experts, now.experts),
                                                           est.state_bytes));
  const plan::SwitchVerdict v = plan::judge_switch(dyn_.shape, now, next, span, pages, later, link, dyn_.policy,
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
  // A residency change asked first (-1: nothing moves): one the backend refuses now is refused before the session's
  // state goes to host memory and back for nothing.
  if (target.experts != before_experts) {
    flyx_residency_cost probe{};
    if (const int rc = api_->set_expert_residency(bm_, -1, &probe); rc != 0) {
      if (rc == 2) plans_off("the backend's residency stopped moving");
      if (rc < 0) plan_remember_refused(target, before_experts, s.plan());  // not asked again from here
      return out->why = rc == 1   ? "the backend refused the residency (a request open)"
                        : rc == 2 ? "the backend's residency stopped moving: per-request plans off"
                                  : std::string("residency: ") + (api_->last_error() ? api_->last_error() : "failed"),
             false;
    }
  }
  // The move.  The session's state goes first: its memory is the engine's to place again.  A state that cannot go
  // (no host memory for it, its latest exact position inside an image) is the move's refusal too: each try overwrote
  // a checkpoint and took the state's host memory and gave it back.
  const double t0 = os::now_ms();
  std::string err;
  Session::Parked parked;
  const bool detached = s.detach(&parked, &err);
  double state_ms = os::now_ms() - t0;  // the state's legs: out here, back at the attach that holds
  if (!detached) {
    plan_remember_refused(target, before_experts, s.plan());
    return out->why = err, false;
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
    log::info("flyx: request plan move from %d experts to %d: the weights %.3f GB on the device, %+.3f GB estimated; "
              "%.3f GB free, the sessions' room %.3f GB",
              before_experts, target.experts, held.weights / 1e9,
              from && to ? (double(to->first) - double(from->first)) / 1e9 : 0.0, ledger_.available() / 1e9,
              budget_.sessions_room / 1e9);
  }
  flyx_residency_cost cost{};
  int moved_to = before_experts;
  bool lease_short = false;  // the weights' lease found no room for what the pages took (a move then undoes)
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
  if (target.experts != before_experts) {
    const int rc = forward_rc = set_residency(target.experts, &cost);
    residency_ok = rc == 0 && !lease_short;
    if (rc == 0 && lease_short) {
      moved_to = target.experts;  // moved, so undone from there
      residency_note = "; the weights' lease found no room for the pages";
    }
    if (opt_.verbose && residency_ok) {
      flyx_memory_info m{};
      api_->memory(bm_, &m);
      log::info("flyx: request plan move: the weights %.3f GB on the device at %d experts (%+.3f GB)", m.weights / 1e9,
                target.experts, (double(m.weights) - double(weights_before)) / 1e9);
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
  Session::Relayout r;
  bool ok = false;
  if (residency_ok) {
    plan::PlanPoint p;
    plan::SessionPlan placed;
    uint64_t room_left = 0;
    plan::LinkModel link;
    {
      std::lock_guard<std::mutex> lock(plan_mu_);
      link = dyn_.link;
    }
    if (!plan_candidate(parked.plan, false, moved_to, &p, &placed, &room_left)) {
      char text[160];
      std::snprintf(text, sizeof text, " (%.3f GB free for it, the sessions' room %.3f GB, the weights %+.3f GB)",
                    ledger_.available() / 1e9, budget_.sessions_room / 1e9,
                    (double(budget_.weights.bytes()) - double(weights_before)) / 1e9);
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
  if (!s.seq()) {
    // Back where it was: the split it left, the weights' bytes no more than before it, then the layout it left and
    // its state loaded there, the request served on the plan it had.
    undone = true;
    const std::string refused = err;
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
    std::string back_err;
    ok = s.attach(parked.plan, parked, next, &r, &back_err);
    if (!s.seq()) {
      // The layout it left refused too (room another thread took meanwhile): the most of it the room holds now.
      plan::PlanPoint p;
      plan::SessionPlan placed;
      uint64_t room_left = 0;
      if (plan_candidate(parked.plan, false, moved_to, &p, &placed, &room_left))
        ok = s.attach(placed, parked, next, &r, &back_err);
    }
    if (!s.seq()) {
      s.abandon(parked);
      log::error("flyx: a request plan's move left the session no sequence: %s; %s", refused.c_str(),
                 back_err.c_str());
    }
    err = refused + (back_err.empty() ? "" : "; " + back_err);
  }
  const double seconds = (os::now_ms() - t0) / 1000;
  // Where it is now, the move it went for: not chosen again from here (plan_refused).
  if (undone && s.seq()) plan_remember_refused(target, moved_to, s.plan());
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
    // seed's rate and fixed time; the rest of the move (sequences made again, graphs captured) as relayout_ms.  All
    // three follow the recent moves (their lower medians), not the worst one took: a move another program slowed (or
    // the WDDM's paging) priced every later one at it for the rest of the load, and plans stopped moving.
    // A move of the placement alone, priced against no pages at the seed's fixed time (on CUDA the residency's time
    // covers its whole call, so that is a call's overhead), drove the scale to eight before.
    if (ok && !undone && r.bytes && state_ms > 0) {
      dyn_.state_rate_samples.push_back(2.0 * double(r.bytes) / state_ms);
      while (dyn_.state_rate_samples.size() > kRecentMoves) dyn_.state_rate_samples.pop_front();
      dyn_.link.state_bytes_per_ms = lower_median(dyn_.state_rate_samples);
    }
    if (ok && !undone) {
      note_page_price_locked(planned, cost.ms, plan::page_way(before_experts, moved_to));
      const double rest = std::max(0.0, seconds * 1000 - cost.ms - (r.bytes ? state_ms : 0.0));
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
  log::info("flyx: request plan %llu: %s -> %s in %.2f s (%u expert pages, %.2f GB; %s)",
            static_cast<unsigned long long>(c.epoch), c.from.c_str(), c.to.c_str(), seconds, c.pages, c.bytes / 1e9,
            c.why.c_str());
  return true;
}

void Engine::plan_remember_refused(const PlanEstimate& target, int from_experts, const plan::SessionPlan& session) {
  const plan::PlanPoint at = plan_point(session, from_experts);
  DynamicPlans::Refused f;
  f.experts = target.experts;
  f.to_positions = target.device_positions;
  f.to_hosted = target.copies_host;
  f.from_experts = from_experts;
  f.positions = at.device_positions;
  f.hosted = at.hosted;
  f.available = ledger_.available();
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
                              std::min(ran.layout.copy_host, ran.copies), ran.strata_from};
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

uint64_t Engine::loan_workspace_at(int rows) const {
  if (rows <= 0) return 0;
  if (dyn_.prefill_row_bytes > 0)
    return dyn_.prefill_fixed_bytes + uint64_t(rows) * dyn_.prefill_row_bytes;
  if (const auto it = workspace_at_.find(rows); it != workspace_at_.end()) return it->second;
  const uint64_t ws = budget_.workspace.bytes();
  const int base = std::max(1, prefill_chunk_);
  if (!workspace_at_.empty()) {
    const auto widest = std::prev(workspace_at_.end());
    if (widest->first > base && widest->second > ws)
      return ws + (widest->second - ws) / uint64_t(widest->first - base) * uint64_t(std::max(0, rows - base));
  }
  return ws > 0 ? ws / uint64_t(base) * uint64_t(rows) : 0;
}

flyx_plan* Engine::active_prefill_plan(const Session& s) const {
  if (!owns_prefill_loan(s)) return plans_.prefill;
  std::lock_guard<std::mutex> lock(loan_mu_);
  return loan_.wide_plan ? loan_.wide_plan : plans_.prefill;
}

int Engine::active_prefill_chunk(const Session& s) const {
  if (!owns_prefill_loan(s)) return prefill_chunk_;
  std::lock_guard<std::mutex> lock(loan_mu_);
  return loan_.wide_chunk > prefill_chunk_ ? loan_.wide_chunk : prefill_chunk_;
}

int Engine::active_prefill_end(const Session& s, int pos, int tokens, int next_cut) const {
  const int wide = active_prefill_chunk(s);
  if (wide <= prefill_chunk_) return prefill_end(pos, tokens, next_cut);
  const int base = prefill_base();
  const int start = pos / prefill_align_ * prefill_align_;
  const int limit = start + std::min(wide, tokens - start);
  int end = start + std::min(base, tokens - start);
  // Class K: preserve any original <= FLYX_MAX_ROWS short tail on the base grid, matching widen_prefill/prefill_end.
  while (end - pos > FLYX_MAX_ROWS && end < limit && end < next_cut) {
    const int next = end + std::min(base, tokens - end);
    if (next > limit || std::min(next, next_cut) - end <= FLYX_MAX_ROWS) break;
    end = next;
  }
  return end;
}

flyx_seq_limits Engine::pass_limits(Session& s) const {
  flyx_seq_limits lim{INT32_MAX, INT32_MAX};
  if (api_ && api_->seq_limits && s.seq() && api_->seq_limits(s.seq(), &lim) != 0)
    lim = {prefill_chunk_, prefill_chunk_};  // the load's passes, which the session was built to take
  return lim;
}

bool Engine::begin_prefill_loan(Session& s, int from, int to, std::string* note) {
  if (!dyn_.on || !api_ || !api_->set_expert_residency || !s.seq()) return false;
  std::lock_guard<std::mutex> loan_lock(loan_mu_);
  if (loan_.return_due) {  // a return the backend refused before: it comes first (no request is open here)
    int landed = loan_.current_experts;
    flyx_residency_cost back{};
    if (return_lent_experts(loan_.base_experts, loan_.current_experts, &landed, &back) == 1 || !dyn_.on) return false;
  }
  if (opt_.prefill_chunk > 0) return false;        // honor explicit --prefill-chunk
  if (prefill_base() <= FLYX_MAX_ROWS) return false;  // Class K: never merge <= FLYX_MAX_ROWS passes into > FLYX_MAX_ROWS
  if (generations() != 1) return false;            // sole active generation only
  if (loan_.active.load(std::memory_order_acquire) || loan_.owner.load(std::memory_order_acquire)) return false;
  if (to - from <= prefill_chunk_) return false;

  // The device's pass cap and the session's own (CUDA: a pageable K/V layer's ring of slots holds a pass's rows
  // beside its recent window, some 2K at default options, where the device's is 16,384).
  const int max_rows = std::min({opt_.max_ctx, backend_max_prefill_rows(), pass_limits(s).max_rows});
  if (max_rows <= prefill_chunk_) return false;

  // Probe residency availability before planning.
  flyx_residency_cost probe{};
  if (const int rc = api_->set_expert_residency(bm_, -1, &probe); rc != 0) {
    if (rc == 2) plans_off("the backend's residency stopped moving");
    return false;
  }

  plan::LoanRequest req;
  plan::PassCompute pass_compute;
  int base_experts = -1;
  {
    std::lock_guard<std::mutex> lock(plan_mu_);
    base_experts = dyn_.experts;
    req.shape = dyn_.shape;
    req.link = dyn_.link;
    req.workspace = dyn_.workspace;
    pass_compute = dyn_.pass_compute;
    req.streamed_bytes = dyn_.streamed_bytes;
  }
  if (base_experts < 0) return false;

  req.base_point = plan_point(s.plan(), base_experts);
  req.from = from;
  req.to = to;
  req.base_chunk = prefill_chunk_;
  req.align = prefill_align_;
  req.max_rows = max_rows;
  req.free_vram = ledger_.available();
  const auto ram = os::host_memory();
  const uint64_t os_host_room =
      plan::ResidencyFitter::host_room(ram, opt_.host_reserved, opt_.ram_reserve, host_keep_profile_);
  req.host_free = std::min(host_ledger_.available(), os_host_room);
  req.weights_at = [this](int e) { return plan_weights_at(e); };
  req.workspace_at = [this](int r) { return loan_workspace_at(r); };
  req.pass_compute = pass_compute.empty() ? nullptr : &pass_compute;

  const plan::LoanChoice choice = plan::plan_prefill_loan(req);
  if (!choice.go || choice.candidates.empty()) {
    if (opt_.verbose && !choice.why.empty()) log::info("flyx: prefill loan skipped: %s", choice.why.c_str());
    return false;
  }

  flyx_memory_info base_mi{};
  api_->memory(bm_, &base_mi);
  const uint64_t weights_before = base_mi.weights;

  int cur_experts = base_experts;
  bool any_pages_moved = false;
  bool residency_stopped = false;
  for (const auto& cand : choice.candidates) {
    if (cand.experts != cur_experts) {
      flyx_memory_info before{}, after{};
      api_->memory(bm_, &before);
      flyx_residency_cost cost{};
      const int rc = api_->set_expert_residency(bm_, cand.experts, &cost);
      api_->memory(bm_, &after);
      if (cost.pages) any_pages_moved = true;
      if (after.weights != before.weights) plan_follow_weights(after.weights, nullptr);
      if (rc == 0) {
        note_page_price(cur_experts, cand.experts, cost.ms);  // the lend against its price, as a move's
        cur_experts = cand.experts;
      } else {
        if (rc == 2) {
          plans_off("the backend's residency stopped moving");
          residency_stopped = true;
          break;
        }
        if (rc == FLYX_ERR_OOM) continue;  // try narrower candidate
        break;
      }
    }

    flyx_memory_info ws_before{}, ws_after{};
    api_->memory(bm_, &ws_before);
    flyx_plan* wide = nullptr;
    const double ta0 = os::now_ms();
    const int rc = plan::lower_prefill(api_, bm_, *model_, cand.rows, &wide, /*temporary=*/true);
    const double wall_alloc = os::now_ms() - ta0;
    api_->memory(bm_, &ws_after);
    if (rc == 0 && wide) {
      const uint64_t actual_ws =
          ws_after.workspace > ws_before.workspace ? ws_after.workspace - ws_before.workspace : cand.ws_bytes;
      note_workspace(double(actual_ws), wall_alloc, -1);
      Lease ws_lease;
      if (actual_ws > 0) {
        std::string lease_err;
        ws_lease = ledger_.reserve("workspace", "prefill_loan", actual_ws, &lease_err);
        if (!ws_lease) {
          ws_lease = ledger_.reserve("workspace", "prefill_loan", 0, nullptr);
          if (ws_lease) ledger_.resize(&ws_lease, actual_ws, nullptr, /*past_budget=*/true);
        }
      }
      loan_.wide_plan = wide;
      loan_.wide_chunk = cand.rows;
      loan_.base_experts = base_experts;
      loan_.current_experts = cur_experts;
      loan_.lend_bytes = weights_before > ws_after.weights ? weights_before - ws_after.weights : 0;
      loan_.ws_bytes = actual_ws;
      loan_.ws_lease = std::move(ws_lease);
      loan_.return_due = false;
      loan_.yield_requested.store(false, std::memory_order_release);
      loan_.owner.store(&s, std::memory_order_release);
      loan_.active.store(true, std::memory_order_release);
      {
        std::lock_guard<std::mutex> lock(plan_mu_);
        dyn_.experts = cur_experts;
      }
      if (opt_.verbose)
        log::info("flyx: prefill loan: %d -> %d rows, %d -> %d experts (%.2f GB ws, %.2f GB lent; est %.0f -> %.0f ms)",
                  prefill_chunk_, cand.rows, base_experts, cur_experts, double(actual_ws) / 1e9,
                  double(loan_.lend_bytes) / 1e9, choice.base_ms, cand.total_ms);
      if (note) {
        char buf[192];
        std::snprintf(buf, sizeof buf, "prefill loan: %d -> %d rows, %d -> %d experts (%.2f GB ws, %.2f GB lent)",
                      prefill_chunk_, cand.rows, base_experts, cur_experts, double(actual_ws) / 1e9,
                      double(loan_.lend_bytes) / 1e9);
        *note = buf;
      }
      return true;
    }
    if (wide) api_->plan_free(wide);
    if (rc == FLYX_ERR_OOM) {
      if (opt_.verbose) log::info("flyx: prefill loan %d rows OOM, trying narrower candidate", cand.rows);
      continue;
    }
    break;
  }

  // No candidate succeeded: restore base expert residency unconditionally (at quiescence: no request is open).
  if (!residency_stopped && (cur_experts != base_experts || any_pages_moved)) {
    int landed = cur_experts;
    flyx_residency_cost back{};
    if (return_lent_experts(base_experts, cur_experts, &landed, &back) == 1) {
      // Another generation opened its request meanwhile: the boundary that closes the last open request returns them.
      loan_.base_experts = base_experts;
      loan_.current_experts = cur_experts;
      loan_.return_due = true;
    }
  }
  return false;
}

int Engine::return_lent_experts(int base, int from, int* landed, flyx_residency_cost* cost) {
  *landed = from;
  *cost = {};
  if (base < 0 || !api_->set_expert_residency) return 0;
  constexpr int kSameCountTries = 3;
  bool known = true;
  int result = 0;
  for (int e = base, tries = 0; e >= 0;) {
    flyx_memory_info before{}, after{};
    api_->memory(bm_, &before);
    flyx_residency_cost back{};
    const int rc = api_->set_expert_residency(bm_, e, &back);
    api_->memory(bm_, &after);
    if (after.weights != before.weights) plan_follow_weights(after.weights, nullptr);
    if (rc == 0) {
      *landed = e;
      *cost = back;
      known = true;
      break;
    }
    if (rc > 0) {  // 1: a request is open (nothing moved); 2: residency changes stopped for this load
      if (rc == 2) plans_off("the backend's residency stopped moving");
      result = rc;
      break;
    }
    if (back.pages) known = false;
    log::warn("flyx: prefill loan return to %d experts failed (%u pages moved): %s", e, back.pages,
              api_->last_error() ? api_->last_error() : "failed");
    if (rc == FLYX_ERR_OOM) {
      if (known && *landed == e) break;
      --e;
      tries = 0;
    } else if (++tries >= kSameCountTries) {
      known = false;
      break;
    }
  }
  if (result != 1) {
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_.experts = *landed;
  }
  if (!known) {
    loan_.return_due = false;
    plans_off("a prefill loan return landed on no split: the pages' split is unknown");
    return -1;
  }
  if (result != 1) loan_.return_due = false;
  return result;
}

void Engine::end_prefill_loan(Session& s, bool inside_request) {
  if (!owns_prefill_loan(s)) return;
  std::lock_guard<std::mutex> loan_lock(loan_mu_);

  // Ensure any submitted prefill work on this sequence has finished before freeing the wide workspace and restoring
  // expert residency.
  if (s.seq() && api_->ready) {
    while (api_->ready(s.seq()) == 0) os::sleep_us(50);
  }

  double wall_free = 0;
  if (loan_.wide_plan) {
    const double tf0 = os::now_ms();
    api_->plan_free(loan_.wide_plan);
    wall_free = os::now_ms() - tf0;
    loan_.wide_plan = nullptr;
    note_workspace(double(loan_.ws_bytes), -1, wall_free);
  }
  loan_.ws_lease.release();
  // From here the session's passes run on the load's plan and width.
  loan_.owner.store(nullptr, std::memory_order_release);
  loan_.active.store(false, std::memory_order_release);
  loan_.yield_requested.store(false, std::memory_order_release);

  const int base_experts = loan_.base_experts;
  const int from_experts = loan_.current_experts;
  flyx_residency_cost back{};
  int landed = from_experts;
  if (base_experts >= 0 && from_experts != base_experts) {
    // The barrier lets the sole open request's own return through; with another request open the backend does not
    // set it (1), and set_expert_residency would refuse too: the pages stay lent until the last open request closes.
    bool quiesced = !inside_request;
    if (inside_request && api_->request_boundary && s.seq()) quiesced = api_->request_boundary(s.seq(), 2) == 0;
    loan_.return_due = true;
    if (quiesced && return_lent_experts(base_experts, from_experts, &landed, &back) == 0 && landed != from_experts)
      note_page_price(from_experts, landed, back.ms);  // the return against its price, as a move's
    if (loan_.return_due) {
      std::lock_guard<std::mutex> lock(plan_mu_);
      dyn_.experts = from_experts;  // what the device holds until the return is made
    }
  }

  if (opt_.verbose)
    log::info("flyx: prefill loan ended: freed %d-row workspace (%.1f ms), %s %d -> %d experts (%.1f ms)",
              loan_.wide_chunk, wall_free, loan_.return_due ? "return deferred (another request open):" : "restored",
              from_experts, loan_.return_due ? base_experts : landed, back.ms);

  loan_.wide_chunk = 0;
  loan_.lend_bytes = 0;
  loan_.ws_bytes = 0;
  if (!loan_.return_due) {
    loan_.base_experts = -1;
    loan_.current_experts = -1;
  }
}

void Engine::settle_loan_return() {
  std::lock_guard<std::mutex> loan_lock(loan_mu_);
  if (!loan_.return_due) return;
  int landed = loan_.current_experts;
  flyx_residency_cost back{};
  const int from = loan_.current_experts;
  if (return_lent_experts(loan_.base_experts, from, &landed, &back) == 1) return;  // a request still open
  if (landed != from) note_page_price(from, landed, back.ms);
  if (opt_.verbose)
    log::info("flyx: prefill loan return made once the requests closed: %d -> %d experts (%.1f ms)", from, landed,
              back.ms);
  loan_.base_experts = -1;
  loan_.current_experts = -1;
}

void Engine::note_page_price(int from, int to, double ms) {
  const auto a = plan_weights_at(from), b = plan_weights_at(to);  // (each takes plan_mu_ itself)
  if (!a || !b || ms <= 0) return;
  std::lock_guard<std::mutex> lock(plan_mu_);
  note_page_price_locked(a->first > b->first ? a->first - b->first : b->first - a->first, ms, plan::page_way(from, to));
}

void Engine::note_page_price_locked(uint64_t planned, double ms, plan::PageWay way) {
  const double priced = plan::pages_ms(planned, dyn_.link, way);
  if (planned == 0 || ms <= 0 || priced <= 0) return;
  dyn_.scale_samples.push_back(ms / priced);
  while (dyn_.scale_samples.size() > kRecentMoves) dyn_.scale_samples.pop_front();
  dyn_.link.switch_scale = std::max(1.0, lower_median(dyn_.scale_samples));
}

void Engine::note_workspace(double bytes, double alloc_ms, double free_ms) {
  std::lock_guard<std::mutex> lock(plan_mu_);
  auto add = [](std::deque<std::pair<double, double>>& q, double x, double y) {
    q.emplace_back(x, y);
    while (q.size() > kRecentMoves) q.pop_front();
  };
  if (alloc_ms >= 0) add(dyn_.ws_alloc_recent, bytes, alloc_ms);
  if (free_ms >= 0) add(dyn_.ws_free_recent, bytes, free_ms);
  auto fit = [](const std::vector<std::pair<double, double>>& load, const std::deque<std::pair<double, double>>& recent) {
    std::vector<std::pair<double, double>> points(load);
    points.insert(points.end(), recent.begin(), recent.end());
    return plan::fit_cost_line(points);
  };
  dyn_.workspace.alloc = fit(dyn_.ws_alloc_load, dyn_.ws_alloc_recent);
  dyn_.workspace.free = fit(dyn_.ws_free_load, dyn_.ws_free_recent);
  dyn_.workspace.measured = !dyn_.ws_alloc_load.empty() || !dyn_.ws_alloc_recent.empty();
}

void Engine::time_loan_workspace() {
  // Two temporary plans (flyx_program::temporary: their own row buffers, allocated and zeroed): the alignment's rows
  // and the load's pass, each lowered and freed now, before any session, as a loan's is.  The line through them (and
  // the loans' own timings after) prices a loan's workspace.  The device's memory after the load may not hold a second
  // pass's buffers beside the shared ones: a lowering that fails gives no point, and the wider one is tried again at
  // half its rows (aligned) while that stays above the alignment's.
  auto time_one = [&](int rows) {
    flyx_memory_info before{}, after{};
    api_->memory(bm_, &before);
    flyx_plan* p = nullptr;
    const double t0 = os::now_ms();
    const int rc = plan::lower_prefill(api_, bm_, *model_, rows, &p, /*temporary=*/true);
    const double alloc_ms = os::now_ms() - t0;
    if (rc != 0 || !p) {
      if (p) api_->plan_free(p);
      return false;
    }
    api_->memory(bm_, &after);
    const double t1 = os::now_ms();
    api_->plan_free(p);
    const double free_ms = os::now_ms() - t1;
    const double bytes = after.workspace > before.workspace ? double(after.workspace - before.workspace) : 0.0;
    std::lock_guard<std::mutex> lock(plan_mu_);
    dyn_.ws_alloc_load.emplace_back(bytes, alloc_ms);
    dyn_.ws_free_load.emplace_back(bytes, free_ms);
    return true;
  };
  const int lo = std::max(1, prefill_align_);
  time_one(lo);
  for (int rows = prefill_chunk_; rows > lo; rows = std::max(lo, rows / 2 / lo * lo))
    if (time_one(rows)) break;
  note_workspace(0, -1, -1);  // fit
  if (opt_.verbose) {
    std::lock_guard<std::mutex> lock(plan_mu_);
    log::info("flyx: a prefill loan's workspace: lowered in %.2f ms + %.3f ms/MB, freed in %.2f ms + %.3f ms/MB%s",
              dyn_.workspace.alloc.fixed_ms, dyn_.workspace.alloc.ms_per_byte * 1e6, dyn_.workspace.free.fixed_ms,
              dyn_.workspace.free.ms_per_byte * 1e6, dyn_.workspace.measured ? "" : " (not timed: no loan is priced)");
  }
}

}  // namespace flyx
