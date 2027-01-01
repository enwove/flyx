// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The engine's room: the context and the sessions the device and host memory hold beside the weights.
#include "core/exec/engine.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "core/exec/budget.h"
#include "core/exec/generation.h"
#include "core/exec/session_room.h"
#include "core/exec/unified_session_capacity.h"
#include "core/interfaces/options.h"
#include "core/os/log.h"
#include "core/os/os.h"
#include "core/plan/budget.h"
#include "core/plan/decode_round_cost.h"
#include "core/plan/load_placement.h"
#include "core/plan/manifest_objects.h"
#include "core/plan/pageable_stage.h"
#include "core/plan/resource_walk.h"
#include "core/plan/walk_index.h"

namespace flyx {

void debit_extra_arenas(plan::PrefillBudgets& budget, const flyx_seq_size& size,
                        size_t sessions, int committed) {
  if (sessions <= size_t(committed)) return;
  const size_t extra = sessions - size_t(committed);
  const auto debit = [extra](uint64_t& room, uint64_t bytes) {
    if (room) room = bytes > (room - 1) / extra ? 1 : room - bytes * extra;
  };
  debit(budget.device_bytes, plan::session_device_bill(size, true));
  debit(budget.pinned_bytes, size.pinned);
  debit(budget.ram_bytes, size.host);
}

plan::ContextFit decode_layout_fit(const plan::UnifiedPlan& layout, const plan::PrefillBudgets& budget,
                                    bool before_weights) {
  using plan::ContextFit;
  using plan::CtxLimit;
  const auto& walk = layout.walk_result;
  if (!layout.manifest || !walk.valid)
    return ContextFit::unsized(layout.error.empty() ? "cannot size the full decode layout" : layout.error);
  // At least 2: a budget of 1 is one the sessions used up (debit_extra_arenas), where no layout runs, not even one that
  // keeps nothing in the pool.
  const uint64_t device = std::max<uint64_t>(plan::walk_device_need(walk), 2);
  // With the sessions' graph room the solve lent it: its rounds capture no graphs of it.
  const uint64_t device_budget = budget.device_bytes ? budget.device_bytes + layout.lent_graph_bytes : 0;
  if (device_budget && device > device_budget)
    return ContextFit::shortage(CtxLimit::kGpu, "decode VRAM", device, device_budget);
  if (!layout.ok) return ContextFit::unsized(layout.error.empty() ? "cannot solve decode layout" : layout.error);
  const uint64_t pinned = before_weights ? plan::quoted_load_pinned_bytes(layout) : walk.host_peak_bytes;
  if (budget.pinned_bytes && pinned > budget.pinned_bytes)
    return ContextFit::shortage(CtxLimit::kHost, "pinned decode RAM", pinned, budget.pinned_bytes);
  const uint64_t ram = pinned + std::min(UINT64_MAX - pinned, walk.private_pageable_bytes);
  if (budget.ram_bytes && ram > budget.ram_bytes)
    return ContextFit::shortage(CtxLimit::kHost, "decode RAM", ram, budget.ram_bytes);
  return {};
}

SessionKeep session_keep(uint64_t total, int64_t user_reserve, uint64_t live_floor, uint64_t device_floor,
                         uint64_t granularity) {
  const bool gpu_paged = os::gpu_memory_paged();
  SessionKeep k;
  k.wddm = plan::wddm_device_memory(gpu_paged, std::max(live_floor, device_floor));
  k.kept = exec::session_device_reserve(total, gpu_paged, user_reserve, live_floor, device_floor, granularity);
  k.session = plan::session_room_device_reserve(k.kept, k.wddm, user_reserve >= 0);
  return k;
}

plan::ContextFit Engine::check_shared_kv_fit(int end, const Session* reuse, const std::vector<KvForecast>& running,
                                             KvForecast* incoming, const plan::SessionPlan* requested,
                                             const SessionChange& change, int chunk) {
  using plan::ContextFit;
  using plan::CtxLimit;
  *incoming = {};
  if (!unified_manifest_load_ || !api_->kv_pool_usage || !steady_decode_budgets_) return {};

  std::lock_guard<std::recursive_mutex> lock(resource_plan_mu());
  const auto& plan_in = requested ? *requested : full_session_;
  const bool continuing = reuse && reuse->capacity() >= plan_in.layout.max_ctx;
  const uint64_t id = reuse ? reuse->plan_session_id() : 0;
  auto work = make_unified_work_batch(1, 0, true);
  work.max_ctx = continuing ? reuse->capacity() : plan_in.layout.max_ctx;
  const int64_t demand_end = work.decode_demand_end(end);
  flyx_kv_pool_usage all{}, current{};
  if (api_->kv_pool_usage(bm_, 0, 0, &all) != 0) return ContextFit::unsized("cannot query shared KV pool usage");
  current = all;
  if (id && api_->kv_pool_usage(bm_, id, demand_end, &current) != 0)
    return ContextFit::unsized("cannot query session KV pool usage");

  interfaces::BoundModelTree bound;
  if (continuing) {
    bound.session.kv_geometry = reuse->kv_geometry();
    incoming->demand_device = std::max(current.demand_live, current.demand_target);
  } else if (work.max_ctx != full_session_.layout.max_ctx || plan_in.size.demand_device) {
    // A short sequence can have different KV homes, index groups and arena thresholds.
    // Quote its actual layout, at the requested end, without creating a sequence.
    auto layout = plan_in.layout;
    layout.paged_kv = FLYX_PAGED_KV_SESSION;
    layout.demand_end = demand_end;
    flyx_seq_size size{};
    std::string why;
    if (!query_seq_geometry(api_, bm_, layout, &size, &bound.session.kv_geometry, &why))
      return ContextFit::unsized(why.empty() ? "cannot query session K/V geometry" : why);
    incoming->demand_device = size.demand_device;
  } else {
    bound.session.kv_geometry = load_kv_geometry_.get();
  }
  bound.session.context_cap = work.max_ctx;

  plan::PrefillBudgets held{current.other_device, current.other_pinned,
                            current.other_pinned + current.other_pageable};
  auto add = [](uint64_t& total, uint64_t n) { total += std::min(UINT64_MAX - total, n); };
  auto difference = [](uint64_t a, uint64_t b) { return a - std::min(a, b); };
  for (const uint64_t peer : change.leaving) {
    flyx_kv_pool_usage others{};
    if (api_->kv_pool_usage(bm_, peer, 0, &others) != 0) return ContextFit::unsized("cannot query idle session KV pool usage");
    const uint64_t pinned = difference(all.other_pinned, others.other_pinned);
    const uint64_t pageable = difference(all.other_pageable, others.other_pageable);
    held.device_bytes = difference(held.device_bytes, difference(all.other_device, others.other_device));
    held.pinned_bytes = difference(held.pinned_bytes, pinned);
    held.ram_bytes = difference(held.ram_bytes, pinned + pageable);
  }
  add(held.device_bytes, incoming->demand_device);
  // A peer's physical pages are already in held. Only add the still-unmapped part
  // of its forecast. Simulated peers at load have no session ID and no live pages.
  for (const auto& r : running) {
    flyx_kv_pool_usage others = all;
    if (r.session_id && api_->kv_pool_usage(bm_, r.session_id, 0, &others) != 0)
      return ContextFit::unsized("cannot query peer session KV pool usage");
    const uint64_t device = difference(all.other_device, others.other_device);
    const uint64_t pinned = difference(all.other_pinned, others.other_pinned);
    const uint64_t pageable = difference(all.other_pageable, others.other_pageable);
    add(held.device_bytes, difference(r.pages.device_bytes, difference(device, others.demand_live)));
    add(held.device_bytes, difference(r.demand_device, others.demand_live));
    add(held.pinned_bytes, difference(r.pages.pinned_bytes, pinned));
    add(held.ram_bytes, difference(r.pages.ram_bytes, pinned + pageable));
  }
  auto budget = *steady_decode_budgets_;
  const size_t sessions = std::max(running.size() + 1, size_t(ledger_.reservations("session")) -
                                                           change.leaving.size() + size_t(change.made));
  debit_extra_arenas(budget, full_session_.size, sessions, sessions_.committed());
  auto debit = [](uint64_t& room, uint64_t bytes) {
    if (!room) return true;  // unbounded
    if (bytes >= room) return false;
    room -= bytes;
    return true;
  };
  if (!debit(budget.device_bytes, held.device_bytes))
    return ContextFit::shortage(CtxLimit::kGpu, "decode VRAM", held.device_bytes, budget.device_bytes);
  if (!debit(budget.pinned_bytes, held.pinned_bytes))
    return ContextFit::shortage(CtxLimit::kHost, "pinned decode RAM", held.pinned_bytes, budget.pinned_bytes);
  if (!debit(budget.ram_bytes, held.ram_bytes))
    return ContextFit::shortage(CtxLimit::kHost, "decode RAM", held.ram_bytes, budget.ram_bytes);

  // The same sparse spans and placement choices as decode, including FP8 scales and draft copies.
  const auto loop = make_unified_loop_context();
  plan::PlanRequest request = exec::make_plan_request(loop, &bound, work);
  request.state = exec::snapshot_runtime_state(loop, work);
  request.state.budgets = budget;
  request.state.decode_budgets = budget;
  request.state.graph_room = graph_room_state(sessions);
  const auto candidate = unified_planner_.solve_decode_layout(request, end, /*use_cache=*/false);
  if (auto fit = decode_layout_fit(candidate, budget); !fit.fits()) return fit;

  incoming->round_ms = candidate.exec_ms;
  incoming->holds_layers = plan::holds_every_layer(candidate);
  if (!incoming->holds_layers || !change.leaving.empty()) {
    // No CPU MLPs: a prompt pass streams the dense layers off the device, whose further rows cost the GPU's work alone.
    const plan::ExpertGroupShares shares(*candidate.manifest, &expert_heat_);
    plan::DecodeRoundModel rows;
    rows.manifest = candidate.manifest.get();
    rows.walk = &candidate.walk_plan;
    rows.estimate = loop.estimate_step_work;
    rows.shares = &shares;
    rows.speeds = &hardware_speeds_;
    const int wide = std::max(2, prefill_base());
    const double one = plan::price_decode_round(rows, 1, end), pass = plan::price_decode_round(rows, wide, end);
    if (one > 0.0 && pass > 0.0)
      incoming->prompt = {
          .pass_ms = one,
          .row_ms = std::max(0.0, pass - one) / (wide - 1),
          .pass_rows = widest_pass_rows(int(work.max_ctx), bound.session.kv_geometry.get(), explicit_chunk(chunk))};
  }
  const auto& layout = candidate.walk_plan;
  const uint64_t gran = std::max<uint64_t>(1, candidate.walk_granule_bytes);
  const plan::WalkIndex index(*candidate.manifest);
  for (const auto& obj : candidate.manifest->objects) {
    if (obj.scope != interfaces::ObjectScope::session || !obj.persistent) continue;
    const auto keep = layout.keep[obj.id];
    if (keep != plan::Keep::resident && keep != plan::Keep::host_read) continue;
    const uint64_t bytes = index.committed_bytes(size_t(obj.id), gran);
    const uint64_t mapped = plan::whole_granules(bytes, gran);
    if (keep == plan::Keep::resident) {
      incoming->pages.device_bytes += mapped;
    } else {
      incoming->pages.ram_bytes += mapped;
      if (!plan::host_copy_pageable(layout, size_t(obj.id))) incoming->pages.pinned_bytes += mapped;
    }
  }
  return {};
}

bool Engine::fits_shared_kv(int end, const Session* reuse, const std::vector<KvForecast>& running,
                            KvForecast* incoming, const plan::SessionPlan* requested,
                            const SessionChange& change, int chunk) {
  return check_shared_kv_fit(end, reuse, running, incoming, requested, change, chunk).fits();
}

int Engine::widest_pass_rows(int context, const interfaces::SessionKvGeometry* g, int chunk) const {
  const int widest = std::max(1, prefill_pass_rows_cap(std::min(backend_max_prefill_rows(), std::max(context, 1)), g));
  return chunk > 0 ? std::min(chunk, widest) : widest;
}

plan::SessionPlan Engine::plan_for_capacity(int capacity) const {
  std::lock_guard lock(session_mu_);
  // ABI 56 permits draft windows and their rollback policy to depend on the sequence capacity.
  if (model_->drafters() > 0) return full_session_;
  const auto shorter = plan::plan_for_capacity(api_, bm_, full_session_, capacity,
                                              ledger_.budget() ? budget_.sessions_room : UINT64_MAX, host_room(),
                                              host_pageable_budget_);
  if (qsa_rounds(full_session_.layout) != qsa_rounds(shorter.layout)) return full_session_;
  return shorter;
}

bool Engine::session_plan(const flyx_seq_layout& layout, plan::SessionPlan* out, std::string* err) const {
  std::lock_guard lock(session_mu_);
  const flyx_seq_layout& loaded = full_session_.layout;
  if (layout.method != loaded.method || layout.method_arg != loaded.method_arg ||
      layout.strata_from != loaded.strata_from)
    return *err = "another K/V method, copy or AUTO switch than the loaded sessions'", false;
  *out = {};
  out->layout = layout;
  out->sizing_epoch = session_bill_epoch_;
  if (api_->seq_size(bm_, &layout, &out->size) != 0) {
    const char* detail = api_->last_error();
    return *err = std::string("seq_size: ") + (detail && *detail ? detail : "refused"), false;
  }
  return true;
}

bool Engine::reserve_session(const plan::SessionPlan& plan, Lease* gpu, Lease* host, Lease* pageable, std::string* err) {
  static std::atomic<uint64_t> next_id{1};
  const auto owner = std::to_string(next_id++);
  std::lock_guard lock(session_mu_);
  if (plan.size.host_mapped > plan.size.host) {
    *err = "backend session bill has host_mapped exceeding host";
    return false;
  }
  const uint64_t unmapped = plan.size.host - plan.size.host_mapped;
  const uint64_t pg_used = host_unmapped_in_use();
  const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
  // A zero host budget means no host bytes (the device ledger also supports an unknown budget).
  if (plan.size.host > host_ledger_.available() || unmapped > pg_avail) {
    *err = "not enough host memory for another session's K/V and checkpoints (--kv-ram)";
    return false;
  }
  const uint64_t session_dev_bill = plan::session_device_bill(plan.size, unified_manifest_ready_);
  // The device lease and its in-flight count appear together to session_counts(): a refusal below drops the lease
  // before the lock is given back.
  const auto counts = sessions_.lock_counts();
  Lease device = ledger_.reserve("session", owner, session_dev_bill, err);
  if (!device) {
    *err = "not enough GPU memory for another session: " + *err;
    return false;
  }
  Lease total_host = host_ledger_.reserve("session", owner, plan.size.host, err);
  if (!total_host) return false;
  *pageable = pageable_ledger_.reserve("session", owner, unmapped, err);
  if (!*pageable) return false;
  *host = std::move(total_host);
  *gpu = std::move(device);
  host_mapped_.fetch_add(plan.size.host_mapped);
  sessions_.build_began();  // the caller's build ends it (Session)
  note_graph_sessions();
  bump_decode_state_epoch();
  return true;
}

void Engine::note_decode_bound(uint32_t round_graphs, uint64_t lent_graph_bytes) {
  bound_round_graphs_.store(round_graphs);
  bound_lent_graph_bytes_.store(lent_graph_bytes);
  note_graph_sessions();
}

void Engine::note_graph_sessions() {
  // Read after the write it follows (a publish's bits, an admission's lease): of a publish and an admission side by
  // side, one reads the other's.
  const uint32_t round_graphs = bound_round_graphs_.load();
  if (round_graphs == 0) return;
  const int leased = int(ledger_.reservations("session"));
  const auto raise = [leased](std::atomic<int>& most_of) {
    int most = most_of.load();
    while (leased > most && !most_of.compare_exchange_weak(most, leased)) {
    }
    return leased > most;
  };
  const bool own = (round_graphs & FLYX_ROUND_GRAPHS_OWN) && raise(graph_own_sessions_most_);
  const bool batch = (round_graphs & FLYX_ROUND_GRAPHS_BATCH) && raise(graph_batch_sessions_most_);
  if (own || batch) bump_decode_state_epoch();
}

plan::RuntimeStateSnapshot::GraphRoom Engine::graph_room_state(size_t sessions) const {
  const exec::CommittedSessionBills bills = committed_session_bills();
  const uint64_t graph_device = bills.known ? bills.graph_device : full_session_.size.graph_device;
  const uint64_t graph_batch_device = bills.known ? bills.graph_batch_device : full_session_.size.graph_batch_device;
  const uint64_t n = std::max<uint64_t>(sessions, uint64_t(std::max(1, sessions_.committed())));
  plan::RuntimeStateSnapshot::GraphRoom room;
  room.own = n * graph_device;
  room.batch = n * graph_batch_device;
  room.own_taken = uint64_t(std::max(0, graph_own_sessions_most_.load())) * graph_device;
  room.batch_taken = uint64_t(std::max(0, graph_batch_sessions_most_.load())) * graph_batch_device;
  return room;
}

void Engine::note_paged_owner(bool live) {
  sessions_.note_owner(live);
  bump_decode_state_epoch();
}

bool Engine::probe_session_bills(const flyx_seq_layout& layout, exec::CommittedSessionBills* out,
                                 std::string* err, bool at_capacity) const {
  *out = {};
  if (!api_ || !bm_ || !api_->seq_size) return *err = "no backend model to size sessions", false;
  flyx_seq_layout shared = layout;
  shared.paged_kv = FLYX_PAGED_KV_SESSION;
  flyx_seq_size fixed{};
  if (api_->seq_size(bm_, &shared, &fixed) != 0)
    return *err = "seq_size: " + exec::backend_message(api_, "refused"), false;
  // Only the fixed arena is committed per session. The walk prices one active prefix at capacity.
  // Linear demand buffers outside the manifest also need to fit once, never once per idle session.
  auto active = fixed;
  if (at_capacity && fixed.demand_device)
    active.unpaged_device += fixed.demand_device;
  *out = exec::committed_session_bills(active, fixed);
  return true;
}

void Engine::invalidate_session_bills() const {
  sessions_.forget_bills();
  bump_decode_state_epoch();
}

exec::CommittedSessionBills Engine::committed_session_bills() const {
  std::unique_lock<std::recursive_mutex> admission(session_mu_, std::try_to_lock);
  if (!admission.owns_lock()) {
    // Busy: the last sizing's bills (a width change that bumped the epoch is priced at the next call that gets in).
    return sessions_.bills().value_or(exec::CommittedSessionBills{});
  }
  if (full_session_.layout.max_ctx <= 0) return {};  // no loaded layout: nothing committed to size
  const uint64_t epoch = session_bill_epoch_;
  if (const auto stored = sessions_.bills(epoch)) return *stored;
  exec::CommittedSessionBills bills;
  std::string why;
  if (!probe_session_bills(full_session_.layout, &bills, &why)) {
    if (opt_.verbose) log::warn("flyx: the committed sessions' bills: %s", why.c_str());
    return {};
  }
  sessions_.store_bills(bills, epoch);
  return bills;
}

int Engine::sessions_that_fit() const {
  std::lock_guard lock(session_mu_);
  uint64_t n = ledger_.budget() && budget_.session_bytes ? ledger_.available() / budget_.session_bytes : 1 << 20;
  if (budget_.session_host_bytes)
    n = std::min(n, host_ledger_.available() / budget_.session_host_bytes);
  const uint64_t unmapped = budget_.session_host_bytes > budget_.session_host_mapped
                                ? budget_.session_host_bytes - budget_.session_host_mapped
                                : 0;
  if (unmapped) {
    const uint64_t pg_used = host_unmapped_in_use();
    const uint64_t pg_avail = host_pageable_budget_ > pg_used ? host_pageable_budget_ - pg_used : 0;
    n = std::min(n, pg_avail / unmapped);
  }
  return static_cast<int>(std::min<uint64_t>(n, std::numeric_limits<int>::max()));
}

std::string Engine::memory_report() const {
  std::lock_guard lock(session_mu_);
  std::string r;
  if (unified_manifest_load_ && budget_.paged_device > 0) {
    r = "paged GPU " + gb(budget_.paged_device) + " | sessions room " + gb(ledger_.available()) + " of " +
        gb(ledger_.budget());
  } else {
    r = ledger_.report();
  }
  r += " | one session (" + std::to_string(opt_.max_ctx) + " tokens) " + gb(budget_.session_bytes);
  if (budget_.layout.device_positions < opt_.max_ctx)
    r += " on the GPU (K/V of " + std::to_string(budget_.layout.device_positions) + " tokens) and " +
         gb(budget_.session_host_bytes) + " in host memory";
  return r;
}

int Engine::asked_ctx() const {
  const int trained = model_->trained_ctx();
  const int ceiling = trained > 0 ? std::min(trained, interfaces::kMaxContext) : interfaces::kMaxContext;
  return opt_.ctx_max || (!opt_.ctx_given && opt_.max_ctx == 0) ? ceiling : opt_.max_ctx;
}

flyx_seq_size Engine::loaded_session_size(flyx_seq_size size, int ctx) const {
  if (kv_config_.gpu < 0 || (api_->kv_pool_usage && (size.paged || size.demand_device)))
    size.device = plan::session_device_bill(size, true);
  if (size.device_positions == INT32_MAX) size.device_positions = ctx;
  return size;
}

// Only the session changes with the context: the open model, its drafters and any weight already placed stay.
bool Engine::take_context(int ctx, std::string* err) {
  const flyx_seq_layout layout = context_layout(ctx);
  flyx_seq_size size{};
  if (!api_->seq_size || api_->seq_size(bm_, &layout, &size) != 0)
    return *err = "cannot size a session of " + std::to_string(ctx) + " tokens: " +
                  exec::backend_message(api_, "seq_size failed"),
           false;
  if (!refresh_load_kv_geometry(layout, err)) return false;
  opt_.max_ctx = ctx;
  size = loaded_session_size(size, ctx);
  full_session_ = {layout, size, ++session_bill_epoch_};
  budget_.layout = layout;
  budget_.session_bytes = size.device;
  budget_.session_host_bytes = size.host;
  budget_.session_host_mapped = size.host_mapped;
  qsa_auto_rounded_sink_ = qsa_auto_rounding_sink();
  invalidate_session_bills();
  return true;
}

bool Engine::settle_context(const char* when, plan::ContextFit (Engine::*check)(), std::string* err) {
  const int wanted = opt_.max_ctx;
  plan::ContextFit bound = (this->*check)();
  if (bound.fits()) return true;
  if (bound.state == plan::ContextFit::State::short_of_memory && !opt_.ctx_max)
    return *err = "--ctx " + std::to_string(wanted) + " does not fit" + when + ". " + bound.why, false;
  // Each try sizes a session and solves a layout, about 10 ms on a large MoE: a context within 1/4096 of the longest
  // is taken for it.
  int lo = 0, hi = wanted;
  while (bound.state == plan::ContextFit::State::short_of_memory && hi - lo > std::max(1, lo / 4096)) {
    const int mid = lo + (hi - lo) / 2;
    if (!take_context(mid, err)) return false;
    plan::ContextFit fit = (this->*check)();
    if (fit.fits()) {
      lo = mid;
    } else {
      hi = mid;
      bound = std::move(fit);
    }
  }
  if (bound.state == plan::ContextFit::State::unknown) return *err = bound.why, false;
  if (!lo) return *err = std::string("no context fits the selected model") + when + ". " + bound.why, false;
  if (opt_.max_ctx != lo && !take_context(lo, err)) return false;
  budget_.ctx_limit = bound.limit;
  unified_planner_.clear_cache();
  log::info("flyx: --ctx max selected %d tokens%s (upper bound %d): %s", lo, when, wanted, bound.why.c_str());
  return true;
}

// Before a weight is read: the whole session and the steady decode layout at the end of the context, on the budgets
// the open model leaves.
plan::ContextFit Engine::context_fits_before_weights() {
  using plan::ContextFit;
  using plan::CtxLimit;
  std::string why;
  flyx_memory_info memory{};
  if (api_->memory && api_->memory(bm_, &memory) != 0)
    return ContextFit::unsized(exec::backend_message(api_, "memory() failed after unified open"));
  uint64_t pinned_used = 0, pinned_cap = 0;
  if (!host_pinned(&pinned_used, &pinned_cap)) return ContextFit::unsized("cannot query pinned host capacity");
  exec::CommittedSessionBills bills;
  if (!probe_session_bills(full_session_.layout, &bills, &why, /*at_capacity=*/true)) return ContextFit::unsized(why);
  sessions_.store_bills(bills, full_session_.sizing_epoch);
  const auto pending = exec::pending_sessions(bills, session_counts().committed, 0, false);
  if (pending.host > host_ledger_.available())
    return ContextFit::shortage(CtxLimit::kHost, "session RAM", pending.host, host_ledger_.available());
  if (pending.unmapped > host_pageable_budget_)
    return ContextFit::shortage(CtxLimit::kHost, "session process memory", pending.unmapped, host_pageable_budget_);
  if (const uint64_t room = pinned_cap - std::min(pinned_cap, pinned_used); pinned_cap && pending.pinned > room)
    return ContextFit::shortage(CtxLimit::kHost, "pinned session RAM", pending.pinned, room);
  if (memory.total == 0) return {};
  if (const uint64_t room = memory.free - std::min(memory.free, budget_.device_reserve); pending.device > room)
    return ContextFit::shortage(CtxLimit::kGpu, "session VRAM", pending.device, room);
  if (!unified_manifest_load_) return {};

  // With demand paging the initial bucket alone says nothing about whether the last token fits.
  // Quote the steady layout at the end of this context. The planner bills the owner's paged K/V
  // and movable weights, while prefill_budgets deducts the session arenas exactly once.
  const interfaces::BoundModelTree bound = full_context_binding();
  const auto loop = make_unified_loop_context();
  // The solver places the full speculative round at the supplied end position. Starting
  // it at ctx - 1 here would count the extra rows again in the manifest's context.
  plan::PlanRequest request = exec::make_plan_request(loop, &bound, make_unified_work_batch(1, 0, true));
  request.state = exec::snapshot_runtime_state(loop, request.work);
  request.state.weights_on_disk = true;
  const auto& budget = request.state.budgets;
  if (!budget.device_bytes) {
    plan::PrefillBudgets checked;
    if (!prefill_budgets({}, &checked, &why)) return ContextFit::unsized(why);
    return ContextFit::shortage(CtxLimit::kGpu,
                                "no decode VRAM remains after reserving session memory and device headroom");
  }
  const plan::UnifiedPlan end = unified_planner_.solve_decode_layout(request, opt_.max_ctx, /*use_cache=*/false);
  plan::ContextFit fit = decode_layout_fit(end, budget, /*before_weights=*/true);
  if (!fit.fits()) return fit;
  // What the setup being opened does at the end of the context, for --auto (plan::SetupSearch::take).
  const int ctx = opt_.max_ctx, on_gpu = std::min(ctx, full_session_.layout.device_positions);
  load_quote_.end_ms = end.exec_ms;
  load_quote_.end_off_gpu = plan::bytes_off_gpu(end);
  load_quote_.end_rate = quoted_rate(end, ctx);
  load_quote_.all_on_gpu = plan::holds_weights_and_kv(end) && on_gpu >= ctx;
  if (opt_.verbose) {
    const auto mib = [](uint64_t bytes) { return double(bytes) / 1048576.0; };
    log::info("flyx: load quote at %d tokens, %d of them on the GPU: %.2f ms a round, %.1f MiB of weights off the GPU, "
              "%.1f of %.1f MiB taken beside a session of %.1f",
              ctx, on_gpu, end.exec_ms, mib(plan::weight_bytes_off_gpu(end)),
              mib(plan::walk_device_need(end.walk_result)), mib(budget.device_bytes), mib(pending.device));
  }
  return fit;
}

interfaces::BoundModelTree Engine::full_context_binding() const {
  interfaces::BoundModelTree bound;
  bound.session.kv_geometry = load_kv_geometry_.get();
  bound.session.context_cap = opt_.max_ctx;
  return bound;
}

// With the weights placed: admission's own check of a request that fills the context, on the budgets the placement
// left.  Those can be under what the load was planned on (CUDA graphs, draft heads, the experts' gather scratch, other
// processes).
plan::ContextFit Engine::context_fits_after_weights() {
  KvForecast forecast;
  return check_shared_kv_fit(opt_.max_ctx, nullptr, {}, &forecast, nullptr);
}

// Whatever else leaves the GPU for them (the embedding table costs a round nothing), each split checked before the
// weights are read.
bool Engine::split_load_kv(std::string* err) {
  if (!kv_config_.split_open) return true;
  const int ctx = opt_.max_ctx;
  const auto quote = [&](int positions) -> std::optional<plan::ContextQuote> {
    kv_config_.split_at(positions);
    if (!take_context(ctx, err)) return std::nullopt;
    plan::ContextFit fit = context_fits_before_weights();
    if (fit.state == plan::ContextFit::State::unknown) return *err = std::move(fit.why), std::nullopt;
    return plan::ContextQuote{.fits = fit.fits(), .end_ms = load_quote_.end_ms};
  };
  const std::optional<int> kept = unified_planner_.exact_kv_positions(ctx, quote);
  if (!kept) return false;
  kv_config_.split_at(*kept);
  return take_context(ctx, err);
}

}  // namespace flyx
