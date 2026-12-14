// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A request's prefill plan on the engine: its pass width (a per-request width override, set_pass_rows), the prefill
// plan and pass ends it runs (a forced shape's or the load's), its admission (open_request, a forced shape's residency
// moved first) and the facts its records carry.  The per-request plan switch and the prefill expert borrow are
// retired: the unified paged resource planner owns every load's plan.
#include <algorithm>
#include <climits>
#include <optional>
#include <string>

#include "core/exec/engine.h"
#include "core/exec/plans.h"
#include "core/os/log.h"
#include "core/session/session.h"

namespace flyx {

void Engine::isolate_plan_residency(std::string reason) {
  // The caller holds the shape lock (shape_mu_) or is still loading the engine.
  residency_isolated_reason_ = std::move(reason);
  residency_isolated_.store(true, std::memory_order_release);
}

bool Engine::set_pass_rows(int rows, std::string* err) {
  if (rows == prefill_chunk_) return true;
  ++session_bill_epoch_;
  const int had = prefill_chunk_, base = load_pass_rows_ > 0 ? load_pass_rows_ : prefill_base();
  auto take = [&](flyx_plan* plan, int plan_rows) {
    api_->plan_free(plans_.prefill);
    std::lock_guard lock(plan_mu_);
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
    if (mi.workspace != before && !ledger_.resize(&budget_.workspace, mi.workspace, &why, /*past_budget=*/true)) {
      log::warn("flyx: the workspace's lease after prefill passes of %d rows: %s", prefill_chunk_, why.c_str());
      if (err) *err = std::move(why);
      changed = false;
    }
    plan_update_session_room();
    if (mi.workspace >= least) workspace_at_[prefill_chunk_] = mi.workspace;
  }
  // A failed lower or a rollback can leave a different allocation at the same logical width.
  plan::SessionPlan priced;
  if (!session_plan(full_session_.layout, &priced, err)) return false;
  full_session_ = priced;
  budget_.session_bytes = priced.size.device;
  budget_.session_host_bytes = priced.size.host;
  budget_.session_host_mapped = priced.size.host_mapped;
  return changed;
}

bool Engine::apply_per_request_prefill_chunk(int rows, std::string* err) {
  if (rows <= 0 || rows > INT_MAX) {
    if (err) *err = "prefill_chunk_override must be in 1..INT_MAX";
    return false;
  }
  if (plan::user_prefill_width_refused(api_, bm_, opt_.backend_options, rows,
                                       interfaces::PrefillOrder::pass_by_pass, /*explicit_order=*/false, err))
    return false;
  per_request_forced_rows_.store(rows, std::memory_order_release);
  // The default planner: the same lowering --prefill-chunk uses at load (set_pass_rows -> plan::lower_prefill);
  // plan_boundary's plan_widths() is now just this width, so its plan_move (if any) keeps it through the same path.
  std::string why;
  if (!set_pass_rows(rows, &why)) {
    if (err) *err = why.empty() ? "prefill passes of " + std::to_string(rows) + " rows: refused" : why;
    return false;
  }
  return true;
}

bool Engine::restore_prefill_chunk(int saved_rows, std::string* err) {
  per_request_forced_rows_.store(0, std::memory_order_release);
  // Under the new planner nothing is lowered at apply, so the width is the load's and this is a no-op; where
  // plan_boundary's own move did leave another width, it goes back the same way.
  if (saved_rows <= 0 || saved_rows == prefill_chunk_) return true;
  std::string why;
  if (!set_pass_rows(saved_rows, &why)) {
    if (err) *err = why.empty() ? "could not restore prefill passes of " + std::to_string(saved_rows) + " rows" : why;
    return false;
  }
  return true;
}

Engine::PlanFacts Engine::plan_facts(const plan::SessionPlan& session) const {
  PlanFacts f;  // epoch 0, experts -1: the load's plan, never switched per request
  f.layout = session.layout;
  f.copies = session.size.copies;
  f.qsa_round = double(session.size.qsa_round_bytes);
  f.qsa_prompt = double(session.size.qsa_prompt_bytes);
  f.strata_from = session.size.strata_from;
  f.rows = prefill_chunk_;
  return f;
}

void Engine::plan_update_session_room() {
  const int64_t weights = int64_t(budget_.weights.bytes());
  const int64_t workspace = int64_t(budget_.workspace.bytes());
  budget_.sessions_room = uint64_t(std::max<int64_t>(0, int64_t(room_at_load_) - weights - workspace));
}

flyx_plan* Engine::active_prefill_plan(const Session& s) const {
  return owns_forced_shape(s) ? forced_.plan : plans_.prefill;
}

int Engine::active_prefill_chunk(const Session& s) const {
  if (owns_forced_shape(s)) return forced_.width;  // exactly the shape's width, narrower or wider than the load's
  return s.pass_rows();  // the engine's passes, no wider than the session's sequence was made for
}

int Engine::active_prefill_end(const Session& s, int pos, int tokens, int next_cut) const {
  if (owns_forced_shape(s)) {
    // Passes of at most the shape's width from the alignment grid; the width is a multiple of the alignment
    // (set_forced_shape), so every pass after the first starts where a fresh prefill would reproduce it.
    const int start = pos / prefill_align_ * prefill_align_;
    return std::min(tokens, start + forced_.width);
  }
  return prefill_end(pos, tokens, next_cut, s.pass_rows());
}

flyx_seq_limits Engine::pass_limits(Session& s) const {
  flyx_seq_limits lim{INT32_MAX, INT32_MAX};
  if (api_ && api_->seq_limits && s.seq() && api_->seq_limits(s.seq(), &lim) != 0)
    lim = {s.pass_rows(), s.pass_rows()};  // the passes the session was built to take
  return lim;
}

Engine::ShapeSessionLocks Engine::acquire_shape_session_locks(bool wait) {
  ShapeSessionLocks out;
  if (wait) {
    out.shape = std::unique_lock<std::mutex>(shape_mu_);
    out.session = std::unique_lock<std::recursive_mutex>(session_mu_);
    return out;
  }
  out.shape = std::unique_lock<std::mutex>(shape_mu_, std::try_to_lock);
  if (!out.shape.owns_lock()) return out;
  out.session = std::unique_lock<std::recursive_mutex>(session_mu_, std::try_to_lock);
  return out;
}

bool Engine::residency_isolated(std::string* reason) const {
  if (!residency_isolated_.load(std::memory_order_acquire)) return false;
  if (reason) {
    std::lock_guard<std::mutex> lock(shape_mu_);
    *reason = residency_isolated_reason_.empty() ? "residency isolated: torn residency split"
                                                 : residency_isolated_reason_;
  }
  return true;
}

std::optional<int> Engine::open_request(Session& s, bool wait, std::string* note) {
  // Holds the shape lock, then admission's, through a forced shape's move and the boundary.
  ShapeSessionLocks locks = acquire_shape_session_locks(wait);
  if (!locks.session.owns_lock()) return std::nullopt;
  if (residency_isolated_.load(std::memory_order_acquire)) {
    if (note) *note = residency_isolated_reason_;
    s.discard_after_isolation(residency_isolated_reason_);
    return FLYX_ERR_DEVICE;
  }
  if (forced_shape_active() && !owns_forced_shape(s)) {
    if (forced_.return_due) {  // a return the last close could not make comes first (no request is open here)
      std::string settle_note;
      if (!settle_forced_return_locked(&settle_note)) {
        if (note) *note = settle_note;
        return FLYX_ERR_DEVICE;
      }
    }
    if (const auto rc = begin_forced_shape_locked(s, note); rc && *rc != 0) return *rc;
  }
  // Null-safe for tests driving admission on an unloaded engine; loaded
  // engines always have api_ here (identical behavior when loaded).
  return api_ && api_->request_boundary ? api_->request_boundary(s.seq(), 1) : 0;
}

bool Engine::settle_forced_return() {
  ShapeSessionLocks locks = acquire_shape_session_locks(true);
  if (forced_.return_due && forced_.owner.load(std::memory_order_acquire) == nullptr) {
    std::string forced_note;
    if (!settle_forced_return_locked(&forced_note)) log::warn("flyx: %s", forced_note.c_str());
  }
  return !residency_isolated_.load(std::memory_order_acquire);
}

}  // namespace flyx
