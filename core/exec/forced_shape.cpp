// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Engine's forced 2D shape: a request that runs as the shape the caller names (core/exec/shape_executor.h), with no
// choice of the engine's own.  See engine.h (ForcedShapeReport) for the sequence.
#include <algorithm>

#include "core/exec/engine.h"
#include "core/os/os.h"
#include "core/session/session.h"

namespace flyx {

ShapeExecutor Engine::shape_executor() const {
  if (shape_nodes_.empty() && model_) shape_nodes_ = model_->prefill_program();
  return ShapeExecutor(api_, bm_, std::span<const flyx_node>(shape_nodes_));
}

bool Engine::set_forced_shape(const ForcedShape& shape, std::string* err) {
  if (!api_ || !bm_) {
    if (err) *err = "no model loaded";
    return false;
  }
  const ShapeExecutor ex = shape_executor();
  ResidencyFacts facts;
  std::string why;
  if (!ex.residency_facts(&facts, &why) || !ex.check(shape, facts, &why)) {
    if (err) *err = why;
    return false;
  }
  if (shape.width % std::max(1, prefill_align_) != 0) {
    if (err) {
      *err = "the shape's width " + std::to_string(shape.width) + " is not a multiple of the backend's prefill alignment " +
             std::to_string(prefill_align_);
    }
    return false;
  }
  auto locks = acquire_borrow_session_locks(true);
  if (forced_.owner.load() != nullptr) {
    if (err) *err = "a forced request is running";
    return false;
  }
  forced_.shape = shape;
  forced_.report = {};
  forced_.active.store(true, std::memory_order_release);
  return true;
}

void Engine::clear_forced_shape() {
  auto locks = acquire_borrow_session_locks(true);
  forced_.active.store(false, std::memory_order_release);
  if (forced_.owner.load() != nullptr) return;  // its request's end clears the rest
  if (forced_.has_default) {
    std::string note;
    forced_.return_due = true;
    settle_forced_return_locked(&note);
  }
  forced_.has_default = false;
  forced_.default_layers.clear();
}

Engine::ForcedShapeReport Engine::forced_shape_report() const {
  std::lock_guard<std::mutex> lock(borrow_mu_);
  ForcedShapeReport r = forced_.report;
  uint64_t captures = 0;
  double seconds = 0;
  if (r.ran && shape_executor().graph_captures(&captures, &seconds)) {
    r.graph_captures = captures - std::min(captures, forced_.captures_before);
    r.graph_capture_ms = std::max(0.0, seconds - forced_.capture_s_before) * 1000.0;
  }
  return r;
}

void Engine::note_forced_memory(int point) {
  flyx_memory_info mem{};
  if (api_ && api_->memory && bm_ && api_->memory(bm_, &mem) == 0) {
    forced_.report.device_process_bytes[point] = mem.process;
    forced_.report.peak_device_process_bytes = std::max(forced_.report.peak_device_process_bytes, mem.process);
  }
  uint64_t usage = 0, cap = 0;
  if (host_pinned(&usage, &cap)) {
    forced_.report.pinned_host_bytes[point] = usage;
    forced_.report.peak_pinned_host_bytes = std::max(forced_.report.peak_pinned_host_bytes, usage);
  }
}

std::optional<int> Engine::begin_forced_shape_locked(Session& s, std::string* note) {
  if (!forced_.active.load(std::memory_order_acquire)) return std::nullopt;
  ForcedShapeReport rep;
  rep.ran = true;
  rep.shape = forced_.shape;
  auto refuse = [&](const std::string& why) -> std::optional<int> {
    rep.refused = why;
    forced_.report = rep;
    if (note) *note = "forced shape refused: " + why;
    return -1;
  };
  if (generations() > 1) return refuse("another generation is running: a forced shape moves residency only for a sole request");
  const ShapeExecutor ex = shape_executor();
  ResidencyFacts facts;
  std::string err;
  if (!ex.residency_facts(&facts, &err)) return refuse(err);
  if (!forced_.has_default) {
    forced_.default_layers = facts.current;
    forced_.has_default = true;
  }
  if (!ex.check(forced_.shape, facts, &err)) return refuse(err);  // exact-or-refuse: nothing has moved
  forced_.report = rep;
  note_forced_memory(0);
  ex.graph_captures(&forced_.captures_before, &forced_.capture_s_before);
  ShapeMoveReport out_move;
  if (!forced_.shape.layers.empty() && !ex.apply_residency(forced_.shape.layers, &out_move, &err)) {
    rep = forced_.report;
    return refuse(err);
  }
  rep = forced_.report;
  rep.out_move = out_move;
  PrefillWorkspaceQuote quote;
  if (api_->prefill_workspace) ex.prefill_workspace(forced_.shape.width, forced_.shape.order, forced_.shape.sub_rows, &quote, nullptr);
  rep.workspace = quote;
  flyx_plan* plan = nullptr;
  const double t0 = os::now_ms();
  if (!ex.lower_prefill(forced_.shape, /*temporary=*/true, &plan, &err)) {
    // Put the residency back where it was before refusing, so the refusal leaves nothing moved.
    if (out_move.moved) {
      ShapeMoveReport back;
      std::string back_err;
      if (!ex.apply_residency(forced_.default_layers, &back, &back_err)) err += "; and the residency could not be restored: " + back_err;
    }
    forced_.report = rep;
    return refuse(err);
  }
  rep.lower_ms = os::now_ms() - t0;
  forced_.plan = plan;
  forced_.width = forced_.shape.width;
  forced_.report = rep;
  note_forced_memory(1);
  forced_.owner.store(&s, std::memory_order_release);
  return 0;
}

bool Engine::settle_forced_return_locked(std::string* note) {
  if (!forced_.return_due || !forced_.has_default) return true;
  const ShapeExecutor ex = shape_executor();
  std::string err;
  ShapeMoveReport back;
  if (!ex.apply_residency(forced_.default_layers, &back, &err)) {
    forced_.report.refused = "return to the default residency refused: " + err;
    if (note) *note = forced_.report.refused;
    return false;
  }
  forced_.report.back_move = back;
  forced_.report.returned = true;
  forced_.return_due = false;
  return true;
}

bool Engine::end_forced_shape(Session& s, bool inside_request) {
  if (!owns_forced_shape(s)) return true;
  auto locks = acquire_borrow_session_locks(true);
  // Drain the prefill's submitted work before anything is freed or moved.
  if (s.seq() && api_->ready) {
    while (api_->ready(s.seq()) == 0) os::sleep_us(50);
  }
  note_forced_memory(2);
  if (forced_.plan) {
    const double t0 = os::now_ms();
    api_->plan_free(forced_.plan);
    forced_.report.free_ms = os::now_ms() - t0;
    forced_.plan = nullptr;
  }
  forced_.width = 0;
  bool ok = true;
  if (forced_.shape.decode == DecodeLayout::return_to_default && forced_.has_default && !forced_.shape.layers.empty()) {
    const bool another = inside_request && api_->request_boundary && s.seq() && api_->request_boundary(s.seq(), 2) != 0;
    forced_.return_due = true;
    if (another) {
      forced_.report.refused = "return to the default residency deferred: another request is open";
    } else {
      std::string note;
      ok = settle_forced_return_locked(&note);
    }
  }
  note_forced_memory(3);
  forced_.owner.store(nullptr, std::memory_order_release);
  return ok;
}

}  // namespace flyx
