// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// Engine's forced 2D shape: a request that runs as the shape the caller names (core/exec/shape_executor.h), with no
// choice of the engine's own.  See engine.h (set_forced_shape) for the sequence.
#include <algorithm>

#include "core/exec/engine.h"
#include "core/os/os.h"
#include "core/session/session.h"

namespace flyx {

ShapeExecutor Engine::shape_executor() const {
  if (shape_nodes_.empty() && model_) shape_nodes_ = model_->prefill_program();
  return ShapeExecutor(api_, bm_, std::span<const flyx_node>(shape_nodes_), opt_.vram_reserve);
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
  auto locks = acquire_shape_session_locks(true);
  if (forced_.owner.load() != nullptr) {
    if (err) *err = "a forced request is running";
    return false;
  }
  if (forced_.cached_plan &&
      (forced_.cached_plan_bm != bm_ || forced_.cached_width != shape.width || forced_.cached_order != shape.order ||
       forced_.cached_sub_rows != shape.sub_rows)) {
    api_->plan_free(forced_.cached_plan);
    forced_.cached_plan = nullptr;
    forced_.cached_plan_bm = nullptr;
    forced_.cached_width = 0;
    forced_.cached_sub_rows = 0;
  }
  forced_.shape = shape;
  if (has_paged_resource_plan()) {
    // Prepare the prefill plan and lower its program at shape configuration time (before request 0's prefill timer)
    // so request 0 sees the same warm host backing, streaming arena, and lowered plan as subsequent requests.
    std::string prep_err;
    if (publish_prefill_resource_plan_for_shape(shape.width, shape.order, shape.sub_rows, shape.layers, &prep_err)) {
      if (!forced_.cached_plan) {
        flyx_plan* pre_plan = nullptr;
        std::string lower_err;
        if (ex.lower_prefill(shape, /*temporary=*/true, &pre_plan, &lower_err) && pre_plan) {
          forced_.cached_plan = pre_plan;
          forced_.cached_plan_bm = bm_;
          forced_.cached_width = shape.width;
          forced_.cached_order = shape.order;
          forced_.cached_sub_rows = shape.sub_rows;
        }
      }
    }
  }
  forced_.active.store(true, std::memory_order_release);
  return true;
}

std::optional<int> Engine::begin_forced_shape_locked(Session& s, std::string* note) {
  if (!forced_.active.load(std::memory_order_acquire)) return std::nullopt;
  auto refuse = [&](const std::string& why) -> std::optional<int> {
    if (note) *note = "forced shape refused: " + why;
    return -1;
  };
  if (generations() > 1) return refuse("another generation is running: a forced shape moves residency only for a sole request");
  const ShapeExecutor ex = shape_executor();
  ResidencyFacts facts;
  std::string err;
  if (!ex.residency_facts(&facts, &err)) return refuse(err);
  if (!forced_.has_default) {
    forced_.default_layers =
        (has_paged_resource_plan() && !default_resource_layers_.empty()) ? default_resource_layers_ : facts.current;
    forced_.has_default = true;
  }
  if (!ex.check(forced_.shape, facts, &err)) return refuse(err);  // exact-or-refuse: nothing has moved
  const uint64_t sid = s.plan_session_id();
  const auto kv_geom = unified_manifest_load_ ? s.kv_geometry() : nullptr;
  const int64_t sess_cap = s.capacity();
  ShapeMoveReport out_move;
  if (has_paged_resource_plan()) {
    if (!publish_prefill_resource_plan_for_shape(forced_.shape.width, forced_.shape.order, forced_.shape.sub_rows,
                                                 forced_.shape.layers, &err, /*pos_begin=*/0, /*request_rows=*/0, sid,
                                                 kv_geom, sess_cap)) {
      return refuse(err);
    }
  } else if (!forced_.shape.layers.empty() && !ex.apply_residency(forced_.shape.layers, &out_move, &err)) {
    return refuse(err);
  }
  flyx_plan* plan = nullptr;
  const bool can_reuse_plan = has_paged_resource_plan() && forced_.cached_plan != nullptr &&
                              forced_.cached_plan_bm == bm_ && forced_.cached_width == forced_.shape.width &&
                              forced_.cached_order == forced_.shape.order &&
                              forced_.cached_sub_rows == forced_.shape.sub_rows;
  if (can_reuse_plan) {
    plan = forced_.cached_plan;
    forced_.cached_plan = nullptr;
  } else {
    if (forced_.cached_plan) {
      api_->plan_free(forced_.cached_plan);
      forced_.cached_plan = nullptr;
      forced_.cached_plan_bm = nullptr;
    }
    if (!ex.lower_prefill(forced_.shape, /*temporary=*/true, &plan, &err)) {
      // Put the residency back where it was before refusing, so the refusal leaves nothing moved.
      if (has_paged_resource_plan()) {
        std::string back_err;
        if (!publish_decode_resource_plan(facts.current, &back_err, sid, kv_geom, sess_cap)) {
          err += "; restoring the initial decode resource plan failed: " + back_err;
        }
      } else if (out_move.moved) {
        std::string back_err;
        if (!ex.apply_residency(facts.current, nullptr, &back_err)) {
          err += "; restoring the initial residency failed: " + back_err;
          isolate_plan_residency(err);
        }
      }
      return refuse(err);
    }
  }
  forced_.plan = plan;
  forced_.width = forced_.shape.width;
  forced_.owner.store(&s, std::memory_order_release);
  return 0;
}

bool Engine::settle_forced_return_locked(std::string* note, uint64_t session_id,
                                         std::shared_ptr<const interfaces::SessionKvGeometry> kv_geometry,
                                         int64_t session_capacity) {
  if (!forced_.return_due || !forced_.has_default) return true;
  const ShapeExecutor ex = shape_executor();
  std::string err;
  if (has_paged_resource_plan()) {
    if (!publish_decode_resource_plan(forced_.default_layers, &err, session_id,
                                      std::move(kv_geometry), session_capacity)) {
      if (note) *note = "return to the default decode resource plan refused: " + err;
      return false;
    }
  } else if (!ex.apply_residency(forced_.default_layers, nullptr, &err)) {
    if (note) *note = "return to the default residency refused: " + err;
    return false;
  }
  forced_.return_due = false;
  return true;
}

bool Engine::end_forced_shape(Session& s, bool inside_request) {
  if (!owns_forced_shape(s)) return !residency_isolated_.load(std::memory_order_acquire);
  auto locks = acquire_shape_session_locks(true);
  // Drain the prefill's submitted work before anything is freed or moved.
  if (s.seq() && api_->ready) {
    while (api_->ready(s.seq()) == 0) os::sleep_us(50);
  }
  if (forced_.plan) {
    if (has_paged_resource_plan()) {
      if (forced_.cached_plan && forced_.cached_plan != forced_.plan) {
        api_->plan_free(forced_.cached_plan);
      }
      forced_.cached_plan = forced_.plan;
      forced_.cached_plan_bm = bm_;
      forced_.cached_width = forced_.shape.width;
      forced_.cached_order = forced_.shape.order;
      forced_.cached_sub_rows = forced_.shape.sub_rows;
    } else {
      api_->plan_free(forced_.plan);
    }
    forced_.plan = nullptr;
  }
  forced_.width = 0;
  bool ok = true;
  const uint64_t sid = s.plan_session_id();
  const auto kv_geom = unified_manifest_load_ ? s.kv_geometry() : nullptr;
  const int64_t sess_cap = s.capacity();
  if (forced_.shape.decode == DecodeLayout::return_to_default && forced_.has_default &&
      (!forced_.shape.layers.empty() || has_paged_resource_plan())) {
    const bool another = inside_request && api_->request_boundary && s.seq() && api_->request_boundary(s.seq(), 2) != 0;
    forced_.return_due = true;
    if (!another) ok = settle_forced_return_locked(nullptr, sid, kv_geom, sess_cap);
  } else if (forced_.shape.decode == DecodeLayout::stay_in_prefill && has_paged_resource_plan()) {
    std::string stay_err;
    const auto target = forced_.shape.layers.empty() ? std::span<const LayerShape>(default_resource_layers_)
                                                     : std::span<const LayerShape>(forced_.shape.layers);
    ok = publish_decode_resource_plan(target, &stay_err, sid, kv_geom, sess_cap);
  }
  forced_.owner.store(nullptr, std::memory_order_release);
  return ok && !residency_isolated_.load(std::memory_order_acquire);
}

}  // namespace flyx
