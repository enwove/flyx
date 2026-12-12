// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The context capacity a unified-loop session asks for, in one place.
//
// A session made for a shorter layout than the engine's (a multi-session load's plan_for_capacity, e.g. 5120 of an
// 8192 engine context) carries a K/V geometry whose kv_cap holds that layout (plus the backend's round headroom).
// A manifest sized for the engine's 8192 is then refused by kv_geometry_refusal. The session's own layout is
// Session::capacity() (plan_.layout.max_ctx, the layout its sequence and its geometry were built from), so a bound
// session asks for its own capacity, never the engine's and never kv_cap minus a headroom (the backend's headroom
// over max_ctx varies with its widest round). A session reused at a longer capacity keeps that longer capacity: it
// is the layout its caches were made at, not this request's shorter tier.
//
// Only a real bound geometry pins the capacity this way. No geometry (the static sizing) keeps the engine's global
// max_ctx unchanged. Applying it changes only max_ctx: pos_begin and rows (hence post_ctx()) are untouched, so a
// step past the session's capacity still reaches the planner and is refused by the geometry check, never truncated
// away here. No backend is asked: the geometry and the session's capacity are already in hand.
#pragma once

#include <cstdint>
#include <utility>

#include "core/interfaces/resource_manifest.h"
#include "core/plan/unified_planner.h"

namespace flyx {

// The SessionBinding::context_cap / WorkBatch::max_ctx for a unified session: the session's own capacity where the
// binding carries a K/V geometry, else the engine's. A bound session stating no positive capacity (none made)
// keeps the engine's, as before.
inline int64_t unified_session_context_cap(bool has_bound_geometry, int64_t session_capacity, int64_t engine_max_ctx) {
  if (has_bound_geometry && session_capacity > 0) return session_capacity;
  return engine_max_ctx;
}

inline int64_t unified_session_context_cap(const interfaces::SessionKvGeometry* geometry, int64_t session_capacity,
                                           int64_t engine_max_ctx) {
  return unified_session_context_cap(geometry != nullptr, session_capacity, engine_max_ctx);
}

// `work` (made at the engine's global max_ctx) at the session's capacity where it carries a bound geometry; only
// max_ctx changes.
inline plan::WorkBatch unified_session_work_batch(plan::WorkBatch work, bool has_bound_geometry,
                                                  int64_t session_capacity) {
  if (has_bound_geometry && session_capacity > 0) work.max_ctx = session_capacity;
  return work;
}

inline plan::WorkBatch unified_session_work_batch(plan::WorkBatch work,
                                                  const interfaces::SessionKvGeometry* geometry,
                                                  int64_t session_capacity) {
  return unified_session_work_batch(std::move(work), geometry != nullptr, session_capacity);
}

// The verbose decode R_home label: an explicit FLYX_PAGED_KV_OFF geometry (paged_kv_off()) runs the backend layout's
// own private method under OFF, so neither "strata" nor "exact" describes it; every other geometry keeps the label
// it had.
inline const char* unified_decode_kv_label(bool kv_indexed, bool paged_kv_off) {
  if (paged_kv_off) return "private";
  return kv_indexed ? "strata" : "exact";
}

inline const char* unified_decode_kv_label(bool kv_indexed, const interfaces::SessionKvGeometry* geometry) {
  return unified_decode_kv_label(kv_indexed, geometry && geometry->paged_kv_off());
}

}  // namespace flyx
