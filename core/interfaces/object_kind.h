// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// The kinds of object a resource manifest names, who owns one, and what follows from the two alone: the planner that
// places an object and the backend that maps it read the same rules here.
#pragma once

#include "flyx/backend_abi.h"

namespace flyx::interfaces {

enum class ObjectKind {
  dense_weights = FLYX_RES_OBJ_DENSE_WEIGHTS,  // a physical layer's attention projections, router, norms, shortconv,
                                               // loop controllers
  expert_group = FLYX_RES_OBJ_EXPERT_GROUP,    // a residency group of a layer's routed experts (today 8 experts)
  embed_weights = FLYX_RES_OBJ_EMBED_WEIGHTS,
  head_weights = FLYX_RES_OBJ_HEAD_WEIGHTS,
  drafter_weights = FLYX_RES_OBJ_DRAFTER_WEIGHTS,
  kv_exact = FLYX_RES_OBJ_KV_EXACT,                // a visit's K/V pages (a sliding-window layer: its ring)
  kv_draft = FLYX_RES_OBJ_KV_DRAFT,                // a visit's 2-bit draft of the K/V (strata), where used
  recurrent_state = FLYX_RES_OBJ_RECURRENT_STATE,  // a visit's ShortConv window
  row_result = FLYX_RES_OBJ_ROW_RESULT,    // a visit's output rows (hidden) and pending post-convolution rows
  feature_tap = FLYX_RES_OBJ_FEATURE_TAP,  // rows tapped for the drafter: read by the drafter step only
  staging = FLYX_RES_OBJ_STAGING,          // the mover's: expert gather buffer, layer streaming ring
  graph = FLYX_RES_OBJ_GRAPH,              // a region's or a round's CUDA graph
  workspace = FLYX_RES_OBJ_WORKSPACE,      // the backend's own: the steps' workspace, which no manifest lists
};

// drafter: a drafter's K/V cache in the paged slots, its index the cache's place among the description's drafter caches
// (drafter_kv_ordinal in core/interfaces/drafter_kv.h); a drafter cache the session keeps in its own memory is the
// model's.
enum class OwnerKind {
  model = FLYX_RES_OWNER_MODEL,
  layer = FLYX_RES_OWNER_LAYER,
  visit = FLYX_RES_OWNER_VISIT,
  region = FLYX_RES_OWNER_REGION,
  mover = FLYX_RES_OWNER_MOVER,
  drafter = FLYX_RES_OWNER_DRAFTER,
};

// A kind's name in plan files, reports and the backend's allocation records.
inline const char* object_kind_name(ObjectKind kind) {
  switch (kind) {
    case ObjectKind::dense_weights: return "dense_weights";
    case ObjectKind::expert_group: return "expert_group";
    case ObjectKind::embed_weights: return "embed_weights";
    case ObjectKind::head_weights: return "head_weights";
    case ObjectKind::drafter_weights: return "drafter_weights";
    case ObjectKind::kv_exact: return "kv_exact";
    case ObjectKind::kv_draft: return "kv_draft";
    case ObjectKind::recurrent_state: return "recurrent_state";
    case ObjectKind::row_result: return "row_result";
    case ObjectKind::feature_tap: return "feature_tap";
    case ObjectKind::staging: return "staging";
    case ObjectKind::graph: return "graph";
    case ObjectKind::workspace: return "workspace";
  }
  return "?";
}

// Whether `mask` (a bit a kind, 1u << kind) has this one.
inline bool kind_in_mask(ObjectKind k, uint32_t mask) { return uint32_t(k) < 32u && (mask >> uint32_t(k) & 1u) != 0; }

// The objects whose residency and host tier the planner decides, packed in the weight zones of a pool.
inline bool is_weight_object_kind(ObjectKind k) {
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
}

// What a session writes for itself: it keeps its own addresses and never moves with the phase pool.
inline bool is_kv_or_state_kind(ObjectKind k) {
  return k == ObjectKind::kv_exact || k == ObjectKind::kv_draft || k == ObjectKind::recurrent_state;
}

// State the session keeps in its own memory in every phase, never a plane of the paged slots: kv_exact or
// recurrent_state owned neither by a target visit nor by a drafter's paged planes -- a drafter cache the session holds
// itself (OwnerKind::model), its other state.  walk() gives it no piece and no resident bytes whatever its Keep,
// flatten_resource_plan lends it with nothing to lend, and no binding maps, pulls, writes back or rebinds it.
inline bool held_by_session(ObjectKind kind, OwnerKind owner) {
  return (kind == ObjectKind::kv_exact || kind == ObjectKind::recurrent_state) && owner != OwnerKind::visit &&
         owner != OwnerKind::drafter;
}

// What a decode plan leaves in the sequence's unpaged allocation (fixed addresses its round graphs hold, paid by
// seq_size's unpaged_device) rather than the paged device pool: its rows, its taps and the state the session holds.
inline bool lives_in_decode_seq_allocation(ObjectKind kind, OwnerKind owner) {
  return kind == ObjectKind::row_result || kind == ObjectKind::feature_tap || held_by_session(kind, owner);
}

}  // namespace flyx::interfaces
