// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// What the planner reads off one manifest object by itself, defined once for every planner source: its identity key
// (session-scoped, or the session-blind one a load-time table uses), whether it is a weight, and the granules it maps.
#pragma once

#include <cstdint>

#include "core/interfaces/resource_manifest.h"

namespace flyx::plan {

// An object's identity: its own key, else the one its kind, owner, part, scope and session give it
// (interfaces::scoped_object_key, which mixes a session object's session in).
inline uint64_t object_key_of(const interfaces::ResourceObject& o) {
  return o.key ? o.key : interfaces::scoped_object_key(o.kind, o.owner, o.part, o.scope, o.session_id);
}

// The session-blind identity: its own key, else the one its kind, owner and part give it
// (interfaces::default_object_key).
inline uint64_t unscoped_object_key_of(const interfaces::ResourceObject& o) {
  return o.key ? o.key : interfaces::default_object_key(o.kind, o.owner, o.part);
}

// True for weight object kinds (dense weights, expert groups, the embedding, the head and drafter weights): the
// objects whose residency and host tier the planner decides, packed in the weight zones of a pool.
inline bool is_weight_object_kind(interfaces::ObjectKind k) {
  using interfaces::ObjectKind;
  return k == ObjectKind::dense_weights || k == ObjectKind::expert_group || k == ObjectKind::embed_weights ||
         k == ObjectKind::head_weights || k == ObjectKind::drafter_weights;
}

// The whole granules `bytes` takes (0 for no bytes or no granule size).
inline uint64_t ceil_granules(uint64_t bytes, uint64_t gran) {
  if (bytes == 0 || gran == 0) return 0;
  return (bytes + gran - 1) / gran;
}

}  // namespace flyx::plan
