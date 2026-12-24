// Copyright 2026 The flyx Authors. SPDX-License-Identifier: Apache-2.0
// A drafter's K/V caches as the backend and the model tree both number them.  A drafter cache is a FLYX_STATE_KV state
// only drafting reads (flyx_state::draft); its drafter ordinal is its place among the description's drafter caches, in
// state order.  That ordinal is the owner index of its paged planes (OwnerKind::drafter, FLYX_RES_OWNER_DRAFTER), their
// parts drafter_kv_part's, and the place of its home in SessionKvGeometry::draft_home (seq_kv_geometry's homes past the
// target's), so the planes a manifest declares for a cache are the ones the backend binds it to.
#pragma once

#include "flyx/backend_abi.h"

namespace flyx::interfaces {

inline bool is_drafter_kv_state(const flyx_state& s) { return s.kind == FLYX_STATE_KV && s.draft != 0; }

// The drafter ordinal of description state `state`; -1 where it is no drafter cache.
inline int drafter_kv_ordinal(const flyx_model_desc& d, int state) {
  if (state < 0 || state >= d.n_states || !is_drafter_kv_state(d.states[state])) return -1;
  int ordinal = 0;
  for (int i = 0; i < state; ++i) ordinal += is_drafter_kv_state(d.states[i]) ? 1 : 0;
  return ordinal;
}

// The part of drafter cache `ordinal`'s K (side 0) or V (side 1) plane: unique among every drafter cache's planes,
// whichever owner holds them, as a plan file tells objects no layer or visit owns apart by part alone.
inline int drafter_kv_part(int ordinal, int side) { return 2 * ordinal + side; }

}  // namespace flyx::interfaces
